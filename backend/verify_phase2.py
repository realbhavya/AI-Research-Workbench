"""End-to-end verification suite for Phase 2 backend endpoints & interpretability engine."""
import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.engine.graph import MultiModelExecutor
from app.engine.runtime import SessionRegistry
from app.engine.store import WorkspaceStore


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="aiwb_p2_verify_"))
    try:
        store = WorkspaceStore(tmp_dir / "workspace")
        reg = SessionRegistry(store)
        exe = MultiModelExecutor(reg, store)

        main_mod.store = store
        main_mod.registry = reg
        main_mod.executor = exe

        client = TestClient(main_mod.app, headers={"X-Workbench-Token": main_mod.API_TOKEN})

        # 1. Load xor_mlp and mod_add_mlp
        r1 = client.post("/models/load", json={"model_key": "xor_mlp", "source_type": "builtin", "model_id": "xor_a"})
        assert r1.status_code == 200, r1.text
        r2 = client.post("/models/load", json={"model_key": "xor_mlp", "source_type": "builtin", "model_id": "xor_b"})
        assert r2.status_code == 200, r2.text
        r3 = client.post("/models/load", json={"model_key": "mod_add_mlp", "source_type": "builtin", "model_id": "mod_a"})
        assert r3.status_code == 200, r3.text

        # 2. Trace run (heatmap, reverse lookups, saliency flow, logit lens)
        tr = client.post("/models/xor_a/trace/run", json={"layer": "fc1", "top_k": 4})
        assert tr.status_code == 200, tr.text
        tj = tr.json()
        assert tj["mode"] == "samples"
        assert len(tj["heatmap"]) == 4 and len(tj["heatmap"][0]) == 6
        assert len(tj["token_to_neurons"]) == 4
        assert len(tj["neuron_to_tokens"]) == 6
        assert tj["attention_flow"]["kind"] == "grad_x_input"
        assert len(tj["logit_lens"]["stages"]) >= 2

        # 3. Activation patch (clean [0,1] vs corrupted [0,0])
        pa = client.post("/models/xor_a/trace/patch", json={"layer": "fc1", "clean_sample_idx": 1, "corrupted_sample_idx": 0})
        assert pa.status_code == 200, pa.text
        pj = pa.json()
        assert abs(pj["metric_gap"]) > 0.1, pj
        assert len(pj["layer_sweep"]) == 3
        assert len(pj["neuron_sweep"]) == 6

        # 4. Contrastive scan + steering vector set/persist/checkout/clear
        cs = client.post("/models/xor_a/trace/contrastive", json={"layer": "fc2", "top_k": 5})
        assert cs.status_code == 200, cs.text
        csj = cs.json()
        assert csj["read_only"] is True
        vec = csj["steering_vector"]["vector"]
        assert len(vec) == 6

        st = client.post("/models/xor_a/steering/set", json={"layer": "fc2", "vector": vec, "alpha": 1.5, "label": "xor_pos", "run_eval": True})
        assert st.status_code == 200, st.text
        assert len(st.json()["active_steering"]) == 1

        c = client.post("/models/xor_a/branches/commit", json={"name": "steered", "message": "with steering"})
        assert c.status_code == 200 and c.json()["steering_count"] == 1, c.text
        client.post("/models/xor_a/steering/clear")
        assert len(client.get("/models/xor_a/steering").json()["steering_vectors"]) == 0
        co = client.post("/models/xor_a/branches/checkout", json={"name": "steered"})
        assert co.status_code == 200, co.text
        assert len(client.get("/models/xor_a/steering").json()["steering_vectors"]) == 1

        # 5. Micro-SAE decomposition
        sae = client.post("/models/mod_a/trace/sae", json={"layer": "fc1", "latent_mult": 2, "steps": 60, "top_k_features": 6})
        assert sae.status_code == 200, sae.text
        sj = sae.json()
        # 32 asked for, but never more latents than training samples (else it memorises them)
        assert sj["latent_dim"] == min(32, sj["train_samples"]) and len(sj["features"]) == min(6, sj["latent_dim"]), sj

        # 6. Automated circuit discovery (temporary faithfulness, weights restored)
        circ = client.post("/models/xor_a/trace/circuit", json={"keep_fraction": 0.4})
        assert circ.status_code == 200, circ.text
        cj = circ.json()
        assert cj["faithfulness"]["weights_restored"] is True
        assert cj["kept_edge_count"] > 0

        # 7. Compare two models (edit xor_b first so L2 > 0)
        client.post("/models/xor_b/surgery/edit", json={"layer": "fc1", "param": "weight", "index": [0, 0], "value": 3.5})
        cmp = client.post("/trace/compare", json={"model_id_a": "xor_a", "model_id_b": "xor_b"})
        assert cmp.status_code == 200, cmp.text
        assert cmp.json()["total_l2_delta"] > 0.0

        # 8. Report generation + trace_runs history persistence + delete
        rep = client.post("/models/xor_a/trace/report", json={"title": "P2 Audit", "include_trace": True, "include_patch": True})
        assert rep.status_code == 200, rep.text
        run_id = rep.json()["saved_run"]["id"]
        runs = client.get("/models/xor_a/trace/runs").json()["runs"]
        assert any(r["id"] == run_id for r in runs)
        dr = client.delete(f"/models/xor_a/trace/runs/{run_id}")
        assert dr.status_code == 200

        # 9. WebSocket live connect & ping/pong
        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert msg["event"] == "connected"
            ws.send_text("ping")
            assert ws.receive_json()["event"] == "pong"

        print("ALL PHASE 2 CHECKS PASSED!")
        print("Patch summary:", pj["summary"])
        print("Circuit summary:", cj["summary"])
        print("Compare summary:", cmp.json()["summary"])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
