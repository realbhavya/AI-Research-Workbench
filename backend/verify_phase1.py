import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.engine.graph import MultiModelExecutor
from app.engine.runtime import SessionRegistry
from app.engine.store import WorkspaceStore


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # Isolate verification workspace so real user workspace stays clean
        tmp_store = WorkspaceStore(Path(tmp))
        tmp_reg = SessionRegistry(tmp_store)
        tmp_exec = MultiModelExecutor(tmp_reg, tmp_store)
        orig_store, orig_reg, orig_exec = main_mod.store, main_mod.registry, main_mod.executor
        main_mod.store = tmp_store
        main_mod.registry = tmp_reg
        main_mod.executor = tmp_exec
        try:
            _run_checks(TestClient(main_mod.app, headers={"X-Workbench-Token": main_mod.API_TOKEN}))
        finally:
            main_mod.store = orig_store
            main_mod.registry = orig_reg
            main_mod.executor = orig_exec


def _run_checks(client: TestClient) -> None:
    # 0. Root redirect, favicon, health, catalog
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs", r.text
    assert client.get("/favicon.ico").status_code == 204
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/models/catalog").json()["models"]) >= 3

    # 1. Load 3 models simultaneously + mod_add_mlp
    for mid, mkey in [("xor_a", "xor_mlp"), ("xor_b", "xor_mlp"), ("xor_c", "xor_mlp")]:
        r = client.post("/models/load", json={"model_key": mkey, "model_id": mid, "device": "cpu"})
        assert r.status_code == 200, r.text
    r = client.post("/models/load", json={"model_key": "mod_add_mlp", "model_id": "mod5", "device": "cpu"})
    assert r.status_code == 200, r.text
    assert len(client.get("/models").json()["models"]) == 4

    # 2. Semantic Zoom 0, 1, 2
    g0 = client.get("/models/xor_a/graph?zoom=0").json()
    assert len(g0["nodes"]) == 3
    g1 = client.get("/models/xor_a/graph?zoom=1&node=fc1").json()
    assert g1["shape"] == [6, 2]
    g2 = client.get("/models/xor_a/graph?zoom=2&node=fc1&out_start=0&out_count=6&in_start=0&in_count=2").json()
    assert len(g2["neurons"]) == 6 and len(g2["edges"]) == 12

    # 3. Direct parameter edit + edge surgery
    r = client.post(
        "/models/xor_a/surgery/edit",
        json={"layer": "fc1", "param": "weight", "index": [0, 0], "value": 0.25, "run_eval": True},
    )
    assert r.status_code == 200 and "impact_diff" in r.json(), r.text
    r = client.post(
        "/models/xor_a/surgery/edge",
        json={"layer": "fc1", "out_idx": 0, "in_idx": 1, "mode": "soft_mute"},
    )
    assert r.status_code == 200 and r.json()["new_value"] == 0.0
    r = client.post(
        "/models/xor_a/surgery/edge",
        json={"layer": "fc1", "out_idx": 0, "in_idx": 1, "mode": "restore"},
    )
    assert r.status_code == 200

    # Reset back to main before function-preserving skip check
    assert client.post("/models/xor_a/branches/checkout", json={"name": "main"}).status_code == 200

    # 4. Function-preserving skip connections (direct alpha=0.0 & projected zero-init)
    r = client.post(
        "/models/xor_a/surgery/skip/add",
        json={"source_layer": "fc1", "target_layer": "fc2", "mode": "direct", "alpha": 0.0, "connection_id": "s1", "run_eval": True},
    )
    assert r.status_code == 200, r.text
    assert r.json()["impact_diff"]["output_diff"]["prob_mse_shift"] == 0.0
    r = client.post(
        "/models/xor_a/surgery/skip/add",
        json={"source_layer": "fc1", "target_layer": "fc3", "mode": "projected", "connection_id": "s2", "run_eval": True},
    )
    assert r.status_code == 200, r.text
    assert r.json()["impact_diff"]["output_diff"]["prob_mse_shift"] == 0.0
    assert client.post("/models/xor_a/surgery/skip/remove", json={"connection_id": "s1"}).status_code == 200
    assert client.post("/models/xor_a/surgery/skip/remove", json={"connection_id": "s2"}).status_code == 200

    # 5. Read-only dormancy suggestions (tests torch.argsort descending=False fix)
    for method in ("wanda", "activation_freq"):
        r = client.post(
            "/models/xor_a/dormancy/suggest",
            json={"layer": "fc1", "method": method, "top_k": 3},
        )
        assert r.status_code == 200, r.text
        assert r.json()["read_only"] is True and len(r.json()["candidates"]) == 3

    # 6. Manual dormancy: soft_mute, solo, hard_zero, physical_slice + presets
    r = client.post(
        "/models/xor_a/surgery/dormancy",
        json={"layer": "fc1", "mode": "soft_mute", "selector": "0, 2-3", "run_eval": True},
    )
    assert r.status_code == 200 and r.json()["muted_indices"] == [0, 2, 3], r.text
    p = client.post("/models/xor_a/presets", json={"name": "test_p", "description": "demo"}).json()
    assert len(client.get("/models/xor_a/presets").json()["presets"]) == 1
    assert client.post(f"/models/xor_a/presets/{p['id']}/apply").status_code == 200
    assert client.delete(f"/models/xor_a/presets/{p['id']}").status_code == 200

    r = client.post("/models/xor_a/branches/commit", json={"name": "muted_b", "message": "muted 0,2,3"})
    assert r.status_code == 200, r.text

    # Physical slice on xor_b
    r = client.post(
        "/models/xor_b/surgery/dormancy",
        json={"layer": "fc1", "mode": "physical_slice", "indices": [0, 1], "run_eval": True},
    )
    assert r.status_code == 200 and r.json()["out_dim_after"] == 4, r.text
    assert client.post("/models/xor_b/branches/checkout", json={"name": "main"}).status_code == 200
    assert client.get("/models/xor_b/graph?zoom=1&node=fc1").json()["shape"] == [6, 2]

    # Multi-class eval on mod_add_mlp
    r = client.post("/models/mod5/eval", json={})
    assert r.status_code == 200 and r.json()["output_diff"]["task"] == "multiclass_classification", r.text

    # Script export
    r = client.get("/models/xor_a/script")
    assert r.status_code == 200 and "apply_dormancy" in r.json()["script"]

    # 7. Arbitrary 3-model DAG + dirty-subgraph caching + cascade eval + snapshot
    ens_graph = {
        "graph_id": "ens3",
        "max_loop_iters": 1,
        "max_gpu_models": 1,
        "nodes": [
            {"id": "in1", "kind": "input"},
            {"id": "m_a", "kind": "model", "model_id": "xor_a", "group": "ensemble"},
            {"id": "m_b", "kind": "model", "model_id": "xor_b", "group": "ensemble"},
            {"id": "m_c", "kind": "model", "model_id": "xor_c", "group": "ensemble"},
            {"id": "agg", "kind": "aggregator", "agg_mode": "mean"},
            {"id": "out1", "kind": "output"},
        ],
        "edges": [
            {"id": "e1", "source": "in1", "target": "m_a"},
            {"id": "e2", "source": "in1", "target": "m_b"},
            {"id": "e3", "source": "in1", "target": "m_c"},
            {"id": "e4", "source": "m_a", "target": "agg"},
            {"id": "e5", "source": "m_b", "target": "agg"},
            {"id": "e6", "source": "m_c", "target": "agg"},
            {"id": "e7", "source": "agg", "target": "out1"},
        ],
    }
    r = client.post("/graphs", json=ens_graph)
    assert r.status_code == 200 and r.json()["model_count"] == 3, r.text
    assert len(client.get("/graphs").json()["graphs"]) == 1

    compat = client.get("/graphs/ens3/compatibility").json()
    assert compat["model_count"] == 3 and len(compat["mergeable_clusters"]) == 1

    # Full run, then dirty-subgraph run
    run1 = client.post("/graphs/ens3/run", json={"inputs": {"in1": [1.0, 0.0]}}).json()
    assert len(run1["reused_cached_nodes"]) == 0
    run2 = client.post(
        "/graphs/ens3/run",
        json={"inputs": {"in1": [1.0, 0.0]}, "edited_model_ids": ["xor_a"]},
    ).json()
    assert "m_b" in run2["reused_cached_nodes"] and "m_c" in run2["reused_cached_nodes"]
    assert "m_a" in run2["executed_nodes"] and "agg" in run2["executed_nodes"]

    # Cascade diff (xor_a is on muted_b)
    ce = client.post("/graphs/ens3/eval", json={"inputs": {"in1": [1.0, 0.0]}}).json()
    assert ce["drifted_nodes"] == ["m_a", "agg", "out1"], ce

    # Snapshot save & restore
    assert client.post("/graphs/ens3/snapshots", json={"snapshot_name": "snap1", "message": "muted a"}).status_code == 200
    assert client.post("/models/xor_a/branches/checkout", json={"name": "main"}).status_code == 200
    assert client.post("/graphs/ens3/snapshots/snap1/restore").status_code == 200
    assert client.get("/models/xor_a/branches").json()["active_branch"] == "muted_b"

    # Graph script
    assert "ModelGraph" in client.get("/graphs/ens3/script").json()["script"]

    print("ALL PHASE 1 CHECKS PASSED!")
    print("Cascade Summary:", ce["summary"])


if __name__ == "__main__":
    main()
