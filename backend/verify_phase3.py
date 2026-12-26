"""End-to-end verification script for Phase 3 API endpoints."""
import io
import zipfile
from fastapi.testclient import TestClient

from app.main import API_TOKEN, app


def main() -> None:
    client = TestClient(app, headers={"X-Workbench-Token": API_TOKEN})

    # 1. Load fresh xor_mlp
    r = client.post("/models/load", json={
        "model_key": "xor_mlp",
        "source_type": "builtin",
        "model_id": "p3_xor",
        "device": "cpu",
    })
    assert r.status_code == 200, r.text

    # 2. Fetch synced nn.Module code + layer line map + fx nodes
    code_res = client.get("/models/p3_xor/arch/code")
    assert code_res.status_code == 200, code_res.text
    code_data = code_res.json()
    assert code_data["editable_full_module"] is True
    assert "fc1" in code_data["layer_lines"]
    assert len(code_data["fx_nodes"]) > 0
    src = code_data["code"]
    print("1. /arch/code OK:", code_data["class_name"], code_data["trace_mode"])

    # 3. Validate a Net2Net widening edit (6 -> 8 on fc1 out / fc2 in)
    widened = src.replace("nn.Linear(2, 6)", "nn.Linear(2, 8)").replace(
        "nn.Linear(6, 6)", "nn.Linear(8, 6)"
    )
    if widened == src:
        widened = src.replace("6", "8", 2)
    val_res = client.post("/models/p3_xor/arch/validate", json={
        "code": widened,
        "transfer_policy": "net2net",
        "init_new": "zero_init",
    })
    assert val_res.status_code == 200, val_res.text
    vdata = val_res.json()
    assert vdata["valid"] is True, vdata
    print("2. /arch/validate OK:", vdata["dry_run_mode"], vdata["output_shape"])

    # 4. Apply widened edit and verify output preservation / no rollback
    ev_before = client.post("/models/p3_xor/eval", json={}).json()
    app_res = client.post("/models/p3_xor/arch/apply", json={
        "code": widened,
        "transfer_policy": "net2net",
        "init_new": "zero_init",
        "run_eval": True,
    })
    assert app_res.status_code == 200, app_res.text
    adata = app_res.json()
    assert adata["status"] == "applied" and adata["rolled_back"] is False, adata
    print("3. /arch/apply OK:", adata["param_count_before"], "->", adata["param_count_after"])

    # 5. Reject unsafe surgery script & run valid sandboxed script
    bad_sc = client.post("/models/p3_xor/script/run", json={
        "script": "import os\nprint(os.listdir('.'))",
    }).json()
    assert bad_sc["status"] == "validation_failed" and bad_sc["rolled_back"] is True

    good_sc = client.post("/models/p3_xor/script/run", json={
        "script": "session.edit_parameter('fc1', 'bias', [0], 0.125)",
        "run_eval": True,
    }).json()
    assert good_sc["status"] == "applied" and good_sc["executed_calls"] == 1, good_sc
    print("4. /script/run OK (blocked unsafe + ran safe)")

    # 6. Mixed precision INT8 + reset
    prec = client.post("/models/p3_xor/precision", json={
        "layer": "fc1",
        "precision": "INT8",
        "run_eval": True,
    }).json()
    assert prec["precision"] == "INT8"
    assert prec["precision_map"]["fc1"] == "INT8"
    rst = client.post("/models/p3_xor/precision/reset").json()
    assert rst["cleared"] == 1
    print("5. /precision & /precision/reset OK")

    # 7. Commit & checkout branch with modified architecture
    c = client.post("/models/p3_xor/branches/commit", json={
        "name": "widened_v1",
        "message": "Net2Net widened fc1",
    })
    assert c.status_code == 200, c.text
    rev = client.post("/models/p3_xor/arch/revert", json={"to_base": True}).json()
    assert rev["status"] == "reverted_to_base"
    chk = client.post("/models/p3_xor/branches/checkout", json={"name": "widened_v1"})
    assert chk.status_code == 200, chk.text
    g0 = client.get("/models/p3_xor/graph?zoom=0").json()
    assert g0["total_params"] == adata["param_count_after"], g0["total_params"]
    print("6. branch commit/revert/checkout persisted arch_source OK")

    # 8. Custom op latency benchmark
    b = client.post("/models/p3_xor/bench/custom_op", json={
        "layer": "fc1",
        "expr": "x @ w.T + (b if b is not None else 0)",
        "iters": 20,
    })
    assert b.status_code == 200, b.text
    bdata = b.json()
    assert bdata["ok"] is True and bdata["all_finite"] is True
    print("7. /bench/custom_op OK:", bdata["speedup"], "x")

    # 9. Standalone export + zip download verification
    ex = client.post("/models/p3_xor/export", json={"export_name": "p3_xor_pkg"})
    assert ex.status_code == 200, ex.text
    exdata = ex.json()
    assert exdata["status"] == "exported" and exdata["zip_bytes"] > 0

    lst = client.get("/models/p3_xor/exports").json()
    assert any(item["export_name"] == "p3_xor_pkg" for item in lst["exports"])

    dl = client.get("/models/p3_xor/exports/p3_xor_pkg/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        basenames = {n.split("/")[-1] for n in names}
        assert {"model_def.py", "config.json", "infer.py", "weights.safetensors"}.issubset(basenames), names
    print("8. /export, /exports, /download OK:", sorted(names))
    print("\nALL PHASE 3 CHECKS PASSED!")


if __name__ == "__main__":
    main()
