"""Checks for the security and bug fixes. Uses a throwaway workspace."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="wb_verify_")
os.environ["WB_WORKSPACE"] = TMP

import torch
from fastapi.testclient import TestClient
from app.main import app, registry

c = TestClient(app, raise_server_exceptions=False)
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])


def load(mid, key="xor_mlp", **extra):
    r = c.post("/models/load", json={"model_key": key, "model_id": mid, "device": "cpu", **extra})
    assert r.status_code == 200, r.text
    return registry.sessions[mid]


def post(url, status=200, **body):
    r = c.post(url, json=body)
    assert r.status_code == status, (url, r.status_code, r.text)
    return r.json() if status < 500 else r


# -------- security --------
evil = {"Origin": "https://evil.example"}
assert c.get("/models", headers=evil).status_code == 403
assert c.post("/models/load", content="{}", headers={**evil, "Content-Type": "text/plain"}).status_code == 403
assert c.get("/models", headers={"Origin": "http://localhost:5173"}).status_code == 200
assert c.get("/models", headers={"Host": "evil.example"}).status_code == 400
try:
    with c.websocket_connect("/ws/live", headers=evil):
        raise AssertionError("foreign websocket accepted")
except AssertionError:
    raise
except Exception:
    pass

load("s")
marker = os.path.join(TMP, "escaped").replace("\\", "/")
for bad in (
    f"torch.os.makedirs({marker!r})",
    "torch.hub.load('a', 'b')",
    "torch.serialization.os",
    "__builtins__['__import__']('os')",
):
    arch = f"import torch\nimport torch.nn as nn\nclass M(nn.Module):\n    def __init__(self):\n        super().__init__()\n        {bad}\n        self.fc1 = nn.Linear(2, 1)\n    def forward(self, x):\n        return self.fc1(x)\n"
    assert post("/models/s/arch/validate", code=arch)["valid"] is False, bad
for imp in ("from torch import os", "from torch import hub", "import torch.hub", "import numpy"):
    assert post("/models/s/arch/validate", code=imp + "\n")["valid"] is False, imp
post("/models/s/bench/custom_op", status=400, layer="fc1", expr=f"torch.os.makedirs({marker!r})", iters=5)
for script in ("session._session.commit_branch('main', 'x')", "(lambda self: self._session)(session)"):
    assert post("/models/s/script/run", script=script)["status"] == "validation_failed", script
assert not os.path.exists(marker)

# -------- precision --------
s = load("p")
post("/models/p/precision", layer="fc1", precision="INT4")
post("/models/p/surgery/edit", layer="fc1", param="weight", index=[0, 0], value=9.0)
post("/models/p/precision/reset")
assert s.active_model.fc1.weight[0, 0].item() == 9.0, "edit lost on reset"
s = load("q")
w0 = s.active_model.fc1.weight.clone()
post("/models/q/precision", layer="fc1", precision="INT4")
assert not torch.allclose(s.active_model.fc1.weight, w0)
post("/models/q/branches/commit", name="int4")
post("/models/q/branches/checkout", name="int4")
post("/models/q/precision/reset")
assert torch.allclose(s.active_model.fc1.weight, w0), "reset after checkout"

# -------- projected skip --------
s = load("g")
with torch.no_grad():
    before = s.active_model(X)
post("/models/g/surgery/skip/add", source_layer="fc1", target_layer="fc3", mode="projected", alpha=1.0)
with torch.no_grad():
    assert not torch.allclose(before, s.active_model(X))


# -------- export matches the live model --------
def export_matches(mid):
    path = Path(post(f"/models/{mid}/export", export_name=mid + "_pkg")["path"])
    code = (path / "infer.py").read_text(encoding="utf-8").replace(
        'sample = torch.zeros(tuple(cfg["input_shape"]), dtype=dt)', f"sample = torch.tensor({X.tolist()})"
    ) + "\ntorch.save(out, 'out.pt')\n"
    (path / "check.py").write_text(code, encoding="utf-8")
    subprocess.run([sys.executable, "check.py"], cwd=path, check=True, capture_output=True)
    with torch.no_grad():
        live = registry.sessions[mid].active_model(X)
    assert torch.allclose(torch.load(path / "out.pt"), live, atol=1e-5), f"export differs: {mid}"


load("e")
post("/models/e/surgery/skip/add", source_layer="fc1", target_layer="fc2", mode="direct", alpha=1.0)
post("/models/e/surgery/skip/add", source_layer="fc1", target_layer="fc3", mode="projected", alpha=0.5)
post("/models/e/surgery/dormancy", layer="fc2", mode="soft_mute", indices=[1])
export_matches("e")
load("f")
post("/models/f/surgery/dormancy", layer="fc1", mode="physical_slice", indices=[0, 1])
export_matches("f")

# -------- former 500s --------
load("h")
src = c.get("/models/h/arch/code").json()["code"].replace("nn.Linear(2, 6)", "nn.Linear(2, 10)").replace("nn.Linear(6, 6)", "nn.Linear(10, 6)")
assert post("/models/h/arch/apply", code=src)["status"] == "applied"
post("/models/h/surgery/dormancy", status=400, layer="fc1", mode="active", indices=[8])
post("/models/h/surgery/dormancy", layer="fc1", mode="soft_mute", indices=[8])
post("/models/h/surgery/dormancy", layer="fc1", mode="active", indices=[8])
load("i"), load("j")
registry.sessions["j"].active_model.fc3 = torch.nn.Identity()
post("/graphs/g1/merge", status=400, model_ids=["i", "j"])

# -------- live events --------
with c.websocket_connect("/ws/live") as ws:
    ws.receive_json()
    post("/models/i/trace/run")
    ws.send_text("ping")
    assert ws.receive_json()["event"] == "trace_completed"

# -------- undo --------
s = load("u")


def out(sess):
    with torch.no_grad():
        return sess.active_model(X)


start = out(s)
post("/models/u/undo", status=400)
post("/models/u/steering/set", layer="fc1", vector=[1.0] * 6, alpha=2.0)
steered = out(s)
post("/models/u/surgery/dormancy", layer="fc1", mode="physical_slice", indices=[0])
post("/models/u/undo")
assert torch.allclose(out(s), steered), "undo applied hooks twice"
post("/models/u/undo")
assert torch.allclose(out(s), start)

# -------- playground --------
res = post("/models/u/infer", values=[0.0, 1.0])
assert res["outputs"][0]["label"] == "1" and set(res["layers"]) == {"fc1", "fc2", "fc3"}
post("/models/u/infer", status=400, values=[1.0])

# -------- merged model is kept --------
load("k")
post("/graphs/g2/merge", model_ids=["u", "k"], output_model_id="merged_uk")
assert any(m["model_id"] == "merged_uk" for m in c.get("/models").json()["models"])
post("/graphs/g2/merge", status=400, model_ids=["u", "k"], output_model_id="merged_uk")

# -------- causal LM (tiny random GPT-2, no download) --------
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

d = os.path.join(TMP, "tinygpt2")
words = ["<eos>", "<unk>", "The", "capital", "of", "France", "is", "Hello", "world"]
tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>").save_pretrained(d)
GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2, n_positions=64, eos_token_id=0, bos_token_id=0)).save_pretrained(d)
load("t", key=d, source_type="huggingface", local_files_only=True)
assert len(post("/models/t/trace/run")["attention_flow"]["layers"]) == 2
post("/models/t/surgery/dormancy", layer="transformer.h.0.mlp.c_fc", mode="physical_slice", indices=[0, 1])
path = Path(post("/models/t/export", export_name="tiny")["path"])
q = subprocess.run([sys.executable, "infer.py"], cwd=path, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
assert q.returncode == 0, q.stderr[-800:]
s = registry.sessions["t"]
ids = s.tokenizer(s.meta["default_prompt"], return_tensors="pt")["input_ids"]
want = s.tokenizer.decode(s.active_model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=s.tokenizer.pad_token_id)[0], skip_special_tokens=True)
assert f"Output: {want}" in q.stdout, (want, q.stdout)

# -------- re-adding a skip ID replaces the wire in one undo step --------
s = load("w")
wire = dict(source_layer="fc1", target_layer="fc3", mode="projected", connection_id="wire1")
post("/models/w/surgery/skip/add", alpha=0.0, **wire)
post("/models/w/surgery/skip/add", alpha=0.5, **wire)
assert [c["alpha"] for c in s.extra_connections] == [0.5] and len(s.undo_stack) == 2
# an invalid replacement leaves the old wire alone
post("/models/w/surgery/skip/add", status=400, alpha=1.0, **{**wire, "mode": "direct"})
assert [c["alpha"] for c in s.extra_connections] == [0.5]
# the log replays on a fresh model
replay = load("w2")
res = post("/models/w2/script/run", script="\n".join(s.script_lines))
assert [c["alpha"] for c in replay.extra_connections] == [0.5], res
post("/models/w/undo")
assert [c["alpha"] for c in s.extra_connections] == [0.0]

# -------- every node's output comes back with a run --------
nodes = [{"id": "i", "kind": "input"}, {"id": "m", "kind": "model", "model_id": "w"}, {"id": "o", "kind": "output"}]
edges = [{"id": "a", "source": "i", "target": "m"}, {"id": "b", "source": "m", "target": "o"}]
post("/graphs", graph_id="nv", nodes=nodes, edges=edges)
seen = post("/graphs/nv/run", inputs={"i": [1.0, 0.0]})["node_outputs"]
assert set(seen) == {"i", "m", "o"} and seen["m"]["shape"] == [1, 1] and len(seen["i"]["values"]) == 2, seen

shutil.rmtree(TMP, ignore_errors=True)
print("ALL FIX CHECKS PASSED")
