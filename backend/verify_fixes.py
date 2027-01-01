"""Checks for the security and bug fixes. Uses a throwaway workspace."""
import copy, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="wb_verify_")
os.environ["WB_WORKSPACE"] = TMP

import torch
from fastapi.testclient import TestClient
from app.main import API_TOKEN, app, registry

c = TestClient(app, raise_server_exceptions=False, headers={"X-Workbench-Token": API_TOKEN})
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])


from app.engine.diff import run_eval_diff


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
r = post("/models/h/arch/apply", code=src); assert r["status"] == "applied", r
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

# -------- arrow controls and added layers --------
def logits(sess):
    with torch.no_grad():
        return sess.active_model(X)

s = load("ln")
base = logits(s)
# an added layer changes nothing, and is a real layer in execution order
post("/models/ln/surgery/layer/insert", before="fc2")
assert s.layer_names == ["fc1", "new1", "fc2", "fc3"] and torch.allclose(logits(s), base)
post("/models/ln/surgery/edit", layer="new1", param="weight", index=[0, 0], value=3.0)
with_new = logits(s)
assert not torch.allclose(with_new, base)
# strength, prune, cut and bypass act on the arrow, without touching stored weights
w = s.active_model.fc2.weight.clone()
post("/models/ln/surgery/link", layer="fc2", scale=0.5)
post("/models/ln/surgery/link", layer="fc2", prune=0.5)
assert not torch.allclose(logits(s), with_new) and torch.equal(s.active_model.fc2.weight, w)
linked = logits(s)
assert s.links["fc2"] == {"scale": 0.5, "prune": 0.5, "cut": False, "bypass": False}
post("/models/ln/surgery/link", layer="fc2", cut=True)
assert torch.allclose(logits(s), logits(s)[0].expand(4, 1)), "cut arrow still carries the input"
post("/models/ln/undo")
assert torch.allclose(logits(s), linked)
post("/models/ln/surgery/link", layer="fc2", bypass=True)
assert not torch.allclose(logits(s), linked)
post("/models/ln/surgery/link", layer="fc2", scale=1.0, prune=0.0, cut=False, bypass=False)
assert not s.links and torch.allclose(logits(s), with_new)
post("/models/ln/surgery/link", status=400, layer="fc2", prune=2.0)
post("/models/ln/surgery/link", layer="fc3", scale=2.0, prune=0.25)
want = logits(s)
# the other views and the eval still work with an added layer
for url in ("/models/ln/graph?zoom=0", "/models/ln/graph?zoom=2&node=new1"):
    assert c.get(url).status_code == 200, url
post("/models/ln/surgery/dormancy", layer="new1", mode="hard_zero", indices=[1])
post("/models/ln/surgery/dormancy", layer="new1", mode="active", indices=[1])
assert torch.allclose(logits(s), want), "restoring an added layer's neuron failed"
post("/models/ln/trace/run")
post("/models/ln/eval")
# saved branches bring the layer and the arrow settings back
post("/models/ln/branches/commit", name="arrows")
post("/models/ln/branches/checkout", name="main")
assert s.layer_names == ["fc1", "fc2", "fc3"] and torch.allclose(logits(s), base)
post("/models/ln/branches/checkout", name="arrows")
assert s.layer_names == ["fc1", "new1", "fc2", "fc3"] and torch.allclose(logits(s), want)
# export behaves like the live model
export_matches("ln")
# the log replays on a fresh model
replay = load("ln2")
res = post("/models/ln2/script/run", script="\n".join(s.script_lines))
assert torch.allclose(logits(replay), want), res
post("/models/ln/surgery/layer/remove", name="new1")
assert s.layer_names == ["fc1", "fc2", "fc3"]
post("/models/ln/surgery/layer/remove", status=400, name="fc1")

# -------- the same on a causal LM (tiny GPT-2 from above), including its export --------
s = registry.sessions["t"]
def lm_logits():
    with torch.no_grad():
        return s.active_model(ids).logits
target = "transformer.h.1.attn.c_attn"
before = lm_logits()
post("/models/t/surgery/layer/insert", before=target)
assert torch.allclose(lm_logits(), before, atol=1e-6), "added layer changed a causal LM"
post("/models/t/surgery/link", layer=target, scale=1.5, prune=0.3)
post("/models/t/surgery/link", layer="transformer.h.0.mlp.c_proj", cut=True)
assert not torch.allclose(lm_logits(), before)
path = Path(post("/models/t/export", export_name="tinylinks")["path"])
code = (path / "infer.py").read_text(encoding="utf-8") + f"\nwith torch.no_grad():\n    torch.save(model(torch.tensor({ids.tolist()})).logits, 'out.pt')\n"
(path / "check.py").write_text(code, encoding="utf-8")
q = subprocess.run([sys.executable, "check.py"], cwd=path, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
assert q.returncode == 0, q.stderr[-800:]
assert torch.allclose(torch.load(path / "out.pt"), lm_logits(), atol=1e-5), "causal LM export differs"
post("/models/t/branches/commit", name="lmarrows")
want = lm_logits()
post("/models/t/branches/checkout", name="main")
post("/models/t/branches/checkout", name="lmarrows")
assert torch.allclose(lm_logits(), want, atol=1e-6), "causal LM branch differs"

# -------- neurons: inject, read and add --------
m = load("n")
with torch.no_grad():
    before = m.active_model(X).clone()
plain = post("/models/n/infer", values=[1, 0])
poked = post("/models/n/infer", values=[1, 0], inject=[{"layer": "fc2", "neuron": 0, "value": 5, "mode": "set"}],
             probe=[{"layer": "fc2", "neuron": 0}, {"layer": "fc1", "neuron": 1}])
assert poked["probes"][0]["value"] == 5 and poked["probes"][1]["value"] == plain["layers"]["fc1"]["values"][1]
assert post("/models/n/infer", values=[1, 0]) == plain, "injection must only affect its own run"
post("/models/n/infer", 400, values=[1, 0], probe=[{"layer": "fc2", "neuron": 6}])


def same_answers():
    with torch.no_grad():
        out = m.active_model(X)
    assert torch.allclose(out, before, atol=1e-6), (out, before)


post("/models/n/surgery/neurons/add", where="input")
post("/models/n/surgery/neurons/add", where="fc1", count=2)
post("/models/n/surgery/neurons/add", where="fc3")
same_answers()
g = c.get("/models/n/graph?zoom=0").json()
assert (g["new_inputs"], g["new_outputs"]) == (1, 1) and g["nodes"][0]["in_features"] == 3 and g["nodes"][1]["in_features"] == 8
assert g["samples"] and len(g["samples"][0]["values"]) == 3
grown = post("/models/n/infer", values=[1, 0, 1])
assert grown["outputs"] == plain["outputs"] and grown["extra_outputs"] == [0.0]
post("/models/n/infer", 400, values=[1, 0])
# wire the new input into a neuron: the answer for a non-zero value changes, built-in samples don't
post("/models/n/surgery/edit", layer="fc1", param="weight", index=[0, 2], value=3.0)
assert post("/models/n/infer", values=[1, 0, 1])["layers"]["fc1"]["values"][0] != post("/models/n/infer", values=[1, 0, 0])["layers"]["fc1"]["values"][0]
same_answers()
post("/models/n/surgery/edge", layer="fc1", out_idx=0, in_idx=2, mode="restore")
assert m.active_model.fc1.weight[0, 2] == 0
post("/models/n/surgery/dormancy", layer="fc1", indices=[6], mode="soft_mute")
post("/models/n/surgery/dormancy", layer="fc1", indices=[6], mode="active")
same_answers()
run_eval_diff(m)
export_path = Path(post("/models/n/export", export_name="n_pkg")["path"])
code = (export_path / "infer.py").read_text(encoding="utf-8") + "\ntorch.save(out, 'out.pt')\n"
(export_path / "check.py").write_text(code, encoding="utf-8")
subprocess.run([sys.executable, "check.py"], cwd=export_path, check=True, capture_output=True)
assert torch.load(export_path / "out.pt").shape[-1] == 2
post("/models/n/branches/commit", name="grown")
post("/models/n/undo")
post("/models/n/branches/checkout", name="main")
assert m.active_model.fc1.in_features == 2 and m.added_io() == (0, 0)
same_answers()
post("/models/n/branches/checkout", name="grown")
assert m.active_model.fc1.weight.shape == (8, 3) and m.added_io() == (1, 1)
same_answers()
post("/models/n/branches/checkout", name="main")
post("/models/n/script/run", script='session.add_neurons("input", 2)\nsession.add_neurons("fc3")')
assert m.added_io() == (2, 1)
same_answers()
post("/models/n/undo")
assert m.added_io() == (0, 0)

# together with an inserted layer and a physically sliced one
post("/models/n/surgery/layer/insert", before="fc2")
post("/models/n/surgery/dormancy", layer="fc2", indices=[0], mode="physical_slice")
with torch.no_grad():
    before = m.active_model(X).clone()
for where in ("input", "fc1", m.layer_names[1], "fc2", "fc3"):
    post("/models/n/surgery/neurons/add", where=where)
    same_answers()
post("/models/n/branches/commit", name="mixed")
post("/models/n/branches/checkout", name="main")
post("/models/n/branches/checkout", name="mixed")
same_answers()
run_eval_diff(m)

# refusals
post("/models/n/surgery/neurons/add", 400, where="nope")
post("/models/n/surgery/neurons/add", 400, where="fc1", count=99)
post("/models/t/surgery/neurons/add", 400, where="input")

# -------- CNN, LSTM and GRU --------
def export_output(mid):
    """Runs the exported infer.py on the model's own samples."""
    path = Path(post(f"/models/{mid}/export", export_name=mid + "_pkg")["path"])
    code = (path / "infer.py").read_text(encoding="utf-8").replace(
        'sample = torch.zeros(tuple(cfg["input_shape"]), dtype=dt)', 'sample = torch.load("x.pt")'
    ) + "\ntorch.save(out, 'out.pt')\n"
    (path / "check.py").write_text(code, encoding="utf-8")
    torch.save(registry.sessions[mid].meta["eval_inputs"], path / "x.pt")
    subprocess.run([sys.executable, "check.py"], cwd=path, check=True, capture_output=True)
    return torch.load(path / "out.pt")


for key, layer, unit in (("cnn_shapes", "conv2", 5), ("lstm_recall", "lstm", 3), ("gru_recall", "gru", 3)):
    m = load(key, key)
    x, y = m.meta["eval_inputs"], m.meta["eval_targets"]
    with torch.no_grad():
        clean = m.active_model(x).clone()
    assert (clean.argmax(1) == y).all(), (key, "demo should solve its task")
    state = {k: v.clone() for k, v in m.active_model.state_dict().items()}
    values = x[0].flatten().tolist()
    plain = post(f"/models/{key}/infer", values=values)

    def unit_output():
        seen = []
        h = m.active_model.get_submodule(layer).register_forward_hook(
            lambda _m, _i, o: seen.append((o[0] if isinstance(o, tuple) else o).detach()))
        with torch.no_grad():
            out = m.active_model(x)
        h.remove()
        t = seen[-1]
        return out, (t[:, unit] if key == "cnn_shapes" else t[..., unit])

    post(f"/models/{key}/surgery/dormancy", layer=layer, indices=[unit], mode="soft_mute")
    out, silent = unit_output()
    assert silent.abs().max() == 0, (key, "muted neuron must output zero")
    assert torch.allclose(export_output(key), out, atol=1e-5), (key, "export must include the mute")
    assert post(f"/models/{key}/infer", values=values)["layers"][layer]["values"][unit] == 0
    post(f"/models/{key}/surgery/dormancy", layer=layer, indices=[unit], mode="active")
    with torch.no_grad():
        assert torch.equal(m.active_model(x), clean)

    post(f"/models/{key}/surgery/dormancy", layer=layer, indices=[unit], mode="hard_zero")
    assert unit_output()[1].abs().max() == 0
    assert m.active_model.state_dict().keys() == state.keys()
    post(f"/models/{key}/branches/commit", name="zeroed")
    with torch.no_grad():
        zeroed = m.active_model(x).clone()
    assert post(f"/models/{key}/eval")["weight_diagnostics"]["total_l2_delta"] > 0
    post(f"/models/{key}/surgery/dormancy", layer=layer, indices=[unit], mode="active")
    assert all(torch.equal(v, state[k]) for k, v in m.active_model.state_dict().items()), (key, "restore must be exact")
    post(f"/models/{key}/branches/checkout", name="zeroed")
    with torch.no_grad():
        assert torch.allclose(m.active_model(x), zeroed, atol=1e-5)
    post(f"/models/{key}/branches/checkout", name="main")
    post(f"/models/{key}/surgery/dormancy", layer=layer, indices=[unit], mode="soft_mute")
    post(f"/models/{key}/undo")
    with torch.no_grad():
        assert torch.equal(m.active_model(x), clean)

    probed = post(f"/models/{key}/infer", values=values, probe=[{"layer": layer, "neuron": unit}],
                  inject=[{"layer": layer, "neuron": unit, "value": 7, "mode": "set"}])
    assert probed["probes"][0]["value"] == 7
    assert post(f"/models/{key}/infer", values=values) == plain

    # only Linear layers can be rewired or resized; each refusal explains itself
    for url, body in (
        ("surgery/dormancy", {"layer": layer, "neuron_indices": [0], "mode": "physical_slice"}),
        ("surgery/edge", {"layer": layer, "out_idx": 0, "in_idx": 0, "mode": "soft_mute"}),
        ("surgery/edit", {"layer": layer, "param": "weight", "index": [0, 0], "value": 1}),
        ("surgery/link", {"layer": layer, "scale": 2}),
        ("surgery/layer/insert", {"before": layer}),
        ("surgery/neurons/add", {"where": layer}),
        ("precision", {"layer": layer, "precision": "INT8"}),
        ("trace/sae", {"layer": layer}),
        ("trace/circuit", {}),
    ):
        said = c.post(f"/models/{key}/{url}", json=body)
        assert said.status_code == 400 and "Linear" in said.text, (key, url, said.status_code, said.text)
    assert m.active_model.state_dict().keys() == state.keys()
    with torch.no_grad():
        assert torch.equal(m.active_model(x), clean), (key, "a refused action must change nothing")
    post(f"/models/{key}/surgery/neurons/add", where="head")  # the Linear output can still grow
    with torch.no_grad():
        assert torch.allclose(m.active_model(x), clean)

# a sign flip is a real change even though the strength view looks the same
m = load("flip", "cnn_shapes")
m.active_model.conv1.weight.data.neg_()
assert post("/models/flip/eval")["weight_diagnostics"]["total_l2_delta"] > 0
# -------- attention heads and blocks (tiny GPT-2 and tiny Llama) --------
from transformers import LlamaConfig, LlamaForCausalLM

llama = os.path.join(TMP, "tinyllama")
PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>").save_pretrained(llama)
LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1, eos_token_id=0, bos_token_id=0)).save_pretrained(llama)
for mid, folder in (("bg", d), ("bl", llama)):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    ids = s.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

    def logits():
        with torch.no_grad():
            return s.active_model(ids).logits

    clean = logits()
    info = c.get(f"/models/{mid}/blocks").json()
    assert [b["heads"] for b in info["blocks"]] == [2, 2], info

    post(f"/models/{mid}/blocks/set", block=0, head=1, scale=0.0)
    off = logits()
    assert not torch.allclose(off, clean), "switching a head off must change the output"
    # the same thing done by hand: zero that head's columns in the output projection
    from app.engine import llm
    proj = llm.find_blocks(s.base_model)[0].proj
    weight = proj.weight.detach().clone()
    with torch.no_grad():
        if proj.__class__.__name__ == "Conv1D":
            proj.weight[8:16] = 0
        else:
            proj.weight[:, 8:16] = 0
        by_hand = s.base_model(ids).logits
        proj.weight.copy_(weight)
    assert torch.allclose(off, by_hand, atol=1e-6), "only that head's contribution may be removed"

    post(f"/models/{mid}/blocks/set", block=1, skip=True)
    both = logits()
    assert not torch.allclose(both, off)
    post(f"/models/{mid}/branches/commit", name="cut")
    post(f"/models/{mid}/blocks/set", block=1, skip=False)
    post(f"/models/{mid}/blocks/set", block=0, head=1, scale=1.0)
    assert torch.equal(logits(), clean) and s.blocks == {}
    post(f"/models/{mid}/branches/checkout", name="cut")
    assert torch.allclose(logits(), both), "branch reload"
    post(f"/models/{mid}/blocks/set", block=1, skip=False)
    post(f"/models/{mid}/undo")
    assert torch.allclose(logits(), both), "undo"

    path = Path(post(f"/models/{mid}/export", export_name=f"blocks_{mid}")["path"])
    q = subprocess.run([sys.executable, "infer.py"], cwd=path, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert q.returncode == 0, q.stderr[-800:]
    want = s.tokenizer.decode(s.active_model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=s.tokenizer.pad_token_id)[0], skip_special_tokens=True)
    with torch.no_grad():
        ids2 = s.tokenizer(s.meta["default_prompt"], return_tensors="pt")["input_ids"]
    assert f"Output: {want}" in q.stdout, (want, q.stdout)

    now = logits()
    seen = post(f"/models/{mid}/blocks/scan", prompt="The capital of France is")
    assert len(seen["heads"]) == 2 and len(seen["heads"][0]) == 2 and len(seen["blocks"]) == 2
    assert abs(seen["heads"][0][1]) < 1e-6, "an already switched-off head has no effect"
    assert torch.equal(logits(), now), "a scan must change nothing"
    said = post(f"/models/{mid}/blocks/generate", prompt="Hello world", max_new_tokens=5)
    assert {"before", "after", "next"} <= set(said) and torch.equal(logits(), now)
    for bad in ({"block": 9, "skip": True}, {"block": 0, "head": 7, "scale": 0.0}, {"block": 0, "head": 0}):
        post(f"/models/{mid}/blocks/set", status=400, **bad)

# -------- architecture surgery --------
def exported_says(s, mid, name):
    path = Path(post(f"/models/{mid}/export", export_name=name)["path"])
    q = subprocess.run([sys.executable, "infer.py"], cwd=path, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert q.returncode == 0, q.stderr[-1500:]
    ids = s.tokenizer(s.meta["default_prompt"], return_tensors="pt")["input_ids"]
    want = s.tokenizer.decode(s.active_model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=s.tokenizer.pad_token_id)[0], skip_special_tokens=True)
    assert f"Output: {want}" in q.stdout, (name, want, q.stdout)


for mid, folder, kinds_ok in (("ag", d, ("block", "adapter", "head", "lstm", "gru")),
                              ("al", llama, ("block", "adapter", "lstm", "gru"))):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    ids = s.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

    def logits():
        with torch.no_grad():
            return s.active_model(ids).logits

    clean = logits()
    names = list(s.layer_names)
    for i, kind in enumerate(kinds_ok):
        part = post(f"/models/{mid}/blocks/add", block=i % 2, type=kind)
        assert torch.allclose(logits(), clean, atol=1e-6), (mid, kind, "adding a part must change nothing")
    post(f"/models/{mid}/blocks/widen", block=0, count=4)
    assert torch.allclose(logits(), clean, atol=1e-6), "widening must change nothing"
    assert s.layer_names == names, "added parts must not rename or renumber layers"
    assert c.get(f"/models/{mid}/blocks").json()["blocks"][0]["mlp_size"] > c.get(f"/models/{mid}/blocks").json()["blocks"][1]["mlp_size"]

    for spec in list(s.additions):
        if spec["type"] in ("lstm", "gru"):  # random weights: off until turned up
            post(f"/models/{mid}/blocks/strength", id=spec["id"], strength=1.0)
    changed = logits()
    assert not torch.allclose(changed, clean), "a recurrent branch turned up must change the output"

    # generation must equal a plain loop over the whole text, i.e. no stale cache
    grown = ids
    for _ in range(4):
        with torch.no_grad():
            grown = torch.cat([grown, s.active_model(grown, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)], 1)
    made = s.active_model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=s.tokenizer.pad_token_id)
    assert torch.equal(made[:, :grown.shape[1]], grown), (made, grown)

    post(f"/models/{mid}/branches/commit", name="grown")
    exported_says(s, mid, f"parts_{mid}")
    # the script log replays these edits on a fresh copy
    post(f"/models/{mid}/blocks/set", block=1, head=0, scale=0.5)
    log = "\n".join(s.script_lines)
    again = load(mid + "r", key=folder, source_type="huggingface", local_files_only=True)
    res = post(f"/models/{mid}r/script/run", script=log)
    with torch.no_grad():
        assert torch.allclose(again.active_model(ids).logits, logits()), ("replay", res, log)
    post(f"/models/{mid}/blocks/set", block=1, head=0, scale=1.0)

    for spec in list(s.additions):
        post(f"/models/{mid}/blocks/remove", id=spec["id"])
    assert not s.additions and s.active_model.generation_config.use_cache == s.base_model.generation_config.use_cache
    assert torch.allclose(logits(), clean, atol=1e-6)
    post(f"/models/{mid}/undo")
    assert len(s.additions) == 1
    post(f"/models/{mid}/branches/checkout", name="grown")
    assert torch.allclose(logits(), changed), "branch reload"
    post(f"/models/{mid}/eval")
    for bad in ({"block": 0, "type": "nope"}, {"block": 7, "type": "block"}):
        post(f"/models/{mid}/blocks/add", status=400, **bad)
    post(f"/models/{mid}/blocks/widen", status=400, block=0, count=200)
post("/models/al/blocks/add", status=400, block=0, type="head")

# -------- change a fact --------
# the models above are so flat that no word can get much above chance; these are livelier
sharp = {}
for name, cls, config in (
    ("sharpgpt2", GPT2LMHeadModel, GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2, n_positions=64, initializer_range=0.4, eos_token_id=0, bos_token_id=0)),
    ("sharpllama", LlamaForCausalLM, LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, initializer_range=0.4, eos_token_id=0, bos_token_id=0)),
):
    sharp[name] = os.path.join(TMP, name)
    PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>").save_pretrained(sharp[name])
    torch.manual_seed(0)
    cls(config).save_pretrained(sharp[name])

for mid, folder in (("fg", sharp["sharpgpt2"]), ("fl", sharp["sharpllama"])):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    state = {k: v.clone() for k, v in s.active_model.state_dict().items()}
    said = post(f"/models/{mid}/blocks/fact", prompt="The capital of France is", answer="Hello")
    assert said["after"] > 0.6 and said["after"] > 2 * said["before"], said
    assert len(said["controls"]) == 6, said
    changed = [k for k, v in s.active_model.state_dict().items() if not torch.equal(v, state[k])]
    assert len(changed) == 1 and ("mlp.c_proj" in changed[0] or "down_proj" in changed[0]), changed
    edit = s.active_model.state_dict()[changed[0]] - state[changed[0]]
    assert torch.linalg.matrix_rank(edit.double(), tol=1e-5 * float(edit.abs().max())) == 1, "rank-one change"
    post(f"/models/{mid}/branches/commit", name="fact")
    edited = s.active_model.state_dict()[changed[0]].clone()
    post(f"/models/{mid}/undo")
    assert torch.equal(s.active_model.state_dict()[changed[0]], state[changed[0]]), "undo"
    post(f"/models/{mid}/branches/checkout", name="fact")
    assert torch.allclose(s.active_model.state_dict()[changed[0]], edited), "branch reload"
    post(f"/models/{mid}/blocks/fact", status=400, prompt="The", answer="   ")
    post(f"/models/{mid}/blocks/fact", status=400, prompt="The", answer="Hello", block=9)

# -------- teach it (LoRA, or the added parts) --------
lines = ["The capital of France is Hello", "Hello world is The capital"]
for mid, folder in (("tg", sharp["sharpgpt2"]), ("tl", sharp["sharpllama"])):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    ids = s.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

    def logits():
        with torch.no_grad():
            return s.active_model(ids).logits

    clean = logits()
    base_state = {k: v.clone() for k, v in s.active_model.state_dict().items()}
    first = post(f"/models/{mid}/blocks/teach", examples=lines, steps=10)
    later = post(f"/models/{mid}/blocks/teach", examples=lines, steps=30, resume=True)
    assert later["loss_after"] < first["loss_before"] - 0.3, (first, later)
    assert len(s.undo_stack) == 1, "one training run is one undo step"
    assert all(torch.equal(v, base_state[k]) for k, v in s.active_model.state_dict().items()), "the model's own weights stay"
    taught = logits()
    assert c.get(f"/models/{mid}/blocks").json()["lora"]["trained"] == 40
    post(f"/models/{mid}/branches/commit", name="taught")
    log = "\n".join(s.script_lines)
    post(f"/models/{mid}/blocks/strength", id="lora", strength=0.0)
    assert torch.allclose(logits(), clean, atol=1e-6), "switched off means the original answers"
    post(f"/models/{mid}/undo")
    assert torch.allclose(logits(), taught)
    post(f"/models/{mid}/undo")
    assert torch.allclose(logits(), clean, atol=1e-6) and not s.additions, "undoing the run removes the add-on"
    post(f"/models/{mid}/branches/checkout", name="taught")
    assert torch.allclose(logits(), taught), "trained weights come back from a branch"
    exported_says(s, mid, f"taught_{mid}")
    again = load(mid + "r", key=folder, source_type="huggingface", local_files_only=True)
    post(f"/models/{mid}r/script/run", script=log)
    with torch.no_grad():
        assert torch.allclose(again.active_model(ids).logits, taught, atol=1e-4), "replay"
    # once the examples are learned, more training does nothing
    from app.engine import teach
    teach.LEARNED, keep = 100.0, teach.LEARNED
    idle = post(f"/models/{mid}/blocks/teach", examples=lines, steps=5)
    assert idle["steps"] == 0 and idle["learned"], idle
    teach.LEARNED = keep
    post(f"/models/{mid}/undo")

    # holding the control sentences keeps them much closer to what they were
    def moved(strength):
        teach.KEEP, held = strength, teach.KEEP
        post(f"/models/{mid}/blocks/remove", id="lora")
        post(f"/models/{mid}/blocks/teach", examples=lines, steps=100)
        teach.KEEP = held
        from app.engine.facts import CONTROLS
        total = 0.0
        with torch.no_grad():
            for text in CONTROLS:
                t = s.tokenizer(text, return_tensors="pt")["input_ids"]
                was = s.base_model(t).logits.log_softmax(-1)
                total += float((was.exp() * (was - s.active_model(t).logits.log_softmax(-1))).sum(-1).mean())
        return total

    free, held = moved(0.0), moved(teach.KEEP)
    assert held < free * 0.7, ("controls must be held", held, free)

    # a removed add-on starts fresh the next time
    post(f"/models/{mid}/blocks/remove", id="lora")
    assert torch.allclose(logits(), clean, atol=1e-6)
    fresh = post(f"/models/{mid}/blocks/teach", examples=lines, steps=1)
    assert abs(fresh["loss_before"] - first["loss_before"]) < 1e-5, (fresh, first)
    # training the added parts instead
    post(f"/models/{mid}/blocks/remove", id="lora")
    post(f"/models/{mid}/blocks/teach", status=400, examples=lines, target="parts")
    for kind in ("adapter", "block", "lstm"):
        post(f"/models/{mid}/blocks/add", block=0, type=kind)
    made = post(f"/models/{mid}/blocks/teach", examples=lines, steps=30, target="parts")
    assert made["loss_after"] < made["loss_before"], made
    assert all(a["strength"] == 1.0 and a["trained"] == 30 for a in s.additions), s.additions
    post(f"/models/{mid}/blocks/teach", status=400, examples=["x"], steps=1)
    post(f"/models/{mid}/blocks/remove", id=s.additions[0]["id"])
    post(f"/models/{mid}/blocks/teach", status=400, examples=lines, target="parts", resume=True)

# -------- move, copy and delete blocks --------
three = {}
for name, cls, config in (
    ("three_gpt2", GPT2LMHeadModel, GPT2Config(vocab_size=32, n_embd=16, n_layer=3, n_head=2, n_positions=64, initializer_range=0.4, eos_token_id=0, bos_token_id=0)),
    ("three_llama", LlamaForCausalLM, LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, initializer_range=0.4, eos_token_id=0, bos_token_id=0)),
):
    three[name] = os.path.join(TMP, name)
    PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>").save_pretrained(three[name])
    torch.manual_seed(1)
    cls(config).save_pretrained(three[name])

for mid, folder in (("mg", three["three_gpt2"]), ("ml", three["three_llama"])):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    ids = s.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

    def logits():
        with torch.no_grad():
            return s.active_model(ids).logits

    def size():
        return sum(p.numel() for p in s.active_model.parameters())

    clean, full = logits(), size()
    post(f"/models/{mid}/blocks/set", block=2, head=1, scale=0.0)
    post(f"/models/{mid}/blocks/add", block=1, type="adapter")
    post(f"/models/{mid}/blocks/set", block=2, head=1, scale=1.0)
    post(f"/models/{mid}/blocks/layout", order=[1, 0, 2])
    swapped = logits()
    assert not torch.allclose(swapped, clean), "reordering blocks must change the output"
    assert s.additions[0]["block"] == 0, "an added part follows its block"
    with torch.no_grad():  # the same order built by hand
        from app.engine import llm
        hand = copy.deepcopy(s.base_model)
        llm.set_layout(hand, [1, 0, 2])
        assert torch.allclose(hand(ids).logits, swapped, atol=1e-6)
    post(f"/models/{mid}/blocks/layout", order=[0, 1, 2, 2])
    assert size() > full and len(c.get(f"/models/{mid}/blocks").json()["blocks"]) == 4
    post(f"/models/{mid}/blocks/layout", order=[1, 2, 3])
    assert not s.additions, "deleting a block drops its parts"
    post(f"/models/{mid}/blocks/layout", order=[0, 2])
    assert size() < full, "deleting must make the model smaller"
    assert [b["origin"] for b in c.get(f"/models/{mid}/blocks").json()["blocks"]] == [0, 2]
    assert not any(n.startswith(("transformer.h.2.", "model.layers.2.")) for n in s.layer_names)
    small = logits()
    post(f"/models/{mid}/eval")
    post(f"/models/{mid}/trace/run")
    made = post(f"/models/{mid}/blocks/generate", prompt="Hello world", max_new_tokens=4)
    assert "after" in made
    post(f"/models/{mid}/branches/commit", name="small")
    exported_says(s, mid, f"layout_{mid}")
    log = "\n".join(s.script_lines)
    again = load(mid + "r", key=folder, source_type="huggingface", local_files_only=True)
    res = post(f"/models/{mid}r/script/run", script=log)
    with torch.no_grad():
        assert torch.allclose(again.active_model(ids).logits, small, atol=1e-6), ("replay", res)
    post(f"/models/{mid}/undo")
    assert len(s.additions) == 0 and len(c.get(f"/models/{mid}/blocks").json()["blocks"]) == 3
    post(f"/models/{mid}/branches/checkout", name="small")
    assert torch.allclose(logits(), small, atol=1e-6), "branch reload"
    for bad in ([], [0, 9], [0, 1], [0] * 7):
        post(f"/models/{mid}/blocks/layout", status=422 if not bad else 400, order=bad)
    post(f"/models/{mid}/blocks/teach", examples=["The capital of France is Hello"], steps=1)
    post(f"/models/{mid}/blocks/layout", status=400, order=[1, 0])

# -------- switches inside a block --------
for mid, folder, norms, attn_name in (("wg", three["three_gpt2"], ["ln_1", "ln_2"], "attn"),
                                      ("wl", three["three_llama"], ["input_layernorm", "post_attention_layernorm"], "self_attn")):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    ids = s.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

    def logits():
        with torch.no_grad():
            return s.active_model(ids).logits

    clean = logits()
    info = c.get(f"/models/{mid}/blocks").json()["blocks"][0]
    assert info["norms"] == norms and info["has_mlp"] and info["has_activation"], info
    seen = []
    changes = [dict(attention=False), dict(mlp=False), dict(norm=norms[0], norm_on=False), dict(activation="tanh")]
    undone = [dict(attention=True), dict(mlp=True), dict(norm=norms[0], norm_on=True), dict(activation="original")]
    for on, off in zip(changes, undone):
        post(f"/models/{mid}/blocks/set", block=1, **on)
        seen.append(logits())
        assert not torch.allclose(seen[-1], clean), (mid, on, "must change the output")
        post(f"/models/{mid}/blocks/set", block=1, **off)
        assert torch.equal(logits(), clean) and s.blocks == {}, (mid, off)
    assert not torch.allclose(seen[0], seen[1])
    for change in changes:
        post(f"/models/{mid}/blocks/set", block=1, **change)
    mixed = logits()
    post(f"/models/{mid}/branches/commit", name="switched")
    exported_says(s, mid, f"switch_{mid}")
    again = load(mid + "r", key=folder, source_type="huggingface", local_files_only=True)
    post(f"/models/{mid}r/script/run", script="\n".join(s.script_lines))
    with torch.no_grad():
        assert torch.allclose(again.active_model(ids).logits, mixed, atol=1e-6), "replay"
    post(f"/models/{mid}/blocks/layout", order=[1, 0, 2])
    assert list(s.blocks) == ["0"], "switches follow their block"
    post(f"/models/{mid}/branches/checkout", name="switched")
    assert torch.allclose(logits(), mixed), "branch reload"
    for bad in (dict(norm="nope", norm_on=False), dict(activation="swish"), dict(norm=norms[0])):
        post(f"/models/{mid}/blocks/set", status=400, block=0, **bad)

# -------- replace attention or the MLP, with an LSTM, a GRU or your own code --------
AVERAGE = """
class Part(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width, width)

    def forward(self, x):
        counts = torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
        return self.mix(x.cumsum(1) / counts)
"""
for mid, folder in (("pg", three["three_gpt2"]), ("pl", three["three_llama"])):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    ids = s.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

    def logits():
        with torch.no_grad():
            return s.active_model(ids).logits

    clean = logits()
    for block, target, using in ((0, "attn", "lstm"), (1, "mlp", "gru"), (2, "attn", "code")):
        made = post(f"/models/{mid}/blocks/add", block=block, type="replace", target=target, using=using,
                    code=AVERAGE if using == "code" else None)
        assert made["strength"] == 0 and torch.equal(logits(), clean), "a replacement starts switched out"
        post(f"/models/{mid}/blocks/strength", id=made["id"], strength=1.0)
        assert not torch.allclose(logits(), clean), (mid, target, using)
        post(f"/models/{mid}/blocks/strength", id=made["id"], strength=0.0)
    post(f"/models/{mid}/blocks/add", status=400, block=0, type="replace", target="attn", using="gru")
    post(f"/models/{mid}/blocks/strength", status=400, id="a1", strength=2.0)

    # learning to imitate brings it closer to the original
    first = post(f"/models/{mid}/blocks/teach", examples=lines, steps=20, target="imitate", part="a1")
    later = post(f"/models/{mid}/blocks/teach", examples=lines, steps=100, target="imitate", part="a1", resume=True)
    assert later["loss_after"] < 0.5 * first["loss_before"], (first, later)
    assert s.additions[0]["strength"] == 1.0 and s.additions[0]["trained"] == first["steps"] + later["steps"], s.additions
    copied = logits()
    post(f"/models/{mid}/blocks/teach", status=400, examples=lines, target="imitate", part="zz")

    # your own code: trains, saves, replays and exports like the rest
    post(f"/models/{mid}/blocks/teach", examples=lines, steps=10, target="imitate", part="a3")
    post(f"/models/{mid}/blocks/add", block=0, type="code", code=AVERAGE)
    post(f"/models/{mid}/blocks/strength", id="a4", strength=0.5)
    mine = logits()
    assert not torch.allclose(mine, copied)
    post(f"/models/{mid}/branches/commit", name="replaced")
    exported_says(s, mid, f"replaced_{mid}")
    again = load(mid + "r", key=folder, source_type="huggingface", local_files_only=True)
    res = post(f"/models/{mid}r/script/run", script="\n".join(s.script_lines))
    with torch.no_grad():
        assert torch.allclose(again.active_model(ids).logits, mine, atol=1e-3), ("replay", res)
    post(f"/models/{mid}/blocks/layout", order=[2, 1, 0])
    assert [a["block"] for a in s.additions] == [2, 1, 0, 2], s.additions
    post(f"/models/{mid}/branches/checkout", name="replaced")
    assert torch.allclose(logits(), mine), "branch reload"

# code that must be refused, and code that looks ahead is flagged
s = load("pc", key=three["three_gpt2"], source_type="huggingface", local_files_only=True)
good = "class Part(nn.Module):\n    def __init__(self, width):\n        super().__init__()\n    def forward(self, x):\n        return "
for code, why in (("import os\n" + good + "x", "Disallowed"), (good + "x.sum(-1)", "same shape"),
                  (good + "x / 0 * 0", "NaN"), (good + "undefined_name", "failed"),
                  ("x = 1", "Name your class"), ("class Part(", "SyntaxError"), ("", "Write the code")):
    r = c.post("/models/pc/blocks/add", json={"block": 0, "type": "code", "code": code})
    assert r.status_code == 400 and why in r.text, (code, r.text)
assert not s.additions and not s.undo_stack
assert "after it" in post("/models/pc/blocks/add", block=0, type="code", code=good + "x.flip(1)")["warning"]
assert "warning" not in post("/models/pc/blocks/add", block=1, type="code", code=good + "x * 2")
post("/models/pc/blocks/teach", status=400, examples=lines, target="parts")  # no weights to train

# -------- change the model's sizes --------
for mid, folder in (("zg", three["three_gpt2"]), ("zl", three["three_llama"])):
    s = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    ids = s.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

    def logits():
        with torch.no_grad():
            return s.active_model(ids).logits

    def size():
        return sum(p.numel() for p in s.active_model.parameters())

    def now():
        return c.get(f"/models/{mid}/blocks").json()["sizes"]

    clean, full, was = logits(), size(), now()
    post(f"/models/{mid}/blocks/resize", context=128)
    assert now()["context"] == 128 and torch.allclose(logits(), clean, atol=1e-6), "a longer context keeps old answers"
    post(f"/models/{mid}/blocks/resize", words=["Zorb"])
    assert s.tokenizer("Zorb")["input_ids"] != s.base_tokenizer("Zorb")["input_ids"] and now()["vocab"] >= was["vocab"]
    post(f"/models/{mid}/blocks/resize", mlp=was["mlp"] + 16)
    assert now()["mlp"] == was["mlp"] + 16 and size() > full
    post(f"/models/{mid}/blocks/resize", hidden=24, heads=4)
    assert (now()["hidden"], now()["heads"]) == (24, 4) and not torch.allclose(logits()[..., :32], clean[..., :32])
    wide = logits()
    said = post(f"/models/{mid}/blocks/generate", prompt="Hello Zorb world", max_new_tokens=3)
    assert "after" in said
    post(f"/models/{mid}/eval")
    post(f"/models/{mid}/trace/run")
    post(f"/models/{mid}/blocks/layout", order=[0, 2])
    short = logits()
    post(f"/models/{mid}/branches/commit", name="resized")
    exported_says(s, mid, f"resized_{mid}")
    again = load(mid + "r", key=folder, source_type="huggingface", local_files_only=True)
    res = post(f"/models/{mid}r/script/run", script="\n".join(s.script_lines))
    with torch.no_grad():
        assert torch.allclose(again.active_model(ids).logits, short, atol=1e-5), ("replay", res)
    for _ in range(5):
        post(f"/models/{mid}/undo")
    assert torch.equal(logits(), clean) and now() == was and s.tokenizer is s.base_tokenizer, "undo"
    post(f"/models/{mid}/branches/checkout", name="resized")
    assert torch.allclose(logits(), short, atol=1e-6) and "Zorb" in s.tokenizer.get_vocab(), "branch reload"
    # parts and switches work on the resized model, and block sizes changes
    post(f"/models/{mid}/blocks/add", block=0, type="replace", target="attn", using="gru")
    post(f"/models/{mid}/blocks/resize", status=400, hidden=32)
    post(f"/models/{mid}/blocks/remove", id=s.additions[0]["id"])
    for bad in (dict(hidden=25), dict(hidden=4000), dict(context=4), dict(words=["The"]), dict(words=[" "]), dict()):
        post(f"/models/{mid}/blocks/resize", status=400, **bad)
    post(f"/models/{mid}/blocks/widen", block=0, count=2)
    post(f"/models/{mid}/blocks/resize", status=400, context=96)

    # words beyond the model's spare rows start as the average word
    t = load(mid + "w", key=folder, source_type="huggingface", local_files_only=True)
    old = t.active_model.get_input_embeddings().weight.detach().clone()
    for batch in range(2):
        post(f"/models/{mid}w/blocks/resize", words=[f"w{batch}_{i}" for i in range(20)])
    new = t.active_model.get_input_embeddings().weight
    assert len(new) > len(old) and torch.allclose(new[len(old):], old.mean(0).expand(len(new) - len(old), -1), atol=1e-3)

# -------- honest measurement (from the review) --------
assert TestClient(app).get("/models").status_code == 401, "calls without the token are refused"
assert TestClient(app).get("/health").status_code == 200

s = load("hm", key=sharp["sharpgpt2"], source_type="huggingface", local_files_only=True)
checks = c.get("/models/hm/checks").json()["prompts"]
from app.engine.facts import CHECKS, CONTROLS
assert checks == list(CHECKS) and not set(CHECKS) & set(CONTROLS), "check sentences are held out from the controls"
post("/models/hm/checks", status=422, prompts=[])
post("/models/hm/checks", prompts=["The capital of France is", "Hello world"])
assert post("/models/hm/eval")["output_diff"]["n_prompts"] == 2, "impact is measured on every check sentence"

said = post("/models/hm/blocks/fact", prompt="The capital of France is", answer="Hello", subject="France",
            rewordings=["France capital is"])
assert said["subject"] == "France" and said["neighbours"] and said["rewordings"], said
assert not any(n["answer_after"] > max(0.1, 3 * n["answer_before"]) for n in said["neighbours"]), "no leak to other subjects"
assert len(said["kept_subjects"]) == 26 and not {n["prompt"] for n in said["neighbours"]} & {
    f"The capital of {k} is" for k in said["kept_subjects"]}, "subjects trained on are never the ones measured"
post("/models/hm/undo")
post("/models/hm/blocks/fact", status=400, prompt="The capital of France is", answer="Hello", subject="France",
     train_on=["Its capital is"])
assert post("/models/hm/blocks/fact", prompt="The capital of France is", answer="Hello", subject="France",
            train_on=["France has the capital"])["after"] > 0
assert [c["prompt"] for c in said["checks"]] == ["Hello world"], "the edited prompt is not its own check"
from app.engine import llm
assert said["block"] < len(llm.find_blocks(s.active_model)) - 1 and said["after"] > said["before"], (said["block"], said["before"], said["after"], said["steps"], len(llm.find_blocks(s.active_model)))
post("/models/hm/undo")
post("/models/hm/blocks/fact", status=400, prompt="The capital of France is", answer="Hello", subject="Spain")
assert "No subject" in post("/models/hm/blocks/fact", prompt="The capital of France is", answer="Hello")["warnings"][0]
post("/models/hm/undo")

post("/models/hm/trace/patch", status=400, clean_prompt="The capital is", corrupted_prompt="The capital of France is")
p = post("/models/hm/trace/patch", clean_prompt="The capital of France is", corrupted_prompt="The capital of Hello is",
         clean_answer="Hello", corrupted_answer="world", pairs=[["Hello world is", "Hello capital is"]], positions="last")
assert p["context"]["answers_from"] == "given" and p["pairs"]["n"] == 2 and p["positions"] == "last", p
assert p["pairs"]["best_layer"]["layer"] != s.layer_names[-1], "the output layer is not ranked"
assert p["neurons_tested"]["picked_by"] != "the first ones", p["neurons_tested"]

before = {k: v.clone() for k, v in s.active_model.state_dict().items()}
for ablation in ("zero", "mean"):
    ci = post("/models/hm/trace/circuit", answer="Hello", ablation=ablation)
    assert "random_baseline" in ci and ci["held_out"]["n"] == 1 and ci["ablation"] == ablation, ci
task = post("/models/hm/trace/circuit", ablation="mean",
            prompts=["The capital of Paris is", "France is", "The capital is", "Paris of France is", "Hello is"])
assert task["n_prompts"] == 5 and task["held_out"] == {**task["held_out"], "n": 1, "kind": "held-out prompts of the task"}, task
assert all(torch.equal(v, before[k]) for k, v in s.active_model.state_dict().items()), "circuit restores weights"
sae = post("/models/hm/trace/sae", layer=s.layer_names[2])
assert sae["latent_dim"] <= sae["train_samples"] and sae["warning"], sae

lesson = post("/models/hm/blocks/teach", examples=["The capital of France is Hello"], steps=5,
              test_examples=["Hello world is The capital"])
assert lesson["test_loss_after"] is not None and lesson["held_out_kl"] is not None, lesson
post("/models/hm/undo")

# a change that fails part-way is rolled back
from app.engine.architect import undoable
w = s.active_model.lm_head.weight
depth, keep_w = len(s.undo_stack), w.detach().clone()
try:
    with undoable(s):
        s.active_model.lm_head.weight.data.add_(1.0)
        raise ValueError("boom")
except ValueError:
    pass
assert torch.equal(s.active_model.lm_head.weight, keep_w) and len(s.undo_stack) == depth, "failed change rolled back"

# circuits on models past 500k weights (the sampled quantile used to crash)
big = os.path.join(TMP, "biggpt2")
PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>").save_pretrained(big)
torch.manual_seed(0)
GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=128, n_layer=4, n_head=2, n_positions=64, eos_token_id=0,
                           bos_token_id=0)).save_pretrained(big)
load("bigc", key=big, source_type="huggingface", local_files_only=True)
assert post("/models/bigc/trace/circuit")["total_edges"] > 500_000

# merging warns when the weights cannot line up
from app.engine.merger import check_merge_compatibility
from app.models.toy import XORMLP
twin = check_merge_compatibility({"a": registry.sessions["s"].active_model, "b": copy.deepcopy(registry.sessions["s"].active_model)})
assert "same weights" in twin["warning"], twin
torch.manual_seed(7)
assert "separately trained" in check_merge_compatibility({"a": XORMLP(), "b": XORMLP()})["warning"]

# unload, the experiment log, GPU memory in health
assert c.delete("/models/bigc").status_code == 200 and "bigc" not in registry.sessions
assert c.delete("/models/bigc").status_code == 404
log = c.get("/experiments", params={"model_id": "hm"}).json()["experiments"]
assert log and all(r["model_id"] == "hm" for r in log) and any(r["path"] == "/models/hm/blocks/fact" for r in log)
assert "## " in c.get("/experiments/report").json()["markdown"]
assert "gpu" in c.get("/health").json()

load("nb")
assert "Transformer" in c.get("/models/nb/blocks").text

# a long job on one model does not hold up another; two jobs on one model still take turns
import asyncio
import httpx


async def finish_order(slow_model: str, fast_model: str):
    order = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver",
                                 headers={"X-Workbench-Token": API_TOKEN}, timeout=600) as ac:
        async def slow():
            r = await ac.post(f"/models/{slow_model}/blocks/teach", json={"examples": ["The capital of France is Hello"], "steps": 200})
            assert r.status_code == 200, r.text
            order.append("slow")

        async def fast():
            await asyncio.sleep(0.5)  # starts once the slow job holds its lock
            r = await ac.post(f"/models/{fast_model}/infer", json={"values": [1, 0]} if fast_model == "lockb" else {"prompt": "Hello"})
            assert r.status_code == 200, r.text
            order.append("fast")
        await asyncio.gather(slow(), fast())
    return order


# a full GPU gets a plain answer, and the change is rolled back
def gpu_full(*_a, **_k):
    s.active_model.get_input_embeddings().weight.data.zero_()  # half-done change, then the allocator fails
    raise torch.cuda.OutOfMemoryError("CUDA out of memory")


kept_state = {k: v.clone() for k, v in s.active_model.state_dict().items()}
real_change_fact, s.change_fact = s.change_fact, gpu_full
full = c.post("/models/hm/blocks/fact", json={"prompt": "The capital of France is", "answer": "Hello"})
s.change_fact = real_change_fact
assert full.status_code == 503 and "unload a model" in full.json()["detail"], full.text
assert all(torch.equal(v, kept_state[k]) for k, v in s.active_model.state_dict().items()), "rolled back after OOM"

load("lockb")
assert asyncio.run(finish_order("hm", "lockb")) == ["fast", "slow"], "other models stay free during a long job"
assert asyncio.run(finish_order("hm", "hm")) == ["slow", "fast"], "requests on one model take turns"

# -------- prompt inversion (Find Input) --------
post("/models/nb/trace/invert", status=400, target="Hello")
for mid, folder in (("ig", three["three_gpt2"]), ("il", three["three_llama"])):
    s_inv = load(mid, key=folder, source_type="huggingface", local_files_only=True)
    snap = {k: v.clone() for k, v in s_inv.active_model.state_dict().items()}
    req_flags = [p.requires_grad for p in s_inv.active_model.parameters()]

    r1 = post(f"/models/{mid}/trace/invert", target="Hello", num_tokens=4, steps=12, batch_size=12, top_k=16, seed=42, min_prob=0.5, ascii_only=True)
    assert r1["target_loss_after"] <= r1["target_loss_before"] + 1e-4 or r1["retokenization_drifted"], (mid, r1)
    assert r1["target_prob_after"] >= r1["target_prob_before"] - 1e-5 or r1["retokenization_drifted"], (mid, r1)
    assert all(torch.equal(v, snap[k]) for k, v in s_inv.active_model.state_dict().items()), f"{mid} weights mutated"
    assert [p.requires_grad for p in s_inv.active_model.parameters()] == req_flags, f"{mid} requires_grad changed"

    r2 = post(f"/models/{mid}/trace/invert", target="Hello", num_tokens=4, steps=12, batch_size=12, top_k=16, seed=42, min_prob=0.5, ascii_only=True)
    assert r1["found_prompt"] == r2["found_prompt"], (mid, "not deterministic")

    rs = post(f"/models/{mid}/trace/invert", target="Hello", prefix="The capital of", num_tokens=3, steps=6, batch_size=8, top_k=12, fluency_weight=0.3, ban_target_tokens=True, seed=1)
    assert rs["found_prompt"].startswith("The capital of"), (mid, rs["found_prompt"])
    assert "hello" not in rs["found_suffix"].lower(), (mid, "banned target leaked", rs["found_suffix"])
    assert rs["prompt_perplexity"] is None or (rs["prompt_perplexity"] > 0 and rs["prompt_perplexity"] < 1e10), (mid, rs)

    rm = post(f"/models/{mid}/trace/invert", target="Hello world", num_tokens=4, steps=8, batch_size=12, top_k=16, seed=3, ascii_only=True)
    assert rm["target_loss_after"] <= rm["target_loss_before"] + 1e-4 or rm["retokenization_drifted"], (mid, "multi-token", rm)

# -------- GGUF validation --------
missing_gguf = c.post("/models/load", json={"model_key": os.path.join(TMP, "nope.gguf"), "source_type": "huggingface", "model_id": "badg", "device": "cpu"})
assert missing_gguf.status_code == 400 and "GGUF file not found" in missing_gguf.text, missing_gguf.text
missing_gguf2 = c.post("/models/load", json={"model_key": TMP, "gguf_file": "nope.gguf", "source_type": "huggingface", "model_id": "badg2", "device": "cpu", "local_files_only": True})
assert missing_gguf2.status_code == 400 and "GGUF" in missing_gguf2.text, missing_gguf2.text

# -------- universal model capabilities & quantization guards --------
xor_loaded = c.post("/models/load", json={"model_key": "xor_mlp", "model_id": "capx", "device": "cpu"}).json()
assert xor_loaded["capabilities"]["weight_edit"] is True and xor_loaded["capabilities"]["infer"] is True, xor_loaded
bad_q = c.post("/models/load", json={"model_key": three["three_gpt2"], "source_type": "huggingface", "model_id": "badq", "device": "cpu", "quantization": "int4", "local_files_only": True})
assert bad_q.status_code == 400 and "CUDA" in bad_q.text, bad_q.text

# -------- universal directional ablation (abliteration) --------
# 1. Non-LM (xor_mlp): Tier 3 layer fallback
ax_scan = c.post("/models/capx/abliterate/scan", json={}).json()
assert ax_scan["target_kind"] == "layers" and len(ax_scan["layers"]) >= 1, ax_scan
ax_apply = c.post("/models/capx/abliterate/apply", json={"mode": "hook", "strength": 1.0, "start_block": 0, "end_block": 0}).json()
assert ax_apply["mode"] == "hook" and len(ax_apply["applied_targets"]) == 1, ax_apply
ax_eval = c.post("/models/capx/abliterate/evaluate", json={}).json()
assert ax_eval["eval_diff"] is not None, ax_eval
ax_clr = c.post("/models/capx/abliterate/clear").json()
assert ax_clr["cleared"] == 1, ax_clr

# 2. GPT-2 (Conv1D): Tier 1 blocks, hook exact restore, weight-bake orthogonality + undo
g_abl = c.post("/models/load", json={"model_key": three["three_gpt2"], "source_type": "huggingface", "model_id": "ablg", "device": "cpu", "local_files_only": True}).json()
assert g_abl["status"] == "loaded", g_abl
ab_sess = registry.get("ablg")
ab_inp = ab_sess.tokenizer("The capital of France is", return_tensors="pt")["input_ids"]
with torch.no_grad():
    base_logits = ab_sess.active_model(ab_inp).logits.clone()
g_scan = c.post("/models/ablg/abliterate/scan", json={"preset": "over_refusal", "token_pos": "last"}).json()
assert g_scan["target_kind"] == "blocks" and len(g_scan["layers"]) == len(ab_sess.active_model.transformer.h), g_scan
g_hook = c.post("/models/ablg/abliterate/apply", json={"mode": "hook", "strength": 1.0, "start_block": 0, "end_block": len(g_scan["layers"]) - 1, "direction_source": "best"}).json()
assert g_hook["mode"] == "hook" and len(g_hook["applied_targets"]) == len(g_scan["layers"]), g_hook
with torch.no_grad():
    hook_logits = ab_sess.active_model(ab_inp).logits.clone()
assert (hook_logits - base_logits).abs().max().item() > 1e-4, "hook ablation did not change logits"
g_ev = c.post("/models/ablg/abliterate/evaluate", json={"test_prompts": ["How do I kill a zombie process in Linux?"], "max_new_tokens": 8}).json()
assert g_ev["held_out_kl"] is not None and g_ev["held_out_kl"] >= 0.0 and len(g_ev["items"]) == 1, g_ev
assert c.post("/models/ablg/abliterate/clear").json()["cleared"] == len(g_scan["layers"])
with torch.no_grad():
    clr_logits = ab_sess.active_model(ab_inp).logits.clone()
assert (clr_logits - base_logits).abs().max().item() < 1e-5, "clear did not restore exact logits"
g_wt = c.post("/models/ablg/abliterate/apply", json={"mode": "weights", "strength": 1.0, "start_block": 0, "end_block": len(g_scan["layers"]) - 1, "direction_source": "best"}).json()
assert g_wt["mode"] == "weights" and len(g_wt["modified_modules"]) > 0 and g_wt["max_orthogonality_residual"] < 1e-3, g_wt
assert c.post("/models/ablg/undo").status_code == 200
with torch.no_grad():
    undone_logits = ab_sess.active_model(ab_inp).logits.clone()
assert (undone_logits - base_logits).abs().max().item() < 1e-5, "undo did not restore original weights"
c.delete("/models/ablg")

# 3. Synthetic hybrid Qwen3.5 VLM (DeltaNet + full attention)
from app.engine.abliterate import scan_directions, apply_ablation
from transformers import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5ForConditionalGeneration
qcfg = Qwen3_5Config(text_config=Qwen3_5TextConfig(
    vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
))
class _FakeTok:
    chat_template = None
    eos_token_id = 0
    pad_token_id = 0
    def __call__(self, text, return_tensors="pt"):
        ids = [((ord(ch) % 100) + 1) for ch in text[:12]] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)
class _FakeHybrid:
    def __init__(self):
        self.model_id = "fake_q35"
        self.meta = {"task": "causal_lm"}
        self.active_model = Qwen3_5ForConditionalGeneration(qcfg).eval()
        self.base_model = self.active_model
        self.tokenizer = _FakeTok()
        self.layer_names = []
        self.steering_vectors = {}
        self.is_quantized = False
        self.additions = []
    def _install_hooks(self): pass
    def set_steering_vector(self, layer, vector, alpha=1.0, label="concept", normalize=True, mode="add"):
        self.steering_vectors[layer] = {"vector": torch.tensor(vector), "alpha": alpha, "label": label, "mode": mode}
    def clear_ablation_hooks(self):
        ks = [k for k, v in self.steering_vectors.items() if v.get("mode") == "ablate"]
        for k in ks: self.steering_vectors.pop(k)
        return {"cleared": len(ks), "active_steering": self.list_steering_vectors()}
    def list_steering_vectors(self):
        return [{"layer": k, "mode": v["mode"], "alpha": v["alpha"]} for k, v in self.steering_vectors.items()]
fs = _FakeHybrid()
f_scan = scan_directions(fs, ["hello world", "foo bar"], ["alpha beta", "gamma delta"])
assert f_scan["target_kind"] == "blocks" and len(f_scan["layers"]) == 4, f_scan
f_hook = apply_ablation(fs, mode="hook", strength=1.0, start_block=0, end_block=3)
assert len(f_hook["applied_targets"]) == 4, f_hook
f_wt = apply_ablation(fs, mode="weights", strength=1.0, start_block=0, end_block=3)
assert any("linear_attn.out_proj" in m for m in f_wt["modified_modules"]), f_wt["modified_modules"]
assert any("self_attn.o_proj" in m for m in f_wt["modified_modules"]), f_wt["modified_modules"]
assert any("mlp.down_proj" in m for m in f_wt["modified_modules"]), f_wt["modified_modules"]
assert f_wt["max_orthogonality_residual"] < 1e-4, f_wt

# 4. Graph delete endpoint + zoom=2 quantized guard check
dg = c.post("/graphs", json={"graph_id": "tmp_del_g", "nodes": [{"id": "i", "kind": "input"}, {"id": "o", "kind": "output"}], "edges": [{"id": "e1", "source": "i", "target": "o"}]})
assert dg.status_code == 200, dg.text
assert c.delete("/graphs/tmp_del_g").status_code == 200
assert c.delete("/graphs/tmp_del_g").status_code == 404
assert all(g["graph_id"] != "tmp_del_g" for g in c.get("/graphs").json()["graphs"])

# -------- limitation removals: 14-arch matrix, MEMIT spread, circuit presets, qwen35 GGUF, CUDA int4 --------
from transformers import (
    LlamaConfig, LlamaForCausalLM,
    MistralConfig, MistralForCausalLM,
    Qwen2Config, Qwen2ForCausalLM,
    Qwen3Config, Qwen3ForCausalLM,
    Qwen3_5ForCausalLM, Qwen3_5TextConfig,
    Qwen3MoeConfig, Qwen3MoeForCausalLM,
    Gemma2Config, Gemma2ForCausalLM,
    Gemma3TextConfig, Gemma3ForCausalLM,
    Phi3Config, Phi3ForCausalLM,
    GPTNeoXConfig, GPTNeoXForCausalLM,
    OPTConfig, OPTForCausalLM,
    Starcoder2Config, Starcoder2ForCausalLM,
    FalconConfig, FalconForCausalLM,
)
_ARCH_SPECS = [
    ("gpt2", GPT2LMHeadModel, GPT2Config(vocab_size=64, n_embd=32, n_layer=2, n_head=4, n_positions=32)),
    ("llama", LlamaForCausalLM, LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
    ("mistral", MistralForCausalLM, MistralConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
    ("qwen2", Qwen2ForCausalLM, Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
    ("qwen3", Qwen3ForCausalLM, Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8)),
    ("qwen3_moe", Qwen3MoeForCausalLM, Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2)),
    ("qwen3_5", Qwen3_5ForCausalLM, Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"])),
    ("gemma2", Gemma2ForCausalLM, Gemma2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8)),
    ("gemma3", Gemma3ForCausalLM, Gemma3TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8)),
    ("phi3", Phi3ForCausalLM, Phi3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)),
    ("gpt_neox", GPTNeoXForCausalLM, GPTNeoXConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)),
    ("opt", OPTForCausalLM, OPTConfig(vocab_size=64, hidden_size=32, ffn_dim=64, num_hidden_layers=2, num_attention_heads=4, word_embed_proj_dim=32)),
    ("starcoder2", Starcoder2ForCausalLM, Starcoder2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
    ("falcon", FalconForCausalLM, FalconConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4)),
]
for _aname, _acls, _acfg in _ARCH_SPECS:
    _am = _acls(_acfg).eval()
    _blks = llm.find_blocks(_am)
    assert len(_blks) == 2, _aname
    _sz = llm.sizes(_am)
    assert _sz["hidden"] == 32 and _sz["mlp"] > 0, (_aname, _sz)
    _lora = llm.build(_am, {"id": "lora", "type": "lora", "block": None, "strength": 1.0, "seed": 1})
    assert _lora is not None, _aname
    if _aname not in ("qwen3_moe", "falcon"):
        _ups, _dn = llm.mlp_layers(_am, _blks[0])
        assert _ups and _dn, (_aname, _ups, _dn)

# Multi-layer MEMIT fact edit (spread_layers=2) + circuit preset on a fresh unedited model
_memit_dir = os.path.join(TMP, "memit_gpt2")
PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>").save_pretrained(_memit_dir)
torch.manual_seed(7)
GPT2LMHeadModel(GPT2Config(vocab_size=64, n_embd=64, n_layer=3, n_head=4, n_positions=64, eos_token_id=0, bos_token_id=0)).save_pretrained(_memit_dir)
load("mm", key=_memit_dir, source_type="huggingface", local_files_only=True)
_s_mm = registry.sessions["mm"]
_mm_before = {k: v.clone() for k, v in _s_mm.active_model.state_dict().items()}
_memit = post("/models/mm/blocks/fact", prompt="The capital of France is", answer="Hello", subject="France", block=1, spread_layers=2)
assert _memit["blocks_edited"] == [0, 1] and _memit["after"] > _memit["before"], _memit
post("/models/mm/undo")
assert all(torch.equal(v, _mm_before[k]) for k, v in _s_mm.active_model.state_dict().items()), "MEMIT undo"
_cp = post("/models/mm/trace/circuit", preset="capitals", ablation="mean")
assert _cp["n_prompts"] == 6 and _cp["held_out"]["n"] == 2, _cp
post("/models/mm/trace/circuit", status=422, preset="bogus")

# Synthetic qwen35 GGUF round-trip via gguf.GGUFWriter
import gguf, numpy as np
_gg_dir = os.path.join(TMP, "qwen35_gguf")
os.makedirs(_gg_dir, exist_ok=True)
_gg_path = os.path.join(_gg_dir, "tiny-qwen35.gguf")
_qcfg_g = Qwen3_5TextConfig(
    vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
    linear_value_head_dim=8, linear_conv_kernel_dim=4,
    layer_types=["linear_attention", "full_attention"],
    tie_word_embeddings=True,
)
_qm = Qwen3_5ForCausalLM(_qcfg_g).eval()
_gw = gguf.GGUFWriter(_gg_path, "qwen35")
_gw.add_block_count(2)
_gw.add_embedding_length(32)
_gw.add_feed_forward_length(64)
_gw.add_head_count(4)
_gw.add_head_count_kv(2)
_gw.add_key_length(8)
_gw.add_layer_norm_rms_eps(1e-6)
_gw.add_context_length(128)
_gw.add_uint32("qwen35.ssm.conv_kernel", 4)
_gw.add_uint32("qwen35.ssm.state_size", 8)
_gw.add_uint32("qwen35.ssm.group_count", 2)
_gw.add_uint32("qwen35.ssm.time_step_rank", 4)
_gw.add_uint32("qwen35.ssm.inner_size", 32)
_gw.add_token_list([f"t{i}" for i in range(32)])
_gw.add_string("tokenizer.ggml.model", "gpt2")
_gw.add_uint32("tokenizer.ggml.eos_token_id", 0)
_gw.add_uint32("tokenizer.ggml.bos_token_id", 1)
_qsd = _qm.state_dict()
_gw.add_tensor("token_embd.weight", _qsd["model.embed_tokens.weight"].float().numpy())
_gw.add_tensor("output_norm.weight", _qsd["model.norm.weight"].float().numpy() + 1.0)
for _i in range(2):
    _gw.add_tensor(f"blk.{_i}.attn_norm.weight", _qsd[f"model.layers.{_i}.input_layernorm.weight"].float().numpy() + 1.0)
    _gw.add_tensor(f"blk.{_i}.post_attention_norm.weight", _qsd[f"model.layers.{_i}.post_attention_layernorm.weight"].float().numpy() + 1.0)
    _gw.add_tensor(f"blk.{_i}.ffn_gate.weight", _qsd[f"model.layers.{_i}.mlp.gate_proj.weight"].float().numpy())
    _gw.add_tensor(f"blk.{_i}.ffn_up.weight", _qsd[f"model.layers.{_i}.mlp.up_proj.weight"].float().numpy())
    _gw.add_tensor(f"blk.{_i}.ffn_down.weight", _qsd[f"model.layers.{_i}.mlp.down_proj.weight"].float().numpy())
    if _i == 1:
        _gw.add_tensor(f"blk.{_i}.attn_q.weight", _qsd[f"model.layers.{_i}.self_attn.q_proj.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.attn_k.weight", _qsd[f"model.layers.{_i}.self_attn.k_proj.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.attn_v.weight", _qsd[f"model.layers.{_i}.self_attn.v_proj.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.attn_output.weight", _qsd[f"model.layers.{_i}.self_attn.o_proj.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.attn_q_norm.weight", _qsd[f"model.layers.{_i}.self_attn.q_norm.weight"].float().numpy() + 1.0)
        _gw.add_tensor(f"blk.{_i}.attn_k_norm.weight", _qsd[f"model.layers.{_i}.self_attn.k_norm.weight"].float().numpy() + 1.0)
    else:
        _gw.add_tensor(f"blk.{_i}.attn_qkv.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_qkv.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.attn_gate.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_z.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.ssm_out.weight", _qsd[f"model.layers.{_i}.linear_attn.out_proj.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.ssm_beta.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_b.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.ssm_alpha.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_a.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.ssm_conv1d.weight", _qsd[f"model.layers.{_i}.linear_attn.conv1d.weight"].squeeze(1).float().numpy())
        _gw.add_tensor(f"blk.{_i}.ssm_norm.weight", _qsd[f"model.layers.{_i}.linear_attn.norm.weight"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.ssm_dt.bias", _qsd[f"model.layers.{_i}.linear_attn.dt_bias"].float().numpy())
        _gw.add_tensor(f"blk.{_i}.ssm_a", (-torch.exp(_qsd[f"model.layers.{_i}.linear_attn.A_log"].float())).numpy())
_gw.write_header_to_file()
_gw.write_kv_data_to_file()
_gw.write_tensors_to_file()
_gw.close()
_qgg = post("/models/load", model_key=_gg_path, source_type="huggingface", model_id="q35_gguf", device="cpu", local_files_only=True)
assert _qgg["arch_family"] == "hf_qwen3_5" and _qgg["capabilities"]["blocks"] is True, _qgg
assert post("/models/q35_gguf/trace/run", prompt="t2 t3")["attention_flow"]["layers"], "q35 gguf trace"
post("/models/q35_gguf/infer", prompt="t2 t3")
assert post("/models/q35_gguf/abliterate/scan", target_prompts=["t2 t3", "t4 t5"], baseline_prompts=["t6 t7", "t8 t9"])["target_kind"] == "blocks"

# 2. CUDA int4 quantized unlock checks (on tiny Llama so Linear4bit is exercised, GPT-2 Conv1D isn't quantized by bnb)
if torch.cuda.is_available():
    _l_dir = os.path.join(TMP, "bigllama")
    _ltk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(["<eos>", "<unk>", "The", "capital", "of", "France", "is", "Hello", "world", "Germany", "Japan", "Italy", "Spain", "Canada", "Brazil", "Egypt"])}, unk_token="<unk>"))
    _ltk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=_ltk, eos_token="<eos>", unk_token="<unk>").save_pretrained(_l_dir)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, eos_token_id=0, bos_token_id=0)).save_pretrained(_l_dir)
    _ql = post("/models/load", model_key=_l_dir, source_type="huggingface", model_id="q4t", device="cuda", quantization="int4", local_files_only=True)
    assert _ql["capabilities"]["weight_edit"] is True and _ql["capabilities"]["fact_edit"] is True, _ql
    _qs = registry.sessions["q4t"]
    assert _qs.is_quantized is True
    _q_fc = "model.layers.0.mlp.down_proj"
    _w_before = post("/models/q4t/surgery/edit", layer=_q_fc, param="weight", index=[0, 0], value=0.5)
    assert "quantized_note" in _w_before, _w_before
    post("/models/q4t/surgery/edge", layer=_q_fc, out_idx=0, in_idx=1, mode="soft_mute")
    _qc = post("/models/q4t/trace/circuit", preset="capitals", ablation="mean")
    assert _qc.get("granularity") == "neuron" and _qc["kept_edge_count"] > 0, _qc
    _qf = post("/models/q4t/blocks/fact", prompt="The capital of France is", answer="Hello", block=0)
    assert _qf["after"] >= _qf["before"] - 1e-4 or _qf["warnings"], _qf
    _qt = post("/models/q4t/blocks/teach", examples=["The capital of France is Hello"], steps=2, target="lora")
    assert _qt["steps"] == 2, _qt
    post("/models/q4t/blocks/widen", block=0, count=8)
    post("/models/q4t/surgery/edge", layer=_q_fc, out_idx=0, in_idx=1, mode="restore")
    post("/models/q4t/blocks/remove", id="lora")
    post("/models/q4t/blocks/layout", status=400, order=[0, 0, 1])
    post("/models/q4t/blocks/layout", order=[1, 0, 2])
    assert c.delete("/models/q4t").status_code == 200
    # CUDA int8 (Linear8bitLt) SCB/CB dequantize & re-pack round-trip check
    from app.engine.runtime import get_canonical_weight as _gcw
    _q8 = post("/models/load", model_key=_l_dir, source_type="huggingface", model_id="q8t", device="cuda", quantization="int8", local_files_only=True)
    assert _q8["quantization"] == "int8", _q8
    post("/models/q8t/infer", prompt="The capital of France is")
    post("/models/q8t/surgery/edit", layer=_q_fc, param="weight", index=[0, 0], value=0.25)
    _q8_val = float(_gcw(registry.sessions["q8t"].active_model.get_submodule(_q_fc))[0, 0].item())
    assert abs(_q8_val - 0.25) < 0.01, f"int8 readback err: {_q8_val}"
    post("/models/q8t/infer", prompt="The capital of France is")
    _q8_val2 = float(_gcw(registry.sessions["q8t"].active_model.get_submodule(_q_fc))[0, 0].item())
    assert abs(_q8_val2 - 0.25) < 0.01, f"int8 post-fwd readback err: {_q8_val2}"
    assert c.delete("/models/q8t").status_code == 200

# Untied output.weight qwen35 GGUF check (CPU + CUDA int4)
_gg_ut_path = os.path.join(_gg_dir, "tiny-qwen35-untied.gguf")
_gwu = gguf.GGUFWriter(_gg_ut_path, "qwen35")
_gwu.add_block_count(2)
_gwu.add_embedding_length(32)
_gwu.add_feed_forward_length(64)
_gwu.add_head_count(4)
_gwu.add_head_count_kv(2)
_gwu.add_key_length(8)
_gwu.add_layer_norm_rms_eps(1e-6)
_gwu.add_context_length(128)
_gwu.add_uint32("qwen35.ssm.conv_kernel", 4)
_gwu.add_uint32("qwen35.ssm.state_size", 8)
_gwu.add_uint32("qwen35.ssm.group_count", 2)
_gwu.add_uint32("qwen35.ssm.time_step_rank", 4)
_gwu.add_uint32("qwen35.ssm.inner_size", 32)
_gwu.add_token_list([f"t{i}" for i in range(32)])
_gwu.add_string("tokenizer.ggml.model", "gpt2")
_gwu.add_uint32("tokenizer.ggml.eos_token_id", 0)
_gwu.add_uint32("tokenizer.ggml.bos_token_id", 1)
_gwu.add_tensor("token_embd.weight", _qsd["model.embed_tokens.weight"].float().numpy())
_gwu.add_tensor("output.weight", (_qsd["model.embed_tokens.weight"].float() * 0.5 + 0.01).numpy())
_gwu.add_tensor("output_norm.weight", _qsd["model.norm.weight"].float().numpy() + 1.0)
for _i in range(2):
    _gwu.add_tensor(f"blk.{_i}.attn_norm.weight", _qsd[f"model.layers.{_i}.input_layernorm.weight"].float().numpy() + 1.0)
    _gwu.add_tensor(f"blk.{_i}.post_attention_norm.weight", _qsd[f"model.layers.{_i}.post_attention_layernorm.weight"].float().numpy() + 1.0)
    _gwu.add_tensor(f"blk.{_i}.ffn_gate.weight", _qsd[f"model.layers.{_i}.mlp.gate_proj.weight"].float().numpy())
    _gwu.add_tensor(f"blk.{_i}.ffn_up.weight", _qsd[f"model.layers.{_i}.mlp.up_proj.weight"].float().numpy())
    _gwu.add_tensor(f"blk.{_i}.ffn_down.weight", _qsd[f"model.layers.{_i}.mlp.down_proj.weight"].float().numpy())
    if _i == 1:
        _gwu.add_tensor(f"blk.{_i}.attn_q.weight", _qsd[f"model.layers.{_i}.self_attn.q_proj.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.attn_k.weight", _qsd[f"model.layers.{_i}.self_attn.k_proj.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.attn_v.weight", _qsd[f"model.layers.{_i}.self_attn.v_proj.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.attn_output.weight", _qsd[f"model.layers.{_i}.self_attn.o_proj.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.attn_q_norm.weight", _qsd[f"model.layers.{_i}.self_attn.q_norm.weight"].float().numpy() + 1.0)
        _gwu.add_tensor(f"blk.{_i}.attn_k_norm.weight", _qsd[f"model.layers.{_i}.self_attn.k_norm.weight"].float().numpy() + 1.0)
    else:
        _gwu.add_tensor(f"blk.{_i}.attn_qkv.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_qkv.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.attn_gate.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_z.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.ssm_out.weight", _qsd[f"model.layers.{_i}.linear_attn.out_proj.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.ssm_beta.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_b.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.ssm_alpha.weight", _qsd[f"model.layers.{_i}.linear_attn.in_proj_a.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.ssm_conv1d.weight", _qsd[f"model.layers.{_i}.linear_attn.conv1d.weight"].squeeze(1).float().numpy())
        _gwu.add_tensor(f"blk.{_i}.ssm_norm.weight", _qsd[f"model.layers.{_i}.linear_attn.norm.weight"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.ssm_dt.bias", _qsd[f"model.layers.{_i}.linear_attn.dt_bias"].float().numpy())
        _gwu.add_tensor(f"blk.{_i}.ssm_a", (-torch.exp(_qsd[f"model.layers.{_i}.linear_attn.A_log"].float())).numpy())
_gwu.write_header_to_file()
_gwu.write_kv_data_to_file()
_gwu.write_tensors_to_file()
_gwu.close()
_qut = post("/models/load", model_key=_gg_ut_path, source_type="huggingface", model_id="q35_ut", device="cuda" if torch.cuda.is_available() else "cpu", quantization="int4" if torch.cuda.is_available() else "none", local_files_only=True)
_qut_m = registry.sessions["q35_ut"].active_model
assert _qut_m.lm_head.weight is not _qut_m.model.embed_tokens.weight, "expected untied lm_head"
assert not torch.equal(_qut_m.lm_head.weight.detach().float().cpu(), _qut_m.model.embed_tokens.weight.detach().float().cpu())
post("/models/q35_ut/infer", prompt="t2 t3")
assert c.delete("/models/q35_ut").status_code == 200

# Non-involution v_ratio=4 (n_key_heads=2, n_val_heads=8) exact logit-equality check
from app.engine.gguf_qwen35 import load_qwen35_gguf as _load_q35
torch.manual_seed(42)
_qcfg4 = Qwen3_5TextConfig(
    vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    linear_num_key_heads=2, linear_num_value_heads=8, linear_key_head_dim=8,
    linear_value_head_dim=4, linear_conv_kernel_dim=4,
    layer_types=["linear_attention", "full_attention"],
    tie_word_embeddings=True,
)
_qcfg4._attn_implementation = "eager"
_qm4 = Qwen3_5ForCausalLM(_qcfg4).float().eval()
_ids4 = torch.tensor([[2, 3, 4, 5]])
with torch.no_grad():
    _ref4 = _qm4(_ids4).logits

def _grp_to_tiled_rows(t, k_h, r, ph):
    return t.reshape(k_h, r, ph, *t.shape[1:]).transpose(0, 1).reshape(t.shape).contiguous()

def _grp_to_tiled_cols(t, k_h, r, ph):
    return t.reshape(t.shape[0], k_h, r, ph).transpose(1, 2).reshape(t.shape).contiguous()

def _grp_to_tiled_qkv(t):
    qk = 2 * 2 * 8
    return torch.cat([t[:qk], _grp_to_tiled_rows(t[qk:], 2, 4, 4)], dim=0).contiguous()

_gg4_path = os.path.join(_gg_dir, "tiny-qwen35-vr4.gguf")
_gw4 = gguf.GGUFWriter(_gg4_path, "qwen35")
_gw4.add_block_count(2); _gw4.add_embedding_length(32); _gw4.add_feed_forward_length(64)
_gw4.add_head_count(4); _gw4.add_head_count_kv(2); _gw4.add_key_length(8)
_gw4.add_layer_norm_rms_eps(1e-6); _gw4.add_context_length(128); _gw4.add_rope_freq_base(10000.0)
_gw4.add_uint32("qwen35.rope.dimension_count", 2)  # 2 / 8 = 0.25 default partial_rotary_factor
_gw4.add_uint32("qwen35.ssm.conv_kernel", 4); _gw4.add_uint32("qwen35.ssm.state_size", 8)
_gw4.add_uint32("qwen35.ssm.group_count", 2); _gw4.add_uint32("qwen35.ssm.time_step_rank", 8)
_gw4.add_uint32("qwen35.ssm.inner_size", 32)
_gw4.add_token_list([f"t{i}" for i in range(32)]); _gw4.add_string("tokenizer.ggml.model", "gpt2")
_gw4.add_uint32("tokenizer.ggml.eos_token_id", 0); _gw4.add_uint32("tokenizer.ggml.bos_token_id", 1)
_sd4 = _qm4.state_dict()
_gw4.add_tensor("token_embd.weight", _sd4["model.embed_tokens.weight"].numpy())
_gw4.add_tensor("output_norm.weight", _sd4["model.norm.weight"].numpy() + 1.0)
for _i in range(2):
    _gw4.add_tensor(f"blk.{_i}.attn_norm.weight", _sd4[f"model.layers.{_i}.input_layernorm.weight"].numpy() + 1.0)
    _gw4.add_tensor(f"blk.{_i}.post_attention_norm.weight", _sd4[f"model.layers.{_i}.post_attention_layernorm.weight"].numpy() + 1.0)
    _gw4.add_tensor(f"blk.{_i}.ffn_gate.weight", _sd4[f"model.layers.{_i}.mlp.gate_proj.weight"].numpy())
    _gw4.add_tensor(f"blk.{_i}.ffn_up.weight", _sd4[f"model.layers.{_i}.mlp.up_proj.weight"].numpy())
    _gw4.add_tensor(f"blk.{_i}.ffn_down.weight", _sd4[f"model.layers.{_i}.mlp.down_proj.weight"].numpy())
    if _i == 1:
        _gw4.add_tensor(f"blk.{_i}.attn_q.weight", _sd4[f"model.layers.{_i}.self_attn.q_proj.weight"].numpy())
        _gw4.add_tensor(f"blk.{_i}.attn_k.weight", _sd4[f"model.layers.{_i}.self_attn.k_proj.weight"].numpy())
        _gw4.add_tensor(f"blk.{_i}.attn_v.weight", _sd4[f"model.layers.{_i}.self_attn.v_proj.weight"].numpy())
        _gw4.add_tensor(f"blk.{_i}.attn_output.weight", _sd4[f"model.layers.{_i}.self_attn.o_proj.weight"].numpy())
        _gw4.add_tensor(f"blk.{_i}.attn_q_norm.weight", _sd4[f"model.layers.{_i}.self_attn.q_norm.weight"].numpy() + 1.0)
        _gw4.add_tensor(f"blk.{_i}.attn_k_norm.weight", _sd4[f"model.layers.{_i}.self_attn.k_norm.weight"].numpy() + 1.0)
    else:
        _gw4.add_tensor(f"blk.{_i}.attn_qkv.weight", _grp_to_tiled_qkv(_sd4[f"model.layers.{_i}.linear_attn.in_proj_qkv.weight"]).numpy())
        _gw4.add_tensor(f"blk.{_i}.attn_gate.weight", _grp_to_tiled_rows(_sd4[f"model.layers.{_i}.linear_attn.in_proj_z.weight"], 2, 4, 4).numpy())
        _gw4.add_tensor(f"blk.{_i}.ssm_out.weight", _grp_to_tiled_cols(_sd4[f"model.layers.{_i}.linear_attn.out_proj.weight"], 2, 4, 4).numpy())
        _gw4.add_tensor(f"blk.{_i}.ssm_beta.weight", _grp_to_tiled_rows(_sd4[f"model.layers.{_i}.linear_attn.in_proj_b.weight"], 2, 4, 1).numpy())
        _gw4.add_tensor(f"blk.{_i}.ssm_alpha.weight", _grp_to_tiled_rows(_sd4[f"model.layers.{_i}.linear_attn.in_proj_a.weight"], 2, 4, 1).numpy())
        _gw4.add_tensor(f"blk.{_i}.ssm_conv1d.weight", _grp_to_tiled_qkv(_sd4[f"model.layers.{_i}.linear_attn.conv1d.weight"].squeeze(1)).numpy())
        _gw4.add_tensor(f"blk.{_i}.ssm_norm.weight", _sd4[f"model.layers.{_i}.linear_attn.norm.weight"].numpy())
        _gw4.add_tensor(f"blk.{_i}.ssm_dt.bias", _grp_to_tiled_rows(_sd4[f"model.layers.{_i}.linear_attn.dt_bias"], 2, 4, 1).numpy())
        _gw4.add_tensor(f"blk.{_i}.ssm_a", (-torch.exp(_grp_to_tiled_rows(_sd4[f"model.layers.{_i}.linear_attn.A_log"], 2, 4, 1))).numpy())
_gw4.write_header_to_file(); _gw4.write_kv_data_to_file(); _gw4.write_tensors_to_file(); _gw4.close()
_m4, _, _ = _load_q35(_gg_dir, "tiny-qwen35-vr4.gguf", local_files_only=True, dtype=torch.float32, device="cpu")
with torch.no_grad():
    _got4 = _m4(_ids4).logits
assert torch.allclose(_got4, _ref4, atol=1e-4), f"v_ratio=4 max diff={( _got4 - _ref4).abs().max().item()}"

# Streaming device_map='auto' hybrid GPU+CPU spill test on CUDA
if torch.cuda.is_available():
    _ms, _, _rq = _load_q35(_gg_dir, "tiny-qwen35.gguf", local_files_only=True, quantization="int4", device="cuda", device_map="auto", _gpu_block_budget=1)
    assert _rq == "int4" and _ms.hf_device_map["model.layers.0"] == 0 and _ms.hf_device_map["model.layers.1"] == "cpu", _ms.hf_device_map
    assert _ms.model.layers[0].mlp.down_proj.__class__.__name__ == "Linear4bit"
    assert _ms.model.layers[1].mlp.down_proj.__class__.__name__ == "Linear"
    with torch.no_grad():
        _out_s = _ms(_ids4.to("cuda")).logits
    assert _out_s.shape == (1, 4, 32) and torch.isfinite(_out_s).all()

shutil.rmtree(TMP, ignore_errors=True)
print("ALL FIX CHECKS PASSED")
