"""Self-check for mcp_server.py: talks MCP over stdio exactly as an AI client would.

Uses its own port and a scratch workspace, so it never touches the running app.
    .venv/Scripts/python.exe verify_mcp.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from websockets.sync.client import connect

PORT = 8011
BASE = f"http://127.0.0.1:{PORT}"
env = {**os.environ, "WB_URL": BASE, "WB_WORKSPACE": tempfile.mkdtemp(prefix="wb_mcp_")}
srv = subprocess.Popen([sys.executable, str(Path(__file__).with_name("mcp_server.py"))],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
next_id = 0


def rpc(method, params=None):
    global next_id
    next_id += 1
    srv.stdin.write(json.dumps({"jsonrpc": "2.0", "id": next_id, "method": method, "params": params or {}}).encode() + b"\n")
    srv.stdin.flush()
    reply = json.loads(srv.stdout.readline())
    assert reply["id"] == next_id, reply
    return reply


def call(name, **args):
    res = rpc("tools/call", {"name": name, "arguments": args})["result"]
    return res, res["content"][0]["text"]


init = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "check"}})["result"]
assert "load_model" in init["instructions"]
srv.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')

t0 = time.time()
tools = {t["name"]: t for t in rpc("tools/list")["result"]["tools"]}  # auto-starts the backend
print(f"backend auto-started in {time.time() - t0:.0f}s; {len(tools)} tools")
assert len(tools) >= 60 and {
    "load_model", "infer", "edit_parameter", "undo", "generate_blocks", "find_input",
    "abliterate_scan", "abliterate_apply", "abliterate_evaluate", "abliterate_clear",
} <= set(tools)
assert "$defs" in tools["load_model"]["inputSchema"] and "body" in tools["load_model"]["inputSchema"]["properties"]
assert httpx.get(BASE + "/health").json()["loaded_models"] == 0

assert httpx.get(BASE + "/models").status_code == 401, "the API needs the token"
token = (Path(env["WB_WORKSPACE"]) / ".token").read_text().strip()  # the MCP reads the same file
with connect(f"ws://127.0.0.1:{PORT}/ws/live?token={token}") as ws:
    assert json.loads(ws.recv(timeout=10))["event"] == "connected"
    res, text = call("load_model", body={"model_key": "xor_mlp", "device": "cpu"})
    loaded = json.loads(text)
    mid, layer = loaded["model_id"], loaded["layers"][0]
    assert json.loads(ws.recv(timeout=10)) == {"event": "mcp_change", "model_id": None}

    before = json.loads(call("infer", model_id=mid, body={"values": [1, 0]})[1])
    res, text = call("edit_parameter", model_id=mid, body={"layer": layer, "param": "weight", "index": [0, 0], "value": 9.0})
    assert not res.get("isError"), text
    assert json.loads(ws.recv(timeout=10)) == {"event": "mcp_change", "model_id": mid}
    assert json.loads(ws.recv(timeout=10))["model_id"] == mid  # infer is a POST, so it announces too
    edited = json.loads(call("infer", model_id=mid, body={"values": [1, 0]})[1])
    assert edited != before, "edit had no effect"
    call("undo", model_id=mid)
    assert json.loads(call("infer", model_id=mid, body={"values": [1, 0]})[1]) == before, "undo did not restore"

res, text = call("infer", model_id="no-such-model", body={"values": [1, 0]})
assert res.get("isError") and text.startswith("HTTP 4"), text
res, text = call("not_a_tool")
assert res.get("isError")
assert "error" in rpc("no/such/method")

big, text = call("get_model_graph", model_id=mid, zoom=2, node=layer)  # small model: comes back inline
assert not big.get("isError"), text

srv.stdin.close()
srv.wait(timeout=30)
for _ in range(20):
    try:
        httpx.get(BASE + "/health", timeout=1)
        time.sleep(0.5)
    except httpx.HTTPError:
        break
else:
    raise AssertionError("backend still running after the client disconnected")
print("ALL MCP CHECKS PASSED")
