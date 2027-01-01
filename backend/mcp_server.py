"""MCP server: lets an AI (Claude Code, Claude Desktop, Cursor, ...) drive the workbench.

Speaks MCP over stdio (newline-delimited JSON-RPC). Every backend endpoint becomes a tool,
generated from the backend's own /openapi.json, so new endpoints appear without edits here.
Starts the backend (and, on the default port, the UI) if they are not running, and stops
only what it started when the AI client disconnects.

    claude mcp add workbench -- <backend/.venv python> <this file>
"""
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.parse import quote

import httpx

BACKEND = Path(__file__).resolve().parent
ROOT = BACKEND.parent
BASE = os.environ.get("WB_URL", "http://127.0.0.1:8000").rstrip("/")
UI = "http://localhost:5173"
WORKSPACE = Path(os.environ.get("WB_WORKSPACE") or ROOT / "workspace")
LOGS, RESULTS = WORKSPACE / "mcp_logs", WORKSPACE / "mcp_results"
SPEC_CACHE = LOGS / "openapi.json"
MAX_CHARS = 40_000
HEADERS = {"X-Workbench-Client": "mcp"}  # lets the backend tell the open UI to refresh

INSTRUCTIONS = """AI Workbench: a local lab for opening up neural networks and editing them, from tiny MLPs to GPT-2.
Tool inputs: path and query parameters go at the top level; the request JSON goes under "body".

Typical flow:
1. catalog lists ready-made models. load_model {"body": {"model_key": "gpt2", "device": "cuda"}} returns a model_id
   (model_key can also be a Hugging Face repo with source_type "huggingface"). list_loaded_models shows what is loaded.
2. Look: get_model_graph (zoom 0 = layers, 1 = one layer's neurons, 2 = its weights); get_blocks for an LLM's blocks, heads and added parts.
3. Run: infer (values for small models, prompt for LLMs). generate_blocks shows an LLM's text before and after your changes.
4. Change: edit_parameter, edit_edge, set_link, insert_layer, add_neurons, set_block, set_layout, add_part, resize_model,
   change_fact, teach_model, set_steering_vector, apply_arch_code, ... Most accept "run_eval": true, which returns
   impact_diff (before vs after). undo reverts the last change; commit_branch / checkout_branch save and switch versions.
5. Explain why: trace_model, trace_patch, trace_contrastive, trace_circuit, trace_sae, trace_report.
6. Keep it: export_model_package writes a runnable copy; experiment_report gives every run as Markdown to repeat it.
7. Free memory: unload_model; health shows GPU memory.

Measure honestly (the tools report this; pass it on to the user):
- set_checks sets the held-out sentences every LLM measurement uses (impact, fact edits, training, circuits, SAE).
  Pick sentences related to the user's question; never train on them.
- change_fact: give "subject" (the edit keys on it), "rewordings" (measured) and 1-3 "train_on" phrasings (other
  wordings of the fact with the subject; they make it carry over). Report "warnings", "neighbours" (held-out
  subjects, the closest first) and "checks", not just "after": an edit that changes other subjects is not clean.
- trace_patch: give clean_answer / corrupted_answer (e.g. "Paris" / "Warsaw"), same-length prompts, several "pairs",
  and positions "last" to see where the answer forms. trace_circuit: give "answer" and 4+ "prompts" of the same
  task (every 4th is held out); it only means something if it beats its "random_baseline", on "held_out" too.
- teach_model: give "test_examples"; loss is memorising, test_loss is learning.
- find_input: give "target" (plus optional "prefix", "fluency_weight", "ban_target_tokens"); report "found_prompt", "exact_match", "actual_generation", "prompt_perplexity" and "warnings".
- abliterate_scan / abliterate_apply / abliterate_evaluate / abliterate_clear: universal directional ablation (works on Transformers, hybrid DeltaNet/Attention, SSMs, VLMs, quantized NF4/int8, and non-LMs); prefer mode="hook" while tweaking and always report "held_out_kl" and "warnings".
- One prompt is an anecdote: say how many prompts a number comes from.

Errors come back with the backend's own message: read it, fix the input, retry.
The user may be watching the browser UI (http://localhost:5173); it refreshes after each change you make.
Report results in plain language with the key numbers (before vs after)."""

def token() -> str:
    """The backend's access token: WB_TOKEN, or the file the backend keeps in its workspace."""
    path = WORKSPACE / ".token"
    return os.environ.get("WB_TOKEN") or (path.read_text(encoding="utf-8").strip() if path.exists() else "")


started: list[subprocess.Popen] = []
http = httpx.Client(timeout=httpx.Timeout(3600, connect=5), headers=HEADERS)


def is_up(url: str) -> bool:
    try:
        return httpx.get(url, timeout=3).status_code < 500
    except httpx.HTTPError:
        return False


def is_workbench() -> bool:
    """True only for this app: another program (e.g. a Docker container) may answer on the same port."""
    try:
        return "loaded_models" in httpx.get(BASE + "/health", timeout=3).json()
    except (httpx.HTTPError, ValueError, TypeError):
        return False


def launch(cmd, cwd: Path, ready, log_name: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(LOGS / log_name, "w", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         shell=isinstance(cmd, str), start_new_session=os.name != "nt")
    started.append(p)
    for _ in range(180):  # the machine is often busy; torch alone can take a minute to import
        if ready():
            return
        if p.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError(f"Could not start {log_name[:-4]}; see {LOGS / log_name}")


def ensure_running() -> None:
    if is_workbench():
        return
    host, port = BASE.split("//", 1)[1].split(":")
    launch([sys.executable, "-m", "uvicorn", "app.main:app", "--host", host, "--port", port],
           BACKEND, is_workbench, "backend.log")
    if BASE == "http://127.0.0.1:8000" and not is_up(UI):  # the UI's dev proxy points at port 8000 only
        launch("npm run dev", ROOT / "frontend", lambda: is_up(UI), "frontend.log")
        webbrowser.open(UI)


def stop_started() -> None:
    for p in started:
        if p.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                os.killpg(p.pid, 15)


def load_spec() -> dict:
    """The live spec when the backend is up (refreshing the cache), else the cache, else start it."""
    if not is_workbench() and SPEC_CACHE.exists():
        return json.loads(SPEC_CACHE.read_text(encoding="utf-8"))
    ensure_running()
    spec = http.get(BASE + "/openapi.json").json()
    LOGS.mkdir(parents=True, exist_ok=True)
    SPEC_CACHE.write_text(json.dumps(spec), encoding="utf-8")
    return spec


def _refs(node, defs: dict, out: dict) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if ref and (key := ref.rsplit("/", 1)[1]) not in out:
            out[key] = defs[key]
            _refs(defs[key], defs, out)
        for v in node.values():
            _refs(v, defs, out)
    elif isinstance(node, list):
        for v in node:
            _refs(v, defs, out)


def build_tools(spec: dict) -> dict:
    defs = spec.get("components", {}).get("schemas", {})
    tools = {}
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            props, required, query = {}, [], []
            for p in op.get("parameters", []):
                props[p["name"]] = p.get("schema", {})
                if p.get("required"):
                    required.append(p["name"])
                if p["in"] == "query":
                    query.append(p["name"])
            body = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema")
            if body:
                props["body"] = body
                if op["requestBody"].get("required"):
                    required.append("body")
            schema = {"type": "object", "properties": props, "required": required}
            used: dict = {}
            _refs(schema, defs, used)
            if used:
                schema["$defs"] = used
            schema = json.loads(json.dumps(schema).replace("#/components/schemas/", "#/$defs/"))
            name = op["summary"].lower().replace(" ", "_")
            desc = f"{op['summary']} ({method.upper()} {path})." + (f" {op['description']}" if op.get("description") else "")
            tools[name] = {"method": method.upper(), "path": path, "query": query, "body": bool(body),
                           "spec": {"name": name, "description": desc, "inputSchema": schema}}
    return tools


def _save(name: str, data: bytes, ext: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-{time.perf_counter_ns() % 10**6}.{ext}"
    f.write_bytes(data)
    return f


def call_tool(tools: dict, name: str, args: dict) -> dict:
    t = tools.get(name)
    if t is None:
        return {"content": [{"type": "text", "text": f"Unknown tool {name!r}."}], "isError": True}
    try:
        ensure_running()
        path = t["path"]
        for key in list(args):
            if "{" + key + "}" in path:
                path = path.replace("{" + key + "}", quote(str(args[key]), safe=""))
        r = http.request(t["method"], BASE + path, params={k: args[k] for k in t["query"] if k in args},
                         json=args.get("body", {}) if t["body"] else None, headers={"X-Workbench-Token": token()})
    except (httpx.HTTPError, RuntimeError) as exc:
        return {"content": [{"type": "text", "text": f"Workbench unreachable: {exc}"}], "isError": True}
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        text = f"HTTP {r.status_code}: {detail if isinstance(detail, str) else json.dumps(detail)}"
        return {"content": [{"type": "text", "text": text[:MAX_CHARS]}], "isError": True}
    if "json" not in r.headers.get("content-type", ""):
        f = _save(name, r.content, "bin" if "zip" not in r.headers.get("content-type", "") else "zip")
        return {"content": [{"type": "text", "text": f"{r.headers.get('content-type')}, {len(r.content)} bytes, saved to {f}"}]}
    text = r.text
    if len(text) > MAX_CHARS:
        f = _save(name, r.content, "json")
        text = f"Result is {len(text)} characters; the full JSON is saved to {f}. First part:\n{text[:4000]}"
    return {"content": [{"type": "text", "text": text}]}


def handle(msg: dict, state: dict):
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ai-workbench", "version": "1.0"},
                "instructions": INSTRUCTIONS}
    if method == "ping":
        return {}
    if method == "tools/list":
        state["tools"] = build_tools(load_spec())
        return {"tools": [t["spec"] for t in state["tools"].values()]}
    if method == "tools/call":
        if "tools" not in state:
            state["tools"] = build_tools(load_spec())
        return call_tool(state["tools"], params.get("name", ""), params.get("arguments") or {})
    raise LookupError(f"Method not found: {method}")


def main() -> None:
    out, state = sys.stdout.buffer, {}
    try:
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            msg = json.loads(line)
            if "id" not in msg:
                continue  # notifications need no answer
            try:
                reply = {"jsonrpc": "2.0", "id": msg["id"], "result": handle(msg, state)}
            except LookupError as exc:
                reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": str(exc)}}
            except Exception as exc:  # keep serving; the client sees why this one failed
                reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": str(exc)}}
            out.write(json.dumps(reply).encode("utf-8") + b"\n")
            out.flush()
    finally:
        stop_started()


if __name__ == "__main__":
    main()
