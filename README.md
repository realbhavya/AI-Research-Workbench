# Local White-Box AI Workbench — Phase 3 Full-Stack

A 100% local, open-weight, white-box AI research workbench combining a **FastAPI + PyTorch** interpretability, surgery, and live architecture-editing backend with a **React 18 + TypeScript + Vite 5 + React Flow 11** dark UI.

## What's Included (Phase 1 + Phase 2 + Phase 3)

### Phase 1 — Foundation & N-Model DAG
- Built-in toy sandboxes (`xor_mlp`, `mod_add_mlp`), Hugging Face / GPT-2 causal LMs, and `.safetensors` / `.pt` overlays.
- Semantic Zoom Viewer (`0 · Macro`, `1 · Heatmap`, `2 · Neuron/Edge`) with canonical `(out, in)` view for `nn.Linear` & `Conv1D`.
- Parameter & structural surgery: direct weight/bias edits, edge muting, function-preserving skip wires, dormancy controls (`active`, `soft_mute`, `hard_zero`, `physical_slice`, Solo Mode), and read-only dormancy suggestions (`wanda`, `activation_freq`).
- Two-level Delta Branching (SQLite + `safetensors` deltas + Graph Snapshots) with Windows-safe handle cleanup.
- N-Model DAG Engine with aggregators (`passthrough`, `concat`, `mean`, `weighted_sum`), bounded feedback loops, LRU GPU offloading, and dirty-subgraph caching.

### Phase 2 — Interpretability & Tracer Engine
- Token/Sample × Neuron Tracer (`POST /models/{id}/trace/run`) with heatmap, one-click Token-to-Mute, and reverse lookups.
- Flow & Logit Lens (attention matrices / Grad×Input saliency flow & direct readout trajectory).
- Causal Activation Patching (`POST /models/{id}/trace/patch`) with layer and neuron recovery sweeps.
- Contrastive Concept Scan & reversible hook-based concept steering vectors (`/steering/*`).
- Micro-SAE sparse feature decomposition, Taylor-attribution circuit discovery with temporary faithfulness test, model comparison, Markdown reports persisted in SQLite (`trace_runs`), and `WS /ws/live`.

### Phase 3 — Synced `nn.Module` Code Editor, Precision, Bench & Export
- **Synced `nn.Module` Code Editor** (`GET /models/{id}/arch/code`, top-bar **Code** tab): AST layer line-range sync with **Jump to Code** from both the Macro canvas and Inspector, plus `torch.fx.symbolic_trace` / module DAG fallback inspector.
- **Isolated Dry-Run Validator** (`POST /models/{id}/arch/validate`): AST safety/syntax diagnostics + isolated subprocess meta/CPU shape & finiteness validator, color-coded architecture diff (`added` / `removed` / `shape_changed` / `unchanged`), and smart weight-transfer plan.
- **Live Architecture Editing with Smart Weight Transfer** (`POST /models/{id}/arch/apply`, `/arch/revert`): `preserve`, function-preserving `net2net` widening, `slice`, `zero_pad`, and `zero_init` / `identity_if_square` / `keep_init` for new layers — with automatic snapshot rollback on runtime error or NaN/Inf.
- **Branch Persistence for Architecture & Precision**: `commit_branch()` / `checkout_branch()` persist `arch_source`, full weights when modified, and `precision_map`.
- **Sandboxed Surgery Script Runner** (`POST /models/{id}/script/run`): AST-whitelisted `session.*` replay runner with automatic rollback on failure or non-finite output.
- **Reversible Per-Layer Mixed Precision** (`POST /models/{id}/precision`, `/precision/reset`): `FP32`, `BF16`, `INT8`, `INT4` quantization simulation backed by FP32 weight snapshots.
- **Isolated Custom Op Benchmark** (`POST /models/{id}/bench/custom_op`): subprocess latency and numeric parity benchmark vs. `F.linear(x, w, b)`.
- **Standalone Zero-Dependency Export** (`POST /models/{id}/export`, `GET /models/{id}/exports`, `GET /models/{id}/exports/{name}/download`): bundles `model_def.py`, weights (`.safetensors` or `.pt`), `config.json`, `infer.py`, `README.md`, and a downloadable `.zip`.

## Quick Start

### Windows (PowerShell)
**Terminal 1 — Backend**
```powershell
Expand-Archive -Path .\ai-workbench-phase3-full.zip -DestinationPath . -Force
cd .\ai-workbench\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python verify_phase1.py
python verify_phase2.py
python verify_phase3.py
uvicorn app.main:app --reload --port 8000
```
**Terminal 2 — Frontend (Node.js 18+)**
```powershell
cd .\ai-workbench\frontend
npm install
npm run build
npm run dev
```

### macOS / Linux
```bash
# Terminal 1 — Backend
unzip ai-workbench-phase3-full.zip
cd ai-workbench/backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python verify_phase1.py && python verify_phase2.py && python verify_phase3.py
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend
cd ai-workbench/frontend
npm install && npm run build && npm run dev
```

- **Workbench UI:** http://localhost:5173
- **Swagger API Docs:** http://127.0.0.1:8000/ (redirects to `/docs`)
