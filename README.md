# AI Workbench

**A local, white-box lab for opening up neural networks and editing them: from a 67-parameter XOR network to 9B 4-bit quantized hybrid VLMs and GGUFs like Qwen3.5-9B on a 6 GB GPU.**

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.3+" src="https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img alt="CUDA optional" src="https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia&logoColor=white"></a>
  <a href="https://huggingface.co/docs/transformers"><img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI 0.115+" src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white"></a>
  <a href="https://react.dev/"><img alt="React 18" src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black"></a>
  <a href="https://www.typescriptlang.org/"><img alt="TypeScript 5" src="https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white"></a>
  <a href="https://vite.dev/"><img alt="Vite 5" src="https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white"></a>
</p>
<p align="center">
  <a href="#let-an-ai-drive-the-workbench-mcp"><img alt="MCP server" src="https://img.shields.io/badge/MCP-server-6E56CF?logo=modelcontextprotocol&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: personal use only" src="https://img.shields.io/badge/license-personal%20use%20only-orange"></a>
  <a href="https://github.com/realbhavya/AI-Research-Workbench/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/realbhavya/AI-Research-Workbench"></a>
</p>

AI Workbench lets you look inside a model, change any part of it, and measure what the change did. You can view layers, neurons and individual weights; edit them by hand; switch off attention heads or whole Transformer blocks; rewrite a fact the model knows; trace which components produce an answer; and save every variant as a branch you can return to. Everything runs on your own machine with open weights.

It is built for researchers, students and engineers who want to *see* how a network works rather than treat it as a black box, and who want the numbers they get to hold up.

- **Backend:** FastAPI + PyTorch + Hugging Face Transformers
- **Frontend:** React 18 + TypeScript + Vite 5 + React Flow 11
- **AI access:** a built-in MCP server, so Claude or another AI client can run experiments for you in plain English

![Demo: running an input through a tiny network, hovering a neuron, skipping block 4 of GPT-2 so it answers Paris, and reading the logit lens](docs/screenshots/demo.gif)
<p align="center"><sub>30-second tour: run a tiny network, inspect its neurons, skip one block of GPT-2 (it then answers "Paris"), and see where the answer forms with the logit lens.</sub></p>

---

## Contents

- [Highlights](#highlights)
- [Screenshots](#screenshots)
- [What you can do](#what-you-can-do)
- [Built-in models](#built-in-models)
- [Getting started](#getting-started)
- [Can I trust the numbers?](#can-i-trust-the-numbers)
- [Let an AI drive the workbench (MCP)](#let-an-ai-drive-the-workbench-mcp)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [API](#api)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Known limitations](#known-limitations)
- [Methods and references](#methods-and-references)
- [Contributing](#contributing)
- [License](#license)

---

## Highlights

- **Every number is reachable.** Zoom from a model's layers to a heatmap of one layer's weights, to a table with one row per neuron, and edit any value.
- **Transformer surgery.** Switch heads, blocks, attention, MLPs and normalisations on and off; move, copy or delete blocks; replace attention with an LSTM or GRU and train it to imitate; resize the context, width, heads, MLP or vocabulary.
- **Fact editing with leak checks.** Change what a model answers for a subject using ridge-covariance ($C^{-1}$) weighting and optional multi-layer MEMIT-style spreading (`spread_layers=1..5`), then see whether the edit spread to similar subjects it never trained on.
- **Universal open-weight loading.** Load BF16/FP32 safetensors, **4-bit NF4 / 8-bit (`bitsandbytes`)**, `device_map="auto"` GPU+CPU offloading, native PyTorch **GGUF** files (with automatic in-place `int4`/`int8` quantization), streaming native `qwen35` GGUFs (`0.8B`–`9B`, including CPU I/O offload + `_Int8CPULinear` spill), hybrid DeltaNet+Attention **VLMs** (`Qwen3.5`, `Gemma3`), `subfolder`, and opt-in `trust_remote_code` across 14 verified Hugging Face architecture families — with honest per-model `capabilities` reporting.
- **Find Input & Abliterate.** Search for prompts that elicit a target output via gradient-guided token search (**GCG**), and extract, tweak live, or permanently bake behavioral/refusal directions across *any* model type with held-out KL capability checks.
- **Interpretability tools.** Neuron tracing, logit lens, causal activation patching, concept steering, sparse autoencoders, and circuit discovery (including 4 built-in 8-prompt task presets) — plus quantized (`int4`/`int8`) support for weight/edge edits, widening, block layout, fact editing, SAE, and neuron-level circuits — each compared against a fair baseline.
- **Nothing is lost.** Undo, named branches, snapshots and automatic rollback on failure.
- **Honest measurement.** Side effects are measured on held-out sentences, circuits are compared with random circuits of the same size, and every result says how many prompts it comes from.
- **Experiment log.** Every change is recorded with its inputs and results, and can be downloaded as a Markdown report with library versions and GPU.
- **Built-in guidance.** A 36-page spotlight tutorial that points at each part of the screen, plus chapter-by-chapter documentation.

---

## Screenshots

| | |
|:---:|:---:|
| ![Layers of the XOR model after running the input 1, 0](docs/screenshots/xor_layers.png) | ![Every neuron and connection of the XOR model, with the value each neuron produced](docs/screenshots/xor_neurons.png) |
| **Layers:** run an input and see how strongly each layer fired | **Neurons:** every neuron and weight; click a line to change it |
| ![Tracer activations: one card per GPT-2 layer and a heatmap of neuron activations per token](docs/screenshots/tracer.png) | ![Attention flow and logit lens for the prompt The capital of France is](docs/screenshots/tracer_lens.png) |
| **Tracer:** activations of every layer, per token | **Logit lens:** what each block of GPT-2 would predict ("France" appears at block 9) |
| ![The XOR model as editable PyTorch code](docs/screenshots/code.png) | ![Three models joined in a graph, with an aggregator and the result of a run](docs/screenshots/graph.png) |
| **Code:** the model as an editable `nn.Module`, with validation and rollback | **Graph:** wire models together and run them as one |

![GPT-2 Small with three attention heads switched off: the original and edited text side by side, with the change in each next-word probability](docs/screenshots/gpt2_blocks.png)
<p align="center"><sub>Blocks view: GPT-2 Small with three attention heads switched off (✕), original and edited continuations side by side.</sub></p>

![The spotlight tutorial pointing at the Layers button, with step-by-step instructions](docs/screenshots/tutorial.png)
<p align="center"><sub>The built-in tutorial dims the screen and points at each control as it explains it.</sub></p>

---

## What you can do

The app has five tabs (keys **1** to **5**). Switching tabs changes nothing: loaded models stay loaded.

### 1 · Model: see and change one model

- **Semantic zoom:** `0 · Macro` (layers as boxes), `1 · Heatmap` (one square per weight, with statistics), `2 · Neuron / Edge` (every weight and bias in a table).
- **Neuron view:** inputs, hidden neurons and outputs as circles; hover to isolate connections, click a line to change that one weight.
- **Try an input** and see every layer's values; **inject** a value into any neuron or **read** any neuron's value.
- **Direct edits:** set, soft-mute (reversible), hard-zero or restore any weight or bias.
- **Neurons:** switch neurons off (`soft_mute`, `hard_zero`, `physical_slice`, Solo mode), and get read-only suggestions of which ones matter least (`wanda`, activation frequency).
- **Arrows between layers:** change their strength, prune the weakest connections, cut, bypass a layer, or insert a new layer on the arrow (it starts as an identity, so the output does not change).
- **Grow the model:** add inputs, outputs and neurons to any layer; add skip connections.
- **Mixed precision:** simulate `FP32`, `BF16`, `INT8` or `INT4` per layer, reversibly.
- **Pictures and memory:** a CNN with an 8×8 drawing grid and feature maps; LSTM and GRU models shown unit by unit over time.

### Language models (GPT-2 and Llama-style models)

- **Blocks view:** every Transformer block and attention head; switch any of them off and compare the original and edited text side by side.
- **Inside a block:** switch attention, the MLP or each normalisation off, or swap the activation function.
- **Reorganise:** move, copy and delete blocks.
- **Add parts:** adapters and other parts with a strength slider, or your own PyTorch code (checked by a safety filter).
- **Replace parts:** put an LSTM or GRU, or your own code, in place of attention or the MLP, and train it to imitate the original.
- **Resize:** context length, width, number of heads, MLP size and vocabulary; new words start as the average word.
- **Change a fact:** a ridge-covariance ($C^{-1}$) MLP edit with optional multi-layer MEMIT-style spreading (`spread_layers=1..5`), keyed on the subject you name (see [below](#can-i-trust-the-numbers)).
- **Teach it:** LoRA training with gradient checkpointing for low-VRAM GPUs on your own example sentences, scored on separate test sentences.
- **Hugging Face:** search (with `limit`) and inspect repos (size, gating, custom code, **GGUF files**), load any open-weight causal LM, hybrid VLM (`Qwen3.5`, `Gemma3`), local folder, or `.safetensors`/`.gguf` file (including native streaming `qwen35` GGUFs and automatic in-place `int4`/`int8` GGUF quantization) in BF16, FP32, **8-bit**, or **4-bit NF4** (`bitsandbytes`) with optional `device_map="auto"` offloading, `subfolder`, and opt-in `trust_remote_code`.

### 2 · Tracer: find out why

- **Neuron tracer:** which neurons react to which token or sample, with one-click muting.
- **Flow and logit lens:** attention and gradient×input saliency, and what each layer would predict.
- **Causal activation patching:** which layer (and which neurons) carries the difference between a clean and a corrupted prompt; patch every position or only the last word; average over several prompt pairs.
- **Contrastive concept scan and steering vectors:** find a direction for a concept and push the model along it, reversibly.
- **Sparse autoencoder:** decompose a layer into sparse features, with explained variance on held-out tokens.
- **Circuit discovery:** Taylor attribution of edges (or neurons on 4-bit/8-bit models), with 4 built-in 8-prompt task presets (`capitals`, `landmarks`, `antonyms`, `arithmetic`), tested by ablation against a random circuit of the same size and on held-out prompts.
- **Find Input (`7 · Find Input`):** read-only **GCG prompt inversion** — specify a desired output (plus optional prefix, starting text, fluency weight, `min_prob`, target-word/subword banning, and ASCII filter) to discover inputs that elicit it, verified by honest decode → re-tokenize → greedy generation.
- **Abliterate (`8 · Abliterate`):** universal directional ablation across Transformer/hybrid/VLM blocks, SSM/Mamba stacks, and non-LM PyTorch layers — extract mean-difference directions with Cohen's $d$ separation & unembedded top tokens, tweak strength ($\alpha$) live via **reversible hooks** (all precisions/devices) or **bake into weights** (float + 4-bit/8-bit dequantize/re-quantize), and verify Before vs After alongside **held-out KL drift**.
- **Model comparison and reports:** per-layer weight differences, and Markdown reports saved with each run.

### 3 · Code: the same model as Python

- The model as an editable `nn.Module`, synced with the canvas (**Jump to Code**).
- **Validate** before applying: syntax and safety checks, and a dry run in a separate process that checks shapes and finite outputs.
- **Apply** with smart weight transfer (`preserve`, Net2Net widening, `slice`, `zero_pad`, and identity or zero initialisation for new layers); it rolls back automatically on errors or NaN/Inf.
- **Scripts:** replay a list of `session.*` changes in a sandbox, with rollback.
- **Benchmarks:** time a custom operation against `F.linear` and check it gives the same numbers.
- **Export:** a standalone package with `model_def.py`, weights (`.safetensors` or `.pt`), `config.json`, `infer.py` and a README, also as a `.zip`.

### 4 · Graph: wire models together

- Connect several models in a graph, with aggregators (`passthrough`, `concat`, `mean`, `weighted_sum`), bounded feedback loops, and full CRUD (`POST` / `DELETE /graphs/{id}`).
- Run the whole graph and see how a change in one model spreads to the others.
- Least-recently-used GPU offloading, and caching of the parts of the graph that did not change.

### 5 · Bridge: combine models

- Merge models of the same shape with `linear`, `soup`, `slerp`, `task_arithmetic`, `ties` or `dare`.
- A compatibility check that warns when two models were trained separately, because averaging their weights rarely works.
- Strategy cards that recommend how to combine two models, and a latent-projection micro-benchmark.

### Keeping your work

- **Undo** (`Ctrl+Z`) takes back the last change; up to 10 steps are kept, fewer for large models when memory is short.
- **Delta branches:** commit the current state under a name and switch between versions. Branches store only what changed, in SQLite plus `safetensors`.
- **Graph snapshots** and saved layouts.
- **Unload** a model (✕ in the left panel) to free its CPU and GPU memory. The status bar shows GPU memory in use.

---

## Built-in models

| Key | Model | Hardware |
|---|---|---|
| `xor_mlp` | XOR toy MLP (2 → 6 → 6 → 1) | CPU, instant |
| `mod_add_mlp` | Modular-addition MLP (10 → 16 → 16 → 5) | CPU, instant |
| `cnn_shapes` | CNN: 8×8 pictures → line / cross / square | CPU, a few seconds |
| `lstm_recall` | LSTM: remember the first of six 0/1 values | CPU, instant |
| `gru_recall` | GRU: remember the first of six 0/1 values | CPU, instant |
| `gpt2` | GPT-2 Small (~124M parameters) | CPU, or a GPU with 4–8 GB |

It can also load open-weight causal language models, hybrid DeltaNet+Attention VLMs (`Qwen3.5`, `Gemma3`), and native GGUF files (`llama`, `qwen2`, `qwen3`, `qwen35`, `gemma2/3`, `mistral`, `phi3`, `gpt2`, etc.) with automatic in-place `int4`/`int8` quantization from Hugging Face or a local folder (`source_type: "huggingface"`), plus `.safetensors` / `.pt` weight overlays. Verified structurally across 14 Hugging Face architecture families and end-to-end on GPT-2 Small, SmolLM2-360M, `Qwen/Qwen2.5-0.5B` (`int4` NF4 & `int8`), `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`int4` & BF16), `Qwen/Qwen3.5-2B` (NF4), `huihui-ai/Huihui-Qwen3.5-2B-abliterated` (NF4), and `unsloth/Qwen3.5-{0.8B,2B,4B,9B}-GGUF` (`Q4_K_M`/`Q3_K_M`, fitting `9B` on a 6 GB GPU).

---

## Getting started

### Prerequisites

- **Python 3.10+** (developed on 3.14)
- **Node.js 18+**
- **Optional:** an NVIDIA GPU with CUDA for language models. Developed on an RTX 3060 Laptop GPU (6 GB); the toy models run instantly on CPU.

### 1. Backend

```bash
git clone https://github.com/realbhavya/AI-Research-Workbench.git ai-workbench
cd ai-workbench/backend

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

`pip install -r requirements.txt` installs the CPU build of PyTorch on most systems. For a GPU, install the CUDA build first, using the command for your system from [pytorch.org](https://pytorch.org/get-started/locally/), then install the requirements.

Start the API:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend

In a second terminal:

```bash
cd ai-workbench/frontend
npm install
npm run dev
```

Open **http://localhost:5173**. The API's interactive docs are at **http://127.0.0.1:8000/docs**.

### 3. First steps

1. Click **Tutorial → Run the walkthrough** for a guided tour of every feature, or **Load** to pick a model.
2. Load **XOR toy MLP**, type `1, 0` into **Try an input**, and press **Run**.
3. Double-click a layer to see its weights; click one and change it; press **Undo**.
4. Load **GPT-2 Small**, open **Blocks**, switch off a head and press **Compare text**.

### Access token

Every API call and the live WebSocket need the header `X-Workbench-Token`, so no other program or web page on your machine can drive the backend. The token is created on first start in `workspace/.token` (or set `WB_TOKEN`). The Vite dev server and the MCP server read the same file and send it for you. In Swagger, paste the token under **Authorize**. Only `/health` and the docs are open without it.

---

## Can I trust the numbers?

A model-editing tool can easily produce numbers that look good and mean little. The workbench is designed to avoid the common traps, and to say so when a result is weak.

| Tool | What it does to stay honest |
|---|---|
| **Impact of any change** | Measured on **held-out check sentences** that are never trained on, reported as mean ± spread with the worst sentence. Set your own under **Blocks → Check sentences and rewordings** or with `POST /models/{id}/checks`. |
| **Change a fact** | Keyed on the **subject** you name. It is trained to leave the same sentence unchanged for the 26 subjects the model sees as most like yours, and **reports leaks on subjects it never trained on**, the most similar first, in the original sentence and in your rewordings. Add 1–3 phrasings under **Also train on** so the fact carries over to other wordings. Warns when the edit leaks or a check sentence changes. |
| **Teach** | Reports loss on separate **test sentences** next to the training loss, and drift on the check sentences. |
| **Activation patching** | Refuses prompts of different token lengths, compares the two answers you name, averages over several prompt pairs, and can patch only the last word (patching every position mostly shows where the subject is). |
| **Circuit discovery** | Always compared with a **random circuit of the same size**; scored over several prompts of one task, with every 4th held out; edges scored for the ablation used (mean ablation by default); below 35% of edges it prunes in rounds. Says plainly when a circuit does not beat chance. |
| **Sparse autoencoder** | Never uses more features than training samples, and reports explained variance on **held-out tokens**. |
| **Find Input (GCG)** | Decodes, re-tokenizes and greedily verifies every candidate prompt; flags retokenization drift, high perplexity (adversarial vs readable), and missing exact matches honestly. |
| **Abliterate (directional ablation)** | Measures held-out **KL divergence** and perplexity drift on `check_prompts` disjoint from your prompt sets, reports orthogonality residuals (including 4-bit re-quantization noise), and warns if `held_out_kl > 0.5`. |
| **Toy models** | Labelled as scored on their training data, which for them is every possible input. |
| **Merging** | Warns when two models were trained separately. |

Example from GPT-2 Small (each edit takes about 2 seconds on a laptop GPU): moving the Eiffel Tower to *Rome* raised *Rome* for the closest held-out subject, the Statue of Liberty, only from 3.5% to 5–7%, and left the Louvre unchanged. Editing Michael Jordan's sport to *golf* moved Larry Bird from 7.6% to 9.9%. Neither edit was flagged as a leak. With two extra phrasings under **Also train on**, a held-out rewording of the edited fact went from 0.6% to 98%.

---

## Let an AI drive the workbench (MCP)

`backend/mcp_server.py` is a [Model Context Protocol](https://modelcontextprotocol.io) server. Connect an AI client to it and ask in plain English, for example *"load GPT-2, switch off block 0 and show me how the text changes"*. The AI loads models, changes them, runs them and reports the results, while the browser updates live.

- **Every backend action is a tool.** **87 tools** are generated from the backend's own OpenAPI schema (including `find_input`, `abliterate_*`, and `delete_model_graph`), so new endpoints appear automatically.
- **It starts the app** if it isn't running (backend, UI and a browser tab), and stops only what it started when the client disconnects.
- **It guides the AI to measure honestly:** set check sentences, give a subject and rewordings, use several prompts, and report baselines.
- **Large results** (over 40k characters) are saved to `workspace/mcp_results/`, and the AI gets a preview and the file path.

**Claude Code:** the repository's `.mcp.json` sets it up; approve the `workbench` server when asked. From anywhere else:

```bash
claude mcp add workbench -- "<repo>/backend/.venv/Scripts/python.exe" "<repo>/backend/mcp_server.py"
```

**Claude Desktop, Cursor and other clients:**

```json
{
  "mcpServers": {
    "workbench": {
      "command": "<repo>/backend/.venv/Scripts/python.exe",
      "args": ["<repo>/backend/mcp_server.py"]
    }
  }
}
```

On macOS and Linux the interpreter is `<repo>/backend/.venv/bin/python`.

> **Security:** a connected AI has the same powers as the UI, including the code editor and scripts (behind the safety filter). Connect only AI clients you trust.

---

## Architecture

```mermaid
flowchart LR
    UI["Browser UI<br/>React + React Flow"] -->|"/api, /ws"| Vite["Vite dev server<br/>adds the access token"]
    Vite --> API["FastAPI backend<br/>token check · per-model + global GPU locks · experiment log"]
    AI["AI client<br/>Claude, Cursor, ..."] -->|stdio| MCP["mcp_server.py"]
    MCP -->|HTTP + token| API
    API --> Engine["Engine<br/>runtime · llm · gguf_qwen35 · facts · teach · tracer<br/>invert · abliterate · architect · graph · merger · bridge"]
    Engine --> Torch["PyTorch + Transformers<br/>CPU / CUDA"]
    API --> Store[("workspace/<br/>SQLite · safetensors deltas · exports")]
    API -.->|"live events"| UI
```

- **Requests on one model take turns**, so the browser and an AI cannot edit it at the same time, while other models stay free. Heavy CUDA jobs are serialized via a global GPU lock, idle non-quantized CUDA models auto-offload to CPU (LRU) when VRAM is tight, and loading, graphs and merging wait for every model.
- **Changes are undoable:** each change snapshots the model state and restores it if anything fails, including running out of GPU memory, which returns a clear `503` message.
- **Everything is local.** Models come from Hugging Face or your disk; nothing is sent elsewhere.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `WB_TOKEN` | contents of `workspace/.token` | API access token |
| `WB_WORKSPACE` | `./workspace` | Where branches, the SQLite store, exports and logs are kept |
| `WB_URL` | `http://127.0.0.1:8000` | Backend address used by the MCP server (it only auto-starts the UI with the default) |

The Vite dev server proxies `/api` and `/ws` to `127.0.0.1:8000`.

---

## API

The full, interactive reference is at **http://127.0.0.1:8000/docs**. Main groups:

| Group | Examples |
|---|---|
| Models | `GET /models/catalog`, `POST /models/load`, `GET /models`, `DELETE /models/{id}` |
| Inspect and run | `GET /models/{id}/graph`, `POST /models/{id}/infer`, `POST /models/{id}/eval` |
| Edit | `POST /models/{id}/surgery/edit`, `/surgery/edge`, `/surgery/link`, `/surgery/layer/insert`, `/precision`, `/undo` |
| Language models | `GET /models/{id}/blocks`, `POST /models/{id}/blocks/fact`, `/blocks/teach`, `/blocks/resize`, `/blocks/generate` |
| Measurement | `GET`/`POST /models/{id}/checks` |
| Tracer | `POST /models/{id}/trace/run`, `/trace/patch`, `/trace/sae`, `/trace/circuit`, `/trace/invert`, `/steering/*` |
| Abliterate | `POST /models/{id}/abliterate/scan`, `/abliterate/apply`, `/abliterate/evaluate`, `/abliterate/clear` |
| Code | `GET /models/{id}/arch/code`, `POST /models/{id}/arch/validate`, `/arch/apply`, `/script/run`, `/export` |
| Branches | `POST /models/{id}/branches/commit`, `/branches/checkout` |
| Graphs and merging | `GET`/`POST /graphs`, `DELETE /graphs/{id}`, `/graphs/*`, `POST /graphs/{id}/merge`, `POST /bridge/recommend` |
| Hugging Face | `GET /hf/search`, `GET /hf/info` |
| Experiment log | `GET /experiments`, `GET /experiments/report` |
| Live updates | `WS /ws/live` (pass the token as `?token=`) |

Example:

```bash
TOKEN=$(cat workspace/.token)
curl -s -X POST http://127.0.0.1:8000/models/load \
  -H "X-Workbench-Token: $TOKEN" -H "Content-Type: application/json" \
  -d '{"model_key": "xor_mlp", "model_id": "xor", "device": "cpu"}'
```

---

## Project structure

```
ai-workbench/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app: routes, token check, locks, experiment log
│   │   ├── schemas.py         # request models
│   │   ├── hf_routes.py       # Hugging Face search and info
│   │   ├── phase4_routes.py   # merging and bridge routes
│   │   ├── models/toy.py      # built-in toy, CNN, LSTM and GRU models
│   │   └── engine/
│   │       ├── runtime.py     # model sessions and their state
│   │       ├── llm.py         # Transformer blocks, heads and parts
│   │       ├── gguf_qwen35.py # native streaming GGUF loader for hybrid Qwen3.5 (0.8B–9B)
│   │       ├── facts.py       # ridge-covariance & multi-layer MEMIT fact editing with leak checks
│   │       ├── teach.py       # LoRA and imitation training
│   │       ├── tracer.py      # tracing, patching, SAE, circuits (float + int4/int8) & task presets
│   │       ├── invert.py      # GCG prompt inversion (Find Input)
│   │       ├── abliterate.py  # universal directional ablation (hooks + weight bake)
│   │       ├── architect.py   # code editing, weight transfer, undo
│   │       ├── diff.py        # before/after impact measurement
│   │       ├── graph.py       # multi-model graphs
│   │       ├── merger.py      # model merging
│   │       ├── bridge.py      # strategy cards, offloading
│   │       └── store.py       # SQLite store, branches, experiment log
│   ├── mcp_server.py          # MCP server for AI clients
│   ├── requirements.txt
│   └── verify_*.py            # self-checks (see Testing)
├── frontend/
│   └── src/
│       ├── App.tsx            # layout, tabs, live updates
│       ├── api.ts, types.ts   # typed API client
│       ├── tutorial.ts        # the spotlight walkthrough
│       ├── docs.ts            # chapter documentation
│       └── components/        # canvases, panes, tutorial, help
├── docs/
│   ├── TEST_RESULTS.md        # full QA audit & benchmark report
│   └── screenshots/           # images used in this README
├── verify_ui.py               # browser checks (Playwright)
├── .mcp.json                  # MCP setup for Claude Code
└── workspace/                 # created at run time; not for version control
```

---

## Testing

Each part of the system has a self-check script. Run them from `backend/` with the virtual environment active:

| Script | Covers |
|---|---|
| `python verify_phase1.py` | Loading, zoom, surgery, branches, graphs |
| `python verify_phase2.py` | Tracer, patching, steering, SAE, circuits, reports |
| `python verify_phase3.py` | Code editor, validation, weight transfer, precision, export |
| `python verify_phase4.py` | Merging, strategy cards, offloading |
| `python verify_fixes.py` | 14-architecture HF matrix, `int4`/`int8` surgery/circuits/MEMIT, `qwen35` GGUF (`v_ratio=4`, `_Int8CPULinear` spill), language-model surgery, fact editing and leak checks, honest measurement, GPU locks, GPU-memory errors, and regressions |
| `python verify_mcp.py` | The MCP server end to end, on its own port and scratch workspace |
| `python ../verify_ui.py` | The UI in a real browser (needs both servers running and `pip install playwright && playwright install chromium`) |

The frontend type-checks and builds with `npm run build` (`npx tsc --noEmit --noUnusedLocals --noUnusedParameters`).

See **[docs/TEST_RESULTS.md](docs/TEST_RESULTS.md)** for the full independent QA audit, multi-model matrix (`xor_mlp`, `mod_add_mlp`, `gpt2`, `Qwen2.5-0.5B` `int4`/`int8`, `Qwen2.5-1.5B-Instruct-GGUF`, `Qwen3.5-2B` NF4, `Huihui-Qwen3.5-2B-abliterated`, `unsloth/Qwen3.5-{0.8B,2B,4B,9B}-GGUF`, and 14 HF architecture families), `Find Input` & `Abliterate` benchmarks, Playwright DOM check, and defect resolution log (**138 PASS initial → 0 open P0/P1 bugs, 87 MCP tools verified, 0 app-origin HTTP 4xx/5xx in live Chrome**).

---

## Known limitations

- **Fact edits** use ridge-covariance key weighting ($C^{-1}$) and optional multi-layer MEMIT-style spreading (`spread_layers=1..5`), which reduces distortion compared to a plain rank-one update, though very close subjects can still shift slightly and wordings that move the subject only carry over when you train on more phrasings.
- **Circuits** found from a single prompt mathematically describe that sentence, not the task. Use the built-in 8-prompt task presets (`capitals`, `landmarks`, `antonyms`, `arithmetic`) or supply several prompts for held-out scoring.
- **GPU memory:** heavy CUDA jobs are now serialized via a global GPU lock, idle non-quantized CUDA models auto-offload to CPU when VRAM is tight, and LoRA teaching enables gradient checkpointing. A single model larger than your GPU VRAM still requires `device_map="auto"` or quantization.
- **Quantized models (`int4`/`int8`):** direct single-weight edits, edge edits, MLP widening, block reordering/deleting, fact editing, and neuron-level Taylor circuit discovery now all work alongside live hooks, head scaling, steering, LoRA teaching, Tracer, SAE, `Find Input`, and `Abliterate`. Re-quantizing edited weights introduces small rounding noise and is in-place (not undoable via snapshot; reload to restore original packed bytes). Full model `resize_model` and duplicating blocks still require BF16/FP32.
- **GGUF models:** GGUF checkpoints can now be quantized in-place to 4-bit NF4 / 8-bit on load (auto-selected when BF16 exceeds 60% of free VRAM — cutting `Qwen2.5-1.5B-Instruct-GGUF` from `~3.4 GB` to `~1.55 GB`, `Qwen3.5-0.8B-GGUF` from `~1.46 GB` to `~0.77 GB`, `Qwen3.5-2B-GGUF` auto-`int4` at `~1.66 GB`, `Qwen3.5-4B-GGUF` streaming `auto → int4` at `~3.20 GB`, and **`Qwen3.5-9B-GGUF` with `device_map="auto"` CPU I/O offload + `_Int8CPULinear` spill fitting all `32/32` blocks on a 6 GB GPU at `~3.50 GB` VRAM**), and `qwen35` GGUFs are supported via a native streaming `gguf.GGUFReader` loader ([gguf_qwen35.py](backend/app/engine/gguf_qwen35.py)) with verified exact (`0.00e+00` diff) GatedDeltaNet grouped-value-head reordering (`v_ratio=4` synthetic + real `0.8B`, `2B`, `4B`, `9B`, and untied `output.weight`). Initial CPU dequantization of large GGUFs is still slower than safetensors.
- **Language-model architectures:** verified structurally across 14 Hugging Face families (`gpt2`, `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_5`, `gemma2`, `gemma3`, `phi3`, `gpt_neox`, `opt`, `starcoder2`, `falcon`) and end-to-end on GPT-2 Small, SmolLM2-360M, `Qwen2.5-0.5B` (`int4` NF4 & `int8` `Linear8bitLt`), `Qwen2.5-1.5B-Instruct-GGUF` (`int4` & BF16), `Qwen3.5-0.8B-GGUF` (`int4` & BF16), `Qwen3.5-2B-GGUF` (`auto → int4`), `Qwen3.5-4B-GGUF` (`auto → int4`), `Qwen3.5-9B-GGUF` (`auto → int4` + `device_map="auto"`), and `Qwen3.5-2B` (`int4` NF4). Widening fused `gate_up_proj` MLPs (Phi-3) and MoE blocks (`qwen3_moe`) are not supported yet.
- **Code execution:** the code editor, scripts and custom parts run Python on your machine behind an AST safety filter. Treat the app as a local tool and do not expose it to a network.
- **Single user:** the app is designed to run locally for one person.

---

## Methods and references

- Fact editing follows **ROME** (Meng et al., *Locating and Editing Factual Associations in GPT*, NeurIPS 2022) and **MEMIT** (Meng et al., *Mass-Editing Memory in a Transformer*, ICLR 2023).
- **Activation patching / causal tracing**, as in Meng et al. (2022) and Wang et al., *Interpretability in the Wild*, 2022.
- **Sparse autoencoders** for features: Bricken et al., *Towards Monosemanticity*, Anthropic, 2023.
- **Logit lens**: nostalgebraist, 2020.
- **Net2Net** function-preserving widening: Chen et al., ICLR 2016.
- **LoRA**: Hu et al., ICLR 2022.
- **Merging:** model soups (Wortsman et al., 2022), task arithmetic (Ilharco et al., 2023), TIES-Merging (Yadav et al., 2023), DARE (Yu et al., 2023).
- **Pruning scores** (`wanda`): Sun et al., *A Simple and Effective Pruning Approach for LLMs*, 2023.
- **Prompt inversion (GCG):** Zou et al., *Universal and Transferable Adversarial Attacks on Aligned Language Models*, 2023.
- **Directional ablation (abliteration):** Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, 2024.

---

## Contributing

Issues and pull requests are welcome. By opening a pull request you agree that your contribution may be distributed under this project's [license](#license), including under any permission the author grants to others. Before opening a pull request:

1. Run the `verify_*.py` scripts that cover your change, and `npm run build` for frontend changes.
2. Add a check to the matching script for any new behaviour.
3. Keep results honest: a new measurement should report its baseline and how many prompts it comes from.

---

## License

**Free for personal use. Commercial use and any use by an organisation need permission.**

AI Workbench is released under the [AI Research Workbench Personal Use License 1.0](LICENSE), adapted from the PolyForm Noncommercial License 1.0.0.

| Use | Allowed? |
|---|---|
| An individual using, studying, changing or sharing it for personal, non-commercial purposes (learning, research, hobby projects) | Yes, free |
| Any commercial use: in a product or service, for paid or client work, or selling it | Only with written permission |
| Any use by or for an organisation: companies, universities, schools, labs, charities, government bodies | Only with written permission |

Copies and changed versions you share must keep the same license and the copyright notice. To ask for permission, contact [@realbhavya](https://github.com/realbhavya).

This is a source-available license, not an open-source one: it limits who may use the software and for what.
