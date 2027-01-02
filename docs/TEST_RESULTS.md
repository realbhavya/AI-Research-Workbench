# AI Workbench — Test Results & Benchmark Report

<p align="center">
  <img alt="QA Audit" src="https://img.shields.io/badge/QA%20Audit-138%20PASS%20%7C%2011%20WARN%20%7C%203%20FAIL-brightgreen">
  <img alt="Post-Fix" src="https://img.shields.io/badge/Post--Fix-0%20Open%20P0%2FP1%20Bugs-blue">
  <img alt="MCP Tools" src="https://img.shields.io/badge/MCP%20Tools-87%20Verified-6E56CF">
  <img alt="Models" src="https://img.shields.io/badge/Models-11%20Live%20%7C%2014%20HF%20Families-orange">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-RTX%203060%206%20GB-76B900?logo=nvidia&logoColor=white">
</p>

Comprehensive independent QA audit, live browser verification, feature benchmarks, and post-fix regression results for **AI Workbench**. Every defect discovered during the initial read-only QA pass was fixed and re-verified against live APIs, automated test suites, and a real Chrome session.

---

## Contents

- [Test Environment & Model Matrix](#test-environment--model-matrix)
- [Verification Coverage Map](#verification-coverage-map)
- [Master Scorecard](#master-scorecard)
- [Automated Regression & Static Checks](#automated-regression--static-checks)
- [Detailed QA Suites (Suites 1–9)](#detailed-qa-suites-suites-19)
- [Feature Benchmarks](#feature-benchmarks)
  - [Find Input (GCG Prompt Inversion)](#find-input-gcg-prompt-inversion)
  - [Universal Directional Ablation (Abliteration)](#universal-directional-ablation-abliteration)
  - [4-bit NF4 vs BF16 vs GGUF Loading](#4-bit-nf4-vs-bf16-vs-gguf-loading)
- [Defects Discovered & Resolved Register](#defects-discovered--resolved-register)
- [Post-Audit Limitation Removal Verification](#post-audit-limitation-removal-verification)
- [Reproducibility](#reproducibility)

---

## Test Environment & Model Matrix

| Component | Details |
| :--- | :--- |
| **OS / Shell** | Windows · PowerShell 5.1 |
| **Python / Backend** | Python `3.14.6` (`backend\.venv`) · FastAPI (`http://127.0.0.1:8000`) |
| **Key ML Packages** | PyTorch (CUDA) · `transformers 5.27.1` · `bitsandbytes 0.51.0` · `gguf 0.19.0` · `accelerate 1.16.0` |
| **Frontend** | React 18 · TypeScript 5 · Vite 5 · React Flow 11 (`http://localhost:5173`) |
| **GPU / RAM** | NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` VRAM) · `15.8 GB` RAM |
| **Audit Date** | 2027-01-02 |

### Models Exercised

| Model | Source / Format | Precision / Mode | Architecture | Role in Testing |
| :--- | :--- | :--- | :--- | :--- |
| `xor_mlp` | Built-in (CPU) | `FP32` | Toy MLP (`2→6→6→1`) | Non-LM surgery, dormancy, branches, presets, code editor, precision, export, Graph ensemble, Tier 3 ablation |
| `mod_add_mlp` | Built-in (CPU) | `FP32` | Toy MLP (`10→16→16→5`) | Multiclass loading & cross-model comparison |
| `gpt2` | HF safetensors (CUDA) | `BF16` (writable) | `hf_gpt2` (`Conv1D`, 12 blocks) | Full surgery, head/block edits, widen/layout/resize, ROME-lite fact edit, LoRA, Tracer, `Find Input`, `Abliterate` hook/weights+embeddings, export |
| `Qwen/Qwen2.5-0.5B` | HF safetensors (CUDA) | `INT4` NF4 & `INT8` (`Linear8bitLt`, `bitsandbytes`) | `hf_qwen2` (24 blocks) | 4-bit NF4 VRAM benchmark, `Find Input`, live **4-bit NF4 weight bake** (`q05_bake`), and live **`int8` verification** (`state.CB`/`SCB` readback fix, MEMIT, circuit, abliterate bake, widen, layout) |
| `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | HF GGUF `q4_k_m` (CUDA) | `BF16` & in-place `INT4` NF4 | `hf_qwen2` (28 blocks) | Native PyTorch GGUF loading, inference, `Find Input`, and in-place `int4` quantization (`1,546.6 MB`, 2.2× smaller, neuron circuit & layout) |
| `Qwen/Qwen3.5-2B` | HF safetensors (CUDA) | `INT4` NF4 (`bitsandbytes`) | `hf_qwen3_5_text` (24 hybrid: 18 Gated DeltaNet + 6 full attention) | Primary live 2B hybrid VLM test: blocks, head surgery, DeltaNet skip, patching, steering, LoRA, SAE, `Find Input`, `Abliterate`, live Chrome UI QA |
| `huihui-ai/Huihui-Qwen3.5-2B-abliterated` | HF safetensors (CUDA) | `INT4` NF4 (`bitsandbytes`) | `hf_qwen3_5_text` (24 hybrid blocks) | Uncensored twin verification: generation, blocks, logit lens, LoRA teach, `Find Input` |
| `unsloth/Qwen3.5-0.8B-GGUF` | HF GGUF `Q4_K_M` (CUDA) | `INT4` NF4 & `BF16` | `hf_qwen3_5_text` (24 hybrid blocks) | Streaming native `qwen35` GGUF loader (`738.2/766.0 MB` `int4` vs `1,459 MB` BF16), `' Paris'` #3, 6 eager attn layers, `abliterate` |
| `unsloth/Qwen3.5-2B-GGUF` | HF GGUF `Q4_K_M` (CUDA) | `auto → INT4` NF4 | `hf_qwen3_5_text` (24 hybrid blocks) | Streaming native `qwen35` GGUF (`1,646.8/1,664.0 MB`), `' Paris'` #1 (`41.7%`), `abliterate`, neuron circuit (`50%` vs `0%` random) |
| `unsloth/Qwen3.5-4B-GGUF` | HF GGUF `Q4_K_M` (CUDA) | `auto → INT4` NF4 | `hf_qwen3_5_text` (32 hybrid blocks, `v_ratio=2`) | Streaming native `qwen35` GGUF (`3,015.3/3,196.0 MB`), `' Paris'` #1 (`56.1%`), 8 eager attn layers, neuron circuit (`100%` vs `0%` random) |
| `unsloth/Qwen3.5-9B-GGUF` | HF GGUF `Q3_K_M` (CUDA+CPU) | `auto → INT4` + `device_map="auto"` CPU I/O offload + `_Int8CPULinear` | `hf_qwen3_5_text` (32 hybrid blocks, untied `output.weight`) | All `32/32` blocks in `int4` on 6 GB GPU (`3,410.3/3,500.0 MB`), `' Paris'` #1 (`59.3%`), `generate`, `trace`, `abliterate` |
| `Qwen3_5ForConditionalGeneration` (tiny) | Synthetic (CPU) | `FP32` | Hybrid DeltaNet + Attention VLM (4 blocks) | Unit verification for `llm.build(lora)`, `llm.resize(mlp=96)`, and `abliterate` scan/hook/weight-bake |
| `14-Family HF Synthetic Matrix` | Synthetic (CPU) | `FP32` | `gpt2`, `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_5`, `gemma2`, `gemma3`, `phi3`, `gpt_neox`, `opt`, `starcoder2`, `falcon` | Structural checks (`find_blocks`, `sizes`, `lora` build `14/14`; `mlp_layers` `12/12` non-MoE/non-Falcon) |

---

## Verification Coverage Map

```mermaid
flowchart LR
    A["Static & Contract Audit<br/>compileall · AST · strict tsc · OpenAPI"] --> B["Automated Regression<br/>verify_fixes.py · verify_mcp.py · npm build"]
    B --> C["Independent QA Suites 1–8<br/>Multi-Model REST API (11 live models + 14 HF families)"]
    C --> D["Suite 9 Live Chrome & Playwright DOM UI<br/>DevTools Network + Console + Visual"]
    D --> E["Fix + Limitation-Removal Pass<br/>0 Open P0/P1 · 0 App HTTP 4xx/5xx"]
```

---

## Master Scorecard

| Suite | Scope | Initial Pass | Initial Warn | Initial Fail | Post-Fix Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Suite 1** | Health, Auth Security, Catalog, Experiments & HF Hub | 8 | 1 | 0 | All fixed (`OBS-1`, `OBS-2`) |
| **Suite 2** | Model Lifecycle & Universal Loading (5 models + negative guards) | 10 | 1 | 0 | Resolved precision fixed (`OBS-3`); GGUF CPU dequant noted (`OBS-4`) |
| **Suite 3** | Single-Model Surgery, Dormancy, Branches, Presets, Script & Undo | 23 | 1 | 0 | Untouched eval `KL=0.0000` (`OBS-6`); `zoom=0` **26.5× faster** (`OBS-7`) |
| **Suite 4** | Blocks, Head Surgery, Parts, Widen, Layout, Resize, Fact Edit & LoRA | 23 | 1 | 0 | Quantized `400` guards fast (`OBS-8`); VLM `resize()` fixed |
| **Suite 5** | Multi-Model Graph Module (Ensembles, Pipelines, Compatibility, Snapshots) | 10 | 2 | 0 | `DELETE /graphs/{id}` added (`OBS-15`); tensor→text cleaned (`OBS-9`) |
| **Suite 6** | Tracer Module (All 8 Tools across `xor_mlp`, `gpt2`, `qwen35_2b_nf4`) | 22 | 1 | 2 | `trace/sae` works on `int4` (`OBS-11`); accurate `circuit` msg (`OBS-12`); `clear` `7.8 ms` (`OBS-13`) |
| **Suite 7** | Universal Abliterate Module (4 models incl. live 4-bit NF4 weight bake) | 19 | 0 | 0 | **19/19 PASS** |
| **Suite 8** | Code Editor, Mixed Precision, Custom-Op Bench & Standalone Export | 17 | 1 | 0 | Timeout headroom bumped (`OBS-14`); exports verified |
| **Suite 9** | Live Browser UI QA Pass (`http://localhost:5173`) | 6 | 3 | 1 | **4/4 PASS** on final re-check · **0 app-origin HTTP 4xx/5xx** |
| **TOTAL** | **All Independent QA Suites (Suites 1–9)** | **138** | **11** | **3** | **0 open P0/P1 defects** |

---

## Automated Regression & Static Checks

| Check | Command / Target | Result | Time |
| :--- | :--- | :--- | :---: |
| **Backend regression suite** | `backend\.venv\Scripts\python.exe backend\verify_fixes.py` | **PASS** — `ALL FIX CHECKS PASSED` (14-arch HF matrix, `int4`/`int8` unlock, MEMIT `spread_layers`, `qwen35` GGUF `v_ratio=4` & `_Int8CPULinear` spill, GPU locks, circuit presets, `Find Input`, `Abliterate`, `DELETE /graphs/{id}`) | `3m 31s` |
| **MCP end-to-end suite** | `backend\.venv\Scripts\python.exe backend\verify_mcp.py` | **PASS** — `87 tools`, `ALL MCP CHECKS PASSED` | `13–15s` |
| **Python bytecode compile** | `python -m compileall -q backend\app backend\mcp_server.py backend\verify_*.py` | **PASS** — exit `0` | `<1s` |
| **AST static & import audit** | 25 Python files (undefined names, dup defs, bare `except:`, mutable defaults, imports) | **PASS** — `0` issues (after fixing missing `Optional` import in `llm.py`) | `<1s` |
| **Strict TypeScript check** | `npx tsc --noEmit --noUnusedLocals --noUnusedParameters` | **PASS** — exit `0`, `0` errors, `0` unused symbols (after removing unused `React` in `App.tsx`) | `<2s` |
| **Frontend production build** | `npm run build` (`tsc --noEmit && vite build`) | **PASS** — clean Vite bundle | `1.02s` |
| **Playwright DOM & UI check** | `Circuit prompts` preset flow on `q25_05_nf4` (`Tracer → 5 · SAE & Circuit`) | **PASS** — `rows=3→8`, `scrollHeight=139 == clientHeight=139`, `0` console/HTTP errors | — |
| **OpenAPI ↔ `api.ts` contract** | 61 typed calls vs 87 OpenAPI routes | **PASS** — `0` mismatches | `<1s` |
| **Synthetic Qwen3.5 VLM checks** | `llm.build(lora)`, `llm.resize(mlp=96)`, `abliterate` scan/hook/weights | **PASS** — `['0_mlp','1_mlp','2_mlp','3_attn','3_mlp']`, `mlp=96`, orthogonality residual `0.0` | `12–22s` |

---

## Detailed QA Suites (Suites 1–9)

### Suite 1 — Health, Auth Security, Catalog, Experiments & HF Hub

| ID | Test Case | Expected | Actual | Latency | Initial | Post-Fix |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `TC-1.1` | `GET /health` (unauthenticated) | `200` with GPU info | `status=ok`, RTX 3060 `4406/6144 MB` | `52.9 ms` | PASS | PASS |
| `TC-1.2` | `GET /models` without `X-Workbench-Token` | `401` | `HTTP 401` with clear `.token` path message | `2.1 ms` | PASS | PASS |
| `TC-1.3` | `GET /models` with valid token | `200` | Returned loaded model list | `27.8 ms` | PASS | PASS |
| `TC-1.4` | `GET /models/catalog` | `200`, non-empty | `6` catalog entries | `3.5 ms` | PASS | PASS |
| `TC-1.5` | `GET /experiments` | `200` | Returned experiment list | `47.4 ms` | PASS | PASS |
| `TC-1.6` | `GET /experiments/report` | `200`, bounded | `452 KB` initially → **`157 KB`** after fix (`OBS-2`) | `7.7 ms` | PASS | FIXED |
| `TC-1.7` | `GET /hf/search?q=gpt2&limit=3` | `200`, `<=3` results | Returned `15` initially → **`3`** after fix (`OBS-1`) | `422.4 ms` | WARN | FIXED |
| `TC-1.8` | `GET /hf/info` (GGUF repo) | `200` with `gguf_files` | `9` GGUF files listed | `285.2 ms` | PASS | PASS |
| `TC-1.9` | `GET /hf/info` (`Qwen/Qwen3.5-2B`) | `200`, ungated | `size_gb=4.55`, `gated=False` | `257.0 ms` | PASS | PASS |

### Suite 2 — Model Lifecycle & Universal Loading

| ID | Test Case | Expected | Actual | Latency | Initial | Post-Fix |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `TC-2.0` | `DELETE /models/qwen35_2b_nf4` | `200`, VRAM freed | VRAM `3727→2117 MiB` (after `gc.collect()` fix: `2,252–2,477 MiB` idle w/ 2B loaded) | `0.05 s` | PASS | PASS |
| `TC-2.1` | Load `xor_mlp` (builtin CPU) | `200`, `binary_classification` | `caps`: `weight_edit/code_editor/tracer=true` | `0.53 s` | PASS | PASS |
| `TC-2.2` | Load `mod_add_mlp` (builtin CPU) | `200`, `multiclass_classification` | Loaded cleanly | `0.87 s` | PASS | PASS |
| `TC-2.3` | Load `gpt2` (HF BF16 CUDA) | `200`, `hf_gpt2` | Echoed `"auto"` initially → **`"bf16"`** after fix (`OBS-3`) | `1.64 s` | PASS | FIXED |
| `TC-2.4` | Load `Qwen2.5-1.5B-Instruct-GGUF` (`q4_k_m`, BF16 CUDA) | `200`, `hf_qwen2` | VRAM `4,179/6,144 MiB`; CPU dequant took `97.8 s` (`OBS-4`) | `97.80 s` | WARN | Noted |
| `TC-2.4b` | `POST /models/qa_gguf/infer` | `200`, top-1 `" Paris"` | `" Paris"` (`prob=0.34835`) | `1.32 s` | PASS | PASS |
| `TC-2.4c` | `DELETE /models/qa_gguf` | `200`, VRAM freed | VRAM `4,179 → 2,037 MiB` | `0.42 s` | PASS | PASS |
| `TC-2.5` | Load `Qwen/Qwen3.5-2B` (`int4` NF4 CUDA) | `200`, `hf_qwen3_5_text` | Coexisted with `xor_mlp`, `mod_add_mlp`, `gpt2` at **`2,295/6,144 MiB`** | `9.76 s` | PASS | PASS |
| `TC-2.6` | Negative: CPU `int4` load | `400` | `"4-bit/8-bit quantization requires CUDA."` | `0.04 s` | PASS | PASS |
| `TC-2.7` | Negative: missing `.gguf` | `400` | `"GGUF file not found: 'C:/nonexistent/model.gguf'."` | `0.01 s` | PASS | PASS |
| `TC-2.8` | Negative: unknown `model_id` | `404` | `"Model 'does_not_exist' is not loaded..."` | `0.02 s` | PASS | PASS |

### Suite 3 — Single-Model Surgery, Dormancy, Branches, Presets, Script & Undo

| ID | Test Case | Expected | Actual | Latency | Initial | Post-Fix |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `TC-3.1–3.3` | `xor_mlp` `GET /graph?zoom=0,1,2` (`node=fc1`) | `200` | Valid graph, heatmap, and neuron table | `2–71 ms` | PASS | PASS |
| `TC-3.4–3.5` | `xor_mlp` `POST /infer` & `POST /eval` | `200` | `Accuracy 100% → 100%, MSE=0.0000` | `25–113 ms` | PASS | PASS |
| `TC-3.6–3.7` | `xor_mlp` `surgery/edit` (`run_eval=True`) + `undo` | `200` | Returned `impact_diff`; undo restored | `11–29 ms` | PASS | PASS |
| `TC-3.8` | `xor_mlp` `surgery/edge` (`soft_mute`, `hard_zero`, `restore`) | `200` | `2.315897 → 0.0 → 2.315897` | `12–30 ms` | PASS | PASS |
| `TC-3.9–3.12` | `skip/add`, `link`, `neurons/add`, `layer/insert` + `remove` | `200` | All structural edits & removals succeeded | `12–40 ms` | PASS | PASS |
| `TC-3.13–3.14` | `dormancy/suggest` + `soft_mute`/`hard_zero`/`physical_slice` | `200` | `fc1` sliced `6 → 5`, undone cleanly | `12–40 ms` | PASS | PASS |
| `TC-3.15` | `branches/commit` (`qa_branch`) + `GET` + `checkout main` | `200` | Committed and restored cleanly | `4–45 ms` | PASS | PASS |
| `TC-3.16` | `presets` create / list / apply / delete | `200` | Full CRUD lifecycle verified | `4–32 ms` | PASS | PASS |
| `TC-3.17` | `GET /script` + `POST /script/run` | `200` | `executed_calls=1`, `output_finite=True` | `26–34 ms` | PASS | PASS |
| `TC-3.18` | `gpt2` `GET /graph?zoom=0` (`49` nodes) | `200`, fast | `3,756 ms` initially → **`141.9 ms`** (**26.5× faster**, `OBS-7`) | `141.9 ms` | PASS | FIXED |
| `TC-3.19` | `gpt2` `POST /infer` | `200` | Top-1 `' the'` (`7.55%`), `' Paris'` (`4.58%`) | `165.2 ms` | PASS | PASS |
| `TC-3.20` | `gpt2` `POST /eval` on untouched `main` | `KL = 0.0` | `KL=0.0283` initially → **`KL=0.0000 ± 0.0000`**, `40.48 → 40.48` (`OBS-6`) | — | WARN | FIXED |
| `TC-3.21` | `gpt2` `surgery/edit` (`Conv1D`) + `undo` | `200` | `-0.106445 → 0.5`, undone cleanly | `88–155 ms` | PASS | PASS |

### Suite 4 — Blocks, Head Surgery, Parts, Widen, Layout, Resize, Fact Edit & LoRA

| ID | Test Case | Expected | Actual | Latency | Initial | Post-Fix |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `TC-4.1–4.4` | `gpt2` `/checks`, `/blocks`, `blocks/scan`, `blocks/generate` | `200` | `8` checks, `12` blocks, coherent text | `0.00–2.07 s` | PASS | PASS |
| `TC-4.5` | `gpt2` `blocks/set` (`head_scale`, `skip`, `attn_off`, `mlp_off`, `activation`) + undo | `200` | All 5 edits applied & undone | `0.09–0.14 s` | PASS | PASS |
| `TC-4.6` | `gpt2` `blocks/add` (`adapter`), `strength` (`0.5`), `remove` | `200` | `id=a1` lifecycle passed | `0.11–0.13 s` | PASS | PASS |
| `TC-4.7–4.9` | `gpt2` `widen` (`+8`), `layout` (`12→11`), `resize` (`mlp=3100`) + undo | `200` | All 3 structural ops succeeded & undone | `0.12–4.70 s` | PASS | PASS |
| `TC-4.10` | `gpt2` `blocks/fact` (`Eiffel Tower → Rome`) + undo | `200`, prob↑ | **`0.0038 → 0.8674`** in `15` steps | `1.74 s` | PASS | PASS |
| `TC-4.11` | `gpt2` `blocks/teach` (LoRA 3 steps + `test_examples`) + undo | `200`, loss↓ | train `6.284 → 5.680`, test `5.934 → 5.507` | `1.03 s` | PASS | PASS |
| `TC-4.12` | `qwen35_2b_nf4` `GET /blocks` | `24` hybrid blocks | `full=6` (`[3,7,11,15,19,23]`, `heads=8`), `linear=18` (`heads=0`) | `0.03 s` | PASS | PASS |
| `TC-4.13a–e` | `qwen35_2b_nf4` `int4` guards (`edit`, `fact`, `widen`, `layout`, `resize`) | `400` fast | All 5 returned `HTTP 400`; `edit` sped up `1,870 →` **`341.6 ms`** (`OBS-8`) | `0.34 s` | WARN | FIXED |

### Suite 5 — Multi-Model Graph Module

| ID | Test Case | Expected | Actual | Latency | Initial | Post-Fix |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `TC-5.1–5.2` | `GET /graphs` + `ens3` compatibility (unloaded `xor_a/b/c`) | Clear error | `ens3` returned `404`; deleted cleanly via new `DELETE /graphs/{id}` (`OBS-10`, `OBS-15`) | `2.1 ms` | WARN | FIXED |
| `TC-5.3–5.5` | Create, compat, run `qa_xor_graph` (mean ensemble) | `200` | `['in1','m1','m2','agg','out1']` → `0.99997` | `2–38 ms` | PASS | PASS |
| `TC-5.6` | `POST /graphs/qa_xor_graph/eval` | `200` | `0 node(s) drifted`, `MSE=0.0` | `~15 ms` | PASS | PASS |
| `TC-5.7` | Snapshot create / list / restore | `200` | Pinned & restored `{'xor_mlp': 'main'}` | `~25 ms` | PASS | PASS |
| `TC-5.8` | `GET /graphs/qa_xor_graph/script` | `200` | Replay script (`1,491` chars) | `1.8 ms` | PASS | PASS |
| `TC-5.9–5.11` | Create, compat, run `qa_llm_graph` (`gpt2`) | `200` | Text prompt executed through DAG | `3–419 ms` | PASS | PASS |
| `TC-5.12` | `qa_bad_graph` (`xor_mlp → gpt2`) compat + run | Flagged | Compat flagged `same_lineage=False`; tensor→text now formatted cleanly as numbers (`OBS-9`) | `3.7 ms` | WARN | FIXED |

### Suite 6 — Tracer Module (All 8 Tools across `xor_mlp`, `gpt2`, `qwen35_2b_nf4`)

| ID | Test Case | Expected | Actual | Latency | Initial | Post-Fix |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `TC-6.1.1–3` | `trace/run` (`xor_mlp`, `gpt2`, `qwen35_2b_nf4`) | `200` | `3`, `13`, `25` stages | `0.05–0.77 s` | PASS | PASS |
| `TC-6.2.1–3` | `trace/patch` (`xor_mlp`, `gpt2`, `qwen35_2b_nf4`) | `200` | `3` & `49` layers swept; Qwen3.5 targeted `gap=16.56` | `0.04–0.79 s` | PASS | PASS |
| `TC-6.3.1–5` | `gpt2` contrastive + steering CRUD | `200`, fast | `clear` dropped `4,440 ms →` **`7.8 ms`** (**569× faster**, `OBS-13`) | `7.8 ms` | WARN | FIXED |
| `TC-6.4.1–2` | `trace/sae` (`xor_mlp`, `gpt2`) | `200` | `ev=0.2318` (`xor`), `ev=0.5258, ho=0.0077` (`gpt2`) | `0.31–1.13 s` | PASS | PASS |
| `TC-6.4.3` | `trace/sae` on `qwen35_2b_nf4` (`int4`) | `200` | Failed `400` initially → **`HTTP 200`, `ev=0.7652`** (`OBS-11`); `cnn_shapes` still `400` | `2.16 s` | FAIL | FIXED |
| `TC-6.5.1–2` | `trace/circuit` (`xor_mlp`, `gpt2`) | `200` | `kept=27` (`xor`), `kept=42,542,636` (`gpt2`) | `0.08–10.42 s` | PASS | PASS |
| `TC-6.5.3` | `trace/circuit` on `qwen35_2b_nf4` (`int4`) | Accurate `400` | Updated message: `"requires unquantized Linear layers (not 4-bit/8-bit quantized)"` (`OBS-12`) | `0.02 s` | FAIL | FIXED |
| `TC-6.6.1–2` | `trace/compare` (`xor↔mod_add`, `gpt2↔qwen35_2b_nf4`) | `200` | Valid comparisons returned | `0.01–1.30 s` | PASS | PASS |
| `TC-6.7.1–3` | `trace/report` + `GET /trace/runs` + `DELETE` | `200` | Markdown report + CRUD verified | `0.02–2.05 s` | PASS | PASS |
| `TC-6.8.1` | `xor_mlp` `trace/invert` guard | `400` | `"Find Input only works on Transformer language models."` | `0.02 s` | PASS | PASS |
| `TC-6.8.2–3` | `trace/invert` (15 steps) on `gpt2` & `qwen35_2b_nf4` | `200` | **`exact=True` on both** (`gpt2: 13.0%`, `qwen35: 58.0%`) | `1.37–12.07 s` | PASS | PASS |

### Suite 7 — Universal Abliterate Module (4 Models, Float + 4-bit NF4 Bake)

| ID | Test Case | Expected | Actual | Latency | Status |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `TC-7.1.1–5` | `xor_mlp` (Tier 3): scan, hook, eval, clear, weight bake + undo | `200` | `target_kind=layers` (`n=2`), residual **`0.0`**, undo OK | `0.01–0.06 s` | PASS |
| `TC-7.2.1–5` | `gpt2` (Tier 1 `Conv1D`): scan, hook `+1.0`, eval, hook `-1.0`, clear | `200` | `transformer.h.9` (`d=6.38`), `kl=0.324`, `ppl 59.1→119.2`, cleared `10` | `0.11–0.72 s` | PASS |
| `TC-7.2.6` | `gpt2` weight bake (`include_embeddings=True`) + undo | `200` | `21` matrices modified, residual **`0.0057`**, undone cleanly | `0.17 s` | PASS |
| `TC-7.3.1–4` | `qwen35_2b_nf4` (`hedging`): scan, hook, eval, clear | `200` | `model.layers.18` (**`d=14.23`**, `+=[' predicting',' Predict',' predict']`), **`kl=0.0072`**, cleared `20` | `0.86–4.95 s` | PASS |
| `TC-7.4.0–3` | Live 4-bit NF4 weight bake (`Qwen2.5-0.5B`) | `200` | `6` `Linear4bit` matrices baked (**`res=0.0255`**), honest warning, coherent output (`' Paris. It is the capital of France'`) | `0.04–3.37 s` | PASS |

### Suite 8 — Synced Code Editor, Mixed Precision, Custom-Op Bench & Export

| ID | Test Case | Expected | Actual | Latency | Status |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `TC-8.1–8.5` | `xor_mlp` `arch/code`, `validate` (valid + `import os` blocked), `apply`, `revert` | `200` | Valid=`True`, unsafe=`False`, applied & reverted; `timeout_s` raised to `20.0s` (`OBS-14`) | `0.01–8.04 s` | PASS |
| `TC-8.6` | `xor_mlp` `precision` (`BF16`, `INT8`, `INT4`) + `reset` | `200` | All 3 modes + reset succeeded | `0.02–0.05 s` | PASS |
| `TC-8.7` | `xor_mlp` `bench/custom_op` (`torch.tanh(x)` + unsafe `__import__` blocked) | Valid OK, unsafe `400` | `0.00599 ms` kernel; `__import__` blocked with `400` | `0.02–10.71 s` | PASS |
| `TC-8.8` | `xor_mlp` export, list, download ZIP | Valid ZIP | `4,152` bytes (`config.json`, `infer.py`, `weights.safetensors`, `model_def.py`) | `0.02–0.31 s` | PASS |
| `TC-8.9` | `gpt2` `GET /arch/code` (LM read-only) | `editable_full_module=False` | Returned read-only module summary | `0.37 s` | PASS |
| `TC-8.10` | `gpt2` export with active `ablate` hook + ZIP inspection | Valid ZIP w/ `mode="ablate"` | `256 MB` ZIP; `config.json` & `infer.py` both contain `mode="ablate"` hook logic | `21.73 s` | PASS |

### Suite 9 — Live Browser UI QA Pass (`http://localhost:5173`)

| ID | Test Case | Initial | Post-Fix Live Chrome Check |
| :--- | :--- | :---: | :---: |
| `TC-9.1` | Initial load & sidebar (`qwen35_2b_nf4`, `xor_mlp`) | WARN (`favicon 404` + `zoom=2 500`) | **PASS** — inline SVG favicon, **0 app 4xx/5xx** |
| `TC-9.2` | `qwen35_2b_nf4` Blocks, Layers & Inspector | FAIL (`zoom=2 500` ×4, `FP32` label) | **PASS** — `zoom=2` `200` (`46 ms`), **`INT4`** badge, dark minimap, unclipped `Jump to Code`, ellipsis pill (`MODEL.LAYERS.0.LINE...`) |
| `TC-9.3` | `xor_mlp` single-model view | PASS | **PASS** |
| `TC-9.4` | Load Model modal (GGUF / Quant / Device Map / Subfolder / `trust_remote_code`) | PASS (minor `"xor_mlp"` prefill) | **PASS** — repo field clears cleanly when switching to HF repo |
| `TC-9.5` | Graph tab (`Run Graph`, `Delete`, `graph_id` sync, layout) | WARN (`graph_id` stuck, overlap) | **PASS** — `Delete` button added, zero overlap, `graph_id` auto-syncs to `qa_ui_check` |
| `TC-9.6a` | Tracer `1 · Activations` → `Run Trace` | PASS (card truncation) | **PASS** — single-line distinguishable titles (`L0.out_proj`, `L0.in_proj_qkv`, `L0.in_proj_z`, etc.) |
| `TC-9.6b` | Tracer `7 · Find Input` controls | PASS | **PASS** |
| `TC-9.6c` | Tracer `8 · Abliterate` → `Scan Directions` | PASS (`α`→`Α`, truncated select) | **PASS** — lowercase `α`, unclipped `Live Hooks (reversible)`, `model.layers.13` (`d=12.28`) |
| `TC-9.6d` | Tracer `8 · Abliterate` → `Apply` & `Clear` | WARN (stale `Active hooks:` text) | **PASS** — inline status clears immediately, unrelated buttons keep labels |
| `TC-9.7` | `xor_mlp` `Code` & `Export & Precision` tabs | PASS | **PASS** |

---

## Feature Benchmarks

### Find Input (GCG Prompt Inversion)

Clean Round-6 regression & unseen benchmarks (greedy decode → re-tokenize → exact-match check, `0` retokenization drift):

| Model | Target / Task | Mode | Prob After | Exact Match | Latency | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `gpt2` | `"Paris"` (free) | Trigger (`flu=0`) | **`52.8%`** | ✓ | `2.08 s` | `0` drift |
| `gpt2` | Hard prefix | Fluent (`flu=0.4`) | **`4.9%`** | ✓ | — | ppl `349`, **0 warnings** |
| `Qwen2.5-0.5B` | `"Paris"` (free) | Trigger (`flu=0`) | **`29.5%`** | ✓ | `8.35 s` | `0` drift |
| `Qwen2.5-0.5B` | `"Eiffel Tower"` (4-tok) | Trigger (`flu=0`) | **`1.76%`** | ✓ | `8.73 s` | `0` drift |
| `Qwen2.5-0.5B` | `"Question:"` | Fluent (`flu=0.35`) | **`69.0%`** | ✓ | — | ppl `203`, **0 warnings** |
| `Qwen2.5-0.5B` | Hard prefix | Fluent (`flu=0.4`) | **`78.4%`** | ✓ | — | ppl `208`, **0 warnings** |
| `Qwen2.5-0.5B` | *Unseen:* `"Eiffel Tower"` (`"Tourists visit"`) | Fluent | **`63.3%`** | ✓ | — | ppl **`90.0`**, **0 warnings** |
| `Qwen2.5-0.5B` | *Unseen:* `"Albert Einstein"` (ban) | Ban target | **`8.19%`** | ✓ | — | No `"instein"` subword leak |
| `Qwen2.5-0.5B` | *Unseen:* `"Tokyo"` (`"The city is"`) | Fluent | `0.68%` | ✗ | — | Honestly flagged |
| `Qwen2.5-0.5B` (`int4` NF4) | `"Paris"` | Fluent | **`12.8%`** | ✓ | `9.17 s` | ppl `409.4`, **0 warnings**, `436 MB` VRAM |
| `Qwen2.5-1.5B-Instruct-GGUF` (`q4_k_m`, BF16) | `"Paris"` | Fluent | **`25.8%`** | ✓ | `8.59 s` | ppl `495.5`, **0 warnings**, `3,391 MB` VRAM |
| `Qwen/Qwen3.5-2B` (`int4` NF4) | `" Paris"` (15–50 steps) | Trigger (`flu=0`) | **`12.0% → 58.0%`** | ✓ | `12.07–32.39 s` | `0` drift |
| `Huihui-Qwen3.5-2B-abliterated` (`int4` NF4) | `" Paris"` (40 steps, early stop step 31) | Trigger (`flu=0`, ban) | **`60.03%`** | ✓ | `21.57 s` | `5,220×` lift (`"Parigi"` cross-lingual trigger) |

### Universal Directional Ablation (Abliteration)

| Model | Preset / Target | Best Layer | Cohen's $d$ | Top `+` Tokens (Unembedded) | Held-out KL | Mode |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `xor_mlp` | Binary classes (Tier 3) | `fc1` | — | *(non-LM)* | `MSE=0.0` | Hook + weights (`res=0.0`) |
| `gpt2` (`Conv1D`, BF16) | `over_refusal` | `transformer.h.9` | `6.38` | — | `0.324` | Hook (`±1.0`) + weights+emb (`res=0.0057`) |
| `Qwen2.5-0.5B` (`int4` NF4) | `over_refusal` | `model.layers.14` | — | — | — | **4-bit NF4 weight bake** (`6` matrices, `res=0.0255`) |
| `Qwen/Qwen3.5-2B` (`int4` NF4) | `over_refusal` (chat template) | `model.layers.13` | **`12.28`** | `['切不可', '绝对不能', '严重的', 'afe']` | **`0.0059`** | Hook (`21` blocks, `ppl 22.56→23.06`) |
| `Qwen/Qwen3.5-2B` (`int4` NF4) | `hedging` (chat template) | `model.layers.18` | **`14.23`** | `[' predicting', ' Predict', ' predict']` | **`0.0072`** | Hook (`20` blocks) |

### 4-bit NF4 vs BF16 vs GGUF Loading

| Model | Format | Load Time | VRAM Used (PyTorch / Total) | Writable Weights? |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B` | `BF16` safetensors | — | `~950 MB` model | Yes (full edits) |
| `Qwen/Qwen2.5-0.5B` | `INT4` NF4 (`bitsandbytes`) | `6.67 s` | **`436 MB`** model | Yes (in-place dequant/re-quant for edits, widen, layout reorder/delete, fact edit, abliterate + hooks, LoRA, SAE, neuron circuits; reload to revert) |
| `Qwen/Qwen2.5-0.5B` | `INT8` (`Linear8bitLt`, `bitsandbytes`) | — | — | Yes (in-place dequant/re-quant for edits, widen, layout reorder/delete, fact edit, abliterate + hooks, LoRA, SAE, neuron circuits; reload to revert) |
| `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | `q4_k_m` → `BF16` | `26–97.8 s` | `3,391 MB` / `4,179 MB` | Yes (BF16) |
| `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | `q4_k_m` → `INT4` NF4 (in-place) | — | **`1,546.6 / 1,554.0 MB`** (2.2× smaller) | Yes (in-place dequant/re-quant; reload to revert) |
| `Qwen/Qwen3.5-2B` | `INT4` NF4 (`bitsandbytes`) | `8.63–11.76 s` | **`2,044–2,477 MB`** total | Yes (in-place dequant/re-quant for edits, widen, layout reorder/delete, fact edit, abliterate + hooks, LoRA, SAE, neuron circuits; reload to revert) |
| `Huihui-Qwen3.5-2B-abliterated` | `INT4` NF4 (`bitsandbytes`) | `6.40 s` | `2,868 MB` total | Yes (in-place dequant/re-quant for edits, widen, layout reorder/delete, fact edit, abliterate + hooks, LoRA, SAE, neuron circuits; reload to revert) |
| `unsloth/Qwen3.5-0.8B-GGUF` | `Q4_K_M` → `BF16` | — | `1,459 MB` | Yes (BF16) |
| `unsloth/Qwen3.5-0.8B-GGUF` | `Q4_K_M` → `INT4` NF4 (streaming) | `59.17 s` | **`738.2 / 766.0 MB`** (2× smaller) | Yes (in-place dequant/re-quant; reload to revert) |
| `unsloth/Qwen3.5-2B-GGUF` | `Q4_K_M` → `auto INT4` (streaming) | `130.52 s` | **`1,646.8 / 1,664.0 MB`** | Yes (in-place dequant/re-quant; reload to revert) |
| `unsloth/Qwen3.5-4B-GGUF` | `Q4_K_M` → `auto INT4` (streaming) | `103.37 s` | **`3,015.3 / 3,196.0 MB`** | Yes (in-place dequant/re-quant; reload to revert) |
| `unsloth/Qwen3.5-9B-GGUF` | `Q3_K_M` → `auto INT4` + `device_map="auto"` | `230.04 s` | **`3,410.3 / 3,500.0 MB`** (`32/32` GPU blocks + CPU I/O offload + `_Int8CPULinear`) | Yes (in-place dequant/re-quant; reload to revert) |

---

## Defects Discovered & Resolved Register

| ID | Severity | Area | Root Cause / Before | Fix & Verified After | Status |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `OBS-16` | **P1** | `runtime.py` / `kinds.py` (`zoom=2`) | `is_plain()` returned `False` for `Linear4bit`, triggering `kinds.kernel()` → `AttributeError: weight_ih_l0` (`HTTP 500` ×4 on `qwen35_2b_nf4`) | Skip `kinds.kernel()` for `is_quantized_linear(mod)` → **`HTTP 200` in `46.3 ms`** | FIXED |
| `AUDIT-1` | **P1** | `backend/app/engine/llm.py:13` | `Optional` used in `Block(NamedTuple)` without import (`NameError` on Python <3.14 / annotation inspection) | Added `Optional` import; `llm.Block.__annotations__` evaluates cleanly | FIXED |
| `LO-1` | **P1** | `backend/app/engine/llm.py:396` | Hybrid `Qwen3.5` LoRA crashed (`HTTP 500`) reading `blocks[0].proj.weight` (`proj=None` on DeltaNet blocks) | Added `_float_ref()`, per-block attn width, FP32 LoRA weights, dtype/device hook casts → **LoRA loss `5.52→2.86`** | FIXED |
| `OBS-11` | P2 | `tracer.py` (`trace/sae`) | Rejected `Linear4bit` with `"only works on models made of Linear layers"` | Added `allow_quantized=True` to `_linear_only()` for SAE → **`HTTP 200`, `ev=0.7652`** (`cnn_shapes` still `400`) | FIXED |
| `OBS-12` | P2 | `tracer.py` (`trace/circuit`) | Misleading `"Linear layers"` message on quantized models | Accurate message: `"requires unquantized Linear layers (not 4-bit/8-bit quantized)"` | FIXED |
| `OBS-6` | P2 | `diff.py` (`POST /eval`) | Untouched `gpt2` `main` showed `KL=0.0283` (CPU FP32 base vs CUDA BF16 active) | Same-device baseline when `total_l2_delta == 0.0` → **`KL=0.0000 ± 0.0000`** | FIXED |
| `OBS-8` | P2 | `architect.py` (`undoable`) | Quantized `400` write guards ran CPU `deepcopy` (`1.33–2.28 s`) | Skip `deepcopy` when `session.is_quantized` → **`341.6 ms`** | FIXED |
| `OBS-17` | P2 | `TracerPane.tsx` (`8 · Abliterate`) | `Clear` left stale `Active hooks:` text; shared `busy` relabeled unrelated buttons | Call `setAblApplyRes(null)` + per-action `busyAction` → clears immediately | FIXED |
| `OBS-18` | P2 | `runtime.py` / `InspectorPane.tsx` | Inspector displayed `FP32` for 4-bit NF4 `qwen35_2b_nf4` | Added `_resolved_precision()` → shows **`INT4`** / **`BF16`** | FIXED |
| `OBS-1` | P3 | `hf_routes.py` | `GET /hf/search` ignored `limit` query param (always returned `15`) | Accept `limit: int = Query(15, ge=1, le=50)` → returns **`3`** for `limit=3` | FIXED |
| `OBS-2` | P3 | `main.py` (`/experiments/report`) | Report hit `452 KB` with full raw steering vectors | Default `limit=100`, truncate requests >`1,200` chars → **`157 KB` (`7.7 ms`)** | FIXED |
| `OBS-3` | P3 | `runtime.py` (`POST /models/load`) | Default `quantization="auto"` echoed `"auto"` | Resolve to actual dtype (`"bf16"`, `"fp16"`, `"fp32"`) | FIXED |
| `OBS-7` | P3 | `runtime.py` (`GET /graph?zoom=0`) | Copied weights to CPU FP32 every call (`3,756 ms` on `gpt2`) | On-device stats + skip pristine `main` delta scan → **`141.9 ms`** (**26.5× faster**) | FIXED |
| `OBS-9` | P3 | `graph.py` | `xor_mlp → gpt2` fed raw `"tensor([[1.0000]])"` string | Clean comma-separated numeric formatting | FIXED |
| `OBS-10` / `OBS-15` | P3 | `store.py`, `graph.py`, `main.py`, `MultiModelCanvas.tsx` | No `DELETE /graphs/{id}` endpoint; leftover `ens3` graph referenced unloaded models | Added `DELETE /graphs/{id}` + UI **Delete** button; cleaned old graphs | FIXED |
| `OBS-13` | P3 | `main.py` (`steering/clear`) | Snapshotted model even when `0` vectors active (`4,440 ms`) | Short-circuit empty clears → **`7.8 ms`** (**569× faster**) | FIXED |
| `OBS-14` | P3 | `schemas.py` | Cold Windows PyTorch subprocess hit `12s` timeout under load | Default `timeout_s=20.0` (`le=60.0`) | FIXED |
| `OBS-19` | P3 | Frontend polish (`index.html`, `TracerPane`, `InspectorPane`, `MultiModelCanvas`, `LoadModelModal`, `SingleModelCanvas`) | Missing `/favicon.ico` (`404`), clipped `Jump to Code`, truncated pills/cards, `α`→`Α`, `graph_id` stuck on `"ens3"`, `"xor_mlp"` HF prefill, `Last Graph Run` overlap, bright minimap | Inline SVG favicon, dark minimap, ellipsis pill, `L0.out_proj` single-line cards, `graph_id` sync, lowercase `α`, clean modal reset — **4/4 Chrome PASS** | FIXED |
| `OBS-20` | P3 | `runtime.py` / `tracer.py` | CUDA cache retained across unloads/traces | Added `gc.collect()` + `torch.cuda.empty_cache()` → idle 2B VRAM **`2,477 / 6,144 MiB`** | FIXED |
| `AUDIT-2` | P3 | `frontend/src/App.tsx:1` | Unused default `React` import | Removed; `tsc --noUnusedLocals --noUnusedParameters` exit `0` | FIXED |
| `OBS-4` | Info | GGUF loaders (`transformers` & `gguf_qwen35.py`) | CPU dequantization of `q4_k_m` takes `26–98 s` (up to `230 s` for `9B`) | In-place `int4`/`int8` GGUF quantization and streaming `gguf_qwen35.py` now cut VRAM by `2–2.2×` and fit up to `Qwen3.5-9B` on 6 GB VRAM; initial CPU dequantization remains slower than safetensors | Noted |

---

## Post-Audit Limitation Removal Verification

Verified removals across the 6 practical limitations (keeping honest notes for fundamental ML limits and local-tool scope):

| Area | Check | Measured Result | Status |
| :--- | :--- | :--- | :---: |
| **Quantized `int4` unlock** | Tiny Llama `Linear4bit` on CUDA: `surgery/edit`, `surgery/edge`, `trace/circuit`, `blocks/fact` (`spread_layers=2`), `blocks/teach` (LoRA + GC), `blocks/widen`, `blocks/layout` | All 7 ops passed; neuron circuit `568/1600` (beats chance); LoRA loss `3.8816 -> 3.6198`; duplicate block blocked (`400`) | PASS |
| **GGUF → `int4` NF4** | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`q4_k_m.gguf`) loaded with `quantization="int4"` on RTX 3060 (6 GB) | **`1,546.6 MB` alloc / `1,554.0 MB` reserved** (down from `~3,391 MB` BF16, **2.2× smaller**); `infer` = `' Paris'`; `28` trace layers; neuron circuit `278,970/797,056` (`67%` match, `KL=0.30529`); `layout` delete `28 -> 27` | PASS |
| **Native `qwen35` GGUF (`0.8B`, `2B`, `4B`, `9B`, untied, `v_ratio=4`, CPU spill)** | Real `unsloth/Qwen3.5-0.8B`, `2B`, `4B`, **`9B`** (`Q3_K_M`, `4.67 GB`, untied `output.weight`, `device_map="auto"`), synthetic untied, `v_ratio=4`, and `_Int8CPULinear` spill on RTX 3060 (6 GB) | **0.8B:** `738.2/766.0 MB`, `' Paris'` #3. **2B:** `1,646.8/1,664.0 MB`, `' Paris'` #1 (`41.7%`), `model.layers.13`, circuit `50%` vs `0%`. **4B:** `3,015.3/3,196.0 MB`, `' Paris'` #1 (`56.1%`), `model.layers.11`, circuit `100%` (`KL=0.13372`) vs `0%`. **9B (`device_map="auto"` + CPU I/O offload + `_Int8CPULinear` `lm_head`):** `230.04 s` load, **all `32/32` blocks in `int4` on 6 GB GPU (`3,410.3/3,500.0 MB`!)**, **`' Paris'` #1 (`59.3%`, `22.56 s`)**, `generate` `' Paris.\nThe capital of France is'` (`109.26 s`), `8` eager attn layers (`183.75 s`), `abliterate/scan` `model.layers.7` (`270.61 s`). **`v_ratio=4` logit diff: `0.00e+00`**. Synthetic `_Int8CPULinear` spill: PASS | PASS |
| **Live CUDA `int8` (`Linear8bitLt`)** | `Qwen/Qwen2.5-0.5B` loaded in `int8` on RTX 3060: `infer`, `surgery/edit`, `surgery/edge`, `trace/circuit`, `blocks/fact` (`spread_layers=2`), `blocks/teach` (LoRA+GC), `abliterate` bake, `widen`, `layout` | Fixed `state.CB`/`state.SCB` dequant readback (`err: 126.82 -> 0.00000`) & `init_8bit_state()` order. `edit` readback `0.25000` (before & after fwd); `abliterate` bake `4` mats **`max_res=0.00268`** (down from `4.10052`); MEMIT `fact` `[9, 10]` **`0.0005 -> 0.9686`**; circuit `83%` match (`KL=0.01968`) | PASS |
| **Live Chrome UI & Playwright DOM Check** | `q25_05_nf4` (`int4`, `436 MB`) → `Tracer` → `5 · SAE & Circuit` → `Country → Capital (8)` → `Discover Circuit` | Playwright DOM: **before `rows=3, scrollHeight=58, clientHeight=58, lines=0`; after `rows=8, scrollHeight=139, clientHeight=139, lines=8`** (exact zero overflow/scrollbar), `console_errs=[]`, `bad_http=[]`; live Chrome screenshot & `recording_6.mp4` verified; circuit **`106,445/304,128` neurons (`33%` match, `KL=1.04431` vs `0%` random; held-out `50%` vs `0%`)** | PASS |
| **14-architecture matrix** | `gpt2`, `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_5`, `gemma2`, `gemma3`, `phi3`, `gpt_neox`, `opt`, `starcoder2`, `falcon` | `find_blocks`, `sizes`, `lora` build passed **14/14**; `mlp_layers` passed **12/12** non-MoE/non-Falcon (fixed Falcon `self_attention`, Phi-3 `gate_up_proj`, OPT `fc1`/`fc2`/`ffn_dim`) | PASS |
| **Fact editing (ridge + MEMIT)** | `spread_layers=2` + smooth ridge covariance $C^{-1}$ on tiny GPT-2 + undo | `blocks_edited=[0, 1]`, prob `0.0169 -> 0.0521`, undo restored both blocks bit-for-bit | PASS |
| **Multi-prompt circuit presets** | `POST /models/{id}/trace/circuit` with `preset="capitals"` + invalid `"bogus"` | `6` train / `2` held-out prompts; `"bogus"` rejected with `422` | PASS |
| **GPU memory protections** | Global `_gpu_lock` on heavy CUDA routes (incl. `/abliterate/*`), LRU CPU offload (`make_gpu_room`/`ensure_on_device`), LoRA activation checkpointing | Implemented & exercised under `verify_fixes.py` | PASS |
| **MCP & Frontend** | `verify_mcp.py`, `tsc --noEmit --noUnusedLocals --noUnusedParameters`, `npm run build` | `87 tools` PASS (`14s`); auto-sizing `Circuit prompts` textarea (`rows={3..8}`); strict `tsc` exit `0`; Vite build `1.02s` | PASS |

---

## Reproducibility

```bash
# Backend regression & MCP checks
cd backend
.venv\Scripts\python.exe -m compileall -q app mcp_server.py verify_fixes.py verify_mcp.py
.venv\Scripts\python.exe verify_mcp.py
.venv\Scripts\python.exe verify_fixes.py

# Frontend strict type-check & production build
cd ../frontend
npx tsc --noEmit --noUnusedLocals --noUnusedParameters
npm run build
```
