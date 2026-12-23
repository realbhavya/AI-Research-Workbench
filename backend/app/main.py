import os
from pathlib import Path
from typing import Optional

import anyio
from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from app.engine.architect import (
    apply_architecture_code,
    benchmark_custom_op,
    dry_run_validate,
    export_standalone_package,
    get_architecture_code,
    list_exports,
    revert_architecture,
    run_surgery_script_sandboxed,
    undo_last_change,
    undoable,
)
from app.engine import llm
from app.engine.diff import run_eval_diff
from app.engine.graph import GraphEdge, GraphNode, ModelGraph, MultiModelExecutor
from app.engine.runtime import SessionRegistry
from app.engine.store import WorkspaceStore
from app.engine.tracer import (
    compare_models,
    discover_circuit,
    generate_report,
    run_activation_patch,
    run_contrastive_scan,
    run_infer,
    run_sae_decompose,
    run_trace,
)
from app.schemas import (
    AddPartRequest,
    BlockRequest, LayoutRequest, ResizeRequest,
    TeachRequest,
    FactRequest,
    PartRequest,
    WidenRequest,
    PromptRequest,
    AddSkipConnectionRequest,
    CheckoutBranchRequest,
    CommitBranchRequest,
    CreateGraphRequest,
    DormancyRequest,
    DormancySuggestRequest,
    EdgeSurgeryRequest,
    EvalRequest,
    GraphEvalRequest,
    GraphRunRequest,
    GraphSnapshotRequest,
    LoadModelRequest,
    PresetCreateRequest,
    RemoveSkipConnectionRequest,
    ActivationPatchRequest,
    ArchApplyRequest,
    ArchRevertRequest,
    ArchValidateRequest,
    CustomOpBenchmarkRequest,
    ExportPackageRequest,
    PrecisionRequest,
    ScriptRunRequest,
    CircuitDiscoverRequest,
    CompareModelsRequest,
    ContrastiveScanRequest,
    RemoveSteeringRequest,
    SAEDecomposeRequest,
    SteeringVectorRequest,
    TraceReportRequest,
    TraceRequest,
    WeightEditRequest,
    AddNeuronsRequest,
    InferRequest,
    InsertLayerRequest,
    LinkRequest,
    RemoveLayerRequest,
)

WORKSPACE_DIR = Path(os.environ.get("WB_WORKSPACE") or Path(__file__).resolve().parents[2] / "workspace")
store = WorkspaceStore(WORKSPACE_DIR)
registry = SessionRegistry(store)
executor = MultiModelExecutor(registry, store)

app = FastAPI(
    title="Local White-Box AI Workbench API (Phase 3 — Synced Code Editor & Export)",
    version="0.4.0",
)
# The UI dev server, plus this server itself (Swagger at /docs).
ALLOWED_ORIGINS = [f"http://{h}:{p}" for h in ("localhost", "127.0.0.1") for p in (5173, 8000)]


class _OriginGuard:
    """Refuses HTTP and WebSocket calls made by pages from other origins.

    CORS alone is not enough: it does not cover WebSockets or "simple" requests.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            origin = dict(scope["headers"]).get(b"origin")
            if origin is not None and origin.decode("latin-1") not in ALLOWED_ORIGINS:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await Response("Origin not allowed", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


app.add_middleware(_OriginGuard)
# Blocks DNS rebinding, where a foreign hostname is pointed at 127.0.0.1.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "workspace": str(WORKSPACE_DIR),
        "loaded_models": len(registry.sessions),
        "graphs": len(executor.graphs),
    }


@app.get("/models/catalog")
def catalog():
    return {
        "models": [
            {
                "model_key": "xor_mlp",
                "source_type": "builtin",
                "title": "XOR Toy MLP (2 -> 6 -> 6 -> 1)",
                "hardware": "CPU (instant)",
            },
            {
                "model_key": "mod_add_mlp",
                "source_type": "builtin",
                "title": "Modular Addition MLP (10 -> 16 -> 16 -> 5)",
                "hardware": "CPU (instant)",
            },
            {
                "model_key": "cnn_shapes",
                "source_type": "builtin",
                "title": "CNN: 8x8 pictures -> line / cross / square",
                "hardware": "CPU (a few seconds)",
            },
            {
                "model_key": "lstm_recall",
                "source_type": "builtin",
                "title": "LSTM: remember the first of six 0/1 values",
                "hardware": "CPU (instant)",
            },
            {
                "model_key": "gru_recall",
                "source_type": "builtin",
                "title": "GRU: remember the first of six 0/1 values",
                "hardware": "CPU (instant)",
            },
            {
                "model_key": "gpt2",
                "source_type": "builtin",
                "title": "GPT-2 Small (~124M)",
                "hardware": "CPU or 4-8 GB VRAM (open weights via HF)",
            },
        ],
        "also_supports": [
            "source_type='huggingface' (any open-weight repo/local dir)",
            "source_type='safetensors_overlay'",
        ],
    }


@app.get("/models")
def list_loaded_models():
    return {"models": registry.list_models()}


@app.post("/models/load")
def load_model(req: LoadModelRequest):
    try:
        session = registry.load(
            model_key=req.model_key,
            source_type=req.source_type,
            model_id=req.model_id,
            device=req.device,
            checkpoint_path=req.checkpoint_path,
            local_files_only=req.local_files_only,
        )
        return {
            "status": "loaded",
            "model_id": session.model_id,
            "model_key": session.model_key,
            "task": session.meta.get("task"),
            "arch_family": session.meta.get("arch_family"),
            "device": session.device,
            "branch": session.current_branch,
            "layers": session.layer_names,
            "paired_next": session.paired_next,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/models/{model_id}/graph")
def get_model_graph(
    model_id: str,
    zoom: int = Query(0, ge=0, le=2),
    node: Optional[str] = None,
    out_start: int = Query(0, ge=0),
    out_count: int = Query(16, ge=1, le=64),
    in_start: int = Query(0, ge=0),
    in_count: int = Query(16, ge=1, le=64),
):
    try:
        session = registry.get(model_id)
        return session.get_graph(zoom, node, out_start, out_count, in_start, in_count)
    except (KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=404 if isinstance(exc, KeyError) else 400, detail=str(exc)
        )


# -------------------- Surgery Endpoints --------------------

@app.post("/models/{model_id}/surgery/edit")
def edit_parameter(model_id: str, req: WeightEditRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            result = session.edit_parameter(req.layer, req.param, req.index, req.value)
        if req.run_eval:
            result["impact_diff"] = run_eval_diff(session)
        return result
    except (KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/surgery/edge")
def edit_edge(model_id: str, req: EdgeSurgeryRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            result = session.edit_edge(req.layer, req.out_idx, req.in_idx, req.mode)
        if req.run_eval:
            result["impact_diff"] = run_eval_diff(session)
        return result
    except (KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/models/{model_id}/blocks")
def get_blocks(model_id: str):
    try:
        return llm.describe(registry.get(model_id))
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/blocks/set")
def set_block(model_id: str, req: BlockRequest):
    return _block_change(model_id, req.run_eval,
                         lambda s: s.set_block(**req.model_dump(exclude={"run_eval"})))


def _block_change(model_id: str, run_eval: bool, change):
    try:
        session = registry.get(model_id)
        with undoable(session):
            result = change(session)
        if run_eval:
            result["impact_diff"] = run_eval_diff(session)
        _notify_sync({"event": "blocks_updated", "model_id": model_id})
        return result
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/blocks/layout")
def set_layout(model_id: str, req: LayoutRequest):
    return _block_change(model_id, req.run_eval, lambda s: s.set_layout(req.order))


@app.post("/models/{model_id}/blocks/resize")
def resize_model(model_id: str, req: ResizeRequest):
    return _block_change(model_id, req.run_eval, lambda s: s.resize_model(**req.model_dump(exclude={"run_eval"})))


@app.post("/models/{model_id}/blocks/add")
def add_part(model_id: str, req: AddPartRequest):
    return _block_change(model_id, req.run_eval, lambda s: s.add_part(req.block, req.type, target=req.target, using=req.using, code=req.code))


@app.post("/models/{model_id}/blocks/strength")
def set_part_strength(model_id: str, req: PartRequest):
    return _block_change(model_id, req.run_eval, lambda s: s.set_part_strength(req.id, req.strength))


@app.post("/models/{model_id}/blocks/remove")
def remove_part(model_id: str, req: PartRequest):
    return _block_change(model_id, req.run_eval, lambda s: s.remove_part(req.id))


@app.post("/models/{model_id}/blocks/widen")
def widen_mlp(model_id: str, req: WidenRequest):
    return _block_change(model_id, req.run_eval, lambda s: s.widen_mlp(req.block, req.count))


@app.post("/models/{model_id}/blocks/fact")
def change_fact(model_id: str, req: FactRequest):
    return _block_change(model_id, req.run_eval, lambda s: s.change_fact(req.prompt, req.answer, req.block))


@app.post("/models/{model_id}/blocks/teach")
def teach_model(model_id: str, req: TeachRequest):
    def run(s):
        return s.teach(req.examples, req.steps, req.target, req.resume, req.part)

    if not req.resume:
        return _block_change(model_id, False, run)
    try:  # later chunks of one training run: no new undo step
        return run(registry.get(model_id))
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/blocks/scan")
def scan_blocks(model_id: str, req: PromptRequest):
    try:
        return llm.scan(registry.get(model_id), req.prompt, req.answer)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/blocks/generate")
def generate_blocks(model_id: str, req: PromptRequest):
    try:
        return llm.compare(registry.get(model_id), req.prompt, req.max_new_tokens)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/surgery/skip/add")
def add_skip(model_id: str, req: AddSkipConnectionRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            result = session.add_skip_connection(
                source_layer=req.source_layer,
                target_layer=req.target_layer,
                mode=req.mode,
                alpha=req.alpha,
                connection_id=req.connection_id,
                replace=True,
            )
        if req.run_eval:
            result["impact_diff"] = run_eval_diff(session)
        return result
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/surgery/skip/remove")
def remove_skip(model_id: str, req: RemoveSkipConnectionRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            result = session.remove_skip_connection(req.connection_id)
        if req.run_eval:
            result["impact_diff"] = run_eval_diff(session)
        return result
    except (KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=404 if isinstance(exc, KeyError) else 400, detail=str(exc)
        )


def _change(model_id: str, run_eval: bool, change):
    """One undoable change to a model, with the optional before/after eval."""
    try:
        session = registry.get(model_id)
        with undoable(session):
            result = change(session)
        if run_eval:
            result["impact_diff"] = run_eval_diff(session)
        return result
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/surgery/link")
def set_link(model_id: str, req: LinkRequest):
    return _change(model_id, req.run_eval, lambda s: s.set_link(req.layer, req.scale, req.prune, req.cut, req.bypass))


@app.post("/models/{model_id}/surgery/neurons/add")
def add_neurons(model_id: str, req: AddNeuronsRequest):
    return _change(model_id, req.run_eval, lambda s: s.add_neurons(req.where, req.count))


@app.post("/models/{model_id}/surgery/layer/insert")
def insert_layer(model_id: str, req: InsertLayerRequest):
    return _change(model_id, req.run_eval, lambda s: s.insert_layer(req.before))


@app.post("/models/{model_id}/surgery/layer/remove")
def remove_layer(model_id: str, req: RemoveLayerRequest):
    return _change(model_id, req.run_eval, lambda s: s.remove_layer(req.name))


@app.post("/models/{model_id}/surgery/dormancy")
def apply_dormancy(model_id: str, req: DormancyRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            result = session.apply_dormancy(
                layer=req.layer,
                mode=req.mode,
                indices=req.indices,
                selector=req.selector,
                solo=req.solo,
                next_layer=req.next_layer,
            )
        if req.run_eval:
            result["impact_diff"] = run_eval_diff(session)
        return result
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/dormancy/suggest")
def suggest_dormancy(model_id: str, req: DormancySuggestRequest):
    try:
        session = registry.get(model_id)
        return session.suggest_dormant_candidates(
            layer=req.layer, method=req.method, top_k=req.top_k, prompt=req.prompt
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/undo")
def undo(model_id: str):
    try:
        return undo_last_change(registry.get(model_id))
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/infer")
def infer(model_id: str, req: InferRequest):
    try:
        dumped = req.model_dump()
        return run_infer(registry.get(model_id), values=req.values, prompt=req.prompt,
                         inject=dumped["inject"], probe=dumped["probe"])
    except (KeyError, ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# -------------------- Diff, Branches, Presets & Script --------------------

@app.post("/models/{model_id}/eval")
def evaluate_model(model_id: str, req: EvalRequest):
    try:
        session = registry.get(model_id)
        return run_eval_diff(session, req.prompt, req.max_new_tokens, req.seed)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/models/{model_id}/branches")
def list_branches(model_id: str):
    try:
        session = registry.get(model_id)
        return {
            "active_branch": session.current_branch,
            "branches": store.list_branches(model_id),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/models/{model_id}/branches/commit")
def commit_branch(model_id: str, req: CommitBranchRequest):
    try:
        session = registry.get(model_id)
        return session.commit_branch(req.name, req.message)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/branches/checkout")
def checkout_branch(model_id: str, req: CheckoutBranchRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            return session.checkout_branch(req.name)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=404 if isinstance(exc, FileNotFoundError) else 400, detail=str(exc)
        )


@app.get("/models/{model_id}/script")
def get_model_script(model_id: str):
    try:
        session = registry.get(model_id)
        return {"branch": session.current_branch, "script": "\n".join(session.script_lines)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/models/{model_id}/presets")
def create_preset(model_id: str, req: PresetCreateRequest):
    try:
        session = registry.get(model_id)
        return store.save_preset(
            model_id, req.name, req.description, session.export_dormancy_state()
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/models/{model_id}/presets")
def list_presets(model_id: str):
    return {"presets": store.list_presets(model_id)}


@app.delete("/models/{model_id}/presets/{preset_id}")
def delete_preset(model_id: str, preset_id: str):
    store.delete_preset(preset_id)
    return {"deleted": preset_id}


@app.post("/models/{model_id}/presets/{preset_id}/apply")
def apply_preset(model_id: str, preset_id: str):
    try:
        session = registry.get(model_id)
        preset = store.get_preset(preset_id)
        with undoable(session):
            return session.apply_preset(preset["payload"])
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=404 if isinstance(exc, (KeyError, FileNotFoundError)) else 400,
            detail=str(exc),
        )


# -------------------- Arbitrary N-Model Graph Endpoints --------------------

@app.get("/graphs")
def list_graphs():
    return {"graphs": [g.to_dict() for g in executor.graphs.values()]}


@app.post("/graphs")
def create_or_update_graph(req: CreateGraphRequest):
    try:
        graph = ModelGraph(
            graph_id=req.graph_id,
            nodes={n.id: GraphNode(**n.model_dump()) for n in req.nodes},
            edges=[GraphEdge(**e.model_dump()) for e in req.edges],
            max_loop_iters=req.max_loop_iters,
            max_gpu_models=req.max_gpu_models,
        )
        return executor.upsert_graph(graph)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/graphs/{graph_id}/compatibility")
def graph_compatibility(graph_id: str):
    try:
        return executor.scan_compatibility(graph_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/graphs/{graph_id}/run")
def run_graph(graph_id: str, req: GraphRunRequest):
    try:
        return executor.run(
            graph_id,
            raw_inputs=req.inputs,
            edited_model_ids=req.edited_model_ids,
            max_new_tokens=req.max_new_tokens,
            seed=req.seed,
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:  # torch: wrong input size or type
        raise HTTPException(status_code=400, detail=f"Graph run failed, check the input sizes: {exc}")


@app.post("/graphs/{graph_id}/eval")
def eval_graph_cascade(graph_id: str, req: GraphEvalRequest):
    try:
        return executor.cascade_eval(
            graph_id,
            raw_inputs=req.inputs,
            max_new_tokens=req.max_new_tokens,
            seed=req.seed,
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/graphs/{graph_id}/snapshots")
def list_graph_snapshots(graph_id: str):
    return {"snapshots": store.list_graph_snapshots(graph_id)}


@app.post("/graphs/{graph_id}/snapshots")
def save_graph_snapshot(graph_id: str, req: GraphSnapshotRequest):
    try:
        return executor.save_snapshot(graph_id, req.snapshot_name, req.message)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/graphs/{graph_id}/snapshots/{snapshot_name}/restore")
def restore_graph_snapshot(graph_id: str, snapshot_name: str):
    try:
        return executor.restore_snapshot(graph_id, snapshot_name)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=404 if isinstance(exc, FileNotFoundError) else 400, detail=str(exc)
        )


@app.get("/graphs/{graph_id}/script")
def get_graph_script(graph_id: str):
    try:
        return {"graph_id": graph_id, "script": executor.export_graph_script(graph_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# -------------------- Phase 2: Live WebSocket Broadcast Hub --------------------

class _LiveHub:
    def __init__(self) -> None:
        self.clients: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.clients:
            self.clients.remove(ws)

    async def broadcast(self, event: dict) -> None:
        stale = []
        for ws in list(self.clients):
            try:
                await ws.send_json(event)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


live_hub = _LiveHub()


def _notify_sync(event: dict) -> None:
    try:
        # Sync endpoints run in a worker thread, so hop back to the event loop.
        anyio.from_thread.run(live_hub.broadcast, event)
    except RuntimeError:
        pass  # called outside a request thread


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await live_hub.connect(ws)
    try:
        await ws.send_json({"event": "connected", "loaded_models": len(registry.sessions)})
        while True:
            msg = await ws.receive_text()
            if msg.strip().lower() == "ping":
                await ws.send_json({"event": "pong"})
    except WebSocketDisconnect:
        live_hub.disconnect(ws)
    except Exception:
        live_hub.disconnect(ws)


# -------------------- Phase 2: Steering Vector Endpoints --------------------

@app.get("/models/{model_id}/steering")
def get_steering_vectors(model_id: str):
    try:
        session = registry.get(model_id)
        return {"model_id": model_id, "steering_vectors": session.list_steering_vectors()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/models/{model_id}/steering/set")
def set_steering_vector(model_id: str, req: SteeringVectorRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = session.set_steering_vector(
                layer=req.layer,
                vector=req.vector,
                alpha=req.alpha,
                label=req.label,
                normalize=req.normalize,
            )
        if req.run_eval:
            res["impact_diff"] = run_eval_diff(session)
        _notify_sync({"event": "steering_updated", "model_id": model_id, "layer": req.layer, "alpha": req.alpha})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/steering/remove")
def remove_steering_vector(model_id: str, req: RemoveSteeringRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = session.remove_steering_vector(req.layer)
        if req.run_eval:
            res["impact_diff"] = run_eval_diff(session)
        _notify_sync({"event": "steering_removed", "model_id": model_id, "layer": req.layer})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404 if isinstance(exc, KeyError) else 400, detail=str(exc))


@app.post("/models/{model_id}/steering/clear")
def clear_steering_vectors(model_id: str):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = session.clear_steering_vectors()
        _notify_sync({"event": "steering_cleared", "model_id": model_id})
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# -------------------- Phase 2: Tracer, Patching, Contrastive, SAE & Circuit --------------------

@app.post("/models/{model_id}/trace/run")
def trace_model(model_id: str, req: TraceRequest):
    try:
        session = registry.get(model_id)
        res = run_trace(
            session,
            prompt=req.prompt,
            layer=req.layer,
            top_k=req.top_k,
            max_neurons=req.max_neurons,
        )
        _notify_sync({"event": "trace_completed", "model_id": model_id, "layer": res["selected_layer"]})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/trace/patch")
def trace_patch(model_id: str, req: ActivationPatchRequest):
    try:
        session = registry.get(model_id)
        res = run_activation_patch(
            session,
            layer=req.layer,
            clean_prompt=req.clean_prompt,
            corrupted_prompt=req.corrupted_prompt,
            clean_sample_idx=req.clean_sample_idx,
            corrupted_sample_idx=req.corrupted_sample_idx,
            target_idx=req.target_idx,
            neuron_indices=req.neuron_indices,
            sweep_all_layers=req.sweep_all_layers,
            max_neurons=req.max_neurons,
        )
        _notify_sync({"event": "patch_completed", "model_id": model_id, "layer": res["target_layer"]})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/trace/contrastive")
def trace_contrastive(model_id: str, req: ContrastiveScanRequest):
    try:
        session = registry.get(model_id)
        return run_contrastive_scan(
            session,
            layer=req.layer,
            target_prompts=req.target_prompts,
            retain_prompts=req.retain_prompts,
            target_sample_indices=req.target_sample_indices,
            retain_sample_indices=req.retain_sample_indices,
            top_k=req.top_k,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/trace/sae")
def trace_sae(model_id: str, req: SAEDecomposeRequest):
    try:
        session = registry.get(model_id)
        return run_sae_decompose(
            session,
            layer=req.layer,
            prompt=req.prompt,
            latent_mult=req.latent_mult,
            l1_coef=req.l1_coef,
            steps=req.steps,
            top_k_features=req.top_k_features,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/trace/circuit")
def trace_circuit(model_id: str, req: CircuitDiscoverRequest):
    try:
        session = registry.get(model_id)
        return discover_circuit(
            session,
            prompt=req.prompt,
            target_idx=req.target_idx,
            keep_fraction=req.keep_fraction,
            min_edges_per_layer=req.min_edges_per_layer,
            max_display_edges=req.max_display_edges,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/trace/compare")
def trace_compare(req: CompareModelsRequest):
    try:
        return compare_models(registry, req.model_id_a, req.model_id_b, prompt=req.prompt)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/trace/report")
def trace_report(model_id: str, req: TraceReportRequest):
    try:
        session = registry.get(model_id)
        return generate_report(
            session,
            title=req.title,
            prompt=req.prompt,
            include_trace=req.include_trace,
            include_patch=req.include_patch,
            save_to_store=req.save_to_store,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/models/{model_id}/trace/runs")
def list_trace_runs(model_id: str, limit: int = Query(30, ge=1, le=200)):
    return {"model_id": model_id, "runs": store.list_trace_runs(model_id, limit=limit)}


@app.delete("/models/{model_id}/trace/runs/{run_id}")
def delete_trace_run(model_id: str, run_id: str):
    store.delete_trace_run(run_id)
    return {"deleted": run_id}


# -------------------- Phase 3: Synced Code Editor, Precision, Bench & Export --------------------

@app.get("/models/{model_id}/arch/code")
def get_arch_code(model_id: str):
    try:
        session = registry.get(model_id)
        return get_architecture_code(session)
    except (KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=404 if isinstance(exc, KeyError) else 400, detail=str(exc)
        )


@app.post("/models/{model_id}/arch/validate")
def validate_arch_code(model_id: str, req: ArchValidateRequest):
    try:
        session = registry.get(model_id)
        return dry_run_validate(
            session,
            code=req.code,
            transfer_policy=req.transfer_policy,
            init_new=req.init_new,
            timeout_s=req.timeout_s,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/arch/apply")
def apply_arch_code(model_id: str, req: ArchApplyRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = apply_architecture_code(
                session,
                code=req.code,
                transfer_policy=req.transfer_policy,
                init_new=req.init_new,
                timeout_s=req.timeout_s,
            )
        if res.get("rolled_back"):
            session.undo_stack.pop()  # nothing changed
        if req.run_eval and not res.get("rolled_back"):
            try:
                res["impact_diff"] = run_eval_diff(session)
            except Exception as eval_exc:
                res["impact_diff_error"] = str(eval_exc)
        _notify_sync({
            "event": "arch_applied",
            "model_id": model_id,
            "status": res.get("status"),
            "rolled_back": res.get("rolled_back"),
        })
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/arch/revert")
def revert_arch_code(model_id: str, req: ArchRevertRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = revert_architecture(session, to_base=req.to_base)
        if req.run_eval:
            try:
                res["impact_diff"] = run_eval_diff(session)
            except Exception as eval_exc:
                res["impact_diff_error"] = str(eval_exc)
        _notify_sync({"event": "arch_reverted", "model_id": model_id, "to_base": req.to_base})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/script/run")
def run_script_sandbox(model_id: str, req: ScriptRunRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = run_surgery_script_sandboxed(session, req.script)
        if res.get("rolled_back"):
            session.undo_stack.pop()  # nothing changed
        if req.run_eval and not res.get("rolled_back"):
            try:
                res["impact_diff"] = run_eval_diff(session)
            except Exception as eval_exc:
                res["impact_diff_error"] = str(eval_exc)
        _notify_sync({"event": "script_ran", "model_id": model_id, "status": res.get("status")})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/precision")
def set_precision(model_id: str, req: PrecisionRequest):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = session.set_layer_precision(req.layer, req.precision)
        if req.run_eval:
            res["impact_diff"] = run_eval_diff(session)
        _notify_sync({"event": "precision_updated", "model_id": model_id, "layer": req.layer, "precision": req.precision})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/precision/reset")
def reset_precision(model_id: str):
    try:
        session = registry.get(model_id)
        with undoable(session):
            res = session.clear_precision()
        _notify_sync({"event": "precision_reset", "model_id": model_id})
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/models/{model_id}/bench/custom_op")
def bench_custom_op(model_id: str, req: CustomOpBenchmarkRequest):
    try:
        session = registry.get(model_id)
        return benchmark_custom_op(session, layer=req.layer, expr=req.expr, iters=req.iters)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/models/{model_id}/export")
def export_model_package(model_id: str, req: ExportPackageRequest):
    try:
        session = registry.get(model_id)
        res = export_standalone_package(session, export_name=req.export_name)
        _notify_sync({"event": "export_created", "model_id": model_id, "export_name": res["export_name"]})
        return res
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/models/{model_id}/exports")
def get_model_exports(model_id: str):
    try:
        session = registry.get(model_id)
        return {"model_id": model_id, "exports": list_exports(session)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/models/{model_id}/exports/{export_name}/download")
def download_export_zip(model_id: str, export_name: str):
    try:
        session = registry.get(model_id)
        from app.engine.store import validate_name
        safe = validate_name(export_name, "export_name")
        zip_path = session.store.root_dir / "exports" / f"{safe}.zip"
        if not zip_path.exists():
            raise FileNotFoundError(f"Export zip '{safe}.zip' not found.")
        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename=f"{safe}.zip",
        )
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=404 if isinstance(exc, (KeyError, FileNotFoundError)) else 400,
            detail=str(exc),
        )


from app.hf_routes import router as hf_router
from app.phase4_routes import mount_phase4_routes
mount_phase4_routes(app, registry)
app.include_router(hf_router)
