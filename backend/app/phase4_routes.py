from __future__ import annotations

from fastapi import APIRouter, HTTPException
from app.engine.bridge import (
    LRUDeviceManager,
    benchmark_latent_adapter,
    recommend_pair_strategies,
)
from app.engine.merger import merge_models
from app.phase4_schemas import (
    BridgeBenchmarkRequest,
    BridgeRecommendRequest,
    MergeModelsRequest,
)

router = APIRouter(tags=["phase4-bridge-merge"])


def mount_phase4_routes(app, registry) -> None:
    """
    Register Phase 4 endpoints onto the existing FastAPI app:
      POST /bridge/recommend
      POST /bridge/benchmark
      POST /graphs/{graph_id}/merge
    Usage in app/main.py:
      from app.phase4_routes import mount_phase4_routes
      mount_phase4_routes(app, registry)
    """

    sessions_dict = registry.sessions

    def _get_module(model_id: str):
        sess = sessions_dict.get(model_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not loaded.")
        return getattr(sess, "active_model", None) or getattr(sess, "model", None)

    def _register(req: MergeModelsRequest, merged_mod) -> None:
        """Loads the merged weights as a model of their own, so they can be inspected."""
        first = sessions_dict[req.model_ids[0]]
        session = registry.load(
            model_key=first.model_key,
            source_type=first.source_type,
            model_id=req.output_model_id,
            device=first.device,
            checkpoint_path=first.checkpoint_path,
            local_files_only=first.local_files_only,
        )
        try:
            session.active_model.load_state_dict(merged_mod.state_dict())
        except RuntimeError:
            del sessions_dict[req.output_model_id]
            raise ValueError("Cannot keep the merged model: its layer shapes differ from the base model.")
        session.commit_branch("merged", f"{req.method} merge of {', '.join(req.model_ids)}")

    @router.post("/bridge/recommend")
    def bridge_recommend(req: BridgeRecommendRequest):
        mod_a = _get_module(req.model_a_id)
        mod_b = _get_module(req.model_b_id)
        return recommend_pair_strategies(req.model_a_id, mod_a, req.model_b_id, mod_b)

    @router.post("/bridge/benchmark")
    def bridge_benchmark(req: BridgeBenchmarkRequest):
        return benchmark_latent_adapter(
            in_dim=req.in_dim,
            out_dim=req.out_dim,
            steps=req.steps,
            batch_size=req.batch_size,
            lr=req.lr,
            hidden_dim=req.hidden_dim,
            seed=req.seed,
        )

    @router.post("/graphs/{graph_id}/merge")
    def graph_merge(graph_id: str, req: MergeModelsRequest):
        if req.output_model_id in sessions_dict:
            raise HTTPException(status_code=400, detail=f"Model id '{req.output_model_id}' is already in use.")
        mods = [_get_module(mid) for mid in req.model_ids]
        base_mod = _get_module(req.base_model_id) if req.base_model_id else None
        try:
            merged_mod, report = merge_models(
                models=mods,
                method=req.method,
                weights=req.weights,
                base_model=base_mod,
                t=req.t,
                scaling=req.scaling,
                density=req.density,
                drop_rate=req.drop_rate,
                seed=req.seed,
            )
            _register(req, merged_mod)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {
            "graph_id": graph_id,
            "output_model_id": req.output_model_id,
            "report": report,
            "param_count": sum(p.numel() for p in merged_mod.parameters()),
        }

    app.include_router(router)
