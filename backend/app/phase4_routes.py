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


def mount_phase4_routes(app, sessions_dict: dict) -> None:
    """
    Register Phase 4 endpoints onto the existing FastAPI app:
      POST /bridge/recommend
      POST /bridge/benchmark
      POST /graphs/{graph_id}/merge
    Usage in app/main.py:
      from app.phase4_routes import mount_phase4_routes
      mount_phase4_routes(app, SESSIONS)
    """

    def _get_module(model_id: str):
        sess = sessions_dict.get(model_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not loaded.")
        return getattr(sess, "active_model", None) or getattr(sess, "model", None)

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
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {
            "graph_id": graph_id,
            "output_model_id": req.output_model_id,
            "report": report,
            "param_count": sum(p.numel() for p in merged_mod.parameters()),
        }

    app.include_router(router)
