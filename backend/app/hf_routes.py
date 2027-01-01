"""Hugging Face Hub search. Nothing is sent unless the user searches."""
from fastapi import APIRouter, HTTPException, Query
from huggingface_hub import HfApi

router = APIRouter(tags=["huggingface"])


@router.get("/hf/search")
def hf_search(
    q: str = Query(..., min_length=2, max_length=100),
    limit: int = Query(15, ge=1, le=50),
):
    try:
        found = HfApi().list_models(search=q, pipeline_tag="text-generation", sort="downloads", limit=limit)
        return {"models": [{"repo_id": m.id, "downloads": m.downloads or 0} for m in found]}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Hugging Face search failed: {exc}")


@router.get("/hf/info")
def hf_info(repo_id: str = Query(..., min_length=1, max_length=200)):
    """Download size and access restrictions, so the user sees them before loading."""
    try:
        info = HfApi().model_info(repo_id, files_metadata=True)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not read '{repo_id}': {exc}")
    files = info.siblings or []
    ggufs = sorted([f for f in files if f.rfilename.lower().endswith(".gguf")], key=lambda f: f.size or 0)
    # transformers downloads safetensors when present, otherwise .bin or .gguf weights
    weights = [f for f in files if f.rfilename.endswith(".safetensors")] or [
        f for f in files if f.rfilename.endswith(".bin")
    ] or ggufs
    return {
        "repo_id": repo_id,
        "size_bytes": sum(f.size or 0 for f in weights),
        "gated": bool(info.gated),
        "custom_code": any(f.rfilename.endswith(".py") for f in files),
        "gguf_files": [{"filename": f.rfilename, "size_bytes": f.size or 0} for f in ggufs],
    }
