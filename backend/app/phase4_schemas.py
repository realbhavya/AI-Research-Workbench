from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

MergeMethod = Literal["linear", "soup", "slerp", "task_arithmetic", "ties", "dare"]


class BridgeRecommendRequest(BaseModel):
    model_a_id: str
    model_b_id: str


class BridgeBenchmarkRequest(BaseModel):
    in_dim: int = Field(..., ge=1)
    out_dim: int = Field(..., ge=1)
    steps: int = Field(20, ge=1, le=500)
    batch_size: int = Field(8, ge=1, le=256)
    lr: float = Field(1e-2, gt=0.0)
    hidden_dim: Optional[int] = Field(None, ge=1)
    seed: int = 42


class MergeModelsRequest(BaseModel):
    model_ids: List[str] = Field(..., min_length=2)
    output_model_id: str = "merged_model"
    method: MergeMethod = "linear"
    weights: Optional[List[float]] = None
    base_model_id: Optional[str] = None
    t: float = Field(0.5, ge=0.0, le=1.0)
    scaling: float = 1.0
    density: float = Field(0.2, gt=0.0, le=1.0)
    drop_rate: float = Field(0.5, ge=0.0, lt=0.95)
    seed: int = 42
