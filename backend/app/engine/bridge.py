from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from app.engine.merger import check_merge_compatibility


def estimate_vram_mb(model: nn.Module, bytes_per_param: int = 4) -> float:
    params = sum(p.numel() for p in model.parameters())
    return round((params * bytes_per_param) / (1024 * 1024), 4)


def _infer_io_dims(model: nn.Module) -> Tuple[Optional[int], Optional[int]]:
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linear_layers:
        return None, None
    return int(linear_layers[0].in_features), int(linear_layers[-1].out_features)


def recommend_pair_strategies(
    name_a: str,
    model_a: nn.Module,
    name_b: str,
    model_b: nn.Module,
) -> Dict[str, Any]:
    compat = check_merge_compatibility({name_a: model_a, name_b: model_b})
    in_a, out_a = _infer_io_dims(model_a)
    in_b, out_b = _infer_io_dims(model_b)
    vram_a = estimate_vram_mb(model_a)
    vram_b = estimate_vram_mb(model_b)

    strategies: List[Dict[str, Any]] = []

    if compat["compatible"]:
        strategies.append({
            "id": "weight_merge_ties",
            "title": "Weight Merge (Linear / SLERP / TIES / DARE)",
            "rank": 1,
            "kind": "merge",
            "feasible": True,
            "estimated_vram_mb": round(max(vram_a, vram_b) * 1.25, 4),
            "rationale": (
                f"{compat['shared_keys']} shared tensors with matching shapes. "
                "Zero inference overhead after merging."
                + (f" Warning: {compat['warning']}" if compat.get("warning") else "")
            ),
            "warning": compat.get("warning"),
            "recommended_params": {"method": "ties", "density": 0.2, "scaling": 1.0},
        })

    if out_a is not None and in_b is not None:
        direct_match = out_a == in_b
        strategies.append({
            "id": "latent_projection_adapter",
            "title": "Direct Wire" if direct_match else f"Latent Projection Adapter ({out_a} -> {in_b})",
            "rank": 1 if not compat["compatible"] else 2,
            "kind": "adapter",
            "feasible": True,
            "estimated_vram_mb": round(vram_a + vram_b + (out_a * in_b * 4) / (1024 * 1024), 4),
            "rationale": (
                f"Output dim of '{name_a}' ({out_a}) matches input dim of '{name_b}' ({in_b})."
                if direct_match
                else f"Trainable linear/MLP adapter projects '{name_a}' ({out_a}) into '{name_b}' ({in_b})."
            ),
            "recommended_params": {"in_dim": out_a, "out_dim": in_b, "hidden_dim": max(out_a, in_b)},
        })

    strategies.append({
        "id": "text_space_bridge",
        "title": "Sequential Text / IO-Space Bridge",
        "rank": len(strategies) + 1,
        "kind": "text_bridge",
        "feasible": True,
        "estimated_vram_mb": round(max(vram_a, vram_b), 4),
        "rationale": "Runs sequentially with LRU offloading so only one model occupies VRAM at a time.",
        "recommended_params": {"max_gpu_models": 1},
    })

    strategies.sort(key=lambda s: s["rank"])
    return {
        "pair": [name_a, name_b],
        "merge_compatible": compat["compatible"],
        "merge_warning": compat.get("warning"),
        "io_shapes": {
            name_a: {"in_dim": in_a, "out_dim": out_a, "vram_mb": vram_a},
            name_b: {"in_dim": in_b, "out_dim": out_b, "vram_mb": vram_b},
        },
        "peak_vram_mb_parallel": round(vram_a + vram_b, 4),
        "peak_vram_mb_offloaded": round(max(vram_a, vram_b), 4),
        "strategies": strategies,
    }


class LatentProjectionAdapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        if hidden_dim and hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_dim),
            )
        else:
            self.net = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def benchmark_latent_adapter(
    in_dim: int,
    out_dim: int,
    steps: int = 20,
    batch_size: int = 8,
    lr: float = 1e-2,
    hidden_dim: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    adapter = LatentProjectionAdapter(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim)
    opt = torch.optim.Adam(adapter.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    x = torch.randn(batch_size, in_dim)
    target = torch.randn(batch_size, out_dim)

    t0 = time.perf_counter()
    losses: List[float] = []
    for _ in range(max(1, steps)):
        opt.zero_grad()
        pred = adapter(x)
        loss = loss_fn(pred, target)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 6))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        ti = time.perf_counter()
        _ = adapter(x)
        infer_ms = (time.perf_counter() - ti) * 1000.0

    return {
        "in_dim": in_dim,
        "out_dim": out_dim,
        "hidden_dim": hidden_dim,
        "param_count": sum(p.numel() for p in adapter.parameters()),
        "steps": steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_curve": losses,
        "train_ms": round(elapsed_ms, 3),
        "infer_ms": round(infer_ms, 3),
    }


class LRUDeviceManager:
    def __init__(self, max_gpu_models: int = 1, target_device: Optional[str] = None):
        self.max_gpu_models = max(1, int(max_gpu_models))
        self.target_device = target_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._resident: "OrderedDict[str, nn.Module]" = OrderedDict()
        self.evictions: int = 0

    def activate(self, model_id: str, model: nn.Module) -> nn.Module:
        if model_id in self._resident:
            self._resident.move_to_end(model_id)
            return model

        while len(self._resident) >= self.max_gpu_models:
            _, evicted = self._resident.popitem(last=False)
            if self.target_device != "cpu":
                evicted.to("cpu")
            self.evictions += 1

        model.to(self.target_device)
        self._resident[model_id] = model
        return model

    def stats(self) -> Dict[str, Any]:
        return {
            "target_device": self.target_device,
            "max_gpu_models": self.max_gpu_models,
            "resident_models": list(self._resident.keys()),
            "evictions": self.evictions,
        }
