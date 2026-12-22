from __future__ import annotations

import torch
import torch.nn as nn

from app.engine.merger import check_merge_compatibility, merge_models
from app.engine.bridge import (
    LRUDeviceManager,
    benchmark_latent_adapter,
    recommend_pair_strategies,
)


def _make_mlp(in_d: int = 2, h_d: int = 8, out_d: int = 1, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(in_d, h_d), nn.GELU(), nn.Linear(h_d, out_d))


def main() -> None:
    m_a = _make_mlp(2, 8, 1, seed=1)
    m_b = _make_mlp(2, 8, 1, seed=2)
    m_base = _make_mlp(2, 8, 1, seed=0)
    m_other = _make_mlp(4, 16, 3, seed=3)

    # 1. Compatibility check
    compat = check_merge_compatibility({"a": m_a, "b": m_b})
    assert compat["compatible"] is True, compat
    incompat = check_merge_compatibility({"a": m_a, "other": m_other})
    assert incompat["compatible"] is False, incompat
    print("1. check_merge_compatibility OK")

    # 2. All 6 merge methods
    for method in ("linear", "soup", "slerp", "task_arithmetic", "ties", "dare"):
        merged, rep = merge_models([m_a, m_b], method=method, base_model=m_base)
        out = merged(torch.randn(2, 2))
        assert torch.isfinite(out).all(), f"Non-finite output for {method}"
        assert rep["method"] == method
    print("2. merge_models (linear/soup/slerp/task_arithmetic/ties/dare) OK")

    # 3. Pairwise recommender (compatible + cross-shape)
    rec1 = recommend_pair_strategies("a", m_a, "b", m_b)
    assert rec1["merge_compatible"] is True and len(rec1["strategies"]) >= 2
    rec2 = recommend_pair_strategies("a", m_a, "other", m_other)
    assert rec2["merge_compatible"] is False and rec2["strategies"][0]["kind"] == "adapter"
    print("3. recommend_pair_strategies OK")

    # 4. Latent projection adapter micro-benchmark
    bench = benchmark_latent_adapter(in_dim=4, out_dim=8, steps=15, hidden_dim=8)
    assert bench["final_loss"] <= bench["initial_loss"]
    print(f"4. benchmark_latent_adapter OK: {bench['initial_loss']} -> {bench['final_loss']} ({bench['train_ms']} ms)")

    # 5. LRU device manager offloading
    lru = LRUDeviceManager(max_gpu_models=1, target_device="cpu")
    lru.activate("a", m_a)
    lru.activate("b", m_b)
    assert lru.stats()["evictions"] == 1
    assert lru.stats()["resident_models"] == ["b"]
    print("5. LRUDeviceManager OK")

    print("\nALL PHASE 4 CHECKS PASSED!")


if __name__ == "__main__":
    main()
