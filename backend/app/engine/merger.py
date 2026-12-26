from __future__ import annotations

import copy
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import torch
from app.engine.kinds import layer_kind

MergeMethod = Literal["linear", "soup", "slerp", "task_arithmetic", "ties", "dare"]


def _state_dict_cpu(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", dtype=torch.float32).clone() for k, v in model.state_dict().items()}


def _normalize_weights(weights: Optional[Sequence[float]], count: int) -> List[float]:
    if not weights or len(weights) != count:
        return [1.0 / count] * count
    total = sum(float(w) for w in weights)
    if total == 0.0:
        return [1.0 / count] * count
    return [float(w) / total for w in weights]


def _slerp(t: float, v0: torch.Tensor, v1: torch.Tensor, dot_threshold: float = 0.9995) -> torch.Tensor:
    v0_flat = v0.reshape(-1)
    v1_flat = v1.reshape(-1)
    n0 = torch.linalg.norm(v0_flat)
    n1 = torch.linalg.norm(v1_flat)
    if n0 == 0 or n1 == 0:
        return (1.0 - t) * v0 + t * v1
    u0 = v0_flat / n0
    u1 = v1_flat / n1
    dot = torch.clamp(torch.dot(u0, u1), -1.0, 1.0)
    if torch.abs(dot) > dot_threshold:
        out = (1.0 - t) * v0_flat + t * v1_flat
        return out.reshape(v0.shape)
    theta_0 = torch.acos(dot)
    sin_theta_0 = torch.sin(theta_0)
    theta_t = theta_0 * t
    s0 = torch.sin(theta_0 - theta_t) / sin_theta_0
    s1 = torch.sin(theta_t) / sin_theta_0
    return (s0 * v0_flat + s1 * v1_flat).reshape(v0.shape)


def _trim_ties(delta: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0 or delta.numel() == 0:
        return delta
    k = max(1, int(delta.numel() * max(0.01, density)))
    flat = delta.reshape(-1)
    threshold = torch.topk(torch.abs(flat), k, largest=True).values.min()
    mask = torch.abs(flat) >= threshold
    return (flat * mask).reshape(delta.shape)


def _apply_dare(delta: torch.Tensor, drop_rate: float, generator: torch.Generator) -> torch.Tensor:
    p = max(0.0, min(0.95, float(drop_rate)))
    if p == 0.0:
        return delta
    keep_prob = 1.0 - p
    mask = torch.bernoulli(torch.full_like(delta, keep_prob), generator=generator)
    return (delta * mask) / keep_prob


def check_merge_compatibility(models: Dict[str, torch.nn.Module]) -> Dict[str, Any]:
    names = list(models.keys())
    if len(models) < 2:
        return {"compatible": False, "reason": "Need at least 2 models to merge.", "shared_keys": 0, "mismatched_keys": []}

    ref_name = names[0]
    ref_sd = models[ref_name].state_dict()
    ref_keys = set(ref_sd.keys())

    shared = set(ref_keys)
    mismatched: List[str] = []
    for name in names[1:]:
        sd = models[name].state_dict()
        mismatched.extend(f"{k} (missing in {name})" for k in sorted(ref_keys - set(sd.keys())))
        mismatched.extend(f"{k} (only in {name})" for k in sorted(set(sd.keys()) - ref_keys))
        shared &= set(sd.keys())
        for k in list(shared):
            if sd[k].shape != ref_sd[k].shape:
                mismatched.append(f"{k} ({ref_name}:{tuple(ref_sd[k].shape)} vs {name}:{tuple(sd[k].shape)})")

    compatible = len(shared) > 0 and len(mismatched) == 0
    # Same shapes is not enough: separately trained models order their neurons differently, so
    # averaging them mixes unrelated neurons. Fine-tunes of one base stay close in weight space.
    similarity, warning = None, None
    if compatible:
        keys = [k for k in shared if ref_sd[k].is_floating_point() and ref_sd[k].numel() > 1]
        sims = [float(torch.nn.functional.cosine_similarity(
                    ref_sd[k].float().reshape(1, -1), models[n].state_dict()[k].float().reshape(1, -1)).item())
                for n in names[1:] for k in keys]
        similarity = round(sum(sims) / len(sims), 4) if sims else None
        if similarity is not None and similarity < 0.5:
            warning = (f"These models look separately trained (weight similarity {similarity:.2f}): their neurons are "
                       "not lined up, so averaging weights mixes unrelated neurons. Merge fine-tunes of one base model.")
        elif similarity is not None and similarity > 0.9999:
            warning = "These models have the same weights, so merging them changes nothing."
    return {
        "compatible": compatible,
        "reference_model": ref_name,
        "models": names,
        "shared_keys": len(shared),
        "total_ref_keys": len(ref_keys),
        "mismatched_keys": mismatched,
        "weight_similarity": similarity,
        "warning": warning,
    }


def merge_models(
    models: List[torch.nn.Module],
    method: MergeMethod = "linear",
    weights: Optional[Sequence[float]] = None,
    base_model: Optional[torch.nn.Module] = None,
    t: float = 0.5,
    scaling: float = 1.0,
    density: float = 0.2,
    drop_rate: float = 0.5,
    seed: int = 42,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if len(models) < 2:
        raise ValueError("merge_models requires at least 2 models.")

    if any(layer_kind(m) in ("conv", "rnn") for model in models for m in model.modules()):
        raise ValueError("Merging only works on models made of Linear layers, not CNN, LSTM or GRU.")

    compat = check_merge_compatibility({f"m{i}": m for i, m in enumerate(models)})
    if not compat["compatible"]:
        keys = [str(k) for k in compat["mismatched_keys"]]
        more = f" and {len(keys) - 3} more" if len(keys) > 3 else ""
        raise ValueError(
            "Models are not merge-compatible: merging needs the same architecture, but layer shapes differ "
            f"({'; '.join(keys[:3])}{more}). Use Scan Strategies for ways to connect them."
        )

    norm_w = _normalize_weights(weights, len(models))
    sds = [_state_dict_cpu(m) for m in models]
    base_sd = _state_dict_cpu(base_model) if base_model is not None else sds[0]

    merged_sd: Dict[str, torch.Tensor] = {}
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ref_state = models[0].state_dict()

    for key in ref_state.keys():
        tensors = [sd[key] for sd in sds]
        orig_dtype = ref_state[key].dtype

        if method in ("linear", "soup"):
            w_list = [1.0 / len(tensors)] * len(tensors) if method == "soup" else norm_w
            acc = torch.zeros_like(tensors[0])
            for w, ten in zip(w_list, tensors):
                acc = acc + w * ten
            merged_sd[key] = acc.to(orig_dtype)

        elif method == "slerp":
            if len(tensors) != 2:
                raise ValueError("SLERP requires exactly 2 models.")
            merged_sd[key] = _slerp(float(t), tensors[0], tensors[1]).to(orig_dtype)

        elif method == "task_arithmetic":
            b = base_sd[key]
            acc = b.clone()
            for w, ten in zip(norm_w, tensors):
                acc = acc + float(scaling) * w * (ten - b)
            merged_sd[key] = acc.to(orig_dtype)

        elif method == "ties":
            b = base_sd[key]
            trimmed = [_trim_ties(ten - b, float(density)) for ten in tensors]
            stacked = torch.stack(trimmed, dim=0)
            weighted_sum = torch.zeros_like(b)
            for w, tr in zip(norm_w, trimmed):
                weighted_sum = weighted_sum + w * tr
            sign_consensus = torch.sign(weighted_sum)
            agree_mask = (torch.sign(stacked) == sign_consensus.unsqueeze(0)).float()
            denom = torch.clamp(agree_mask.sum(dim=0), min=1.0)
            merged_delta = (stacked * agree_mask).sum(dim=0) / denom
            merged_sd[key] = (b + float(scaling) * merged_delta).to(orig_dtype)

        elif method == "dare":
            b = base_sd[key]
            acc = b.clone()
            for w, ten in zip(norm_w, tensors):
                d = _apply_dare(ten - b, float(drop_rate), gen)
                acc = acc + float(scaling) * w * d
            merged_sd[key] = acc.to(orig_dtype)

        else:
            raise ValueError(f"Unsupported merge method: {method}")

    merged_module = copy.deepcopy(models[0]).to("cpu")
    merged_module.load_state_dict(merged_sd, strict=True)
    merged_module.eval()

    param_count = sum(p.numel() for p in merged_module.parameters())
    total_l2_from_ref = sum(
        float(torch.linalg.norm((merged_sd[k].float() - sds[0][k].float())).item())
        for k in merged_sd
    )

    report = {
        "warning": compat.get("warning"),
        "weight_similarity": compat.get("weight_similarity"),
        "method": method,
        "num_models": len(models),
        "weights": norm_w,
        "param_count": param_count,
        "total_l2_delta_from_ref": round(total_l2_from_ref, 6),
        "config": {
            "t": t,
            "scaling": scaling,
            "density": density,
            "drop_rate": drop_rate,
            "seed": seed,
        },
    }
    return merged_module, report
