"""Per-arrow controls and layers inserted on an arrow.

A "link" belongs to the layer an arrow points into. It changes how that layer's weights are
applied at run time, so the stored weights are never touched and Reset always works.
"""
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_LINK = {"scale": 1.0, "prune": 0.0, "cut": False, "bypass": False}


def effective_weight(w: torch.Tensor, link: Dict[str, Any]) -> torch.Tensor:
    """w is (out, in). Returns the weight the layer should behave as if it had."""
    if link["bypass"]:
        return torch.eye(w.shape[0], w.shape[1], dtype=w.dtype, device=w.device)
    if link["cut"]:
        return w * 0
    k = int(link["prune"] * w.numel())
    if k > 0:
        threshold = w.detach().abs().flatten().float().kthvalue(k).values
        w = w * (w.detach().abs().float() > threshold)
    return w * link["scale"]


def link_hook(link: Dict[str, Any]):
    def _hook(mod: nn.Module, inp: Any, _out: Any) -> torch.Tensor:
        conv1d = mod.__class__.__name__ == "Conv1D"
        w = mod.weight.T if conv1d else mod.weight
        bias = None if link["bypass"] else getattr(mod, "bias", None)
        return F.linear(inp[0], effective_weight(w, link), bias)

    return _hook


def pass_through(dim: int) -> nn.Linear:
    layer = nn.Linear(dim, dim)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(dim))
        layer.bias.zero_()
    return layer


def add_inserted(model: nn.Module, inserts: List[Dict[str, Any]]) -> nn.Module:
    """Gives a freshly built model the same added layers the session has."""
    ref = next(model.parameters())
    for ins in inserts:
        model.add_module(ins["name"], pass_through(ins["dim"]).to(ref.device, ref.dtype).eval())
    return model


def order_layers(names: List[str], inserts: List[Dict[str, Any]]) -> List[str]:
    """Added modules are registered last; list each just before the layer it feeds."""
    for ins in inserts:
        if ins["name"] in names and ins["before"] in names:
            names.remove(ins["name"])
            names.insert(names.index(ins["before"]), ins["name"])
    return names


def _resized(layer: nn.Linear, n_in: int, n_out: int) -> nn.Linear:
    """A bigger copy of a layer; every new weight and bias is zero."""
    new = nn.Linear(n_in, n_out, bias=layer.bias is not None).to(layer.weight.device, layer.weight.dtype)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[: layer.out_features, : layer.in_features] = layer.weight
        if layer.bias is not None:
            new.bias.zero_()
            new.bias[: layer.out_features] = layer.bias
    return new.eval()


from app.engine import kinds


def widen(model: nn.Module, grow_out: List[str], grow_in: str, count: int) -> None:
    """Adds `count` neurons to the inside of an MLP (Linear, Conv1D, or quantized Linear).

    Incoming weights are small and random so training can use the neurons; outgoing weights
    are zero, so the output is unchanged.
    """
    from app.engine.runtime import get_canonical_weight, write_quantized_linear

    for name, outputs in [(n, True) for n in grow_out] + [(grow_in, False)]:
        parent, _, leaf = name.rpartition(".")
        holder = model.get_submodule(parent)
        old = holder._modules[leaf]
        if kinds.is_quantized_linear(old):
            w = get_canonical_weight(old).float()
            n_out, n_in = w.shape
            big = w.new_zeros((n_out + count, n_in) if outputs else (n_out, n_in + count))
            big[:n_out, :n_in] = w
            if outputs:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(n_out)
                    big[n_out:] = torch.randn(count, n_in, device=w.device, dtype=torch.float32) * 0.02
            write_quantized_linear(old, big)
            if outputs and getattr(old, "bias", None) is not None:
                b = old.bias.detach()
                old.bias = nn.Parameter(torch.cat([b, b.new_zeros(count)]))
            continue
        conv1d = old.__class__.__name__ == "Conv1D"
        w = old.weight.detach()
        w = w.T if conv1d else w  # (out, in) from here on
        n_out, n_in = w.shape
        big = w.new_zeros((n_out + count, n_in) if outputs else (n_out, n_in + count))
        big[:n_out, :n_in] = w
        if outputs:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(n_out)
                big[n_out:] = torch.randn(count, n_in).to(w) * 0.02
        old.weight = nn.Parameter(big.T.contiguous() if conv1d else big)
        if outputs and old.bias is not None:
            old.bias = nn.Parameter(torch.cat([old.bias.detach(), old.bias.new_zeros(count)]))
        if conv1d:
            old.nf = old.weight.shape[1]
        else:
            old.out_features, old.in_features = old.weight.shape


def grow_layers(model: nn.Module, layer: str, next_layer: str, count: int) -> None:
    """Adds `count` outputs to `layer` and matching inputs to `next_layer`. Either name may be None."""
    for name, is_source in ((layer, True), (next_layer, False)):
        if name is None:
            continue
        parent, _, leaf = name.rpartition(".")
        holder = model.get_submodule(parent) if parent else model
        old = holder._modules[leaf]
        if not isinstance(old, nn.Linear):
            raise ValueError(f"Neurons can only be added to Linear layers, and '{name}' is not one.")
        n_in, n_out = old.in_features, old.out_features
        holder._modules[leaf] = _resized(old, n_in if is_source else n_in + count, n_out + count if is_source else n_out)
