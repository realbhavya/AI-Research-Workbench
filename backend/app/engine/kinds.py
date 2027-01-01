"""What differs between layer types: where the neurons are, and how to silence one.

A "neuron" is an output feature of a Linear layer, a filter of a convolution, or a hidden
unit of an LSTM/GRU.
"""
from typing import Any, Optional

import torch
import torch.nn as nn

# ponytail: single-layer, one-way LSTM/GRU and ungrouped convolutions only; others stay hidden.


def layer_kind(mod: nn.Module) -> Optional[str]:
    if isinstance(mod, nn.Linear) or mod.__class__.__name__ == "Conv1D":
        return "linear"
    if isinstance(mod, (nn.Conv1d, nn.Conv2d)) and mod.groups == 1:
        return "conv"
    if isinstance(mod, (nn.LSTM, nn.GRU)) and mod.num_layers == 1 and not mod.bidirectional and not getattr(mod, "proj_size", 0):
        return "rnn"
    return None


def neuron_axis(mod: nn.Module, t: torch.Tensor) -> int:
    """Index of the dimension of this layer's output that runs over neurons."""
    return t.dim() - 1 - (len(mod.kernel_size) if layer_kind(mod) == "conv" else 0)


def per_neuron(mod: nn.Module, t: torch.Tensor) -> torch.Tensor:
    """One number per neuron: a filter's average over its map, a unit's value after the last step."""
    kind = layer_kind(mod)
    if kind == "conv":
        t = t.movedim(neuron_axis(mod, t), -1)
        return t.flatten(-1 - len(mod.kernel_size), -2).mean(dim=-2)
    if kind == "rnn":
        return t[:, -1] if mod.batch_first else t[-1]
    return t


def gates(mod: nn.Module) -> int:
    return 4 if isinstance(mod, nn.LSTM) else 3


def strength(mod: nn.Module) -> torch.Tensor:
    """(neurons, inputs): how strong each input -> neuron connection is."""
    if layer_kind(mod) == "conv":
        return mod.weight.detach().flatten(2).norm(dim=2)
    w = mod.weight_ih_l0.detach()
    return w.reshape(gates(mod), mod.hidden_size, mod.input_size).norm(dim=0)


def kernel(mod: nn.Module, out: int, in_: int) -> list:
    """The numbers behind one connection: a filter's kernel, or one weight per gate."""
    if layer_kind(mod) == "conv":
        k = mod.weight.detach()[out, in_].cpu()
        return (k if k.dim() == 2 else k[None]).tolist()
    w = mod.weight_ih_l0.detach().cpu()
    return [[w[g * mod.hidden_size + out, in_].item() for g in range(gates(mod))]]


def _unit_rows(mod: nn.Module, unit: int) -> list:
    return [g * mod.hidden_size + unit for g in range(gates(mod))]


def _unit_slices(mod: nn.Module, unit: int) -> list:
    """(parameter name, index) pairs that belong to one filter or hidden unit."""
    if layer_kind(mod) == "conv":
        return [("weight", unit)] + ([("bias", unit)] if mod.bias is not None else [])
    names = ["weight_ih_l0", "weight_hh_l0"] + (["bias_ih_l0", "bias_hh_l0"] if mod.bias else [])
    return [(name, _unit_rows(mod, unit)) for name in names]


def zero_unit(mod: nn.Module, unit: int) -> None:
    for name, index in _unit_slices(mod, unit):
        getattr(mod, name).data[index] = 0.0


def restore_unit(mod: nn.Module, base: nn.Module, unit: int) -> None:
    for name, index in _unit_slices(mod, unit):
        target = getattr(mod, name)
        target.data[index] = getattr(base, name).data[index].to(target.device, target.dtype)


def run_without_units(mod: nn.Module, inp: Any, mask: torch.Tensor) -> torch.Tensor:
    """Re-runs an LSTM/GRU so muted units also stop feeding the other units at later steps."""
    hh = mod.weight_hh_l0
    saved = hh.detach().clone()
    hh.data.mul_(mask.to(hh.device, hh.dtype))
    try:
        return mod.forward(*inp)[0]  # forward(), not mod(): the hooks must not run again
    finally:
        hh.data.copy_(saved)


def is_quantized_linear(mod: nn.Module) -> bool:
    return mod.__class__.__name__ in ("Linear4bit", "Linear8bitLt") or hasattr(getattr(mod, "weight", None), "quant_state")


def is_plain(mod: nn.Module) -> bool:
    """Linear-style layer: the only kind that can be resized, rewired or edited weight by weight."""
    return layer_kind(mod) == "linear" and not is_quantized_linear(mod)


def weight_change(a: nn.Module, b: nn.Module) -> tuple:
    """(L2, largest) difference over every weight and bias of two same-shaped layers."""
    diffs = [p.detach().cpu().float() - q.detach().cpu().float() for p, q in zip(a.parameters(), b.parameters())]
    return (sum(float(d.norm()) ** 2 for d in diffs) ** 0.5, max(float(d.abs().max()) for d in diffs))
