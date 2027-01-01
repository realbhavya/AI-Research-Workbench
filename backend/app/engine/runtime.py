import copy
import gc
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.engine import kinds
from app.engine import facts, llm, teach
from app.engine.links import DEFAULT_LINK, add_inserted, grow_layers, link_hook, order_layers, pass_through, widen
from app.engine.store import WorkspaceStore, validate_name
from app.models.toy import TOY_KEYS, build_toy_model


def is_conv1d(mod: nn.Module) -> bool:
    return mod.__class__.__name__ == "Conv1D"


def is_inspectable_layer(mod: nn.Module) -> bool:
    return kinds.layer_kind(mod) is not None


def get_model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def get_input_device(model: nn.Module) -> torch.device:
    """Device of the model's input embeddings (safe under multi-device offloading)."""
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embed is not None and hasattr(embed, "weight"):
        return embed.weight.device
    return get_model_device(model)


def get_layer_dims(mod: nn.Module) -> Tuple[int, int]:
    """Returns (in_features, out_features)."""
    if isinstance(mod, nn.Linear):
        return int(mod.in_features), int(mod.out_features)
    if is_conv1d(mod):
        return int(mod.weight.shape[0]), int(mod.weight.shape[1])
    if kinds.layer_kind(mod) == "conv":
        return int(mod.in_channels), int(mod.out_channels)
    if kinds.layer_kind(mod) == "rnn":
        return int(mod.input_size), int(mod.hidden_size)
    raise TypeError(f"Unsupported module type: {type(mod)}")


def get_canonical_weight(mod: nn.Module) -> torch.Tensor:
    """Always returns shape (out_features, in_features)."""
    if kinds.is_quantized_linear(mod):
        if hasattr(mod.weight, "quant_state"):
            import bitsandbytes.functional as bnb_F

            return bnb_F.dequantize_4bit(mod.weight.data, mod.weight.quant_state).detach()
        state = getattr(mod, "state", None)
        cb = getattr(state, "CB", None) if state is not None else None
        scb = getattr(state, "SCB", None) if state is not None else None
        if cb is not None and scb is not None:
            return cb.detach().float() * scb.detach().to(cb.device, torch.float32).unsqueeze(1) / 127.0
        scb = getattr(mod.weight, "SCB", None)
        if scb is not None and mod.weight.dtype == torch.int8:
            return mod.weight.detach().float() * scb.detach().to(mod.weight.device, torch.float32).unsqueeze(1) / 127.0
        return mod.weight.detach().float()
    if isinstance(mod, nn.Linear):
        return mod.weight.detach()
    if is_conv1d(mod):
        return mod.weight.detach().T
    if kinds.layer_kind(mod) in ("conv", "rnn"):
        return kinds.strength(mod)  # one number per connection; read-only
    raise TypeError(f"Unsupported module type: {type(mod)}")


def write_quantized_linear(mod: nn.Module, w_canon_fp32: torch.Tensor) -> None:
    """Re-packs an FP32 canonical (out, in) weight matrix into a Linear4bit or Linear8bitLt module."""
    import bitsandbytes as bnb

    w = mod.weight
    dev = w.device
    if hasattr(w, "quant_state") and w.quant_state is not None:  # Linear4bit
        qs = w.quant_state
        orig_dt = qs.dtype if getattr(qs, "dtype", None) is not None else torch.bfloat16
        mod.weight = bnb.nn.Params4bit(
            w_canon_fp32.to(orig_dt).cpu(),
            requires_grad=False,
            compress_statistics=bool(getattr(qs, "nested", True)),
            quant_type=getattr(qs, "quant_type", "nf4"),
        ).to(dev)
    else:  # Linear8bitLt
        has_fp16 = bool(getattr(w, "has_fp16_weights", False))
        # Reset cached CB/SCB before assigning the new Int8Params so .to(dev) populates fresh scales.
        if hasattr(mod, "init_8bit_state"):
            mod.init_8bit_state()
        mod.weight = bnb.nn.Int8Params(
            w_canon_fp32.to(torch.float16).cpu(),
            requires_grad=False,
            has_fp16_weights=has_fp16,
        ).to(dev)
        if hasattr(mod, "state"):
            mod.state.CB = None
            mod.state.SCB = None
    mod.out_features, mod.in_features = int(w_canon_fp32.shape[0]), int(w_canon_fp32.shape[1])


def _quantize_linear_layers_inplace(model: nn.Module, quantization: str, device: str) -> None:
    """Quantizes nn.Linear layers (except embeddings/lm_head) on CPU and moves them to CUDA."""
    import bitsandbytes as bnb

    if quantization not in ("int4", "int8"):
        raise ValueError(f"Unsupported quantization '{quantization}'.")
    compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    emb_w = getattr(emb, "weight", None)
    skip_ids = set()
    if emb_w is not None:
        skip_ids.add(id(emb_w))
    for name, mod in list(model.named_modules()):
        if not name or not isinstance(mod, nn.Linear) or kinds.is_quantized_linear(mod):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "lm_head" or id(mod.weight) in skip_ids:
            continue
        has_bias = mod.bias is not None
        if quantization == "int4":
            qmod: nn.Module = bnb.nn.Linear4bit(
                mod.in_features, mod.out_features, bias=has_bias,
                compute_dtype=compute_dt, compress_statistics=True, quant_type="nf4",
            )
            qmod.weight = bnb.nn.Params4bit(
                mod.weight.data.to(compute_dt).cpu(),
                requires_grad=False, compress_statistics=True, quant_type="nf4",
            )
        else:
            qmod = bnb.nn.Linear8bitLt(
                mod.in_features, mod.out_features, bias=has_bias, has_fp16_weights=False,
            )
            qmod.weight = bnb.nn.Int8Params(
                mod.weight.data.to(torch.float16).cpu(),
                requires_grad=False, has_fp16_weights=False,
            )
        if has_bias:
            qmod.bias = nn.Parameter(mod.bias.data.to(compute_dt).cpu(), requires_grad=False)
        qmod = qmod.to(device)
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, qmod)
        del mod
    # Move remaining non-quantized params/buffers (embeddings, norms, lm_head) to target device.
    for p_name, p in list(model.named_parameters(recurse=True, remove_duplicate=False)):
        if p.device.type != "cuda" and not hasattr(p, "quant_state") and p.dtype != torch.int8:
            mod_name, _, attr = p_name.rpartition(".")
            owner = model.get_submodule(mod_name) if mod_name else model
            owner._parameters[attr] = nn.Parameter(p.data.to(device=device, dtype=compute_dt if p.is_floating_point() else p.dtype), requires_grad=False)
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()
    for b_name, b in list(model.named_buffers(recurse=True)):
        if b.device.type != "cuda":
            mod_name, _, attr = b_name.rpartition(".")
            owner = model.get_submodule(mod_name) if mod_name else model
            owner._buffers[attr] = b.to(device=device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_canonical_weight_value(
    mod: nn.Module, out_idx: int, in_idx: int, value: float
) -> None:
    if kinds.is_quantized_linear(mod):
        w = get_canonical_weight(mod).float()
        w[out_idx, in_idx] = value
        write_quantized_linear(mod, w)
        return
    if isinstance(mod, nn.Linear):
        mod.weight.data[out_idx, in_idx] = value
    elif is_conv1d(mod):
        mod.weight.data[in_idx, out_idx] = value
    else:
        raise TypeError(f"Unsupported module type: {type(mod)}")


def zero_output_neuron(mod: nn.Module, out_idx: int) -> None:
    if not kinds.is_plain(mod):
        kinds.zero_unit(mod, out_idx)
        return
    if isinstance(mod, nn.Linear):
        mod.weight.data[out_idx, :] = 0.0
    elif is_conv1d(mod):
        mod.weight.data[:, out_idx] = 0.0
    if getattr(mod, "bias", None) is not None:
        mod.bias.data[out_idx] = 0.0


def restore_output_neuron_from(
    target_mod: nn.Module,
    base_mod: nn.Module,
    cur_out: int,
    orig_out: int,
    orig_in_map: List[int],
) -> None:
    if not kinds.is_plain(target_mod):
        kinds.restore_unit(target_mod, base_mod, cur_out)  # these are never resized
        return
    base_w = get_canonical_weight(base_mod)
    row = torch.tensor([float(base_w[orig_out, i]) if i >= 0 else 0.0 for i in orig_in_map])
    row = row.to(target_mod.weight.device, target_mod.weight.dtype)
    if isinstance(target_mod, nn.Linear):
        target_mod.weight.data[cur_out, :] = row
    elif is_conv1d(target_mod):
        target_mod.weight.data[:, cur_out] = row
    if (
        getattr(target_mod, "bias", None) is not None
        and getattr(base_mod, "bias", None) is not None
    ):
        target_mod.bias.data[cur_out] = base_mod.bias.data[orig_out].to(
            target_mod.bias.device, target_mod.bias.dtype
        )


PRECISION_BITS = {"FP32": 32, "BF16": 16, "INT8": 8, "INT4": 4}


def quantize_weight_sim(w: torch.Tensor, precision: str) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Reversible simulated per-row quantization returning (fake_quant_fp32_weight, metrics)."""
    prec = precision.upper()
    if prec not in PRECISION_BITS:
        raise ValueError(f"Unsupported precision '{precision}'. Choose FP32, BF16, INT8, or INT4.")
    w_f = w.detach().cpu().float()
    numel = w_f.numel()
    fp32_bytes = numel * 4
    bits = PRECISION_BITS[prec]
    q_bytes = max(1, (numel * bits + 7) // 8)

    if prec == "FP32":
        return w_f.clone(), {
            "precision": "FP32",
            "bits": 32,
            "weight_mse": 0.0,
            "max_abs_err": 0.0,
            "snr_db": None,
            "compression_ratio": 1.0,
            "est_bytes_saved": 0,
        }

    if prec == "BF16":
        q = w_f.to(torch.bfloat16).to(torch.float32)
    else:
        qmax = 127.0 if prec == "INT8" else 7.0
        max_abs = w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / qmax
        q = torch.round(w_f / scale).clamp(-qmax, qmax) * scale

    err = q - w_f
    mse = float((err ** 2).mean().item())
    max_err = float(err.abs().max().item())
    sig_pow = float((w_f ** 2).mean().item())
    snr = float(10.0 * np.log10(max(sig_pow, 1e-12) / max(mse, 1e-12))) if mse > 0 else 99.0
    return q, {
        "precision": prec,
        "bits": bits,
        "weight_mse": round(mse, 8),
        "max_abs_err": round(max_err, 6),
        "snr_db": round(snr, 2),
        "compression_ratio": round(fp32_bytes / float(q_bytes), 2),
        "est_bytes_saved": int(max(0, fp32_bytes - q_bytes)),
    }


def _set_canonical_weight_tensor(mod: nn.Module, w_canon: torch.Tensor) -> None:
    if kinds.is_quantized_linear(mod):
        write_quantized_linear(mod, w_canon.float())
    elif isinstance(mod, nn.Linear):
        mod.weight.data.copy_(w_canon.to(device=mod.weight.device, dtype=mod.weight.dtype))
    elif is_conv1d(mod):
        mod.weight.data.copy_(w_canon.T.to(device=mod.weight.device, dtype=mod.weight.dtype))
    else:
        raise TypeError(f"Unsupported module type: {type(mod)}")


def parse_indices(indices: List[int], selector: Optional[str]) -> List[int]:
    """Combines explicit index list with optional range syntax (e.g. '0, 2, 4-6')."""
    combined = set(indices)
    if selector:
        for token in re.split(r"[,\s]+", selector.strip()):
            if not token:
                continue
            if "-" in token:
                parts = token.split("-", 1)
                if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                    raise ValueError(f"Invalid range token '{token}' in selector.")
                start, end = int(parts[0]), int(parts[1])
                if start > end:
                    raise ValueError(f"Range start > end in '{token}'.")
                combined.update(range(start, end + 1))
            elif token.isdigit():
                combined.add(int(token))
            else:
                raise ValueError(f"Invalid selector token '{token}'.")
    return sorted(combined)


def get_module(root: nn.Module, name: str) -> nn.Module:
    cur = root
    for part in name.split("."):
        cur = getattr(cur, part)
    return cur


def set_module(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    parent._modules[parts[-1]] = new_mod


def _make_conv1d(nf: int, nx: int, device: torch.device, dtype: torch.dtype) -> nn.Module:
    from transformers.pytorch_utils import Conv1D

    mod = Conv1D(nf, nx)
    return mod.to(device=device, dtype=dtype)


def _apply_physical_slice_pair(
    model: nn.Module, layer: str, next_layer: str, keep: List[int]
) -> None:
    mod = get_module(model, layer)
    nmod = get_module(model, next_layer)
    in_d, out_d = get_layer_dims(mod)
    n_in_d, n_out_d = get_layer_dims(nmod)
    if out_d != n_in_d:
        raise ValueError(
            f"Layer '{layer}' out_features ({out_d}) != '{next_layer}' in_features ({n_in_d})."
        )
    if not keep:
        raise ValueError("Cannot physically slice all neurons; keep at least 1.")
    keep_t = torch.tensor(keep, dtype=torch.long, device=mod.weight.device)
    has_bias = getattr(mod, "bias", None) is not None
    dev, dt = mod.weight.device, mod.weight.dtype

    if isinstance(mod, nn.Linear):
        new_mod: nn.Module = nn.Linear(in_d, len(keep), bias=has_bias).to(dev, dt)
        new_mod.weight.data.copy_(mod.weight.data[keep_t, :])
        if has_bias:
            new_mod.bias.data.copy_(mod.bias.data[keep_t])
    elif is_conv1d(mod):
        new_mod = _make_conv1d(len(keep), in_d, dev, dt)
        new_mod.weight.data.copy_(mod.weight.data[:, keep_t])
        if has_bias:
            new_mod.bias.data.copy_(mod.bias.data[keep_t])
    else:
        raise TypeError(f"Unsupported layer type: {type(mod)}")
    set_module(model, layer, new_mod)

    n_has_bias = getattr(nmod, "bias", None) is not None
    ndev, ndt = nmod.weight.device, nmod.weight.dtype
    nkeep_t = torch.tensor(keep, dtype=torch.long, device=ndev)
    if isinstance(nmod, nn.Linear):
        new_nmod: nn.Module = nn.Linear(len(keep), n_out_d, bias=n_has_bias).to(ndev, ndt)
        new_nmod.weight.data.copy_(nmod.weight.data[:, nkeep_t])
        if n_has_bias:
            new_nmod.bias.data.copy_(nmod.bias.data)
    elif is_conv1d(nmod):
        new_nmod = _make_conv1d(n_out_d, len(keep), ndev, ndt)
        new_nmod.weight.data.copy_(nmod.weight.data[nkeep_t, :])
        if n_has_bias:
            new_nmod.bias.data.copy_(nmod.bias.data)
    else:
        raise TypeError(f"Unsupported downstream layer type: {type(nmod)}")
    set_module(model, next_layer, new_nmod)


def _try_part(part: nn.Module, width: int) -> Optional[str]:
    """Runs a part written by the user before it goes into the model. Returns a warning if a
    word's output depends on words that come after it."""
    ref = next(part.parameters(), torch.zeros(1))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        for length in (1, 6):
            x = torch.randn(1, length, width).to(ref.device, ref.dtype)
            try:
                out = part(x)
            except Exception as exc:
                raise ValueError(f"Your part failed on a test input: {type(exc).__name__}: {exc}")
            if not isinstance(out, torch.Tensor) or out.shape != x.shape:
                got = list(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
                raise ValueError(f"forward must return the same shape it gets, {list(x.shape)}; it returned {got}.")
            if not torch.isfinite(out).all():
                raise ValueError("Your part produced NaN or infinite values.")
        later = x.clone()
        later[:, -1] += 1.0
        if not torch.allclose(part(later)[:, :-1], out[:, :-1], atol=1e-5):
            return "It lets a word see words that come after it, which a language model normally never does."
    return None


def _apply_shape_op(model: nn.Module, op: Dict[str, Any]) -> None:
    if op.get("op") == "widen":
        widen(model, op["grow_out"], op["grow_in"], op["count"])
    elif op.get("op") == "layout":
        llm.set_layout(model, op["order"])
    elif op.get("op") == "resize":
        llm.resize(model, op)
    elif op.get("op") == "grow":
        grow_layers(model, op["layer"], op["next_layer"], op["count"])
    else:
        _apply_physical_slice_pair(model, op["layer"], op["next_layer"], op["keep"])


# shape ops that change which layers exist, not just their neuron counts
STRUCTURAL_OPS = ("layout", "resize")


def _auto_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ModelSession:
    def __init__(
        self,
        model_id: str,
        model_key: str,
        source_type: str,
        device: str,
        store: WorkspaceStore,
        checkpoint_path: Optional[str] = None,
        local_files_only: bool = False,
        gguf_file: Optional[str] = None,
        quantization: str = "auto",
        device_map: str = "single",
        subfolder: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> None:
        validate_name(model_id, "model_id")
        self.model_id = model_id
        self.model_key = model_key
        self.source_type = source_type
        self.device = device
        self.store = store
        self.checkpoint_path = checkpoint_path
        self.local_files_only = local_files_only
        self.gguf_file = gguf_file
        self.quantization = quantization
        self.device_map = device_map
        self.subfolder = subfolder
        self.trust_remote_code = trust_remote_code

        self.tokenizer: Any = None
        self.links: Dict[str, Dict[str, Any]] = {}      # layer -> how its incoming arrow is applied
        self.inserts: List[Dict[str, Any]] = []         # layers added on an arrow
        self.blocks: Dict[str, Dict[str, Any]] = {}     # Transformer heads and blocks, see llm.py
        self.additions: List[Dict[str, Any]] = []       # parts added to a Transformer, see llm.py
        self._words: List[str] = []                     # words added to the vocabulary
        self._reference: Optional[Tuple[List[Dict[str, Any]], nn.Module]] = None
        self.slices: List[Dict[str, Any]] = []          # shape changes, replayed in order
        self.parts: Dict[str, nn.Module] = {}           # their modules, by id
        self.teacher: Any = None                        # optimiser of the current training run
        self.teacher_checks: List[Any] = []             # what the check sentences gave before that run
        # Held-out sentences every measurement of an LLM uses; never trained on (see facts.CHECKS).
        self.check_prompts: List[str] = list(facts.CHECKS)
        self._last_used: float = time.monotonic()
        self._offloaded_to_cpu: bool = False
        loaded_model, self.meta = self._load_base_model()
        self.is_quantized = self.quantization in ("int4", "int8") or any(
            kinds.is_quantized_linear(m) for m in loaded_model.modules()
        )
        self.is_offloaded = bool(getattr(loaded_model, "hf_device_map", None))
        if self.is_quantized or self.is_offloaded:
            # Avoid duplicating multi-GB quantized/offloaded models in RAM or VRAM.
            self.active_model = loaded_model.eval()
            self.base_model = self.active_model
            self.device = str(get_input_device(self.active_model))
        else:
            self.base_model = loaded_model.to("cpu").eval()
            self.active_model = copy.deepcopy(self.base_model).to(self.device).eval()

        try:
            self._base_block_count = len(llm.find_blocks(self.active_model))
        except Exception:
            self._base_block_count = 0

        if self.quantization == "auto":
            self.quantization = self._resolved_precision().lower()

        self.layer_names: List[str] = self._discover_layers(self.base_model)
        self.paired_next: Dict[str, str] = self._infer_paired_layers()

        # Index maps allow physical slicing without breaking baseline comparisons or diffs
        self.orig_out_map: Dict[str, List[int]] = {}
        self.orig_in_map: Dict[str, List[int]] = {}
        self._reset_index_maps()

        self.soft_masks: Dict[str, torch.Tensor] = {}                 # layer -> (out_dim,)
        self.dormancy_meta: Dict[str, Dict[str, Any]] = {}
        self.edge_soft_mutes: Dict[str, Dict[str, float]] = {}        # layer -> {"o:i": orig_val}
        self.extra_connections: List[Dict[str, Any]] = []
        self.extra_conn_weights: Dict[str, torch.Tensor] = {}         # conn_id -> (dst_out, src_out)
        self.steering_vectors: Dict[str, Dict[str, Any]] = {}
        self.precision_map: Dict[str, str] = {}
        self._fp32_weight_backups: Dict[str, torch.Tensor] = {}
        self.arch_source: Optional[str] = None
        self.undo_stack: List[Dict[str, Any]] = []
        self.arch_history: List[Dict[str, Any]] = []  # layer -> {'vector': Tensor, 'alpha': float, 'label': str}

        self._hooks: List[Any] = []
        self._last_act_hist: Dict[str, Any] = {}
        self._eval_base_cache: Dict[str, Any] = {}
        self._last_ablation_scan: Optional[Dict[str, Any]] = None

        self.current_branch: str = "main"
        self.script_lines: List[str] = self._initial_script_lines()

        self._install_hooks()

        # Persist pristine baseline branch 'main' if missing so checkout always works
        existing = {b["name"] for b in self.store.list_branches(self.model_id)}
        if "main" not in existing:
            self.commit_branch("main", "Initial pristine baseline")

    def _reset_index_maps(self) -> None:
        self.orig_out_map = {}
        self.orig_in_map = {}
        for name in self.layer_names:
            in_d, out_d = get_layer_dims(self._reference_module(name))
            self.orig_in_map[name] = list(range(in_d))
            self.orig_out_map[name] = list(range(out_d))

    def _initial_script_lines(self) -> List[str]:
        extra = f", gguf_file={self.gguf_file!r}" if self.gguf_file else ""
        return [
            f"# Auto-generated surgery replay script for model '{self.model_id}' ({self.model_key})",
            f"# Source: {self.source_type} | Branch: main",
            "from app.engine.runtime import SessionRegistry",
            f"# session = registry.load(model_key={self.model_key!r}, source_type={self.source_type!r}, model_id={self.model_id!r}{extra})",
        ]

    def _load_base_model(self) -> Tuple[nn.Module, Dict[str, Any]]:
        if self.source_type == "builtin":
            if self.model_key in TOY_KEYS:
                return build_toy_model(self.model_key)
            if self.model_key == "gpt2":
                return self._load_hf_causal_lm("gpt2")
            raise ValueError(
                f"Unknown built-in model_key '{self.model_key}'. Choose {', '.join(TOY_KEYS)} or gpt2."
            )

        if self.source_type == "huggingface":
            return self._load_hf_causal_lm(self.model_key)

        if self.source_type == "safetensors_overlay":
            if not self.checkpoint_path:
                raise ValueError("checkpoint_path is required for source_type='safetensors_overlay'.")
            if self.model_key in TOY_KEYS:
                model, meta = build_toy_model(self.model_key)
            else:
                model, meta = self._load_hf_causal_lm(self.model_key)
            if self.checkpoint_path.endswith(".safetensors"):
                from safetensors.torch import load_file
                sd = load_file(self.checkpoint_path)
            else:
                sd = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=False)
            meta["overlay_path"] = self.checkpoint_path
            return model, meta

        raise ValueError(f"Unsupported source_type: '{self.source_type}'.")

    def _load_hf_causal_lm(self, repo_or_path: str) -> Tuple[nn.Module, Dict[str, Any]]:
        from pathlib import Path
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )

        resolved_repo = repo_or_path
        resolved_gguf = self.gguf_file
        p = Path(repo_or_path)
        if not resolved_gguf and p.suffix.lower() == ".gguf":
            if not p.is_file():
                raise ValueError(f"GGUF file not found: '{repo_or_path}'.")
            resolved_repo = str(p.parent)
            resolved_gguf = p.name

        tok_kwargs: Dict[str, Any] = {"local_files_only": self.local_files_only}
        model_kwargs: Dict[str, Any] = {
            "local_files_only": self.local_files_only,
            "attn_implementation": "eager",
            "use_kernels": False,
        }
        if self.subfolder:
            tok_kwargs["subfolder"] = self.subfolder
            model_kwargs["subfolder"] = self.subfolder
        if self.trust_remote_code:
            tok_kwargs["trust_remote_code"] = True
            model_kwargs["trust_remote_code"] = True

        if resolved_gguf:
            try:
                import accelerate  # noqa: F401
                import gguf  # noqa: F401
            except ImportError as exc:
                raise ValueError(
                    "Loading GGUF files requires the 'gguf' and 'accelerate' packages (pip install gguf accelerate)."
                ) from exc
            tok_kwargs["gguf_file"] = resolved_gguf
            model_kwargs["gguf_file"] = resolved_gguf

        if self.quantization in ("int4", "int8") and not resolved_gguf:
            if self.device != "cuda" or not torch.cuda.is_available():
                raise ValueError("4-bit/8-bit quantization requires CUDA.")
            from transformers import BitsAndBytesConfig

            compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            if self.quantization == "int4":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dt,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs["device_map"] = "auto" if self.device_map == "auto" else {"": 0}
        elif self.quantization in ("int4", "int8") and resolved_gguf:
            if self.device != "cuda" or not torch.cuda.is_available():
                raise ValueError("4-bit/8-bit quantization requires CUDA.")
            # Load GGUF on CPU first, then quantize Linear layers in-place before moving to CUDA.
            if torch.cuda.is_bf16_supported():
                model_kwargs["dtype"] = torch.bfloat16
        else:
            # Halve VRAM and CPU base_model RAM on BF16-capable CUDA GPUs (fits 1.5B-2B models on 6 GB VRAM).
            use_bf16 = (
                self.quantization == "bf16"
                or (self.quantization == "auto" and self.device == "cuda")
            )
            if use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                model_kwargs["dtype"] = torch.bfloat16
            if self.device_map == "auto" and not resolved_gguf:
                model_kwargs["device_map"] = "auto"

        if resolved_gguf:
            from app.engine.gguf_qwen35 import load_qwen35_gguf, peek_gguf_arch

            gguf_arch = peek_gguf_arch(resolved_repo, resolved_gguf, self.local_files_only)
            if gguf_arch == "qwen35":
                dt = model_kwargs.get("dtype", torch.float32)
                model, tok = load_qwen35_gguf(
                    resolved_repo, resolved_gguf, local_files_only=self.local_files_only, dtype=dt
                )
                want_q = self.quantization if self.quantization in ("int4", "int8") else None
                if want_q is None and self.quantization == "auto" and self.device == "cuda" and torch.cuda.is_available():
                    est_bytes = sum(p.numel() for p in model.parameters()) * (2 if dt == torch.bfloat16 else 4)
                    if est_bytes > 0.60 * torch.cuda.mem_get_info()[0]:
                        want_q = "int4"
                        self.quantization = "int4"
                if want_q in ("int4", "int8"):
                    _quantize_linear_layers_inplace(model, want_q, "cuda:0")
                self.tokenizer = self.base_tokenizer = tok
                meta: Dict[str, Any] = {
                    "task": "causal_lm",
                    "arch_family": "hf_qwen3_5",
                    "default_prompt": "The capital of France is",
                    "vocab_size": int(getattr(model.config, "vocab_size", 0)),
                    "quantization": self.quantization,
                    "device_map": self.device_map,
                    "gguf_file": resolved_gguf,
                }
                if self.subfolder:
                    meta["subfolder"] = self.subfolder
                return model, meta

        try:
            try:
                tok = AutoTokenizer.from_pretrained(resolved_repo, **tok_kwargs)
            except Exception:
                if resolved_gguf:
                    raise
                tok = AutoProcessor.from_pretrained(resolved_repo, **tok_kwargs).tokenizer
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            try:
                model = AutoModelForCausalLM.from_pretrained(resolved_repo, **model_kwargs)
            except ValueError as causal_exc:
                msg_c = str(causal_exc)
                if resolved_gguf or (
                    "Unrecognized configuration class" not in msg_c
                    and "AutoModelForCausalLM" not in msg_c
                ):
                    raise
                model = AutoModelForImageTextToText.from_pretrained(resolved_repo, **model_kwargs)
        except Exception as exc:
            msg = str(exc)
            if "weights_only" in msg:
                # torch's own message suggests turning the safety check off; don't pass that on
                raise ValueError(
                    f"'{resolved_repo}' only has old-style pickle weights, which can run code when opened. "
                    "Pick a model that ships .safetensors files."
                ) from exc
            if resolved_gguf:
                raise ValueError(
                    f"Could not load GGUF '{resolved_gguf}' from '{resolved_repo}': {msg}. "
                    "Supported GGUF architectures include llama, qwen2, qwen3, qwen35, gemma2, gemma3, mistral, phi3, gpt2, falcon, starcoder2, and stablelm."
                ) from exc
            raise
        if resolved_gguf and self.device == "cuda" and torch.cuda.is_available():
            want_q = self.quantization if self.quantization in ("int4", "int8") else None
            if want_q is None and self.quantization == "auto":
                est_bytes = sum(p.numel() for p in model.parameters()) * 2
                if est_bytes > 0.60 * torch.cuda.mem_get_info()[0]:
                    want_q = "int4"
                    self.quantization = "int4"
            if want_q in ("int4", "int8"):
                _quantize_linear_layers_inplace(model, want_q, "cuda:0")
        self.tokenizer = self.base_tokenizer = tok
        text_cfg = getattr(model.config, "text_config", None) or model.config
        arch = getattr(text_cfg, "model_type", None) or getattr(model.config, "model_type", "causal_lm")
        meta: Dict[str, Any] = {
            "task": "causal_lm",
            "arch_family": f"hf_{arch}",
            "default_prompt": "The capital of France is",
            "vocab_size": int(getattr(text_cfg, "vocab_size", 0)),
            "quantization": self.quantization,
            "device_map": self.device_map,
        }
        if resolved_gguf:
            meta["gguf_file"] = resolved_gguf
        if self.subfolder:
            meta["subfolder"] = self.subfolder
        return model, meta

    def _resolved_precision(self, mod: Optional[nn.Module] = None) -> str:
        target = mod if mod is not None else self.active_model
        if mod is not None and kinds.is_quantized_linear(mod):
            return "INT4" if getattr(mod.weight, "quant_state", None) is not None else "INT8"
        if mod is None and self.quantization in ("int4", "int8"):
            return self.quantization.upper()
        for p in target.parameters():
            if p.is_floating_point():
                if p.dtype == torch.bfloat16:
                    return "BF16"
                if p.dtype == torch.float16:
                    return "FP16"
                return "FP32"
        return "FP32"

    def capabilities(self) -> Dict[str, bool]:
        is_lm = self.meta.get("task") == "causal_lm"
        has_blocks = False
        has_heads = False
        if is_lm:
            try:
                blks = llm.find_blocks(self.active_model)
                has_blocks = len(blks) > 0
                has_heads = any(b.proj is not None and b.heads > 0 for b in blks)
            except Exception:
                pass
        return {
            "infer": True,
            "blocks": has_blocks,
            "head_surgery": has_heads,
            "weight_edit": True,
            "fact_edit": is_lm and has_blocks and not self.is_offloaded,
            "lora_teach": is_lm and has_blocks,
            "find_input": is_lm and hasattr(self.active_model, "get_input_embeddings") and self.active_model.get_input_embeddings() is not None,
            "tracer": True,
            "code_editor": not is_lm and not self.is_quantized,
        }

    def _require_writable(self, action: str) -> None:
        if self.is_quantized:
            raise ValueError(
                f"{action} is not available on 4-bit/8-bit quantized models; reload in BF16/FP32. "
                "Blocks, head scaling, steering, LoRA teaching, Tracer, and Find Input still work."
            )

    def _discover_layers(self, model: nn.Module) -> List[str]:
        names = [
            name
            for name, mod in model.named_modules()
            if name and is_inspectable_layer(mod)
        ]
        return order_layers(names, self.inserts)

    def _reference_module(self, name: str) -> nn.Module:
        """The untouched version of a layer; an added layer started as a pass-through."""
        for ins in self.inserts:
            if ins["name"] == name:
                return pass_through(ins["dim"])
        return get_module(self.reference_model(), name)

    def reference_model(self) -> nn.Module:
        """The untouched weights in the current block layout; new parts and comparisons start here."""
        ops = [op for op in self.slices if op.get("op") in STRUCTURAL_OPS]
        if not ops:
            return self.base_model
        if self._reference is None or self._reference[0] != ops:
            model = copy.deepcopy(self.base_model).to("cpu").eval()
            for op in ops:
                _apply_shape_op(model, op)
            self._reference = (copy.deepcopy(ops), model)
        return self._reference[1]

    def _infer_paired_layers_for(self, model: nn.Module) -> Dict[str, str]:
        pairs: Dict[str, str] = {}
        names = self._discover_layers(model)
        names_set = set(names)
        for i, name in enumerate(names):
            if name.endswith('.c_fc'):
                cand = name[:-5] + '.c_proj'
                if cand in names_set:
                    pairs[name] = cand
                    continue
            if name.endswith('.gate_proj') or name.endswith('.up_proj'):
                prefix = name.rsplit('.', 1)[0]
                cand = f'{prefix}.down_proj'
                if cand in names_set:
                    pairs[name] = cand
                    continue
            if i + 1 < len(names):
                nxt = names[i + 1]
                _, out_d = get_layer_dims(get_module(model, name))
                n_in_d, _ = get_layer_dims(get_module(model, nxt))
                if out_d == n_in_d:
                    pairs[name] = nxt
        return {a: b for a, b in pairs.items() if self._plain(model, a) and self._plain(model, b)}

    def _plain(self, model: nn.Module, name: str) -> bool:
        return kinds.is_plain(get_module(model, name))

    def _require_linear(self, layer: str, action: str, allow_quantized: bool = False) -> None:
        if layer in self.layer_names:
            mod = get_module(self.active_model, layer)
            if not (kinds.is_plain(mod) or (allow_quantized and kinds.is_quantized_linear(mod))):
                kind = mod.__class__.__name__
                raise ValueError(f"{action} only works on Linear layers; '{layer}' is a {kind}.")

    def _infer_paired_layers(self) -> Dict[str, str]:
        """Infers valid downstream layers for paired physical_slice operations."""
        pairs: Dict[str, str] = {}
        names_set = set(self.layer_names)
        for i, name in enumerate(self.layer_names):
            # Transformer conventions first
            if name.endswith(".c_fc"):
                cand = name[:-5] + ".c_proj"
                if cand in names_set:
                    pairs[name] = cand
                    continue
            if name.endswith(".gate_proj") or name.endswith(".up_proj"):
                prefix = name.rsplit(".", 1)[0]
                cand = f"{prefix}.down_proj"
                if cand in names_set:
                    pairs[name] = cand
                    continue
            if i + 1 < len(self.layer_names):
                nxt = self.layer_names[i + 1]
                _, out_d = get_layer_dims(get_module(self.base_model, name))
                n_in_d, _ = get_layer_dims(get_module(self.base_model, nxt))
                if out_d == n_in_d:
                    pairs[name] = nxt
        return {a: b for a, b in pairs.items() if self._plain(self.base_model, a) and self._plain(self.base_model, b)}

    def _sync_tokenizer(self) -> None:
        """New words belong to the current shape, so undo and branches bring the right ones."""
        words = [w for op in self.slices if op.get("op") == "resize" for w in op.get("words", [])]
        if words == self._words:
            return
        self.tokenizer = self.base_tokenizer
        if words:
            self.tokenizer = copy.deepcopy(self.base_tokenizer)
            self.tokenizer.add_tokens(words)
        self._words = words

    # -------------------- Hooks: Soft Masks + Skip Connections --------------------

    def _clear_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _install_hooks(self) -> None:
        self._clear_hooks()
        self._sync_tokenizer()
        skip_buf: Dict[str, torch.Tensor] = {}

        src_conns: Dict[str, List[Dict[str, Any]]] = {}
        dst_conns: Dict[str, List[Dict[str, Any]]] = {}
        for conn in self.extra_connections:
            src_conns.setdefault(conn["source_layer"], []).append(conn)
            dst_conns.setdefault(conn["target_layer"], []).append(conn)

        self._install_grown_hooks()

        # Arrow controls run first, so skips, steering and mutes apply to their result.
        for name, link in self.links.items():
            if name in self.layer_names:
                self._hooks.append(get_module(self.active_model, name).register_forward_hook(link_hook(link)))

        for ins in self.inserts:
            def _feed(_m: nn.Module, inp: Any, _name: str = ins["name"]) -> Any:
                return (self.active_model.get_submodule(_name)(inp[0]),) + inp[1:]

            self._hooks.append(get_module(self.active_model, ins["before"]).register_forward_pre_hook(_feed))

        part_dtype = (
            torch.bfloat16
            if self.is_quantized and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.is_quantized else next(self.active_model.parameters()).dtype)
        )
        for spec in self.additions:
            if spec["id"] not in self.parts:
                dev = self.device
                if self.is_offloaded and spec.get("type") != "lora":
                    try:
                        blk = llm.find_blocks(self.active_model)[spec["block"]]
                        dev = next(blk.module.parameters()).device
                    except Exception:
                        pass
                self.parts[spec["id"]] = llm.build(self.reference_model(), spec).to(dev, dtype=part_dtype)
        self._hooks.extend(llm.install(self.active_model, self.blocks, self.additions, self.parts))
        if getattr(self.active_model, "generation_config", None) is not None:
            # added parts don't keep a text cache, so generate the slow, exact way while any exist
            self.active_model.generation_config.use_cache = not self.additions

        for name in self.layer_names:
            mask = self.soft_masks.get(name)
            steer = self.steering_vectors.get(name)
            s_list = src_conns.get(name, [])
            d_list = dst_conns.get(name, [])
            if mask is None and steer is None and not s_list and not d_list:
                continue

            mod = get_module(self.active_model, name)

            def _make_hook(
                _layer: str,
                _mask_cpu: Optional[torch.Tensor],
                _steer: Optional[Dict[str, Any]],
                _s_list: List[Dict[str, Any]],
                _d_list: List[Dict[str, Any]],
            ):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    is_tuple = isinstance(out, tuple)
                    t = out[0] if is_tuple else out
                    if _mask_cpu is not None and kinds.layer_kind(_mod) == "rnn":
                        t = kinds.run_without_units(_mod, _inp, _mask_cpu)
                    axis = kinds.neuron_axis(_mod, t)
                    t = t.movedim(axis, -1)

                    # 1. Apply incoming skip connections into target layer output
                    for conn in _d_list:
                        cid = conn["id"]
                        if cid not in skip_buf:
                            continue
                        src_t = skip_buf[cid]
                        if src_t.shape[:-1] != t.shape[:-1]:
                            continue
                        src_t = src_t.to(device=t.device, dtype=t.dtype)
                        if conn["mode"] == "direct":
                            if src_t.shape[-1] == t.shape[-1]:
                                t = t + float(conn["alpha"]) * src_t
                        elif conn["mode"] == "projected":
                            w = self.extra_conn_weights.get(cid)
                            if w is not None and w.shape == (t.shape[-1], src_t.shape[-1]):
                                t = t + float(conn["alpha"]) * F.linear(src_t, w.to(device=t.device, dtype=t.dtype))

                    # 2. Apply reversible concept steering or directional ablation (hook)
                    if _steer is not None:
                        vec = _steer["vector"]
                        if vec.shape[0] == t.shape[-1]:
                            v = vec.to(device=t.device, dtype=t.dtype)
                            if _steer.get("mode") == "ablate":
                                proj = (t * v).sum(dim=-1, keepdim=True)
                                t = t - float(_steer["alpha"]) * proj * v
                            else:
                                t = t + float(_steer["alpha"]) * v

                    # 3. Apply neuron-level soft mask
                    if _mask_cpu is not None and _mask_cpu.shape[0] == t.shape[-1]:
                        m = _mask_cpu.to(device=t.device, dtype=t.dtype)
                        t = t * m

                    # 3. Publish masked output for downstream skip connections
                    for conn in _s_list:
                        skip_buf[conn["id"]] = t
                    t = t.movedim(-1, axis)

                    if is_tuple:
                        return (t,) + out[1:]
                    return t

                return _hook

            self._hooks.append(mod.register_forward_hook(_make_hook(name, mask, steer, s_list, d_list)))

        # Block-level (residual stream) steering / ablation hooks for targets outside self.layer_names.
        layer_set = set(self.layer_names)
        for name, steer in self.steering_vectors.items():
            if name in layer_set:
                continue
            try:
                mod = self.active_model.get_submodule(name)
            except AttributeError:
                continue

            def _make_block_steer_hook(_steer: Dict[str, Any]):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    is_tuple = isinstance(out, tuple)
                    t = out[0] if is_tuple else out
                    if not isinstance(t, torch.Tensor):
                        return out
                    vec = _steer["vector"]
                    if vec.shape[0] == t.shape[-1]:
                        v = vec.to(device=t.device, dtype=t.dtype)
                        if _steer.get("mode") == "ablate":
                            proj = (t * v).sum(dim=-1, keepdim=True)
                            t = t - float(_steer["alpha"]) * proj * v
                        else:
                            t = t + float(_steer["alpha"]) * v
                    return (t,) + out[1:] if is_tuple else t

                return _hook

            self._hooks.append(mod.register_forward_hook(_make_block_steer_hook(steer)))

    # -------------------- Direct Parameter, Edge & Skip Surgery --------------------

    def edit_parameter(
        self, layer: str, param: str, index: List[int], value: float
    ) -> Dict[str, Any]:
        if layer not in self.layer_names:
            raise KeyError(f"Layer '{layer}' not found.")
        self._require_linear(layer, "Editing a single weight", allow_quantized=True)
        mod = get_module(self.active_model, layer)
        in_d, out_d = get_layer_dims(mod)
        q_note = (
            "Quantized layer was dequantized, edited, and re-quantized (in-place; slight rounding error possible)."
            if kinds.is_quantized_linear(mod) else None
        )

        if param == "weight":
            if len(index) != 2:
                raise ValueError("Weight edit requires index=[out_idx, in_idx].")
            o, i = int(index[0]), int(index[1])
            if not (0 <= o < out_d and 0 <= i < in_d):
                raise IndexError(f"Weight index [{o}, {i}] out of bounds for shape ({out_d}, {in_d}).")
            old_val = float(get_canonical_weight(mod)[o, i].item())
            set_canonical_weight_value(mod, o, i, float(value))
            if layer in self._fp32_weight_backups:
                self._fp32_weight_backups[layer][o, i] = float(value)
            self.edge_soft_mutes.get(layer, {}).pop(f"{o}:{i}", None)
            self.script_lines.append(
                f"session.edit_parameter({layer!r}, 'weight', [{o}, {i}], {float(value)!r})"
            )
            res = {
                "layer": layer,
                "param": "weight",
                "index": [o, i],
                "old_value": round(old_val, 6),
                "new_value": round(float(value), 6),
            }
            if q_note:
                res["quantized_note"] = q_note
            return res

        if param == "bias":
            if getattr(mod, "bias", None) is None:
                raise ValueError(f"Layer '{layer}' has no bias parameter.")
            if len(index) != 1:
                raise ValueError("Bias edit requires index=[out_idx].")
            o = int(index[0])
            if not (0 <= o < out_d):
                raise IndexError(f"Bias index [{o}] out of bounds for dim {out_d}.")
            old_val = float(mod.bias.data[o].item())
            mod.bias.data[o] = float(value)
            self.script_lines.append(
                f"session.edit_parameter({layer!r}, 'bias', [{o}], {float(value)!r})"
            )
            return {
                "layer": layer,
                "param": "bias",
                "index": [o],
                "old_value": round(old_val, 6),
                "new_value": round(float(value), 6),
            }

        raise ValueError(f"Unsupported param: '{param}'.")

    def edit_edge(
        self, layer: str, out_idx: int, in_idx: int, mode: str
    ) -> Dict[str, Any]:
        if layer not in self.layer_names:
            raise KeyError(f"Layer '{layer}' not found.")
        self._require_linear(layer, "Changing one connection", allow_quantized=True)
        mod = get_module(self.active_model, layer)
        in_d, out_d = get_layer_dims(mod)
        if not (0 <= out_idx < out_d and 0 <= in_idx < in_d):
            raise IndexError(f"Edge [{out_idx}, {in_idx}] out of bounds for ({out_d}, {in_d}).")

        key = f"{out_idx}:{in_idx}"
        if layer in self._fp32_weight_backups:
            self._fp32_weight_backups.pop(layer, None)
            self.precision_map.pop(layer, None)
        layer_mutes = self.edge_soft_mutes.setdefault(layer, {})
        old_val = float(get_canonical_weight(mod)[out_idx, in_idx].item())

        if mode == "soft_mute":
            if key not in layer_mutes:
                layer_mutes[key] = old_val
            set_canonical_weight_value(mod, out_idx, in_idx, 0.0)
            new_val = 0.0
        elif mode == "hard_zero":
            layer_mutes.pop(key, None)
            set_canonical_weight_value(mod, out_idx, in_idx, 0.0)
            new_val = 0.0
        elif mode == "restore":
            if key in layer_mutes:
                new_val = float(layer_mutes.pop(key))
            else:
                try:
                    base_mod = self._reference_module(layer)
                    orig_o = self.orig_out_map[layer][out_idx]
                    orig_i = self.orig_in_map[layer][in_idx]
                    new_val = (float(get_canonical_weight(base_mod)[orig_o, orig_i].item())
                               if orig_o >= 0 and orig_i >= 0 else 0.0)
                except (AttributeError, KeyError, IndexError):
                    new_val = old_val
            set_canonical_weight_value(mod, out_idx, in_idx, new_val)
        else:
            raise ValueError(f"Unknown edge surgery mode: '{mode}'.")

        self.script_lines.append(
            f"session.edit_edge({layer!r}, {out_idx}, {in_idx}, {mode!r})"
        )
        res = {
            "layer": layer,
            "out_idx": out_idx,
            "in_idx": in_idx,
            "mode": mode,
            "old_value": round(old_val, 6),
            "new_value": round(new_val, 6),
        }
        if kinds.is_quantized_linear(mod):
            res["quantized_note"] = "Quantized layer was dequantized, edited, and re-quantized (in-place)."
        return res

    def add_skip_connection(
        self,
        source_layer: str,
        target_layer: str,
        mode: str = "direct",
        alpha: float = 0.0,
        connection_id: Optional[str] = None,
        replace: bool = False,
    ) -> Dict[str, Any]:
        if source_layer not in self.layer_names:
            raise KeyError(f"Source layer '{source_layer}' not found.")
        if target_layer not in self.layer_names:
            raise KeyError(f"Target layer '{target_layer}' not found.")
        src_pos = self.layer_names.index(source_layer)
        dst_pos = self.layer_names.index(target_layer)
        if src_pos >= dst_pos:
            raise ValueError("source_layer must appear strictly before target_layer.")
        for end in (source_layer, target_layer):
            self._require_linear(end, "Skip wires")

        _, src_out = get_layer_dims(get_module(self.active_model, source_layer))
        _, dst_out = get_layer_dims(get_module(self.active_model, target_layer))

        if mode == "direct" and src_out != dst_out:
            raise ValueError(
                f"Direct skip requires matching dims ({src_out} != {dst_out}). Use mode='projected'."
            )

        cid = connection_id or f"skip_{uuid.uuid4().hex[:6]}"
        validate_name(cid, "connection_id")
        if any(c["id"] == cid for c in self.extra_connections):
            if not replace:
                raise ValueError(f"Skip connection '{cid}' already exists.")
            # everything is validated by now, so the old wire can't be lost
            self.remove_skip_connection(cid)

        conn = {
            "id": cid,
            "source_layer": source_layer,
            "target_layer": target_layer,
            "mode": mode,
            "alpha": float(alpha),
            "src_out": src_out,
            "dst_out": dst_out,
        }
        self.extra_connections.append(conn)
        if mode == "projected":
            self.extra_conn_weights[cid] = torch.eye(dst_out, src_out, dtype=torch.float32)

        self._install_hooks()
        self.script_lines.append(
            f"session.add_skip_connection({source_layer!r}, {target_layer!r}, mode={mode!r}, alpha={float(alpha)!r}, connection_id={cid!r})"
        )
        return {"added": conn, "extra_connections": self.extra_connections}

    def remove_skip_connection(self, connection_id: str) -> Dict[str, Any]:
        idx = next(
            (i for i, c in enumerate(self.extra_connections) if c["id"] == connection_id),
            None,
        )
        if idx is None:
            raise KeyError(f"Skip connection '{connection_id}' not found.")
        removed = self.extra_connections.pop(idx)
        self.extra_conn_weights.pop(connection_id, None)
        self._install_hooks()
        self.script_lines.append(f"session.remove_skip_connection({connection_id!r})")
        return {"removed": removed, "extra_connections": self.extra_connections}

    # -------------------- Added Neurons --------------------

    def added_io(self) -> Tuple[int, int]:
        """How many model inputs and outputs have been added."""
        grows = [s for s in self.slices if s.get("op") == "grow"]  # "widen" stays inside the model
        return (sum(s["count"] for s in grows if s["layer"] is None),
                sum(s["count"] for s in grows if s["next_layer"] is None))

    def _install_grown_hooks(self) -> None:
        """Built-in samples get zeros for new inputs; new outputs stay out of scoring."""
        new_in, new_out = self.added_io()
        if new_in:
            def _pad(_m: nn.Module, inp: Any) -> Any:
                x = inp[0]
                full = get_layer_dims(get_module(self.active_model, self.layer_names[0]))[0]
                if x.shape[-1] == full - new_in:
                    return (F.pad(x, (0, new_in)),) + inp[1:]
                return None

            self._hooks.append(self.active_model.register_forward_pre_hook(_pad))
        if new_out:
            self._hooks.append(self.active_model.register_forward_hook(
                lambda _m, _inp, out: out[..., : out.shape[-1] - new_out]))

    def add_neurons(self, where: str, count: int = 1) -> Dict[str, Any]:
        """where is "input" or a layer name (the last layer means new model outputs)."""
        if self.meta.get("task") == "causal_lm":
            raise ValueError("Text models have fixed shapes, so neurons can't be added to them.")
        count = int(count)
        if not 1 <= count <= 16:
            raise ValueError("Add between 1 and 16 neurons at a time.")
        if where == "input":
            layer, nxt = None, self.layer_names[0]
        elif where not in self.layer_names:
            raise KeyError(f"Layer '{where}' not found.")
        elif not self._plain(self.active_model, where):
            self._require_linear(where, "Adding neurons")
        elif where == self.layer_names[-1]:
            layer, nxt = where, None
        else:
            layer, nxt = where, self.layer_names[self.layer_names.index(where) + 1]
            if get_layer_dims(get_module(self.active_model, layer))[1] != get_layer_dims(get_module(self.active_model, nxt))[0]:
                raise ValueError(f"'{layer}' does not feed '{nxt}' directly, so it can't be widened.")
        touched = [n for n in (layer, nxt) if n]
        for name in touched:  # check everything first, so nothing is left half-resized
            self._require_linear(name, "Adding neurons")
            if any(name in (c["source_layer"], c["target_layer"]) for c in self.extra_connections):
                raise ValueError(f"Remove the skip wires on '{name}' first.")
            if name in self.precision_map:
                raise ValueError(f"Set '{name}' back to FP32 first.")
            if sum(get_layer_dims(get_module(self.active_model, name))) + count > 1024:
                raise ValueError(f"'{name}' is too large to widen.")

        self._clear_hooks()
        grow_layers(self.active_model, layer, nxt, count)
        if layer:
            self.orig_out_map[layer] = self.orig_out_map[layer] + [-1] * count
            if layer in self.soft_masks:
                self.soft_masks[layer] = torch.cat([self.soft_masks[layer], torch.ones(count)])
            if layer in self.steering_vectors:
                vec = self.steering_vectors[layer]["vector"]
                self.steering_vectors[layer]["vector"] = torch.cat([vec, torch.zeros(count)])
        if nxt:
            self.orig_in_map[nxt] = self.orig_in_map[nxt] + [-1] * count
        self.slices.append({"op": "grow", "layer": layer, "next_layer": nxt, "count": count})
        self._install_hooks()
        self.script_lines.append(f"session.add_neurons({where!r}, {count})")
        return {"added": count, "where": where}

    # -------------------- Arrow Controls & Added Layers --------------------

    def set_link(
        self,
        layer: str,
        scale: Optional[float] = None,
        prune: Optional[float] = None,
        cut: Optional[bool] = None,
        bypass: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Controls the arrow into `layer`. Arguments left as None keep their value."""
        if layer not in self.layer_names:
            raise KeyError(f"Layer '{layer}' not found.")
        self._require_linear(layer, "Arrow strength, prune, cut and bypass")
        link = dict(self.links.get(layer, DEFAULT_LINK))
        if scale is not None:
            if not -5.0 <= float(scale) <= 5.0:
                raise ValueError("scale must be between -5 and 5.")
            link["scale"] = float(scale)
        if prune is not None:
            if not 0.0 <= float(prune) <= 1.0:
                raise ValueError("prune is a fraction between 0 and 1.")
            link["prune"] = float(prune)
        if cut is not None:
            link["cut"] = bool(cut)
        if bypass is not None:
            link["bypass"] = bool(bypass)
        if link == DEFAULT_LINK:
            self.links.pop(layer, None)
        else:
            self.links[layer] = link
        self._install_hooks()
        args = ", ".join(f"{k}={v!r}" for k, v in link.items())
        self.script_lines.append(f"session.set_link({layer!r}, {args})")
        return {"layer": layer, "link": link}

    def set_block(
        self, block: int, head: Optional[int] = None, scale: Optional[float] = None, skip: Optional[bool] = None,
        attention: Optional[bool] = None, mlp: Optional[bool] = None, norm: Optional[str] = None,
        norm_on: Optional[bool] = None, activation: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Switches inside one Transformer block: head strength (0 is off), skipping the block,
        turning attention, the MLP or a normalisation off, and changing the MLP's activation."""
        given = {k: v for k, v in (("head", head), ("scale", scale), ("skip", skip), ("attention", attention),
                                   ("mlp", mlp), ("norm", norm), ("norm_on", norm_on),
                                   ("activation", activation)) if v is not None}
        blocks = llm.find_blocks(self.active_model)
        if not 0 <= block < len(blocks):
            raise ValueError(f"There is no block {block}; this model has {len(blocks)}.")
        here = blocks[block]
        edit = copy.deepcopy(self.blocks.get(str(block), {}))
        heads = edit.pop("heads", {})
        if head is not None or scale is not None:
            if head is None or scale is None:
                raise ValueError("Give both a head and a scale.")
            if not 0 <= head < here.heads:
                raise ValueError(f"Heads are numbered 0 to {here.heads - 1}.")
            if not -5.0 <= float(scale) <= 5.0:
                raise ValueError("scale must be between -5 and 5.")
            if float(scale) == 1.0:
                heads.pop(str(head), None)
            else:
                heads[str(head)] = float(scale)
        edit["heads"] = heads
        if skip is not None:
            edit["skip"] = bool(skip)
        if attention is not None:
            edit["attn_off"] = not attention
        if mlp is not None:
            if llm.mlp_of(here) is None:
                raise ValueError("This model family keeps no separate MLP module to switch off.")
            edit["mlp_off"] = not mlp
        if norm is not None or norm_on is not None:
            if norm not in llm.norm_names(here) or norm_on is None:
                raise ValueError(f"Give norm_on and one of: {', '.join(llm.norm_names(here)) or 'none here'}.")
            off = set(edit.get("norm_off", []))
            off.discard(norm) if norm_on else off.add(norm)
            edit["norm_off"] = sorted(off)
        if activation is not None:
            if activation != "original" and activation not in llm.ACTIVATIONS:
                raise ValueError(f"Choose original or one of: {', '.join(llm.ACTIVATIONS)}.")
            if llm.activation_of(here) is None:
                raise ValueError("This model's MLP activation can't be swapped.")
            edit["activation"] = "" if activation == "original" else activation
        edit = {k: v for k, v in edit.items() if v}
        if edit:
            self.blocks[str(block)] = edit
        else:
            self.blocks.pop(str(block), None)
        self._install_hooks()
        args = ", ".join(f"{k}={v!r}" for k, v in given.items())
        self.script_lines.append(f"session.set_block({block}, {args})")
        return {"block": block, "edit": self.blocks.get(str(block))}

    def set_layout(self, order: List[int]) -> Dict[str, Any]:
        """Moves, copies and deletes whole blocks: position n gets the block now at order[n]."""
        blocks = llm.find_blocks(self.active_model)
        order = [int(i) for i in order]
        if not order or any(not 0 <= i < len(blocks) for i in order):
            raise ValueError(f"Block numbers go from 0 to {len(blocks) - 1}, and at least one block must remain.")
        if order == list(range(len(blocks))):
            raise ValueError("That is the order the blocks are already in.")
        if self.is_quantized and len(order) != len(set(order)):
            raise ValueError("Duplicating blocks is not supported on 4-bit/8-bit quantized models; reordering and deleting blocks work.")
        most = 2 * (self._base_block_count or len(llm.find_blocks(self.base_model)))
        if len(order) > most:
            raise ValueError(f"This model can have at most {most} blocks (twice the original).")
        prefix = blocks[0].name.rsplit(".", 1)[0] + "."
        # ponytail: edits tied to a layer's name block a move; renaming them along is the upgrade
        tied = [what for what, names in (
            ("neuron mutes", [k for k, v in self.soft_masks.items() if (v == 0).any()]),
            ("arrow controls", self.links),
            ("skip wires", [c[k] for c in self.extra_connections for k in ("source_layer", "target_layer")]),
            ("steering", self.steering_vectors),
            ("precision changes", self.precision_map),
            ("muted weights", [k for k, v in self.edge_soft_mutes.items() if v]),
            ("added arrow layers", [i["before"] for i in self.inserts]),
        ) if any(n.startswith(prefix) for n in names)]
        if any(s["type"] == "lora" for s in self.additions):
            tied.append("the trained add-on (LoRA)")
        if tied:
            raise ValueError(f"Remove these first, they are tied to block positions: {', '.join(tied)}.")

        def moved(store: Dict[str, Any]) -> Dict[str, Any]:
            out = {k: v for k, v in store.items() if not k.startswith(prefix)}
            for new, old in enumerate(order):
                start = f"{prefix}{old}."
                for key, value in store.items():
                    if key.startswith(start):
                        out[f"{prefix}{new}.{key[len(start):]}"] = copy.deepcopy(value)
            return out

        self._clear_hooks()
        llm.set_layout(self.active_model, order)
        self.slices.append({"op": "layout", "order": order})
        for name in ("orig_out_map", "orig_in_map", "soft_masks", "dormancy_meta"):
            setattr(self, name, moved(getattr(self, name)))
        # switches follow their block, copies included; an added part stays with the first one
        self.blocks = {str(new): copy.deepcopy(self.blocks[str(old)])
                       for new, old in enumerate(order) if str(old) in self.blocks}
        kept = [s for s in self.additions if s["block"] in order]
        for gone in self.additions:
            if gone not in kept:
                self.parts.pop(gone["id"], None)
        self.additions = [{**s, "block": order.index(s["block"])} for s in kept]
        self.layer_names = self._discover_layers(self.active_model)
        self.paired_next = self._infer_paired_layers_for(self.active_model)
        self._install_hooks()
        self.script_lines.append(f"session.set_layout({order})")
        return {"blocks": len(order)}

    def resize_model(
        self, context: Optional[int] = None, hidden: Optional[int] = None, heads: Optional[int] = None,
        mlp: Optional[int] = None, words: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Changes the model's sizes and adds words. Weights that still fit are kept."""
        self._require_writable("Resizing the model")
        llm.find_blocks(self.active_model)
        if self.blocks or self.additions or self.soft_masks and any((v == 0).any() for v in self.soft_masks.values()) \
                or self.links or self.inserts or self.extra_connections or self.steering_vectors or self.precision_map \
                or any(self.edge_soft_mutes.values()) or any(s.get("op") not in STRUCTURAL_OPS for s in self.slices):
            raise ValueError("Change the sizes on an otherwise unedited model: remove switches, added parts, "
                             "mutes and widened layers first (moved blocks and changed facts can stay).")
        now, base = llm.sizes(self.active_model), llm.sizes(self.base_model)
        op: Dict[str, Any] = {"op": "resize"}
        for key, value, low, high in (
            ("context", context, 32, max(64, min(4 * base["context"], 8192))),
            ("hidden", hidden, 8, 2 * base["hidden"]),
            ("heads", heads, 1, 64),
            ("mlp", mlp, 4, 2 * base["mlp"]),
        ):
            if value is not None and int(value) != now[key]:
                if not low <= int(value) <= high:
                    raise ValueError(f"{key} must be between {low} and {high}.")
                op[key] = int(value)
        width, count = op.get("hidden", now["hidden"]), op.get("heads", now["heads"])
        if width % count:
            raise ValueError(f"The width ({width}) must divide evenly by the number of heads ({count}).")
        if words:
            fresh = []
            tok = copy.deepcopy(self.tokenizer)
            for word in words:
                if not word.strip() or len(word) > 40:
                    raise ValueError("Each new word needs 1 to 40 characters.")
                if word in tok.get_vocab() or not tok.add_tokens([word]):
                    raise ValueError(f"'{word}' is already one of the model's words.")
                fresh.append(word)
            if len(self._words) + len(fresh) > 100:
                raise ValueError("At most 100 words can be added.")
            op["words"] = fresh
            op["vocab"] = max(now["vocab"], len(tok))
        if op == {"op": "resize"}:
            raise ValueError("Nothing to change: give a size that differs from the current one, or a new word.")
        self._clear_hooks()
        try:
            llm.resize(self.active_model, op)  # the model is only replaced if building it works
        except Exception as exc:
            self._install_hooks()
            raise ValueError(f"This model family can't be rebuilt that way: {type(exc).__name__}: {exc}")
        self.slices.append(op)
        self.layer_names = self._discover_layers(self.active_model)
        self.paired_next = self._infer_paired_layers_for(self.active_model)
        self.soft_masks.clear()
        self.dormancy_meta.clear()
        self._reset_index_maps()
        self._install_hooks()
        args = ", ".join(f"{k}={v!r}" for k, v in (("context", context), ("hidden", hidden), ("heads", heads),
                                                  ("mlp", mlp), ("words", words)) if v)
        self.script_lines.append(f"session.resize_model({args})")
        return {"sizes": llm.sizes(self.active_model)}

    def add_part(
        self, block: int, kind: str, part_id: Optional[str] = None,
        target: Optional[str] = None, using: Optional[str] = None, code: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Adds a copied block, attention head, adapter, LSTM/GRU branch or your own code at a
        block, or ("replace") puts an LSTM, GRU or your code in place of attention or the MLP."""
        blocks = llm.find_blocks(self.active_model)
        if not 0 <= block < len(blocks):
            raise ValueError(f"There is no block {block}; this model has {len(blocks)}.")
        if kind not in llm.ADDITIONS:
            raise ValueError(f"Unknown part '{kind}'. Choose from {', '.join(llm.ADDITIONS)}.")
        if len(self.additions) >= 8:
            raise ValueError("Remove a part first; 8 is the most one model can carry.")
        taken = {s["id"] for s in self.additions} | set(self.parts)
        number = next(i for i in range(1, 10_000) if f"a{i}" not in taken)
        if part_id is None:
            part_id = f"a{number}"
        validate_name(part_id, "part id")
        if part_id in {s["id"] for s in self.additions}:
            raise ValueError(f"'{part_id}' is already used.")
        spec = {"id": part_id, "type": kind, "block": block, "strength": llm.ADDITIONS[kind], "seed": block * 1000 + number}
        extra = {}
        if kind == "replace":
            if any(s["type"] == "replace" and s["block"] == block and s["target"] == target for s in self.additions):
                raise ValueError(f"That part of block {block} is already replaced; remove the replacement first.")
            extra = {"target": target, "using": using}
        if kind == "code" or using == "code":
            if not code or not code.strip():
                raise ValueError("Write the code for the part first.")
            extra["code"] = code
        spec.update(extra)
        part = llm.build(self.reference_model(), spec).to(self.device)  # fails here if unsupported
        warning = _try_part(part, self.active_model.config.hidden_size) if "code" in spec else None
        self.parts[part_id] = part
        self.additions.append(spec)
        self._install_hooks()
        args = "".join(f", {k}={v!r}" for k, v in extra.items())
        self.script_lines.append(f"session.add_part({block}, {kind!r}, part_id={part_id!r}{args})")
        return {**spec, "warning": warning} if warning else dict(spec)

    def set_part_strength(self, part_id: str, strength: float) -> Dict[str, Any]:
        spec = next((s for s in self.additions if s["id"] == part_id), None)
        if spec is None:
            raise KeyError(f"There is no added part '{part_id}'.")
        low, high = (0.0, 1.0) if spec["type"] == "replace" else (-5.0, 5.0)
        if not low <= float(strength) <= high:
            raise ValueError(f"strength must be between {low:g} and {high:g}.")
        spec["strength"] = float(strength)
        self._install_hooks()
        self.script_lines.append(f"session.set_part_strength({part_id!r}, {spec['strength']})")
        return dict(spec)

    def remove_part(self, part_id: str) -> Dict[str, Any]:
        kept = [s for s in self.additions if s["id"] != part_id]
        if len(kept) == len(self.additions):
            raise KeyError(f"There is no added part '{part_id}'.")
        self.additions = kept
        self._install_hooks()
        self.script_lines.append(f"session.remove_part({part_id!r})")
        return {"removed": part_id}

    def widen_mlp(self, block: int, count: int = 16) -> Dict[str, Any]:
        """Adds neurons inside a block's MLP without changing what the model says."""
        blocks = llm.find_blocks(self.active_model)
        if not 0 <= block < len(blocks):
            raise ValueError(f"There is no block {block}; this model has {len(blocks)}.")
        if not 1 <= count <= 256:
            raise ValueError("Add between 1 and 256 neurons at a time.")
        ups, down = llm.mlp_layers(self.active_model, blocks[block])
        if any(n.endswith(".gate_up_proj") for n in ups):
            raise ValueError("Widening fused gate_up_proj MLPs is not supported yet.")
        for name in ups + [down]:
            if name in self.precision_map:
                raise ValueError(f"Set '{name}' back to FP32 first.")
            if name in self.links or any(name in (c["source_layer"], c["target_layer"]) for c in self.extra_connections):
                raise ValueError(f"Remove the arrow controls and skip wires on '{name}' first.")
        ref_model = self.active_model if self.is_quantized else self.reference_model()
        original = get_layer_dims(get_module(ref_model, down))[0]
        if get_layer_dims(get_module(self.active_model, down))[0] + count > 2 * original:
            raise ValueError(f"An MLP can be at most twice its original {original} neurons.")
        self._clear_hooks()
        op = {"op": "widen", "grow_out": ups, "grow_in": down, "count": count}
        _apply_shape_op(self.active_model, op)
        for name in ups:
            self.orig_out_map[name] = self.orig_out_map[name] + [-1] * count
            if name in self.soft_masks:
                self.soft_masks[name] = torch.cat([self.soft_masks[name], torch.ones(count)])
            if name in self.steering_vectors:
                vec = self.steering_vectors[name]["vector"]
                self.steering_vectors[name]["vector"] = torch.cat([vec, torch.zeros(count)])
        self.orig_in_map[down] = self.orig_in_map[down] + [-1] * count
        self.slices.append(op)
        self._install_hooks()
        self.script_lines.append(f"session.widen_mlp({block}, {count})")
        return {"block": block, "added": count}

    def change_fact(self, prompt: str, answer: str, block: Optional[int] = None, subject: Optional[str] = None,
                    rewordings: Optional[List[str]] = None, train_on: Optional[List[str]] = None,
                    spread_layers: int = 1) -> Dict[str, Any]:
        """Edits one or more MLP layers so `prompt` is answered with `answer`. Undoable on FP/BF16, saved in branches."""
        blocks = llm.find_blocks(self.active_model)
        if block is None:  # with a subject, a later block's attention must carry the change to the answer
            block = (len(blocks) - 1) // 2 if subject and subject.strip() else len(blocks) // 2
        if 0 <= block < len(blocks):
            lo = max(0, block - max(1, int(spread_layers)) + 1)
            for b in range(lo, block + 1):
                down = llm.mlp_layers(self.active_model, blocks[b])[1]
                if down in self.precision_map:
                    raise ValueError(f"Set '{down}' back to FP32 first.")
        result = facts.change(self.active_model, self.tokenizer, self.device, prompt, answer, block,
                              subject=subject, rewordings=rewordings or [], checks=self.check_prompts,
                              train_on=train_on or [], spread_layers=spread_layers)
        extra = ((f", subject={subject!r}" if subject else "") + (f", rewordings={list(rewordings)!r}" if rewordings else "")
                 + (f", train_on={list(train_on)!r}" if train_on else "")
                 + (f", spread_layers={int(spread_layers)}" if int(spread_layers) > 1 else ""))
        self.script_lines.append(f"session.change_fact({prompt!r}, {answer!r}, block={result['block']}{extra})")
        return result

    def teach(
        self, examples: List[str], steps: int = 20, target: str = "lora", resume: bool = False,
        part: Optional[str] = None, test_examples: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Trains add-on weights (or the added parts) on example sentences; see teach.py."""
        result = teach.train(self, examples, steps, target, resume, part, test_examples or [])
        more = (", resume=True" if resume else "") + (f", part={part!r}" if part else "")
        if result["steps"] or target == "imitate":
            self.script_lines.append(f"session.teach({list(examples)!r}, steps={int(steps)}, target={target!r}{more})")
        return result

    def insert_layer(self, before: str, name: Optional[str] = None) -> Dict[str, Any]:
        """Adds a pass-through layer on the arrow into `before`; outputs stay the same."""
        if before not in self.layer_names:
            raise KeyError(f"Layer '{before}' not found.")
        self._require_linear(before, "Adding a layer on this arrow")
        taken = {n for n, _ in self.active_model.named_modules()}
        if name is None:
            name = next(f"new{i}" for i in range(1, 1000) if f"new{i}" not in taken)
        validate_name(name, "layer name")
        if name in taken or "." in name or hasattr(self.active_model, name):
            raise ValueError(f"Layer name '{name}' is already used.")
        dim, _ = get_layer_dims(get_module(self.active_model, before))
        if dim > 4096:
            raise ValueError(f"A {dim}x{dim} layer is too large to add.")
        self._clear_hooks()
        self.inserts.append({"name": name, "before": before, "dim": dim})
        add_inserted(self.active_model, self.inserts[-1:])
        self.orig_in_map[name] = list(range(dim))
        self.orig_out_map[name] = list(range(dim))
        self._refresh_layers()
        self.script_lines.append(f"session.insert_layer({before!r}, name={name!r})")
        return {"inserted": name, "before": before, "size": dim}

    def remove_layer(self, name: str) -> Dict[str, Any]:
        """Takes out a layer added with insert_layer, along with its edits."""
        ins = next((i for i in self.inserts if i["name"] == name), None)
        if ins is None:
            raise KeyError(f"'{name}' is not an added layer.")
        if any(name in (c["source_layer"], c["target_layer"]) for c in self.extra_connections):
            raise ValueError(f"Remove the skip wires on '{name}' first.")
        if any(name in (s.get("layer"), s.get("next_layer")) for s in self.slices):
            raise ValueError(f"'{name}' is part of a physical slice; undo the slice first.")
        self._clear_hooks()
        self.inserts.remove(ins)
        for other in self.inserts:
            if other["before"] == name:
                other["before"] = ins["before"]
        del self.active_model._modules[name]
        for store in (self.links, self.soft_masks, self.dormancy_meta, self.edge_soft_mutes,
                      self.steering_vectors, self.precision_map, self._fp32_weight_backups,
                      self.orig_in_map, self.orig_out_map):
            store.pop(name, None)
        self._refresh_layers()
        self.script_lines.append(f"session.remove_layer({name!r})")
        return {"removed": name}

    def _refresh_layers(self) -> None:
        self.layer_names = self._discover_layers(self.active_model)
        self.paired_next = self._infer_paired_layers_for(self.active_model)
        self._install_hooks()

    # -------------------- Manual Dormancy & Physical Slicing --------------------

    def apply_dormancy(
        self,
        layer: str,
        mode: str,
        indices: List[int],
        selector: Optional[str] = None,
        solo: bool = False,
        next_layer: Optional[str] = None,
    ) -> Dict[str, Any]:
        if mode in ("hard_zero", "physical_slice"):
            self._require_writable(f"Neuron {mode}")
        if layer not in self.layer_names:
            raise KeyError(f"Layer '{layer}' not found.")
        mod = get_module(self.active_model, layer)
        if mode == "physical_slice":
            self._require_linear(layer, "Physical slicing")
        if layer in self._fp32_weight_backups:
            self._fp32_weight_backups.pop(layer, None)
            self.precision_map.pop(layer, None)
        try:
            base_mod = self._reference_module(layer)
        except (AttributeError, KeyError, IndexError):
            base_mod = mod
        in_d, out_d = get_layer_dims(mod)

        parsed = parse_indices(indices, selector)
        for idx in parsed:
            if not (0 <= idx < out_d):
                raise ValueError(f"Neuron index {idx} out of range [0, {out_d - 1}] for '{layer}'.")

        targets = (
            [i for i in range(out_d) if i not in set(parsed)]
            if solo
            else parsed
        )

        if mode == "active":
            base_in, base_out = get_layer_dims(base_mod)
            has_in = max(self.orig_in_map[layer]) < base_in and base_mod is not mod
            no_base = {i for i in targets if not has_in or not 0 <= self.orig_out_map[layer][i] < base_out}
            mask = self.soft_masks.get(layer)
            if any(mask is None or mask[i] != 0.0 for i in no_base):
                raise ValueError(
                    f"Neuron(s) {sorted(no_base)} of '{layer}' have no baseline weights to restore. "
                    "Revert the architecture edit instead."
                )
            if layer in self.soft_masks:
                for i in targets:
                    self.soft_masks[layer][i] = 1.0
                if torch.all(self.soft_masks[layer] == 1.0):
                    self.soft_masks.pop(layer, None)
            for i in [i for i in targets if i not in no_base]:
                restore_output_neuron_from(
                    mod, base_mod, i, self.orig_out_map[layer][i], self.orig_in_map[layer]
                )
            self._install_hooks()
            muted = (
                []
                if layer not in self.soft_masks
                else torch.where(self.soft_masks[layer] == 0.0)[0].tolist()
            )
            self.dormancy_meta[layer] = {
                "mode": "soft_mute" if muted else "active",
                "muted_indices": muted,
            }
            self.script_lines.append(
                f"session.apply_dormancy({layer!r}, 'active', {parsed!r}, solo={solo!r})"
            )
            return {"layer": layer, "mode": mode, "affected_indices": targets, "muted_indices": muted}

        if mode == "soft_mute":
            mask = self.soft_masks.get(layer)
            if mask is None or mask.shape[0] != out_d:
                mask = torch.ones(out_d, dtype=torch.float32)
            for i in targets:
                mask[i] = 0.0
            if torch.all(mask == 1.0):
                self.soft_masks.pop(layer, None)
                muted = []
            else:
                self.soft_masks[layer] = mask
                muted = torch.where(mask == 0.0)[0].tolist()
            self.dormancy_meta[layer] = {"mode": "soft_mute" if muted else "active", "muted_indices": muted}
            self._install_hooks()
            self.script_lines.append(
                f"session.apply_dormancy({layer!r}, 'soft_mute', {parsed!r}, solo={solo!r})"
            )
            return {"layer": layer, "mode": mode, "affected_indices": targets, "muted_indices": muted}

        if mode == "hard_zero":
            for i in targets:
                zero_output_neuron(mod, i)
            self.dormancy_meta[layer] = {"mode": "hard_zero", "muted_indices": targets}
            self.script_lines.append(
                f"session.apply_dormancy({layer!r}, 'hard_zero', {parsed!r}, solo={solo!r})"
            )
            return {"layer": layer, "mode": mode, "affected_indices": targets}

        if mode == "physical_slice":
            pair = next_layer or self.paired_next.get(layer)
            if not pair or pair not in self.layer_names:
                raise ValueError(
                    f"No valid downstream paired layer found for '{layer}'. Pass next_layer explicitly."
                )
            for c in self.extra_connections:
                if c["source_layer"] in (layer, pair) or c["target_layer"] in (layer, pair):
                    raise ValueError(
                        f"Remove extra skip connection '{c['id']}' referencing '{layer}'/'{pair}' before physical slicing."
                    )
            remove_set = set(targets)
            keep = [i for i in range(out_d) if i not in remove_set]
            if not keep:
                raise ValueError("Cannot physically slice all neurons; at least 1 must remain.")
            params_before = sum(p.numel() for p in self.active_model.parameters())
            _apply_physical_slice_pair(self.active_model, layer, pair, keep)
            params_after = sum(p.numel() for p in self.active_model.parameters())

            # Update index maps & soft mask & edge mute maps
            self.orig_out_map[layer] = [self.orig_out_map[layer][i] for i in keep]
            self.orig_in_map[pair] = [self.orig_in_map[pair][i] for i in keep]
            self.edge_soft_mutes.pop(layer, None)
            self.steering_vectors.pop(layer, None)
            self.edge_soft_mutes.pop(pair, None)

            if layer in self.soft_masks:
                sliced_mask = self.soft_masks[layer][torch.tensor(keep, dtype=torch.long)]
                if torch.all(sliced_mask == 1.0):
                    self.soft_masks.pop(layer, None)
                else:
                    self.soft_masks[layer] = sliced_mask

            self.slices.append({"layer": layer, "next_layer": pair, "keep": keep})
            self.dormancy_meta[layer] = {"mode": "physical_slice", "muted_indices": []}
            self._install_hooks()
            self.script_lines.append(
                f"session.apply_dormancy({layer!r}, 'physical_slice', {parsed!r}, solo={solo!r}, next_layer={pair!r})"
            )
            return {
                "layer": layer,
                "next_layer": pair,
                "mode": mode,
                "out_dim_before": out_d,
                "out_dim_after": len(keep),
                "params_saved": params_before - params_after,
            }

        raise ValueError(f"Unknown dormancy mode: '{mode}'.")

    # -------------------- Opt-In Read-Only Dormancy Suggestions --------------------

    def suggest_dormant_candidates(
        self, layer: str, method: str = "wanda", top_k: int = 5, prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Strictly read-only scanner. Never mutates weights, masks, or hooks."""
        if layer not in self.layer_names:
            raise KeyError(f"Layer '{layer}' not found.")
        mod = get_module(self.active_model, layer)
        dev = get_model_device(self.active_model)
        inp_act: List[torch.Tensor] = []
        out_act: List[torch.Tensor] = []

        def _pre(_m: nn.Module, inp: Any) -> None:
            inp_act.append(inp[0].detach().cpu().float())

        def _post(_m: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            out_act.append(t.detach().cpu().float())

        h1 = mod.register_forward_pre_hook(_pre)
        h2 = mod.register_forward_hook(_post)
        try:
            with torch.no_grad():
                if self.meta["task"] in ("binary_classification", "multiclass_classification"):
                    self.active_model(self.meta["eval_inputs"].to(dev))
                elif self.meta["task"] == "causal_lm":
                    for text in ([prompt] if prompt else self.check_prompts):
                        ids = self.tokenizer(text, return_tensors="pt")["input_ids"].to(dev)
                        self.active_model(ids)
        finally:
            h1.remove()
            h2.remove()

        x = torch.cat([a.movedim(kinds.neuron_axis(mod, a), -1).reshape(-1, a.shape[kinds.neuron_axis(mod, a)])
                       for a in inp_act])
        y = torch.cat([a.movedim(kinds.neuron_axis(mod, a), -1).reshape(-1, a.shape[kinds.neuron_axis(mod, a)])
                       for a in out_act])
        w = get_canonical_weight(mod).detach().cpu().float()
        mask = self.soft_masks.get(layer)

        if method == "wanda":
            x_norm = x.norm(dim=0)  # (in_features,)
            scores = (w.abs() * x_norm.unsqueeze(0)).sum(dim=1)  # (out_features,)
        elif method == "activation_freq":
            scores = y.abs().mean(dim=0)  # lower = closer to dead/dormant
        else:
            raise ValueError(f"Unknown suggestion method: '{method}'.")

        k = min(top_k, scores.numel())
        ranked = torch.argsort(scores, descending=False)[:k].tolist()
        candidates = []
        for idx in ranked:
            is_soft = bool(mask is not None and mask[idx].item() == 0.0)
            is_hard = bool(w[idx].abs().sum().item() <= 1e-8)
            candidates.append(
                {
                    "neuron_index": idx,
                    "orig_index": self.orig_out_map[layer][idx],
                    "importance_score": round(float(scores[idx].item()), 6),
                    "current_status": (
                        "soft_mute" if is_soft else ("hard_zero" if is_hard else "active")
                    ),
                }
            )
        return {
            "layer": layer,
            "method": method,
            "read_only": True,
            "note": "Review candidates and apply manually via POST /surgery/dormancy only if desired.",
            "measured_on": [prompt] if prompt else (self.check_prompts if self.meta["task"] == "causal_lm" else "all evaluation inputs"),
            "candidates": candidates,
        }

    # -------------------- Branches & Presets --------------------

    def _compute_post_slice_baseline(self) -> nn.Module:
        model = add_inserted(copy.deepcopy(self.base_model).to("cpu").eval(), self.inserts)
        for sl in self.slices:
            _apply_shape_op(model, sl)
        return model

    def _extract_deltas(self) -> Dict[str, torch.Tensor]:
        if self.arch_source is not None:
            return {
                name: param.detach().cpu().float().clone()
                for name, param in self.active_model.named_parameters()
            }
        ref = self._compute_post_slice_baseline()
        ref_params = dict(ref.named_parameters())
        deltas: Dict[str, torch.Tensor] = {}
        for name, param in self.active_model.named_parameters():
            if name not in ref_params:
                deltas[name] = param.detach().cpu().float().clone()
                continue
            p_cpu = param.detach().cpu().float()
            r_cpu = ref_params[name].detach().cpu().float()
            if p_cpu.shape != r_cpu.shape:
                deltas[name] = p_cpu.clone()
            elif not torch.allclose(p_cpu, r_cpu, atol=1e-7, rtol=0.0):
                deltas[name] = p_cpu - r_cpu
        return deltas

    # -------------------- Phase 2: Hook-Based Concept Steering Vectors --------------------

    def list_steering_vectors(self) -> List[Dict[str, Any]]:
        return [
            {
                "layer": layer,
                "label": str(entry.get("label", "concept")),
                "alpha": float(entry["alpha"]),
                "mode": str(entry.get("mode", "add")),
                "dim": int(entry["vector"].numel()),
                "norm": round(float(entry["vector"].float().norm().item()), 6),
            }
            for layer, entry in sorted(self.steering_vectors.items())
        ]

    def set_steering_vector(
        self,
        layer: str,
        vector: List[float],
        alpha: float = 1.0,
        label: str = "concept",
        normalize: bool = True,
        mode: str = "add",
    ) -> Dict[str, Any]:
        if mode not in ("add", "ablate"):
            raise ValueError("Steering mode must be 'add' or 'ablate'.")
        if layer in self.layer_names:
            mod = get_module(self.active_model, layer)
            _, out_d = get_layer_dims(mod)
            if not vector or len(vector) != out_d:
                raise ValueError(
                    f"Steering vector length ({len(vector)}) must match layer '{layer}' out_features ({out_d})."
                )
        else:
            try:
                self.active_model.get_submodule(layer)
            except AttributeError as exc:
                raise KeyError(f"Layer or block '{layer}' not found.") from exc
            if not vector:
                raise ValueError("Steering vector cannot be empty.")
            hidden_sz = getattr(llm._text_config(self.active_model), "hidden_size", None)
            if hidden_sz is not None and len(vector) != int(hidden_sz):
                raise ValueError(
                    f"Steering vector length ({len(vector)}) must match block '{layer}' hidden_size ({hidden_sz})."
                )
        vec = torch.tensor(vector, dtype=torch.float32)
        if not torch.isfinite(vec).all():
            raise ValueError("Steering vector must contain only finite numbers.")
        if not np.isfinite(float(alpha)):
            raise ValueError("Steering alpha must be finite.")
        if normalize:
            norm = float(vec.norm().item())
            if norm <= 1e-8:
                raise ValueError("Cannot normalize a near-zero steering vector.")
            vec = vec / norm
        clean_label = str(label or "concept")
        self.steering_vectors[layer] = {
            "vector": vec.cpu().contiguous(),
            "alpha": float(alpha),
            "label": clean_label,
            "mode": mode,
        }
        self._install_hooks()
        compact_vec = [round(float(x), 6) for x in vec.tolist()]
        self.script_lines.append(
            f"session.set_steering_vector({layer!r}, {compact_vec!r}, alpha={float(alpha)!r}, label={clean_label!r}, normalize=False, mode={mode!r})"
        )
        return {
            "status": "steering_set",
            "layer": layer,
            "label": clean_label,
            "alpha": float(alpha),
            "mode": mode,
            "dim": int(vec.numel()),
            "norm": round(float(vec.norm().item()), 6),
            "active_steering": self.list_steering_vectors(),
        }

    def clear_ablation_hooks(self) -> Dict[str, Any]:
        keys = [k for k, v in self.steering_vectors.items() if v.get("mode") == "ablate"]
        for k in keys:
            self.steering_vectors.pop(k, None)
        if keys:
            self._install_hooks()
            self.script_lines.append("session.clear_ablation_hooks()")
        return {
            "cleared": len(keys),
            "active_steering": self.list_steering_vectors(),
        }

    def remove_steering_vector(self, layer: str) -> Dict[str, Any]:
        if layer not in self.steering_vectors:
            raise KeyError(f"No active steering vector on layer '{layer}'.")
        self.steering_vectors.pop(layer, None)
        self._install_hooks()
        self.script_lines.append(f"session.remove_steering_vector({layer!r})")
        return {
            "status": "steering_removed",
            "layer": layer,
            "active_steering": self.list_steering_vectors(),
        }

    def clear_steering_vectors(self) -> Dict[str, Any]:
        count = len(self.steering_vectors)
        self.steering_vectors.clear()
        self._install_hooks()
        if count > 0:
            self.script_lines.append("session.clear_steering_vectors()")
        return {
            "cleared": count,
            "active_steering": [],
        }

    # -------------------- Phase 3: Per-Layer Mixed Precision --------------------

    def set_layer_precision(self, layer: str, precision: str) -> Dict[str, Any]:
        self._require_writable("Per-layer precision changes")
        if layer not in self.layer_names:
            raise KeyError(f"Layer '{layer}' not found.")
        prec = precision.upper()
        if prec not in PRECISION_BITS:
            raise ValueError("precision must be FP32, BF16, INT8, or INT4.")
        if not self._plain(self.active_model, layer):
            if prec != "FP32":
                self._require_linear(layer, "Lower precision")
            return {"layer": layer, "precision": "FP32"}  # already is; nothing to restore

        mod = get_module(self.active_model, layer)
        if layer not in self._fp32_weight_backups:
            self._fp32_weight_backups[layer] = get_canonical_weight(mod).detach().cpu().float().clone()

        orig_w = self._fp32_weight_backups[layer]
        q_w, metrics = quantize_weight_sim(orig_w, prec)
        _set_canonical_weight_tensor(mod, q_w)

        if prec == "FP32":
            self.precision_map.pop(layer, None)
            self._fp32_weight_backups.pop(layer, None)
        else:
            self.precision_map[layer] = prec

        self.script_lines.append(f"session.set_layer_precision({layer!r}, {prec!r})")
        return {
            "status": "precision_updated",
            "layer": layer,
            "precision": prec,
            "metrics": metrics,
            "precision_map": dict(self.precision_map),
        }

    def clear_precision(self) -> Dict[str, Any]:
        count = len(self.precision_map)
        for layer, orig_w in list(self._fp32_weight_backups.items()):
            if layer in self.layer_names:
                mod = get_module(self.active_model, layer)
                if get_canonical_weight(mod).shape == orig_w.shape:
                    _set_canonical_weight_tensor(mod, orig_w)
        self.precision_map.clear()
        self._fp32_weight_backups.clear()
        if count > 0:
            self.script_lines.append("session.clear_precision()")
        return {"cleared": count, "precision_map": {}}

    def commit_branch(self, branch_name: str, message: str = "") -> Dict[str, Any]:
        validate_name(branch_name, "branch_name")
        actual_parent = None if branch_name == "main" and self.current_branch == "main" else self.current_branch
        meta = {
            "model_id": self.model_id,
            "model_key": self.model_key,
            "slices": self.slices,
            "links": self.links,
            "inserts": self.inserts,
            "blocks": self.blocks,
            "additions": self.additions,
            "extra_connections": self.extra_connections,
            "dormancy_meta": self.dormancy_meta,
            "edge_soft_mutes": self.edge_soft_mutes,
            "orig_out_map": self.orig_out_map,
            "orig_in_map": self.orig_in_map,
            "arch_source": self.arch_source,
            "precision_map": dict(self.precision_map),
            "steering_vectors": {
                layer: {
                    "vector": entry["vector"].detach().cpu().float().tolist(),
                    "alpha": float(entry["alpha"]),
                    "label": str(entry.get("label", "concept")),
                    "mode": str(entry.get("mode", "add")),
                }
                for layer, entry in self.steering_vectors.items()
            },
        }
        trained = {
            f"part::{spec['id']}::{name}": value.detach().cpu()
            for spec in self.additions if spec.get("trained")
            for name, value in self.parts[spec["id"]].state_dict().items()
        }
        res = self.store.save_branch(
            model_id=self.model_id,
            branch_name=branch_name,
            parent=actual_parent,
            message=message,
            meta=meta,
            deltas={} if (self.is_quantized or (actual_parent is None and branch_name == "main")) else self._extract_deltas(),
            masks=self.soft_masks,
            extra_conn_weights={**self.extra_conn_weights, **trained},
            precision_backups=self._fp32_weight_backups,
            script_lines=self.script_lines,
        )
        self.current_branch = branch_name
        return {
            "status": "committed",
            "branch": branch_name,
            "parent": actual_parent,
            "message": message,
            "delta_tensor_count": len(res["delta_tensor_keys"]),
            "mask_tensor_count": len(res["mask_tensor_keys"]),
            "extra_connections_count": len(self.extra_connections),
            "slices_count": len(self.slices),
            "steering_count": len(self.steering_vectors),
        }

    def checkout_branch(self, branch_name: str) -> Dict[str, Any]:
        meta, deltas, masks, extra_weights, backups, script_lines = self.store.load_branch(
            self.model_id, branch_name
        )
        self._clear_hooks()
        arch_src = meta.get("arch_source")
        if arch_src:
            from app.engine.architect import instantiate_model_from_source
            rebuilt = instantiate_model_from_source(arch_src).to("cpu").eval()
        else:
            rebuilt = copy.deepcopy(self.base_model).to("cpu").eval()
        self.arch_source = arch_src
        self.inserts = copy.deepcopy(meta.get("inserts", []))
        self.links = copy.deepcopy(meta.get("links", {}))
        self.blocks = copy.deepcopy(meta.get("blocks", {}))
        self.additions = copy.deepcopy(meta.get("additions", []))
        self.parts = {}
        self.slices = copy.deepcopy(meta.get("slices", []))  # parts are built to this layout
        for spec in self.additions:
            if spec.get("trained"):
                prefix = f"part::{spec['id']}::"
                part = llm.build(self.reference_model(), spec)
                part.load_state_dict({k[len(prefix):]: v for k, v in extra_weights.items() if k.startswith(prefix)})
                self.parts[spec["id"]] = part.to(self.device)
        extra_weights = {k: v for k, v in extra_weights.items() if not k.startswith("part::")}
        add_inserted(rebuilt, self.inserts)
        for sl in self.slices:
            _apply_shape_op(rebuilt, sl)
        self.layer_names = self._discover_layers(rebuilt)
        self.paired_next = self._infer_paired_layers_for(rebuilt)

        params = dict(rebuilt.named_parameters())
        for name, delta in deltas.items():
            if name in params and params[name].shape == delta.shape:
                if arch_src:
                    params[name].data.copy_(delta.to(dtype=params[name].dtype))
                else:
                    params[name].data.add_(delta.to(dtype=params[name].dtype))

        self.active_model = rebuilt.to(self.device).eval()
        self.soft_masks = {k: v.to(torch.float32).cpu() for k, v in masks.items()}
        self.extra_connections = copy.deepcopy(meta.get("extra_connections", []))
        self.extra_conn_weights = {
            k: v.to(torch.float32).cpu() for k, v in extra_weights.items()
        }
        self.dormancy_meta = copy.deepcopy(meta.get("dormancy_meta", {}))
        self.edge_soft_mutes = copy.deepcopy(meta.get("edge_soft_mutes", {}))
        if "orig_out_map" in meta and "orig_in_map" in meta:
            self.orig_out_map = copy.deepcopy(meta["orig_out_map"])
            self.orig_in_map = copy.deepcopy(meta["orig_in_map"])
        else:
            self._reset_index_maps()

        raw_steering = meta.get("steering_vectors", {})
        self.steering_vectors = {}
        hidden_sz = getattr(llm._text_config(self.active_model), "hidden_size", None)
        for layer, entry in raw_steering.items():
            if not (isinstance(entry, dict) and "vector" in entry):
                continue
            vec = torch.tensor(entry["vector"], dtype=torch.float32).cpu().contiguous()
            if not torch.isfinite(vec).all():
                continue
            if layer in self.layer_names:
                _, out_d = get_layer_dims(get_module(self.active_model, layer))
                ok = vec.numel() == out_d
            else:
                try:
                    self.active_model.get_submodule(layer)
                    ok = vec.numel() > 0 and (hidden_sz is None or vec.numel() == int(hidden_sz))
                except AttributeError:
                    ok = False
            if ok:
                self.steering_vectors[layer] = {
                    "vector": vec,
                    "alpha": float(entry.get("alpha", 1.0)),
                    "label": str(entry.get("label", "concept")),
                    "mode": str(entry.get("mode", "add")),
                }

        self.precision_map = dict(meta.get("precision_map", {}))
        self._fp32_weight_backups = dict(backups)
        self.script_lines = list(script_lines) if script_lines else self._initial_script_lines()
        self.current_branch = branch_name
        self._install_hooks()
        return {
            "status": "checked_out",
            "branch": branch_name,
            "slices_count": len(self.slices),
            "extra_connections_count": len(self.extra_connections),
            "steering_count": len(self.steering_vectors),
        }

    def export_dormancy_state(self) -> Dict[str, Any]:
        return {
            "soft_muted": {
                k: torch.where(v == 0.0)[0].tolist() for k, v in self.soft_masks.items()
            },
            "dormancy_meta": copy.deepcopy(self.dormancy_meta),
        }

    def apply_preset(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.soft_masks.clear()
        self.dormancy_meta.clear()
        soft_muted = payload.get("soft_muted", {})
        applied = []
        for layer, idxs in soft_muted.items():
            if layer in self.layer_names and idxs:
                self.apply_dormancy(layer, "soft_mute", idxs)
                applied.append({"layer": layer, "muted_indices": idxs})
        self._install_hooks()
        return {"status": "preset_applied", "applied": applied}

    # -------------------- Semantic Zoom Graph API --------------------

    def get_graph(
        self,
        zoom: int = 0,
        node: Optional[str] = None,
        out_start: int = 0,
        out_count: int = 16,
        in_start: int = 0,
        in_count: int = 16,
    ) -> Dict[str, Any]:
        if zoom == 0:
            nodes, edges = [], []
            for idx, name in enumerate(self.layer_names):
                mod = get_module(self.active_model, name)
                in_d, out_d = get_layer_dims(mod)
                try:
                    base_mod = self._reference_module(name)
                    _, base_out_d = get_layer_dims(base_mod)
                except (AttributeError, KeyError, IndexError):
                    base_out_d = out_d
                if kinds.is_quantized_linear(mod):
                    param_count = in_d * out_d
                    sparsity = 0.0
                    mask = self.soft_masks.get(name)
                    soft_mask_bool = (
                        (mask == 0.0) if mask is not None else torch.zeros(out_d, dtype=torch.bool)
                    )
                    soft_muted = int(soft_mask_bool.sum().item())
                    hard_zeroed = 0
                    active_neurons = out_d - soft_muted
                else:
                    w = get_canonical_weight(mod)
                    param_count = sum(p.numel() for p in mod.parameters())
                    sparsity = float((w.abs() <= 1e-8).sum().item()) / max(1, w.numel())
                    mask = self.soft_masks.get(name)
                    hard_mask = (w.abs().sum(dim=1) <= 1e-8).cpu()
                    soft_mask_bool = (
                        (mask == 0.0) if mask is not None else torch.zeros(out_d, dtype=torch.bool)
                    )
                    soft_muted = int(soft_mask_bool.sum().item())
                    hard_zeroed = int(hard_mask.sum().item())
                    active_neurons = int((~(hard_mask | soft_mask_bool)).sum().item())

                nodes.append(
                    {
                        "id": name,
                        "type": mod.__class__.__name__,
                        "kind": kinds.layer_kind(mod),
                        "in_features": in_d,
                        "out_features": out_d,
                        "base_out_features": base_out_d,
                        "is_sliced": out_d < base_out_d,
                        "new_neurons": [i for i, o in enumerate(self.orig_out_map.get(name, [])) if o < 0],
                        "param_count": param_count,
                        "sparsity": round(sparsity, 4),
                        "soft_muted_neurons": soft_muted,
                        "hard_zero_neurons": hard_zeroed,
                        "soft_muted_edges": len(self.edge_soft_mutes.get(name, {})),
                        "active_neurons": active_neurons,
                        "paired_next_layer": self.paired_next.get(name),
                        "inserted": any(ins["name"] == name for ins in self.inserts),
                        "precision": self.precision_map.get(name, self._resolved_precision(mod)),
                    }
                )
                if idx > 0:
                    edges.append(
                        {"source": self.layer_names[idx - 1], "target": name, "kind": "base", "link": self.links.get(name)}
                    )
            for conn in self.extra_connections:
                edges.append(
                    {
                        "id": conn["id"],
                        "source": conn["source_layer"],
                        "target": conn["target_layer"],
                        "kind": f"extra_{conn['mode']}",
                        "alpha": conn["alpha"],
                    }
                )
            return {
                "zoom": 0,
                "model_id": self.model_id,
                "model_key": self.model_key,
                "arch_family": self.meta.get("arch_family"),
                "branch": self.current_branch,
                "total_params": sum(p.numel() for p in self.active_model.parameters()),
                "base_total_params": sum(p.numel() for p in self.base_model.parameters()),
                "extra_connections": self.extra_connections,
                "steering_vectors": self.list_steering_vectors(),
                "task": self.meta.get("task"),
                "input_shape": self.meta.get("input_shape"),
                "new_inputs": self.added_io()[0],
                "new_outputs": self.added_io()[1],
                "undo_depth": len(self.undo_stack),
                # ponytail: first 32 only; enough to pick from in the playground
                "samples": [
                    {"label": str(label), "values": values + [0.0] * self.added_io()[0]}
                    for label, values in zip(
                        self.meta.get("sample_labels", [])[:32],
                        self.meta["eval_inputs"][:32].flatten(1).tolist() if "eval_inputs" in self.meta else [],
                    )
                ],
                "nodes": nodes,
                "edges": edges,
            }

        if not node or node not in self.layer_names:
            raise ValueError(f"Zoom {zoom} requires a valid `node` layer name.")

        mod = get_module(self.active_model, node)
        w = get_canonical_weight(mod).detach().cpu().float()
        b = (
            mod.bias.detach().cpu().float()
            if isinstance(getattr(mod, "bias", None), torch.Tensor)  # LSTM/GRU: just a flag
            else None
        )
        out_d, in_d = w.shape
        mask = self.soft_masks.get(node)
        edge_mutes = self.edge_soft_mutes.get(node, {})

        if zoom == 1:
            max_side = 64
            row_step = max(1, (out_d + max_side - 1) // max_side)
            col_step = max(1, (in_d + max_side - 1) // max_side)
            arr = w.numpy()
            heatmap = [
                [
                    round(float(np.mean(arr[r : r + row_step, c : c + col_step])), 5)
                    for c in range(0, in_d, col_step)
                ]
                for r in range(0, out_d, row_step)
            ]
            return {
                "zoom": 1,
                "node": node,
                "shape": [out_d, in_d],
                "tile_stride": [row_step, col_step],
                "heatmap": heatmap,
                "stats": {
                    "min": round(float(w.min().item()), 5),
                    "max": round(float(w.max().item()), 5),
                    "mean": round(float(w.mean().item()), 5),
                    "std": round(float(w.std().item()), 5) if w.numel() > 1 else 0.0,
                    "l2_norm": round(float(w.norm().item()), 5),
                    "sparsity": round(float((w.abs() <= 1e-8).float().mean().item()), 4),
                },
                "bias_summary": (
                    {
                        "min": round(float(b.min().item()), 5),
                        "max": round(float(b.max().item()), 5),
                        "mean": round(float(b.mean().item()), 5),
                    }
                    if b is not None
                    else None
                ),
                "dormancy": self.dormancy_meta.get(node, {"mode": "active", "muted_indices": []}),
                "soft_muted_edges_count": len(edge_mutes),
                "activation_histogram": self._last_act_hist.get(node),
            }

        if zoom == 2:
            o_end = min(out_d, out_start + max(1, min(out_count, 64)))
            i_end = min(in_d, in_start + max(1, min(in_count, 64)))
            neurons, edges = [], []
            for o in range(out_start, o_end):
                is_soft = bool(mask is not None and mask[o].item() == 0.0)
                is_hard = bool(w[o, :].abs().sum().item() <= 1e-8)
                neurons.append(
                    {
                        "index": o,
                        "orig_index": self.orig_out_map[node][o],
                        "bias": round(float(b[o].item()), 6) if b is not None else None,
                        "status": (
                            "soft_mute"
                            if is_soft
                            else ("hard_zero" if is_hard else "active")
                        ),
                        "row_l2": round(float(w[o, :].norm().item()), 5),
                    }
                )
                for i in range(in_start, i_end):
                    val = float(w[o, i].item())
                    edges.append(
                        {
                            "out_idx": o,
                            "in_idx": i,
                            "weight": round(val, 6),
                            "is_zero": abs(val) <= 1e-8,
                            "is_neuron_muted": is_soft,
                            "is_edge_soft_muted": f"{o}:{i}" in edge_mutes,
                            **({} if (kinds.is_plain(mod) or kinds.is_quantized_linear(mod)) else {"kernel": kinds.kernel(mod, o, i)}),
                        }
                    )
            return {
                "zoom": 2,
                "node": node,
                "full_shape": [out_d, in_d],
                "window": {
                    "out_start": out_start,
                    "out_end": o_end,
                    "in_start": in_start,
                    "in_end": i_end,
                },
                "neurons": neurons,
                "edges": edges,
            }

        raise ValueError("zoom must be 0, 1, or 2.")


class SessionRegistry:
    def __init__(self, store: WorkspaceStore) -> None:
        self.store = store
        self.sessions: Dict[str, ModelSession] = {}

    def load(
        self,
        model_key: str,
        source_type: str = "builtin",
        model_id: Optional[str] = None,
        device: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        local_files_only: bool = False,
        gguf_file: Optional[str] = None,
        quantization: str = "auto",
        device_map: str = "single",
        subfolder: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> ModelSession:
        from pathlib import Path
        name_src = Path(model_key).stem if model_key.lower().endswith(".gguf") else model_key
        cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", name_src).lstrip("_-")[:64] or "model"
        resolved_id = model_id or cleaned
        resolved_dev = _auto_device(device)
        if resolved_dev == "cuda":
            self.make_gpu_room()
        session = ModelSession(
            model_id=resolved_id,
            model_key=model_key,
            source_type=source_type,
            device=resolved_dev,
            store=self.store,
            checkpoint_path=checkpoint_path,
            local_files_only=local_files_only,
            gguf_file=gguf_file,
            quantization=quantization,
            device_map=device_map,
            subfolder=subfolder,
            trust_remote_code=trust_remote_code,
        )
        self.sessions[resolved_id] = session
        return session

    def make_gpu_room(self, min_free_mb: int = 1200, exclude: Optional[str] = None) -> List[str]:
        """Moves idle non-quantized CUDA models to CPU until at least `min_free_mb` VRAM is free."""
        if not torch.cuda.is_available():
            return []
        offloaded: List[str] = []
        free_mb = torch.cuda.mem_get_info()[0] / (1024 * 1024)
        while free_mb < min_free_mb:
            candidates = [
                s for s in self.sessions.values()
                if s.model_id != exclude and s.device == "cuda"
                and not s.is_quantized and not s.is_offloaded and not s._offloaded_to_cpu
            ]
            if not candidates:
                break
            victim = min(candidates, key=lambda s: s._last_used)
            victim.active_model.to("cpu")
            victim._offloaded_to_cpu = True
            offloaded.append(victim.model_id)
            gc.collect()
            torch.cuda.empty_cache()
            free_mb = torch.cuda.mem_get_info()[0] / (1024 * 1024)
        return offloaded

    def ensure_on_device(self, session: ModelSession) -> None:
        """Marks a session recently used and moves it back to CUDA if it was auto-offloaded."""
        session._last_used = time.monotonic()
        if session._offloaded_to_cpu and session.device == "cuda" and torch.cuda.is_available():
            self.make_gpu_room(exclude=session.model_id)
            session.active_model.to("cuda")
            session._offloaded_to_cpu = False

    def get(self, model_id: str) -> ModelSession:
        if model_id not in self.sessions:
            raise KeyError(
                f"Model '{model_id}' is not loaded. Call POST /models/load first."
            )
        return self.sessions[model_id]

    def unload(self, model_id: str) -> None:
        session = self.get(model_id)
        session._clear_hooks()
        del self.sessions[model_id]
        del session
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def list_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "model_id": s.model_id,
                "model_key": s.model_key,
                "task": s.meta.get("task"),
                "arch_family": s.meta.get("arch_family"),
                "device": str(get_input_device(s.active_model)),
                "quantization": s.quantization,
                "branch": s.current_branch,
                "total_params": sum(p.numel() for p in s.active_model.parameters()),
                "capabilities": s.capabilities(),
            }
            for s in self.sessions.values()
        ]
