"""Native GGUF loader for Qwen3.5 hybrid DeltaNet+Attention models.

PyTorch `transformers` does not yet map `general.architecture == "qwen35"` in its
built-in GGUF loader. This reads weights and tokenizer metadata directly via `gguf`
and populates `Qwen3_5ForCausalLM` on CPU (ready for optional in-place 4-bit/8-bit
quantization before moving to CUDA).
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Int8CPULinear(nn.Module):
    """Compact per-row int8 linear layer for CPU-spilled blocks (~1 byte/param instead of 2 bytes BF16)."""

    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.out_features, self.in_features = int(qweight.shape[0]), int(qweight.shape[1])
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @classmethod
    def from_tensor(cls, w_fp: torch.Tensor, bias: Optional[torch.Tensor] = None) -> "_Int8CPULinear":
        wf = w_fp.detach().float()
        s = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(wf / s).clamp(-127, 127).to(torch.int8).contiguous()
        return cls(q, s.contiguous(), bias.detach().clone() if bias is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.qweight.float() * self.scale).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _field(reader: Any, key: str, default: Any = None) -> Any:
    f = reader.fields.get(key)
    if f is None or not f.data:
        return default
    parts = [f.parts[i] for i in f.data]
    if len(parts) == 1:
        p = parts[0]
        if hasattr(p, "tolist"):
            vals = p.tolist()
            if isinstance(vals, list) and len(vals) == 1:
                v = vals[0]
                return bytes(v).decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else v
            if isinstance(p.dtype.type(0), (bytes,)):
                return bytes(p).decode("utf-8", "replace")
            if p.dtype.kind in ("u", "i") and key.endswith(
                ("template", "name", "architecture", "model", "pre", "type")
            ):
                return bytes(p).decode("utf-8", "replace")
            return vals
        return p
    # Array field (e.g. strings or ints)
    out = []
    for p in parts:
        if hasattr(p, "dtype") and p.dtype.kind == "u" and p.dtype.itemsize == 1:
            out.append(bytes(p).decode("utf-8", "replace"))
        elif hasattr(p, "tolist"):
            v = p.tolist()
            out.append(v[0] if isinstance(v, list) and len(v) == 1 else v)
        else:
            out.append(p)
    return out


def _build_tokenizer(reader: Any) -> Any:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokens = _field(reader, "tokenizer.ggml.tokens")
    if not tokens or not isinstance(tokens, list):
        raise ValueError("GGUF file is missing tokenizer.ggml.tokens metadata.")
    vocab = {t: i for i, t in enumerate(tokens)}
    merges_raw = _field(reader, "tokenizer.ggml.merges") or []
    merges: List[Tuple[str, str]] = []
    for m in merges_raw:
        if isinstance(m, str) and " " in m:
            a, b = m.split(" ", 1)
            merges.append((a, b))

    ggml_model = str(_field(reader, "tokenizer.ggml.model", "")).lower()
    unk_id = _field(reader, "tokenizer.ggml.unknown_token_id")
    unk_str = tokens[unk_id] if isinstance(unk_id, int) and 0 <= unk_id < len(tokens) else None
    if merges:
        tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=unk_str, ignore_merges=True))
        if ggml_model in ("gpt2", "bpe", ""):
            tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tk.decoder = decoders.ByteLevel()
    else:
        tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token=unk_str or tokens[0]))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()

    bos_id = _field(reader, "tokenizer.ggml.bos_token_id")
    eos_id = _field(reader, "tokenizer.ggml.eos_token_id")
    pad_id = _field(reader, "tokenizer.ggml.padding_token_id")

    def _tok_str(idx: Any) -> Optional[str]:
        if isinstance(idx, int) and 0 <= idx < len(tokens):
            return tokens[idx]
        return None

    kwargs: Dict[str, Any] = {"tokenizer_object": tk}
    if _tok_str(bos_id) is not None:
        kwargs["bos_token"] = _tok_str(bos_id)
    if _tok_str(eos_id) is not None:
        kwargs["eos_token"] = _tok_str(eos_id)
    if _tok_str(pad_id) is not None:
        kwargs["pad_token"] = _tok_str(pad_id)
    if _tok_str(unk_id) is not None:
        kwargs["unk_token"] = _tok_str(unk_id)

    tok = PreTrainedTokenizerFast(**kwargs)
    chat_tmpl = _field(reader, "tokenizer.chat_template")
    if isinstance(chat_tmpl, str) and chat_tmpl.strip():
        tok.chat_template = chat_tmpl
    if tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def _resolve_gguf_path(repo_or_path: str, gguf_file: str, local_files_only: bool) -> Path:
    candidate = Path(repo_or_path) / gguf_file
    if candidate.is_file():
        return candidate
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_or_path, gguf_file, local_files_only=local_files_only))


def peek_gguf_arch(repo_or_path: str, gguf_file: str, local_files_only: bool) -> Optional[str]:
    try:
        import gguf

        path = _resolve_gguf_path(repo_or_path, gguf_file, local_files_only)
        reader = gguf.GGUFReader(str(path), mode="r")
        arch = _field(reader, "general.architecture")
        return str(arch).lower() if arch is not None else None
    except Exception:
        return None


def load_qwen35_gguf(
    repo_or_path: str,
    gguf_file: str,
    local_files_only: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    quantization: Optional[str] = None,
    device: str = "cpu",
    device_map: str = "single",
    _gpu_block_budget: Optional[int] = None,
) -> Tuple[nn.Module, Any, Optional[str]]:
    """Streams a Qwen3.5 GGUF file onto a meta-device `Qwen3_5ForCausalLM` (direct int4/int8 on CUDA)."""
    import gc
    import math
    import gguf
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    path = _resolve_gguf_path(repo_or_path, gguf_file, local_files_only)
    reader = gguf.GGUFReader(str(path), mode="r")
    arch = str(_field(reader, "general.architecture", "")).lower()
    if arch != "qwen35":
        raise ValueError(f"Expected GGUF general.architecture='qwen35', got '{arch}'.")

    tensors = {t.name: t for t in reader.tensors}
    n_layers = int(_field(reader, "qwen35.block_count"))
    hidden = int(_field(reader, "qwen35.embedding_length"))
    intermediate = int(_field(reader, "qwen35.feed_forward_length"))
    n_heads = int(_field(reader, "qwen35.attention.head_count"))
    n_kv = int(_field(reader, "qwen35.attention.head_count_kv", n_heads))
    head_dim = int(_field(reader, "qwen35.attention.key_length", hidden // n_heads))
    rms_eps = float(_field(reader, "qwen35.attention.layer_norm_rms_epsilon", 1e-6))
    ctx = int(_field(reader, "qwen35.context_length", 32768))
    rope_base = float(_field(reader, "qwen35.rope.freq_base", 10000000.0))
    rope_dim = _field(reader, "qwen35.rope.dimension_count")
    partial_rotary = (float(rope_dim) / float(head_dim)) if rope_dim else 0.25

    conv_k = int(_field(reader, "qwen35.ssm.conv_kernel", 4))
    key_dim = int(_field(reader, "qwen35.ssm.state_size", 128))
    n_key_heads = int(_field(reader, "qwen35.ssm.group_count", 16))
    n_val_heads = int(_field(reader, "qwen35.ssm.time_step_rank", n_key_heads))
    ssm_inner = int(_field(reader, "qwen35.ssm.inner_size", n_val_heads * key_dim))
    val_dim = ssm_inner // max(1, n_val_heads)

    layer_types = [
        "full_attention" if f"blk.{i}.attn_q.weight" in tensors else "linear_attention"
        for i in range(n_layers)
    ]

    tok = _build_tokenizer(reader)
    emb_tensor = tensors.get("token_embd.weight")
    vocab_size = int(emb_tensor.shape[-1]) if emb_tensor is not None else len(tok)

    resolved_q: Optional[str] = quantization if quantization in ("int4", "int8") else None
    if resolved_q is None and quantization == "auto" and str(device).startswith("cuda") and torch.cuda.is_available():
        est_bytes = sum(math.prod(int(x) for x in t.shape) * (2 if dtype == torch.bfloat16 else 4) for t in reader.tensors)
        if est_bytes > 0.60 * torch.cuda.mem_get_info()[0]:
            resolved_q = "int4"

    stream_cuda = resolved_q in ("int4", "int8") and str(device).startswith("cuda") and torch.cuda.is_available()
    allow_spill = stream_cuda and device_map == "auto"
    offload_io = False
    if allow_spill:
        free_vram = torch.cuda.mem_get_info()[0]
        io_elems = sum(math.prod(int(x) for x in t.shape) for t in reader.tensors if t.name in ("token_embd.weight", "output.weight"))
        body_elems = sum(math.prod(int(x) for x in t.shape) for t in reader.tensors if t.name not in ("token_embd.weight", "output.weight"))
        offload_io = (io_elems * 2 + body_elems * 0.6 > 0.85 * free_vram) or (_gpu_block_budget is not None)
    target_dev = "cuda:0" if stream_cuda else "cpu"
    io_dev = "cpu" if offload_io else target_dev
    compute_dt = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if stream_cuda else dtype

    cfg = Qwen3_5TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        rms_norm_eps=rms_eps,
        max_position_embeddings=ctx,
        rope_parameters={"rope_theta": rope_base, "partial_rotary_factor": partial_rotary, "rope_type": "default"},
        linear_conv_kernel_dim=conv_k,
        linear_key_head_dim=key_dim,
        linear_value_head_dim=val_dim,
        linear_num_key_heads=n_key_heads,
        linear_num_value_heads=n_val_heads,
        layer_types=layer_types,
        tie_word_embeddings="output.weight" not in tensors,
    )
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(io_dev)

    bnb = None
    if stream_cuda:
        import bitsandbytes as bnb

    def _get(name: str) -> Optional[torch.Tensor]:
        t = tensors.get(name)
        if t is None:
            return None
        arr = gguf.dequantize(t.data, t.tensor_type)
        if not arr.flags.writeable:
            arr = arr.copy()
        out = torch.from_numpy(arr).to(dtype=compute_dt)
        del arr
        return out

    def _put(dst: str, val: Optional[torch.Tensor], dev_override: Optional[str] = None) -> None:
        if val is None:
            return
        owner_name, _, attr = dst.rpartition(".")
        try:
            owner = model.get_submodule(owner_name) if owner_name else model
        except AttributeError:
            return
        if attr not in owner._parameters:
            return
        target = owner._parameters[attr]
        if target.shape != val.shape:
            # Handle 2D GGUF ssm_conv1d -> (D, 1, K)
            if val.ndim == 2 and target.ndim == 3 and target.shape[1] == 1:
                if val.shape == (target.shape[0], target.shape[2]):
                    val = val.unsqueeze(1)
                elif val.shape == (target.shape[2], target.shape[0]):
                    val = val.T.unsqueeze(1)
        if target.shape != val.shape:
            raise ValueError(
                f"GGUF shape mismatch for '{dst}': expected {tuple(target.shape)}, got {tuple(val.shape)}."
            )
        put_dev = dev_override or target_dev
        use_q = stream_cuda and put_dev.startswith("cuda")
        use_cpu_i8 = offload_io and put_dev == "cpu" and attr == "weight" and isinstance(owner, nn.Linear)
        if use_cpu_i8:
            has_bias = owner.bias is not None and owner.bias.device.type != "meta"
            qmod_cpu = _Int8CPULinear.from_tensor(val, owner.bias.data if has_bias else None)
            parent_name, _, leaf = owner_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, qmod_cpu)
            del val
            return
        if use_q and attr == "weight" and isinstance(owner, nn.Linear) and owner_name != "lm_head":
            has_bias = owner.bias is not None and owner.bias.device.type != "meta"
            if resolved_q == "int4":
                qmod: nn.Module = bnb.nn.Linear4bit(
                    owner.in_features, owner.out_features, bias=has_bias,
                    compute_dtype=compute_dt, compress_statistics=True, quant_type="nf4",
                )
                qmod.weight = bnb.nn.Params4bit(
                    val.to(compute_dt).cpu(),
                    requires_grad=False, compress_statistics=True, quant_type="nf4",
                )
            else:
                qmod = bnb.nn.Linear8bitLt(
                    owner.in_features, owner.out_features, bias=has_bias, has_fp16_weights=False,
                )
                qmod.weight = bnb.nn.Int8Params(
                    val.to(torch.float16).cpu(),
                    requires_grad=False, has_fp16_weights=False,
                )
            if has_bias:
                qmod.bias = nn.Parameter(owner.bias.data.to(compute_dt).cpu(), requires_grad=False)
            parent_name, _, leaf = owner_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, qmod.to(put_dev))
            del val
            return
        owner._parameters[attr] = nn.Parameter(val.to(device=put_dev, dtype=compute_dt), requires_grad=False)
        del val

    def _get_norm0(name: str) -> Optional[torch.Tensor]:
        # Qwen3_5RMSNorm uses (1 + w), while llama.cpp stores the already-shifted (1 + w) tensor.
        val = _get(name)
        return (val.float() - 1.0).to(dtype=compute_dt) if val is not None else None

    v_ratio = n_val_heads // max(1, n_key_heads)

    def _ungroup_v_rows(t: Optional[torch.Tensor], per_head: int) -> Optional[torch.Tensor]:
        # llama.cpp stores GatedDeltaNet V-heads in tiled (r, n_key_heads) order; HF uses grouped (n_key_heads, r).
        if t is None or v_ratio <= 1:
            return t
        return t.reshape(v_ratio, n_key_heads, per_head, *t.shape[1:]).transpose(0, 1).reshape(t.shape).contiguous()

    def _ungroup_v_cols(t: Optional[torch.Tensor], per_head: int) -> Optional[torch.Tensor]:
        if t is None or v_ratio <= 1:
            return t
        return t.reshape(t.shape[0], v_ratio, n_key_heads, per_head).transpose(1, 2).reshape(t.shape).contiguous()

    def _ungroup_qkv(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None or v_ratio <= 1:
            return t
        qk_dim = 2 * n_key_heads * key_dim
        v_part = _ungroup_v_rows(t[qk_dim:], val_dim)
        return torch.cat([t[:qk_dim], v_part], dim=0).contiguous()

    _put("model.embed_tokens.weight", _get("token_embd.weight"), io_dev)
    _put("model.norm.weight", _get_norm0("output_norm.weight"), io_dev)
    if "output.weight" in tensors:
        _put("lm_head.weight", _get("output.weight"), io_dev)
    else:
        model.lm_head.weight = model.model.embed_tokens.weight

    block_devices: Dict[int, str] = {}
    spilled = False

    for i in range(n_layers):
        block_dev = target_dev
        if allow_spill:
            over_budget = _gpu_block_budget is not None and i >= _gpu_block_budget
            low_vram = torch.cuda.mem_get_info()[0] < 750 * 1024 * 1024
            if spilled or over_budget or low_vram:
                block_dev = "cpu"
                spilled = True
        block_devices[i] = block_dev
        p = f"blk.{i}"
        d = f"model.layers.{i}"
        _put(f"{d}.input_layernorm.weight", _get_norm0(f"{p}.attn_norm.weight"), block_dev)
        _put(f"{d}.post_attention_layernorm.weight", _get_norm0(f"{p}.post_attention_norm.weight"), block_dev)
        _put(f"{d}.mlp.gate_proj.weight", _get(f"{p}.ffn_gate.weight"), block_dev)
        _put(f"{d}.mlp.up_proj.weight", _get(f"{p}.ffn_up.weight"), block_dev)
        _put(f"{d}.mlp.down_proj.weight", _get(f"{p}.ffn_down.weight"), block_dev)
        if layer_types[i] == "full_attention":
            _put(f"{d}.self_attn.q_proj.weight", _get(f"{p}.attn_q.weight"), block_dev)
            _put(f"{d}.self_attn.k_proj.weight", _get(f"{p}.attn_k.weight"), block_dev)
            _put(f"{d}.self_attn.v_proj.weight", _get(f"{p}.attn_v.weight"), block_dev)
            _put(f"{d}.self_attn.o_proj.weight", _get(f"{p}.attn_output.weight"), block_dev)
            _put(f"{d}.self_attn.q_norm.weight", _get_norm0(f"{p}.attn_q_norm.weight"), block_dev)
            _put(f"{d}.self_attn.k_norm.weight", _get_norm0(f"{p}.attn_k_norm.weight"), block_dev)
        else:
            _put(f"{d}.linear_attn.in_proj_qkv.weight", _ungroup_qkv(_get(f"{p}.attn_qkv.weight")), block_dev)
            _put(f"{d}.linear_attn.in_proj_z.weight", _ungroup_v_rows(_get(f"{p}.attn_gate.weight"), val_dim), block_dev)
            _put(f"{d}.linear_attn.out_proj.weight", _ungroup_v_cols(_get(f"{p}.ssm_out.weight"), val_dim), block_dev)
            _put(f"{d}.linear_attn.in_proj_b.weight", _ungroup_v_rows(_get(f"{p}.ssm_beta.weight"), 1), block_dev)
            _put(f"{d}.linear_attn.in_proj_a.weight", _ungroup_v_rows(_get(f"{p}.ssm_alpha.weight"), 1), block_dev)
            _put(f"{d}.linear_attn.conv1d.weight", _ungroup_qkv(_get(f"{p}.ssm_conv1d.weight")), block_dev)
            _put(f"{d}.linear_attn.norm.weight", _get(f"{p}.ssm_norm.weight"), block_dev)
            dt = _get(f"{p}.ssm_dt.bias")
            if dt is None:
                dt = _get(f"{p}.ssm_dt")
            _put(f"{d}.linear_attn.dt_bias", _ungroup_v_rows(dt, 1), block_dev)
            ssm_a = _get(f"{p}.ssm_a")
            if ssm_a is not None:
                # llama.cpp stores -exp(A_log); convert back to A_log when strictly negative.
                if bool((ssm_a.float() < 0).all().item()):
                    ssm_a = torch.log((-ssm_a.float()).clamp_min(1e-8)).to(dtype=compute_dt)
                _put(f"{d}.linear_attn.A_log", _ungroup_v_rows(ssm_a, 1), block_dev)
        if block_dev == "cpu":
            gc.collect()

    if spilled or offload_io:
        def _move_obj(obj: Any, dev: str) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj if str(obj.device) == dev else obj.to(dev)
            if isinstance(obj, tuple):
                return tuple(_move_obj(x, dev) for x in obj)
            if isinstance(obj, list):
                return [_move_obj(x, dev) for x in obj]
            if isinstance(obj, dict):
                return {k: _move_obj(v, dev) for k, v in obj.items()}
            return obj

        def _make_dev_hook(dev: str):
            def _pre(_m: nn.Module, args: Any, kwargs: Any):
                return _move_obj(args, dev), _move_obj(kwargs, dev)
            return _pre

        for i, bdev in block_devices.items():
            model.model.layers[i].register_forward_pre_hook(_make_dev_hook(bdev), with_kwargs=True)
        model.model.norm.register_forward_pre_hook(_make_dev_hook(io_dev), with_kwargs=True)
        io_tag: Any = "cpu" if offload_io else 0
        model.hf_device_map = {
            "model.embed_tokens": io_tag,
            **{f"model.layers.{i}": (0 if d.startswith("cuda") else "cpu") for i, d in block_devices.items()},
            "model.norm": io_tag,
            "lm_head": io_tag,
        }

    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if meta_left or meta_bufs:
        raise RuntimeError(f"Unmaterialized meta tensors in Qwen3.5 GGUF: params={meta_left}, bufs={meta_bufs}")
    model.eval()
    gc.collect()
    if stream_cuda:
        torch.cuda.empty_cache()
    return model, tok, resolved_q
