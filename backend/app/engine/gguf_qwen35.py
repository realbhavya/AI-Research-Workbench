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
) -> Tuple[nn.Module, Any]:
    """Loads a Qwen3.5 GGUF file into a `Qwen3_5ForCausalLM` on CPU."""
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
    model = Qwen3_5ForCausalLM(cfg).to(dtype=dtype)

    def _get(name: str) -> Optional[torch.Tensor]:
        t = tensors.get(name)
        if t is None:
            return None
        arr = gguf.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(arr.copy()).to(dtype=dtype)

    state = model.state_dict()

    def _put(dst: str, val: Optional[torch.Tensor]) -> None:
        if val is None or dst not in state:
            return
        if state[dst].shape != val.shape:
            # Handle 2D GGUF ssm_conv1d -> (D, 1, K)
            if val.ndim == 2 and state[dst].ndim == 3 and state[dst].shape[1] == 1:
                if val.shape == (state[dst].shape[0], state[dst].shape[2]):
                    val = val.unsqueeze(1)
                elif val.shape == (state[dst].shape[2], state[dst].shape[0]):
                    val = val.T.unsqueeze(1)
        if state[dst].shape != val.shape:
            raise ValueError(
                f"GGUF shape mismatch for '{dst}': expected {tuple(state[dst].shape)}, got {tuple(val.shape)}."
            )
        state[dst] = val.to(dtype=state[dst].dtype)

    def _get_norm0(name: str) -> Optional[torch.Tensor]:
        # Qwen3_5RMSNorm uses (1 + w), while llama.cpp stores the already-shifted (1 + w) tensor.
        val = _get(name)
        return (val.float() - 1.0).to(dtype=dtype) if val is not None else None

    _put("model.embed_tokens.weight", _get("token_embd.weight"))
    _put("model.norm.weight", _get_norm0("output_norm.weight"))
    if "output.weight" in tensors:
        _put("lm_head.weight", _get("output.weight"))
    elif "model.embed_tokens.weight" in state and "lm_head.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]

    for i in range(n_layers):
        p = f"blk.{i}"
        d = f"model.layers.{i}"
        _put(f"{d}.input_layernorm.weight", _get_norm0(f"{p}.attn_norm.weight"))
        _put(f"{d}.post_attention_layernorm.weight", _get_norm0(f"{p}.post_attention_norm.weight"))
        _put(f"{d}.mlp.gate_proj.weight", _get(f"{p}.ffn_gate.weight"))
        _put(f"{d}.mlp.up_proj.weight", _get(f"{p}.ffn_up.weight"))
        _put(f"{d}.mlp.down_proj.weight", _get(f"{p}.ffn_down.weight"))
        if layer_types[i] == "full_attention":
            _put(f"{d}.self_attn.q_proj.weight", _get(f"{p}.attn_q.weight"))
            _put(f"{d}.self_attn.k_proj.weight", _get(f"{p}.attn_k.weight"))
            _put(f"{d}.self_attn.v_proj.weight", _get(f"{p}.attn_v.weight"))
            _put(f"{d}.self_attn.o_proj.weight", _get(f"{p}.attn_output.weight"))
            _put(f"{d}.self_attn.q_norm.weight", _get_norm0(f"{p}.attn_q_norm.weight"))
            _put(f"{d}.self_attn.k_norm.weight", _get_norm0(f"{p}.attn_k_norm.weight"))
        else:
            _put(f"{d}.linear_attn.in_proj_qkv.weight", _get(f"{p}.attn_qkv.weight"))
            _put(f"{d}.linear_attn.in_proj_z.weight", _get(f"{p}.attn_gate.weight"))
            _put(f"{d}.linear_attn.out_proj.weight", _get(f"{p}.ssm_out.weight"))
            _put(f"{d}.linear_attn.in_proj_b.weight", _get(f"{p}.ssm_beta.weight"))
            _put(f"{d}.linear_attn.in_proj_a.weight", _get(f"{p}.ssm_alpha.weight"))
            _put(f"{d}.linear_attn.conv1d.weight", _get(f"{p}.ssm_conv1d.weight"))
            _put(f"{d}.linear_attn.norm.weight", _get(f"{p}.ssm_norm.weight"))
            dt = _get(f"{p}.ssm_dt.bias")
            if dt is None:
                dt = _get(f"{p}.ssm_dt")
            _put(f"{d}.linear_attn.dt_bias", dt)
            ssm_a = _get(f"{p}.ssm_a")
            if ssm_a is not None:
                # llama.cpp stores -exp(A_log); convert back to A_log when strictly negative.
                if bool((ssm_a.float() < 0).all().item()):
                    ssm_a = torch.log((-ssm_a.float()).clamp_min(1e-8)).to(dtype=dtype)
                _put(f"{d}.linear_attn.A_log", ssm_a)

    model.load_state_dict(state, strict=False)
    model.eval()
    return model, tok
