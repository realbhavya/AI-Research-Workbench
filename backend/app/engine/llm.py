"""Attention heads, whole blocks and added parts of a Transformer language model.

Everything is a run-time hook, like the arrow controls in links.py: the model's own weights and
layer names never change.
`edits` is {block number (str): {"skip": bool, "heads": {head number (str): scale},
"attn_off": bool, "mlp_off": bool, "norm_off": [names], "activation": name}}; all optional.
`additions` is [{"id", "type", "block", "strength", "seed"}]; each part lives beside the model.
A "replace" part also has "target" ("attn" or "mlp") and "using" ("lstm", "gru" or "code");
its strength blends from the original (0) to the replacement (1). Code parts carry "code".
Only torch is imported here: exported packages ship a copy of this file.
"""
import copy
from typing import Any, Dict, List, NamedTuple, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION = ("attn", "self_attn", "attention")
OUTPUT_PROJECTION = ("c_proj", "o_proj", "out_proj", "dense")
MAX_TOKENS = 512
ACTIVATIONS = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu, "tanh": torch.tanh, "none": lambda x: x}


class Block(NamedTuple):
    name: str
    module: nn.Module
    proj_name: str
    proj: nn.Module
    heads: int
    attention: nn.Module


def find_blocks(model: nn.Module) -> List[Block]:
    """The repeated attention blocks of GPT-2, Llama, GPT-NeoX, OPT and models built like them."""
    cfg = getattr(model, "config", None)
    heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None)
    best: List[Block] = []
    for name, stack in model.named_modules():
        if not heads or not isinstance(stack, nn.ModuleList) or len(stack) <= len(best):
            continue
        found = []
        for i, block in enumerate(stack):
            for attn_name in ATTENTION:
                attn = getattr(block, attn_name, None)
                proj_name = next((p for p in OUTPUT_PROJECTION if isinstance(getattr(attn, p, None), nn.Module)), None)
                if proj_name:
                    found.append(Block(f"{name}.{i}", block, f"{name}.{i}.{attn_name}.{proj_name}",
                                       getattr(attn, proj_name), int(heads), attn))
                    break
        if len(found) == len(stack):
            best = found
    if not best:
        raise ValueError("Heads and blocks are only available for Transformer language models.")
    return best


def set_layout(model: nn.Module, order: List[int]) -> None:
    """Rebuilds the block stack in place: block `order[n]` ends up in position n.
    Leaving a number out deletes that block; repeating one adds a copy."""
    stack_name = find_blocks(model)[0].name.rsplit(".", 1)[0]
    stack = model.get_submodule(stack_name)
    if not order or any(not 0 <= i < len(stack) for i in order):
        raise ValueError(f"Block numbers go from 0 to {len(stack) - 1}, and at least one block must remain.")
    new = [copy.deepcopy(stack[i]) if i in order[:n] else stack[i] for n, i in enumerate(order)]
    parent, _, leaf = stack_name.rpartition(".")
    setattr(model.get_submodule(parent), leaf, nn.ModuleList(new).train(model.training))
    for n, block in enumerate(new):
        for module in block.modules():
            if hasattr(module, "layer_idx"):
                module.layer_idx = n
    types = getattr(model.config, "layer_types", None)
    model.config.num_hidden_layers = len(new)
    if types:
        model.config.layer_types = [types[i] for i in order]


def context_length(model: nn.Module) -> int:
    return int(getattr(model.config, "max_position_embeddings", None) or 1_000_000)


def sizes(model: nn.Module) -> Dict[str, int]:
    cfg = model.config
    mlp = getattr(cfg, "intermediate_size", None) or getattr(cfg, "n_inner", None) or 4 * cfg.hidden_size
    return {"context": context_length(model), "hidden": int(cfg.hidden_size),
            "heads": int(cfg.num_attention_heads), "mlp": int(mlp), "vocab": int(cfg.vocab_size)}


def resize(model: nn.Module, op: Dict[str, Any]) -> None:
    """Rebuilds the model with new sizes, in place, copying every weight that still fits.
    `op` may set context, hidden, heads, mlp and vocab. New entries are random but seeded, so
    replaying the same change gives the same model.

    ponytail: weights are copied by position, which scrambles heads when the width or head count
    changes; the result needs retraining either way.
    """
    cfg = copy.deepcopy(model.config)
    if "context" in op:
        cfg.max_position_embeddings = op["context"]
    hidden = op.get("hidden", cfg.hidden_size)
    heads = op.get("heads", cfg.num_attention_heads)
    if "hidden" in op or "heads" in op:
        if "mlp" not in op and getattr(cfg, "intermediate_size", None):
            cfg.intermediate_size = max(1, round(cfg.intermediate_size * hidden / cfg.hidden_size))
        cfg.hidden_size, cfg.num_attention_heads = hidden, heads
        if getattr(cfg, "head_dim", None):
            cfg.head_dim = hidden // heads
        groups = getattr(cfg, "num_key_value_heads", None)
        if groups:
            cfg.num_key_value_heads = next(g for g in range(min(groups, heads), 0, -1) if heads % g == 0)
    if "mlp" in op:
        setattr(cfg, "intermediate_size" if getattr(cfg, "intermediate_size", None) else "n_inner", op["mlp"])
    if "vocab" in op:
        cfg.vocab_size = op["vocab"]

    old = next(model.parameters())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        new = type(model)(cfg)
    state = new.state_dict()
    for name, value in model.state_dict().items():
        if name in state:
            fits = tuple(slice(0, min(a, b)) for a, b in zip(value.shape, state[name].shape))
            state[name][fits] = value[fits].to(state[name])
            # A new word starts as the average word. Left random, it can outscore every real
            # one (GPT-2 then says nothing else).
            words = model.config.vocab_size
            if value.ndim == 2 and value.shape[0] == words < state[name].shape[0] and value.shape[1] == state[name].shape[1]:
                state[name][words:] = value.float().mean(0).to(state[name])
    new.load_state_dict(state)
    new.generation_config = getattr(model, "generation_config", None)
    new.to(old.device, old.dtype).train(model.training)
    model.__dict__.clear()
    model.__dict__.update(new.__dict__)


def head_width(block: Block) -> int:
    w = block.proj.weight
    inputs = w.shape[0] if block.proj.__class__.__name__ == "Conv1D" else w.shape[1]
    return inputs // block.heads


def scale_heads(width: int, scales: Dict[str, float]):
    """Pre-hook on the output projection, whose input is the heads side by side."""
    def _hook(_mod: nn.Module, inp: Any) -> Any:
        x = inp[0].clone()
        for head, scale in scales.items():
            x[..., int(head) * width:(int(head) + 1) * width] *= scale
        return (x,) + inp[1:]

    return _hook


def skip_block(_mod: nn.Module, args: Any, kwargs: Any, out: Any) -> Any:
    hidden = args[0] if args else kwargs["hidden_states"]
    return (hidden,) + out[1:] if isinstance(out, tuple) else hidden


def norm_names(block: Block) -> List[str]:
    return [name for name, mod in block.module.named_children() if "Norm" in type(mod).__name__]


def mlp_of(block: Block) -> Any:
    mlp = getattr(block.module, "mlp", None)
    return mlp if isinstance(mlp, nn.Module) else None


def activation_of(block: Block) -> Any:
    """The MLP's activation module, or None if it isn't one that can be swapped."""
    return next((m for n in ("act", "act_fn", "activation_fn")
                 if isinstance(m := getattr(mlp_of(block), n, None), nn.Module)), None)


def _silence(_mod: nn.Module, _inp: Any, out: Any) -> Any:
    return _with_first(out, torch.zeros_like(_first(out)))


def _let_through(_mod: nn.Module, inp: Any, _out: Any) -> Any:
    return inp[0]


def _instead(fn: Any):
    return lambda _mod, inp, _out: fn(inp[0])


def install(
    model: nn.Module, edits: Dict[str, Any], additions: List[Dict[str, Any]] = (), parts: Dict[str, nn.Module] = None
) -> List[Any]:
    if not edits and not additions:
        return []
    blocks = find_blocks(model)
    handles = []
    for key, edit in edits.items():
        block = blocks[int(key)]
        if edit.get("heads"):
            handles.append(block.proj.register_forward_pre_hook(scale_heads(head_width(block), edit["heads"])))
        if edit.get("skip"):
            handles.append(block.module.register_forward_hook(skip_block, with_kwargs=True))
        if edit.get("attn_off"):
            handles.append(block.attention.register_forward_hook(_silence))
        if edit.get("mlp_off"):
            handles.append(mlp_of(block).register_forward_hook(_silence))
        for name in edit.get("norm_off", []):
            handles.append(getattr(block.module, name).register_forward_hook(_let_through))
        if edit.get("activation"):
            handles.append(activation_of(block).register_forward_hook(_instead(ACTIVATIONS[edit["activation"]])))
    # Registered after skips, so a part added to a skipped block still runs.
    for spec in additions:
        part, strength = parts[spec["id"]], spec["strength"]
        if spec["type"] == "lora":
            for name, target in _lora_targets(blocks):
                handles.append(target.register_forward_hook(_add_on(part.pairs[name], strength)))
            continue
        block = blocks[spec["block"]]
        if spec["type"] == "replace":
            handles.append(target_of(block, spec["target"]).register_forward_hook(
                _replaced(part, strength), with_kwargs=True))
        elif spec["type"] == "head":
            handles.append(block.attention.register_forward_hook(_beside_attention(part, strength), with_kwargs=True))
        else:
            run = _copied_block if spec["type"] == "block" else _side_branch
            handles.append(block.module.register_forward_hook(run(part, strength), with_kwargs=True))
    return handles


# ---------------------------------------------------------------- added parts

def _first(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def _with_first(out: Any, hidden: torch.Tensor) -> Any:
    return (hidden,) + out[1:] if isinstance(out, tuple) else hidden


def _copied_block(part: nn.Module, strength: float):
    def _hook(_mod: nn.Module, args: Any, kwargs: Any, out: Any) -> Any:
        hidden = _first(out)
        # The copy must not see the text cache: the original block has already written to it.
        # It arrives by position or by name depending on the model, so look for the object.
        def clean(v: Any) -> Any:
            return None if hasattr(v, "get_seq_length") else v

        rest = tuple(clean(a) for a in args[1:])
        kwargs = {k: clean(v) for k, v in kwargs.items()}
        if "use_cache" in kwargs:
            kwargs["use_cache"] = False
        if not args:
            kwargs.pop("hidden_states", None)
        after = _first(part(hidden, *rest, **kwargs))
        return _with_first(out, hidden + strength * (after - hidden))

    return _hook


def _side_branch(part: nn.Module, strength: float):
    def _hook(_mod: nn.Module, _args: Any, _kwargs: Any, out: Any) -> Any:
        hidden = _first(out)
        return _with_first(out, hidden + strength * part(hidden))

    return _hook


def _beside_attention(part: nn.Module, strength: float):
    def _hook(_mod: nn.Module, args: Any, kwargs: Any, out: Any) -> Any:
        x = args[0] if args else kwargs["hidden_states"]
        return _with_first(out, _first(out) + strength * part(x))

    return _hook


def target_of(block: Block, target: str) -> nn.Module:
    module = block.attention if target == "attn" else mlp_of(block) if target == "mlp" else None
    if module is None:
        raise ValueError("Replace 'attn' or 'mlp'; this model family may not keep a separate MLP module.")
    return module


def _replaced(part: nn.Module, strength: float):
    def _hook(_mod: nn.Module, args: Any, kwargs: Any, out: Any) -> Any:
        if not strength:
            return out
        x = args[0] if args else kwargs["hidden_states"]
        return _with_first(out, _first(out) + strength * (part(x) - _first(out)))

    return _hook


def load_code(spec: Dict[str, Any], width: int) -> nn.Module:
    """Builds a part from your own code. The workbench sets this to its restricted loader and
    an exported package to a plain import, so this file never runs text as code itself."""
    raise ValueError("Running your own code isn't set up here.")


def _lora_targets(blocks: List[Block]) -> List[Tuple[str, nn.Module]]:
    """Where the add-on weights sit: each block's attention output and MLP. Neither ever
    changes size, so widening or adding heads later doesn't break a trained add-on."""
    targets = []
    for i, block in enumerate(blocks):
        targets.append((f"{i}_attn", block.proj))
        if isinstance(getattr(block.module, "mlp", None), nn.Module):
            targets.append((f"{i}_mlp", block.module.mlp))
    return targets


def _add_on(pair: nn.Module, strength: float):
    def _hook(_mod: nn.Module, inp: Any, out: torch.Tensor) -> torch.Tensor:
        return out + strength * pair(inp[0])

    return _hook


class Lora(nn.Module):
    """Small low-rank weights added beside existing layers; they start doing nothing."""

    def __init__(self, sizes: Dict[str, Tuple[int, int]], rank: int = 4) -> None:
        super().__init__()
        self.pairs = nn.ModuleDict()
        for name, (n_in, n_out) in sizes.items():
            self.pairs[name] = nn.Sequential(nn.Linear(n_in, rank, bias=False), nn.Linear(rank, n_out, bias=False))
            _zero(self.pairs[name][1])


class ExtraHead(nn.Module):
    """One more attention head reading what the block's attention reads. Its output starts at zero."""

    def __init__(self, width: int, size: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(width, 3 * size)
        self.out = nn.Linear(size, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True))


class Adapter(nn.Module):
    def __init__(self, width: int, size: int) -> None:
        super().__init__()
        self.down = nn.Linear(width, size)
        self.up = nn.Linear(size, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(x)))


class Recurrent(nn.Module):
    """An LSTM or GRU reading along the text, projected back to the model's width."""

    def __init__(self, kind: type, width: int, size: int) -> None:
        super().__init__()
        self.rnn = kind(width, size, batch_first=True)
        self.out = nn.Linear(size, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.rnn(x)[0])


# type -> the strength it starts with. A recurrent branch is random, so it starts switched off.
ADDITIONS = {"block": 1.0, "head": 1.0, "adapter": 1.0, "lstm": 0.0, "gru": 0.0, "code": 0.0, "replace": 0.0}


def build(model: nn.Module, spec: Dict[str, Any]) -> nn.Module:
    """A new part for `model` (pass the untouched model), the same every time for the same spec."""
    kind = spec["type"]
    blocks = find_blocks(model)
    width = model.config.hidden_size
    if kind == "lora":
        sizes = {
            name: (head_width(blocks[int(name.split("_")[0])]) * blocks[0].heads if name.endswith("attn") else width, width)
            for name, _ in _lora_targets(blocks)
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec["seed"])
            return Lora(sizes).to(blocks[0].proj.weight.device, blocks[0].proj.weight.dtype).eval()
    block = blocks[spec["block"]]
    weight = block.proj.weight
    if kind == "block":
        part = copy.deepcopy(block.module)
        mlp = getattr(part, "mlp", None)
        last = next((m for n in ("c_proj", "down_proj", "dense_4h_to_h") if (m := getattr(mlp, n, None)) is not None), None)
        if last is None:
            raise ValueError("Copying a block isn't supported for this model family.")
        _zero(last)
        _zero(part.get_submodule(block.proj_name[len(block.name) + 1:]))
        return part.eval()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec["seed"])
        if kind == "head":
            if not hasattr(block.attention, "c_attn"):
                raise ValueError("Adding an attention head is only supported for GPT-2 style models.")
            part = ExtraHead(width, width // block.heads)
            _zero(part.out)
        elif kind == "adapter":
            part = Adapter(width, max(1, width // 8))
            _zero(part.up)
        elif kind in ("lstm", "gru"):
            part = Recurrent(nn.LSTM if kind == "lstm" else nn.GRU, width, max(1, min(64, width // 4)))
        elif kind == "replace":
            target_of(block, spec["target"])
            if spec["using"] == "code":
                part = load_code(spec, width)
            elif spec["using"] in ("lstm", "gru"):
                # wider than a side branch: it has a whole layer's job to do
                part = Recurrent(nn.LSTM if spec["using"] == "lstm" else nn.GRU, width, min(256, width))
            else:
                raise ValueError("Replace it using 'lstm', 'gru' or 'code'.")
        elif kind == "code":
            part = load_code(spec, width)
        else:
            raise ValueError(f"Unknown part '{kind}'. Choose from {', '.join(ADDITIONS)}.")
    return part.to(weight.device, weight.dtype).eval()


def _zero(layer: nn.Module) -> None:
    with torch.no_grad():
        layer.weight.zero_()
        if getattr(layer, "bias", None) is not None:
            layer.bias.zero_()


def mlp_layers(model: nn.Module, block: Block) -> Tuple[List[str], str]:
    """The layers of a block's MLP: those that widen on the way in, and the one that reads them."""
    names = dict(model.named_modules())
    for ups, down in ((("c_fc",), "c_proj"), (("gate_proj", "up_proj"), "down_proj"), (("up_proj",), "down_proj"),
                      (("dense_h_to_4h",), "dense_4h_to_h")):
        full = [f"{block.name}.mlp.{n}" for n in ups]
        if all(n in names for n in full) and f"{block.name}.mlp.{down}" in names:
            return full, f"{block.name}.mlp.{down}"
    raise ValueError("Widening the MLP isn't supported for this model family.")


def describe(session: Any) -> Dict[str, Any]:
    out = []
    model = session.active_model
    origin = list(range(len(find_blocks(session.base_model))))
    for op in session.slices:
        if op.get("op") == "layout":
            origin = [origin[i] for i in op["order"]]
    for i, block in enumerate(find_blocks(model)):
        edit = session.blocks.get(str(i), {})
        out.append({
            "index": i,
            "origin": origin[i],
            "name": block.name,
            "heads": block.heads,
            "scales": [edit.get("heads", {}).get(str(h), 1.0) for h in range(block.heads)],
            "skipped": bool(edit.get("skip")),
            "attn_off": bool(edit.get("attn_off")),
            "has_mlp": mlp_of(block) is not None,
            "mlp_off": bool(edit.get("mlp_off")),
            "norms": norm_names(block),
            "norm_off": edit.get("norm_off", []),
            "has_activation": activation_of(block) is not None,
            "activation": edit.get("activation", ""),
            "additions": [s for s in session.additions if s["block"] == i],
            "mlp_size": _mlp_size(model, block),
        })
    lora = next((s for s in session.additions if s["type"] == "lora"), None)
    words = [w for op in session.slices if op.get("op") == "resize" for w in op.get("words", [])]
    return {"blocks": out, "lora": lora, "sizes": sizes(model), "words": words, "default_prompt": session.meta.get("default_prompt", "")}


def _mlp_size(model: nn.Module, block: Block) -> int:
    try:
        down = model.get_submodule(mlp_layers(model, block)[1])
    except ValueError:
        return 0
    return down.weight.shape[0 if down.__class__.__name__ == "Conv1D" else 1]


def _encode(session: Any, prompt: str, tokenizer: Any = None, model: nn.Module = None) -> torch.Tensor:
    ids = (tokenizer or session.tokenizer)(prompt, return_tensors="pt")["input_ids"]
    if ids.shape[1] == 0:
        raise ValueError("Type a prompt first.")
    limit = min(MAX_TOKENS, context_length(model or session.active_model))
    if ids.shape[1] > limit:
        raise ValueError(f"The prompt is {ids.shape[1]} tokens long; the limit is {limit}.")
    return ids.to(session.device)


@torch.no_grad()
def _next_probs(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    return F.softmax(model(ids, use_cache=False).logits[0, -1].float(), dim=-1).cpu()


def compare(session: Any, prompt: str, max_new_tokens: int = 20) -> Dict[str, Any]:
    """What the original and the edited model say next."""
    tok = session.tokenizer
    result: Dict[str, Any] = {}
    probs = {}
    # the original only knows its own words and its own context length
    for label, model, reader in (("before", session.base_model.to(session.device), session.base_tokenizer),
                                 ("after", session.active_model, tok)):
        ids = _encode(session, prompt, reader, model)
        room = min(max_new_tokens, context_length(model) - ids.shape[1])
        result[label] = ""
        if room > 0:
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=room, do_sample=False, pad_token_id=tok.pad_token_id)
            result[label] = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        probs[label] = _next_probs(model, ids)
    session.base_model.to("cpu")
    size = max(len(p) for p in probs.values())
    probs = {k: F.pad(p, (0, size - len(p))) for k, p in probs.items()}
    top = torch.cat([probs[k].topk(5).indices for k in ("before", "after")]).tolist()
    result["next"] = [
        {"token": tok.decode([t]), "before": float(probs["before"][t]), "after": float(probs["after"][t])}
        for t in dict.fromkeys(top)
    ]
    return result


def scan(session: Any, prompt: str, answer: str = "") -> Dict[str, Any]:
    """How much the answer's probability drops when each head, or each block, is switched off.

    ponytail: one forward pass per head and block (156 for GPT-2 small). Patch several in one
    batch if this gets too slow on bigger models.
    """
    model = session.active_model
    ids = _encode(session, prompt)
    blocks = find_blocks(model)
    base = _next_probs(model, ids)
    if answer:
        answer_ids = session.tokenizer(answer, add_special_tokens=False)["input_ids"]
        if not answer_ids:
            raise ValueError("The answer has no tokens.")
        target = answer_ids[0]
    else:
        target = int(base.argmax())

    def drop(handle: Any) -> float:
        try:
            return round(float(base[target] - _next_probs(model, ids)[target]), 6)
        finally:
            handle.remove()

    heads, skips = [], []
    for block in blocks:
        width = head_width(block)
        heads.append([
            drop(block.proj.register_forward_pre_hook(scale_heads(width, {str(h): 0.0})))
            for h in range(block.heads)
        ])
        skips.append(drop(block.module.register_forward_hook(skip_block, with_kwargs=True)))
    return {"token": session.tokenizer.decode([target]), "prob": round(float(base[target]), 6),
            "heads": heads, "blocks": skips}
