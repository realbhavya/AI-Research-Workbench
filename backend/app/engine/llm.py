"""Attention heads and whole blocks of a Transformer language model.

Edits are run-time hooks, like the arrow controls in links.py: stored weights are never touched.
`edits` is {block number (str): {"skip": bool, "heads": {head number (str): scale}}}.
"""
from typing import Any, Dict, List, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION = ("attn", "self_attn", "attention")
OUTPUT_PROJECTION = ("c_proj", "o_proj", "out_proj", "dense")
MAX_TOKENS = 512


class Block(NamedTuple):
    name: str
    module: nn.Module
    proj_name: str
    proj: nn.Module
    heads: int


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
                                       getattr(attn, proj_name), int(heads)))
                    break
        if len(found) == len(stack):
            best = found
    if not best:
        raise ValueError("Heads and blocks are only available for Transformer language models.")
    return best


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


def install(model: nn.Module, edits: Dict[str, Any]) -> List[Any]:
    if not edits:
        return []
    blocks = find_blocks(model)
    handles = []
    for key, edit in edits.items():
        block = blocks[int(key)]
        if edit.get("heads"):
            handles.append(block.proj.register_forward_pre_hook(scale_heads(head_width(block), edit["heads"])))
        if edit.get("skip"):
            handles.append(block.module.register_forward_hook(skip_block, with_kwargs=True))
    return handles


def export_spec(model: nn.Module, edits: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What a standalone script needs to redo the edits without this module."""
    if not edits:
        return []
    blocks = find_blocks(model)
    return [
        {"block": blocks[int(k)].name, "proj": blocks[int(k)].proj_name, "width": head_width(blocks[int(k)]),
         "heads": e.get("heads", {}), "skip": bool(e.get("skip"))}
        for k, e in edits.items()
    ]


def describe(session: Any) -> Dict[str, Any]:
    out = []
    for i, block in enumerate(find_blocks(session.active_model)):
        edit = session.blocks.get(str(i), {})
        out.append({
            "index": i,
            "name": block.name,
            "heads": block.heads,
            "scales": [edit.get("heads", {}).get(str(h), 1.0) for h in range(block.heads)],
            "skipped": bool(edit.get("skip")),
        })
    return {"blocks": out, "default_prompt": session.meta.get("default_prompt", "")}


def _encode(session: Any, prompt: str) -> torch.Tensor:
    ids = session.tokenizer(prompt, return_tensors="pt")["input_ids"]
    if ids.shape[1] == 0:
        raise ValueError("Type a prompt first.")
    if ids.shape[1] > MAX_TOKENS:
        raise ValueError(f"The prompt is {ids.shape[1]} tokens long; the limit is {MAX_TOKENS}.")
    return ids.to(session.device)


@torch.no_grad()
def _next_probs(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    return F.softmax(model(ids, use_cache=False).logits[0, -1].float(), dim=-1).cpu()


def compare(session: Any, prompt: str, max_new_tokens: int = 20) -> Dict[str, Any]:
    """What the original and the edited model say next."""
    ids = _encode(session, prompt)
    tok = session.tokenizer
    result: Dict[str, Any] = {}
    probs = {}
    for label, model in (("before", session.base_model.to(session.device)), ("after", session.active_model)):
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        result[label] = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        probs[label] = _next_probs(model, ids)
    session.base_model.to("cpu")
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
