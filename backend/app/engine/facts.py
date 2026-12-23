"""Change one fact: a rank-one change to one MLP layer of a Transformer.

A simplified method, not full ROME. The change is v·uᵀ: u is what the layer receives for the
prompt (minus what it shares with unrelated control prompts), so other inputs are barely
touched, and v is found by gradient descent.
"""
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from app.engine import llm

CONTROLS = (
    "The sun rises in the",
    "Water is made of hydrogen and",
    "She opened the door and",
    "Two plus two equals",
    "The opposite of hot is",
    "My favourite colour is",
)


def change(model, tokenizer, device: str, prompt: str, answer: str, block: Optional[int] = None,
           controls: List[str] = CONTROLS, steps: int = 80) -> Dict[str, Any]:
    blocks = llm.find_blocks(model)
    block = len(blocks) // 2 if block is None else block
    if not 0 <= block < len(blocks):
        raise ValueError(f"There is no block {block}; this model has {len(blocks)}.")
    layer = model.get_submodule(llm.mlp_layers(model, blocks[block])[1])

    def encode(text: str) -> List[int]:
        return tokenizer(text, return_tensors="pt")["input_ids"][0].tolist()

    start = encode(prompt)
    if not answer.strip() or not start:
        raise ValueError("Give both a prompt and the answer you want.")
    # with a leading space, the way the word would follow the prompt
    wanted = tokenizer(answer if answer.startswith(" ") else f" {answer}", add_special_tokens=False)["input_ids"]
    if not wanted or len(wanted) > 16 or len(start) + len(wanted) > llm.MAX_TOKENS:
        raise ValueError("The answer must be 1 to 16 tokens, and the prompt short enough for the model.")
    ids = torch.tensor([start + wanted], device=device)
    others = [torch.tensor([encode(c)], device=device) for c in controls]
    others = [o for o in others if o.shape[1]]

    seen: List[torch.Tensor] = []
    spy = layer.register_forward_hook(lambda _m, inp, _out: seen.append(inp[0].detach()[0, -1]))
    with torch.no_grad():
        model(torch.tensor([start], device=device), use_cache=False)
        for o in others:
            model(o, use_cache=False)
        usual = [F.log_softmax(model(o, use_cache=False).logits[0, -1].float(), -1) for o in others]
    spy.remove()

    key, control_keys = seen[0].float(), torch.stack(seen[1:1 + len(others)]).float()
    # remove the directions the control prompts also use
    basis = torch.linalg.qr(control_keys.T).Q if control_keys.shape[0] < key.numel() else None
    u = key - basis @ (basis.T @ key) if basis is not None else key.clone()
    if u.norm() < 1e-6:
        u = key.clone()
    u = u / u.norm()
    reach = float(key @ u)
    if abs(reach) < 1e-6:
        raise ValueError("This layer receives nothing for that prompt; try another block.")

    def answer_log_prob() -> torch.Tensor:
        logits = model(ids, use_cache=False).logits[0, len(start) - 1:-1].float()
        return F.log_softmax(logits, -1).gather(1, ids[0, len(start):, None]).sum()

    out_size = layer.weight.shape[1 if layer.__class__.__name__ == "Conv1D" else 0]
    v = torch.zeros(out_size, device=device, requires_grad=True)
    optimiser = torch.optim.Adam([v], lr=0.1 / abs(reach))
    nudge = layer.register_forward_hook(
        lambda _m, inp, out: out + (inp[0] @ u.to(out.dtype)).unsqueeze(-1) * v.to(out.dtype))
    with torch.no_grad():
        before = float(answer_log_prob().exp())
    used = 0
    try:
        for used in range(1, steps + 1):
            log_p = answer_log_prob()
            drift = sum((u_p.exp() * (u_p - F.log_softmax(model(o, use_cache=False).logits[0, -1].float(), -1))).sum()
                        for o, u_p in zip(others, usual)) / max(1, len(others))
            if log_p.item() > -0.2 and used > 1:
                break
            loss = -log_p + 5.0 * drift + 1e-3 * (v * reach).pow(2).mean()
            v.grad = torch.autograd.grad(loss, v)[0]
            optimiser.step()
    finally:
        nudge.remove()

    with torch.no_grad():
        delta = torch.outer(v.detach(), u).to(layer.weight.dtype)  # (out, in)
        layer.weight += delta.T if layer.__class__.__name__ == "Conv1D" else delta
        after = float(answer_log_prob().exp())
        moved = []
        for text, o, u_p in zip(controls, others, usual):
            now = F.log_softmax(model(o, use_cache=False).logits[0, -1].float(), -1)
            moved.append({
                "prompt": text,
                "was": tokenizer.decode([int(u_p.argmax())]),
                "now": tokenizer.decode([int(now.argmax())]),
                "kl": round(max(0.0, float((u_p.exp() * (u_p - now)).sum())), 4),
            })
    return {"block": block, "before": before, "after": after, "steps": used, "controls": moved}
