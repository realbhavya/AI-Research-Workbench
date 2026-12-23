"""Training on example sentences. Only add-on weights (LoRA) or added parts change; the
model's own weights are never touched.

Training on a few sentences easily overwrites everything else the model says, so each step also
holds it to what it said before on unrelated sentences, and training stops once the examples
are learned.

The UI calls this in small chunks, which gives progress and a Stop button without any
background threads. The first chunk copies the parts, so undo returns to before the run.
"""
import copy
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from app.engine import llm
from app.engine.facts import CONTROLS

LEARNING_RATE = {"block": 1e-4}
LEARNED = 0.15          # average loss on the examples at which training stops
KEEP = 4.0              # how strongly the control sentences are held in place
MAX_EXAMPLE_TOKENS = 128


def train(session: Any, examples: List[str], steps: int, target: str, resume: bool) -> Dict[str, Any]:
    if not 1 <= int(steps) <= 200:
        raise ValueError("Train between 1 and 200 steps at a time.")
    if target not in ("lora", "parts"):
        raise ValueError("target is 'lora' or 'parts'.")
    llm.find_blocks(session.active_model)  # refuses anything that isn't a Transformer
    data = []
    for text in examples:
        ids = session.tokenizer(text, return_tensors="pt")["input_ids"]
        if ids.shape[1] < 2 or ids.shape[1] > MAX_EXAMPLE_TOKENS:
            raise ValueError(f"Each example needs 2 to {MAX_EXAMPLE_TOKENS} tokens; '{text[:40]}' has {ids.shape[1]}.")
        data.append(ids.to(session.device))
    if not 1 <= len(data) <= 50:
        raise ValueError("Give between 1 and 50 examples, one sentence each.")

    if resume:
        chosen, modules, optimiser, usual = session.teacher or ([], [], None, [])
        if not chosen or any(session.parts.get(i) is not m for i, m in zip(chosen, modules)) \
                or not set(chosen) <= {s["id"] for s in session.additions}:
            raise ValueError("The model changed since that training run; start a new one.")
    else:
        chosen = _prepare(session, target)
        optimiser = torch.optim.Adam([
            {"params": list(session.parts[s["id"]].parameters()), "lr": LEARNING_RATE.get(s["type"], 2e-3)}
            for s in session.additions if s["id"] in chosen
        ])
        usual = _usual(session)
        session.teacher = (chosen, [session.parts[i] for i in chosen], optimiser, usual)
    params = [p for group in optimiser.param_groups for p in group["params"]]

    def loss_of(ids: torch.Tensor) -> torch.Tensor:
        logits = session.active_model(ids, use_cache=False).logits[0, :-1].float()
        return F.cross_entropy(logits, ids[0, 1:])

    def average() -> float:
        with torch.no_grad():
            return sum(float(loss_of(ids)) for ids in data) / len(data)

    def drift(step: int) -> torch.Tensor:
        ids, then = usual[step % len(usual)]
        now = F.log_softmax(session.active_model(ids, use_cache=False).logits[0].float(), -1)
        return (then.exp() * (then - now)).sum(-1).mean()

    before = now = average()
    done = 0
    for step in range(int(steps)):
        if now <= LEARNED:
            break
        done += 1
        total = loss_of(data[step % len(data)]) + KEEP * drift(step)
        grads = torch.autograd.grad(total, params, allow_unused=True)
        for p, g in zip(params, grads):
            p.grad = g
        optimiser.step()
        if (step + 1) % len(data) == 0 or step + 1 == int(steps):
            now = average()
    for spec in session.additions:
        if spec["id"] in chosen:
            spec["trained"] = spec.get("trained", 0) + done
    now = average()
    return {"loss_before": before, "loss_after": now, "steps": done, "learned": now <= LEARNED, "parts": chosen}


def _usual(session: Any) -> List[Any]:
    """What the model says now on the control sentences, which training should keep."""
    out = []
    with torch.no_grad():
        for text in CONTROLS:
            ids = session.tokenizer(text, return_tensors="pt")["input_ids"].to(session.device)
            if ids.shape[1]:
                out.append((ids, F.log_softmax(session.active_model(ids, use_cache=False).logits[0].float(), -1)))
    return out


def _prepare(session: Any, target: str) -> List[str]:
    """Picks what to train, as fresh copies so earlier undo steps keep the old weights."""
    if target == "lora":
        if not any(s["type"] == "lora" for s in session.additions):
            spec = {"id": "lora", "type": "lora", "block": None, "strength": 1.0, "seed": 1}
            session.parts["lora"] = llm.build(session.reference_model(), spec).to(session.device)
            session.additions.append(spec)
        chosen = [s for s in session.additions if s["type"] == "lora"]
    else:
        chosen = [s for s in session.additions if s["type"] != "lora"]
        if not chosen:
            raise ValueError("Add a part to a block first, or train the small add-on weights instead.")
    for spec in chosen:
        if spec["strength"] == 0:
            spec["strength"] = 1.0  # a part at strength 0 can't learn
        session.parts[spec["id"]] = copy.deepcopy(session.parts[spec["id"]])
    session._install_hooks()
    return [s["id"] for s in chosen]
