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
COPIED = 0.02           # relative error at which a replacement counts as a copy


@torch.backends.cudnn.flags(enabled=False)  # cuDNN can't train LSTM/GRU parts in eval mode
def train(
    session: Any, examples: List[str], steps: int, target: str, resume: bool, part: str = None,
    test_examples: List[str] = (),
) -> Dict[str, Any]:
    if not 1 <= int(steps) <= 200:
        raise ValueError("Train between 1 and 200 steps at a time.")
    if target not in ("lora", "parts", "imitate"):
        raise ValueError("target is 'lora', 'parts' or 'imitate'.")
    llm.find_blocks(session.active_model)  # refuses anything that isn't a Transformer
    data, tests = [], []
    for text in list(examples) + list(test_examples):
        ids = session.tokenizer(text, return_tensors="pt")["input_ids"]
        limit = min(MAX_EXAMPLE_TOKENS, llm.context_length(session.active_model))
        if ids.shape[1] < 2 or ids.shape[1] > limit:
            raise ValueError(f"Each example needs 2 to {limit} tokens; '{text[:40]}' has {ids.shape[1]}.")
        (data if len(data) < len(examples) else tests).append(ids.to(session.device))
    if not 1 <= len(data) <= 50 or len(tests) > 50:
        raise ValueError("Give between 1 and 50 examples, one sentence each.")

    if target == "imitate":
        return _imitate(session, data, int(steps), resume, part)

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
        session.teacher_checks = _usual(session, session.check_prompts)  # held out: never trained on
    params = [p for group in optimiser.param_groups for p in group["params"]]

    def loss_of(ids: torch.Tensor) -> torch.Tensor:
        logits = session.active_model(ids, use_cache=False).logits[0, :-1].float()
        return F.cross_entropy(logits, ids[0, 1:])

    def average(rows=data) -> float:
        with torch.no_grad():
            return sum(float(loss_of(ids)) for ids in rows) / len(rows) if rows else None

    def drift(step: int) -> torch.Tensor:
        ids, then = usual[step % len(usual)]
        now = F.log_softmax(session.active_model(ids, use_cache=False).logits[0].float(), -1)
        return (then.exp() * (then - now)).sum(-1).mean()

    before = now = average()
    test_before = average(tests)
    done = 0
    model = session.active_model
    was_gc = bool(getattr(model, "is_activation_checkpointing", False))
    enabled_gc = False
    emb_hook = None
    if session.device == "cuda" and not was_gc and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            enabled_gc = True
        except Exception:
            try:
                model.gradient_checkpointing_enable()
                enabled_gc = True
            except Exception:
                enabled_gc = False
        if enabled_gc:
            if hasattr(model, "enable_input_require_grads"):
                try:
                    model.enable_input_require_grads()
                except Exception:
                    pass
            emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
            if emb is not None:
                emb_hook = emb.register_forward_hook(lambda _m, _i, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out)
    try:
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
    finally:
        if emb_hook is not None:
            emb_hook.remove()
        if enabled_gc and hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
    for spec in session.additions:
        if spec["id"] in chosen:
            spec["trained"] = spec.get("trained", 0) + done
    now = average()
    return {"loss_before": before, "loss_after": now, "steps": done, "learned": now <= LEARNED, "parts": chosen,
            "test_loss_before": test_before, "test_loss_after": average(tests),
            "held_out_kl": _drift_since(session, session.teacher_checks),
            "note": "loss is on the training sentences (memorising); test_loss on sentences it never trained on "
                    "(learning); held_out_kl is how much the check sentences changed since the run began."}


def _imitate(session: Any, data: List[torch.Tensor], steps: int, resume: bool, part: str) -> Dict[str, Any]:
    """Trains a replacement to give the output of the attention or MLP it stands in for, on the
    example sentences. The error is relative: 0 is a perfect copy, 1 no better than a constant."""
    spec = next((s for s in session.additions if s["id"] == part and s["type"] == "replace"), None)
    if spec is None:
        raise ValueError("Only a replacement can learn to imitate.")
    if resume:
        chosen, modules, optimiser, _ = session.teacher or ([], [], None, [])
        if chosen != [part] or session.parts.get(part) is not modules[0]:
            raise ValueError("The model changed since that training run; start a new one.")
    else:
        session.parts[part] = copy.deepcopy(session.parts[part])  # earlier undo steps keep the old one
        if not list(session.parts[part].parameters()):
            raise ValueError("Your part has no weights, so there is nothing to train.")
        optimiser = torch.optim.Adam(session.parts[part].parameters(), lr=1e-2)
        session.teacher = ([part], [session.parts[part]], optimiser, [])

    # what the original receives and returns, with the replacement switched out
    pairs: List[Any] = []
    strength, spec["strength"] = spec["strength"], 0.0
    session._install_hooks()
    block = llm.find_blocks(session.active_model)[spec["block"]]
    watch = llm.target_of(block, spec["target"]).register_forward_hook(
        lambda _m, args, kwargs, out: pairs.append((
            (args[0] if args else kwargs["hidden_states"]).detach(),
            (out[0] if isinstance(out, tuple) else out).detach())),
        with_kwargs=True)
    try:
        with torch.no_grad():
            for ids in data:
                session.active_model(ids, use_cache=False)
    finally:
        watch.remove()
        spec["strength"] = strength
        session._install_hooks()

    module = session.parts[part]
    params = list(module.parameters())
    spread = torch.cat([y.flatten(0, -2) for _, y in pairs]).var(0).mean().clamp_min(1e-8)

    def error(i: int) -> torch.Tensor:
        x, y = pairs[i]
        return F.mse_loss(module(x), y) / spread

    def average() -> float:
        with torch.no_grad():
            return sum(float(error(i)) for i in range(len(pairs))) / len(pairs)

    before = now = average()
    done = 0
    for step in range(steps):
        if now <= COPIED:
            break
        done += 1
        for p, g in zip(params, torch.autograd.grad(error(step % len(pairs)), params, allow_unused=True)):
            p.grad = g
        optimiser.step()
        if (step + 1) % len(pairs) == 0 or step + 1 == steps:
            now = average()
    now = average()
    spec["trained"] = spec.get("trained", 0) + done
    spec["strength"] = 1.0  # swap it in, so the text shows how good the copy is
    session._install_hooks()
    return {"loss_before": before, "loss_after": now, "steps": done, "learned": now <= COPIED, "parts": [part]}


def _drift_since(session: Any, then: List[Any]) -> float:
    """Mean KL of the next-word predictions on sentences measured earlier with _usual."""
    if not then:
        return None
    with torch.no_grad():
        kls = [float((p.exp() * (p - F.log_softmax(session.active_model(ids, use_cache=False).logits[0].float(), -1)))
                     .sum(-1).mean()) for ids, p in then]
    return round(max(0.0, sum(kls) / len(kls)), 6)


def _usual(session: Any, texts=CONTROLS) -> List[Any]:
    """What the model says now on these sentences (by default the controls training should keep)."""
    out = []
    with torch.no_grad():
        for text in texts:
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
        chosen = [s for s in session.additions
                  if s["type"] != "lora" and any(True for _ in session.parts[s["id"]].parameters())]
        if not chosen:
            raise ValueError("Add a part with weights to a block first, or train the small add-on weights instead.")
    for spec in chosen:
        if spec["strength"] == 0:
            spec["strength"] = 1.0  # a part at strength 0 can't learn
        session.parts[spec["id"]] = copy.deepcopy(session.parts[spec["id"]])
    session._install_hooks()
    return [s["id"] for s in chosen]
