import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.engine import kinds
from app.engine.diff import run_eval_diff
from app.engine.runtime import (
    ModelSession,
    SessionRegistry,
    get_canonical_weight,
    get_layer_dims,
    get_model_device,
    get_module,
    set_canonical_weight_value,
)


def _neuron_status(session: ModelSession, layer: str, idx: int, w: torch.Tensor) -> str:
    mask = session.soft_masks.get(layer)
    if mask is not None and idx < mask.shape[0] and mask[idx].item() == 0.0:
        return "soft_mute"
    if w[idx].abs().sum().item() <= 1e-8:
        return "hard_zero"
    return "active"


def _forward_logits(
    model: nn.Module, x: torch.Tensor, task: str, need_attentions: bool = False, need_hidden: bool = False
) -> Tuple[torch.Tensor, Any]:
    if task == "causal_lm":
        kwargs: Dict[str, Any] = {}
        if need_attentions:
            kwargs["output_attentions"] = True
        if need_hidden:
            kwargs["output_hidden_states"] = True
        out = model(x, **kwargs)
        logits = out.logits if hasattr(out, "logits") else out
        return logits, out
    out = model(x)
    return out, out


def _get_lm_head_and_norm(model: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
    """Finds final normalization and unembedding head for causal LMs (GPT-2, Llama, Mistral, etc.)."""
    norm: Optional[nn.Module] = None
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        norm = model.transformer.ln_f
    elif hasattr(model, "model") and hasattr(model.model, "norm"):
        norm = model.model.norm
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "final_layer_norm"):
        norm = model.gpt_neox.final_layer_norm

    head: Optional[nn.Module] = None
    if hasattr(model, "get_output_embeddings"):
        head = model.get_output_embeddings()
    if head is None and hasattr(model, "lm_head"):
        head = model.lm_head
    return norm, head


def _decode_token_probs(
    tokenizer: Any, logits_1d: torch.Tensor, top_k: int = 5
) -> List[Dict[str, Any]]:
    probs = F.softmax(logits_1d.float(), dim=-1)
    k = min(top_k, probs.numel())
    vals, idxs = torch.topk(probs, k=k)
    items = []
    for p, tid in zip(vals.tolist(), idxs.tolist()):
        items.append(
            {
                "token_id": int(tid),
                "token": tokenizer.decode([int(tid)]),
                "prob": round(float(p), 5),
                "logit": round(float(logits_1d[int(tid)].item()), 4),
            }
        )
    return items


def _tokenize_single(session: ModelSession, text: str, dev: torch.device) -> Tuple[torch.Tensor, List[str]]:
    enc = session.tokenizer(text, return_tensors="pt")
    ids = enc["input_ids"].to(dev)
    toks = [session.tokenizer.decode([int(t)]) for t in ids[0].tolist()]
    return ids, toks


def _linear_only(session: ModelSession, what: str) -> None:
    if not all(kinds.is_plain(get_module(session.active_model, n)) for n in session.layer_names):
        raise ValueError(f"{what} only works on models made of Linear layers.")


def _capture_activations(
    session: ModelSession,
    inp: torch.Tensor,
    layers: List[str],
    need_attentions: bool = False,
    need_hidden: bool = False,
    raw: bool = False,
) -> Tuple[torch.Tensor, Any, Dict[str, torch.Tensor]]:
    """Each layer's output. Unless `raw`, toy models get one value per sample and neuron."""
    captured: Dict[str, torch.Tensor] = {}
    handles = []
    summarise = not raw and session.meta["task"] != "causal_lm"

    def _make_hook(lname: str):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            t = t.detach().cpu().float()
            captured[lname] = kinds.per_neuron(_mod, t) if summarise else t
        return _hook

    for lname in layers:
        mod = get_module(session.active_model, lname)
        handles.append(mod.register_forward_hook(_make_hook(lname)))

    try:
        with torch.no_grad():
            logits, raw_out = _forward_logits(
                session.active_model,
                inp,
                session.meta["task"],
                need_attentions=need_attentions,
                need_hidden=need_hidden,
            )
    finally:
        for h in handles:
            h.remove()
    return logits.detach().cpu().float(), raw_out, captured


def _compute_toy_logit_lens(session: ModelSession, x_cpu: torch.Tensor, labels: List[str]) -> Dict[str, Any]:
    """Prediction trajectory across layers for toy MLPs (exact suffix readout or linear probe fallback)."""
    task = session.meta["task"]
    dev = get_model_device(session.active_model)
    stages: List[Dict[str, Any]] = []
    # Check if sequential MLP layers exist (fc1 -> act1 -> fc2 -> act2 -> fc3)
    model = session.active_model
    has_seq_mlp = all(hasattr(model, a) for a in ("fc1", "act1", "fc2", "act2", "fc3"))

    with torch.no_grad():
        if has_seq_mlp:
            x = x_cpu.to(dev)
            h1 = model.act1(model.fc1(x))
            h2 = model.act2(model.fc2(h1))
            final_logits = model.fc3(h2).cpu().float()

            # Readout helper: project intermediate layer directly through downstream linear head when dim matches
            def _summarize(name: str, logits: torch.Tensor) -> Dict[str, Any]:
                if task == "binary_classification":
                    probs = torch.sigmoid(logits.squeeze(-1))
                    preds = (probs >= 0.5).int().tolist()
                    items = [
                        {
                            "label": labels[i],
                            "top_class": int(preds[i]),
                            "top_prob": round(float(probs[i].item() if preds[i] == 1 else 1.0 - probs[i].item()), 4),
                            "p_pos": round(float(probs[i].item()), 4),
                            "logit": round(float(logits[i, 0].item()), 4),
                        }
                        for i in range(logits.shape[0])
                    ]
                else:
                    probs = F.softmax(logits, dim=-1)
                    top_p, top_c = torch.max(probs, dim=-1)
                    items = [
                        {
                            "label": labels[i],
                            "top_class": int(top_c[i].item()),
                            "top_prob": round(float(top_p[i].item()), 4),
                            "logit": round(float(logits[i, int(top_c[i].item())].item()), 4),
                        }
                        for i in range(logits.shape[0])
                    ]
                return {"stage": name, "predictions": items[:12]}

            # Stage 1: direct readout from h1 through fc3 (skipping fc2)
            if h1.shape[-1] == model.fc3.in_features:
                stages.append(_summarize("after_fc1 (direct→fc3)", model.fc3(h1).cpu().float()))
            # Stage 2: direct readout from h2 through fc3
            if h2.shape[-1] == model.fc3.in_features:
                stages.append(_summarize("after_fc2 (direct→fc3)", model.fc3(h2).cpu().float()))
            stages.append(_summarize("final_output (fc3)", final_logits))

    return {
        "kind": "prediction_trajectory",
        "stages": stages,
        "note": "Projects intermediate MLP representations through the final readout head (fc3) to inspect prediction formation.",
    }


def _compute_lm_logit_lens(session: ModelSession, raw_out: Any, tokens: List[str], top_k: int = 5) -> Dict[str, Any]:
    hidden_states = getattr(raw_out, "hidden_states", None)
    if not hidden_states:
        return {"kind": "logit_lens", "stages": [], "note": "Model did not emit hidden_states."}
    norm, head = _get_lm_head_and_norm(session.active_model)
    if head is None:
        return {"kind": "logit_lens", "stages": [], "note": "No unembedding lm_head found."}

    stages: List[Dict[str, Any]] = []
    per_pos_top1: List[List[str]] = []
    with torch.no_grad():
        for li, hs in enumerate(hidden_states):
            h = hs
            if norm is not None and li < len(hidden_states) - 1:
                h = norm(h)
            logits = head(h)[0].detach().cpu().float()  # (seq, vocab)
            last_top = _decode_token_probs(session.tokenizer, logits[-1], top_k=top_k)
            pos_tokens = [
                session.tokenizer.decode([int(tid)])
                for tid in torch.argmax(logits, dim=-1).tolist()
            ]
            per_pos_top1.append(pos_tokens)
            stages.append(
                {
                    "stage": "embed" if li == 0 else f"block_{li - 1}",
                    "layer_index": li,
                    "last_token_top_k": last_top,
                }
            )
    return {
        "kind": "logit_lens",
        "tokens": tokens,
        "stages": stages,
        "per_position_top1": per_pos_top1,
        "note": "Applies final LayerNorm + unembedding head to each layer residual stream.",
    }


def _compute_toy_saliency_flow(session: ModelSession, x_cpu: torch.Tensor, target_idx: Optional[int] = None) -> Dict[str, Any]:
    """Computes Grad x Input saliency per sample and normalized layer edge flow magnitudes."""
    dev = get_model_device(session.active_model)
    task = session.meta["task"]
    model = session.active_model
    model.zero_grad(set_to_none=True)
    x = x_cpu.clone().detach().to(dev).requires_grad_(True)
    try:
        with torch.backends.cudnn.flags(enabled=False):  # LSTM/GRU can't run backward in eval mode on cuDNN
            logits = model(x)
        if task == "binary_classification":
            score = logits.sum()
        else:
            if target_idx is not None:
                score = logits[:, target_idx].sum()
            else:
                preds = logits.detach().argmax(dim=-1)
                score = logits.gather(1, preds.unsqueeze(1)).sum()
        score.backward()
        grad = x.grad.detach().cpu().float() if x.grad is not None else torch.zeros_like(x_cpu)
        saliency = (grad * x_cpu.float()).abs().flatten(1)
        row_max = saliency.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        sal_norm = (saliency / row_max).tolist()
    finally:
        model.zero_grad(set_to_none=True)

    # Also build summary of layer-to-layer mean |weight * activation| matrix (capped to 16x16)
    layer_edges = []
    for lname in session.layer_names:
        mod = get_module(model, lname)
        w = get_canonical_weight(mod).detach().cpu().float()
        mat = w.abs()
        r_lim = min(16, mat.shape[0])
        c_lim = min(16, mat.shape[1])
        layer_edges.append(
            {
                "layer": lname,
                "shape": list(mat.shape),
                "mean_abs_weight": round(float(mat.mean().item()), 5),
                "max_abs_weight": round(float(mat.max().item()), 5),
                "matrix_preview": [[round(float(v), 4) for v in row] for row in mat[:r_lim, :c_lim].tolist()],
            }
        )
    return {
        "kind": "grad_x_input",
        "sample_labels": session.meta["sample_labels"][: len(sal_norm)],
        "input_dim": int(x_cpu[0].numel()),
        "saliency_matrix": [[round(float(v), 4) for v in row] for row in sal_norm[:25]],
        "layer_flow": layer_edges,
    }


def run_trace(
    session: ModelSession,
    prompt: Optional[str] = None,
    layer: Optional[str] = None,
    top_k: int = 8,
    max_neurons: int = 64,
) -> Dict[str, Any]:
    task = session.meta["task"]
    dev = get_model_device(session.active_model)
    selected_layer = layer if layer in session.layer_names else session.layer_names[min(len(session.layer_names) // 2, len(session.layer_names) - 1)]

    if task == "causal_lm":
        text = prompt or session.meta["default_prompt"]
        inp, labels = _tokenize_single(session, text, dev)
        mode = "tokens"
        logits, raw_out, captured = _capture_activations(
            session, inp, session.layer_names, need_attentions=True, need_hidden=True
        )
        last_logits = logits[0, -1]
        prediction = {
            "kind": "next_token",
            "prompt": text,
            "top_k": _decode_token_probs(session.tokenizer, last_logits, top_k=min(10, top_k)),
        }
        # Attention flow summary
        attns = getattr(raw_out, "attentions", None)
        attn_layers = []
        if attns:
            for li, att in enumerate(attns):
                # att: (1, n_heads, seq, seq)
                a = att[0].detach().cpu().float()
                mean_a = a.mean(dim=0)
                seq_cap = min(32, mean_a.shape[0])
                head_entropy = (
                    -(a.clamp(min=1e-9) * a.clamp(min=1e-9).log()).sum(dim=-1).mean(dim=-1)
                ).tolist()
                attn_layers.append(
                    {
                        "layer": f"block_{li}",
                        "n_heads": int(a.shape[0]),
                        "mean_matrix": [
                            [round(float(v), 4) for v in row]
                            for row in mean_a[:seq_cap, :seq_cap].tolist()
                        ],
                        "head_entropy": [round(float(v), 4) for v in head_entropy],
                    }
                )
        attention_flow: Dict[str, Any] = {
            "kind": "attention",
            "tokens": labels[:32],
            "layers": attn_layers,
        }
        logit_lens = _compute_lm_logit_lens(session, raw_out, labels, top_k=min(5, top_k))
    else:
        x_cpu = session.meta["eval_inputs"].float()
        labels = list(session.meta["sample_labels"])
        mode = "samples"
        logits, _raw, captured = _capture_activations(session, x_cpu.to(dev), session.layer_names)
        if task == "binary_classification":
            probs = torch.sigmoid(logits.squeeze(-1))
            preds = (probs >= 0.5).int().tolist()
            targets = session.meta["eval_targets"].squeeze(-1).int().tolist()
            prediction = {
                "kind": "binary",
                "accuracy": round(sum(int(p == t) for p, t in zip(preds, targets)) / max(1, len(targets)), 4),
                "rows": [
                    {
                        "label": labels[i],
                        "target": targets[i],
                        "pred": preds[i],
                        "prob_1": round(float(probs[i].item()), 4),
                        "logit": round(float(logits[i, 0].item()), 4),
                    }
                    for i in range(len(labels))
                ],
            }
        else:
            probs = F.softmax(logits, dim=-1)
            top_p, top_c = torch.max(probs, dim=-1)
            targets = session.meta["eval_targets"].int().tolist()
            preds = top_c.int().tolist()
            prediction = {
                "kind": "multiclass",
                "accuracy": round(sum(int(p == t) for p, t in zip(preds, targets)) / max(1, len(targets)), 4),
                "rows": [
                    {
                        "label": labels[i],
                        "target": targets[i],
                        "pred": preds[i],
                        "top_prob": round(float(top_p[i].item()), 4),
                    }
                    for i in range(len(labels))
                ],
            }
        attention_flow = _compute_toy_saliency_flow(session, x_cpu)
        logit_lens = _compute_toy_logit_lens(session, x_cpu, labels)

    # Layer summary list
    layer_summaries = []
    for lname in session.layer_names:
        t = captured[lname]
        flat = t.reshape(-1, t.shape[-1])
        layer_summaries.append(
            {
                "layer": lname,
                "out_dim": int(flat.shape[-1]),
                "mean_abs": round(float(flat.abs().mean().item()), 5),
                "max_abs": round(float(flat.abs().max().item()), 5),
                "sparsity": round(float((flat.abs() <= 1e-6).float().mean().item()), 4),
                "l2_norm": round(float(flat.norm().item()), 4),
            }
        )

    # Selected layer heatmap & reverse token<->neuron lookups
    act = captured[selected_layer]
    if act.ndim == 3:
        act_2d = act[0]  # (seq_len, out_dim)
    else:
        act_2d = act  # (num_samples, out_dim)
    num_rows, full_dim = act_2d.shape
    w_sel = get_canonical_weight(get_module(session.active_model, selected_layer)).detach().cpu().float()

    # Keep top neurons by variance/mean_abs if wider than max_neurons
    if full_dim > max_neurons:
        importance = act_2d.abs().mean(dim=0)
        keep_n = sorted(torch.topk(importance, k=max_neurons).indices.tolist())
        truncated = True
    else:
        keep_n = list(range(full_dim))
        truncated = False

    heatmap = [
        [round(float(act_2d[r, n].item()), 5) for n in keep_n]
        for r in range(min(num_rows, 48))
    ]
    used_labels = labels[: min(num_rows, 48)]
    statuses = {n: _neuron_status(session, selected_layer, n, w_sel) for n in keep_n}

    # Token/sample -> top neurons
    k_n = min(top_k, full_dim)
    token_to_neurons = []
    for r in range(min(num_rows, 48)):
        row_vals = act_2d[r]
        top_idxs = torch.topk(row_vals.abs(), k=k_n).indices.tolist()
        token_to_neurons.append(
            {
                "index": r,
                "label": used_labels[r],
                "top_neurons": [
                    {
                        "neuron_index": int(ni),
                        "activation": round(float(row_vals[ni].item()), 5),
                        "abs_activation": round(float(row_vals[ni].abs().item()), 5),
                        "status": _neuron_status(session, selected_layer, int(ni), w_sel),
                    }
                    for ni in top_idxs
                ],
            }
        )

    # Neuron -> top tokens/samples
    k_t = min(top_k, len(used_labels))
    neuron_to_tokens = []
    for ni in keep_n[: min(32, len(keep_n))]:
        col_vals = act_2d[: len(used_labels), ni]
        top_r = torch.topk(col_vals.abs(), k=k_t).indices.tolist()
        neuron_to_tokens.append(
            {
                "neuron_index": int(ni),
                "status": statuses[ni],
                "mean_abs": round(float(col_vals.abs().mean().item()), 5),
                "top_triggers": [
                    {
                        "index": int(ri),
                        "label": used_labels[ri],
                        "activation": round(float(col_vals[ri].item()), 5),
                    }
                    for ri in top_r
                ],
            }
        )

    return {
        "model_id": session.model_id,
        "branch": session.current_branch,
        "mode": mode,
        "selected_layer": selected_layer,
        "full_out_dim": int(full_dim),
        "neuron_indices": keep_n,
        "neuron_statuses": [statuses[n] for n in keep_n],
        "truncated": truncated,
        "labels": used_labels,
        "heatmap": heatmap,
        "layer_summaries": layer_summaries,
        "token_to_neurons": token_to_neurons,
        "neuron_to_tokens": neuron_to_tokens,
        "attention_flow": attention_flow,
        "logit_lens": logit_lens,
        "prediction": prediction,
    }


def run_activation_patch(
    session: ModelSession,
    layer: Optional[str] = None,
    clean_prompt: Optional[str] = None,
    corrupted_prompt: Optional[str] = None,
    clean_sample_idx: Optional[int] = None,
    corrupted_sample_idx: Optional[int] = None,
    target_idx: Optional[int] = None,
    neuron_indices: Optional[List[int]] = None,
    sweep_all_layers: bool = True,
    max_neurons: int = 32,
) -> Dict[str, Any]:
    task = session.meta["task"]
    dev = get_model_device(session.active_model)
    target_layer = layer if layer in session.layer_names else session.layer_names[min(len(session.layer_names) // 2, len(session.layer_names) - 1)]

    if task == "causal_lm":
        c_text = clean_prompt or "The capital of France is"
        x_text = corrupted_prompt or "The capital of Poland is"
        c_ids, c_toks = _tokenize_single(session, c_text, dev)
        x_ids, x_toks = _tokenize_single(session, x_text, dev)
        # Align lengths by taking common tail length so patching positions align cleanly
        min_len = min(c_ids.shape[1], x_ids.shape[1])
        c_in = c_ids[:, -min_len:]
        x_in = x_ids[:, -min_len:]
        c_logits, _, c_acts = _capture_activations(session, c_in, session.layer_names)
        x_logits, _, _ = _capture_activations(session, x_in, [])
        c_tok_id = int(target_idx) if target_idx is not None else int(torch.argmax(c_logits[0, -1]).item())
        x_tok_id = int(torch.argmax(x_logits[0, -1]).item())
        if x_tok_id == c_tok_id:
            top2 = torch.topk(c_logits[0, -1], k=2).indices.tolist()
            x_tok_id = int(top2[1])

        def _metric(logits: torch.Tensor) -> float:
            l = logits[0, -1]
            return float((l[c_tok_id] - l[x_tok_id]).item())

        run_inp_corrupt = x_in
        context_info: Dict[str, Any] = {
            "clean_input": c_text,
            "corrupted_input": x_text,
            "aligned_tokens": min_len,
            "clean_token": session.tokenizer.decode([c_tok_id]),
            "corrupted_token": session.tokenizer.decode([x_tok_id]),
            "metric_name": "logit_diff(clean_tok - corrupt_tok)",
        }
    else:
        eval_x = session.meta["eval_inputs"].float()
        labels = session.meta["sample_labels"]
        n_samples = eval_x.shape[0]
        c_idx = 1 if clean_sample_idx is None else max(0, min(n_samples - 1, int(clean_sample_idx)))
        x_idx = 0 if corrupted_sample_idx is None else max(0, min(n_samples - 1, int(corrupted_sample_idx)))
        c_in = eval_x[c_idx : c_idx + 1].to(dev)
        x_in = eval_x[x_idx : x_idx + 1].to(dev)
        c_logits, _, c_acts = _capture_activations(session, c_in, session.layer_names, raw=True)
        x_logits, _, _ = _capture_activations(session, x_in, [])

        if task == "binary_classification":
            def _metric(logits: torch.Tensor) -> float:
                return float(logits[0, 0].item())
            m_name = "binary_logit"
        else:
            c_cls = int(target_idx) if target_idx is not None else int(torch.argmax(c_logits[0]).item())
            x_cls = int(torch.argmax(x_logits[0]).item())
            if x_cls == c_cls:
                x_cls = (c_cls + 1) % int(c_logits.shape[-1])
            def _metric(logits: torch.Tensor) -> float:
                return float((logits[0, c_cls] - logits[0, x_cls]).item())
            m_name = f"logit_diff(class_{c_cls} - class_{x_cls})"

        run_inp_corrupt = x_in
        context_info = {
            "clean_sample_idx": c_idx,
            "corrupted_sample_idx": x_idx,
            "clean_input": labels[c_idx],
            "corrupted_input": labels[x_idx],
            "metric_name": m_name,
        }

    clean_m = _metric(c_logits)
    corrupt_m = _metric(x_logits)
    gap = clean_m - corrupt_m

    def _recovery(patched_m: float) -> float:
        if abs(gap) < 1e-7:
            return 0.0
        return round(float((patched_m - corrupt_m) / gap), 4)

    def _patch_run(lname: str, n_idx: Optional[int] = None) -> float:
        clean_tensor = c_acts[lname].to(dev)
        mod = get_module(session.active_model, lname)

        def _hook(_m: nn.Module, _i: Any, out: Any) -> Any:
            is_tup = isinstance(out, tuple)
            t = out[0] if is_tup else out
            patched = t.clone()
            src = clean_tensor.to(device=t.device, dtype=t.dtype)
            if src.shape == patched.shape:
                if n_idx is None:
                    patched = src
                else:
                    axis = kinds.neuron_axis(_m, t)
                    patched.movedim(axis, -1)[..., n_idx] = src.movedim(axis, -1)[..., n_idx]
            return (patched,) + out[1:] if is_tup else patched

        h = mod.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                logits, _ = _forward_logits(session.active_model, run_inp_corrupt, task)
            return _metric(logits.detach().cpu().float())
        finally:
            h.remove()

    layer_sweep = []
    if sweep_all_layers:
        for lname in session.layer_names:
            pm = _patch_run(lname, n_idx=None)
            layer_sweep.append(
                {
                    "layer": lname,
                    "patched_metric": round(pm, 5),
                    "delta_from_corrupt": round(pm - corrupt_m, 5),
                    "recovery_ratio": _recovery(pm),
                }
            )

    _, out_d = get_layer_dims(get_module(session.active_model, target_layer))
    if neuron_indices:
        test_neurons = [int(i) for i in neuron_indices if 0 <= int(i) < out_d][:max_neurons]
    else:
        test_neurons = list(range(min(out_d, max_neurons)))

    neuron_sweep = []
    for ni in test_neurons:
        pm = _patch_run(target_layer, n_idx=ni)
        neuron_sweep.append(
            {
                "neuron_index": ni,
                "patched_metric": round(pm, 5),
                "delta_from_corrupt": round(pm - corrupt_m, 5),
                "recovery_ratio": _recovery(pm),
            }
        )
    neuron_sweep.sort(key=lambda r: abs(r["recovery_ratio"]), reverse=True)

    best_layer = max(layer_sweep, key=lambda r: abs(r["recovery_ratio"])) if layer_sweep else None
    summary = (
        f"Clean={clean_m:.3f}, Corrupted={corrupt_m:.3f} (gap={gap:.3f}). "
        + (
            f"Strongest causal layer: '{best_layer['layer']}' (recovery={best_layer['recovery_ratio']:.2%}). "
            if best_layer
            else ""
        )
        + (
            f"Top neuron in '{target_layer}': #{neuron_sweep[0]['neuron_index']} (recovery={neuron_sweep[0]['recovery_ratio']:.2%})."
            if neuron_sweep
            else ""
        )
    )

    return {
        "model_id": session.model_id,
        "branch": session.current_branch,
        "target_layer": target_layer,
        "context": context_info,
        "clean_metric": round(clean_m, 5),
        "corrupted_metric": round(corrupt_m, 5),
        "metric_gap": round(gap, 5),
        "layer_sweep": layer_sweep,
        "neuron_sweep": neuron_sweep,
        "summary": summary,
    }


def _collect_layer_activations(
    session: ModelSession,
    layer: str,
    prompts: Optional[List[str]] = None,
    sample_indices: Optional[List[int]] = None,
) -> torch.Tensor:
    dev = get_model_device(session.active_model)
    task = session.meta["task"]
    if task == "causal_lm":
        texts = prompts or [session.meta["default_prompt"]]
        rows = []
        for txt in texts:
            inp, _ = _tokenize_single(session, txt, dev)
            _, _, cap = _capture_activations(session, inp, [layer])
            rows.append(cap[layer].reshape(-1, cap[layer].shape[-1]).mean(dim=0))
        return torch.stack(rows)
    eval_x = session.meta["eval_inputs"].float()
    idxs = sample_indices if sample_indices is not None else list(range(eval_x.shape[0]))
    valid = [int(i) for i in idxs if 0 <= int(i) < eval_x.shape[0]]
    if not valid:
        raise ValueError("No valid sample indices provided.")
    x = eval_x[valid].to(dev)
    _, _, cap = _capture_activations(session, x, [layer])
    return cap[layer].reshape(len(valid), -1)


def run_contrastive_scan(
    session: ModelSession,
    layer: str,
    target_prompts: Optional[List[str]] = None,
    retain_prompts: Optional[List[str]] = None,
    target_sample_indices: Optional[List[int]] = None,
    retain_sample_indices: Optional[List[int]] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    if layer not in session.layer_names:
        raise KeyError(f"Layer '{layer}' not found.")
    task = session.meta["task"]
    if task == "causal_lm":
        t_prompts = target_prompts or ["Yes, definitely correct", "Absolutely true statement"]
        r_prompts = retain_prompts or ["The weather is mild today", "A wooden chair on a floor"]
        a_t = _collect_layer_activations(session, layer, prompts=t_prompts)
        a_r = _collect_layer_activations(session, layer, prompts=r_prompts)
    else:
        targets_y = session.meta["eval_targets"].squeeze(-1)
        if target_sample_indices is None:
            if task == "binary_classification":
                t_idx = [i for i in range(targets_y.numel()) if int(targets_y[i].item()) == 1]
                r_idx = [i for i in range(targets_y.numel()) if int(targets_y[i].item()) == 0]
            else:
                t_idx = [i for i in range(targets_y.numel()) if int(targets_y[i].item()) == 0]
                r_idx = [i for i in range(targets_y.numel()) if int(targets_y[i].item()) != 0]
        else:
            t_idx = target_sample_indices
            r_idx = retain_sample_indices if retain_sample_indices is not None else [
                i for i in range(targets_y.numel()) if i not in set(t_idx)
            ]
        a_t = _collect_layer_activations(session, layer, sample_indices=t_idx)
        a_r = _collect_layer_activations(session, layer, sample_indices=r_idx)

    t_mean = a_t.mean(dim=0)
    r_mean = a_r.mean(dim=0)
    t_abs = a_t.abs().mean(dim=0)
    r_abs = a_r.abs().mean(dim=0)
    layer_baseline = float(torch.cat([a_t, a_r], dim=0).abs().mean().item())

    diff_vec = t_mean - r_mean
    raw_norm = float(diff_vec.norm().item())
    unit_vec = (diff_vec / raw_norm) if raw_norm > 1e-12 else torch.zeros_like(diff_vec)

    contrastive_score = t_abs - r_abs
    k = min(top_k, contrastive_score.numel())
    top_idxs = torch.argsort(contrastive_score.abs(), descending=True)[:k].tolist()
    w = get_canonical_weight(get_module(session.active_model, layer)).detach().cpu().float()

    candidates = []
    high_risk_count = 0
    for idx in top_idxs:
        ta = float(t_abs[idx].item())
        ra = float(r_abs[idx].item())
        overlap_ratio = ra / (ta + 1e-8)
        if ra > 0.25 * layer_baseline and overlap_ratio > 0.55:
            risk = "high"
            high_risk_count += 1
        elif ra > 0.1 * layer_baseline and overlap_ratio > 0.30:
            risk = "medium"
        else:
            risk = "low"
        candidates.append(
            {
                "neuron_index": int(idx),
                "target_mean": round(float(t_mean[idx].item()), 5),
                "retain_mean": round(float(r_mean[idx].item()), 5),
                "contrastive_score": round(float(contrastive_score[idx].item()), 5),
                "polysemantic_risk": risk,
                "status": _neuron_status(session, layer, int(idx), w),
            }
        )

    warning = None
    if high_risk_count > 0:
        warning = (
            f"{high_risk_count} top candidate(s) also fire strongly on Retain inputs (polysemantic risk). "
            "Prefer applying the extracted steering vector over hard-killing whole neurons."
        )

    return {
        "model_id": session.model_id,
        "layer": layer,
        "read_only": True,
        "n_target": int(a_t.shape[0]),
        "n_retain": int(a_r.shape[0]),
        "polysemantic_warning": warning,
        "candidates": candidates,
        "steering_vector": {
            "dim": int(unit_vec.shape[0]),
            "raw_norm": round(raw_norm, 6),
            "recommended_alpha": round(min(2.0, max(0.25, raw_norm)), 3),
            "vector": [round(float(x), 6) for x in unit_vec.tolist()],
        },
    }


def run_sae_decompose(
    session: ModelSession,
    layer: str,
    prompt: Optional[str] = None,
    latent_mult: int = 2,
    l1_coef: float = 0.01,
    steps: int = 120,
    top_k_features: int = 12,
) -> Dict[str, Any]:
    _linear_only(session, "The sparse autoencoder")
    if layer not in session.layer_names:
        raise KeyError(f"Layer '{layer}' not found.")
    dev = get_model_device(session.active_model)
    task = session.meta["task"]
    if task == "causal_lm":
        text = prompt or session.meta["default_prompt"]
        inp, labels = _tokenize_single(session, text, dev)
        _, _, cap = _capture_activations(session, inp, [layer])
        acts = cap[layer][0].float()  # (seq, D)
    else:
        x_cpu = session.meta["eval_inputs"].float()
        labels = list(session.meta["sample_labels"])
        _, _, cap = _capture_activations(session, x_cpu.to(dev), [layer])
        acts = cap[layer].reshape(x_cpu.shape[0], -1).float()

    n_rows, in_dim = acts.shape
    # Cap latent dim for speed on wide LLMs while remaining faithful
    latent_dim = min(512, max(4, in_dim * max(1, min(8, int(latent_mult)))))
    torch.manual_seed(42)

    enc = nn.Linear(in_dim, latent_dim)
    dec = nn.Linear(latent_dim, in_dim, bias=False)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.02)

    loss_curve = []
    center = acts.mean(dim=0, keepdim=True)
    x_norm = acts - center
    n_steps = max(20, min(400, int(steps)))
    log_every = max(1, n_steps // 10)
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        z = F.relu(enc(x_norm))
        x_hat = dec(z)
        mse = F.mse_loss(x_hat, x_norm)
        l1 = z.abs().mean()
        loss = mse + float(l1_coef) * l1
        loss.backward()
        opt.step()
        # Unit-norm decoder columns
        with torch.no_grad():
            col_norms = dec.weight.norm(dim=0, keepdim=True).clamp(min=1e-6)
            dec.weight.div_(col_norms)
        if step == 1 or step % log_every == 0 or step == n_steps:
            loss_curve.append({"step": step, "mse": round(float(mse.item()), 6), "l1": round(float(l1.item()), 6)})

    with torch.no_grad():
        z_final = F.relu(enc(x_norm))
        x_hat = dec(z_final)
        recon_mse = float(F.mse_loss(x_hat, x_norm).item())
        var = float(x_norm.var().item())
        explained_var = 1.0 - (recon_mse / var) if var > 1e-10 else 1.0
        l0 = float((z_final > 1e-4).float().sum(dim=-1).mean().item())
        dec_w = dec.weight.detach()  # (in_dim, latent_dim)

    mean_act = z_final.mean(dim=0)
    top_f = torch.argsort(mean_act, descending=True)[: min(top_k_features, latent_dim)].tolist()
    features = []
    for fid in top_f:
        col = z_final[:, fid]
        top_r = torch.topk(col, k=min(5, n_rows)).indices.tolist()
        top_n = torch.topk(dec_w[:, fid].abs(), k=min(5, in_dim)).indices.tolist()
        features.append(
            {
                "feature_id": int(fid),
                "mean_activation": round(float(mean_act[fid].item()), 5),
                "max_activation": round(float(col.max().item()), 5),
                "fire_rate": round(float((col > 1e-4).float().mean().item()), 4),
                "top_neurons": [
                    {"neuron_index": int(ni), "weight": round(float(dec_w[ni, fid].item()), 4)}
                    for ni in top_n
                ],
                "top_inputs": [
                    {"index": int(ri), "label": labels[ri], "activation": round(float(col[ri].item()), 4)}
                    for ri in top_r
                ],
            }
        )

    return {
        "model_id": session.model_id,
        "layer": layer,
        "input_dim": int(in_dim),
        "latent_dim": int(latent_dim),
        "num_samples": int(n_rows),
        "steps": n_steps,
        "recon_mse": round(recon_mse, 6),
        "explained_variance": round(float(explained_var), 4),
        "avg_active_latents": round(l0, 3),
        "loss_curve": loss_curve,
        "features": features,
    }


def discover_circuit(
    session: ModelSession,
    prompt: Optional[str] = None,
    target_idx: Optional[int] = None,
    keep_fraction: float = 0.35,
    min_edges_per_layer: int = 2,
    max_display_edges: int = 180,
) -> Dict[str, Any]:
    """Taylor edge attribution (|W * grad_W|) + temporary faithfulness test with guaranteed weight restore."""
    _linear_only(session, "Circuit discovery")
    task = session.meta["task"]
    dev = get_model_device(session.active_model)
    model = session.active_model
    keep_frac = max(0.05, min(1.0, float(keep_fraction)))

    if task == "causal_lm":
        text = prompt or session.meta["default_prompt"]
        inp, _ = _tokenize_single(session, text, dev)
    else:
        inp = session.meta["eval_inputs"].float().to(dev)

    # Save baseline output (no grad)
    with torch.no_grad():
        base_logits, _ = _forward_logits(model, inp, task)
        base_logits_cpu = base_logits.detach().cpu().float()

    # Compute first-order Taylor scores |w * grad_w|
    model.zero_grad(set_to_none=True)
    layer_scores: Dict[str, torch.Tensor] = {}
    layer_orig_weights: Dict[str, torch.Tensor] = {}
    layer_masks: Dict[str, torch.Tensor] = {}
    try:
        logits, _ = _forward_logits(model, inp, task)
        if task == "causal_lm":
            tgt = int(target_idx) if target_idx is not None else int(torch.argmax(logits[0, -1]).item())
            loss_obj = logits[0, -1, tgt]
        elif task == "binary_classification":
            loss_obj = logits.abs().sum()
        else:
            if target_idx is not None:
                loss_obj = logits[:, int(target_idx)].sum()
            else:
                preds = logits.detach().argmax(dim=-1)
                loss_obj = logits.gather(1, preds.unsqueeze(1)).sum()
        loss_obj.backward()

        for lname in session.layer_names:
            mod = get_module(model, lname)
            if mod.weight.grad is None:
                continue
            w = get_canonical_weight(mod).detach().cpu().float()
            g = mod.weight.grad.detach().cpu().float()
            if mod.__class__.__name__ == "Conv1D":
                g = g.T
            score = (w * g).abs()
            layer_scores[lname] = score
            layer_orig_weights[lname] = mod.weight.data.detach().clone()
    finally:
        model.zero_grad(set_to_none=True)

    # Global threshold with min_edges_per_layer guarantee
    all_scores_list = [s.reshape(-1) for s in layer_scores.values() if s.numel() > 0]
    total_edges = sum(int(s.numel()) for s in all_scores_list)
    if total_edges == 0:
        raise ValueError("No gradient flow found to score circuit edges.")
    # Sample if gigantic (>500k params) to avoid memory blowup during quantile
    flat_all = torch.cat(all_scores_list)
    if flat_all.numel() > 500_000:
        sample = flat_all[torch.linspace(0, flat_all.numel() - 1, 200_000).long()]
        thresh = float(torch.quantile(sample, 1.0 - keep_frac).item())
    else:
        thresh = float(torch.quantile(flat_all, 1.0 - keep_frac).item())

    kept_total = 0
    display_edges = []
    layer_stats = []
    for lname, score in layer_scores.items():
        mask = score >= thresh
        min_k = min(int(min_edges_per_layer), int(score.numel()))
        if int(mask.sum().item()) < min_k:
            flat_idx = torch.topk(score.reshape(-1), k=min_k).indices
            mask = torch.zeros_like(mask)
            mask.view(-1)[flat_idx] = True
        layer_masks[lname] = mask
        k_cnt = int(mask.sum().item())
        kept_total += k_cnt
        layer_stats.append(
            {
                "layer": lname,
                "total_edges": int(score.numel()),
                "kept_edges": k_cnt,
                "keep_ratio": round(k_cnt / max(1, int(score.numel())), 4),
            }
        )
        # Collect top display edges from this layer
        flat_vals = (score * mask.float()).reshape(-1)
        take = min(k_cnt, max(1, max_display_edges // max(1, len(layer_scores))))
        top_flat = torch.topk(flat_vals, k=take).indices.tolist()
        out_d, in_d = score.shape
        for fi in top_flat:
            o = fi // in_d
            i = fi % in_d
            display_edges.append(
                {
                    "layer": lname,
                    "out_idx": int(o),
                    "in_idx": int(i),
                    "taylor_score": round(float(score[o, i].item()), 6),
                }
            )
    display_edges.sort(key=lambda e: e["taylor_score"], reverse=True)
    display_edges = display_edges[:max_display_edges]

    # Temporary faithfulness test (guaranteed rollback)
    try:
        with torch.no_grad():
            for lname, mask in layer_masks.items():
                mod = get_module(model, lname)
                m = mask.to(device=mod.weight.device, dtype=mod.weight.dtype)
                if mod.__class__.__name__ == "Conv1D":
                    m = m.T
                mod.weight.data.mul_(m)
            circ_logits, _ = _forward_logits(model, inp, task)
            circ_logits_cpu = circ_logits.detach().cpu().float()
    finally:
        with torch.no_grad():
            for lname, orig_w in layer_orig_weights.items():
                get_module(model, lname).weight.data.copy_(orig_w)

    mse = float(F.mse_loss(circ_logits_cpu, base_logits_cpu).item())
    if task == "causal_lm":
        bp = F.softmax(base_logits_cpu[0, -1], dim=-1)
        cp = F.softmax(circ_logits_cpu[0, -1], dim=-1)
        kl = float(F.kl_div(cp.clamp(min=1e-9).log(), bp, reduction="sum").item())
        pred_match = float(int(bp.argmax().item() == cp.argmax().item()))
        metric_label = "kl_divergence"
        metric_val = kl
    elif task == "binary_classification":
        bp = (torch.sigmoid(base_logits_cpu.squeeze(-1)) >= 0.5).int()
        cp = (torch.sigmoid(circ_logits_cpu.squeeze(-1)) >= 0.5).int()
        pred_match = float((bp == cp).float().mean().item())
        metric_label = "mse"
        metric_val = mse
    else:
        bp = F.softmax(base_logits_cpu, dim=-1)
        cp = F.softmax(circ_logits_cpu, dim=-1)
        kl = float(F.kl_div(cp.clamp(min=1e-9).log(), bp, reduction="batchmean").item())
        pred_match = float((bp.argmax(dim=-1) == cp.argmax(dim=-1)).float().mean().item())
        metric_label = "kl_divergence"
        metric_val = kl

    return {
        "model_id": session.model_id,
        "branch": session.current_branch,
        "keep_fraction_requested": round(keep_frac, 4),
        "total_edges": total_edges,
        "kept_edge_count": kept_total,
        "sparsity_achieved": round(1.0 - kept_total / max(1, total_edges), 4),
        "layer_stats": layer_stats,
        "edges": display_edges,
        "faithfulness": {
            "prediction_match": round(pred_match, 4),
            "mse": round(mse, 6),
            metric_label: round(metric_val, 6),
            "weights_restored": True,
        },
        "summary": (
            f"Kept {kept_total}/{total_edges} edges ({(100.0 * kept_total / max(1, total_edges)):.1f}% active). "
            f"Temporary faithfulness: {pred_match:.1%} prediction match, {metric_label}={metric_val:.5f}. Original weights restored."
        ),
    }


def compare_models(
    registry: SessionRegistry,
    model_id_a: str,
    model_id_b: str,
    prompt: Optional[str] = None,
) -> Dict[str, Any]:
    sa = registry.get(model_id_a)
    sb = registry.get(model_id_b)
    layers_a = set(sa.layer_names)
    layers_b = set(sb.layer_names)
    shared = [l for l in sa.layer_names if l in layers_b]

    layer_diffs = []
    total_l2_sq = 0.0
    for lname in shared:
        wa = get_canonical_weight(get_module(sa.active_model, lname)).detach().cpu().float()
        wb = get_canonical_weight(get_module(sb.active_model, lname)).detach().cpu().float()
        if wa.shape == wb.shape:
            d = wb - wa
            l2 = float(d.norm().item())
            ma, mb = get_module(sa.active_model, lname), get_module(sb.active_model, lname)
            if not (kinds.is_plain(ma) and kinds.is_plain(mb)):
                l2 = kinds.weight_change(ma, mb)[0]
            total_l2_sq += l2 * l2
            cos = float(F.cosine_similarity(wa.reshape(1, -1), wb.reshape(1, -1), dim=-1, eps=1e-8).item())
            layer_diffs.append(
                {
                    "layer": lname,
                    "shape_match": True,
                    "shape": list(wa.shape),
                    "l2_delta": round(l2, 6),
                    "max_abs_delta": round(float(d.abs().max().item()), 6),
                    "cosine_sim": round(cos, 5),
                }
            )
        else:
            layer_diffs.append(
                {
                    "layer": lname,
                    "shape_match": False,
                    "shape_a": list(wa.shape),
                    "shape_b": list(wb.shape),
                    "l2_delta": None,
                    "cosine_sim": None,
                }
            )

    output_diff: Dict[str, Any] = {"comparable": False, "reason": "Incompatible tasks or input dimensions."}
    if sa.meta["task"] == sb.meta["task"]:
        task = sa.meta["task"]
        if task == "causal_lm":
            text = prompt or sa.meta["default_prompt"]
            ia, _ = _tokenize_single(sa, text, get_model_device(sa.active_model))
            ib, _ = _tokenize_single(sb, text, get_model_device(sb.active_model))
            la, _, _ = _capture_activations(sa, ia, [])
            lb, _, _ = _capture_activations(sb, ib, [])
            pa = F.softmax(la[0, -1], dim=-1)
            pb = F.softmax(lb[0, -1], dim=-1)
            kl = float(F.kl_div(pb.clamp(min=1e-9).log(), pa, reduction="sum").item()) if pa.shape == pb.shape else None
            output_diff = {
                "comparable": pa.shape == pb.shape,
                "prompt": text,
                "kl_a_to_b": round(kl, 6) if kl is not None else None,
                "top_a": _decode_token_probs(sa.tokenizer, la[0, -1], top_k=5),
                "top_b": _decode_token_probs(sb.tokenizer, lb[0, -1], top_k=5),
            }
        else:
            xa = sa.meta["eval_inputs"].float()
            xb = sb.meta["eval_inputs"].float()
            if xa.shape == xb.shape:
                la, _, _ = _capture_activations(sa, xa.to(get_model_device(sa.active_model)), [])
                lb, _, _ = _capture_activations(sb, xb.to(get_model_device(sb.active_model)), [])
                mse = float(F.mse_loss(la, lb).item())
                cos = float(F.cosine_similarity(la.reshape(1, -1), lb.reshape(1, -1), dim=-1, eps=1e-8).item())
                output_diff = {
                    "comparable": True,
                    "logit_mse": round(mse, 6),
                    "logit_cosine_sim": round(cos, 5),
                }

    total_l2 = math.sqrt(total_l2_sq)
    summary = (
        f"Compared '{model_id_a}' ({sa.model_key}:{sa.current_branch}) vs '{model_id_b}' ({sb.model_key}:{sb.current_branch}): "
        f"{len(shared)} shared layers, "
    )
    comparable = sum(1 for d in layer_diffs if d["shape_match"])
    if not comparable:
        summary += "all with different shapes, so their weights can't be compared."
    else:
        summary += f"total weight L2 delta={total_l2:.4f}"
        summary += f" over the {comparable} with matching shapes." if comparable < len(shared) else "."

    return {
        "model_a": {"model_id": model_id_a, "model_key": sa.model_key, "branch": sa.current_branch, "task": sa.meta["task"], "params": sum(p.numel() for p in sa.active_model.parameters())},
        "model_b": {"model_id": model_id_b, "model_key": sb.model_key, "branch": sb.current_branch, "task": sb.meta["task"], "params": sum(p.numel() for p in sb.active_model.parameters())},
        "shared_layers": shared,
        "only_in_a": sorted(layers_a - layers_b),
        "only_in_b": sorted(layers_b - layers_a),
        "total_l2_delta": round(total_l2, 6),
        "layer_diffs": layer_diffs,
        "output_diff": output_diff,
        "summary": summary,
    }


def generate_report(
    session: ModelSession,
    title: Optional[str] = None,
    prompt: Optional[str] = None,
    include_trace: bool = True,
    include_patch: bool = False,
    save_to_store: bool = True,
) -> Dict[str, Any]:
    diff_res = run_eval_diff(session, prompt=prompt)
    trace_res = run_trace(session, prompt=prompt) if include_trace else None
    patch_res = run_activation_patch(session) if include_patch else None

    rep_title = title or f"Interpretability Report — {session.model_id} ({session.current_branch})"
    lines = [
        f"# {rep_title}",
        "",
        f"- **Model:** `{session.model_id}` (`{session.model_key}`, task=`{session.meta['task']}`)",
        f"- **Branch:** `{session.current_branch}`",
        f"- **Params:** {sum(p.numel() for p in session.active_model.parameters())} (base: {sum(p.numel() for p in session.base_model.parameters())})",
        f"- **Active skip connections:** {len(session.extra_connections)}",
        f"- **Active steering vectors:** {len(session.steering_vectors)}",
        "",
        "## Impact Diff vs. Baseline",
        diff_res.get("summary", ""),
    ]
    if trace_res is not None:
        lines.extend(
            [
                "",
                f"## Activation Trace (`{trace_res['selected_layer']}`)",
                f"- Mode: `{trace_res['mode']}` ({len(trace_res['labels'])} items)",
                f"- Active layer summaries: {len(trace_res['layer_summaries'])}",
            ]
        )
    if patch_res is not None:
        lines.extend(
            [
                "",
                "## Causal Activation Patch",
                patch_res["summary"],
            ]
        )
    markdown = "\n".join(lines)
    metrics_blob: Dict[str, Any] = {
        "total_l2_delta": diff_res.get("weight_diagnostics", {}).get("total_l2_delta"),
        "params_removed": diff_res.get("weight_diagnostics", {}).get("params_removed"),
        "steering_count": len(session.steering_vectors),
        "skip_count": len(session.extra_connections),
    }
    if patch_res is not None:
        metrics_blob["patch_metric_gap"] = patch_res["metric_gap"]

    saved = None
    if save_to_store:
        saved = session.store.save_trace_run(
            model_id=session.model_id,
            branch_name=session.current_branch,
            kind="report",
            title=rep_title,
            summary=diff_res.get("summary", rep_title),
            metrics=metrics_blob,
        )

    return {
        "title": rep_title,
        "markdown": markdown,
        "metrics": metrics_blob,
        "saved_run": saved,
        "diff": diff_res,
        "trace_summary": (
            {
                "selected_layer": trace_res["selected_layer"],
                "mode": trace_res["mode"],
                "prediction": trace_res["prediction"],
            }
            if trace_res
            else None
        ),
        "patch_summary": patch_res["summary"] if patch_res else None,
    }


def run_infer(
    session: ModelSession,
    values: Optional[List[float]] = None,
    prompt: Optional[str] = None,
    inject: Optional[List[Dict[str, Any]]] = None,
    probe: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Runs one user-supplied input and reports the output and how strongly each layer fired."""
    task = session.meta["task"]
    dev = get_model_device(session.active_model)
    if task == "causal_lm":
        inp, _ = _tokenize_single(session, prompt or session.meta["default_prompt"], dev)
    else:
        dim = int(session.meta["input_dim"]) + session.added_io()[0]
        if values is None or len(values) != dim or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Enter exactly {dim} numbers.")
        inp = torch.tensor([values], dtype=torch.float32)
        inp = inp.reshape(1, *session.meta.get("input_shape", [dim])).to(dev)

    def _width(layer: str, neuron: int) -> None:
        if layer not in session.layer_names:
            raise KeyError(f"Layer '{layer}' not found.")
        width = get_layer_dims(get_module(session.active_model, layer))[1]
        if not 0 <= neuron < width:
            raise ValueError(f"'{layer}' has neurons 0 to {width - 1}, not {neuron}.")

    for item in probe or []:
        _width(item["layer"], item["neuron"])

    # Temporary: these hooks only exist for this one run; the model is not changed.
    handles = []
    try:
        for item in inject or []:
            _width(item["layer"], item["neuron"])
            if not math.isfinite(item["value"]):
                raise ValueError("Injected values must be finite numbers.")

            def _inject(_m: Any, _inp: Any, out: Any, spec: Dict[str, Any] = item) -> Any:
                t = (out[0] if isinstance(out, tuple) else out).clone()
                view = t.movedim(kinds.neuron_axis(_m, t), -1)
                n = spec["neuron"]
                view[..., n] = spec["value"] if spec["mode"] == "set" else view[..., n] + spec["value"]
                return (t,) + out[1:] if isinstance(out, tuple) else t

            handles.append(get_module(session.active_model, item["layer"]).register_forward_hook(_inject))
        logits, _, captured = _capture_activations(session, inp, session.layer_names, raw=True)
    finally:
        for h in handles:
            h.remove()

    if task == "causal_lm":
        outputs = [
            {"label": d["token"], "prob": d["prob"]}
            for d in _decode_token_probs(session.tokenizer, logits[0, -1], top_k=5)
        ]
    elif task == "binary_classification":
        p1 = round(float(torch.sigmoid(logits[0, 0]).item()), 5)
        outputs = [{"label": "1", "prob": p1}, {"label": "0", "prob": round(1.0 - p1, 5)}]
        outputs.sort(key=lambda o: -o["prob"])
    else:
        probs = F.softmax(logits[0], dim=-1)
        outputs = [
            {"label": str(int(i)), "prob": round(float(probs[i].item()), 5)}
            for i in torch.argsort(probs, descending=True)[:5]
        ]

    def _rounded(t: torch.Tensor) -> list:
        return (t * 1e4).round().div(1e4).tolist()

    layers = {}
    neurons: Dict[str, torch.Tensor] = {}  # one value per neuron, for this input
    for name, act in captured.items():
        mod = get_module(session.active_model, name)
        kind = kinds.layer_kind(mod)
        if kind != "linear" and task != "causal_lm":
            last = kinds.per_neuron(mod, act)[0]
        else:
            last = act.reshape(-1, act.shape[-1])[-1]  # last token, or the single sample
        neurons[name] = last
        layers[name] = {
            "mean_abs": round(float(last.abs().mean().item()), 5),
            "values": [round(float(v), 4) for v in last[:1024].tolist()],
        }
        # ponytail: a thumbnail only, so large layers are cut off rather than shrunk
        if kind == "conv" and act.dim() == 4:
            layers[name]["maps"] = _rounded(act[0, :16, :32, :32])
        elif kind == "rnn":
            seq = act[0] if mod.batch_first else act[:, 0]
            layers[name]["timeline"] = _rounded(seq[:64, :32].T)

    def _value(layer: str, neuron: int) -> float:
        return round(float(neurons[layer][neuron]), 4)

    new_out = session.added_io()[1]
    return {
        "outputs": outputs,
        "layers": layers,
        "input": values if task != "causal_lm" else None,
        "extra_outputs": layers[session.layer_names[-1]]["values"][-new_out:] if new_out else [],
        "probes": [{"layer": p["layer"], "neuron": p["neuron"], "value": _value(p["layer"], p["neuron"])}
                   for p in probe or []],
    }
