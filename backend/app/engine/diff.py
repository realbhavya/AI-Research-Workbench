import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.engine import kinds
from app.engine.runtime import (
    ModelSession,
    get_canonical_weight,
    get_model_device,
    get_module,
)


def _kl_div(p_base: torch.Tensor, p_edit: torch.Tensor, eps: float = 1e-12) -> float:
    pb = p_base.clamp(min=eps)
    pe = p_edit.clamp(min=eps)
    return float((pb * (pb.log() - pe.log())).sum(dim=-1).mean().item())


def _capture_activations(
    model: nn.Module, layer_names: List[str], fn: Callable[[], Any]
) -> Tuple[Any, Dict[str, torch.Tensor]]:
    captured: Dict[str, torch.Tensor] = {}
    hooks = []

    def _make(name: str):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = kinds.per_neuron(_mod, t.detach().cpu().float())

        return _hook

    for name in layer_names:
        try:
            hooks.append(get_module(model, name).register_forward_hook(_make(name)))
        except (AttributeError, KeyError, IndexError):
            continue
    try:
        with torch.no_grad():
            res = fn()
    finally:
        for h in hooks:
            h.remove()
    return res, captured


def _weight_diagnostics(session: ModelSession) -> Dict[str, Any]:
    total_l2_sq = 0.0
    layer_deltas: List[Dict[str, Any]] = []
    total_base_params = sum(p.numel() for p in session.base_model.parameters())
    total_active_params = sum(p.numel() for p in session.active_model.parameters())

    for name in session.layer_names:
        edit_mod = get_module(session.active_model, name)
        ew = get_canonical_weight(edit_mod).cpu().float()
        try:
            base_mod = get_module(session.reference_model(), name)
            bw = get_canonical_weight(base_mod).cpu().float()
            has_base = True
        except (AttributeError, KeyError, IndexError):
            bw = torch.zeros_like(ew)
            has_base = False

        if not has_base:
            l2 = float(ew.norm().item())
            max_abs = float(ew.abs().max().item())
            is_sliced = True
        else:
            # compare each current weight with the original one it came from; new ones compare with zero
            outs = session.orig_out_map.get(name, [])
            ins = session.orig_in_map.get(name, [])
            if len(outs) != ew.shape[0] or len(ins) != ew.shape[1]:
                outs, ins = list(range(ew.shape[0])), list(range(ew.shape[1]))
            rows = [(k, o) for k, o in enumerate(outs) if 0 <= o < bw.shape[0]]
            cols = [(k, i) for k, i in enumerate(ins) if 0 <= i < bw.shape[1]]
            ref = torch.zeros_like(ew)
            if rows and cols:
                ref[torch.tensor([k for k, _ in rows])[:, None], torch.tensor([k for k, _ in cols])] = (
                    bw[torch.tensor([o for _, o in rows])][:, torch.tensor([i for _, i in cols])])
            diff_w = ew - ref
            l2 = float(diff_w.norm().item())
            max_abs = float(diff_w.abs().max().item())
            is_sliced = ew.shape != bw.shape

        if has_base and not kinds.is_plain(edit_mod):
            l2, max_abs = kinds.weight_change(edit_mod, base_mod)
        total_l2_sq += l2 * l2
        layer_deltas.append(
            {
                "layer": name,
                "l2_delta": round(l2, 5),
                "max_abs_delta": round(max_abs, 5),
                "is_sliced": is_sliced,
            }
        )

    for w_proj in session.extra_conn_weights.values():
        p_l2 = float(w_proj.detach().cpu().float().norm().item())
        total_l2_sq += p_l2 * p_l2

    return {
        "total_l2_delta": round(math.sqrt(total_l2_sq), 5),
        "total_base_params": total_base_params,
        "total_active_params": total_active_params,
        "params_removed": total_base_params - total_active_params,
        "extra_connections_count": len(session.extra_connections),
        "per_layer": layer_deltas,
    }


def _activation_cosine_diff(
    session: ModelSession,
    base_acts: Dict[str, torch.Tensor],
    edit_acts: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, float], Optional[Tuple[str, float]]]:
    act_cos: Dict[str, float] = {}
    worst: Optional[Tuple[str, float]] = None

    for name in session.layer_names:
        if name not in base_acts or name not in edit_acts:
            continue
        ba = base_acts[name]
        ea = edit_acts[name]
        if ea.shape[:-1] != ba.shape[:-1]:
            continue  # added words can split the same prompt differently
        if ea.shape != ba.shape:
            idx_list = session.orig_out_map.get(name, [])
            if len(idx_list) == ea.shape[-1]:
                keep = [k for k, o in enumerate(idx_list) if 0 <= o < ba.shape[-1]]
                scattered = torch.zeros_like(ba)
                scattered[..., torch.tensor([idx_list[k] for k in keep], dtype=torch.long)] = ea[..., keep]
                ea_cmp = scattered
            else:
                m = min(ba.shape[-1], ea.shape[-1])
                ba = ba[..., :m]
                ea_cmp = ea[..., :m]
        else:
            ea_cmp = ea

        cos = float(F.cosine_similarity(ba, ea_cmp, dim=-1, eps=1e-08).mean().item())
        act_cos[name] = round(cos, 6)
        if worst is None or cos < worst[1]:
            worst = (name, cos)

        flat = ea.reshape(-1)
        if flat.numel() > 0:
            v_min, v_max = float(flat.min().item()), float(flat.max().item())
            if abs(v_max - v_min) < 1e-8:
                hist_counts, hist_edges = torch.histogram(
                    flat, bins=16, range=(v_min - 0.5, v_min + 0.5)
                )
            else:
                hist_counts, hist_edges = torch.histogram(flat, bins=16)
            session._last_act_hist[name] = {
                "counts": [int(c) for c in hist_counts.tolist()],
                "edges": [round(float(e), 4) for e in hist_edges.tolist()],
            }

    return act_cos, worst


def run_eval_diff(
    session: ModelSession,
    prompt: Optional[str] = None,
    max_new_tokens: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    dev = get_model_device(session.active_model)
    task = session.meta["task"]
    weight_diag = _weight_diagnostics(session)

    if task == "binary_classification":
        x_cpu = session.meta["eval_inputs"]
        y = session.meta["eval_targets"].cpu()
        labels = session.meta["sample_labels"]

        base_logits, base_acts = _capture_activations(
            session.base_model, session.layer_names, lambda: session.base_model(x_cpu)
        )
        edit_logits, edit_acts = _capture_activations(
            session.active_model,
            session.layer_names,
            lambda: session.active_model(x_cpu.to(dev)),
        )
        bp = torch.sigmoid(base_logits.cpu().float()).squeeze(-1)
        ep = torch.sigmoid(edit_logits.cpu().float()).squeeze(-1)
        b_acc = float(((bp >= 0.5).float() == y.squeeze(-1)).float().mean().item())
        e_acc = float(((ep >= 0.5).float() == y.squeeze(-1)).float().mean().item())
        flips = int(((bp >= 0.5) != (ep >= 0.5)).sum().item())
        mse_shift = float(((bp - ep) ** 2).mean().item())
        act_cos, worst = _activation_cosine_diff(session, base_acts, edit_acts)

        rows = [
            {
                "input": labels[i],
                "target": int(y[i].item()),
                "base_prob": round(float(bp[i].item()), 4),
                "edited_prob": round(float(ep[i].item()), 4),
                "delta": round(float((ep[i] - bp[i]).item()), 4),
                "flipped": bool((bp[i] >= 0.5) != (ep[i] >= 0.5)),
            }
            for i in range(len(labels))
        ]
        summary = (
            f"Branch '{session.current_branch}': L2 delta={weight_diag['total_l2_delta']}, "
            f"params removed={weight_diag['params_removed']}, "
            f"extra skips={weight_diag['extra_connections_count']}. "
            f"Accuracy {b_acc*100:.0f}% -> {e_acc*100:.0f}% ({flips} flip(s), prob MSE={mse_shift:.4f})."
        )
        if worst and worst[1] < 0.9999:
            summary += f" Largest activation drift: {worst[0]} (cosine {worst[1]:.3f})."

        output_diff: Dict[str, Any] = {
            "task": task,
            "base_accuracy": round(b_acc, 4),
            "edited_accuracy": round(e_acc, 4),
            "decision_flips": flips,
            "prob_mse_shift": round(mse_shift, 6),
            "samples": rows,
            "eval_note": session.meta.get("eval_note", "Scored on the model's evaluation inputs."),
        }

    elif task == "multiclass_classification":
        x_cpu = session.meta["eval_inputs"]
        y = session.meta["eval_targets"].cpu()
        labels = session.meta["sample_labels"]

        base_logits, base_acts = _capture_activations(
            session.base_model, session.layer_names, lambda: session.base_model(x_cpu)
        )
        edit_logits, edit_acts = _capture_activations(
            session.active_model,
            session.layer_names,
            lambda: session.active_model(x_cpu.to(dev)),
        )
        bp = F.softmax(base_logits.cpu().float(), dim=-1)
        ep = F.softmax(edit_logits.cpu().float(), dim=-1)
        kl = _kl_div(bp, ep)
        b_pred, e_pred = bp.argmax(dim=-1), ep.argmax(dim=-1)
        b_acc = float((b_pred == y).float().mean().item())
        e_acc = float((e_pred == y).float().mean().item())
        flips = int((b_pred != e_pred).sum().item())
        act_cos, worst = _activation_cosine_diff(session, base_acts, edit_acts)

        per_sample_kl = (
            bp.clamp(1e-12) * (bp.clamp(1e-12).log() - ep.clamp(1e-12).log())
        ).sum(dim=-1)
        top_idx = torch.argsort(per_sample_kl, descending=True)[:8].tolist()
        samples = [
            {
                "input": labels[i],
                "target": int(y[i].item()),
                "base_pred": int(b_pred[i].item()),
                "edited_pred": int(e_pred[i].item()),
                "kl_div": round(float(per_sample_kl[i].item()), 5),
                "flipped": bool(b_pred[i] != e_pred[i]),
            }
            for i in top_idx
        ]
        summary = (
            f"Branch '{session.current_branch}': L2 delta={weight_diag['total_l2_delta']}, "
            f"params removed={weight_diag['params_removed']}, "
            f"extra skips={weight_diag['extra_connections_count']}. "
            f"Mean KL={kl:.4f}, accuracy {b_acc*100:.1f}% -> {e_acc*100:.1f}% ({flips} flip(s))."
        )
        if worst and worst[1] < 0.9999:
            summary += f" Largest activation drift: {worst[0]} (cosine {worst[1]:.3f})."

        output_diff = {
            "task": task,
            "mean_kl_div": round(kl, 6),
            "base_accuracy": round(b_acc, 4),
            "edited_accuracy": round(e_acc, 4),
            "decision_flips": flips,
            "top_drifted_samples": samples,
            "eval_note": session.meta.get("eval_note", "Scored on the model's evaluation inputs."),
        }

    elif task == "causal_lm":
        tok = session.tokenizer
        text = prompt or session.meta["default_prompt"]
        # one prompt is an anecdote: score on the held-out check sentences too
        texts = list(dict.fromkeys([text, *session.check_prompts]))

        def base_of(t: str, generate: bool) -> Dict[str, Any]:
            key = f"{t}::{max_new_tokens if generate else 0}::{seed}"
            if key not in session._eval_base_cache:
                shared = (
                    session.base_model is session.active_model
                    or (
                        weight_diag["total_l2_delta"] == 0.0
                        and not session.slices
                        and not session.inserts
                        and not session.precision_map
                        and not session.edge_soft_mutes
                    )
                )
                if shared:
                    ids_b = session.base_tokenizer(t, return_tensors="pt")["input_ids"].to(dev)
                    session._clear_hooks()
                    try:
                        torch.manual_seed(seed)
                        out, acts = _capture_activations(session.active_model, session.layer_names,
                                                         lambda: session.active_model(ids_b, labels=ids_b))
                        entry = {"logits": out.logits[0, -1].detach().cpu().float(), "loss": float(out.loss.item()), "acts": acts}
                        if generate:
                            with torch.no_grad():
                                gen = session.active_model.generate(ids_b, max_new_tokens=max_new_tokens, do_sample=False,
                                                                    pad_token_id=tok.pad_token_id)
                            entry["text"] = tok.decode(gen[0], skip_special_tokens=True)
                    finally:
                        session._install_hooks()
                else:
                    ids_cpu = session.base_tokenizer(t, return_tensors="pt")["input_ids"]  # the original only knows its own words
                    torch.manual_seed(seed)
                    out, acts = _capture_activations(session.base_model, session.layer_names,
                                                     lambda: session.base_model(ids_cpu, labels=ids_cpu))
                    entry = {"logits": out.logits[0, -1].detach().cpu().float(), "loss": float(out.loss.item()), "acts": acts}
                    if generate:
                        with torch.no_grad():
                            gen = session.base_model.generate(ids_cpu, max_new_tokens=max_new_tokens, do_sample=False,
                                                              pad_token_id=tok.pad_token_id)
                        entry["text"] = tok.decode(gen[0], skip_special_tokens=True)
                session._eval_base_cache[key] = entry
            return session._eval_base_cache[key]

        per_prompt, edit_acts, bc = [], {}, None
        for n, t in enumerate(texts):
            b = base_of(t, n == 0)
            ids_dev = tok(t, return_tensors="pt")["input_ids"].to(dev)
            torch.manual_seed(seed)
            if n == 0:
                bc = b
                out, edit_acts = _capture_activations(session.active_model, session.layer_names,
                                                      lambda: session.active_model(ids_dev, labels=ids_dev))
                with torch.no_grad():
                    e_gen = session.active_model.generate(ids_dev, max_new_tokens=max_new_tokens, do_sample=False,
                                                          pad_token_id=tok.pad_token_id)
                e_text = tok.decode(e_gen[0], skip_special_tokens=True)
            else:
                with torch.no_grad():
                    out = session.active_model(ids_dev, labels=ids_dev)
            p_b = F.softmax(b["logits"], dim=-1)
            p_e = F.softmax(out.logits[0, -1].detach().cpu().float(), dim=-1)
            size = max(len(p_b), len(p_e))  # the vocabulary may have grown
            p_b, p_e = F.pad(p_b, (0, size - len(p_b))), F.pad(p_e, (0, size - len(p_e)))
            if n == 0:
                bp, ep = p_b, p_e
            per_prompt.append({"prompt": t, "kl": round(_kl_div(p_b, p_e), 6), "base_loss": b["loss"],
                               "edited_loss": float(out.loss.item())})

        kls = torch.tensor([r["kl"] for r in per_prompt])
        kl, kl_std = float(kls.mean()), float(kls.std()) if len(kls) > 1 else 0.0
        # perplexity over all sentences together
        b_ppl = float(math.exp(min(sum(r["base_loss"] for r in per_prompt) / len(per_prompt), 20.0)))
        e_ppl = float(math.exp(min(sum(r["edited_loss"] for r in per_prompt) / len(per_prompt), 20.0)))
        worst_prompt = max(per_prompt, key=lambda r: r["kl"])

        top_ids = torch.argsort((ep - bp).abs(), descending=True)[:10].tolist()
        token_shifts = [
            {
                "token": tok.decode([tid]),
                "token_id": tid,
                "base_prob": round(float(bp[tid].item()), 4),
                "edited_prob": round(float(ep[tid].item()), 4),
                "delta": round(float((ep[tid] - bp[tid]).item()), 4),
            }
            for tid in top_ids
        ]
        act_cos, worst = _activation_cosine_diff(session, bc["acts"], edit_acts)
        ppl_delta = e_ppl - b_ppl
        summary = (
            f"Branch '{session.current_branch}': L2 delta={weight_diag['total_l2_delta']}, "
            f"params removed={weight_diag['params_removed']}. "
            f"Over {len(per_prompt)} sentences: next-token KL={kl:.4f} ± {kl_std:.4f}, "
            f"perplexity {b_ppl:.2f} -> {e_ppl:.2f} ({ppl_delta:+.2f}). "
            f"Most changed: {worst_prompt['prompt']!r} (KL {worst_prompt['kl']:.4f})."
        )
        if token_shifts:
            top = token_shifts[0]
            summary += (
                f" Largest token shift on {text!r}: {repr(top['token'])} "
                f"{top['base_prob']*100:.1f}% -> {top['edited_prob']*100:.1f}%."
            )
        if worst and worst[1] < 0.9999:
            summary += f" Largest activation drift: {worst[0]} (cosine {worst[1]:.3f})."

        output_diff = {
            "task": task,
            "prompt": text,
            "n_prompts": len(per_prompt),
            "next_token_kl": round(kl, 6),
            "next_token_kl_std": round(kl_std, 6),
            "base_perplexity": round(b_ppl, 4),
            "edited_perplexity": round(e_ppl, 4),
            "perplexity_delta": round(ppl_delta, 4),
            "per_prompt": [{"prompt": r["prompt"], "kl": r["kl"],
                            "base_perplexity": round(math.exp(min(r["base_loss"], 20.0)), 4),
                            "edited_perplexity": round(math.exp(min(r["edited_loss"], 20.0)), 4)} for r in per_prompt],
            "base_output": bc["text"],
            "edited_output": e_text,
            "top_token_shifts": token_shifts,
        }
    else:
        raise ValueError(f"Unsupported task: '{task}'.")

    session.store.log_eval(
        model_id=session.model_id,
        branch_name=session.current_branch,
        prompt=prompt,
        summary=summary,
        metrics={
            "weight_l2": weight_diag["total_l2_delta"],
            "params_removed": weight_diag["params_removed"],
        },
    )
    return {
        "branch": session.current_branch,
        "summary": summary,
        "weight_diagnostics": weight_diag,
        "activation_cosine_sim": act_cos,
        "output_diff": output_diff,
    }
