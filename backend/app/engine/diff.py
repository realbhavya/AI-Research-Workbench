import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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
            captured[name] = t.detach().cpu().float()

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
            base_mod = get_module(session.base_model, name)
            bw = get_canonical_weight(base_mod).cpu().float()
            has_base = True
        except (AttributeError, KeyError, IndexError):
            bw = torch.zeros_like(ew)
            has_base = False

        if not has_base:
            l2 = float(ew.norm().item())
            max_abs = float(ew.abs().max().item())
            is_sliced = True
        elif ew.shape == bw.shape:
            diff_w = ew - bw
            l2 = float(diff_w.norm().item())
            max_abs = float(diff_w.abs().max().item())
            is_sliced = False
        elif (
            ew.shape[0] <= bw.shape[0]
            and ew.shape[1] <= bw.shape[1]
            and len(session.orig_out_map.get(name, [])) == ew.shape[0]
            and len(session.orig_in_map.get(name, [])) == ew.shape[1]
            and max(session.orig_out_map[name], default=-1) < bw.shape[0]
            and max(session.orig_in_map[name], default=-1) < bw.shape[1]
        ):
            out_idx = torch.tensor(session.orig_out_map[name], dtype=torch.long)
            in_idx = torch.tensor(session.orig_in_map[name], dtype=torch.long)
            bw_sub = bw[out_idx][:, in_idx]
            diff_w = ew - bw_sub
            l2 = float(diff_w.norm().item())
            max_abs = float(diff_w.abs().max().item())
            is_sliced = True
        else:
            mo = min(bw.shape[0], ew.shape[0])
            mi = min(bw.shape[1], ew.shape[1])
            diff_w = ew[:mo, :mi] - bw[:mo, :mi]
            l2 = float(diff_w.norm().item())
            max_abs = float(diff_w.abs().max().item())
            is_sliced = True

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
        if ea.shape != ba.shape and ea.shape[:-1] == ba.shape[:-1]:
            idx_list = session.orig_out_map.get(name, [])
            if len(idx_list) == ea.shape[-1] and max(idx_list, default=-1) < ba.shape[-1]:
                scattered = torch.zeros_like(ba)
                idx = torch.tensor(idx_list, dtype=torch.long)
                scattered[..., idx] = ea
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
        }

    elif task == "causal_lm":
        tok = session.tokenizer
        text = prompt or session.meta["default_prompt"]
        cache_key = f"{text}::{max_new_tokens}::{seed}"
        enc_cpu = tok(text, return_tensors="pt")
        ids_cpu = enc_cpu["input_ids"]

        if cache_key not in session._eval_base_cache:
            torch.manual_seed(seed)
            b_out, b_acts = _capture_activations(
                session.base_model,
                session.layer_names,
                lambda: session.base_model(ids_cpu, labels=ids_cpu),
            )
            torch.manual_seed(seed)
            with torch.no_grad():
                b_gen = session.base_model.generate(
                    ids_cpu,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            b_ppl = float(math.exp(min(float(b_out.loss.item()), 20.0)))
            session._eval_base_cache[cache_key] = {
                "logits": b_out.logits[0, -1].detach().cpu().float(),
                "ppl": b_ppl,
                "text": tok.decode(b_gen[0], skip_special_tokens=True),
                "acts": b_acts,
            }
        bc = session._eval_base_cache[cache_key]

        ids_dev = ids_cpu.to(dev)
        torch.manual_seed(seed)
        edit_out, edit_acts = _capture_activations(
            session.active_model,
            session.layer_names,
            lambda: session.active_model(ids_dev, labels=ids_dev),
        )
        torch.manual_seed(seed)
        with torch.no_grad():
            e_gen = session.active_model.generate(
                ids_dev,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )

        bp = F.softmax(bc["logits"], dim=-1)
        ep = F.softmax(edit_out.logits[0, -1].detach().cpu().float(), dim=-1)
        kl = _kl_div(bp, ep)
        e_ppl = float(math.exp(min(float(edit_out.loss.item()), 20.0)))
        e_text = tok.decode(e_gen[0], skip_special_tokens=True)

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
        ppl_delta = e_ppl - bc["ppl"]
        summary = (
            f"Branch '{session.current_branch}': L2 delta={weight_diag['total_l2_delta']}, "
            f"params removed={weight_diag['params_removed']}. "
            f"Next-token KL={kl:.4f}, perplexity {bc['ppl']:.2f} -> {e_ppl:.2f} ({ppl_delta:+.2f})."
        )
        if token_shifts:
            top = token_shifts[0]
            summary += (
                f" Largest token shift: {repr(top['token'])} "
                f"{top['base_prob']*100:.1f}% -> {top['edited_prob']*100:.1f}%."
            )
        if worst and worst[1] < 0.9999:
            summary += f" Largest activation drift: {worst[0]} (cosine {worst[1]:.3f})."

        output_diff = {
            "task": task,
            "prompt": text,
            "next_token_kl": round(kl, 6),
            "base_perplexity": round(bc["ppl"], 4),
            "edited_perplexity": round(e_ppl, 4),
            "perplexity_delta": round(ppl_delta, 4),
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
