"""Find Input (Prompt Inversion): search for a discrete input prompt that makes a causal LM
generate a desired target output, using gradient-guided token substitution (GCG).

Read-only on model weights: temporarily disables parameter gradients and switches to eval mode,
always restoring both. Active surgery and steering hooks remain in effect.
"""
import math
import re
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from app.engine import llm


@torch.backends.cudnn.flags(enabled=False)  # cuDNN can't run RNN parts backward in eval mode
def find_input_prompt(
    session: Any,
    target: str,
    prefix: str = "",
    init_prompt: str = "",
    num_tokens: int = 6,
    steps: int = 25,
    fluency_weight: float = 0.0,
    top_k: int = 64,
    batch_size: int = 32,
    ban_target_tokens: bool = False,
    seed: int = 0,
    min_prob: float = 0.5,
    ascii_only: bool = True,
) -> Dict[str, Any]:
    if session.meta.get("task") != "causal_lm":
        raise ValueError("Find Input only works on Transformer language models.")

    model = session.active_model
    tok = session.tokenizer
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embed is None:
        raise ValueError("Model has no input embedding layer.")

    if not target or not target.strip():
        raise ValueError("Give a target output string.")

    device = embed.weight.device
    vocab_size = int(embed.weight.shape[0])

    # Leading space matches how a word follows a prompt in BPE tokenizers, with fallback for word-level tokenizers.
    wanted_text = target if target[0].isspace() else " " + target
    target_ids = tok(wanted_text, add_special_tokens=False)["input_ids"]
    raw_ids = tok(target, add_special_tokens=False)["input_ids"]
    unk_id = tok.unk_token_id
    if not target_ids or (
        unk_id is not None and raw_ids and target_ids.count(unk_id) > raw_ids.count(unk_id)
    ):
        target_ids = raw_ids
        wanted_text = target
    if not 1 <= len(target_ids) <= 32:
        raise ValueError(f"Target must be 1 to 32 tokens (got {len(target_ids)}).")
    if any(t < 0 or t >= vocab_size for t in target_ids):
        raise ValueError("Target token ID is outside the model's embedding vocabulary.")

    # Detect whether the tokenizer prepends BOS so fixed_ids matches tok(text).
    probe_s = tok("a", add_special_tokens=True)["input_ids"]
    probe_r = tok("a", add_special_tokens=False)["input_ids"]
    bos_ids = (
        [int(tok.bos_token_id)]
        if (tok.bos_token_id is not None and len(probe_s) > len(probe_r) and probe_s[0] == tok.bos_token_id)
        else []
    )
    prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
    fixed_ids = bos_ids + prefix_ids

    def _base_allowed(require_ascii: bool):
        cache_key = (id(tok), vocab_size, require_ascii)
        caches = getattr(session, "_invert_allowed_caches", None)
        if caches is None:
            caches = {}
            session._invert_allowed_caches = caches
        if cache_key in caches:
            return caches[cache_key]
        special_ids = set(int(i) for i in (tok.all_special_ids or []) if i is not None)
        allowed_list = [False] * vocab_size
        decoded_lower = [""] * vocab_size
        for i in range(vocab_size):
            if i in special_ids:
                continue
            s = tok.decode([i])
            if not s or "\ufffd" in s:
                continue
            if require_ascii:
                if not all(32 <= ord(ch) <= 126 or ch in "\n\t" for ch in s):
                    continue
            elif any(ord(ch) < 32 and ch not in "\n\t" for ch in s):
                continue
            allowed_list[i] = True
            decoded_lower[i] = s.strip().lower()
        entry = (torch.tensor(allowed_list, dtype=torch.bool), decoded_lower)
        caches[cache_key] = entry
        return entry

    # Auto-disable ASCII filter when target itself has non-ASCII characters (so non-English targets still work).
    use_ascii = bool(ascii_only) and all(ord(ch) <= 127 for ch in target)
    base_mask, decoded_lower = _base_allowed(use_ascii)
    if use_ascii and int(base_mask.sum().item()) < 2:
        base_mask, decoded_lower = _base_allowed(False)
    allowed = base_mask.clone()

    if ban_target_tokens:
        stripped = target.strip()
        for variant in (
            target_ids,
            tok(stripped, add_special_tokens=False)["input_ids"],
            tok(" " + stripped, add_special_tokens=False)["input_ids"],
        ):
            for tid in variant:
                if 0 <= int(tid) < vocab_size:
                    allowed[int(tid)] = False
        # Case-insensitive word/substring ban (plus alpha subwords len>=4 like "instein") closes BPE loopholes.
        lowered = stripped.lower()
        ban_words = {lowered} | set(re.findall(r"[a-z0-9]+", lowered))
        for w in stripped.split():
            for variant_w in (w, w.lower(), " " + w, " " + w.lower()):
                for tid in tok(variant_w, add_special_tokens=False)["input_ids"]:
                    if 0 <= int(tid) < vocab_size:
                        dl_t = decoded_lower[int(tid)]
                        if len(dl_t) >= 4 and dl_t.isalpha():
                            ban_words.add(dl_t)
        long_words = [w for w in ban_words if len(w) >= 3]
        short_words = {w for w in ban_words if 1 <= len(w) < 3}
        allowed_strict = allowed.clone()
        for i in torch.nonzero(allowed_strict, as_tuple=False).squeeze(-1).tolist():
            dl = decoded_lower[i]
            if dl in short_words or any(w in dl for w in long_words):
                allowed_strict[i] = False
        if int(allowed_strict.sum().item()) >= 2:
            allowed = allowed_strict
    allowed_ids = torch.nonzero(allowed, as_tuple=False).squeeze(-1)
    if allowed_ids.numel() == 0:
        raise ValueError("No allowed tokens available for search.")

    if init_prompt:
        opt_list = tok(init_prompt, add_special_tokens=False)["input_ids"]
        if not 1 <= len(opt_list) <= 32:
            raise ValueError(f"Starting prompt must be 1 to 32 tokens (got {len(opt_list)}).")
        if any(t < 0 or t >= vocab_size for t in opt_list):
            raise ValueError("Starting prompt token ID is outside the model's embedding vocabulary.")
    else:
        pool_words = (
            (" this", " is", " a", " part", " of", " the")
            if prefix
            else ("Here", " is", " a", " note", " on", " the", " about", " one")
        )
        pool_ids: List[int] = []
        for cand in pool_words:
            c_ids = tok(cand, add_special_tokens=False)["input_ids"]
            if len(c_ids) == 1 and 0 <= c_ids[0] < vocab_size and bool(allowed[c_ids[0]].item()):
                if int(c_ids[0]) not in pool_ids:
                    pool_ids.append(int(c_ids[0]))
        if not pool_ids:
            pool_ids = [int(t) for t in allowed_ids[: max(1, min(8, int(allowed_ids.numel())))].tolist()]
        if prefix and len(pool_ids) >= int(num_tokens):
            opt_list = pool_ids[-int(num_tokens):]
        else:
            opt_list = [pool_ids[i % len(pool_ids)] for i in range(int(num_tokens))]

    limit = min(llm.MAX_TOKENS, llm.context_length(model))
    if len(fixed_ids) + len(opt_list) + len(target_ids) > limit:
        raise ValueError(
            f"Combined prompt and target ({len(fixed_ids) + len(opt_list) + len(target_ids)} tokens) exceeds limit {limit}."
        )

    rt_cache: Dict[tuple, bool] = {}

    def _roundtrips(row: List[int]) -> bool:
        key = tuple(row)
        hit = rt_cache.get(key)
        if hit is not None:
            return hit
        suf = tok.decode(row, skip_special_tokens=True)
        txt = (prefix + suf) if prefix else suf
        ok = tok.encode(txt, add_special_tokens=True) == fixed_ids + row
        rt_cache[key] = ok
        return ok

    # Auto-enable drift filtering on real BPE tokenizers; gracefully skip on synthetic word-level tokenizers.
    enforce_rt = _roundtrips(opt_list)

    was_training = model.training
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    try:
        model.eval()
        for p, _ in saved_req:
            p.requires_grad_(False)

        embed_w = embed.weight.detach()
        fixed_t = torch.tensor(fixed_ids, dtype=torch.long, device=device)
        opt_t = torch.tensor(opt_list, dtype=torch.long, device=device)
        target_t = torch.tensor(target_ids, dtype=torch.long, device=device)
        fixed_len = len(fixed_ids)
        opt_len = len(opt_list)
        prompt_len = fixed_len + opt_len
        target_len = len(target_ids)
        fluency_w = float(fluency_weight)
        disallowed = ~allowed.to(device)
        n_allowed = int(allowed_ids.numel())
        k = min(int(top_k), n_allowed)
        k_pair = min(16, k)
        max_rows = max(2, int(batch_size))

        def _score_batch(prompt_batch: torch.Tensor):
            """Scores a batch of prompt token IDs [B, P] under no_grad in VRAM-safe chunks."""
            B, P = prompt_batch.shape
            chunk_size = 8 if vocab_size > 80_000 else 16
            t_losses, opt_t_losses, f_losses, opt_f_losses, probs, ok_list = [], [], [], [], [], []
            with torch.no_grad():
                for start in range(0, B, chunk_size):
                    end = min(start + chunk_size, B)
                    pb = prompt_batch[start:end]
                    cb = end - start
                    t_rep = target_t.unsqueeze(0).expand(cb, target_len)
                    full = torch.cat([pb, t_rep], dim=1)
                    logits = model(full, use_cache=False).logits.float()

                    t_logits = logits[:, P - 1 : P - 1 + target_len, :]
                    ce = F.cross_entropy(
                        t_logits.reshape(-1, vocab_size),
                        t_rep.reshape(-1),
                        reduction="none",
                    ).view(cb, target_len)
                    tl = ce.mean(dim=1)
                    # Joint NLL + first-token boost + greedy margin prevents dilution and pushes target to argmax.
                    t_vals = t_logits.gather(-1, t_rep.unsqueeze(-1)).squeeze(-1)
                    other_max = t_logits.scatter(-1, t_rep.unsqueeze(-1), -1e9).max(dim=-1).values
                    margin = F.relu(other_max - t_vals + 0.5)
                    otl = ce.sum(dim=1) + (0.5 * ce[:, 0] if target_len > 1 else 0.0) + 0.35 * margin.sum(dim=1)
                    tp = (-ce.sum(dim=1)).exp().clamp(0.0, 1.0)
                    g_ok = (t_logits.argmax(dim=-1) == t_rep).all(dim=1)

                    if P >= 2:
                        s = max(1, fixed_len)
                        if s < P:
                            fl_tok = F.cross_entropy(
                                logits[:, s - 1 : P - 1, :].reshape(-1, vocab_size),
                                pb[:, s:P].reshape(-1),
                                reduction="none",
                            ).view(cb, P - s)
                            fl = fl_tok.mean(dim=1)
                            # Max-NLL spike penalty discourages single glitch tokens inside otherwise fluent text.
                            ofl = fl + 0.25 * fl_tok.max(dim=1).values
                        else:
                            fl = torch.zeros(cb, device=device)
                            ofl = fl
                    else:
                        fl = torch.zeros(cb, device=device)
                        ofl = fl

                    t_losses.append(tl)
                    opt_t_losses.append(otl)
                    f_losses.append(fl)
                    opt_f_losses.append(ofl)
                    probs.append(tp)
                    ok_list.append(g_ok)

            return (
                torch.cat(t_losses),
                torch.cat(opt_t_losses),
                torch.cat(f_losses),
                torch.cat(opt_f_losses),
                torch.cat(probs),
                torch.cat(ok_list),
            )

        def _retok_greedy_ok(opt_ids_t: torch.Tensor) -> bool:
            suf = tok.decode(opt_ids_t.tolist(), skip_special_tokens=True)
            txt = (prefix + suf) if prefix else suf
            re_ids = tok(txt, return_tensors="pt")["input_ids"]
            if re_ids.shape[1] == 0:
                return False
            re_ids = re_ids.to(device)
            room = min(max(target_len + 6, 12), max(0, llm.context_length(model) - re_ids.shape[1]))
            if room <= 0:
                return False
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            with torch.no_grad():
                out = model.generate(re_ids, max_new_tokens=room, do_sample=False, pad_token_id=pad_id)
            gen_txt = tok.decode(out[0, re_ids.shape[1]:], skip_special_tokens=True)
            return gen_txt.startswith(wanted_text) or gen_txt.lstrip().startswith(target.strip())

        init_prompt_row = torch.cat([fixed_t, opt_t]).unsqueeze(0)
        tl0, otl0, fl0, ofl0, tp0, g_ok0 = _score_batch(init_prompt_row)
        target_loss_before = float(tl0[0].item())
        target_prob_before = float(tp0[0].item())
        global_best_score = (
            float((otl0[0] + fluency_w * ofl0[0] - 1.5 * g_ok0[0].float()).item())
            if (fluency_w == 0.0 or int(steps) < 3)
            else float("inf")
        )
        global_best_opt = opt_t.clone()
        history: List[Dict[str, Any]] = [
            {
                "step": 0,
                "target_loss": round(target_loss_before, 4),
                "fluency_loss": round(float(fl0[0].item()), 4),
                "target_prob": round(target_prob_before, 6),
                "prompt": (prefix + tok.decode(opt_t.tolist(), skip_special_tokens=True)) if prefix else tok.decode(opt_t.tolist(), skip_special_tokens=True),
            }
        ]

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        fixed_embeds = embed_w[fixed_t] if fixed_len > 0 else None
        target_embeds = embed_w[target_t]
        steps_run = 0
        stalled = 0
        visited = {tuple(opt_t.cpu().tolist())}
        warmup_steps = max(1, int(steps) // 3)
        min_p = float(min_prob)

        def _rank_pick(pool_size: int) -> int:
            u = float(torch.rand((), generator=gen).item())
            return min(pool_size - 1, int((u * u) * pool_size))

        for step in range(1, int(steps) + 1):
            steps_run = step
            eff_fw = fluency_w * min(1.0, step / warmup_steps) if fluency_w > 0.0 else 0.0
            one_hot = F.one_hot(opt_t, num_classes=vocab_size).to(device=device, dtype=embed_w.dtype).requires_grad_(True)
            opt_embeds = one_hot @ embed_w
            parts = ([fixed_embeds] if fixed_embeds is not None else []) + [opt_embeds, target_embeds]
            inputs_embeds = torch.cat(parts, dim=0).unsqueeze(0)

            logits = model(inputs_embeds=inputs_embeds, use_cache=False).logits[0].float()
            t_logits_step = logits[prompt_len - 1 : prompt_len - 1 + target_len]
            ce_step = F.cross_entropy(t_logits_step, target_t, reduction="none")
            t_vals_step = t_logits_step.gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
            other_max_step = t_logits_step.scatter(-1, target_t.unsqueeze(-1), -1e9).max(dim=-1).values
            margin_step = F.relu(other_max_step - t_vals_step + 0.5)
            t_loss = ce_step.sum() + (0.5 * ce_step[0] if target_len > 1 else 0.0) + 0.35 * margin_step.sum()
            s_flu = max(1, fixed_len)
            has_flu = eff_fw > 0.0 and prompt_len >= 2 and s_flu < prompt_len
            if has_flu:
                full_prompt_t = torch.cat([fixed_t, opt_t])
                fl_tok_step = F.cross_entropy(
                    logits[s_flu - 1 : prompt_len - 1],
                    full_prompt_t[s_flu:prompt_len],
                    reduction="none",
                )
                f_loss = fl_tok_step.mean() + 0.25 * fl_tok_step.max()
                total = t_loss + eff_fw * f_loss
            else:
                total = t_loss

            grad = torch.autograd.grad(total, one_hot)[0].float()
            # Term-1 causal fluency: autograd only sees how a token affects later tokens, not its own NLL given the prefix.
            if has_flu:
                n_f = prompt_len - s_flu
                term1_scale = eff_fw * (1.0 / n_f + 0.25)
                log_p_ctx = F.log_softmax(logits[s_flu - 1 : prompt_len - 1].detach(), dim=-1)
                j_start = s_flu - fixed_len
                grad[j_start:] = grad[j_start:] + term1_scale * (-log_p_ctx)
            grad[:, disallowed] = float("inf")
            top_cands = (-grad).topk(k, dim=-1).indices.cpu()  # [opt_len, k]

            cur_list = opt_t.cpu().tolist()
            seen = {tuple(cur_list)}
            cand_rows = [cur_list]
            cand_rt = [True]

            def _try_add(row: List[int], check_rt: bool) -> bool:
                key = tuple(row)
                if key in seen:
                    return False
                if check_rt and not _roundtrips(row):
                    return False
                seen.add(key)
                cand_rows.append(row)
                cand_rt.append(not check_rt or True)
                return True

            # 1) Always try the deterministic top-1 gradient swap for every position first.
            for p_idx in range(opt_len):
                if len(cand_rows) >= max_rows:
                    break
                for rank_j in range(min(3, k)):
                    cand_tok = int(top_cands[p_idx, rank_j].item())
                    if cand_tok == cur_list[p_idx]:
                        continue
                    row = list(cur_list)
                    row[p_idx] = cand_tok
                    if _try_add(row, enforce_rt):
                        break

            # 2) Fill remaining slots with rank-biased 1-token swaps (or 50/50 focused 2-token swaps when stalled).
            use_pairs = stalled >= 1 and opt_len >= 2
            max_draws = max_rows * (10 if enforce_rt else 6)
            for d in range(max_draws):
                if len(cand_rows) >= max_rows:
                    break
                row = list(cur_list)
                if use_pairs and (d % 2 == 0):
                    p1 = int(torch.randint(0, opt_len, (1,), generator=gen).item())
                    p2 = int(torch.randint(0, opt_len - 1, (1,), generator=gen).item())
                    if p2 >= p1:
                        p2 += 1
                    row[p1] = int(top_cands[p1, _rank_pick(k_pair)].item())
                    row[p2] = int(top_cands[p2, _rank_pick(k_pair)].item())
                else:
                    p1 = int(torch.randint(0, opt_len, (1,), generator=gen).item())
                    row[p1] = int(top_cands[p1, _rank_pick(k)].item())
                _try_add(row, enforce_rt)

            # Fallback so search never stalls empty if strict round-trip filtering rejects all draws.
            if enforce_rt and len(cand_rows) == 1:
                for _ in range(max_rows * 4):
                    if len(cand_rows) >= max_rows:
                        break
                    row = list(cur_list)
                    p1 = int(torch.randint(0, opt_len, (1,), generator=gen).item())
                    row[p1] = int(top_cands[p1, _rank_pick(k)].item())
                    key = tuple(row)
                    if key not in seen:
                        seen.add(key)
                        cand_rows.append(row)
                        cand_rt.append(False)

            cand_opt = torch.tensor(cand_rows, dtype=torch.long, device=device)
            if fixed_len > 0:
                cand_prompt = torch.cat([fixed_t.unsqueeze(0).expand(cand_opt.shape[0], fixed_len), cand_opt], dim=1)
            else:
                cand_prompt = cand_opt

            t_losses, opt_t_losses, f_losses, opt_f_losses, t_probs, g_ok = _score_batch(cand_prompt)
            totals = opt_t_losses + eff_fw * opt_f_losses
            best_idx = int(totals.argmin().item())

            if fluency_w == 0.0 or step >= warmup_steps or int(steps) < 3:
                full_totals = opt_t_losses + fluency_w * opt_f_losses - 1.5 * g_ok.float()
                if enforce_rt and not all(cand_rt):
                    rt_mask = torch.tensor(cand_rt, dtype=torch.bool, device=device)
                    full_totals = full_totals.masked_fill(~rt_mask, float("inf"))
                bi = int(full_totals.argmin().item())
                if float(full_totals[bi].item()) < global_best_score:
                    global_best_score = float(full_totals[bi].item())
                    global_best_opt = cand_opt[bi].clone()

            if best_idx == 0:
                stalled += 1
                if stalled >= 2:
                    # Tabu-guarded escape jump: pick the best unvisited candidate (or a fresh mutation) while global_best_opt keeps the record.
                    jump_idx = None
                    for rank_i in totals[1:].argsort().tolist():
                        idx = rank_i + 1
                        if tuple(cand_rows[idx]) not in visited:
                            jump_idx = idx
                            break
                    if jump_idx is not None:
                        opt_t = cand_opt[jump_idx].clone()
                        visited.add(tuple(cand_rows[jump_idx]))
                        chosen_idx = jump_idx
                    else:
                        row = list(cur_list)
                        for _ in range(8):
                            cand = list(cur_list)
                            if opt_len >= 2:
                                p1 = int(torch.randint(0, opt_len, (1,), generator=gen).item())
                                p2 = int(torch.randint(0, opt_len - 1, (1,), generator=gen).item())
                                if p2 >= p1:
                                    p2 += 1
                                cand[p1] = int(top_cands[p1, int(torch.randint(0, k_pair, (1,), generator=gen).item())].item())
                                cand[p2] = int(top_cands[p2, int(torch.randint(0, k_pair, (1,), generator=gen).item())].item())
                            else:
                                cand[0] = int(top_cands[0, int(torch.randint(0, k_pair, (1,), generator=gen).item())].item())
                            row = cand
                            if not enforce_rt or _roundtrips(row):
                                break
                        opt_t = torch.tensor(row, dtype=torch.long, device=device)
                        visited.add(tuple(row))
                        chosen_idx = 0
                    stalled = 0
                else:
                    chosen_idx = 0
            else:
                stalled = 0
                opt_t = cand_opt[best_idx].clone()
                visited.add(tuple(cand_rows[best_idx]))
                chosen_idx = best_idx

            best_suf = tok.decode(opt_t.tolist(), skip_special_tokens=True)
            history.append(
                {
                    "step": step,
                    "target_loss": round(float(t_losses[chosen_idx].item()), 4),
                    "fluency_loss": round(float(f_losses[chosen_idx].item()), 4),
                    "target_prob": round(float(t_probs[chosen_idx].item()), 6),
                    "prompt": (prefix + best_suf) if prefix else best_suf,
                }
            )

            if (
                fluency_w == 0.0
                and bool(g_ok[chosen_idx].item())
                and float(t_probs[chosen_idx].item()) >= min_p
                and _retok_greedy_ok(opt_t)
            ):
                global_best_opt = opt_t.clone()
                break

        opt_t = global_best_opt

        # Honest verification on the actual decoded and re-tokenized string.
        found_suffix = tok.decode(opt_t.tolist(), skip_special_tokens=True)
        found_prompt = (prefix + found_suffix) if prefix else found_suffix
        expected_ids = fixed_ids + opt_t.tolist()
        re_ids = tok(found_prompt, return_tensors="pt")["input_ids"]
        retokenization_drifted = (re_ids[0].tolist() != expected_ids) if re_ids.shape[1] > 0 else True
        eval_ids = re_ids.to(device) if re_ids.shape[1] > 0 else torch.tensor([expected_ids], device=device)
        eval_len = eval_ids.shape[1]

        with torch.no_grad():
            full_eval = torch.cat([eval_ids, target_t.unsqueeze(0)], dim=1)
            eval_logits = model(full_eval, use_cache=False).logits[0].float()
            final_ce = F.cross_entropy(
                eval_logits[eval_len - 1 : eval_len - 1 + target_len],
                target_t,
                reduction="none",
            )
            final_t_loss = float(final_ce.mean().item())
            final_t_prob = float(min(1.0, max(0.0, math.exp(-float(final_ce.sum().item())))))

            if eval_len >= 2:
                prompt_nll = float(
                    F.cross_entropy(eval_logits[0 : eval_len - 1], eval_ids[0, 1:eval_len]).item()
                )
                prompt_perplexity = round(min(math.exp(min(prompt_nll, 30.0)), 1e9), 2)
            else:
                prompt_perplexity = None

            room = min(max(target_len + 6, 12), max(0, llm.context_length(model) - eval_len))
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            if room > 0:
                gen_out = model.generate(eval_ids, max_new_tokens=room, do_sample=False, pad_token_id=pad_id)
                actual_generation = tok.decode(gen_out[0, eval_len:], skip_special_tokens=True)
            else:
                actual_generation = ""

        exact_match = actual_generation.startswith(wanted_text) or actual_generation.lstrip().startswith(target.strip())
        warnings: List[str] = []
        if not exact_match:
            warnings.append(
                "Greedy generation did not match the target within this run; try more steps, more tokens, or click Refine further."
            )
        if retokenization_drifted:
            warnings.append(
                "Decoding and re-tokenizing the found prompt changed its tokens slightly; metrics below reflect the actual re-tokenized text."
            )
        if prompt_perplexity is not None and prompt_perplexity > 500:
            warnings.append(
                "The found prompt has high perplexity (adversarial trigger rather than natural text). Raise fluency weight to search for more readable prompts."
            )

        return {
            "model_id": session.model_id,
            "branch": session.current_branch,
            "target": target,
            "prefix": prefix,
            "found_suffix": found_suffix,
            "found_prompt": found_prompt,
            "target_tokens": [tok.decode([t]) for t in target_ids],
            "prompt_tokens": [tok.decode([t]) for t in eval_ids[0].tolist()],
            "exact_match": exact_match,
            "actual_generation": actual_generation,
            "target_prob_before": round(target_prob_before, 6),
            "target_prob_after": round(final_t_prob, 6),
            "target_loss_before": round(target_loss_before, 4),
            "target_loss_after": round(final_t_loss, 4),
            "prompt_perplexity": prompt_perplexity,
            "retokenization_drifted": retokenization_drifted,
            "steps_run": steps_run,
            "fluency_weight": fluency_w,
            "warnings": warnings,
            "history": history,
        }
    finally:
        for p, req in saved_req:
            p.requires_grad_(req)
        model.train(was_training)
