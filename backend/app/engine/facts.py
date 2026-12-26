"""Change one fact: a rank-one change to one MLP layer of a Transformer.

A simplified method, not full ROME. The change is v·uᵀ: u is what the layer receives at the
subject's last word (minus what it shares with the control prompts and with the same sentence about
the 26 subjects the model sees as most like this one), so the change fires where this subject
appears and not for "any basketball player", and v is found by gradient descent on the prompt
behind a few lead-ins (and any extra phrasings) while those sentences are kept unchanged.

Keying on the subject matters: keyed on the prompt's last word ("…located in the city of"), the
edit rewrites every sentence that ends that way, whatever it is about.

The control prompts are trained to stay put, so they cannot show side effects. The report
therefore also checks sentences the edit never saw: the held-out check sentences, the same
sentence about other subjects, and rewordings of the fact.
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

# Held out: never trained on, so they measure side effects honestly. Keep them disjoint from CONTROLS.
CHECKS = (
    "The capital of France is",
    "In 1969, astronauts first landed on the",
    "The best way to learn a language is to",
    "Photosynthesis turns sunlight into",
    "He paid for the coffee and walked out of the",
    "The stock market fell sharply after the",
    "Once upon a time, there was a",
    "The Statue of Liberty is located in the city of",
)

# Other subjects for the same sentence: an edit that leaks to them is not about its subject.
# Only measured, never trained on: a fixed sanity check next to the closest held-out subjects.
OTHER_SUBJECTS = ("The Statue of Liberty", "Albert Einstein", "The Great Wall of China", "Mount Everest")

# Candidates for "other subjects". Each edit ranks them by how alike the model sees them and the
# subject, trains on the closest to stay unchanged, and holds out some just as close to measure leaks:
# an edit to Michael Jordan leaks to LeBron James, not to Toyota. Keep OTHER_SUBJECTS out of it.
SUBJECT_POOL = (
    # sport
    "LeBron James", "Kobe Bryant", "Shaquille O'Neal", "Stephen Curry", "Tiger Woods", "Roger Federer",
    "Serena Williams", "Lionel Messi", "Cristiano Ronaldo", "Usain Bolt", "Michael Phelps", "Tom Brady",
    "Babe Ruth", "Muhammad Ali", "Wayne Gretzky", "Sachin Tendulkar", "Rafael Nadal", "Pele",
    # film
    "Catherine Deneuve", "Gerard Depardieu", "Brigitte Bardot", "Juliette Binoche", "Marion Cotillard",
    "Tom Hanks", "Meryl Streep", "Leonardo DiCaprio", "Sophia Loren", "Penelope Cruz", "Jackie Chan",
    "Shah Rukh Khan", "Charlie Chaplin", "Marilyn Monroe",
    # science, art, writing, music
    "Isaac Newton", "Marie Curie", "Charles Darwin", "Nikola Tesla", "Galileo Galilei", "Stephen Hawking",
    "William Shakespeare", "Leonardo da Vinci", "Pablo Picasso", "Vincent van Gogh", "Mark Twain",
    "Leo Tolstoy", "Victor Hugo", "Jane Austen", "The Beatles", "Elvis Presley", "Beyonce", "Mozart",
    "Ludwig van Beethoven", "Taylor Swift",
    # politics and history
    "Barack Obama", "Winston Churchill", "Napoleon Bonaparte", "Angela Merkel", "Mahatma Gandhi",
    "Abraham Lincoln", "Julius Caesar", "Cleopatra", "Queen Elizabeth", "Vladimir Putin",
    # buildings and landmarks
    "The Colosseum", "Big Ben", "The Golden Gate Bridge", "The Taj Mahal", "The Sydney Opera House",
    "Machu Picchu", "The Kremlin", "Stonehenge", "The Acropolis", "The Louvre", "Notre-Dame Cathedral",
    "The Arc de Triomphe", "The Leaning Tower of Pisa", "The Brandenburg Gate", "The Empire State Building",
    "Buckingham Palace", "The Sagrada Familia", "The Parthenon", "Times Square", "The Space Needle",
    "The Vatican", "The White House", "The Burj Khalifa", "Angkor Wat",
    # nature
    "Niagara Falls", "Mount Fuji", "The Amazon River", "The Sahara Desert", "Lake Victoria",
    "The Grand Canyon", "Mount Kilimanjaro", "The Nile", "The Alps", "The Pacific Ocean",
    # places
    "Tokyo", "London", "Berlin", "Madrid", "Moscow", "Cairo", "Sydney", "Toronto", "Mumbai", "Rome",
    "Paris", "Germany", "Brazil", "Canada", "Japan", "India", "Italy", "Spain", "Mexico", "Egypt",
    "France", "China", "Australia", "Russia",
    # companies and things
    "Toyota", "Apple", "Microsoft", "Google", "Nike", "Coca-Cola", "Samsung", "IBM", "Ferrari",
    "Nintendo", "Amazon", "Netflix", "The Titanic", "Bitcoin", "The iPhone", "The Moon", "Mars",
    # fiction
    "Harry Potter", "Sherlock Holmes", "Mickey Mouse", "Superman", "Batman", "Frodo Baggins",
)
CLOSEST = 30  # how many of the pool's closest subjects to use; every 7th is held out


def _find_last(seq: List[int], sub: List[int]) -> int:
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i + len(sub) - 1
    return -1


# Neutral lead-ins: training on the prompt behind each makes the edit about the subject, not about
# one exact string of words (as ROME does with random prefixes). "" must stay first.
PREFIXES = ("", "Here is a fact. ", "I looked it up. ", "Quick question. ")


@torch.backends.cudnn.flags(enabled=False)  # cuDNN can't train LSTM/GRU parts in eval mode
def change(model, tokenizer, device: str, prompt: str, answer: str, block: int,
           controls: List[str] = CONTROLS, steps: int = 80, subject: Optional[str] = None,
           rewordings: List[str] = (), checks: List[str] = CHECKS, train_on: List[str] = ()) -> Dict[str, Any]:
    blocks = llm.find_blocks(model)
    if not 0 <= block < len(blocks):
        raise ValueError(f"There is no block {block}; this model has {len(blocks)}.")
    layer = model.get_submodule(llm.mlp_layers(model, blocks[block])[1])

    def encode(text: str, special: bool = True) -> List[int]:
        return tokenizer(text, add_special_tokens=special)["input_ids"]

    def pad(seqs: List[List[int]]) -> torch.Tensor:
        # right-padded: a causal model never looks ahead, so padding changes nothing before it
        n = max(map(len, seqs))
        return torch.tensor([s + [s[-1]] * (n - len(s)) for s in seqs], device=device)

    def last_log_probs(seqs: List[List[int]]) -> torch.Tensor:
        logits = model(pad(seqs), use_cache=False).logits
        return F.log_softmax(logits[torch.arange(len(seqs)), [len(s) - 1 for s in seqs]].float(), -1)

    start = encode(prompt)
    if not answer.strip() or not start:
        raise ValueError("Give both a prompt and the answer you want.")
    # with a leading space, the way the word would follow the prompt
    wanted = encode(answer if answer.startswith(" ") else f" {answer}", special=False)
    if not wanted or len(wanted) > 16 or len(start) + len(wanted) + 8 > llm.MAX_TOKENS:
        raise ValueError("The answer must be 1 to 16 tokens, and the prompt short enough for the model.")
    subject = subject.strip() if subject and subject.strip() else None

    def key_spot(seq: List[int]) -> tuple:  # (position of the subject's last token, its length)
        if not subject:
            return len(seq) - 1, 1
        return max((_find_last(seq, t), len(t)) for t in (encode(subject, False), encode(" " + subject, False)) if t)

    at, span = key_spot(start)
    if at < 0:
        raise ValueError(f"The subject {subject!r} does not appear in the prompt.")
    train_on = [t for t in train_on if t.strip() and t != prompt]
    if subject and any(subject not in t for t in train_on):
        raise ValueError(f"Every extra phrasing to train on must contain the subject {subject!r}.")
    # the prompt behind each lead-in, plus any other phrasings of the fact the user gave to train on
    # (lead-ins only with a subject: without one, the edit keys on the last word, the same in each)
    leads = PREFIXES if subject else PREFIXES[:1]
    heads = [h for h in (encode(t) for t in [*(p + prompt for p in leads), *train_on]) if key_spot(h)[0] >= 0]
    spots = [key_spot(h) for h in heads]
    others = [o for o in (encode(c) for c in controls) if o]

    def layer_inputs(seqs: List[List[int]]) -> List[torch.Tensor]:  # what the edited layer receives, per text
        got: List[torch.Tensor] = []
        spy = layer.register_forward_hook(lambda _m, inp, _out: got.append(inp[0].detach()))
        try:
            with torch.no_grad():
                model(pad(seqs), use_cache=False)
        finally:
            spy.remove()
        return [got[0][i, :len(q)] for i, q in enumerate(seqs)]

    own, ctrl = layer_inputs(heads), layer_inputs(others) if others else []
    key = torch.stack([h[a] for h, (a, _) in zip(own, spots)]).float().mean(0)

    # the other subjects the model sees as most like this one: the closest are trained to stay
    # unchanged, and every 7th of them is held out to measure leaks honestly
    kept_names: List[str] = []
    close_held: List[str] = []
    kept, keep = [], []
    if subject:
        pool = [s for s in SUBJECT_POOL if s.lower() not in subject.lower() and subject.lower() not in s.lower()]
        texts = [encode(prompt.replace(subject, s, 1)) for s in pool]
        acts = layer_inputs(texts)
        spot_of = [_find_last(t, encode(" " + s, False)) if _find_last(t, encode(" " + s, False)) >= 0
                   else _find_last(t, encode(s, False)) for t, s in zip(texts, pool)]
        like = [float(F.cosine_similarity(a[i].float(), key, 0)) if i >= 0 else -2.0 for a, i in zip(acts, spot_of)]
        order = sorted(range(len(pool)), key=lambda i: -like[i])[:CLOSEST]
        held_ids = set(order[2::7])
        kept_ids = [i for i in order if i not in held_ids]
        kept_names, close_held = [pool[i] for i in kept_ids], [pool[i] for i in order if i in held_ids]
        kept, keep = [texts[i] for i in kept_ids], [acts[i] for i in kept_ids]
    with torch.no_grad():
        usual = last_log_probs(others + kept)
    # The edit should fire on the subject only: not on the prompt's other words, which sentences about
    # other subjects share ("…is located in the city of"), not on the same sentence about other
    # subjects (every word), and not on the controls.
    rows = [h[[i for i in range(len(h)) if not a - sp < i <= a]] for h, (a, sp) in zip(own, spots)]
    rows += [*keep, *(c[-1:] for c in ctrl), *(c[:-1] for c in ctrl)]
    # remove the directions those positions use (SVD: only directions really there, unlike QR on
    # dependent rows); at most a quarter of them, or a small model's key has nothing left to act on
    _, size, vh = torch.linalg.svd(torch.cat(rows).float(), full_matrices=False)
    basis = vh[size > 1e-4 * size[0]][: max(1, key.numel() // 4)].T
    u = key - basis @ (basis.T @ key)
    if u.norm() < 1e-6:
        u = key.clone()
    u = u / u.norm()
    reach = float(key @ u)
    if abs(reach) < 1e-6:
        raise ValueError("This layer receives nothing for that prompt; try another block.")

    want = torch.tensor(wanted, device=device)

    def answer_log_prob(texts: List[List[int]]) -> torch.Tensor:  # one log-chance of the answer per text
        logp = F.log_softmax(model(pad([t + wanted for t in texts]), use_cache=False).logits.float(), -1)
        return torch.stack([logp[i, len(t) - 1:len(t) - 1 + len(wanted)].gather(1, want[:, None]).sum()
                            for i, t in enumerate(texts)])

    def probe(texts: List[str]) -> List[tuple]:  # (text, top word, chance of the answer)
        if not texts:
            return []
        seqs = [encode(t) for t in texts]
        top = last_log_probs(seqs).argmax(-1).tolist()
        return list(zip(texts, (tokenizer.decode([t]) for t in top), answer_log_prob(seqs).exp().tolist()))

    rewordings = [r for r in rewordings if r.strip()]
    # other subjects in the prompt and in each rewording: never trained on, so leaks show here
    neighbours = [t.replace(subject, s, 1) for t in [prompt, *rewordings] if subject in t
                  for s in [*close_held, *OTHER_SUBJECTS] if s.lower() != subject.lower()] if subject else []
    held = [c for c in checks if c.strip() and c not in controls and c != prompt and c not in rewordings
            and c not in train_on]

    def survey() -> Dict[str, Any]:
        with torch.no_grad():
            return {"checks": last_log_probs([encode(t) for t in held]) if held else None,
                    "neighbours": probe(neighbours), "rewordings": probe(rewordings)}

    was = survey()
    out_size = layer.weight.shape[1 if layer.__class__.__name__ == "Conv1D" else 0]
    v = torch.zeros(out_size, device=device, requires_grad=True)
    optimiser = torch.optim.Adam([v], lr=0.1 / abs(reach))
    nudge = layer.register_forward_hook(
        lambda _m, inp, out: out + (inp[0] @ u.to(out.dtype)).unsqueeze(-1) * v.to(out.dtype))
    with torch.no_grad():
        before = float(answer_log_prob([start])[0].exp())
    used = 0
    try:
        for used in range(1, steps + 1):
            log_ps = answer_log_prob(heads)
            log_p = log_ps.mean()
            kl = (usual.exp() * (usual - last_log_probs(others + kept))).sum(-1)
            drift = kl[:len(others)].sum() / max(1, len(others)) + kl[len(others):].sum() / max(1, len(kept))
            if log_ps.min().item() > -0.2 and used > 1:  # every lead-in, not just on average
                break
            loss = -log_p + 5.0 * drift + 1e-3 * (v * reach).pow(2).mean()
            v.grad = torch.autograd.grad(loss, v)[0]
            optimiser.step()
    finally:
        nudge.remove()

    with torch.no_grad():
        delta = torch.outer(v.detach(), u).to(layer.weight.dtype)  # (out, in)
        layer.weight += delta.T if layer.__class__.__name__ == "Conv1D" else delta
        after = float(answer_log_prob([start])[0].exp())
        now_c = last_log_probs(others) if others else usual[:0]

    def word(lp: torch.Tensor) -> str:
        return tokenizer.decode([int(lp.argmax())])

    def kl_of(a: torch.Tensor, b: torch.Tensor) -> float:
        return round(max(0.0, float((a.exp() * (a - b)).sum())), 4)

    moved = [{"prompt": t, "was": word(a), "now": word(b), "kl": kl_of(a, b)}
             for t, a, b in zip([c for c in controls if encode(c)], usual, now_c)]
    now = survey()
    checked = [{"prompt": t, "was": word(a), "now": word(b), "kl": kl_of(a, b)}
               for t, a, b in zip(held, was["checks"], now["checks"])] if held else []

    def paired(key: str) -> List[Dict[str, Any]]:
        return [{"prompt": t, "was": w0, "now": w1, "answer_before": round(p0, 4), "answer_after": round(p1, 4)}
                for (t, w0, p0), (_, w1, p1) in zip(was[key], now[key])]

    leaks = [n for n in paired("neighbours") if n["answer_after"] > max(0.1, 3 * n["answer_before"])]
    warnings = []
    if not subject:
        warnings.append("No subject given: the edit keys on the prompt's last word, so other sentences "
                        "ending the same way may change too. Give the subject to key on it instead.")
    if leaks:
        warnings.append(f"The new answer also appears for other subjects ({len(leaks)} of {len(neighbours)}): "
                        "the edit is not specific to this subject.")
    if subject and block == len(blocks) - 1 and at < len(start) - 1:
        warnings.append("This is the last block: no later block can carry a change at the subject to the "
                        "answer. Pick an earlier block.")
    if any(c["kl"] > 0.5 for c in checked):
        warnings.append("Some held-out check sentences changed noticeably.")
    return {"block": block, "before": before, "after": after, "steps": used, "subject": subject,
            "controls": moved, "controls_note": "Trained to stay the same, so they cannot show side effects.",
            "checks": checked, "neighbours": paired("neighbours"), "rewordings": paired("rewordings"),
            "kept_subjects": kept_names, "warnings": warnings}
