"""MGSM: greedy generation with final-number extraction (FR-6).

The prompt is lm-evaluation-harness's zero-shot `mgsm_native_cot`: each language is asked in
its own language ("ప్రశ్న: {q}\\nదశలవారీగా సమాధానం:"), generation stops at the next question
marker or EOS, and at most 256 tokens are generated.

Scoring takes the *last* number in the output, like lm-eval's flexible-extract, but also
reads native-script digits (Bengali, Telugu, Thai, ...) and thousands separators. ASCII-only
extraction would turn a model answering "১৮" into a fake Bengali quality gap (PRD risk table).
`correct_ascii` keeps the ASCII-only reading for the K1 comparison with lm-eval, and
`extraction_failed` flags outputs with no number at all, reported per language.

Decoding is pure greedy: Qwen's generation_config sets repetition_penalty=1.1, which is
overridden to 1.0 (speculative exactness needs plain argmax). An lm-eval cross-check must pass
`--gen_kwargs repetition_penalty=1.0` to match.

Batches use left padding. In FP16, padding and batch composition can move near-tied greedy
choices, so `batch_size` is logged per row.
"""

from __future__ import annotations

import re
import string
import time
import unicodedata
from collections.abc import Iterator, Sequence

import torch

from whopays.config import RunConfig
from whopays.tasks import register

MAX_NEW_TOKENS = 256
# KV policies generated in batches like the full cache. The 4-bit cache qualifies because each
# row's KIVI groups start at its own first real token (kv.policies.set_padding), so batching
# changes only FP16 batch numerics, as for the full cache; tests check rows equal batch-1 rows
# in fp32.
# Eviction batches through `_generate_evicting`, which keeps each row's own sink and recent
# tokens. Speculative decoding always runs one sequence at a time (speed grid).
BATCHED_KV = {"full", "quant4", "evict"}

# lm-eval mgsm utils.py: question marker and "step-by-step answer" cue per language.
PROMPTS = {
    "bn": ("প্রশ্ন:", "ধাপে ধাপে উত্তর:"),
    "de": ("Frage:", "Schritt-für-Schritt-Antwort:"),
    "en": ("Question:", "Step-by-Step Answer:"),
    "es": ("Pregunta:", "Respuesta paso a paso:"),
    "fr": ("Question :", "Réponse étape par étape :"),
    "ru": ("Задача:", "Пошаговоерешение:"),
    "sw": ("Swali:", "Jibu la Hatua kwa Hatua:"),
    "te": ("ప్రశ్న:", "దశలవారీగా సమాధానం:"),
    "th": ("โจทย์:", "คำตอบทีละขั้นตอน:"),
    "ja": ("問題：", "ステップごとの答え:"),
    "zh": ("问题：", "逐步解答:"),
}

# Any Unicode decimal digit, optionally signed, with , or . groups: "1,234.5", "১৮", "-3".
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")
_ASCII_NUMBER = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")  # lm-eval flexible-extract


def build_prompt(lang: str, question: str) -> str:
    q_marker, answer_cue = PROMPTS[lang]
    return f"{q_marker} {question}\n{answer_cue}"


def _to_number(token: str) -> float | None:
    s = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in token).rstrip(".,")
    if "," in s and "." in s:  # the later separator is the decimal mark: 1,234.5 / 1.234,5
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        groups = s.split(sep)
        lead = groups[0].lstrip("-")
        thousands = (len(groups) > 2 or len(groups[-1]) == 3) and lead not in ("", "0")
        s = "".join(groups) if thousands else s.replace(sep, ".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_number(text: str) -> float | None:
    """Last number in `text`, any script; None when there is none."""
    for match in reversed(_NUMBER.findall(text)):
        value = _to_number(match)
        if value is not None:
            return value
    return None


def extract_ascii_lmeval(text: str) -> str | None:
    """lm-eval flexible-extract plus its ignore_punctuation: last ASCII match, punctuation off."""
    matches = _ASCII_NUMBER.findall(text)
    if not matches:
        return None
    last = matches[-1][0] or matches[-1][1]
    return last.translate(str.maketrans("", "", string.punctuation)) or None


# Exploratory re-score only (DECISIONS 2026-11-15); never the primary score.
# lm-eval 0.4.13 mgsm_native_cot strict-match phrases, copied from its generated task YAMLs
# (Bengali's pattern there is English).
LMEVAL_STRICT = {
    "bn": "The answer is", "de": "Die Antwort lautet", "en": "The answer is",
    "es": "La respuesta es", "fr": "La réponse est", "ja": "答えは", "ru": "Ответ —",
    "sw": "Jibu ni", "te": "సమాధానం", "th": "คำตอบคือ", "zh": "答案是",
}
# The answer word of each language, taken from those phrases or from lm-eval's answer cue
# (PROMPTS[lang][1]); tests check every word appears there. Matched case-insensitively.
ANSWER_WORDS = {
    "bn": "উত্তর", "de": "Antwort", "en": "answer", "es": "respuesta", "fr": "réponse",
    "ja": "答え", "ru": "Ответ", "sw": "Jibu", "te": "సమాధానం", "th": "คำตอบ", "zh": "答案",
}


def extract_after_answer_word(text: str, lang: str) -> tuple[float | None, bool]:
    """First number after the last answer word that has one; else the last number.

    The text is first cut at the earliest question marker of any MGSM language, so a
    continuation that starts a new problem cannot supply the answer. Returns (value, used),
    where `used` says whether an answer word supplied the value. This reads a stated answer
    even when the model restates question numbers after it ("Answer: 7 dozens in 4 weeks"),
    which last-number extraction scores as 4.
    """
    cuts = [i for i in (text.find(q) for q, _ in PROMPTS.values()) if i >= 0]
    text = text[:min(cuts)] if cuts else text
    word = re.compile(re.escape(ANSWER_WORDS[lang]), re.IGNORECASE)
    for match in reversed(list(word.finditer(text))):
        for token in _NUMBER.findall(text[match.end():]):
            value = _to_number(token)
            if value is not None:
                return value, True
    return extract_number(text), False


def truncate_at_stop(text: str, lang: str) -> tuple[str, bool]:
    marker = PROMPTS[lang][0]
    idx = text.find(marker)
    return (text[:idx], True) if idx >= 0 else (text, False)


@torch.no_grad()
def generate_batch(bundle, cfg: RunConfig, prompts: Sequence[str]) -> list[dict]:
    if cfg.spec and bundle.draft is None:
        raise NotImplementedError("M2 speculative generation needs a bundle loaded with a draft")
    if cfg.spec or cfg.timing or cfg.kv not in BATCHED_KV:
        from whopays.decoding.speculative import generate

        results = []
        for prompt in prompts:
            ids = bundle.tokenizer.encode(prompt, add_special_tokens=True)
            started = time.perf_counter()
            decoded = generate(bundle, cfg, ids, max_new_tokens=MAX_NEW_TOKENS,
                               stop_strings=[PROMPTS[cfg.lang][0]])
            if bundle.device == "cuda":
                torch.cuda.synchronize()
            tokens = decoded.pop("token_ids")
            results.append({**decoded, "input_tokens": len(ids), "output_tokens": len(tokens),
                            "text": bundle.tokenizer.decode(tokens, skip_special_tokens=True),
                            "batch_size": 1, "effective_batch_size": 1,
                            "requested_batch_size": cfg.batch_size,
                            "wall_time_s": round(time.perf_counter() - started, 4)})
        return results
    tok, model = bundle.tokenizer, bundle.model
    tok.padding_side = "left"
    enc = tok(list(prompts), return_tensors="pt", padding=True).to(bundle.device)
    if cfg.kv == "evict":
        return _generate_evicting(bundle, cfg, enc)
    extra = {}
    if cfg.kv == "quant4":
        from whopays.kv.policies import new_cache, set_padding

        extra["past_key_values"] = new_cache(cfg, model)
        set_padding(extra["past_key_values"], enc["attention_mask"])
    out = model.generate(
        **enc, **extra, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
        stop_strings=[PROMPTS[cfg.lang][0]], tokenizer=tok,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        # Pure greedy: override Qwen's generation_config (repetition_penalty=1.1, sampling
        # params), which would otherwise apply even with do_sample=False.
        repetition_penalty=1.0, top_p=None, top_k=None, temperature=None,
    )
    results = []
    width = enc["input_ids"].shape[1]
    for row, mask in zip(out, enc["attention_mask"], strict=True):
        gen = row[width:].tolist()
        eos = {tok.eos_token_id, tok.pad_token_id} - {None}
        n_out = next((i + 1 for i, t in enumerate(gen) if t in eos), len(gen))
        results.append({"input_tokens": int(mask.sum()), "output_tokens": n_out,
                        "text": tok.decode(gen[:n_out], skip_special_tokens=True)})
    return results


def _evict_rows(cache, mask: torch.Tensor, budget: int) -> torch.Tensor:
    """Apply sink+recent eviction to every row of a left-padded batch; return the new mask.

    Each row holds left padding followed by its real tokens. A row with more than `budget`
    real tokens keeps its first `min(4, budget)` real tokens and its last `budget - sink`; a row
    with fewer keeps its last `budget` columns, padding still masked. That is what
    `kv.policies` does to the same sequence alone (sink+recent; nothing evicted at or under the
    budget). Keys keep their RoPE rotation, so callers pass absolute positions.
    """
    width = mask.shape[1]
    if width <= budget:
        return mask
    sink = min(4, budget)
    recent = budget - sink
    n_real = mask.sum(dim=1)
    first = width - n_real  # real tokens are contiguous at the right
    arange = torch.arange(budget, device=mask.device)
    tail = torch.arange(width - budget, width, device=mask.device).expand(len(mask), budget)
    head = torch.where(arange < sink, first[:, None] + arange,
                       width - recent + (arange - sink))
    index = torch.where((n_real > budget)[:, None], head, tail)
    for layer in cache.layers:
        gather = index[:, None, :, None].expand(-1, layer.keys.shape[1], -1, layer.keys.shape[-1])
        layer.keys = layer.keys.gather(2, gather)
        layer.values = layer.values.gather(2, gather)
    return mask.gather(1, index)


def _generate_evicting(bundle, cfg: RunConfig, enc) -> list[dict]:
    """Greedy batched generation under the fixed-budget eviction policy.

    `model.generate` derives positions from the attention mask, which is wrong once columns are
    evicted, so this loop passes each row's absolute positions. It mirrors the sequential loop
    in `decoding.speculative`: evict after prefill and after every accepted token; a row stops
    at EOS or once its decoded text contains the stop string (that token is kept).
    """
    from transformers import DynamicCache

    tok, model = bundle.tokenizer, bundle.model
    ids, mask = enc["input_ids"], enc["attention_mask"].long()
    eos = {tok.eos_token_id} | set(_as_list(getattr(model.generation_config, "eos_token_id",
                                                    None)))
    eos -= {None}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop = PROMPTS[cfg.lang][0]
    n_prompt = mask.sum(dim=1)
    cache = DynamicCache(config=model.config)
    positions = (mask.cumsum(dim=1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                past_key_values=cache, use_cache=True)
    cache = out.past_key_values
    mask = _evict_rows(cache, mask, cfg.kv_budget)
    logits = out.logits[:, -1]
    generated: list[list[int]] = [[] for _ in range(len(ids))]
    done = [False] * len(ids)
    for step in range(MAX_NEW_TOKENS):
        tokens = logits.argmax(dim=-1).tolist()
        for i, token in enumerate(tokens):
            if done[i]:
                continue
            generated[i].append(token)
            if token in eos or stop in tok.decode(generated[i], skip_special_tokens=True):
                done[i] = True
        if all(done) or step == MAX_NEW_TOKENS - 1:
            break
        feed = torch.tensor([[pad if d else t] for t, d in zip(tokens, done, strict=True)],
                            device=ids.device)
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        out = model(input_ids=feed, attention_mask=mask,
                    position_ids=(n_prompt + step)[:, None], past_key_values=cache,
                    use_cache=True)
        cache = out.past_key_values
        mask = _evict_rows(cache, mask, cfg.kv_budget)
        logits = out.logits[:, -1]
    return [{"input_tokens": int(n), "output_tokens": len(gen),
             "text": tok.decode(gen, skip_special_tokens=True)}
            for n, gen in zip(n_prompt.tolist(), generated, strict=True)]


def _as_list(value) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def score_items(cfg: RunConfig, bundle, items: Sequence[dict], skip: set[str]) -> Iterator[dict]:
    if cfg.timing and items and not getattr(bundle, "warmed_up", False):
        # The first generation after a model load is slower; the first cell must not pay for it.
        generate_batch(bundle, cfg, [build_prompt(cfg.lang, items[0]["question"])])
        bundle.warmed_up = True
    # Keep original padding and batch composition when resuming a partial batch.
    for start in range(0, len(items), cfg.batch_size):
        batch = items[start : start + cfg.batch_size]
        if all(it["item_id"] in skip for it in batch):
            continue
        if bundle.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gens = generate_batch(bundle, cfg, [build_prompt(cfg.lang, it["question"]) for it in batch])
        if bundle.device == "cuda":
            torch.cuda.synchronize()
        per_item = (time.perf_counter() - t0) / len(batch)
        for item, gen in zip(batch, gens, strict=True):
            if item["item_id"] in skip:
                continue
            text, stopped = truncate_at_stop(gen["text"], cfg.lang)
            pred = extract_number(text)
            ascii_pred = extract_ascii_lmeval(text)
            yield {
                "item_id": item["item_id"],
                "gold": item["gold"],
                "pred_number": pred,
                "correct": pred is not None and abs(pred - item["gold"]) < 1e-6,
                "correct_ascii": ascii_pred == str(item["gold"]),
                "extraction_failed": pred is None,
                "output_text": text,
                "stopped_at_question": stopped,
                "hit_max_tokens": gen["output_tokens"] >= MAX_NEW_TOKENS,
                "input_tokens": gen["input_tokens"],
                "output_tokens": gen["output_tokens"],
                "batch_size": gen.get("batch_size", cfg.batch_size),
                "wall_time_s": gen.get("wall_time_s", round(per_item, 4)),
                **{key: value for key, value in gen.items()
                   if key not in {"text", "input_tokens", "output_tokens", "batch_size",
                                  "wall_time_s"}},
            }


@register("mgsm")
def run(cfg: RunConfig, bundle, skip: set[str]) -> Iterator[dict]:
    from whopays.datasets import mgsm

    items = mgsm(cfg.lang)
    yield from score_items(cfg, bundle, items[: cfg.limit] if cfg.limit else items, skip)
