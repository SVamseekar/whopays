"""Run C of the mechanism paper: do its claims hold outside Qwen2.5-1.5B?

Rules fixed before any run: docs/paper2/decisions/2026-12-26-second-model.md. They name no
language in advance, because the worst-served language may differ between models.
`table`: arm, seed, lang, increase (held-out FLORES NLL increase per sentence over FP16, nats)
and tokens (mean tokens of the same sentences). `errors`: arm, seed, lang, error (relative
output error, mean over layers).
"""
from __future__ import annotations

import pandas as pd

from whopays.languages import CODES
from whopays.parityquant import mechanism as me

RANK_LIMIT = -0.5


def _direction(values, up: str, down: str) -> str:
    return up if (values > 0).all() else down if (values < 0).all() else "UNRESOLVED"


def decide(table: pd.DataFrame, errors: pd.DataFrame, *, seeds: int = 3) -> dict:
    """Four verdicts and their summary for one model.

    unit: is the worst language per sentence another one than per token, in every seed of
    *pooled*? layer_error: does the relative error under *energy* rank languages against their
    loss per sentence? relative: does minimax on that error raise the loss of the worst of 11
    languages over *energy* in every seed? tokens: does the same step on error times tokens
    lower it in every seed, by more on average than the range of *energy*?
    HOLDS needs layer_error REVERSED and relative BACKFIRES.
    """
    error = errors[errors.arm == "energy"]
    if not me._complete(table, me.ARMS, seeds) or not me._complete(error, ("energy",), seeds):
        return {"verdict": "INCOMPLETE"}
    pooled = table[table.arm == "pooled"].assign(per_token=lambda t: t.increase / t.tokens)
    by_seed = pooled.set_index("lang").groupby("seed")
    ends = pd.DataFrame({"worst_sentence": by_seed.increase.idxmax(),
                         "worst_token": by_seed.per_token.idxmax(),
                         "least_token": by_seed.per_token.idxmin()})
    differs = ends.worst_sentence != ends.worst_token
    unit = "DEPENDS" if differs.all() else "SAME" if not differs.any() else "MIXED"

    both = table[table.arm == "energy"].merge(error, on=["arm", "seed", "lang"],
                                              validate="one_to_one")
    ranks = both.groupby("seed")[["increase", "error"]].apply(
        lambda g: g.increase.corr(g.error, method="spearman"))
    reversed_ = bool((ranks < 0).all() and ranks.mean() <= RANK_LIMIT)
    layer_error = ("REVERSED" if reversed_ else "ALIGNED" if (ranks > 0).all()
                   else "UNRESOLVED")

    worst = table.groupby(["seed", "arm"]).increase.max().unstack()
    harm, gain = worst.minimax - worst.energy, worst.energy - worst.minimax_tokens
    spread = float(worst.energy.max() - worst.energy.min())
    relative = _direction(harm, "BACKFIRES", "PROTECTS")
    tokens = _direction(gain, "HELPS", "HARMS")
    if tokens == "HELPS" and gain.mean() <= spread:
        tokens = "UNRESOLVED"
    verdict = ("HOLDS" if reversed_ and relative == "BACKFIRES" else
               "CONTRADICTED" if layer_error == "ALIGNED" or relative == "PROTECTS" else
               "UNRESOLVED")
    return {"verdict": verdict, "unit": unit, "layer_error": layer_error, "relative": relative,
            "tokens": tokens,
            "one_language_at_both_ends": bool((ends.worst_sentence == ends.least_token).all()
                                              and ends.worst_sentence.nunique() == 1),
            "ends": ends.reset_index().to_dict("records"), "ranks": ranks.tolist(),
            "harm": harm.tolist(), "gain": gain.tolist(), "energy_range": spread,
            "act_order": me.decide_act_order(table, seeds=seeds)["verdict"]}


def scope(qwen3: str, phi4: str) -> str:
    """What both models together allow the paper to say."""
    if "INCOMPLETE" in (qwen3, phi4):
        return "INCOMPLETE"
    return {("HOLDS", "HOLDS"): "GENERAL: three models, two tokenizers",
            ("HOLDS", "CONTRADICTED"): "QWEN_TOKENIZER: holds where Telugu is split finely",
            ("HOLDS", "UNRESOLVED"): "TWO_MODELS: Qwen2.5 and Qwen3; open for other tokenizers",
            }.get((qwen3, phi4), "NARROW: the claim stays at Qwen2.5-1.5B, exceptions shown")


def preflight(model: str, blocks: int = 2, limit_gib: float = 14.3) -> dict:
    """Before a grid: quantize the first blocks with the heaviest arm on real calibration data.

    Raises when memory comes too close to a T4's 14.6 GiB or a score is not finite. Prints
    seconds, from which the time per model follows. Writes nothing; the model is discarded.
    """
    import math
    import time

    import torch

    from whopays.config import RunConfig, mix_recipe
    from whopays.models.loader import load
    from whopays.parityquant.langgptq import quantize_by_language
    from whopays.quant.calibration import batches_for
    from whopays.tasks.flores_nll import nll_batch

    cfg = RunConfig(model=model, task="flores_nll", lang="te")
    bundle = load(cfg)
    texts = ["The cat sat on the mat.", "తెలుగు ఒక ద్రావిడ భాష."]
    before = nll_batch(bundle, texts)
    batches, info = batches_for(bundle.tokenizer, "wikipedia_128x2048", "multi", 0)
    streams = {lang: [] for lang in CODES}
    for lang, batch in zip(info["window_languages"], batches, strict=True):
        streams[lang].append(batch)
    decoder = bundle.model.model
    every = decoder.layers  # held, so the full model's memory stays in use
    decoder.layers = every[:blocks]
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    report = quantize_by_language(bundle.model, 3, streams, act_order=True,
                                  **mix_recipe("minimax_tokens", model))
    seconds = time.perf_counter() - start
    decoder.layers = every
    after = nll_batch(bundle, texts)
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = bundle.model.config.num_hidden_layers
    result = {"model": model, "peak_gib": round(peak, 2), "seconds": round(seconds, 1),
              "projected_minimax_min": round(seconds * total / blocks / 60, 1),
              "timing": report["timing"], "nll_before": before, "nll_after": after}
    print("preflight:", result, flush=True)
    if not all(math.isfinite(x) for x, _ in [*before, *after]):
        raise RuntimeError("non-finite NLL")
    if peak > limit_gib:
        raise RuntimeError(f"peak memory {peak:.2f} GiB is above {limit_gib}")
    return result
