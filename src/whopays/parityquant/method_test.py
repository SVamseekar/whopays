"""Decision rule for H5 (PREREGISTRATION.md, tenth amendment). Fixed before any run.

`loss`: arm, seed, lang, increase = mean NLL increase per FLORES dev sentence over FP16.
`accuracy`: arm, seed, lang, accuracy = letter-prior calibrated Belebele accuracy in percent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from whopays.config import FIXED_MEAN  # noqa: F401  (the arm's weights, checked by a test)
from whopays.languages import CODES
from whopays.tasks.belebele import calibrated_accuracy

METHOD, BASELINE = "minimax_tokens", "pooled"
FIXED = ("token_share", "fixed_mean")
ARMS = (BASELINE, *FIXED, METHOD)
SEEDS = tuple(range(6, 14))
READERS = ("en", "de", "fr", "es", "ru", "zh", "ja", "th")  # FP16 accuracy above 60%
ACCURACY_MARGIN = 3.0
PRICE_LIMIT = 2.1
DEV_SENTENCES, BELEBELE_ITEMS = 997, 900


def _items(group: pd.DataFrame, n: int, what: str) -> pd.DataFrame:
    if len(group) != n or not group.item_id.is_unique:
        raise ValueError(f"{what}: {len(group)} rows, expected {n} different items")
    return group.set_index("item_id").sort_index()


def sentence_losses(rows: pd.DataFrame, *, n: int = DEV_SENTENCES) -> pd.DataFrame:
    """arm, seed, lang, item_id, increase (nats over FP16), n_tokens, n_chars on FLORES dev."""
    dev = rows[(rows.task == "flores_nll") & (rows.flores_split == "dev")]
    base = {lang: _items(g, n, f"FP16 {lang}")
            for lang, g in dev[dev.weight == "fp16"].groupby("lang")}
    parts = []
    for (arm, seed, lang), g in dev[dev.weight != "fp16"].groupby(["calib_mix", "seed", "lang"]):
        g, ref = _items(g, n, f"{arm} {seed} {lang}"), base[lang]
        if not g.index.equals(ref.index) or not (g.n_tokens == ref.n_tokens).all():
            raise ValueError(f"{arm} {seed} {lang}: sentences differ from the FP16 reference")
        parts.append(pd.DataFrame({"arm": arm, "seed": seed, "lang": lang,
                                   "increase": g.nll_sum - ref.nll_sum, "n_tokens": g.n_tokens,
                                   "n_chars": g.n_chars}).reset_index())
    return pd.concat(parts, ignore_index=True)


def loss_table(sentences: pd.DataFrame) -> pd.DataFrame:
    """arm, seed, lang, increase per sentence (the rule's unit), per token, per character."""
    total = sentences.groupby(["arm", "seed", "lang"])[["increase", "n_tokens", "n_chars"]]
    sums, size = total.sum(), total.size()
    return pd.DataFrame({"increase": sums.increase / size,
                         "per_token": sums.increase / sums.n_tokens,
                         "per_char": sums.increase / sums.n_chars}).reset_index()


def accuracy_table(rows: pd.DataFrame, *, n: int = BELEBELE_ITEMS) -> pd.DataFrame:
    """arm, seed, lang, accuracy (letter-prior calibrated) and raw accuracy, in percent."""
    records = []
    quantized = rows[(rows.task == "belebele") & (rows.weight != "fp16")]
    for (arm, seed, lang), g in quantized.groupby(["calib_mix", "seed", "lang"]):
        g = _items(g, n, f"{arm} {seed} {lang}")
        scores, gold = np.stack(g.letter_logprobs.map(np.asarray).to_numpy()), g.gold.to_numpy()
        records.append({"arm": arm, "seed": seed, "lang": lang,
                        "accuracy": 100 * calibrated_accuracy(scores, gold),
                        "raw": 100 * float((scores.argmax(1) == gold).mean())})
    return pd.DataFrame(records)


def resampled_intervals(sentences: pd.DataFrame, *, draws: int = 4000, seed: int = 0) -> dict:
    """Reported beside the rule, not part of it: 95% percentile intervals of the gain in worst
    loss when seeds and sentences are both resampled. Sentences are parallel, so one draw
    takes the same sentences in every language, arm and seed."""
    wide = sentences.pivot(index="item_id", columns=["arm", "seed", "lang"], values="increase")
    seeds = sorted(sentences.seed.unique())
    wide = wide.reindex(columns=pd.MultiIndex.from_product([ARMS, seeds, CODES]))
    if wide.isna().any(axis=None):
        raise ValueError("a sentence is missing in some arm, seed or language")
    n, rng = len(wide), np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    worst = (counts @ wide.to_numpy() / n).reshape(draws, len(ARMS), len(seeds), -1).max(-1)
    pick = rng.integers(len(seeds), size=(draws, 1, len(seeds)))
    worst = np.take_along_axis(worst, np.broadcast_to(pick, worst.shape), axis=2).mean(-1)
    method = worst[:, ARMS.index(METHOD)]
    return {arm: tuple(np.percentile(worst[:, ARMS.index(arm)] - method, [2.5, 97.5]).tolist())
            for arm in (BASELINE, *FIXED)}


def interval(differences, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and two-sided t interval over seeds."""
    d = np.asarray(differences, dtype=float)
    half = stats.t.ppf(0.5 + level / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def _complete(table: pd.DataFrame, column: str) -> bool:
    want = pd.MultiIndex.from_product([ARMS, SEEDS, CODES])
    have = pd.MultiIndex.from_frame(table[["arm", "seed", "lang"]])
    return have.is_unique and set(have) == set(want) and bool(np.isfinite(table[column]).all())


def _against_pooled(arm: str, worst, mean, reading) -> dict:
    """Conditions 1, 3 and 4 for one arm."""
    gain = interval(worst[BASELINE] - worst[arm])
    # the lower end of a two-sided 90% interval is the one-sided 95% bound
    accuracy = interval(reading[arm] - reading[BASELINE], level=0.90)
    price = float((mean[arm] - mean[BASELINE]).mean())
    return {"gain": gain, "accuracy_change": accuracy[:2], "price": price,
            "worst_ok": gain[1] > 0, "accuracy_ok": accuracy[1] > -ACCURACY_MARGIN,
            "price_ok": price <= PRICE_LIMIT}


def decide(loss: pd.DataFrame, accuracy: pd.DataFrame) -> dict:
    """METHOD, NO_LAYER_GAIN, NEGATIVE or INCOMPLETE, with the numbers behind it."""
    if not (_complete(loss, "increase") and _complete(accuracy, "accuracy")):
        return {"verdict": "INCOMPLETE"}
    by_model = loss.groupby(["seed", "arm"]).increase
    worst, mean = by_model.max().unstack(), by_model.mean().unstack()
    reading = (accuracy[accuracy.lang.isin(READERS)].groupby(["seed", "arm"]).accuracy.mean()
               .unstack())
    method = _against_pooled(METHOD, worst, mean, reading)
    over_fixed = {arm: interval(worst[arm] - worst[METHOD]) for arm in FIXED}
    layer_ok = all(ci[1] > 0 for ci in over_fixed.values())
    passed = method["worst_ok"] and method["accuracy_ok"] and method["price_ok"]
    verdict = "NEGATIVE" if not passed else "METHOD" if layer_ok else "NO_LAYER_GAIN"
    secondary = {arm: _against_pooled(arm, worst, mean, reading) for arm in FIXED}
    return {"verdict": verdict, **method, "gain_over_fixed": over_fixed, "layer_ok": layer_ok,
            "fixed_mix_ok": {arm: r["worst_ok"] and r["accuracy_ok"] and r["price_ok"]
                             for arm, r in secondary.items()}, "fixed_mixes": secondary}
