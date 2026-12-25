"""Decision rule for H5 (PREREGISTRATION.md, tenth amendment). Fixed before any run.

`loss`: arm, seed, lang, increase = mean NLL increase per FLORES dev sentence over FP16.
`accuracy`: arm, seed, lang, accuracy = letter-prior calibrated Belebele accuracy in percent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from whopays.languages import CODES

METHOD, BASELINE = "minimax_tokens", "pooled"
FIXED = ("token_share", "fixed_mean")
ARMS = (BASELINE, *FIXED, METHOD)
SEEDS = tuple(range(6, 14))
READERS = ("en", "de", "fr", "es", "ru", "zh", "ja", "th")  # FP16 accuracy above 60%
ACCURACY_MARGIN = 3.0
PRICE_LIMIT = 2.1
# Mean layer weights of minimax_tokens at seeds 3-5 (mechanism_runs_weights.csv)
FIXED_MEAN = {"en": .0279, "de": .0424, "fr": .0429, "es": .0388, "ru": .0412, "zh": .0275,
              "ja": .0364, "th": .0997, "bn": .2800, "sw": .0304, "te": .3328}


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
