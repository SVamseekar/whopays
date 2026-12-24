"""ParityQuant v2 pilot: layer minimax against strong GPTQ baselines (DECISIONS 2026-12-24).

Every arm is act-order GPTQ on the same multilingual windows per seed, so arms are paired by
seed. Primary measure: the largest held-out FLORES NLL increase per sentence over FP16 among
the 11 languages (items after the first 500, as in H4). Exploratory: it decides whether the
method goes to preregistration, not whether the method works.
"""
from __future__ import annotations

import pandas as pd

from whopays.languages import CODES
from whopays.parityquant.controllability import _held_out

ARM = ["weight", "calib_mix", "seed"]


def increases(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean held-out NLL increase per sentence, per arm, seed and language."""
    flores = _held_out(rows[rows.task == "flores_nll"])
    base = flores[flores.weight == "fp16"].set_index(["lang", "item_id"]).nll_sum
    records = []
    for (*arm, lang), group in flores[flores.weight != "fp16"].groupby([*ARM, "lang"]):
        nll = group.set_index(["lang", "item_id"]).nll_sum
        if not nll.index.is_unique or set(nll.index) != set(base.loc[[lang]].index):
            raise ValueError(f"{arm} {lang}: items differ from the FP16 reference")
        records.append(dict(zip(ARM, arm, strict=True), lang=lang,
                            increase=float((nll - base.reindex(nll.index)).mean())))
    return pd.DataFrame(records)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per arm and seed: worst language, its increase, and the mean over 11 languages."""
    records = []
    for arm, group in table.groupby(ARM):
        if sorted(group.lang) != sorted(CODES):
            raise ValueError(f"{arm}: every language must be there exactly once")
        worst = group.loc[group.increase.idxmax()]
        records.append(dict(zip(ARM, arm, strict=True), worst_lang=worst.lang,
                            worst=worst.increase, mean=group.increase.mean()))
    return pd.DataFrame(records)


def _gain(cell: pd.DataFrame, baseline: str, column: str) -> pd.Series:
    """Baseline minus minimax per seed: positive when minimax loses less."""
    wide = cell.pivot(index="seed", columns="calib_mix", values=column)
    return wide[baseline] - wide["minimax"]


def decide(table: pd.DataFrame, *, weight: str = "w3_gptq", seeds: int = 3) -> dict:
    """The rule fixed before the run. Returns the verdict and the numbers behind it.

    GO needs all of: (1) a smaller worst-language increase than pooled in every seed, by more on
    average than the pooled arm's own range over seeds; (2) the same sign against "energy" in
    every seed, else the gain does not come from minimax; (3) a mean increase over languages
    that is not higher than pooled's by more than the pooled arm's range over seeds.
    """
    cell = summary(table[table.weight == weight])
    counts = cell.groupby("calib_mix").seed.nunique()
    if any(counts.get(arm, 0) < seeds for arm in ("pooled", "energy", "minimax")):
        return {"verdict": "INCOMPLETE"}
    pooled = cell[cell.calib_mix == "pooled"]
    spread = {c: float(pooled[c].max() - pooled[c].min()) for c in ("worst", "mean")}
    gain, against_energy = (_gain(cell, arm, "worst") for arm in ("pooled", "energy"))
    cost = -_gain(cell, "pooled", "mean")
    checks = {"beats_pooled": bool((gain > 0).all() and gain.mean() > spread["worst"]),
              "beats_energy": bool((against_energy > 0).all()),
              "mean_cost_ok": bool(cost.mean() <= spread["mean"])}
    return {"verdict": "GO" if all(checks.values()) else "NO_GO", **checks,
            "gain": float(gain.mean()), "gain_min": float(gain.min()),
            "pooled_worst_spread": spread["worst"],
            "gain_over_energy": float(against_energy.mean()),
            "mean_cost": float(cost.mean()), "pooled_mean_spread": spread["mean"]}


def accuracy(rows: pd.DataFrame) -> pd.DataFrame:
    """Belebele accuracy (%) per arm and language, raw and letter-prior calibrated."""
    import numpy as np

    from whopays.tasks.belebele import calibrated_accuracy

    records = []
    for (*arm, lang), g in rows[rows.task == "belebele"].groupby([*ARM, "lang"]):
        scores, gold = np.stack(g.letter_logprobs.map(np.asarray).to_numpy()), g.gold.to_numpy()
        records.append(dict(zip(ARM, arm, strict=True), lang=lang,
                            raw=100 * float((scores.argmax(1) == gold).mean()),
                            calibrated=100 * calibrated_accuracy(scores, gold)))
    return pd.DataFrame(records)
