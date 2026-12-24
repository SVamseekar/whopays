"""Speed tables of the FR-5 grid: speculative decoding and cache policies, per language.

Wall times are compared only inside one model and weight level. Weights are fake-quantized
(stored as FP16), so a time difference between weight levels is not an effect of quantization.
A speedup is plain time divided by treated time over the same items: above 1 is faster.
Intervals resample items, one draw shared by all languages. They do not cover machine drift,
which moved a repeated cell by up to 6.2% (RUN_LOG 28).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from whopays.languages import CODES

GROUP = ["model", "weight"]
SLOW = 0.10


def _panel(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    if rows.duplicated(["item_id", "lang"]).any():
        raise ValueError("duplicate item/language rows; filter to one configuration")
    panel = rows.pivot(index="item_id", columns="lang", values=column).sort_index()
    panel = panel[[c for c in CODES if c in panel]]
    if panel.isna().any().any():
        raise ValueError("incomplete item/language panel")
    return panel


def _weights(n: int, n_resamples: int, seed: int) -> np.ndarray:
    """Item counts of each bootstrap resample, shape (n_resamples, n)."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_resamples)


def _ratio(num: pd.DataFrame, den: pd.DataFrame, n_resamples: int, seed: int):
    if not num.index.equals(den.index) or not num.columns.equals(den.columns):
        raise ValueError("both arms must cover identical items and languages")
    a, b = num.to_numpy(float), den.to_numpy(float)
    draws = _weights(len(a), n_resamples, seed)
    samples = (draws @ a) / (draws @ b)
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    return a.sum(axis=0) / b.sum(axis=0), low, high


def _slow(arm: pd.DataFrame) -> pd.Series:
    """True for items whose time per target call is far above the median of the same run."""
    call = (arm.wall_time_s / arm.target_forwards).groupby(arm.lang)
    ratio = call.transform(lambda x: x / x.median())
    return (ratio > 1 + SLOW).set_axis(pd.MultiIndex.from_frame(arm[["item_id", "lang"]]))


def speculative_table(rows: pd.DataFrame, *, n_resamples: int = 2000,
                      seed: int = 0) -> pd.DataFrame:
    """Draft on against draft off, one row per model, weight, cache policy and language.

    `cap_plain` and `cap_spec` are the shares of outputs that hit the token cap: those times are
    capped times, not times to an answer. `same_output` is the FP16 agreement rate that the
    ninth amendment requires beside every speed. `speedup_per_token` corrects for outputs of
    different length. `one_call_projection` is a projection, not a measurement: our loop spends
    a separate target call on each round's correction token, and it removes one plain-decoding
    call per round, which is what a loop that merges that token into the next block saves.
    `lean_loop_projection` also removes one draft call per round, since the draft too takes that
    token on its own; a draft call is priced at the time not explained by target calls.

    `slow_items` counts problems whose time per target call, in either arm, is more than
    `SLOW` above that run's median: a slow machine, not slow decoding. `speedup_clean` leaves
    them out. Both were added after the 3B W4 German run was seen to be slow.
    """
    records = []
    for (model, weight, kv), cell in rows.groupby([*GROUP, "kv"], sort=False):
        spec = cell.spec.astype(bool)
        if spec.all() or not spec.any():
            continue
        off, on = cell[~spec], cell[spec]
        wall_off, wall_on = _panel(off, "wall_time_s"), _panel(on, "wall_time_s")
        speedup, low, high = _ratio(wall_off, wall_on, n_resamples, seed)
        same = _panel(off, "output_text") == _panel(on, "output_text")
        a = off.groupby("lang")[["wall_time_s", "output_tokens", "target_forwards"]].sum()
        b = on.groupby("lang")[["wall_time_s", "output_tokens", "target_forwards",
                                "accepted_tokens", "proposed_tokens", "block_rounds",
                                "draft_forwards"]].sum()
        slow = pd.concat([_slow(off), _slow(on)]).groupby(level=[0, 1]).any().unstack("lang")
        clean_off, clean_on = wall_off.mask(slow).sum(), wall_on.mask(slow).sum()
        cap_off = off.groupby("lang").hit_max_tokens.mean()
        cap_on = on.groupby("lang").hit_max_tokens.mean()
        for i, lang in enumerate(wall_off.columns):
            p, s = a.loc[lang], b.loc[lang]
            call = p.wall_time_s / p.target_forwards
            merged = s.wall_time_s - s.block_rounds * call
            draft_call = (s.wall_time_s - s.target_forwards * call) / s.draft_forwards
            records.append({
                "model": model, "weight": weight, "kv": kv, "lang": lang, "items": len(wall_off),
                "plain_s": p.wall_time_s, "spec_s": s.wall_time_s, "speedup": speedup[i],
                "low": low[i], "high": high[i],
                "speedup_per_token": (p.wall_time_s / p.output_tokens)
                / (s.wall_time_s / s.output_tokens),
                "acceptance": s.accepted_tokens / s.proposed_tokens,
                "tokens_per_target_call": s.output_tokens / s.target_forwards,
                "same_output": float(same[lang].mean()),
                "cap_plain": float(cap_off[lang]), "cap_spec": float(cap_on[lang]),
                "one_call_projection": p.wall_time_s / merged,
                "lean_loop_projection": p.wall_time_s / (merged - s.block_rounds * draft_call),
                "slow_items": int(slow[lang].sum()),
                "speedup_clean": clean_off[lang] / clean_on[lang]})
    return pd.DataFrame(records)


def cache_table(rows: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Plain decoding: full-cache time divided by each compressed cache's time, per language."""
    records = []
    plain = rows[~rows.spec.astype(bool)]
    for (model, weight), group in plain.groupby(GROUP, sort=False):
        base = group[group.kv == "full"]
        if base.empty:
            continue
        for kv in [k for k in dict.fromkeys(group.kv) if k != "full"]:
            cell = group[group.kv == kv]
            wall, tokens = _panel(base, "wall_time_s"), _panel(base, "output_tokens")
            wall_kv, tokens_kv = _panel(cell, "wall_time_s"), _panel(cell, "output_tokens")
            speedup, low, high = _ratio(wall, wall_kv, n_resamples, seed)
            per_token = speedup * (tokens_kv.sum() / tokens.sum()).to_numpy()
            cap = cell.groupby("lang").hit_max_tokens.mean()
            for i, lang in enumerate(wall.columns):
                records.append({"model": model, "weight": weight, "kv": kv, "lang": lang,
                                "items": len(wall), "speedup": speedup[i], "low": low[i],
                                "high": high[i], "speedup_per_token": per_token[i],
                                "cap": float(cap[lang])})
    return pd.DataFrame(records)


def check_runs(rows: pd.DataFrame, jobs, *, items: int = 30) -> None:
    """Raise unless every planned run is there in full and all were measured the same way.

    Speed tables must not be built from a partial grid, or from a weight level whose runs
    differ in code, torch, transformers or GPU model.
    """
    planned = {job.run_id for job in jobs}
    counts = rows.groupby("run_id").item_id.nunique() if len(rows) else pd.Series(dtype=int)
    missing = planned - set(counts.index)
    if missing:
        raise ValueError(f"{len(missing)} of {len(planned)} runs are missing")
    if set(counts.index) - planned:
        raise ValueError("rows from runs outside the speed grid")
    if (counts != items).any() or len(rows) != items * len(planned):
        raise ValueError(f"a run does not have exactly {items} items")
    for column in ("code_version", "torch", "transformers", "gpu"):
        if rows[column].nunique(dropna=False) != 1:
            raise ValueError(f"runs differ in {column}: {sorted(map(str, rows[column].unique()))}")


def _spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Spearman correlation; NaN where a row of x or y is constant."""
    x, y = rankdata(x, axis=1), rankdata(y, axis=1)
    x, y = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(axis=1) / np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))


def h1_speed(rows: pd.DataFrame, *, n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """H1's rule applied to speculative speedup, one row per model, weight and cache policy.

    A language's speed gap is English speedup minus its own, so its rank is the rank of the
    negative speedup. H1 predicts a gap that rises with token premium (rho > 0) and falls with
    FP16 accuracy (rho < 0). As in `hypotheses.h1`, English is left out of the correlation, and
    an undefined draw can only widen the interval. Accuracy comes from the plain FP16 full-cache
    run of the same items, so with 30 items it is coarse.
    """
    records = []
    for model, frame in rows.groupby("model", sort=False):
        spec = frame.spec.astype(bool)
        reference = frame[(frame.weight == "fp16") & (frame.kv == "full") & ~spec]
        correct = _panel(reference, "correct").astype(float)
        tokens = _panel(reference, "input_tokens").astype(float)
        premium = tokens.div(tokens["en"], axis=0).drop(columns="en")
        n = len(premium)
        draws = np.vstack([np.ones(n, dtype=int), _weights(n, n_resamples, seed)])  # row 0: point
        predictors = {"token_premium": (draws @ premium.to_numpy(), 1),
                      "fp16_accuracy": (draws @ correct[premium.columns].to_numpy(), -1)}
        for (weight, kv), cell in frame.groupby(["weight", "kv"], sort=False):
            on = cell.spec.astype(bool)
            if on.all() or not on.any():
                continue
            a = _panel(cell[~on], "wall_time_s")[premium.columns]
            b = _panel(cell[on], "wall_time_s")[premium.columns]
            if not a.index.equals(premium.index) or not b.index.equals(premium.index):
                raise ValueError("speed runs must cover the FP16 reference items")
            gap = -(draws @ a.to_numpy()) / (draws @ b.to_numpy())
            record = {"model": model, "weight": weight, "kv": kv, "supported": False}
            for name, (values, sign) in predictors.items():
                rho = _spearman(values, gap)
                low = float(np.quantile(np.nan_to_num(rho[1:], nan=-1.0), 0.025))
                high = float(np.quantile(np.nan_to_num(rho[1:], nan=1.0), 0.975))
                record |= {f"{name}_rho": float(rho[0]), f"{name}_low": low,
                           f"{name}_high": high}
                record["supported"] |= bool(low > 0 if sign > 0 else high < 0)
            records.append(record)
    return pd.DataFrame(records)
