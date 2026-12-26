"""H5's runs in five units, layer error against loss, and the noise of the accuracy check (CPU).

    python scripts/method_followup.py

Exploratory, written after the verdict of RUN_LOG 35 and outside its rule. Reads the logged rows
of configs/method_test.yaml and writes docs/paper2/figures/method_test_{units,ranks,changes}.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from whopays.config import load_jobs
from whopays.io.results import load_runs
from whopays.languages import CODES
from whopays.parityquant import method_test as mt

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "paper2" / "figures"
UNITS = ("sentence", "token", "share", "byte", "character")


def units(rows: pd.DataFrame) -> pd.DataFrame:
    """arm, seed, lang and the NLL increase over FP16 in each unit."""
    keys = ["lang", "item_id"]
    base = rows[rows.weight == "fp16"].set_index(keys).nll_sum.rename("fp16")
    q = rows[rows.weight != "fp16"].join(base, on=keys, validate="many_to_one")
    if q.fp16.isna().any():
        raise ValueError("a sentence has no FP16 reference")
    g = q.assign(increase=q.nll_sum - q.fp16).groupby(["calib_mix", "seed", "lang"])
    s = g[["increase", "fp16", "n_tokens", "n_bytes", "n_chars"]].sum()
    return pd.DataFrame({"sentence": s.increase / g.size(), "token": s.increase / s.n_tokens,
                         "share": s.increase / s.fp16, "byte": s.increase / s.n_bytes,
                         "character": s.increase / s.n_chars}
                        ).rename_axis(["arm", "seed", "lang"]).reset_index()


def ranks(table: pd.DataFrame) -> pd.DataFrame:
    """Worst and least harmed language per model and unit; Spearman with relative layer error."""
    return pd.DataFrame([
        {"arm": arm, "seed": seed, "unit": u, "worst": g.loc[g[u].idxmax(), "lang"],
         "least": g.loc[g[u].idxmin(), "lang"],
         "layer_error": g[u].corr(g.layer_error, method="spearman")
         if g.layer_error.notna().all() else np.nan}
        for (arm, seed), g in table.groupby(["arm", "seed"]) for u in UNITS])


def changes(loss: pd.DataFrame, accuracy: pd.DataFrame) -> pd.DataFrame:
    """Each arm minus pooled, paired by seed: mean, 95% t interval and SD over seeds."""
    reading = accuracy[accuracy.lang.isin(mt.READERS)]
    tables = {("loss", "all"): loss.groupby(["seed", "arm"]).increase.mean(),
              ("loss", "worst"): loss.groupby(["seed", "arm"]).increase.max(),
              ("accuracy", "readers"): reading.groupby(["seed", "arm"]).accuracy.mean(),
              ("raw_accuracy", "readers"): reading.groupby(["seed", "arm"]).raw.mean()}
    for lang in CODES:
        tables["loss", lang] = loss[loss.lang == lang].set_index(["seed", "arm"]).increase
        tables["accuracy", lang] = accuracy[accuracy.lang == lang].set_index(
            ["seed", "arm"]).accuracy
    records = []
    for (measure, group), series in tables.items():
        wide = series.unstack("arm")
        for arm in (*mt.FIXED, mt.METHOD):
            d = wide[arm] - wide[mt.BASELINE]
            mean, low, high = mt.interval(d)
            records.append({"measure": measure, "group": group, "arm": arm, "mean": mean,
                            "low": low, "high": high, "seed_sd": d.std(ddof=1)})
    return pd.DataFrame(records)


def layer_errors(jobs) -> pd.DataFrame:
    """Relative output error per language, averaged over layers, where the arm logs it."""
    parts = []
    for j in jobs:
        path = ROOT / "results" / j.run_id / "layer_error.json"
        layers = json.loads(path.read_text()).get("layer_languages") if path.exists() else None
        if layers:
            mean = pd.DataFrame([x["error"] for x in layers.values()]).mean()
            parts.append(pd.DataFrame({"arm": j.calib_mix, "seed": j.seed, "lang": mean.index,
                                       "layer_error": mean.to_numpy()}))
    return pd.concat(parts).drop_duplicates(["arm", "seed", "lang"])


def main() -> None:
    jobs = load_jobs(ROOT / "configs" / "method_test.yaml")
    flores = [j for j in jobs if j.task == "flores_nll"]
    table = units(load_runs(ROOT / "results", flores)).merge(
        layer_errors(jobs), on=["arm", "seed", "lang"], how="left", validate="one_to_one")
    known = pd.read_csv(FIGURES / "method_test_loss.csv")
    both = table.merge(known, on=["arm", "seed", "lang"], validate="one_to_one")
    if len(both) != len(known) or (both.sentence - both.increase).abs().max() > 1e-9:
        raise ValueError("rows do not reproduce method_test_loss.csv")
    result = ranks(table)
    change = changes(known, pd.read_csv(FIGURES / "method_test_accuracy.csv"))
    table.to_csv(FIGURES / "method_test_units.csv", index=False)
    result.to_csv(FIGURES / "method_test_ranks.csv", index=False)
    change.to_csv(FIGURES / "method_test_changes.csv", index=False)
    print(table.groupby("arm")[list(UNITS)].size())
    print(table[table.arm == "pooled"].groupby("lang")[list(UNITS)].mean().loc[list(CODES)]
          .round(3).T.to_string())
    for side in ("worst", "least"):
        print(side, result.groupby(["unit", "arm"])[side].agg(
            lambda s: s.value_counts().to_dict()).unstack().to_string(), sep="\n")
    print(result.groupby(["unit", "arm"]).layer_error.agg(["min", "max"]).round(2).to_string())
    print(change.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
