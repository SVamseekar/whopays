"""Which language loses most at W3, in three units and under each calibration (CPU, seconds).

    python scripts/mechanism_tables.py

Exploratory, from logged tables only (RUN_LOG 14, 24, 32, 33). Writes
docs/paper2/figures/mechanism_{units,ranks}.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from whopays.languages import CODES

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "paper2" / "figures"
UNITS = ("per_sentence", "per_token", "relative")


def units(increase: pd.DataFrame, size: pd.DataFrame) -> pd.DataFrame:
    """NLL increase per parallel sentence, per token, and as a share of the FP16 NLL."""
    t = increase.merge(size, on="lang", validate="many_to_one")
    return t.assign(per_sentence=t.increase, per_token=t.increase / t.tokens,
                    relative=t.increase / t.fp16_nll).drop(columns="increase")


def ranks(table: pd.DataFrame) -> pd.DataFrame:
    """Per model and unit: the worst language, and Spearman with tokens and layer error."""
    records = []
    for (arm, seed), g in table.groupby(["arm", "seed"], sort=False):
        for unit in UNITS:
            row = {"arm": arm, "seed": seed, "unit": unit,
                   "worst": g.loc[g[unit].idxmax(), "lang"],
                   "least": g.loc[g[unit].idxmin(), "lang"],
                   "tokens": g[unit].corr(g.tokens, method="spearman")}
            if g.layer_error.notna().all():
                row["layer_error"] = g[unit].corr(g.layer_error, method="spearman")
            records.append(row)
    return pd.DataFrame(records)


def main() -> None:
    values = pd.read_csv(FIGURES / "pq2_measures_values.csv")
    size = (values.groupby("lang")[["C1_tokens", "C2_fp16_nll"]].first()
            .set_axis(["tokens", "fp16_nll"], axis=1).reset_index())
    plain = pd.read_csv(FIGURES / "pq2_controllability_flores.csv")
    pilot = pd.read_csv(FIGURES / "pq2_pilot_flores.csv")
    increase = pd.concat([plain.assign(arm="plain, " + plain.calib),
                          pilot.assign(arm=pilot.weight.str[:2] + " act-order, " + pilot.calib_mix)
                          ])[["arm", "seed", "lang", "increase"]]
    error = values.assign(arm="w3 act-order, " + values.calib_mix,
                          layer_error=values.A0_relative_error)[
                              ["arm", "seed", "lang", "layer_error"]]
    table = units(increase, size).merge(error, on=["arm", "seed", "lang"], how="left")
    table["lang"] = pd.Categorical(table.lang, CODES, ordered=True)
    table = table.sort_values(["arm", "seed", "lang"], ignore_index=True)
    if (table.groupby(["arm", "seed"]).size() != len(CODES)).any():
        raise ValueError("a model lacks a language")
    table.to_csv(FIGURES / "mechanism_units.csv", index=False)
    result = ranks(table.astype({"lang": str}))
    result.to_csv(FIGURES / "mechanism_ranks.csv", index=False)
    print(result.round(2).to_string(index=False))
    for unit in UNITS:
        wide = table.pivot_table(index="arm", columns="lang", values=unit, observed=True)
        print(unit, wide.round(3).to_string(), sep="\n")


if __name__ == "__main__":
    main()
