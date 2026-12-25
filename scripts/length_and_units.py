"""Sentence length within a language, and loss per byte and character (CPU, under a minute).

    python scripts/length_and_units.py

Rule: docs/paper2/decisions/2026-12-25-length-and-units.md. Reads logged FLORES rows. Writes
docs/paper2/figures/mechanism_{length,length_languages,bytes,bytes_ranks}.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from whopays.config import load_jobs
from whopays.grids import replication_grid
from whopays.io.results import load_runs
from whopays.languages import CODES
from whopays.parityquant import length_effect as le
from whopays.parityquant.controllability import _held_out

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "paper2" / "figures"
LANGS = list(CODES)
UNITS = ("byte", "character")


def load() -> pd.DataFrame:
    """Held-out rows of the 21 models: arm, seed, lang, item, increase and sizes."""
    jobs = {}
    for source in (replication_grid(), ROOT / "configs" / "pq2_controllability.yaml",
                   ROOT / "configs" / "pq2_pilot.yaml"):
        for j in load_jobs(source):
            if j.task == "flores_nll" and (j.weight in ("fp16", "w3_gptq") or j.act_order):
                jobs[j.run_id] = j
    rows = _held_out(load_runs(ROOT / "results", list(jobs.values())))
    keys = ["lang", "item_id"]
    base = rows[rows.weight == "fp16"].groupby(keys).nll_sum.mean().rename("fp16")
    rows = rows[rows.weight != "fp16"].merge(base, on=keys, validate="many_to_one")
    act = rows.act_order.fillna(False).astype(bool)
    rows["arm"] = np.where(act, rows.weight.str[:2] + " act-order, " + rows.calib_mix.astype(str),
                           "plain, " + rows.calib)
    rows["increase"] = rows.nll_sum - rows.fp16
    return rows[["arm", "seed", *keys, "increase", "n_tokens", "n_bytes", "n_chars"]]


def panel(rows: pd.DataFrame, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Sentence x language arrays of loss (mean over seeds) and tokens for one arm."""
    g = rows[rows.arm == arm].groupby(["item_id", "lang"])[["increase", "n_tokens"]].mean()
    wide = g.unstack("lang")
    if wide.isna().any().any() or len(wide) != 512:
        raise ValueError(f"{arm}: incomplete panel")
    return wide["increase"][LANGS].to_numpy(), wide["n_tokens"][LANGS].to_numpy(dtype=float)


def side(low: float, high: float, limit: float) -> str:
    return "below" if high < limit else "above" if low > limit else "unresolved"


def main() -> None:
    rows = load()
    checked = rows.groupby(["arm", "seed", "lang"]).increase.mean()
    known = pd.read_csv(FIGURES / "mechanism_units.csv").set_index(["arm", "seed", "lang"])
    gap = (checked - known.per_sentence).abs()
    if gap.isna().any() or gap.max() > 1e-6:
        raise ValueError("sentence rows do not reproduce mechanism_units.csv")

    te, records, per_language = LANGS.index("te"), [], []
    for arm in ("w3 act-order, pooled", "w3 act-order, energy", "w3 act-order, minimax",
                "plain, multi"):
        loss, tokens = panel(rows, arm)
        e, share = le.elasticity(loss, tokens), le.share_explained(loss, tokens, te)
        ci = le.bootstrap(loss, tokens, lambda y, t: (le.elasticity(y, t),
                                                      le.share_explained(y, t, te)))
        records.append({"arm": arm, "primary": arm.endswith("pooled"), "elasticity": e,
                        "e_low": ci[0, 0], "e_high": ci[1, 0], "e_vs_1": side(*ci[:, 0], 1),
                        "share": share, "share_low": ci[0, 1], "share_high": ci[1, 1],
                        "share_vs_half": side(*ci[:, 1], 0.5)})
        raw = le.raw_slopes(loss, tokens)
        for k, lang in enumerate(LANGS):
            keep = [i for i in range(len(LANGS)) if i != k]
            per_language.append({"arm": arm, "lang": lang, "raw_slope": raw[k],
                                 "elasticity_without": le.elasticity(loss[:, keep],
                                                                     tokens[:, keep])})
    length, languages = pd.DataFrame(records), pd.DataFrame(per_language)
    length.to_csv(FIGURES / "mechanism_length.csv", index=False)
    languages.to_csv(FIGURES / "mechanism_length_languages.csv", index=False)
    print(length.round(3).to_string(index=False))
    print(languages.pivot(index="arm", columns="lang", values="raw_slope")[LANGS].round(2))
    print(languages.pivot(index="arm", columns="lang", values="elasticity_without")[LANGS].round(2))

    total = rows.groupby(["arm", "seed", "lang"])[["increase", "n_bytes", "n_chars"]].sum()
    size = pd.DataFrame({"byte": total.increase / total.n_bytes,
                         "character": total.increase / total.n_chars,
                         "bytes_per_sentence": total.n_bytes / 512,
                         "characters_per_sentence": total.n_chars / 512,
                         "layer_error": known.layer_error}).reset_index()
    size.to_csv(FIGURES / "mechanism_bytes.csv", index=False)
    ranks = []
    for (arm, seed), g in size.groupby(["arm", "seed"]):
        for unit in UNITS:
            ranks.append({"arm": arm, "seed": seed, "unit": unit,
                          "worst": g.loc[g[unit].idxmax(), "lang"],
                          "least": g.loc[g[unit].idxmin(), "lang"],
                          "layer_error": g[unit].corr(g.layer_error, method="spearman")
                          if g.layer_error.notna().all() else np.nan})
    ranks = pd.DataFrame(ranks)
    ranks.to_csv(FIGURES / "mechanism_bytes_ranks.csv", index=False)
    print(ranks.round(2).to_string(index=False))
    print(size[size.arm == "w3 act-order, pooled"].groupby("lang")[
        ["byte", "character", "bytes_per_sentence", "characters_per_sentence"]].mean()
        .loc[LANGS].round(3).T.to_string())


if __name__ == "__main__":
    main()
