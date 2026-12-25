"""Robustness tables of the audit draft from the logged audit runs (CPU, about a minute per part).

    python scripts/robustness_tables.py mgsm & python scripts/robustness_tables.py seeds & wait

`mgsm` writes the first two tables in docs/paper1/figures, `seeds` the third, and
`readers LABELS` the fourth, from checks/mgsm_reader_labels.csv of the public dataset. All are
exploratory and were added on 2026-12-25, after every result had been seen:
- audit_full_mgsm_fp16.csv: MGSM accuracy before optimization under both answer extractors;
- audit_full_primary_family.csv: significance when the correction covers only the main grid
  (484 comparisons) and not the repeats over calibration sets and seeds (814);
- audit_full_seeds.csv: H1, significant losses and mean loss for each calibration seed at 1.5B;
- audit_full_mgsm_readers.csv: how often an extractor misses the reader's answer, split by whether
  the reader found a final answer in the output.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.grids import QWEN
from whopays.io.results import load_runs
from whopays.report.hypotheses import h1
from whopays.report.mgsm_extractors import KEYS, answer_word_correct
from whopays.stats.bootstrap import benjamini_hochberg, paired_binary_pvalues

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "paper1" / "figures"
Q = 0.05


def main_grid(table: pd.DataFrame) -> pd.Series:
    """The preregistered grid: calibration seed 0, multilingual windows or no calibration."""
    return (table.seed == 0) & table.calib.isin(["none", "multi"])


def mgsm_fp16(mgsm: pd.DataFrame) -> pd.DataFrame:
    base = mgsm[(mgsm.weight == "fp16") & (mgsm.kv == "full")]
    return (base.groupby(["model", "lang"], sort=False)
            .agg(items=("correct", "size"), last_number=("correct", "mean"),
                 answer_word=("word", "mean")).reset_index())


def word_pvalues(mgsm: pd.DataFrame) -> pd.Series:
    """McNemar p-values of the answer-word score, indexed like the comparison table."""
    out = {}
    for model, frame in mgsm.groupby("model"):
        cells = {k: g.pivot(index="item_id", columns="lang", values="word").astype(int)
                 for k, g in frame.groupby(["task", "weight", "kv", "calib", "seed"])}
        base = next(v for k, v in cells.items() if k[1:3] == ("fp16", "full"))
        for key, cell in cells.items():
            if key[1:3] != ("fp16", "full"):
                p = paired_binary_pvalues(base.to_numpy(), cell[base.columns].to_numpy())
                out |= {(model, *key, lang): v for lang, v in zip(base.columns, p, strict=True)}
    return pd.Series(out)


def primary_family(table: pd.DataFrame, word: pd.Series) -> pd.DataFrame:
    """`reject` over the full family beside `reject_primary` over the main grid.

    MGSM rows also get the answer-word score; like the primary table, its correction covers
    Belebele and MGSM together.
    """
    main = table[main_grid(table)].copy()
    main["reject_primary"] = benjamini_hochberg(main.pvalue.to_numpy()) <= Q
    keys = pd.MultiIndex.from_frame(main[KEYS])
    p_word = pd.Series(word.reindex(keys).to_numpy(), index=main.index).fillna(main.pvalue)
    main["reject_primary_word"] = benjamini_hochberg(p_word.to_numpy()) <= Q
    return main[[*KEYS, "delta", "reject", "reject_primary", "reject_primary_word"]]


def seeds(bele: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    bele = bele[bele.model == QWEN["1.5B"]]
    base = bele[(bele.weight == "fp16") & (bele.kv == "full")]
    quantized = bele[bele.weight.isin(["w4_gptq", "w3_gptq"]) & (bele.calib == "multi")]
    records = []
    for (weight, kv, seed), cell in quantized.groupby(["weight", "kv", "seed"]):
        rows = table[(table.model == QWEN["1.5B"]) & (table.task == "belebele")
                     & (table.weight == weight) & (table.kv == kv) & (table.calib == "multi")
                     & (table.seed == seed)]
        record = {"weight": weight, "kv": kv, "seed": seed, "mean_loss": -rows.delta.mean(),
                  "significant_losses": int((rows.reject & (rows.delta < 0)).sum())}
        for loss in ("relative", "raw"):
            result = h1(base, cell, loss=loss)
            low, high = result["token_premium"], result["fp16_accuracy"]
            record |= {f"h1_{loss}": result["supported"],
                       f"h1_{loss}_opposite": low["high"] < 0 or high["low"] > 0}
        records.append(record)
    return pd.DataFrame(records)


def readers(labels: pd.DataFrame) -> pd.DataFrame:
    """Misses of each extractor, weighted like `whopays.annotation.score`: strata by their size,
    languages equally. The author's rows are the two complete blocks of the main check."""
    first = labels[labels.repeat_of.isna()]
    records = []
    for reader, frame in (("ai", first), ("author", first[first.block < 2])):
        status, value = f"{reader}_status", f"{reader}_value"
        used = frame[frame[status].isin(["number", "none"])]
        strata = used.groupby(["lang", "disagree"]).stratum_size
        weight = used.stratum_size / strata.transform("size")
        weight = weight / weight.groupby(used.lang).transform("sum") / used.lang.nunique()
        none = used[status] == "none"
        for name in ("last_number", "answer_word"):
            same = (used[name] - used[value]).abs() < 1e-6
            match = same.where(~none, used[name].isna())
            records.append({
                "reader": reader, "extractor": name, "outputs": len(used),
                "no_final_answer": int(none.sum()), "match": weight[match].sum(),
                "miss_no_final_answer": weight[~match & none].sum(),
                "miss_other_number": weight[~match & ~none].sum(),
                "match_given_final_answer": weight[match & ~none].sum() / weight[~none].sum()})
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("mgsm", "seeds", "readers"))
    parser.add_argument("labels", nargs="?", type=Path)
    args = parser.parse_args()
    if args.part == "readers":
        if args.labels is None:
            parser.error("readers needs the path of mgsm_reader_labels.csv")
        readers(pd.read_csv(args.labels)).to_csv(
            FIGURES / "audit_full_mgsm_readers.csv", index=False)
        return
    jobs = load_jobs(ROOT / "configs" / "audit.yaml")
    table = pd.read_csv(FIGURES / "audit_full_language_config.csv")
    if args.part == "seeds":
        bele = load_runs(ROOT / "results", [
            j for j in jobs if j.task == "belebele" and j.model == QWEN["1.5B"]
            and ((j.weight == "fp16" and j.kv == "full")
                 or (j.weight in ("w4_gptq", "w3_gptq") and j.calib == "multi"))])
        seeds(bele, table).to_csv(FIGURES / "audit_full_seeds.csv", index=False)
        return
    mgsm = load_runs(ROOT / "results", [j for j in jobs if j.task == "mgsm"])
    mgsm["word"] = answer_word_correct(mgsm)
    mgsm_fp16(mgsm).to_csv(FIGURES / "audit_full_mgsm_fp16.csv", index=False)
    primary_family(table, word_pvalues(mgsm)).to_csv(
        FIGURES / "audit_full_primary_family.csv", index=False)


if __name__ == "__main__":
    main()
