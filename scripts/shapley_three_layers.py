"""Three-layer attribution on the 1.5B speed runs (30 MGSM problems, CPU, seconds).

    python scripts/shapley_three_layers.py    # writes docs/paper1/figures/speed_shapley.csv and
                                              # docs/paper1/figures/speed_draft_flips.csv
    python scripts/shapley_three_layers.py --weights w8_rtn --out DIR   # interim, outside docs/

Checks the two-layer attribution of the paper under the rule of DECISIONS 2026-12-24.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from whopays.grids import speed_session
from whopays.io.results import load_runs
from whopays.report.attribution import attribute_three, draft_flips, two_layers_adequate
from whopays.report.mgsm_extractors import answer_word_correct
from whopays.report.speed import check_runs

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "paper1" / "figures"
WEIGHTS = ("w8_rtn", "w4_gptq", "w3_gptq")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", nargs="+", choices=WEIGHTS, default=list(WEIGHTS))
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    if set(args.weights) != set(WEIGHTS) and args.out.resolve().is_relative_to(ROOT / "docs"):
        parser.error("a partial table must not be written into docs/; pass --out")
    jobs = [j for n in (0, 1) for j in speed_session(n)
            if j.kv in ("full", "evict") and j.weight in ("fp16", *args.weights)]
    rows = load_runs(ROOT / "results", jobs)
    check_runs(rows, jobs)
    scores = {"last_number": rows,
              "answer_word": rows.assign(correct=answer_word_correct(rows))}
    tables, flips = [], []
    for score, scored in scores.items():
        flips.append(draft_flips(scored).assign(extractor=score))
        for weight in args.weights:
            table = attribute_three(scored, weight)
            ok, bad = two_layers_adequate(table)
            verdict = "adequate" if ok else f"NOT adequate: {', '.join(bad)}"
            print(f"{weight} {score}: two layers {verdict}")
            tables.append(table.assign(weight=weight, kv="evict", extractor=score))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(args.out / "speed_shapley.csv", index=False)
    pd.concat(flips).to_csv(args.out / "speed_draft_flips.csv", index=False)
    print(f"{len(jobs)} runs, written to {args.out}")


if __name__ == "__main__":
    main()
