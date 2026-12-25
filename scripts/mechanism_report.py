"""Verdicts and tables of runs A and B (CPU, under a minute).

    python scripts/mechanism_report.py

Rules: docs/paper2/decisions/2026-12-25-mechanism-runs.md, in whopays.parityquant.mechanism.
Needs the runs of configs/mechanism.yaml and the FP16 references under results/. Writes
docs/paper2/figures/mechanism_runs_{flores,weights,summary}.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.grids import replication_grid
from whopays.io.results import load_runs
from whopays.languages import CODES
from whopays.parityquant import mechanism as me

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "paper2" / "figures"


def layer_weights(infos: dict[tuple[str, int], dict]) -> pd.DataFrame:
    """Per arm, seed and language: mean calibration weight and relative error over layers."""
    return pd.DataFrame([
        {"arm": arm, "seed": seed, "lang": lang, "layers": len(layers),
         "weight": sum(v["weight"][lang] for v in layers.values()) / len(layers),
         "error": sum(v["error"][lang] for v in layers.values()) / len(layers)}
        for (arm, seed), layers in infos.items() for lang in CODES])


def main() -> None:
    jobs = load_jobs(ROOT / "configs" / "mechanism.yaml")
    fp16 = [c for c in load_jobs(replication_grid())
            if c.weight == "fp16" and c.task == "flores_nll"]
    rows = load_runs(ROOT / "results", [*fp16, *jobs])
    print(rows.groupby(["weight", "code_version", "torch", "gpu"]).run_id.nunique().to_string())
    table = me.arm_table(rows)
    infos = {}
    for job in jobs:
        path = ROOT / "results" / job.run_id / "layer_error.json"
        if job.calib_mix != "pooled" and path.exists():
            infos.setdefault((job.calib_mix, job.seed),
                             json.loads(path.read_text())["layer_languages"])
    weights = layer_weights(infos)
    target = weights[weights.lang == me.TARGET][["arm", "seed", "weight"]]
    print("Run A:", me.decide_act_order(table))
    print("Run B:", me.decide_unit(table, target))
    groups = table.groupby(["arm", "seed"])
    summary = groups.increase.agg(worst="max", mean="mean")
    summary["worst_lang"] = table.loc[groups.increase.idxmax()].set_index(["arm", "seed"]).lang
    table.to_csv(FIGURES / "mechanism_runs_flores.csv", index=False)
    weights.to_csv(FIGURES / "mechanism_runs_weights.csv", index=False)
    summary.reset_index().to_csv(FIGURES / "mechanism_runs_summary.csv", index=False)
    wide = table.pivot(index=["arm", "seed"], columns="lang", values="increase")[list(CODES)]
    print(wide.round(1).to_string())
    print(wide.groupby("arm").mean().round(1).to_string())
    print(summary.round(2).to_string())
    for column in ("weight", "error"):
        print(column, weights.pivot_table(index="arm", columns="lang", values=column)[
            list(CODES)].round(4).to_string(), sep="\n")


if __name__ == "__main__":
    main()
