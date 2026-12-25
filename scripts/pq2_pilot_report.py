"""Tables and verdict of the ParityQuant v2 pilot from its logged runs (CPU, about a minute).

    python scripts/pq2_pilot_report.py

Reads results/ (242 pilot runs and the 1.5B FP16 rows) and writes docs/paper2/figures/pq2_pilot_*:
flores (NLL increase per language), summary (worst and mean), belebele (accuracy), and layers
(what the minimax step did inside the layers). The first three follow the rule fixed on
2026-12-24. The layer table is a diagnosis added after the verdict was known.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.grids import replication_grid
from whopays.io.results import load_runs
from whopays.languages import CODES
from whopays.parityquant import pilot

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "paper2" / "figures"


def layer_table(models: dict) -> pd.DataFrame:
    """Per arm and language: mean weight, mean relative output error, and in how many layers the
    language has the largest error. `models` maps (weight, arm, seed) to `layer_languages`."""
    records = []
    for (weight, mix, seed), layers in models.items():
        error = pd.DataFrame({k: v["error"] for k, v in layers.items()}).T[list(CODES)]
        share = pd.DataFrame({k: v["weight"] for k, v in layers.items()}).T[list(CODES)]
        worst = error.idxmax(axis=1).value_counts()
        for lang in CODES:
            records.append({"weight": weight, "calib_mix": mix, "seed": seed, "lang": lang,
                            "mean_weight": share[lang].mean(), "mean_error": error[lang].mean(),
                            "layers_worst": int(worst.get(lang, 0)), "layers": len(error),
                            "mean_worst_error": error.max(axis=1).mean()})
    return pd.DataFrame(records)


def main() -> None:
    jobs = load_jobs(ROOT / "configs" / "pq2_pilot.yaml")
    missing = [j.run_id for j in jobs if not (RESULTS / j.run_id / "DONE").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} pilot runs are not in {RESULTS}")
    fp16 = [c for c in load_jobs(replication_grid()) if c.weight == "fp16"]
    rows = load_runs(RESULTS, jobs + fp16)
    table = pilot.increases(rows)
    table.to_csv(OUT / "pq2_pilot_flores.csv", index=False)
    pilot.summary(table).to_csv(OUT / "pq2_pilot_summary.csv", index=False)
    pilot.accuracy(rows).to_csv(OUT / "pq2_pilot_belebele.csv", index=False)
    print(json.dumps(pilot.decide(table), indent=1))
    models = {}
    for job in {j.model_key(): j for j in jobs if j.calib_mix != "pooled"}.values():
        info = json.loads((RESULTS / job.run_id / "layer_error.json").read_text())
        models[job.weight, job.calib_mix, job.seed] = info["layer_languages"]
    layer_table(models).to_csv(OUT / "pq2_pilot_layers.csv", index=False)


if __name__ == "__main__":
    main()
