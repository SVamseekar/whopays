"""Weight and cache attribution on the audit's Belebele cells (CPU, seconds).

    python scripts/shapley_table.py

Writes two tables in docs/paper1/figures: audit_full_shapley.csv (every language and summary
target) and audit_full_worst_language.csv (the most affected language of each sub-grid; Table 5).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.report.attribution import attribution_table, worst_languages

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    frames = []
    for job in load_jobs(ROOT / "configs" / "audit.yaml"):
        if job.task != "belebele" or job.seed != 0 or job.calib not in ("none", "multi"):
            continue
        rows = pd.read_parquet(ROOT / "results" / job.run_id / "items.parquet",
                               columns=["item_id", "correct"])
        frames.append(rows.assign(model=job.model, weight=job.weight, kv=job.kv, spec=job.spec,
                                  lang=job.lang))
    table = attribution_table(pd.concat(frames, ignore_index=True))
    out = ROOT / "docs" / "paper1" / "figures" / "audit_full_shapley.csv"
    table.to_csv(out, index=False)
    worst_languages(table).to_csv(out.with_name("audit_full_worst_language.csv"), index=False)
    print(f"{len(frames)} runs, {len(table)} rows: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
