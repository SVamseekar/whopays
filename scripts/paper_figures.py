"""Draw the audit paper's figures from the tables in docs/paper1/figures (CPU, seconds).

    python scripts/paper_figures.py             # writes docs/paper1/figures/paper/*.png and *.pdf
    python scripts/paper_figures.py --baseline  # first rebuild the FP16 table from results/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from whopays.report import paper_figures as pf

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "paper1" / "figures"


def baseline() -> pd.DataFrame:
    """Belebele FP16 full-cache accuracy per model and language, from the logged rows."""
    from whopays.config import load_jobs

    records = []
    for job in load_jobs(ROOT / "configs" / "audit.yaml"):
        if job.task == "belebele" and job.weight == "fp16" and job.kv == "full":
            rows = pd.read_parquet(ROOT / "results" / job.run_id / "items.parquet",
                                   columns=["correct"])
            records.append({"model": job.model, "lang": job.lang, "items": len(rows),
                            "accuracy": rows.correct.mean(), "run_id": job.run_id})
    return pd.DataFrame(records)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline", action="store_true")
    path = FIGURES / "audit_full_fp16_accuracy.csv"
    if parser.parse_args().baseline:
        baseline().to_csv(path, index=False)
    config, h1, raw, shapley = (pd.read_csv(FIGURES / f"audit_full_{n}.csv")
                                for n in ("language_config", "h1", "h1_raw", "shapley"))
    out = FIGURES / "paper"
    out.mkdir(exist_ok=True)
    speed = FIGURES / "speed_speculative.csv"  # exists once scripts/speed_tables.py accepts it
    later = {"fig4_speed": pf.speed_figure(pd.read_csv(speed))} if speed.exists() else {}
    for name, fig in {
            "fig1_precision": pf.precision_figure(config),
            "fig2_metric": pf.metric_figure(config, pd.read_csv(path), h1, raw),
            "fig3_attribution": pf.attribution_figure(shapley), **later}.items():
        fig.savefig(out / f"{name}.png", dpi=200, facecolor="white")
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
        print(out.relative_to(ROOT) / name)


if __name__ == "__main__":
    main()
