"""Two descriptive tables of the audit draft from the logged Belebele runs (CPU, seconds).

    python scripts/draft_tables.py

Writes two tables in docs/paper1/figures: audit_full_cache_exposure.csv (how much of each passage
a compressed cache touches; eighth amendment) and audit_full_calibration.csv (English against
multilingual calibration, 1.5B, full cache, three seeds).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.grids import QWEN
from whopays.io.results import load_runs
from whopays.kv.policies import KIVI_GROUP, KIVI_RESIDUAL
from whopays.languages import CODES

ROOT = Path(__file__).resolve().parents[1]


def exposure(rows: pd.DataFrame) -> pd.DataFrame:
    """Per language: passages cut and tokens kept by eviction; share of tokens held in 4 bits."""
    evict, quant = rows[rows.kv == "evict"], rows[rows.kv == "quant4"]
    n = quant.context_tokens
    in_4bit = ((n - KIVI_RESIDUAL).clip(lower=0) // KIVI_GROUP) * KIVI_GROUP
    e = evict.groupby("lang")[["kept_context_tokens", "context_tokens"]].sum()
    return pd.DataFrame({
        "truncated": (evict.kept_context_tokens < evict.context_tokens).groupby(evict.lang).mean(),
        "tokens_kept": e.kept_context_tokens / e.context_tokens,
        "tokens_in_4bit": in_4bit.groupby(quant.lang).sum() / n.groupby(quant.lang).sum(),
    }).loc[list(CODES)].rename_axis("lang").reset_index()


def calibration(rows: pd.DataFrame, base: pd.Series) -> pd.DataFrame:
    """Accuracy change from FP16 per weight, calibration set and language: mean, min, max."""
    delta = rows.groupby(["weight", "calib", "seed", "lang"]).correct.mean()
    delta = delta - base.reindex(delta.index.get_level_values("lang")).to_numpy()
    table = delta.groupby(["weight", "calib", "lang"]).agg(["mean", "min", "max", "count"])
    if (table["count"] != 3).any():
        raise ValueError("every cell needs three calibration seeds")
    return table.drop(columns="count").reset_index()


def main() -> None:
    jobs = [j for j in load_jobs(ROOT / "configs" / "audit.yaml")
            if j.task == "belebele" and j.model == QWEN["1.5B"]
            and (j.weight == "fp16" or (j.kv == "full" and j.weight in ("w4_gptq", "w3_gptq")))]
    rows = load_runs(ROOT / "results", jobs)
    fp16 = rows[rows.weight == "fp16"]
    out = ROOT / "docs" / "paper1" / "figures"
    exposure(fp16).to_csv(out / "audit_full_cache_exposure.csv", index=False)
    base = fp16[fp16.kv == "full"].groupby("lang").correct.mean()
    calibration(rows[rows.weight != "fp16"], base).to_csv(
        out / "audit_full_calibration.csv", index=False)


if __name__ == "__main__":
    main()
