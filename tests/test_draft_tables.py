"""Descriptive tables of the audit draft (scripts/draft_tables.py)."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from whopays.languages import CODES

SPEC = importlib.util.spec_from_file_location(
    "draft_tables", Path(__file__).resolve().parents[1] / "scripts" / "draft_tables.py")
draft = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(draft)


def test_exposure_counts_cut_passages_and_whole_4bit_groups():
    rows = pd.DataFrame([
        dict(lang=lang, kv=kv, context_tokens=n, kept_context_tokens=min(n, 256))
        for lang in CODES for kv in ("evict", "quant4") for n in (100, 300)])
    row = draft.exposure(rows).set_index("lang").loc["te"]
    assert row.truncated == 0.5
    assert row.tokens_kept == pytest.approx(356 / 400)
    assert row.tokens_in_4bit == pytest.approx(160 / 400)  # 172 past the residual: 5 groups


def test_calibration_gives_the_seed_range_and_needs_three_seeds():
    rows = pd.DataFrame([dict(weight="w4_gptq", calib="en", seed=s, lang="te", correct=c)
                         for s, n in enumerate((1, 2, 3)) for c in [1] * n + [0] * (4 - n)])
    base = pd.Series({"te": 0.75})
    row = draft.calibration(rows, base).iloc[0]
    assert (row["mean"], row["min"], row["max"]) == pytest.approx((-0.25, -0.5, 0.0))
    with pytest.raises(ValueError, match="three calibration seeds"):
        draft.calibration(rows[rows.seed < 2], base)
