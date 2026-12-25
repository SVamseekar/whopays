"""The fixed rule of the layer measure check, on planted values."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from whopays.languages import CODES

SPEC = importlib.util.spec_from_file_location(
    "pq2_layer_measures", Path(__file__).resolve().parents[1] / "scripts" / "pq2_layer_measures.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def _values():
    size = np.array([10.0 if c == "te" else i / 2 + 1 for i, c in enumerate(CODES)])
    frames = []
    for seed in range(3):
        shift = np.random.default_rng(seed).uniform(-0.02, 0.02, len(CODES))
        for mix, change in (("energy", 0 * shift), ("minimax", shift)):
            loss = size * (1 + change)
            frames.append(pd.DataFrame({
                "calib_mix": mix, "seed": seed, "lang": list(CODES), "increase": loss,
                "B2_good": 3 * loss, "B1_reverse": 1 / loss, "C1_tokens": size,
                "C2_fp16_nll": size[::-1]}))
    return pd.concat(frames, ignore_index=True)


def test_only_a_measure_that_ranks_and_responds_passes():
    table = check.verdict(_values()).set_index("measure")
    assert table.passes.to_dict() == {"B2_good": True, "B1_reverse": False, "C1_tokens": False,
                                      "C2_fp16_nll": False}
    assert table.loc["C1_tokens", "ranking"] and not table.loc["C1_tokens", "response"]


def test_gradient_measures_average_windows_and_sum_layers():
    rows = pd.DataFrame([
        dict(calib_mix="energy", seed=0, lang=c, window=w, layer=n, B1=1 + w, B2=2.0, B3=3.0)
        for c in CODES for w in (0, 1) for n in "xy"])
    tokens = pd.Series(10.0, index=list(CODES))
    row = check.gradient_measures(rows, tokens).iloc[0]
    assert (row.B1_absolute_error, row.B2_fisher_error, row.B3_first_order) == (30, 40, 60)
    with pytest.raises(ValueError, match="incomplete"):
        check.gradient_measures(rows.iloc[1:], tokens)


def test_changes_are_relative_to_energy_and_seed_agreement_finds_a_reversed_seed():
    rows = []
    for seed in (0, 1):
        for i, lang in enumerate(CODES):
            gain = i if seed == 0 else -i
            rows.append({"seed": seed, "lang": lang, "calib_mix": "energy",
                         "increase": 100.0, "A0_x": 50.0})
            rows.append({"seed": seed, "lang": lang, "calib_mix": "minimax",
                         "increase": 100.0 + gain, "A0_x": 50.0 + i})
    table = check.changes(pd.DataFrame(rows))
    assert table.loc[1, "increase"] == pytest.approx(0.01)
    assert table.loc[1, "A0_x"] == pytest.approx(0.02)
    agreement = check.seed_agreement(table)
    assert agreement.loc["increase", "0-1"] == pytest.approx(-1)
    assert agreement.loc["A0_x", "0-1"] == pytest.approx(1)
