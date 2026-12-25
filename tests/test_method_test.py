"""The H5 rule on planted values, and its constants against the preregistration text."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from whopays.config import TOKENS_PER_SENTENCE
from whopays.languages import CODES
from whopays.parityquant import method_test as mt

ROOT = Path(__file__).resolve().parents[1]
WORST = {"pooled": 45.0, "token_share": 42.0, "fixed_mean": 41.0, "minimax_tokens": 37.0}
OTHERS = {"pooled": 18.0, "token_share": 18.5, "fixed_mean": 19.0, "minimax_tokens": 20.0}
READING = dict.fromkeys(mt.ARMS, 44.0)


def _tables(worst=(), others=(), reading=()):
    worst, others = {**WORST, **dict(worst)}, {**OTHERS, **dict(others)}
    reading = {**READING, **dict(reading)}
    loss, acc = [], []
    for k, arm in enumerate(mt.ARMS):
        for seed in mt.SEEDS:
            noise = np.sin(seed * 3 + k)  # up to 1, different in every arm
            for lang in CODES:
                level = worst[arm] if lang == "te" else others[arm]
                loss.append(dict(arm=arm, seed=seed, lang=lang, increase=level + noise))
                # chance-level languages must not enter the accuracy condition
                a = reading[arm] if lang in mt.READERS else (0.0 if arm == mt.METHOD else 90.0)
                acc.append(dict(arm=arm, seed=seed, lang=lang, accuracy=a + noise))
    return pd.DataFrame(loss), pd.DataFrame(acc)


@pytest.mark.parametrize("change, verdict", [
    ({}, "METHOD"),
    ({"worst": {"fixed_mean": 37.0}}, "NO_LAYER_GAIN"),
    ({"worst": {"token_share": 36.0}}, "NO_LAYER_GAIN"),
    ({"worst": {"pooled": 37.0}}, "NEGATIVE"),
    ({"reading": {"minimax_tokens": 40.0}}, "NEGATIVE"),
    ({"others": {"minimax_tokens": 23.0}}, "NEGATIVE"),
])
def test_each_condition_decides(change, verdict):
    assert mt.decide(*_tables(**change))["verdict"] == verdict


def test_missing_duplicate_or_undefined_cells_are_incomplete():
    loss, acc = _tables()
    broken = loss.copy()
    broken.loc[0, "increase"] = np.nan
    for bad in (loss.iloc[1:], pd.concat([loss, loss.iloc[:1]]), broken):
        assert mt.decide(bad, acc)["verdict"] == "INCOMPLETE"
    assert mt.decide(loss, acc.iloc[1:])["verdict"] == "INCOMPLETE"


def test_interval_is_a_paired_t_interval():
    mean, low, high = mt.interval([1, 2, 3, 4, 5, 6, 7, 8])
    assert (mean, low, high) == pytest.approx((4.5, 2.4522, 6.5478), abs=1e-3)


def test_a_fixed_mix_is_judged_by_the_same_conditions():
    result = mt.decide(*_tables(worst={"fixed_mean": 37.0}, reading={"fixed_mean": 38.0}))
    assert result["fixed_mix_ok"] == {"token_share": True, "fixed_mean": False}


def test_weights_match_the_preregistration_text_and_the_logged_weights():
    text = (ROOT / "PREREGISTRATION.md").read_text()
    total = sum(TOKENS_PER_SENTENCE.values())
    share = {c: TOKENS_PER_SENTENCE[c] / total for c in CODES}
    for name, weights in (("token_share", share), ("fixed_mean", mt.FIXED_MEAN)):
        cells = " | ".join(f"{weights[c]:.4f}"[1:] for c in CODES)
        assert f"| *{name}* | {cells} |" in text
    logged = pd.read_csv(ROOT / "docs/paper2/figures/mechanism_runs_weights.csv")
    mean = logged[logged.arm == mt.METHOD].groupby("lang").weight.mean()
    assert pytest.approx(mean.to_dict(), abs=6e-5) == mt.FIXED_MEAN
