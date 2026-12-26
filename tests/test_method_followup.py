"""Follow-up tables of H5's runs, on planted values."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from whopays.languages import CODES
from whopays.parityquant import method_test as mt

SPEC = importlib.util.spec_from_file_location(
    "method_followup", Path(__file__).resolve().parents[1] / "scripts" / "method_followup.py")
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def _row(weight, lang, item, nll, tokens, n_bytes, chars):
    return {"weight": weight, "calib_mix": "pooled", "seed": 6, "lang": lang, "item_id": item,
            "nll_sum": nll, "n_tokens": tokens, "n_bytes": n_bytes, "n_chars": chars}


def test_units_and_ranks_find_the_planted_reversal():
    rows = []
    for item in (0, 1):
        rows += [_row("fp16", "te", item, 200.0, 100, 300, 100),
                 _row("w3_gptq", "te", item, 240.0, 100, 300, 100),
                 _row("fp16", "en", item, 50.0, 20, 100, 100),
                 _row("w3_gptq", "en", item, 70.0, 20, 100, 100)]
    table = script.units(pd.DataFrame(rows))
    te = table.set_index("lang").loc["te"]
    assert te[["sentence", "token", "share", "byte", "character"]].tolist() == pytest.approx(
        [40.0, 0.4, 0.2, 40 / 300, 0.4])
    worst = script.ranks(table.assign(layer_error=[2.0, 1.0])).set_index("unit")
    assert (worst.loc["sentence", "worst"], worst.loc["token", "worst"]) == ("te", "en")
    assert worst.loc["token", "layer_error"] == pytest.approx(1.0)


def test_changes_are_paired_by_seed():
    effect = {"pooled": 0.0, "token_share": 1.0, "fixed_mean": 2.0, "minimax_tokens": -3.0}
    rows = [{"arm": a, "seed": s, "lang": lang, "increase": 10 * s + e, "accuracy": 5 * s + e,
             "raw": 5 * s + e} for a, e in effect.items() for s in mt.SEEDS for lang in CODES]
    table = pd.DataFrame(rows)
    result = script.changes(table, table).set_index(["measure", "group", "arm"])
    for arm in ("token_share", "fixed_mean", "minimax_tokens"):
        row = result.loc["accuracy", "readers", arm]
        assert (row["mean"], row.low, row.seed_sd) == pytest.approx((effect[arm], effect[arm], 0))
