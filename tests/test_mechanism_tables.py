"""Units and ranks of the mechanism tables, on planted values."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "mechanism_tables", Path(__file__).resolve().parents[1] / "scripts" / "mechanism_tables.py")
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def test_the_worst_language_can_differ_in_every_unit():
    increase = pd.DataFrame({"arm": "a", "seed": 0, "lang": ["x", "y", "z"],
                             "increase": [30.0, 20.0, 10.0]})
    size = pd.DataFrame({"lang": ["x", "y", "z"], "tokens": [100.0, 10.0, 50.0],
                         "fp16_nll": [300.0, 200.0, 20.0]})
    table = script.units(increase, size).assign(layer_error=[1.0, 3.0, 2.0])
    assert table.per_token.tolist() == pytest.approx([0.3, 2.0, 0.2])
    result = script.ranks(table).set_index("unit")
    assert result.worst.to_dict() == {"per_sentence": "x", "per_token": "y", "relative": "z"}
    assert result.loc["per_sentence", "layer_error"] == pytest.approx(-0.5)
