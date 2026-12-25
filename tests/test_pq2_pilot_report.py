"""Layer diagnosis of the v2 pilot on planted errors (scripts/pq2_pilot_report.py)."""
import importlib.util
from pathlib import Path

import pytest

from whopays.languages import CODES

SPEC = importlib.util.spec_from_file_location(
    "pq2_pilot_report", Path(__file__).resolve().parents[1] / "scripts" / "pq2_pilot_report.py")
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def test_layer_table_counts_the_worst_language_and_averages():
    def layer(worst, te_weight):
        return {"error": {c: 0.3 if c == worst else 0.1 for c in CODES},
                "weight": {c: te_weight if c == "te" else 0.05 for c in CODES}}

    table = report.layer_table({("w3_gptq", "minimax", 0): {
        "a": layer("en", 0.2), "b": layer("en", 0.4), "c": layer("te", 0.6)}}).set_index("lang")
    assert table.layers_worst.to_dict() == {c: {"en": 2, "te": 1}.get(c, 0) for c in CODES}
    assert table.loc["te", ["mean_weight", "mean_error"]].tolist() == pytest.approx([0.4, 0.5 / 3])
    assert table.mean_worst_error.unique() == pytest.approx([0.3])
