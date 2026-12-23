import json
from types import SimpleNamespace

import pandas as pd
import pytest

from whopays import cli, gpu_checks
from whopays.config import RunConfig


def _rows(preds):
    return pd.DataFrame({"item_id": ["a", "b"], "pred": preds, "correct": [p == 0 for p in preds],
                         "gold_logprob": [-1.0, -2.0], "wall_time_s": [0.5, 0.5]})


def test_compare_scores_counts_changes_and_refuses_different_items():
    out = gpu_checks.compare_scores(_rows([0, 1]), _rows([0, 0]))
    assert out["pred_changes"] == 1 and out["acc_new"] == 100 and out["drift_max"] == 0
    with pytest.raises(ValueError, match="same items"):
        gpu_checks.compare_scores(_rows([0, 1]), _rows([0, 1]).iloc[:1])


def test_gptq_check_fails_on_a_different_digest(monkeypatch, tmp_path, capsys):
    cfg = RunConfig(model="m", task="belebele", lang="en", weight="w3_gptq", calib="multi")
    (tmp_path / cfg.run_id).mkdir()
    (tmp_path / cfg.run_id / "layer_error.json").write_text(json.dumps({"weights_sha256": "aa"}))
    monkeypatch.setattr("whopays.env.results_root", lambda: tmp_path)
    monkeypatch.setattr("whopays.io.hub_sync.pull_runs", lambda *a: [])
    for digest, code in (("aa", 0), ("bb", 1)):
        monkeypatch.setattr("whopays.models.loader.load", lambda c, d=digest: SimpleNamespace(
            quantization={"weights_sha256": d}))
        assert cli.main(["gptq-check", "--model", "m"]) == code
    assert "FAIL" in capsys.readouterr().out
