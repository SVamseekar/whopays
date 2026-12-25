"""Public dataset build: only cleared columns leave, and unpacking restores the run layout."""
import json

import pandas as pd
import pytest

from whopays import release
from whopays.config import RunConfig


def job(lang="en"):
    return RunConfig(model="Qwen/Qwen2.5-1.5B-Instruct", task="mgsm", lang=lang, limit=2)


def write_run(root, cfg, **extra):
    folder = root / cfg.run_id
    folder.mkdir(parents=True)
    pd.DataFrame({"run_id": cfg.run_id, "item_id": ["mgsm-000", "mgsm-001"], "task": "mgsm",
                  "lang": cfg.lang, "correct": [True, False], **extra}).to_parquet(
                      folder / "items.parquet")
    (folder / "meta.json").write_text(json.dumps({"starts": [{"gpu": "Tesla T4"}]}))
    (folder / "DONE").write_text('{"n_items": 2}')


def test_build_then_unpack_round_trip(tmp_path):
    a, b = job("en"), job("te")
    write_run(tmp_path / "r", a)
    write_run(tmp_path / "r", b)
    runs = release.build({"speed": [a, b]}, [tmp_path / "r"], tmp_path / "out")
    assert runs["items"].tolist() == [2, 2] and runs.gpu.unique().tolist() == ["Tesla T4"]
    assert release.unpack(tmp_path / "out", tmp_path / "again") == 2
    back = pd.read_parquet(tmp_path / "again" / b.run_id / "items.parquet")
    assert back.lang.unique().tolist() == ["te"] and back.correct.tolist() == [True, False]


def test_unknown_column_and_repeated_run_fail(tmp_path):
    a = job()
    write_run(tmp_path / "bad", a, question="full benchmark text")
    with pytest.raises(ValueError, match="not cleared for release"):
        release.build({"speed": [a]}, [tmp_path / "bad"], tmp_path / "o1")
    write_run(tmp_path / "good", a)
    with pytest.raises(ValueError, match="two subsets"):
        release.build({"x": [a], "y": [a]}, [tmp_path / "good"], tmp_path / "o2")


@pytest.mark.parametrize("run_id", ["../escape", "/tmp/escape", "0123456789ab/../../x"])
def test_unpack_rejects_run_ids_that_are_paths(tmp_path, run_id):
    folder = tmp_path / "rel" / "data" / "speed" / "mgsm"
    folder.mkdir(parents=True)
    pd.DataFrame({"run_id": [run_id], "item_id": ["a"]}).to_parquet(folder / "items.parquet")
    with pytest.raises(ValueError, match="bad run_id"):
        release.unpack(tmp_path / "rel", tmp_path / "results")
    assert not (tmp_path / "results").exists()
