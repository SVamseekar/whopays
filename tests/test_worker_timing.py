"""The one-worker against two-worker rule: planted slowdowns must be caught, equal times pass."""
import pandas as pd
import pytest

from whopays.config import RunConfig
from whopays.decoding import worker_timing as wt
from whopays.models.loader import load


def _rows(**slow):
    """Synthetic phases; `slow` maps 'phase_gpu' to a factor on one cell only."""
    rows = []
    for phase, gpus, _ in wt.PHASES:
        if phase == "accounting":
            continue
        for gpu in gpus:
            for kv, spec in wt.CELLS:
                for lang in wt.LANGS:
                    hit = kv == "evict" and spec and lang == "te"
                    factor = slow.get(f"{phase}_{gpu}", 1.0) if hit else 1.0
                    rows += [{"role": "cell", "phase": phase, "gpu": gpu, "kv": kv, "spec": spec,
                              "lang": lang, "item_id": str(i), "output_tokens": 50 + i,
                              "target_forwards": 50, "wall_time_s": (2 + i) * factor}
                             for i in range(2)]
    return pd.DataFrame(rows)


def test_equal_times_allow_two_workers():
    assert wt.decide(_rows())[0] == 2
    assert wt.decide(_rows(both_0=1.04))[0] == 2


@pytest.mark.parametrize("slow,name", [
    ({"both_1": 1.06}, "both"), ({"both_0": 0.94}, "both"), ({"quantizing_0": 1.06}, "quantizing"),
    ({"alone_b_0": 1.08}, "repeat"), ({"alone_a_1": 1.06, "alone_b_1": 1.06, "both_1": 1.06},
                                      "gpu1_vs_gpu0")])
def test_one_slow_cell_means_one_worker(slow, name):
    workers, why = wt.decide(_rows(**slow))
    assert workers == 1 and name in why.split("over the limit:")[1]


def test_missing_or_different_work_is_refused():
    rows = _rows()
    with pytest.raises(ValueError, match="incomplete"):
        wt.compare(rows.iloc[:-1])
    rows.loc[0, "output_tokens"] += 1
    with pytest.raises(ValueError, match="different outputs"):
        wt.compare(rows)


ITEMS = {"en": [{"item_id": "en-0", "question": "a b?"}, {"item_id": "en-1", "question": "c?"}],
         "te": [{"item_id": "te-0", "question": "d e f?"}]}


def test_phases_time_the_grid_path_with_equal_work(tiny_model_dir, tmp_path):
    model = str(tiny_model_dir)

    def loader(cfg):
        return load(cfg.model_copy(update={"draft_model": model}), "cpu")

    for phase in ("alone_a", "accounting"):
        wt.run_phase(model, phase, 0, tmp_path, per_language=2, loader=loader, items=ITEMS)
    cells = pd.read_parquet(tmp_path / "alone_a_0.parquet")
    assert cells.role.value_counts().to_dict() == {"cell": 15, "warmup": 2}
    assert (cells.wall_time_s > 0).all() and (cells.cache_storage_bytes > 0).all()
    priced = pd.read_parquet(tmp_path / "accounting_0.parquet")
    priced = priced[priced.role == "accounting"]
    assert (priced[~priced.accounting].cache_storage_bytes == 0).all()
    assert (priced[priced.accounting].cache_storage_bytes > 0).all()
    assert len(wt.accounting_cost(priced)) == len(wt.CELLS)


def test_accounting_share():
    rows = pd.DataFrame([{"role": "accounting", "kv": "full", "spec": False, "accounting": on,
                          "wall_time_s": 10.0 if on else 9.5, "target_forwards": 100}
                         for on in (True, False)])
    row = wt.accounting_cost(rows).iloc[0]
    assert row.share == pytest.approx(0.05) and row.ms_per_call == pytest.approx(5)
    assert row.move_out


def test_cells_are_the_speed_grid_cells():
    from whopays.grids import speed_grid

    assert set(wt.CELLS) == {(j["kv"], j["spec"]) for j in speed_grid()}
    assert RunConfig(model="m", task="mgsm", lang="en", batch_size=1, timing=True).timing
