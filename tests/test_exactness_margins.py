"""Divergence diagnosis: rounding must not be called a bug, and a planted bug must be caught."""
import pandas as pd
import pytest
import torch

from whopays.config import RunConfig
from whopays.decoding import exactness, speculative
from whopays.models.loader import load


def _bundle(path):
    return load(RunConfig(model=str(path), task="mgsm", lang="en", spec=True,
                          draft_model=str(path)), "cpu")


PROMPTS = {"en": [list(range(1, 12))], "te": [[9, 8, 7, 6, 5, 4, 3]]}


@pytest.mark.parametrize("kv,spec", [("full", True), ("full", False), ("evict", True),
                                     ("quant4", True)])
@pytest.mark.parametrize("same_draft", [True, False])
def test_trace_rows_choose_the_emitted_tokens(tiny_model_dir, kv, spec, same_draft):
    b = _bundle(tiny_model_dir)
    if not same_draft:
        with torch.no_grad():
            b.draft.lm_head.weight.mul_(-1)
    cfg = RunConfig(model=str(tiny_model_dir), task="mgsm", lang="en", kv=kv, kv_budget=6,
                    spec=spec)
    trace = []
    out = speculative.generate(b, cfg, PROMPTS["en"][0], max_new_tokens=23, eos_token_id=[],
                               compressed_block=True, trace=trace)
    assert len(trace) == len(out["token_ids"]) == 23
    assert [int(row.argmax()) for row in trace] == out["token_ids"]


def test_compare_paths_stops_at_the_first_divergence():
    ref = torch.tensor([[3.0, 1.0, 0.0], [2.0, 1.5, 0.0], [9.0, 0.0, 0.0]])
    alt = torch.tensor([[3.0, 1.5, 0.0], [1.0, 1.25, 0.0], [9.0, 0.0, 0.0]])
    rows = exactness.compare_paths(ref, alt, [0, 0, 0], [0, 1, 0])
    assert [r["diverged"] for r in rows] == [False, True]
    assert rows[0]["shift"] == 0.5
    assert (rows[1]["margin"], rows[1]["margin_other"], rows[1]["rival_rank"]) == (0.5, -0.25, 1)


@pytest.mark.parametrize("kv", exactness.POLICIES)
def test_correct_code_moves_no_gap_in_fp32(tiny_model_dir, kv):
    rows = exactness.margin_rows(_bundle(tiny_model_dir), str(tiny_model_dir), PROMPTS, kv,
                                 max_new_tokens=40, kv_budget=8)
    assert not rows.diverged.any()
    assert rows["shift"].max() < 1e-4
    assert set(rows.path) == ({"spec", "stock"} if kv == "full" else {"spec"})


def _rows(margin16, shift32, control=0.2):
    base = {"kv": "evict", "lang": "en", "item": 0, "rival_rank": 1}
    return pd.DataFrame([
        {**base, "dtype": "fp16", "path": "spec", "diverged": True, "margin": margin16,
         "shift": margin16},
        {**base, "dtype": "fp32", "path": "spec", "diverged": False, "margin": 1.0,
         "shift": shift32},
        {**base, "kv": "full", "dtype": "fp16", "path": "stock", "diverged": False,
         "margin": 1.0, "shift": control}])


def test_diagnosis_rule():
    assert exactness.diagnose(_rows(0.1, 1e-5)) == {"evict": "ROUNDING"}
    assert exactness.diagnose(_rows(0.1, 0.5)) == {"evict": "BUG"}
    assert exactness.diagnose(_rows(0.1, float("nan"))) == {"evict": "BUG"}
    assert exactness.diagnose(_rows(3.0, 1e-5)) == {"evict": "UNRESOLVED"}
    with pytest.raises(ValueError):
        exactness.diagnose(_rows(0.1, 1e-5).query("dtype == 'fp16'"))


def test_planted_mask_bug_is_caught_without_a_token_flip(tiny_model_dir, monkeypatch):
    original = speculative.eviction_attention

    def off_by_one(cached, block, budget, device):
        mask = original(cached, block, budget, device)
        if block > 1:
            mask[0, 0, -1, 0] = False  # last block token loses one sink token
        return mask

    monkeypatch.setattr(speculative, "eviction_attention", off_by_one)
    rows = exactness.margin_rows(_bundle(tiny_model_dir), str(tiny_model_dir), PROMPTS, "evict",
                                 max_new_tokens=40, kv_budget=8)
    assert rows["shift"].max() > exactness.FP32_LIMIT


def test_run_margins_resumes_finished_policies(tiny_model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(exactness, "mgsm_prompts", lambda tok, n, langs: PROMPTS)
    b, calls, original = _bundle(tiny_model_dir), [], exactness.margin_rows
    monkeypatch.setattr(exactness, "margin_rows",
                        lambda *a, **k: calls.append(a[3]) or original(*a, **k))
    args = dict(root=tmp_path, sync=False, loader=lambda cfg: b, max_new_tokens=6)
    first = exactness.run_margins(str(tiny_model_dir), "fp32", **args)
    second = exactness.run_margins(str(tiny_model_dir), "fp32", **args)
    assert calls == list(exactness.POLICIES)
    pd.testing.assert_frame_equal(first, second)
    summary = exactness.margin_summary(first)
    assert summary.diverged.sum() == 0 and len(summary) == 4


def test_fp64_run_is_separate_and_free_of_rounding(tiny_model_dir, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(exactness, "mgsm_prompts",
                        lambda tok, n, langs: seen.append(langs) or {"en": PROMPTS["en"]})
    b = _bundle(tiny_model_dir)
    rows = exactness.run_margins(str(tiny_model_dir), "fp64", policies=("quant4",),
                                 languages=("en",), tag="qcheck", root=tmp_path, sync=False,
                                 loader=lambda cfg: b, max_new_tokens=20)
    assert seen == [("en",)] and set(rows.kv) == {"quant4"}
    assert next(b.model.parameters()).dtype == torch.float64
    assert rows["shift"].max() < 1e-6
    assert (tmp_path / f"exactness-margins-qcheck-{tiny_model_dir.name}-fp64").is_dir()
