"""H5's job list, fixed-mix arms, dev split and result tables on planted values."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from whopays import datasets, grids
from whopays.config import MIX_RECIPES, TOKENS_PER_SENTENCE, RunConfig, load_jobs
from whopays.languages import CODES
from whopays.parityquant import langgptq as lg
from whopays.parityquant import method_test as mt
from whopays.tasks import flores_nll

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("method_report", ROOT / "scripts/method_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_job_list_is_the_preregistered_design():
    jobs = load_jobs(ROOT / "configs/method_test.yaml")
    assert [j.run_id for j in jobs] == [j.run_id for j in load_jobs(grids.method_grid())]
    assert len({j.run_id for j in jobs}) == len(jobs) == 11 + 32 * 22
    quantized = [j for j in jobs if j.weight != "fp16"]
    assert {(j.calib_mix, j.seed) for j in quantized} == {
        (a, s) for a in mt.ARMS for s in mt.SEEDS}
    assert all(j.weight == "w3_gptq" and j.act_order and j.group_size == 128 and
               j.model == "Qwen/Qwen2.5-1.5B-Instruct" for j in quantized)
    assert all(j.flores_split == "dev" for j in jobs if j.task == "flores_nll")
    assert not any(j.limit or j.offset for j in jobs)


def test_no_job_was_run_before():
    jobs = {j.run_id for j in load_jobs(ROOT / "configs/method_test.yaml")}
    old = {j.run_id for path in (ROOT / "configs").glob("*.yaml")
           if path.name != "method_test.yaml" and "jobs:" in path.read_text()
           for j in load_jobs(path)}
    assert old and not jobs & old


def test_split_enters_the_run_id_only_for_dev():
    base = dict(model="m", task="flores_nll", lang="te")
    assert "flores_split" not in RunConfig(**base).canonical()
    assert RunConfig(**base, flores_split="dev").canonical()["flores_split"] == "dev"
    assert (RunConfig(**base).model_key() == RunConfig(**base, flores_split="dev").model_key())
    with pytest.raises(ValueError, match="flores_split"):
        RunConfig(model="m", task="belebele", lang="te", flores_split="dev")


def test_task_scores_the_split_it_is_told(monkeypatch):
    asked = []
    monkeypatch.setattr(datasets, "flores", lambda lang, split: asked.append(split) or [])
    for split in ("devtest", "dev"):
        list(flores_nll.run(RunConfig(model="m", task="flores_nll", lang="te",
                                      flores_split=split), None, set()))
    assert asked == ["devtest", "dev"]


def _layer():
    g = torch.Generator().manual_seed(0)
    xs = {lang: torch.randn(300, 32, generator=g) * (k + 1) for k, lang in enumerate(CODES)}
    return torch.randn(24, 32, generator=g), {c: x.T @ x / 300 for c, x in xs.items()}


@pytest.mark.parametrize("arm, given", [("token_share", TOKENS_PER_SENTENCE),
                                        ("fixed_mean", mt.FIXED_MEAN)])
def test_a_fixed_arm_is_gptq_on_the_weighted_normalized_hessians(arm, given):
    w, hs = _layer()
    out = lg.minimax_quantize(w, hs, bits=3, group_size=16, act_order=True, **MIX_RECIPES[arm])
    share = {c: given[c] / sum(given.values()) for c in CODES}
    assert out.solves == 1 and out.weights == pytest.approx(share)
    h = sum(share[c] * x for c, x in lg.normalized(hs, w).items())
    assert torch.allclose(out.q, lg.quantize_weight(w, h, 3, 16, act_order=True), atol=1e-5)
    equal = lg.minimax_quantize(w, hs, bits=3, group_size=16, act_order=True)
    assert not torch.equal(out.q, equal.q)


def _rows(n=6, seeds=(6, 7)):
    level = {"pooled": 9.0, "token_share": 7.0, "fixed_mean": 6.0, "minimax_tokens": 4.0}
    rows = []
    for lang in CODES:
        for i in range(n):
            item = dict(task="flores_nll", flores_split="dev", lang=lang,
                        item_id=f"flores-dev-{i:04d}", n_tokens=10, n_chars=20)
            rows.append(dict(item, weight="fp16", calib_mix="pooled", seed=0, nll_sum=50.0 + i))
            rows += [dict(item, weight="w3_gptq", calib_mix=a, seed=s,
                          nll_sum=50.0 + i + v * (1 if lang == "te" else 0.5))
                     for a, v in level.items() for s in seeds]
    return pd.DataFrame(rows)


def test_loss_is_the_mean_increase_over_fp16():
    sentences = mt.sentence_losses(_rows(), n=6)
    table = mt.loss_table(sentences).set_index(["arm", "seed", "lang"])
    assert table.increase["pooled", 6, "te"] == pytest.approx(9)
    assert table.per_token["pooled", 6, "te"] == pytest.approx(0.9)
    assert table.per_char["minimax_tokens", 7, "en"] == pytest.approx(0.1)
    ends = mt.resampled_intervals(sentences, draws=50)
    assert ends["pooled"] == pytest.approx((5, 5)) and ends["fixed_mean"] == pytest.approx((2, 2))


def test_missing_or_different_sentences_are_refused():
    rows = _rows()
    with pytest.raises(ValueError, match="expected 6"):
        mt.sentence_losses(rows.iloc[:-1], n=6)
    rows.loc[rows.index[-1], "item_id"] = "flores-dev-9999"
    with pytest.raises(ValueError, match="differ"):
        mt.sentence_losses(rows, n=6)


def test_resampling_widens_with_noise_between_seeds_and_sentences():
    rng = np.random.default_rng(1)
    sentences = mt.sentence_losses(_rows(n=40, seeds=mt.SEEDS), n=40)
    sentences["increase"] += rng.normal(0, 3, len(sentences))
    low, high = mt.resampled_intervals(sentences, draws=500)["pooled"]
    assert low < 5 < high and high - low > 0.5


def test_accuracy_is_calibrated_and_raw():
    gold = [0, 1, 2, 3]
    lps = [[0.0 if k == g else -1.0 for k in range(4)] for g in gold]
    biased = [[x + (5 if k == 0 else 0) for k, x in enumerate(r)] for r in lps]
    rows = pd.DataFrame([dict(task="belebele", weight="w3_gptq", calib_mix="pooled", seed=6,
                              lang="en", item_id=str(i), gold=g, letter_logprobs=s)
                         for i, (g, s) in enumerate(zip(gold, biased, strict=True))])
    row = mt.accuracy_table(rows, n=4).iloc[0]
    assert (row.accuracy, row.raw) == (100, 25)


def test_report_reads_no_score_while_a_run_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(report, "load_runs", lambda *a: pytest.fail("read scores"))
    monkeypatch.setattr("sys.argv", ["method_report.py"])
    assert report.main() == 1
    assert "715 of 715 runs missing" in capsys.readouterr().out


def test_report_refuses_two_stacks():
    rows = pd.DataFrame([dict(code_version=c, torch="t", transformers="f", gpu="T4")
                         for c in ("a", "b")])
    with pytest.raises(SystemExit, match="different stacks"):
        report.one_stack(rows)
