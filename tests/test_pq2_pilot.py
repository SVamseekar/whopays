"""ParityQuant v2 pilot: act-order GPTQ, calibration mixes as run options, decision rule."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from whopays.config import MIX_RECIPES, RunConfig, load_jobs
from whopays.grids import pq2_pilot_grid
from whopays.languages import CODES
from whopays.parityquant import langgptq as lg
from whopays.parityquant import pilot
from whopays.quant.gptq import factorize_ordered, quantize_weight

ROOT = Path(__file__).resolve().parents[1]


def _problem(seed=0, n=48, rows=24):
    """A weight and an ill-scaled Hessian, where act-order matters."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(200, n, generator=g) @ torch.randn(n, n, generator=g)
    x = x * torch.logspace(-1.5, 1, n)[torch.randperm(n, generator=g)]
    return torch.randn(rows, n, generator=g), x.T @ x / len(x)


def _error(w, q, h):
    return float((((w - q) @ h) * (w - q)).sum())


def test_act_order_matches_the_reference_used_on_the_m1():
    spec = importlib.util.spec_from_file_location("diag", ROOT / "scripts/m1_pq2_latediag.py")
    diag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    w, h = _problem()
    ours = quantize_weight(w, h, 3, 16, act_order=True)
    assert torch.equal(ours, diag.gptq(w, h, 3, 16, act_order=True))
    assert torch.equal(ours, quantize_weight(w, h, 3, 16, factor=factorize_ordered(h),
                                             act_order=True))


def test_act_order_lowers_the_gptq_objective_and_keeps_the_storage_format():
    errors = {False: 0.0, True: 0.0}
    for seed in range(8):
        w, h = _problem(seed)
        for order in errors:
            q = quantize_weight(w, h, 3, 16, act_order=order)
            errors[order] += _error(w, q, h) / _error(w, torch.zeros_like(w), h)
            if order:  # at most 2^3 values per row in every contiguous group of the original
                assert all(len(row.unique()) <= 8 for s in range(0, 48, 16) for row in q[:, s:s+16])
    assert errors[True] < errors[False]


def test_act_order_handles_dead_inputs():
    w, h = _problem()
    h[5], h[:, 5] = 0, 0
    q = quantize_weight(w, h, 3, 16, act_order=True)
    assert torch.isfinite(q).all() and (q[:, 5] == 0).all()


def test_mix_options_are_hashed_and_older_runs_keep_their_ids():
    base = dict(model="m", task="belebele", lang="en", weight="w3_gptq", calib="multi")
    plain = RunConfig(**base).canonical()
    assert not {"act_order", "calib_mix", "mix_recipe"} & set(plain)
    keys = {RunConfig(**base, act_order=a, calib_mix=m).model_key()
            for a in (False, True) for m in ("pooled", *MIX_RECIPES)}
    assert len(keys) == 2 * (1 + len(MIX_RECIPES))
    with pytest.raises(ValueError, match="act_order"):
        RunConfig(model="m", task="belebele", lang="en", act_order=True)
    with pytest.raises(ValueError, match="calib_mix"):
        RunConfig(**{**base, "calib": "te"}, calib_mix="minimax")


def test_the_committed_job_list_is_the_grid():
    jobs = load_jobs(ROOT / "configs" / "pq2_pilot.yaml")
    assert [j.run_id for j in jobs] == [j.run_id for j in load_jobs(pq2_pilot_grid())]
    assert (len(jobs), len({j.model_key() for j in jobs})) == (242, 11)


def _batches(langs=("en", "te"), n=2, length=24):
    g = torch.Generator().manual_seed(0)
    return {lang: [{"input_ids": torch.randint(1, 200, (1, length), generator=g)}
                   for _ in range(n)] for lang in langs}


def test_equal_mix_with_act_order_matches_pooled_act_order(tiny_model_dir):
    from whopays.models.loader import load
    from whopays.quant.fakequant import apply

    cfg = RunConfig(model=str(tiny_model_dir), task="belebele", lang="en")
    batches = _batches()
    pooled, mixed = load(cfg, "cpu").model, load(cfg, "cpu").model
    apply(pooled, 3, method="gptq", group_size=16, act_order=True,
          calibration=[b for bs in batches.values() for b in bs])
    lg.quantize_by_language(mixed, 3, batches, group_size=16, normalize=False, act_order=True)
    for (name, a), (_, b) in zip(pooled.named_parameters(), mixed.named_parameters(),
                                 strict=True):
        assert torch.allclose(a, b, atol=1e-5, rtol=0), name


@pytest.mark.parametrize("mix", ["energy", "minimax", "minimax_tokens"])
def test_the_loader_runs_a_mix_from_shuffled_windows(tiny_model_dir, monkeypatch, mix):
    from whopays.models import loader
    from whopays.quant import calibration

    seen = {}
    streams = _batches(("en", "te", "bn"))
    order = ["te", "en", "bn", "bn", "te", "en"]
    taken = {lang: iter(b) for lang, b in streams.items()}
    windows = [next(taken[lang]) for lang in order]
    monkeypatch.setattr(calibration, "batches_for", lambda *a: (windows, {
        "windows": dict.fromkeys(streams, 2), "window_languages": order, "sha256": "x"}))
    real = lg.apply_mix
    monkeypatch.setattr(lg, "apply_mix",
                        lambda m, bits, b, *a, **k: seen.update(b) or real(m, bits, b, *a, **k))
    cfg = RunConfig(model=str(tiny_model_dir), task="belebele", lang="en", weight="w3_gptq",
                    calib="multi", calib_mix=mix, act_order=True, group_size=16)
    info = loader.load(cfg, "cpu").quantization
    assert all(seen[lang][i] is streams[lang][i] for lang in streams for i in range(2))
    layers = len(info["bitmap"])
    assert info["solves"] == layers * (1 + MIX_RECIPES[mix]["steps"])
    assert set(next(iter(info["layer_languages"].values()))["error"]) == set(streams)
    assert info["weights_sha256"] and set(info["layer_error"]) == set(info["bitmap"])
    json.dumps(info)


def _rows(worst, weight="w3_gptq", bump=0.0):
    """Synthetic FLORES rows: `worst[arm][seed]` is Telugu's increase, others lose 10 + bump."""
    def block(weight, mix, seed, loss):
        return [dict(task="flores_nll", weight=weight, calib_mix=mix, seed=seed, lang=lang,
                     item_id=f"{lang}{i:04d}", nll_sum=50 + (loss(lang) if i >= 500 else 999))
                for lang in CODES for i in range(503)]
    rows = block("fp16", "pooled", 0, lambda lang: 0.0)
    for mix, values in worst.items():
        for seed, value in enumerate(values):
            extra = bump if mix == "minimax" else 0.0
            rows += block(weight, mix, seed, lambda lang, v=value, e=extra:
                          v if lang == "te" else 10.0 + e)
    return pd.DataFrame(rows)


POOLED, ENERGY = [40.0, 41.0, 42.0], [38.0, 39.0, 40.0]


def test_the_rule_gives_go_only_when_every_condition_holds():
    def verdict(minimax, **kw):
        return pilot.decide(pilot.increases(_rows(
            {"pooled": POOLED, "energy": ENERGY, "minimax": minimax}, **kw)))

    go = verdict([35.0, 36.0, 37.0])
    assert go["verdict"] == "GO"
    assert (go["gain"], go["pooled_worst_spread"]) == (pytest.approx(5), pytest.approx(2))
    assert not verdict([39.0, 40.0, 41.0])["beats_pooled"]      # smaller than the seed range
    assert not verdict([30.0, 30.0, 42.5])["beats_pooled"]      # worse in one seed
    assert not verdict([35.0, 39.5, 37.0])["beats_energy"]      # not better than energy
    assert not verdict([35.0, 36.0, 37.0], bump=3.0)["mean_cost_ok"]
    assert verdict([35.0, 36.0])["verdict"] == "INCOMPLETE"


def test_the_summary_needs_all_languages():
    table = pilot.increases(_rows({"pooled": POOLED}))
    assert set(pilot.summary(table).worst_lang) == {"te"}
    with pytest.raises(ValueError, match="every language"):
        pilot.summary(table[table.lang != "sw"])
