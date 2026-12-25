"""Runs A and B: job list, token-scaled minimax and the two fixed rules on planted values."""
from pathlib import Path

import pandas as pd
import pytest
import torch

from whopays import grids
from whopays.config import MIX_RECIPES, RunConfig, load_jobs
from whopays.languages import CODES
from whopays.parityquant import langgptq as lg
from whopays.parityquant import mechanism as me

ROOT = Path(__file__).resolve().parents[1]


def test_job_list_is_the_grid_and_shares_no_model_with_earlier_runs():
    jobs = load_jobs(grids.mechanism_grid())
    saved = load_jobs(ROOT / "configs/mechanism.yaml")
    assert [j.run_id for j in jobs] == [j.run_id for j in saved]
    assert len(jobs) == 165 and len({j.model_key() for j in jobs}) == 15
    old = {j.model_key() for name in ("pq2_pilot", "replication", "pq2_controllability")
           for j in load_jobs(ROOT / f"configs/{name}.yaml")}
    assert not old & {j.model_key() for j in jobs}


def test_existing_recipes_are_unchanged_and_the_scale_is_part_of_the_run_id():
    assert MIX_RECIPES["minimax"] == {"steps": 3, "eta": 1.0, "anchor": 0.1, "normalize": True}
    base = dict(model="m", task="flores_nll", lang="te", weight="w3_gptq", calib="multi")
    recipe = RunConfig(**base, calib_mix="minimax_tokens").canonical()["mix_recipe"]
    assert set(recipe["language_scale"]) == set(CODES)


def _layer():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(24, 32, generator=g)
    hs = {}
    for k, lang in enumerate(("en", "te")):
        x = torch.randn(400, 32, generator=g)
        x[:, k * 16:k * 16 + 16] *= 4
        hs[lang] = x.T @ x / 400
    return w, hs


@pytest.mark.parametrize("favoured", ["en", "te"])
def test_scale_moves_weight_to_the_scaled_language_and_errors_stay_unscaled(favoured):
    w, hs = _layer()
    scale = {lang: 10.0 if lang == favoured else 1.0 for lang in hs}
    start = lg.minimax_quantize(w, hs, bits=3, group_size=16)
    out = lg.minimax_quantize(w, hs, bits=3, group_size=16, steps=3, language_scale=scale)
    assert out.weights[favoured] > 0.5
    assert out.errors[favoured] < start.errors[favoured]
    assert out.errors == lg.relative_errors(w, out.q, hs)


def test_equal_scale_changes_nothing():
    w, hs = _layer()
    a = lg.minimax_quantize(w, hs, bits=3, group_size=16, steps=3)
    b = lg.minimax_quantize(w, hs, bits=3, group_size=16, steps=3,
                            language_scale=dict.fromkeys(hs, 4.0))
    assert torch.equal(a.q, b.q) and a.weights == pytest.approx(b.weights)


BASE = {"plain": 80.0, "pooled": 45.0, "energy": 46.0, "minimax": 55.0, "minimax_tokens": 38.0}


def _table(**change):
    level = {**BASE, **change}
    return pd.DataFrame([dict(arm=a, seed=s, lang=c, increase=v * (1 if c == "te" else 0.5) + s)
                         for a, v in level.items() for s in (3, 4, 5) for c in CODES])


def _weights(tokens=0.3, relative=0.04):
    return pd.DataFrame([dict(arm=a, seed=s, weight=w) for s in (3, 4, 5)
                         for a, w in (("minimax_tokens", tokens), ("minimax", relative))])


def test_act_order_rule():
    assert me.decide_act_order(_table())["verdict"] == "CONFIRMED"
    one = _table()
    one.loc[(one.arm == "pooled") & (one.seed == 4) & (one.lang == "sw"), "increase"] = 99
    # one language above the plain arm also makes it the worst language of that seed
    assert me.decide_act_order(one)["verdict"] == "NOT_CONFIRMED"
    one.loc[(one.arm == "pooled") & (one.seed == 4) & (one.lang == "sw"), "increase"] = 45
    assert me.decide_act_order(one)["verdict"] == "PARTIAL"
    assert me.decide_act_order(_table(pooled=79))["verdict"] == "NOT_CONFIRMED"
    assert me.decide_act_order(_table().iloc[1:])["verdict"] == "INCOMPLETE"


def test_unit_rule():
    assert me.decide_unit(_table(), _weights())["verdict"] == "SUPPORTED"
    assert me.decide_unit(_table(minimax_tokens=47), _weights())["verdict"] == "NOT_SUPPORTED"
    assert me.decide_unit(_table(minimax_tokens=45), _weights())["verdict"] == "UNRESOLVED"
    assert me.decide_unit(_table(minimax=44), _weights())["verdict"] == "UNRESOLVED"
    assert me.decide_unit(_table(), _weights(tokens=0.05))["verdict"] == "MANIPULATION_FAILED"
    assert me.decide_unit(_table(), _weights().iloc[1:])["verdict"] == "INCOMPLETE"


def test_arm_table_keeps_the_two_pooled_arms_apart():
    def rows(weight, act, seed, nll):
        return [dict(task="flores_nll", weight=weight, calib_mix="pooled", act_order=act,
                     seed=seed, lang=c, item_id=f"i{i:04d}", nll_sum=nll)
                for c in CODES for i in range(502)]
    table = me.arm_table(pd.DataFrame(rows("fp16", None, 0, 10.0) + rows("w3_gptq", False, 3, 90.0)
                                      + rows("w3_gptq", True, 3, 50.0)))
    assert table.groupby("arm").increase.mean().to_dict() == {"plain": 80.0, "pooled": 40.0}
    assert len(table) == 2 * len(CODES)
