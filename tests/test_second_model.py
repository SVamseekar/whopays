"""Run C: job lists, per-model token counts, Phi's fused layers, and the rules on planted values."""
from pathlib import Path

import pandas as pd
import pytest
import torch

from whopays import grids
from whopays.config import (
    MIX_RECIPES,
    PHI4_MINI,
    TOKENS_PER_SENTENCE,
    RunConfig,
    load_jobs,
    mix_recipe,
)
from whopays.languages import CODES
from whopays.parityquant import langgptq as lg
from whopays.parityquant import second_model as sm
from whopays.quant import fakequant as fq

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["qwen3", "phi4"])
def test_saved_job_list_is_the_grid(name):
    jobs = load_jobs(grids.second_model_grid(name))
    saved = load_jobs(ROOT / f"configs/second_model_{name}.yaml")
    assert [j.run_id for j in jobs] == [j.run_id for j in saved]
    assert len(jobs) == 176 and len({j.model_key() for j in jobs}) == 16


def test_only_phi_gets_its_own_token_counts_and_they_enter_the_run_id():
    assert mix_recipe("minimax_tokens", "Qwen/Qwen3-1.7B") is MIX_RECIPES["minimax_tokens"]
    phi = mix_recipe("minimax_tokens", PHI4_MINI)
    assert set(phi["language_scale"]) == set(CODES)
    assert phi["language_scale"] != TOKENS_PER_SENTENCE
    assert mix_recipe("minimax", PHI4_MINI) == MIX_RECIPES["minimax"]
    with pytest.raises(ValueError, match="not defined"):
        mix_recipe("fixed_mean", PHI4_MINI)
    cfg = RunConfig(model=PHI4_MINI, task="flores_nll", lang="te", weight="w3_gptq",
                    calib="multi", calib_mix="minimax_tokens", act_order=True)
    assert cfg.canonical()["mix_recipe"] == phi


def _tiny(kind):
    from transformers import Phi3Config, Phi3ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    common = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, pad_token_id=0,
                  attn_implementation="sdpa")
    torch.manual_seed(0)
    if kind == "phi4":
        return Phi3ForCausalLM(Phi3Config(**common)).eval()
    return Qwen3ForCausalLM(Qwen3Config(**common, head_dim=8)).eval()


def _batches():
    g = torch.Generator().manual_seed(1)
    return {lang: [{"input_ids": torch.randint(1, 64, (1, 48), generator=g)} for _ in range(3)]
            for lang in ("en", "te")}


@pytest.mark.parametrize("kind, order", [
    ("phi4", ["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]),
    ("qwen3", ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"])])
def test_stages_follow_the_order_of_the_forward_pass(kind, order):
    model = _tiny(kind)
    names = [n for n in fq.linear_layers(model) if n.startswith("model.layers.0.")]
    stages = fq._stages("model.layers.0", names)
    assert [s[0].removeprefix("model.layers.0.") for s in stages] == order
    assert sorted(n for s in stages for n in s) == sorted(names)


@pytest.mark.parametrize("kind", ["phi4", "qwen3"])
def test_equal_mix_matches_pooled_gptq_and_minimax_runs(kind):
    pooled, mixed, method = _tiny(kind), _tiny(kind), _tiny(kind)
    batches = _batches()
    fq.apply(pooled, 3, method="gptq", group_size=16, act_order=True,
             calibration=[b for bs in batches.values() for b in bs])
    lg.quantize_by_language(mixed, 3, batches, group_size=16, normalize=False, act_order=True)
    for (name, a), (_, b) in zip(pooled.named_parameters(), mixed.named_parameters(),
                                 strict=True):
        assert torch.allclose(a, b, atol=1e-5, rtol=0), name
    info = lg.apply_mix(method, 3, batches, "minimax_tokens", group_size=16, act_order=True,
                        model_name=grids.SECOND_MODELS[kind])
    assert info["solves"] == 4 * len(info["bitmap"])


TOKENS = {c: 20.0 + 10 * i for i, c in enumerate(CODES)}  # te, the last code, is the longest
LEVEL = {"plain": 90.0, "pooled": 45.0, "energy": 46.0, "minimax": 55.0, "minimax_tokens": 38.0}


def _table(**change):
    """Loss per sentence rises with length and loss per token falls: te is at both ends."""
    return pd.DataFrame([
        dict(arm=arm, seed=s, lang=c, tokens=TOKENS[c],
             increase=level * (TOKENS[c] / TOKENS["te"]) ** 0.5 + s)
        for arm, level in {**LEVEL, **change}.items() for s in range(3) for c in CODES])


def _errors(sign=-1):
    return pd.DataFrame([dict(arm="energy", seed=s, lang=c, error=1 + sign * TOKENS[c] / 1000)
                         for s in range(3) for c in CODES])


def test_planted_pattern_of_the_first_model_holds():
    out = sm.decide(_table(), _errors())
    assert (out["verdict"], out["unit"], out["layer_error"], out["relative"], out["tokens"]) == (
        "HOLDS", "DEPENDS", "REVERSED", "BACKFIRES", "HELPS")
    assert out["one_language_at_both_ends"] and out["act_order"] == "CONFIRMED"


def test_opposite_patterns_are_reported_as_such():
    assert sm.decide(_table(), _errors(+1))["verdict"] == "CONTRADICTED"
    assert sm.decide(_table(minimax=40.0), _errors())["relative"] == "PROTECTS"
    assert sm.decide(_table(minimax_tokens=50.0), _errors())["tokens"] == "HARMS"
    assert sm.decide(_table(minimax_tokens=45.0), _errors())["tokens"] == "UNRESOLVED"


def test_a_missing_language_or_seed_gives_no_verdict():
    table = _table()
    assert sm.decide(table[table.lang != "te"], _errors()) == {"verdict": "INCOMPLETE"}
    errors = _errors()
    assert sm.decide(table, errors[errors.seed != 0]) == {"verdict": "INCOMPLETE"}


def test_scope_widens_only_when_both_models_agree():
    assert sm.scope("HOLDS", "HOLDS").startswith("GENERAL")
    assert sm.scope("HOLDS", "CONTRADICTED").startswith("QWEN_TOKENIZER")
    assert sm.scope("HOLDS", "UNRESOLVED").startswith("TWO_MODELS")
    assert sm.scope("UNRESOLVED", "HOLDS").startswith("NARROW")
    assert sm.scope("HOLDS", "INCOMPLETE") == "INCOMPLETE"
