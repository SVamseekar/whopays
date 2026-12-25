"""Gradient-based layer measures on the tiny model (whopays.parityquant.layer_measures)."""
import pytest
import torch
from transformers import AutoModelForCausalLM

from whopays.parityquant.layer_measures import (
    language_windows,
    run_rounds,
    weight_deltas,
    window_measures,
)
from whopays.quant.fakequant import linear_layers

IDS = torch.arange(5, 29)[None]


@pytest.fixture()
def model(tiny_model_dir):
    return AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32).eval()


def _deltas(model, scale):
    g = torch.Generator().manual_seed(0)
    return {n: scale * torch.randn(m.weight.shape, generator=g)
            for n, m in linear_layers(model).items()}


def _nll(model):
    with torch.no_grad():
        logits = model(input_ids=IDS, use_cache=False).logits[0, :-1]
    return float(torch.nn.functional.cross_entropy(logits, IDS[0, 1:], reduction="sum"))


def test_scaling_the_error_scales_every_measure_by_its_square(model):
    rows = window_measures(model, IDS, {"a": _deltas(model, 1e-3), "b": _deltas(model, 2e-3)})
    a, b = ({r["layer"]: r for r in rows if r["tag"] == t} for t in "ab")
    assert set(a) == set(linear_layers(model))
    for name in a:
        for m in ("A0", "B1", "B2", "B3"):
            assert b[name][m] == pytest.approx(4 * a[name][m], rel=1e-3)
    assert all(p.requires_grad for p in model.parameters())


def test_b3_is_the_squared_loss_change_of_one_token(model):
    # An error at one token only: with x nonzero at a single position the first-order change
    # is g·e there, so B3 times the token count is the squared loss change.
    name = list(linear_layers(model))[-1]
    layer = linear_layers(model)[name]
    delta = _deltas(model, 1.0)[name]
    seen = {}
    handle = layer.register_forward_hook(lambda _m, args, _o: seen.update(x=args[0].detach()))
    base = _nll(model)
    handle.remove()
    e, eps = seen["x"][0] @ delta.T, 1e-2
    slopes = []
    for t in range(IDS.shape[1]):
        def shift(_m, _a, out, t=t):
            out = out.clone()
            out[0, t] -= eps * e[t]
            return out
        handle = layer.register_forward_hook(shift)
        slopes.append((_nll(model) - base) / eps)
        handle.remove()
    row = next(r for r in window_measures(model, IDS, {"a": _deltas(model, 1.0)})
               if r["layer"] == name)
    assert row["B3"] == pytest.approx(sum(s * s for s in slopes) / len(slopes), rel=0.05)


def test_rounds_cover_every_language_and_stop_before_the_deadline(model):
    windows = language_windows([{"input_ids": IDS}] * 6, ["en", "te"] * 3, 8)
    assert windows["te"][0].shape == (1, 8)
    deltas, saved, ticks = {"a": _deltas(model, 1e-3)}, [], iter(range(0, 1000, 10))
    done = run_rounds(model, windows, deltas, deadline=35, on_round=saved.append,
                      clock=lambda: next(ticks))
    assert done == len(saved) == 2  # rounds take 10; the third would end at 50
    assert all({r["lang"] for r in rows} == {"en", "te"} for rows in saved)


def test_deltas_need_every_layer(model):
    weights = {n: m.weight.detach().clone() for n, m in linear_layers(model).items()}
    assert all(not d.any() for d in weight_deltas(model, weights).values())
    weights.popitem()
    with pytest.raises(ValueError, match="do not cover"):
        weight_deltas(model, weights)
