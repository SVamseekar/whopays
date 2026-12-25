"""Planted elasticities must be recovered, and content must not leak into them."""
import numpy as np
import pytest

from whopays.parityquant import length_effect as le


def _data(e, n=3000, noise=0.3):
    rng = np.random.default_rng(1)
    content = rng.lognormal(0, 0.4, (n, 1))
    split = rng.lognormal(0, 0.15, (n, 4))
    rate = np.array([25.0, 40.0, 60.0, 190.0])
    tokens = rate * content * split
    # loss grows as content^1.5 whatever the split; elasticity e applies to the split and rate
    loss = content**1.5 * (rate * split) ** e
    return loss * (1 + noise * rng.standard_normal(loss.shape)), tokens


@pytest.mark.parametrize("e", [0.4, 1.0, 1.3])
def test_pooled_elasticity_recovers_the_split_effect(e):
    loss, tokens = _data(e)
    assert le.elasticity(loss, tokens) == pytest.approx(e, abs=0.12)


def test_share_is_one_when_length_makes_the_whole_gap_and_small_when_it_does_not():
    loss, tokens = _data(0.4)
    assert le.share_explained(loss, tokens, 3) == pytest.approx(1, abs=0.2)
    flat, tokens = _data(1.0)
    flat[:, 3] *= 0.5
    assert abs(le.share_explained(flat, tokens, 3)) < 0.3


def test_negative_single_losses_are_allowed_and_the_interval_covers_the_estimate():
    loss, tokens = _data(0.4, n=500, noise=0.6)
    assert (loss < 0).any()
    low, high = le.bootstrap(loss, tokens, le.elasticity, n=100)
    assert low < le.elasticity(loss, tokens) < high
    assert low < 0.4 < high


def test_raw_slope_mixes_content_into_the_length_effect():
    loss, tokens = _data(0.4)
    assert (le.raw_slopes(loss, tokens) > 0.9).all()
