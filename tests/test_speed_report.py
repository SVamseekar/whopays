"""Speed tables on synthetic rows with planted speedups. No research measurements."""
import numpy as np
import pandas as pd
import pytest

from whopays.report import speed

LANGS = ["en", "de", "ru", "zh", "th", "bn", "te"]
PREMIUM = dict(zip(LANGS, [1.0, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5], strict=True))


def _rows(speedup, *, weight="fp16", kv="full", spec=False, n=30, tokens=100):
    rng = np.random.default_rng(0)
    out = []
    for lang in LANGS:
        for i, base in enumerate(rng.uniform(4, 8, n)):
            out.append(dict(
                model="m", weight=weight, kv=kv, spec=spec, lang=lang, item_id=f"i{i:02d}",
                wall_time_s=base / speedup[lang], output_tokens=tokens,
                output_text="x" if not spec or i else "y", target_forwards=50 if spec else tokens,
                accepted_tokens=60 if spec else 0, proposed_tokens=80 if spec else 0,
                block_rounds=20 if spec else 0, hit_max_tokens=i < 15,
                correct=i < 10 + LANGS.index(lang), input_tokens=100 * PREMIUM[lang]))
    return pd.DataFrame(out)


FLAT = dict.fromkeys(LANGS, 1.0)


def test_speculative_table_recovers_planted_speedup_and_rates():
    planted = {lang: 0.5 + 0.1 * i for i, lang in enumerate(LANGS)}
    table = speed.speculative_table(
        pd.concat([_rows(FLAT), _rows(planted, spec=True)]), n_resamples=200).set_index("lang")
    for lang, value in planted.items():
        assert table.loc[lang, "speedup"] == pytest.approx(value)
        assert table.loc[lang, "low"] == pytest.approx(value)  # same ratio on every item
    en = table.loc["en"]
    assert (en.acceptance, en.tokens_per_target_call, en.cap_plain) == (0.75, 2.0, 0.5)
    assert en.same_output == pytest.approx(29 / 30)
    # 20 saved calls per item at the plain cost per call (1/100 of the plain time).
    assert en.one_call_projection == pytest.approx(1 / (1 / 0.5 - 0.2))


def test_per_token_speedup_corrects_for_a_shorter_output():
    rows = pd.concat([_rows(FLAT), _rows(dict.fromkeys(LANGS, 2.0), spec=True, tokens=50)])
    table = speed.speculative_table(rows, n_resamples=20)
    assert table.speedup.to_numpy() == pytest.approx(2.0)
    assert table.speedup_per_token.to_numpy() == pytest.approx(1.0)


def test_weight_levels_are_never_compared_with_each_other():
    rows = pd.concat([_rows(FLAT), _rows(dict.fromkeys(LANGS, 3.0), weight="w4_gptq", spec=True)])
    assert speed.speculative_table(rows, n_resamples=20).empty
    rows = pd.concat([_rows(FLAT), _rows(FLAT, weight="w4_gptq", kv="evict")])
    assert speed.cache_table(rows, n_resamples=20).empty


def test_cache_table_uses_plain_rows_of_the_same_weight():
    rows = pd.concat([_rows(FLAT), _rows(dict.fromkeys(LANGS, 0.9), kv="quant4"),
                      _rows(dict.fromkeys(LANGS, 5.0), kv="quant4", spec=True)])
    table = speed.cache_table(rows, n_resamples=20)
    assert table.speedup.to_numpy() == pytest.approx(0.9)
    assert len(table) == len(LANGS)


def test_missing_items_are_refused():
    rows = pd.concat([_rows(FLAT), _rows(FLAT, spec=True).iloc[1:]])
    with pytest.raises(ValueError, match="incomplete"):
        speed.speculative_table(rows, n_resamples=20)


@pytest.mark.parametrize("sign", [1, -1])
def test_h1_speed_needs_the_predicted_direction(sign):
    # sign=1: speedup falls as premium rises, as H1 predicts. Accuracy is the same everywhere.
    planted = {lang: 1.0 - sign * 0.1 * (PREMIUM[lang] - 1) for lang in LANGS}
    rows = pd.concat([_rows(FLAT), _rows(planted, spec=True)]).assign(correct=True)
    result = speed.h1_speed(rows, n_resamples=200).iloc[0]
    assert result.token_premium_rho == pytest.approx(sign)
    assert np.isnan(result.fp16_accuracy_rho)
    assert result.supported == (sign == 1)


def test_h1_speed_is_not_supported_without_a_gap():
    result = speed.h1_speed(pd.concat([_rows(FLAT), _rows(FLAT, spec=True)]),
                            n_resamples=50).iloc[0]
    assert not result.supported
