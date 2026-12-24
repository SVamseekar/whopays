"""Paper figures on synthetic tables: they show the given values and every language."""
import matplotlib
import pandas as pd
import pytest

from whopays.languages import CODES
from whopays.report import paper_figures as pf

matplotlib.use("Agg")
MODELS = ("Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")


def _config():
    return pd.DataFrame([
        dict(model=m, task="belebele", weight=w, kv="full", calib="none" if w == "w8_rtn"
             else "multi", seed=0, lang=lang, delta=-(i + j) / 100, low=-(i + j + 1) / 100,
             high=-(i + j - 1) / 100)
        for m in MODELS for j, w in enumerate(pf.PRECISION) for i, lang in enumerate(CODES)])


def test_precision_figure_plots_the_table_with_the_small_model_first():
    fig = pf.precision_figure(_config())
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["Qwen2.5-1.5B", "Qwen2.5-3B"]
    w4 = next(line for line in fig.axes[0].lines if line.get_label() == "4-bit")
    assert list(w4.get_xdata()) == pytest.approx([-(i + 1) for i in range(len(CODES))])


def test_a_missing_language_is_an_error():
    config = _config()
    with pytest.raises(ValueError, match="every language"):
        pf.precision_figure(config[config.lang != "te"])


def test_metric_figure_divides_by_the_headroom_and_prints_the_table_correlation():
    fp16 = pd.DataFrame([dict(model=m, lang=lang, accuracy=0.45 + i / 100)
                         for m in MODELS for i, lang in enumerate(CODES)])
    h1 = pd.DataFrame([dict(model=m, weight="w3_gptq", kv="full", fp16_accuracy_rho=-0.5,
                            fp16_accuracy_low=-0.9, fp16_accuracy_high=0.1) for m in MODELS])
    fig = pf.metric_figure(_config(), fp16, h1, h1.assign(fp16_accuracy_rho=0.7))
    raw, relative = fig.axes[0].lines[0].get_ydata(), fig.axes[1].lines[0].get_ydata()
    assert raw[1] == pytest.approx(3)
    assert relative[1] == pytest.approx(100 * 0.03 / (0.46 - 0.25))
    assert any("+0.70" in t.get_text() for t in fig.axes[0].texts)
    assert any("−0.50" in t.get_text() for t in fig.axes[1].texts)


def test_attribution_figure_draws_both_layers():
    table = pd.DataFrame([dict(model=m, weight="w4_gptq", kv="evict", target=t,
                               **{f"{p}{s}": 0.02 for p in ("from_weight", "from_cache")
                                  for s in ("", "_low", "_high")})
                          for m in MODELS for t in (*CODES, "worst", "spread")])
    fig = pf.attribution_figure(table)
    assert [len(c) for c in fig.axes[0].containers] == [len(CODES)] * 2


def _speed():
    cells = [(MODELS[1], w, kv) for w in pf.WEIGHTS for kv in ("full", "evict")]
    cells += [(MODELS[0], w, "full") for w in ("w4_gptq", "fp16")]
    return pd.DataFrame([dict(model=m, weight=w, kv=kv, lang=lang, speedup=0.5 + i / 20,
                              low=0.45 + i / 20, high=0.55 + i / 20)
                         for m, w, kv in cells for i, lang in enumerate(CODES)])


def test_speed_figure_has_one_panel_per_model_and_weight_level():
    fig = pf.speed_figure(_speed())
    assert [ax.get_title(loc="left") for ax in fig.axes] == [
        "1.5B, FP16", "1.5B, 8-bit", "1.5B, 4-bit", "1.5B, 3-bit", "3B, FP16", "3B, 4-bit"]
    drawn = [{line.get_label() for line in ax.lines} for ax in fig.axes]
    assert "Eviction to 256 tokens" in drawn[0] and "Eviction to 256 tokens" not in drawn[4]
    full = next(line for line in fig.axes[0].lines if line.get_label() == "Full cache")
    assert list(full.get_xdata()) == pytest.approx([0.5 + i / 20 for i in range(len(CODES))])


def test_speed_figure_needs_every_language():
    table = _speed()
    with pytest.raises(ValueError, match="every language"):
        pf.speed_figure(table[~((table.lang == "sw") & (table.kv == "evict"))])
