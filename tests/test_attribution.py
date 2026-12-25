"""Two-player attribution on planted losses. No research measurements."""
import pandas as pd
import pytest

from whopays.report.attribution import (
    attribute,
    attribute_three,
    attribution_table,
    draft_flips,
    three_player,
    two_layers_adequate,
    two_player,
    worst_languages,
)
from whopays.stats.shapley import pair_interactions, shapley_values

N = 100


def _cell(correct, weight="fp16", kv="full"):
    return pd.DataFrame([dict(model="m", weight=weight, kv=kv, spec=False, lang=lang,
                              item_id=f"i{i:03d}", correct=i < k)
                         for lang, k in correct.items() for i in range(N)])


def _grid(w, k, wk):
    return pd.concat([_cell(dict.fromkeys(w, 90)), _cell(w, "w4_gptq"), _cell(k, kv="evict"),
                      _cell(wk, "w4_gptq", "evict")], ignore_index=True)


def test_two_player_matches_the_exact_shapley_code():
    cells = {(): 0.0, ("W",): 3.0, ("K",): 1.0, ("W", "K"): 7.0}
    ours, exact = two_player(3.0, 1.0, 7.0), shapley_values(cells)
    assert (ours["from_weight"], ours["from_cache"]) == (exact["W"], exact["K"])
    assert ours["interaction"] == pair_interactions(cells)[("K", "W")]


def test_a_speculation_player_that_changes_nothing_leaves_the_values_as_they_are():
    two = {(): 0.0, ("W",): 3.0, ("K",): 1.0, ("W", "K"): 7.0}
    three = {**two, **{(*c, "S"): v for c, v in two.items()}}
    exact = shapley_values(three)
    assert exact["S"] == pytest.approx(0)
    assert exact["W"] == pytest.approx(shapley_values(two)["W"])


def test_planted_losses_are_recovered_and_sum_to_the_total():
    table = attribute(_grid(w={"en": 80, "te": 70}, k={"en": 90, "te": 80},
                            wk={"en": 80, "te": 65}), "w4_gptq", "evict",
                      n_resamples=50).set_index("target")
    assert table.loc["en", ["from_weight", "from_cache", "interaction"]].tolist() == pytest.approx(
        [0.10, 0.0, 0.0])
    te = table.loc["te"]
    assert (te.from_weight, te.from_cache, te.interaction) == pytest.approx((0.175, 0.075, -0.05))
    total = (table.from_weight + table.from_cache).to_numpy()
    assert total == pytest.approx(table.total.to_numpy())
    assert table.loc["worst", "total"] == pytest.approx(0.25)
    assert table.loc["spread", "total"] == pytest.approx(0.15)
    assert te.from_weight_low <= te.from_weight <= te.from_weight_high


def test_the_worst_language_keeps_its_own_split():
    # The weights hurt `en` most and the cache hurts `te` most; `te` is worst under both.
    rows = _grid(w={"en": 70, "te": 88}, k={"en": 90, "te": 60}, wk={"en": 70, "te": 58})
    rows = pd.concat([rows, _cell({"en": 90, "te": 90}, kv="quant4"),
                      _cell({"en": 70, "te": 88}, "w4_gptq", "quant4")])
    table = attribution_table(rows, n_resamples=5)
    worst = worst_languages(table).set_index("kv")
    assert worst.lang.to_dict() == {"quant4": "en", "evict": "te"}
    assert worst.loc["evict", ["from_weight", "from_cache", "total"]].tolist() == pytest.approx(
        [0.02, 0.30, 0.32])
    assert worst.loc["evict", ["en_loss", "mean_loss"]].tolist() == pytest.approx([0.20, 0.26])
    mixed = table[(table.target == "worst") & (table.kv == "evict")].iloc[0]
    assert mixed.from_weight == pytest.approx(0.11)  # `en` enters the split of the maximum


def test_the_table_keeps_the_weight_level_apart_from_its_contribution():
    rows = _grid(w={"en": 80}, k={"en": 90}, wk={"en": 80})
    rows = pd.concat([rows, _cell({"en": 90}, kv="quant4"), _cell({"en": 80}, "w4_gptq", "quant4")])
    table = attribution_table(rows, n_resamples=5)
    assert set(table.weight) == {"w4_gptq"} and set(table.kv) == {"quant4", "evict"}
    assert table[table.target == "en"].from_weight.to_numpy() == pytest.approx(0.10)


def test_a_missing_cell_is_an_error():
    rows = _grid(w={"en": 80}, k={"en": 90}, wk={"en": 80})
    with pytest.raises(ValueError, match="missing factorial cell"):
        attribute(rows[rows.kv == "full"], "w4_gptq", "evict", n_resamples=5)
    with pytest.raises(ValueError, match="quant4"):
        attribution_table(rows, n_resamples=5)


def test_three_player_matches_the_exact_shapley_code():
    v = dict(w=3.0, k=1.0, s=0.5, wk=7.0, ws=2.0, ks=1.5, wks=9.0)
    exact = shapley_values({(): 0.0, **{tuple(name): x for name, x in v.items()}})
    ours = three_player(**v)
    assert [ours["from_weight"], ours["from_cache"], ours["from_spec"]] == pytest.approx(
        [exact["w"], exact["k"], exact["s"]])
    assert ours["weight_shift"] == pytest.approx(exact["w"] - two_player(3.0, 1.0, 7.0)[
        "from_weight"])


def _cube(draft_wk):
    two = _grid(w={"en": 80, "te": 70}, k={"en": 90, "te": 80}, wk={"en": 80, "te": 65})
    on = two.assign(spec=True)
    cell = (on.weight == "w4_gptq") & (on.kv == "evict") & (on.lang == "te")
    on.loc[cell, "correct"] = [i < draft_wk for i in range(N)]
    return pd.concat([two, on], ignore_index=True)


def test_a_draft_that_changes_nothing_reproduces_the_two_layer_table():
    rows = _cube(draft_wk=65)
    three = attribute_three(rows, "w4_gptq", n_resamples=50)
    two = attribute(rows, "w4_gptq", "evict", n_resamples=50)
    for column in ("from_weight", "from_cache", "from_weight_low", "from_cache_high", "total"):
        assert three[column].to_numpy() == pytest.approx(two[column].to_numpy())
    assert three.from_spec.to_numpy() == pytest.approx(0)
    assert two_layers_adequate(three, items=N) == (True, [])
    assert draft_flips(rows)[["lost", "gained"]].to_numpy().sum() == 0


def test_a_draft_that_changes_answers_is_measured_and_reported():
    rows = _cube(draft_wk=53)  # 12 more answers lost in one language and one cell
    table = attribute_three(rows, "w4_gptq", n_resamples=5)
    te = table.set_index("target").loc["te"]
    assert te.from_spec == pytest.approx(0.12 / 3)
    assert te.weight_shift == pytest.approx(0.12 / 3)
    assert te.from_weight + te.from_cache + te.from_spec == pytest.approx(te.total)
    assert two_layers_adequate(table, items=30) == (False, ["te", "mean"])
    flips = draft_flips(rows).set_index(["weight", "kv", "lang"])
    assert tuple(flips.loc[("w4_gptq", "evict", "te"), ["lost", "gained"]]) == (12, 0)


def test_three_layers_need_all_eight_cells():
    rows = _cube(draft_wk=65)
    with pytest.raises(ValueError, match="fp16/evict/draft"):
        attribute_three(rows[~((rows.weight == "fp16") & (rows.kv == "evict") & rows.spec)],
                        "w4_gptq", n_resamples=5)
