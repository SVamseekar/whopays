"""Two-player attribution on planted losses. No research measurements."""
import pandas as pd
import pytest

from whopays.report.attribution import attribute, attribution_table, two_player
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
