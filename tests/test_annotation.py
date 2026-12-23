import json

import pandas as pd
import pytest

from whopays import annotation as an
from whopays.languages import CODES
from whopays.tasks.mgsm import ANSWER_WORDS, extract_number


def _rows(n=30):
    rows = []
    for lang in CODES:
        for i in range(n):
            for kind, tail in (("a", ""), ("d", f" / {i + 500}")):
                text = f"x{i} {ANSWER_WORDS[lang]} {i + 100}{tail}"
                rows.append({"run_id": f"r{kind}", "item_id": f"m{i}", "lang": lang, "gold": 1,
                             "output_text": text, "pred_number": extract_number(text)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def key():
    return an.sample(_rows())


def test_every_block_is_balanced_and_repeats_come_from_the_previous_block(key):
    first = key[key.repeat_of == ""]
    assert (first.groupby(["block", "lang", "disagree"]).size() == an.PER_STRATUM).all()
    assert not first.duplicated(["lang", "output_text"]).any() and key.label_id.is_unique
    again = key[key.repeat_of != ""].merge(first, left_on="repeat_of", right_on="label_id")
    assert len(again) == an.REPEATS * (an.BLOCKS - 1)
    assert (again.block_x == again.block_y + 1).all()
    assert (again.output_text_x == again.output_text_y).all()
    pd.testing.assert_frame_equal(key, an.sample(_rows()))


def test_sheet_hides_everything_but_text_language_and_question(key, tmp_path):
    sheet = an.write_sheet(key, {f"m{i}": "Q </script>" for i in range(30)}, "D=__ITEMS__;",
                           tmp_path)
    items = json.loads(sheet.read_text()[2:-1])
    assert all(set(i) == {"id", "block", "lang", "text", "question"} for i in items)
    assert "</script>" not in sheet.read_text()


def _labels(key, column, blocks=(0, 1)):
    return [{"id": r.label_id, "status": "number", "value": getattr(r, column)}
            for r in key[key.block.isin(blocks)].itertuples()]


def test_score_recovers_the_right_extractor_and_uses_complete_blocks_only(key):
    labels = _labels(key, "answer_word") + _labels(key, "last_number", (2,))[:5]
    out = an.score(key, labels, n_resamples=50)
    assert out["blocks"] == 2 and out["repeat_consistency"] == 1.0
    assert out["overall"]["answer_word"]["rate"] == 1.0
    assert out["overall"]["last_number"]["rate"] == pytest.approx(0.5)  # equal strata
    assert out["answer_word_minus_last_number"]["low"] > 0


def test_score_counts_none_as_a_miss_and_drops_unclear(key):
    labels = _labels(key, "last_number", (0,))
    labels[0] = {"id": labels[0]["id"], "status": "none", "value": None}
    labels[1] = {"id": labels[1]["id"], "status": "unclear", "value": None}
    out = an.score(key, labels, n_resamples=20)
    assert out["none"] == 1 and out["unclear"] == 1 and out["used"] == out["labelled"] - 1
    assert out["overall"]["last_number"]["rate"] < 1
    with pytest.raises(ValueError, match="complete"):
        an.score(key, labels[:3])


def test_partial_blocks_count_only_when_asked(key):
    labels = _labels(key, "answer_word") + _labels(key, "last_number", (2,))[:5]
    out = an.score(key, labels, n_resamples=20, complete_only=False)
    whole = an.score(key, labels, n_resamples=20)
    extra = {x["id"] for x in labels[-5:]}
    fresh = int((key.label_id.isin(extra) & (key.repeat_of == "")).sum())
    assert out["labelled"] == whole["labelled"] + fresh
    assert out["blocks"] == 2


def test_agreement_uses_shared_items_and_lists_differences():
    a = [{"id": "x", "status": "number", "value": 1.0},
         {"id": "y", "status": "none", "value": None},
         {"id": "z", "status": "number", "value": 3.0},
         {"id": "only-a", "status": "none", "value": None}]
    b = [{"id": "x", "status": "number", "value": 1}, {"id": "y", "status": "unclear",
                                                      "value": None},
         {"id": "z", "status": "number", "value": 4}]
    out = an.agreement(a, b)
    assert (out["shared"], out["agree"]) == (3, 1)
    assert (out["both_number"], out["both_number_agree"]) == (2, 1)
    assert out["differences"] == [{"id": "y", "a": "none", "b": "unclear"},
                                  {"id": "z", "a": 3.0, "b": 4}]
    assert an.agreement(a, b, exclude={"y", "z"})["rate"] == 1.0
    with pytest.raises(ValueError, match="shared"):
        an.agreement(a, b, exclude={"x", "y", "z"})
