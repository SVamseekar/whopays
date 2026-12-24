"""Two-extractor MGSM contrasts on planted outputs. No research measurements."""
import pandas as pd

from whopays.report.mgsm_extractors import answer_word_correct, compare_extractors

RIGHT = "Answer: 7"
RESTATED = "Answer: 7 eggs in 4 weeks"  # right answer, but the last number is 4
WRONG = "Answer: 5"


def _rows(texts, weight="fp16", task="mgsm", calib="none"):
    last = {RIGHT: True, RESTATED: False, WRONG: False}
    return pd.DataFrame([dict(
        model="m", task=task, weight=weight, kv="full", calib=calib, seed=0, spec=False,
        lang="en", item_id=f"i{i:03d}", gold=7, output_text=t, correct=last[t],
        hit_max_tokens=t == RESTATED) for i, t in enumerate(texts)])


def test_answer_word_score_reads_a_restated_answer():
    assert answer_word_correct(_rows([RIGHT, RESTATED, WRONG])).tolist() == [True, True, False]


def test_a_loss_seen_only_by_the_last_number_is_not_claimable():
    base = _rows([RIGHT] * 60)
    moved = _rows([RESTATED] * 40 + [RIGHT] * 20, "w8_rtn")
    lost = _rows([WRONG] * 40 + [RIGHT] * 20, "w3_gptq", calib="multi")
    table = compare_extractors(pd.concat([base, moved, lost], ignore_index=True),
                               n_resamples=50).set_index("weight")
    row = table.loc["w8_rtn"]
    assert row.reject_last and not row.reject_word and not row.claimable
    assert row.delta_word == 0 and row.cap_change == 40 / 60
    assert table.loc["w3_gptq", "claimable"]


def test_belebele_stays_in_the_family_and_keeps_its_scores():
    mgsm = pd.concat([_rows([RIGHT] * 40), _rows([WRONG] * 7 + [RIGHT] * 33, "w8_rtn")])
    belebele = pd.concat([_rows([RIGHT] * 40, task="belebele"),
                          _rows([RESTATED] * 1 + [RIGHT] * 39, "w8_rtn", task="belebele")])
    alone = compare_extractors(mgsm.reset_index(drop=True), n_resamples=20)
    family = compare_extractors(pd.concat([mgsm, belebele], ignore_index=True), n_resamples=20)
    assert set(family.task) == {"mgsm"}
    assert family.p_bh_word.iloc[0] > alone.p_bh_word.iloc[0]
