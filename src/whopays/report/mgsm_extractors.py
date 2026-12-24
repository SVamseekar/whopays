"""MGSM contrasts under two answer extractors (exploratory; DECISIONS 2026-11-15).

The primary score reads the last number of an output; the second reads the first number after
the last answer word. A contrast may be claimed only when both give the same sign and both are
significant after correction. The second score was written after outputs had been seen.
"""
from __future__ import annotations

import pandas as pd

from whopays.report.hypotheses import language_config_table
from whopays.tasks.mgsm import extract_after_answer_word

KEYS = ["model", "task", "weight", "kv", "calib", "seed", "lang"]


def answer_word_correct(rows: pd.DataFrame) -> pd.Series:
    """Correctness of MGSM rows under the answer-word extractor, by the primary score's rule."""
    values = [extract_after_answer_word(text, lang)[0]
              for text, lang in zip(rows.output_text, rows.lang, strict=True)]
    return pd.Series([v is not None and abs(v - gold) < 1e-6
                      for v, gold in zip(values, rows.gold, strict=True)], index=rows.index)


def compare_extractors(quality: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """MGSM change from FP16 per language and configuration under both extractors.

    `quality` holds the rows of the whole comparison family (Belebele too), so that the
    correction covers the same comparisons as the primary table; only MGSM scores are replaced.
    `cap_change` is the change in the share of outputs cut off by the token limit: where it is
    large, part of a change may come from how outputs end.
    """
    is_mgsm = quality.task == "mgsm"
    mgsm = quality[is_mgsm]
    swapped = quality.assign(correct=quality.correct.astype(bool))
    swapped.loc[is_mgsm, "correct"] = answer_word_correct(mgsm)
    columns = ["delta", "low", "high", "p_bh", "reject"]
    last, word = (language_config_table(rows, **kwargs)[[*KEYS, *columns]]
                  for rows in (quality, swapped))
    table = last.merge(word, on=KEYS, suffixes=("_last", "_word"), validate="one_to_one")
    table = table[table.task == "mgsm"].reset_index(drop=True)
    cap = mgsm.groupby(["model", "weight", "kv", "lang"]).hit_max_tokens.mean()
    table["cap_change"] = [cap[(r.model, r.weight, r.kv, r.lang)]
                           - cap[(r.model, "fp16", "full", r.lang)] for r in table.itertuples()]
    table["claimable"] = (table.reject_last & table.reject_word
                          & (table.delta_last * table.delta_word > 0))
    return table
