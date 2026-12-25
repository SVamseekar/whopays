"""Tables 4 to 6 of the audit draft agree with their CSV files and with each other."""
from pathlib import Path

import pandas as pd
import pytest

from whopays.languages import CODES

PAPER = Path(__file__).resolve().parents[1] / "docs" / "paper1"
WEIGHTS = {"W8": "w8_rtn", "W4": "w4_gptq", "W3": "w3_gptq"}
CACHES = {"4-bit": "quant4", "evict": "evict"}


def _table(number: int) -> list[list[str]]:
    text = (PAPER / "AUDIT_DRAFT.md").read_text(encoding="utf-8")
    lines = text.split(f"**Table {number}.**", 1)[1].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def _numbers(cell: str) -> list[float]:
    for old, new in (("−", "-"), ("\\*", ""), ("[", " "), ("]", " "), (",", " "), ("/", " ")):
        cell = cell.replace(old, new)
    return [float(x) for x in cell.split()]


def _csv(name: str) -> pd.DataFrame:
    table = pd.read_csv(PAPER / "figures" / f"audit_full_{name}.csv")
    return table.assign(size=table.model.str.extract(r"-([\d.]+B)-")[0])


def _close(shown: list[float], values: list[float]) -> None:
    assert shown == pytest.approx([100 * v for v in values], abs=0.0501)


def test_table_5_splits_the_loss_of_the_language_it_names():
    shapley = _csv("shapley").set_index(["size", "weight", "kv", "target"]).sort_index()
    rows = _table(5)
    assert len(rows) == 12
    for size, weight, cache, lang, *cells in rows:
        cell = shapley.loc[(size, WEIGHTS[weight], CACHES[cache])]
        assert cell.loc[list(CODES), "total"].idxmax() == lang
        for text, part in zip(cells, ("from_weight", "from_cache", "total"), strict=False):
            _close(_numbers(text), cell.loc[lang, [part, f"{part}_low", f"{part}_high"]].tolist())
        _close(_numbers(cells[3] + " " + cells[4]), cell.loc[["en", "mean"], "total"].tolist())


def test_table_6_matches_the_same_file():
    shapley = _csv("shapley").set_index(["size", "weight", "kv", "target"]).sort_index()
    rows = _table(6)
    assert [r[0] for r in rows] == list(CODES)
    for lang, *cells in rows:
        settings = [(s, w) for s in ("1.5B", "3B") for w in WEIGHTS.values()]
        for text, (size, weight) in zip(cells, settings, strict=True):
            row = shapley.loc[(size, weight, "evict", lang)]
            _close(_numbers(text), [row.from_weight, row.from_cache])


def test_table_4_matches_the_mgsm_files():
    base = _csv("mgsm_fp16").set_index(["size", "lang"])
    change = _csv("mgsm_extractors")
    change = change[change.kv == "full"].set_index(["size", "weight", "lang"])
    rows = _table(4)
    assert [r[0] for r in rows] == list(CODES)
    for lang, *cells in rows:
        for size, part in (("1.5B", cells[:4]), ("3B", cells[4:])):
            fp16 = base.loc[(size, lang)]
            _close(_numbers(part[0]), [fp16.last_number, fp16.answer_word])
            for text, weight in zip(part[1:], WEIGHTS.values(), strict=True):
                row = change.loc[(size, weight, lang)]
                _close(_numbers(text), [row.delta_last, row.delta_word])
                assert ("*" in text) == bool(row.claimable)
