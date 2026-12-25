"""The audit draft's reference list matches references.bib, and every citation has an entry."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_references as br  # noqa: E402

BIB = """@misc{a2024x,
  author = {Doe, Jane and Roe, Sam},
  title = {A Title},
  note = {arXiv:1},
  year = {2024},
  url = {https://arxiv.org/abs/1},
}
"""


def test_render_and_missing_entry():
    draft = f"[Doe](https://arxiv.org/abs/1)\n{br.START}\nold\n{br.END}\n"
    assert "- Jane Doe and Sam Roe. 2024. A Title. arXiv:1." in br.build(draft, BIB)
    with pytest.raises(SystemExit, match="cited without entry"):
        br.build("[New](https://arxiv.org/abs/2)" + draft, BIB)


def test_draft_is_current():
    text = br.DRAFT.read_text(encoding="utf-8")
    assert br.build(text, br.BIB.read_text(encoding="utf-8")) == text
