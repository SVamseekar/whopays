"""Write the reference list of the audit draft from docs/preprint/references.bib.

    python scripts/build_references.py            # rewrite the list in the draft
    python scripts/build_references.py --check    # fail if it is out of date

Citations in the draft are links to a reference's `url`. The script fails when a link to a paper
has no entry, or when an entry is never cited.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PREPRINT = Path(__file__).resolve().parents[1] / "docs" / "preprint"
BIB, DRAFT = PREPRINT / "references.bib", PREPRINT / "AUDIT_DRAFT.md"
START, END = "<!-- references:start -->", "<!-- references:end -->"
PAPER_LINK = re.compile(
    r"\]\((https://(?:arxiv\.org|doi\.org|openreview\.net|www\.alphaxiv\.org"
    r"|www\.researchsquare\.com|github\.com/ModelCloud)/(?:[^()\s]|\([^()\s]*\))+)\)")


def parse(text: str) -> list[dict]:
    entries = []
    for kind, key, body in re.findall(r"^@(\w+)\{(\w+),\n(.*?)^\}", text, re.S | re.M):
        fields = dict(re.findall(r"^  (\w+) = \{(.*)\},$", body, re.M))
        entries.append({"kind": kind, "key": key, **fields})
    return entries


def _name(author: str) -> str:
    if author.startswith("{"):
        return author.strip("{}")
    family, given = author.split(", ")
    return f"{given} {family}"


def authors(field: str) -> str:
    names = field.split(" and ")
    if names[-1] == "others":
        return ", ".join(_name(n) for n in names[:-1]) + ", et al."
    shown = [_name(n) for n in names]
    if len(shown) == 1:
        return shown[0] + "."
    return ", ".join(shown[:-1]) + (", and " if len(shown) > 2 else " and ") + shown[-1] + "."


def render(e: dict) -> str:
    title = e["title"].replace("_", r"\_")
    text = f"{authors(e['author'])} {e['year']}. {title}{'' if title.endswith('?') else '.'}"
    pages = e.get("pages", "").replace("--", "–")
    if "journal" in e:
        text += f" *{e['journal']}*, {e['volume']}({e['number']}):{pages}."
    elif "booktitle" in e:
        text += f" In *{e['booktitle']}*" + (f", pages {pages}." if pages else ".")
    else:
        text += f" {e['note']}."
    return f"- {text} [{e['url'].removeprefix('https://')}]({e['url']})"


def sort_key(e: dict) -> tuple[str, str]:
    return e["author"].strip("{").split(",")[0].casefold(), e["year"]


def build(draft: str, bib: str) -> str:
    entries = parse(bib)
    head, rest = draft.split(START)
    tail = rest.split(END)[1]
    cited, known = set(PAPER_LINK.findall(head + tail)), {e["url"] for e in entries}
    if cited != known:
        raise SystemExit(f"cited without entry: {sorted(cited - known)}\n"
                         f"entry never cited: {sorted(known - cited)}")
    items = "\n".join(render(e) for e in sorted(entries, key=sort_key))
    return f"{head}{START}\n{items}\n{END}{tail}"


def main() -> None:
    draft = DRAFT.read_text(encoding="utf-8")
    new = build(draft, BIB.read_text(encoding="utf-8"))
    if "--check" in sys.argv:
        if new != draft:
            raise SystemExit("reference list is out of date: run scripts/build_references.py")
        return
    DRAFT.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
