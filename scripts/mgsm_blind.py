"""Blind MGSM labelling sheet.

`make` writes the sheet and its key, `refresh` updates the page text only,
`score LABELS.json` compares both extractors with the labels, and `agree A.json B.json`
compares two readers. Items are numbered by their position on the page.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from whopays import annotation
from whopays.config import load_jobs

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "runs" / "annotation" / "mgsm_v1"  # git-ignored: the key must stay unread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    sub.add_parser("refresh", help="rebuild the page text; items, key and labels stay the same")
    score = sub.add_parser("score")
    score.add_argument("labels")
    score.add_argument("--all-labels", action="store_true", help="also use unfinished blocks")
    agree = sub.add_parser("agree")
    agree.add_argument("a")
    agree.add_argument("b")
    agree.add_argument("--exclude", type=int, nargs="*", default=[], help="item numbers")
    agree.add_argument("--blocks", type=int, help="use only the first N blocks")
    args = parser.parse_args()
    key_path = FOLDER / "KEY_do_not_open.jsonl"
    if args.cmd == "score":
        key = pd.read_json(key_path, lines=True, dtype={"repeat_of": str})
        print(json.dumps(annotation.score(key, json.loads(Path(args.labels).read_text()),
                                          complete_only=not args.all_labels), indent=1))
        return
    if args.cmd == "agree":
        page = pd.read_json(key_path, lines=True, dtype={"repeat_of": str})
        drop = {page.label_id[n - 1] for n in args.exclude}
        if args.blocks is not None:
            drop |= set(page.label_id[page.block >= args.blocks])
        a, b = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
        out = annotation.agreement(a, b, drop)
        number = {label: n for n, label in enumerate(page.label_id, 1)}
        out["differences"] = [{"item": number[d["id"]], "lang": page.lang[number[d["id"]] - 1],
                               **d} for d in out["differences"]]
        print(json.dumps(out, indent=1))
        return
    template = (ROOT / "scripts" / "mgsm_blind_template.html").read_text()
    if args.cmd == "refresh":
        sheet = FOLDER / "sheet.html"
        line = next(x for x in sheet.read_text().splitlines() if x.startswith("const ITEMS="))
        items, _ = json.JSONDecoder().raw_decode(line.removeprefix("const ITEMS="))
        notes = json.loads((ROOT / "scripts" / "mgsm_translations.json").read_text())
        for number, text in notes.items():  # keyed by the item's position on the page
            items[int(number) - 1]["translation"] = text
        sheet.write_text(annotation.render(items, template))
        print(sheet)
        return
    if key_path.exists():
        raise SystemExit(f"{FOLDER} already holds a sheet; labels refer to it")
    from whopays.datasets import mgsm

    columns = ["run_id", "item_id", "lang", "output_text", "gold", "pred_number"]
    jobs = [c for c in load_jobs(ROOT / "configs" / "audit.yaml") if c.task == "mgsm"]
    rows = pd.concat([pd.read_parquet(ROOT / "results" / c.run_id / "items.parquet",
                                      columns=columns) for c in jobs], ignore_index=True)
    key = annotation.sample(rows)
    sheet = annotation.write_sheet(key, {q["item_id"]: q["question"] for q in mgsm("en")},
                                   template, FOLDER)
    print(len(key), "items;", sheet)
    print("key sha256", hashlib.sha256(key_path.read_bytes()).hexdigest())
    print(key.drop_duplicates(["lang", "disagree"]).pivot(index="lang", columns="disagree",
                                                         values="stratum_size"))


if __name__ == "__main__":
    main()
