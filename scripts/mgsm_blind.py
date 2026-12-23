"""Blind MGSM labelling: `make` writes the sheet, `score LABELS.json` compares the extractors."""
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
    sub.add_parser("score").add_argument("labels")
    args = parser.parse_args()
    key_path = FOLDER / "KEY_do_not_open.jsonl"
    if args.cmd == "score":
        key = pd.read_json(key_path, lines=True, dtype={"repeat_of": str})
        print(json.dumps(annotation.score(key, json.loads(Path(args.labels).read_text())),
                         indent=1))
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
                                   (ROOT / "scripts" / "mgsm_blind_template.html").read_text(),
                                   FOLDER)
    print(len(key), "items;", sheet)
    print("key sha256", hashlib.sha256(key_path.read_bytes()).hexdigest())
    print(key.drop_duplicates(["lang", "disagree"]).pivot(index="lang", columns="disagree",
                                                         values="stratum_size"))


if __name__ == "__main__":
    main()
