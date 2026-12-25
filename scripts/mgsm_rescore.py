"""Score the audit's MGSM outputs with both answer extractors (exploratory, CPU, about 30 s).

    python scripts/mgsm_rescore.py

Reads results/ (858 audit runs) and writes docs/paper1/figures/audit_full_mgsm_extractors.csv, with
every contrast against FP16 under both extractors, and docs/paper1/figures/audit_full_mgsm_cap.csv,
with the share of lost answers that were cut off at the token limit (full cache only).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.report.mgsm_extractors import answer_word_correct, compare_extractors

ROOT = Path(__file__).resolve().parents[1]
FACTORS = ["model", "task", "weight", "kv", "calib", "seed", "spec", "lang", "limit"]
COLUMNS = ["item_id", "correct", "gold", "output_text", "hit_max_tokens"]


def load() -> pd.DataFrame:
    frames = []
    for job in load_jobs(ROOT / "configs" / "audit.yaml"):
        if job.task not in ("belebele", "mgsm"):
            continue
        rows = pd.read_parquet(ROOT / "results" / job.run_id / "items.parquet")
        rows = rows[[c for c in COLUMNS if c in rows]]
        frames.append(rows.assign(**{f: getattr(job, f) for f in FACTORS}))
    return pd.concat(frames, ignore_index=True)


def cap_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per weight level: how many lost answers hit the token limit, and accuracy without it."""
    mgsm = rows[(rows.task == "mgsm") & (rows.kv == "full")]
    mgsm = mgsm.assign(last_number=mgsm.correct.astype(bool), answer_word=answer_word_correct(mgsm))
    base = mgsm[mgsm.weight == "fp16"]
    records = []
    for (model, weight), group in mgsm[mgsm.weight != "fp16"].groupby(["model", "weight"]):
        pair = group.merge(base, on=["model", "lang", "item_id"], suffixes=("", "_fp16"),
                           validate="one_to_one")
        cap, cap_fp16 = pair.hit_max_tokens.astype(bool), pair.hit_max_tokens_fp16.astype(bool)
        whole = pair[~cap & ~cap_fp16]
        for score in ("last_number", "answer_word"):
            lost = pair[score + "_fp16"] & ~pair[score]
            records.append({
                "model": model, "weight": weight, "extractor": score, "lost": int(lost.sum()),
                "lost_capped": cap[lost].mean(),
                "lost_newly_capped": (cap & ~cap_fp16)[lost].mean(),
                "uncapped_items": len(whole), "uncapped_fp16": whole[score + "_fp16"].mean(),
                "uncapped_treated": whole[score].mean()})
    return pd.DataFrame(records)


def main() -> None:
    rows = load()
    figures = ROOT / "docs" / "paper1" / "figures"
    table = compare_extractors(rows)
    table.to_csv(figures / "audit_full_mgsm_extractors.csv", index=False)
    cap_table(rows).to_csv(figures / "audit_full_mgsm_cap.csv", index=False)
    print(f"{len(table)} contrasts: {table.reject_last.sum()} significant with the last number, "
          f"{table.reject_word.sum()} with the answer word, {table.claimable.sum()} with both")


if __name__ == "__main__":
    main()
