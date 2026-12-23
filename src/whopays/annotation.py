"""Blind human check of MGSM answer extraction (DECISIONS 2026-11-15 and 2026-12-23).

A reader sees an output and types the final answer it states, without the gold answer, the
model, the treatment or either extractor's reading. Items come in blocks. Each block holds the
same number of extractor agreements and disagreements per language, so labelling may stop after
any complete block. `score` was written before any label existed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from whopays.tasks.mgsm import extract_after_answer_word

SEED = 20261223
BLOCKS, PER_STRATUM, REPEATS = 10, 2, 2  # per block: 2 + 2 per language, plus 2 repeats
STATUSES = ("number", "none", "unclear")


def _same(a, b) -> bool:
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return (a is None or pd.isna(a)) and (b is None or pd.isna(b))
    return abs(float(a) - float(b)) < 1e-6


def with_extractors(rows: pd.DataFrame) -> pd.DataFrame:
    """Add both readings and whether they differ; one row per distinct output per language."""
    out = rows[rows.output_text.str.strip() != ""].drop_duplicates(["lang", "output_text"]).copy()
    out["last_number"] = out.pred_number
    out["answer_word"] = [extract_after_answer_word(t, lang)[0]
                          for t, lang in zip(out.output_text, out.lang, strict=True)]
    out["disagree"] = [not _same(a, b)
                       for a, b in zip(out.last_number, out.answer_word, strict=True)]
    return out


def sample(rows: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """The labelling order with its key: extractor readings, gold and stratum sizes."""
    rng = np.random.default_rng(seed)
    frame = with_extractors(rows).sort_values(["run_id", "item_id"])
    need, picked = BLOCKS * PER_STRATUM, []
    for (lang, disagree), group in frame.groupby(["lang", "disagree"]):
        if len(group) < need:
            raise ValueError(f"{lang}: {len(group)} outputs with disagree={disagree}, need {need}")
        chosen = group.iloc[rng.choice(len(group), need, replace=False)].copy()
        chosen["block"] = np.repeat(np.arange(BLOCKS), PER_STRATUM)
        chosen["stratum_size"] = len(group)
        picked.append(chosen)
    picked = pd.concat(picked)
    blocks = []
    for b in range(BLOCKS):
        block = picked[picked.block == b].assign(repeat_of="")
        block["label_id"] = [f"b{b}-{i:02d}" for i in rng.permutation(len(block))]
        if b:  # intra-reader consistency: two items from the previous block come back
            again = blocks[-1][blocks[-1].repeat_of == ""].sample(REPEATS, random_state=seed + b)
            block = pd.concat([block, again.assign(
                block=b, repeat_of=again.label_id, label_id=[f"b{b}-r{i}" for i in range(REPEATS)]
            )])
        blocks.append(block.iloc[rng.permutation(len(block))])
    keep = ["label_id", "block", "repeat_of", "run_id", "item_id", "lang", "output_text", "gold",
            "last_number", "answer_word", "disagree", "stratum_size"]
    return pd.concat(blocks)[keep].reset_index(drop=True)


def render(items: list[dict], template: str) -> str:
    """The page with its items as inline JSON that cannot close the script tag."""
    return template.replace("__ITEMS__",
                            json.dumps(items, ensure_ascii=False).replace("<", "\\u003c"))


def write_sheet(key: pd.DataFrame, questions: dict[str, str], template: str, folder: Path) -> Path:
    """Write the page the reader opens and, separately, the key they must not open."""
    folder.mkdir(parents=True, exist_ok=True)
    items = [{"id": r.label_id, "block": int(r.block), "lang": r.lang,
              "text": r.output_text.strip(), "question": questions[r.item_id]}
             for r in key.itertuples()]
    sheet = folder / "sheet.html"
    sheet.write_text(render(items, template))
    key.to_json(folder / "KEY_do_not_open.jsonl", orient="records", lines=True, force_ascii=False)
    return sheet


def score(key: pd.DataFrame, labels: list[dict], *, n_resamples: int = 2000,
          seed: int = 0, complete_only: bool = True) -> dict:
    """How often each extractor matches the reader, per language and overall.

    Rule fixed before labelling: complete blocks only; "unclear" labels are excluded and counted;
    "none" (no final answer stated) matches only an extractor that returned nothing. Rates weight
    the two strata by their size among all distinct outputs. Languages weigh equally overall.
    Intervals are percentile bootstraps within language and stratum. `complete_only=False` also
    uses labels from unfinished blocks, for the secondary result on all labels.
    """
    lab = pd.DataFrame(labels)
    if lab.duplicated("id").any() or not set(lab.status) <= set(STATUSES):
        raise ValueError("duplicate labels or unknown status")
    data = key.merge(lab, left_on="label_id", right_on="id", how="left")
    complete = data.groupby("block").status.apply(lambda s: s.notna().all())
    data = data[data.block.isin(complete[complete].index) if complete_only
                else data.status.notna()]
    if data.empty:
        raise ValueError("no complete block")
    value = data.value.where(data.status == "number")
    for name in ("last_number", "answer_word"):
        data[f"{name}_ok"] = [_same(v, x) for v, x in zip(value, data[name], strict=True)]
    first = data[data.repeat_of == ""]
    repeats = data[data.repeat_of != ""].merge(first, left_on="repeat_of", right_on="label_id",
                                               suffixes=("", "_first"))
    consistent = [a == b and _same(x, y) for a, b, x, y in zip(
        repeats.status, repeats.status_first, repeats.value, repeats.value_first, strict=True)]
    used = first[first.status != "unclear"]
    rng = np.random.default_rng(seed)

    def rates(frame):
        out = {}
        for lang, g in frame.groupby("lang"):
            strata = g.groupby("disagree")
            size = strata.stratum_size.first()
            out[lang] = [float((strata[f"{n}_ok"].mean() * size).sum() / size.sum())
                         for n in ("last_number", "answer_word")]
        return pd.DataFrame(out, index=["last_number", "answer_word"]).T

    groups = [g for _, g in used.groupby(["lang", "disagree"])]
    draws = [rates(pd.concat([g.iloc[rng.integers(len(g), size=len(g))] for g in groups]))
             for _ in range(n_resamples)]
    overall = np.array([d.mean().to_numpy() for d in draws])
    low, high = np.quantile(overall, [0.025, 0.975], axis=0)
    dlow, dhigh = np.quantile(overall[:, 1] - overall[:, 0], [0.025, 0.975])
    point = rates(used)
    return {"blocks": int(complete.sum()), "labelled": len(first), "used": len(used),
            "unclear": int((first.status == "unclear").sum()),
            "none": int((first.status == "none").sum()),
            "repeat_consistency": float(np.mean(consistent)) if consistent else None,
            "overall": {n: {"rate": float(point[n].mean()), "low": float(low[i]),
                            "high": float(high[i])} for i, n in enumerate(point.columns)},
            "answer_word_minus_last_number": {"low": float(dlow), "high": float(dhigh)},
            "by_language": point.round(4).to_dict("index")}


def agreement(a: list[dict], b: list[dict], exclude: set[str] = frozenset()) -> dict:
    """Raw agreement between two readers on the items both labelled; differences are listed."""
    def reading(label):
        return label["value"] if label["status"] == "number" else label["status"]

    first = {x["id"]: x for x in a}
    pairs = [(first[y["id"]], y) for y in b if y["id"] in first and y["id"] not in exclude]
    if not pairs:
        raise ValueError("no shared labels")
    same = [x["status"] == y["status"]
            and (x["status"] != "number" or _same(x["value"], y["value"])) for x, y in pairs]
    numbers = [s for s, (x, y) in zip(same, pairs, strict=True)
               if x["status"] == y["status"] == "number"]
    return {"shared": len(pairs), "agree": sum(same), "rate": sum(same) / len(pairs),
            "both_number": len(numbers), "both_number_agree": sum(numbers),
            "differences": [{"id": x["id"], "a": reading(x), "b": reading(y)}
                            for s, (x, y) in zip(same, pairs, strict=True) if not s]}
