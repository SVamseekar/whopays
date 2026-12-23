"""T4 checks that a faster code path reproduces logged results (EFFICIENCY_LOG 2026-12-23)."""
from __future__ import annotations

import json
import time

import pandas as pd

from whopays.config import RunConfig


def compare_scores(logged: pd.DataFrame, new: pd.DataFrame) -> dict:
    """Paired agreement of two Belebele scorings of the same weights and items."""
    pair = logged.set_index("item_id").join(new.set_index("item_id"), rsuffix="_new", how="inner")
    if not len(pair) == len(logged) == len(new):
        raise ValueError("the two scorings do not cover the same items")
    drift = (pair.gold_logprob - pair.gold_logprob_new).abs()
    return {"items": len(pair), "acc_logged": 100 * float(pair.correct.mean()),
            "acc_new": 100 * float(pair.correct_new.mean()),
            "pred_changes": int((pair.pred != pair.pred_new).sum()),
            "drift_median": float(drift.median()), "drift_max": float(drift.max()),
            "s_logged": float(pair.wall_time_s.sum()), "s_new": float(pair.wall_time_s_new.sum())}


def gptq_check(model: str, weight: str, calib: str, seed: int, *,
               score_langs: list[str] = ()) -> int:
    """Quantize once and compare the digest with the logged audit run of the same weights.

    With `score_langs`, also score Belebele in batches on those weights and print the paired
    agreement with the logged item-by-item runs. Returns 1 on a digest mismatch.
    """
    from whopays.env import results_root
    from whopays.io.hub_sync import pull_runs
    from whopays.io.results import load_runs
    from whopays.models.loader import load
    from whopays.tasks import get_task

    root = results_root()
    base = {"model": model, "task": "belebele", "weight": weight, "calib": calib, "seed": seed}
    logged = [RunConfig(**base, lang=lang) for lang in (score_langs or ["en"])]
    pull_runs(root, [c.run_id for c in logged])
    digests = {json.loads(p.read_text())["weights_sha256"] for c in logged
               if (p := root / c.run_id / "layer_error.json").exists()}
    if len(digests) != 1:
        raise RuntimeError(f"expected one logged digest, found {digests}")
    expect = digests.pop()
    start = time.monotonic()
    bundle = load(logged[0])
    summary = bundle.quantization
    state = "PASS" if summary["weights_sha256"] == expect else "FAIL"
    print(f"gptq identity {state}: {model} {weight} {calib} seed {seed} "
          f"timing={summary.get('gptq_timing_s')} load_total_s={time.monotonic() - start:.0f}")
    print(f"digest   {summary['weights_sha256']}\nlogged   {expect}", flush=True)
    rows = []
    for cfg in logged if score_langs else []:
        new = pd.DataFrame(get_task("belebele")(
            cfg.model_copy(update={"batched_scoring": True}), bundle, set()))
        rows.append({"lang": cfg.lang, **compare_scores(load_runs(root, [cfg]), new)})
    if rows:
        print(pd.DataFrame(rows).round(4).to_string(index=False))
    return int(state == "FAIL")
