"""Weight and cache Shapley attribution of accuracy loss and of language disparity.

Two players, weight quantization (W) and cache compression (K). Speculative decoding is left
out because it should not change the output; a player that changes nothing gets a value of zero
and leaves the other values as they are. Descriptive (DECISIONS 2026-12-24).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from whopays.languages import CODES
from whopays.report.hypotheses import _panel

CACHES = ("quant4", "evict")


def two_player(w, k, wk) -> dict:
    """Shapley values of W and K and their interaction, for v(empty) = 0. Arrays broadcast."""
    return {"from_weight": (w + wk - k) / 2, "from_cache": (k + wk - w) / 2,
            "interaction": wk - w - k, "total": wk}


def attribute(rows: pd.DataFrame, weight: str, kv: str, *, n_resamples: int = 2000,
              seed: int = 0) -> pd.DataFrame:
    """Attribution over one 2 x 2 sub-grid of one model, task and calibration seed.

    One row per language (accuracy loss against FP16 with the full cache, positive is worse),
    then `worst` (largest loss of any language) and `spread` (largest minus smallest loss).
    Each has the two contributions, their sum and the interaction, with item-bootstrap
    intervals that share one draw across languages and cells.
    """
    panels = {}
    for name, (w, k) in {"base": ("fp16", "full"), "W": (weight, "full"), "K": ("fp16", kv),
                         "WK": (weight, kv)}.items():
        cell = rows[(rows.weight == w) & (rows.kv == k) & ~rows.spec.astype(bool)]
        if cell.empty:
            raise ValueError(f"missing factorial cell {w}/{k}")
        panels[name] = _panel(cell)
    base = panels["base"]
    langs = [c for c in CODES if c in base]
    for panel in panels.values():
        if not panel.index.equals(base.index) or set(panel) != set(base):
            raise ValueError("cells must cover identical items and languages")
    n = len(base)
    counts = np.vstack([np.ones(n, dtype=int), np.random.default_rng(seed).multinomial(
        n, np.full(n, 1 / n), size=n_resamples)])  # row 0 is the point estimate
    loss = {name: counts @ (base[langs] - panels[name][langs]).to_numpy() / n
            for name in ("W", "K", "WK")}
    values = {lang: {p: v[:, i] for p, v in loss.items()} for i, lang in enumerate(langs)}
    values["worst"] = {p: v.max(axis=1) for p, v in loss.items()}
    values["spread"] = {p: np.ptp(v, axis=1) for p, v in loss.items()}
    records = []
    for target, v in values.items():
        record = {"target": target}
        for name, draws in two_player(v["W"], v["K"], v["WK"]).items():
            low, high = np.quantile(draws[1:], [0.025, 0.975])
            record |= {name: float(draws[0]), f"{name}_low": float(low),
                       f"{name}_high": float(high)}
        records.append(record)
    return pd.DataFrame(records)


def attribution_table(rows: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """`attribute` for every model, weight level and compressed cache in `rows`."""
    tables = []
    for model, frame in rows.groupby("model"):
        for weight in [w for w in dict.fromkeys(frame.weight) if w != "fp16"]:
            for kv in CACHES:
                table = attribute(frame, weight, kv, **kwargs)
                tables.append(table.assign(model=model, weight=weight, kv=kv))
    return pd.concat(tables, ignore_index=True)
