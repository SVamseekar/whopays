"""Shapley attribution of accuracy loss and of language disparity to optimization layers.

`attribute` has two players, weight quantization (W) and cache compression (K). It leaves
speculative decoding (S) out because S should not change the output; a player that changes
nothing gets a value of zero and leaves the other values as they are. `attribute_three` checks
that on the speed grid, where all eight cells exist. Descriptive (DECISIONS 2026-12-24).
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


def three_player(w, k, s, wk, ws, ks, wks) -> dict:
    """Shapley values of W, K and S, for v(empty) = 0. Arrays broadcast.

    `weight_shift` and `cache_shift` are what the values of W and K change by when S is taken
    into account, against the two-player values of the same cells without S.
    """
    from_weight = w / 3 + (wk - k + ws - s) / 6 + (wks - ks) / 3
    from_cache = k / 3 + (wk - w + ks - s) / 6 + (wks - ws) / 3
    from_spec = s / 3 + (ws - w + ks - k) / 6 + (wks - wk) / 3
    two = two_player(w, k, wk)
    return {"from_weight": from_weight, "from_cache": from_cache, "from_spec": from_spec,
            "total": wks, "weight_shift": from_weight - two["from_weight"],
            "cache_shift": from_cache - two["from_cache"]}


def _cell(rows: pd.DataFrame, weight: str, kv: str, spec: bool) -> pd.DataFrame:
    cell = rows[(rows.weight == weight) & (rows.kv == kv) & (rows.spec.astype(bool) == spec)]
    if cell.empty:
        raise ValueError(f"missing factorial cell {weight}/{kv}" + ("/draft" if spec else ""))
    return cell


def _losses(rows: pd.DataFrame, cells: dict, n_resamples: int, seed: int) -> dict:
    """Accuracy loss of every cell against `base`: {target: {cell: draws}}.

    Targets are the languages, `mean`, `worst` and `spread`. Draw 0 is the point estimate; the
    others resample items, with one draw shared by languages and cells.
    """
    panels = {name: _panel(_cell(rows, *key)) for name, key in cells.items()}
    base = panels["base"]
    langs = [c for c in CODES if c in base]
    for panel in panels.values():
        if not panel.index.equals(base.index) or set(panel) != set(base):
            raise ValueError("cells must cover identical items and languages")
    n = len(base)
    counts = np.vstack([np.ones(n, dtype=int), np.random.default_rng(seed).multinomial(
        n, np.full(n, 1 / n), size=n_resamples)])
    loss = {name: counts @ (base[langs] - panels[name][langs]).to_numpy() / n
            for name in cells if name != "base"}
    values = {lang: {p: v[:, i] for p, v in loss.items()} for i, lang in enumerate(langs)}
    values["mean"] = {p: v.mean(axis=1) for p, v in loss.items()}
    values["worst"] = {p: v.max(axis=1) for p, v in loss.items()}
    values["spread"] = {p: np.ptp(v, axis=1) for p, v in loss.items()}
    return values


def _summary(parts: dict) -> dict:
    record = {}
    for name, draws in parts.items():
        low, high = np.quantile(draws[1:], [0.025, 0.975])
        record |= {name: float(draws[0]), f"{name}_low": float(low), f"{name}_high": float(high)}
    return record


def attribute(rows: pd.DataFrame, weight: str, kv: str, *, n_resamples: int = 2000,
              seed: int = 0) -> pd.DataFrame:
    """Attribution over one 2 x 2 sub-grid of one model, task and calibration seed.

    One row per language (accuracy loss against FP16 with the full cache, positive is worse),
    then `mean` over languages, `worst` (largest loss of any language) and `spread` (largest
    minus smallest loss).
    Each has the two contributions, their sum and the interaction, with item-bootstrap
    intervals that share one draw across languages and cells.
    """
    values = _losses(rows, {"base": ("fp16", "full", False), "W": (weight, "full", False),
                            "K": ("fp16", kv, False), "WK": (weight, kv, False)},
                     n_resamples, seed)
    records = []
    for target, v in values.items():
        records.append({"target": target, **_summary(two_player(v["W"], v["K"], v["WK"]))})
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


def worst_languages(table: pd.DataFrame) -> pd.DataFrame:
    """The language that loses most under both layers, with its own split, per sub-grid.

    The `worst` target is a different quantity: it takes the maximum over languages in every
    cell separately, so its parts can come from different languages and describe none of them.
    """
    keys = ["model", "weight", "kv"]
    langs = table[table.target.isin(CODES)]
    worst = langs.loc[langs.groupby(keys, sort=False).total.idxmax()]
    context = pd.concat([table[table.target == t].set_index(keys).total.rename(f"{t}_loss")
                         for t in ("en", "mean")], axis=1)
    return worst.rename(columns={"target": "lang"}).join(context, on=keys).reset_index(drop=True)


def attribute_three(rows: pd.DataFrame, weight: str, kv: str = "evict", *,
                    n_resamples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """W, K and S values over one 2 x 2 x 2 sub-grid, same targets and loss as `attribute`."""
    values = _losses(rows, {
        "base": ("fp16", "full", False), "w": (weight, "full", False), "k": ("fp16", kv, False),
        "s": ("fp16", "full", True), "wk": (weight, kv, False), "ws": (weight, "full", True),
        "ks": ("fp16", kv, True), "wks": (weight, kv, True)}, n_resamples, seed)
    return pd.DataFrame([{"target": t, **_summary(three_player(**v))} for t, v in values.items()])


def draft_flips(rows: pd.DataFrame) -> pd.DataFrame:
    """Items whose correctness changes when only the draft is switched on, per cell.

    `lost` and `gained` are counted apart, because they cancel in an accuracy.
    """
    records = []
    for (weight, kv), group in rows.groupby(["weight", "kv"], sort=False):
        off, on = (_panel(_cell(group, weight, kv, spec)) for spec in (False, True))
        if not off.index.equals(on.index) or list(off) != list(on):
            raise ValueError("cells must cover identical items and languages")
        for lang in [c for c in CODES if c in off]:
            change = on[lang] - off[lang]
            records.append({"weight": weight, "kv": kv, "lang": lang, "items": len(off),
                            "lost": int((change < 0).sum()), "gained": int((change > 0).sum())})
    return pd.DataFrame(records)


def two_layers_adequate(table: pd.DataFrame, *, items: int = 30, mean_limit: float = 0.01):
    """The rule of DECISIONS 2026-12-24 on one `attribute_three` table: (verdict, offenders).

    Leaving S out may move the W and K values by at most one item in every language and by at
    most `mean_limit` in the mean over languages.
    """
    shift = table.set_index("target")[["weight_shift", "cache_shift"]].abs().max(axis=1)
    limit = pd.Series(1 / items, index=[t for t in shift.index if t in CODES])
    limit["mean"] = mean_limit
    bad = [t for t, v in limit.items() if shift[t] > v + 1e-9]
    return not bad, bad
