"""Decision rules for runs A and B of the mechanism paper.

Fixed before any run: docs/paper2/decisions/2026-12-25-mechanism-runs.md. All tables hold
the mean held-out FLORES NLL increase per sentence over FP16, in nats.
"""
from __future__ import annotations

import pandas as pd

from whopays.languages import CODES
from whopays.parityquant.pilot import increases

ARMS = ("plain", "pooled", "energy", "minimax", "minimax_tokens")
TARGET = "te"
EQUAL_SHARE = 1 / len(CODES)


def arm_table(rows: pd.DataFrame) -> pd.DataFrame:
    """arm, seed, lang, increase. *plain* is the equal mix without act-order."""
    fp16 = rows[rows.weight == "fp16"]
    act = rows.act_order.fillna(False).astype(bool)
    quant = rows.weight == "w3_gptq"
    parts = [increases(pd.concat([fp16, rows[quant & mask]])).assign(plain=plain)
             for plain, mask in ((True, ~act), (False, act))]
    table = pd.concat(parts, ignore_index=True)
    table["arm"] = table.calib_mix.where(~table.plain, "plain")
    return table[["arm", "seed", "lang", "increase"]]


def _complete(table: pd.DataFrame, arms: tuple[str, ...], seeds: int) -> bool:
    sizes = table[table.arm.isin(arms)].groupby(["arm", "seed"]).lang.agg(["size", "nunique"])
    full = (sizes == len(CODES)).all(axis=1).groupby("arm").sum()
    return all(full.get(arm, 0) == seeds for arm in arms) and len(sizes) == seeds * len(arms)


def _range(values: pd.Series) -> float:
    return float(values.max() - values.min())


def decide_act_order(table: pd.DataFrame, *, seeds: int = 3) -> dict:
    """Run A. CONFIRMED: act-order is lower in every language and seed, and lowers the worst
    language by more than the range of *plain* over seeds. PARTIAL: only the second holds, with
    a gain in every seed. Otherwise NOT_CONFIRMED."""
    if not _complete(table, ("plain", "pooled"), seeds):
        return {"verdict": "INCOMPLETE"}
    wide = table.pivot(index=["seed", "lang"], columns="arm", values="increase")
    gain = wide.plain - wide.pooled
    worst = wide.groupby("seed")[["plain", "pooled"]].max()
    worst_gain, spread = worst.plain - worst.pooled, _range(worst.plain)
    everywhere = bool((gain > 0).all())
    worst_ok = bool((worst_gain > 0).all() and worst_gain.mean() > spread)
    verdict = ("CONFIRMED" if everywhere and worst_ok else
               "PARTIAL" if worst_ok else "NOT_CONFIRMED")
    return {"verdict": verdict, "cells_lower": int((gain > 0).sum()), "cells": len(gain),
            "worst_gain": float(worst_gain.mean()), "worst_gain_min": float(worst_gain.min()),
            "plain_worst_range": spread}


def decide_unit(table: pd.DataFrame, weights: pd.DataFrame, *, seeds: int = 3) -> dict:
    """Run B. `weights`: arm, seed, weight = the target's mean calibration weight over layers.

    Changing only the unit must reverse the direction. SUPPORTED needs, for the target language:
    with tokens, weight above the equal share and a lower loss than *energy* in every seed, by
    more on average than the range of *energy*; and with relative error, weight below the equal
    share and a higher loss than *energy* in every seed. MANIPULATION_FAILED: a weight did not
    move as stated, so the loss says nothing. NOT_SUPPORTED: with tokens the mean loss does not
    fall. Otherwise UNRESOLVED.
    """
    arms = ("energy", "minimax", "minimax_tokens")
    share = weights.pivot(index="seed", columns="arm", values="weight")
    if not _complete(table, arms, seeds) or len(share) != seeds or share[
            ["minimax", "minimax_tokens"]].isna().any().any():
        return {"verdict": "INCOMPLETE"}
    loss = table[table.lang == TARGET].pivot(index="seed", columns="arm", values="increase")
    gain, harm = loss.energy - loss.minimax_tokens, loss.minimax - loss.energy
    spread = _range(loss.energy)
    moved = bool((share.minimax_tokens > EQUAL_SHARE).all() and (share.minimax < EQUAL_SHARE).all())
    helps = bool((gain > 0).all() and gain.mean() > spread)
    backfires = bool((harm > 0).all())
    verdict = ("MANIPULATION_FAILED" if not moved else
               "NOT_SUPPORTED" if gain.mean() <= 0 else
               "SUPPORTED" if helps and backfires else "UNRESOLVED")
    return {"verdict": verdict, "weights_moved": moved, "tokens_help": helps,
            "relative_backfires": backfires, "gain_tokens": float(gain.mean()),
            "gain_tokens_min": float(gain.min()), "harm_relative": float(harm.mean()),
            "harm_relative_min": float(harm.min()), "energy_range": spread,
            "weight_tokens": float(share.minimax_tokens.mean()),
            "weight_relative": float(share.minimax.mean())}
