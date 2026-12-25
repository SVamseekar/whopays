"""Do per-layer error measures rank languages as the final loss does? (CPU, under a minute)

    python scripts/pq2_layer_measures.py

Logged measures of docs/paper2/decisions/2026-12-25-layer-measure-check.md, which fixes the
rule. Writes docs/paper2/figures/pq2_measures_{values,verdict}.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.grids import replication_grid
from whopays.io.results import load_runs
from whopays.languages import CODES
from whopays.parityquant.controllability import _held_out

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "paper2" / "figures"
PROBE = "probe-6f52db8b4007"
CONTROLS = ("C1_tokens", "C2_fp16_nll")


def verdict(values: pd.DataFrame) -> pd.DataFrame:
    """The rule on a table with calib_mix, seed, lang, increase and one column per measure."""
    names = [c for c in values if c[:1] in "ABC" and c[1:2].isdigit()]
    records = []
    for name in names:
        ranks, first = {}, True
        for key, g in values.groupby(["calib_mix", "seed"]):
            ranks[key] = g[name].corr(g.increase, method="spearman")
            first &= g.loc[g[name].idxmax(), "lang"] == "te"
        response = {}
        for seed, g in values.groupby("seed"):
            wide = g.pivot(index="lang", columns="calib_mix", values=[name, "increase"])
            change = pd.DataFrame({c: wide[c].minimax / wide[c].energy - 1
                                   for c in (name, "increase")})
            constant = change[name].abs().max() < 1e-12
            response[seed] = 0.0 if constant else change.corr(method="spearman").iloc[0, 1]
        records.append({"measure": name, "rank_min": min(ranks.values()),
                        "rank_mean": sum(ranks.values()) / len(ranks), "te_first": bool(first),
                        "response_min": min(response.values()),
                        "response_mean": sum(response.values()) / len(response)})
    table = pd.DataFrame(records)
    control = table[table.measure.isin(CONTROLS)].rank_mean.max()
    table["ranking"] = (table.rank_min >= 0.8) & table.te_first
    table["response"] = table.response_min >= 0.6
    table["more_than_size"] = table.rank_mean >= control
    table["passes"] = table.ranking & table.response & table.more_than_size
    return table


def block_costs() -> pd.DataFrame:
    """K2 probe: per-token NLL cost of each block at 3 bits, block x language (halves averaged)."""
    rows = pd.read_json(RESULTS / PROBE / "profile.jsonl", lines=True)
    rows = rows[rows.bits == 3].assign(lang=rows.lang.str.split("#").str[0])
    return rows.pivot_table(index="layer", columns="lang", values="sensitivity")[list(CODES)]


def main() -> None:
    jobs = [j for j in load_jobs(ROOT / "configs" / "pq2_pilot.yaml")
            if j.weight == "w3_gptq" and j.calib_mix != "pooled" and j.task == "flores_nll"]
    fp16 = [c for c in load_jobs(replication_grid())
            if c.weight == "fp16" and c.task == "flores_nll"]
    base = _held_out(load_runs(RESULTS, fp16)).groupby("lang")[["nll_sum", "n_tokens"]].mean()
    rows = _held_out(load_runs(RESULTS, jobs))
    nll = rows.groupby(["calib_mix", "seed", "lang"]).nll_sum.mean()
    # quantization ran in one run per model; its layer_error.json may sit beside any task's rows
    layer_files = {}
    for j in load_jobs(ROOT / "configs" / "pq2_pilot.yaml"):
        path = RESULTS / j.run_id / "layer_error.json"
        if path.exists():
            layer_files.setdefault((j.weight, j.calib_mix, j.seed), path)
    costs = block_costs()
    tables = []
    for mix, seed in dict.fromkeys((j.calib_mix, j.seed) for j in jobs):
        info = json.loads(layer_files["w3_gptq", mix, seed].read_text())["layer_languages"]
        error = pd.DataFrame({k: v["error"] for k, v in info.items()}).T[list(CODES)]
        block = error.groupby(lambda n: ".".join(n.split(".")[:3])).sum()
        t = pd.DataFrame({"increase": nll[mix, seed] - base.nll_sum}).loc[list(CODES)]
        tokens = base.n_tokens
        t["increase_per_token"] = t.increase / tokens
        t["A0_relative_error"] = error.sum()
        t["A1_error_x_tokens"] = error.sum() * tokens
        t["A2_error_x_fp16_nll"] = error.sum() * base.nll_sum
        t["A3_error_x_block_cost"] = (block * costs.loc[block.index]).sum() * tokens
        t["C1_tokens"], t["C2_fp16_nll"] = tokens, base.nll_sum
        tables.append(t.rename_axis("lang").reset_index().assign(calib_mix=mix, seed=seed))
    values = pd.concat(tables, ignore_index=True)
    values.to_csv(OUT / "pq2_measures_values.csv", index=False)
    result = verdict(values)
    result.to_csv(OUT / "pq2_measures_verdict.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
