"""Verdicts and tables of run C (CPU, under a minute).

    env -u HF_TOKEN python scripts/second_model_report.py {qwen3,phi4} [--fetch]

Rules: docs/paper2/decisions/2026-12-26-second-model.md, in whopays.parityquant.second_model.
Prints how many runs are missing, and no score, until a model's job list is finished. Writes
docs/paper2/figures/second_model_<name>.csv and .json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.grids import SECOND_MODELS
from whopays.io.results import is_done, load_runs
from whopays.languages import CODES
from whopays.parityquant import mechanism as me
from whopays.parityquant import second_model as sm
from whopays.parityquant.controllability import _held_out

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "paper2" / "figures"


def layer_table(jobs) -> pd.DataFrame:
    """arm, seed, lang: mean relative error and calibration weight over layers."""
    records, seen = [], set()
    for job in jobs:
        path = RESULTS / job.run_id / "layer_error.json"
        if job.calib_mix == "pooled" or job.model_key() in seen or not path.exists():
            continue
        seen.add(job.model_key())
        layers = json.loads(path.read_text())["layer_languages"].values()
        records += [{"arm": job.calib_mix, "seed": job.seed, "lang": lang,
                     "error": sum(x["error"][lang] for x in layers) / len(layers),
                     "weight": sum(x["weight"][lang] for x in layers) / len(layers)}
                    for lang in CODES]
    return pd.DataFrame(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("name", choices=[*SECOND_MODELS])
    parser.add_argument("--fetch", action="store_true", help="pull missing runs from the hub")
    args = parser.parse_args()
    jobs = load_jobs(ROOT / "configs" / f"second_model_{args.name}.yaml")
    wanted = [j.run_id for j in jobs if not (RESULTS / j.run_id / "DONE").exists()]
    if args.fetch and wanted:
        from huggingface_hub import get_token

        from whopays.io.hub_sync import pull_runs

        if not pull_runs(RESULTS, wanted, token=get_token()):
            raise SystemExit("nothing was fetched: no Hugging Face login; run `hf auth login`")
    missing = [j.run_id for j in jobs if not is_done(RESULTS / j.run_id)]
    if missing:
        print(f"INCOMPLETE: {len(missing)} of {len(jobs)} runs missing. No score was read.")
        return 1
    rows = load_runs(RESULTS, jobs)
    stacks = rows[["code_version", "torch", "transformers", "gpu"]].drop_duplicates()
    if len(stacks) != 1:
        raise SystemExit(f"runs come from different stacks:\n{stacks.to_string()}")
    print(stacks.to_string(index=False))
    held = _held_out(rows[rows.weight == "fp16"])
    size = held.groupby("lang")[["n_tokens", "nll_sum"]].mean().set_axis(
        ["tokens", "fp16_nll"], axis=1).reset_index()
    table = me.arm_table(rows).merge(size, on="lang", validate="many_to_one")
    layers = layer_table(jobs)
    result = sm.decide(table, layers)
    table.merge(layers, on=["arm", "seed", "lang"], how="left").to_csv(
        FIGURES / f"second_model_{args.name}.csv", index=False)
    (FIGURES / f"second_model_{args.name}.json").write_text(
        json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps(result, indent=1, default=float))
    print(size.set_index("lang").loc[list(CODES)].round(2).T.to_string())
    table["per_token"] = table.increase / table.tokens
    for t, column in ((table, "increase"), (table, "per_token"), (layers, "error"),
                      (layers, "weight")):
        print(column, t.pivot_table(index="arm", columns="lang", values=column)[
            list(CODES)].round(4).to_string(), sep="\n")
    print(table.groupby(["arm", "seed"]).increase.agg(["max", "mean"]).round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
