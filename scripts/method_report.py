"""Verdict and tables of H5 (CPU, about a minute).

    env -u HF_TOKEN python scripts/method_report.py [--fetch]

Rule: PREREGISTRATION.md, tenth amendment, in whopays.parityquant.method_test. Until every run of
configs/method_test.yaml is finished this prints how many are missing and nothing else: the
amendment allows no interim look. Then it checks the stack and the FP16 reference before any
quantized score is read, prints the verdict, and writes
docs/paper2/figures/method_test_{loss,accuracy,weights}.csv and method_test.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from whopays.config import load_jobs
from whopays.grids import replication_grid
from whopays.io.results import is_done, load_runs
from whopays.languages import CODES
from whopays.parityquant import method_test as mt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "paper2" / "figures"


def one_stack(rows: pd.DataFrame) -> dict:
    """The commit and stack all rows share; the amendment allows only one."""
    stacks = rows[["code_version", "torch", "transformers", "gpu"]].drop_duplicates()
    if len(stacks) != 1:
        raise SystemExit(f"runs come from different stacks:\n{stacks.to_string()}")
    return stacks.iloc[0].to_dict()


def reference_check(dev: pd.DataFrame, devtest: pd.DataFrame) -> pd.DataFrame:
    """FP16 loss per token and tokens per sentence, dev beside devtest."""
    def side(rows, name):
        g = rows.groupby("lang")[["nll_sum", "n_tokens"]].sum()
        return pd.DataFrame({f"nll_per_token_{name}": g.nll_sum / g.n_tokens,
                             f"tokens_{name}": g.n_tokens / rows.groupby("lang").size()})
    return side(dev, "dev").join(side(devtest, "devtest")).reindex(list(CODES))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fetch", action="store_true", help="pull missing runs from the hub")
    args = parser.parse_args()
    jobs = load_jobs(ROOT / "configs" / "method_test.yaml")
    if args.fetch:
        from huggingface_hub import get_token

        from whopays.io.hub_sync import pull_runs

        wanted = [j.run_id for j in jobs if not (RESULTS / j.run_id / "DONE").exists()]
        if wanted and not pull_runs(RESULTS, wanted, token=get_token()):
            raise SystemExit("nothing was fetched: no Hugging Face login; run `hf auth login`")
    missing = [j.run_id for j in jobs if not is_done(RESULTS / j.run_id)]
    if missing:
        print(f"INCOMPLETE: {len(missing)} of {len(jobs)} runs missing. No score was read.")
        return 1

    old = [c for c in load_jobs(replication_grid())
           if c.weight == "fp16" and c.task == "flores_nll"]
    fp16 = load_runs(RESULTS, [j for j in jobs if j.weight == "fp16"])
    print("FP16 reference, dev beside devtest:")
    print(reference_check(fp16, load_runs(RESULTS, old)).round(3).to_string())

    rows = load_runs(RESULTS, jobs)
    print("stack:", one_stack(rows))
    sentences = mt.sentence_losses(rows)
    loss, accuracy = mt.loss_table(sentences), mt.accuracy_table(rows)
    result = {**mt.decide(loss, accuracy), "resampled": mt.resampled_intervals(sentences)}
    models = {(j.calib_mix, j.seed): RESULTS / j.run_id / "layer_error.json" for j in jobs
              if j.calib_mix != "pooled"}
    weights = pd.DataFrame([
        {"arm": arm, "seed": seed, "lang": lang, "weight": v.mean(), "layer_sd": v.std(ddof=0)}
        for (arm, seed), path in models.items()
        for lang, v in pd.DataFrame([
            x["weight"] for x in json.loads(path.read_text())["layer_languages"].values()
        ]).items()])

    FIGURES.mkdir(parents=True, exist_ok=True)
    loss.to_csv(FIGURES / "method_test_loss.csv", index=False)
    accuracy.to_csv(FIGURES / "method_test_accuracy.csv", index=False)
    weights.to_csv(FIGURES / "method_test_weights.csv", index=False)
    (FIGURES / "method_test.json").write_text(json.dumps(result, indent=1, default=float) + "\n")

    print("H5:", json.dumps(result, indent=1, default=float))
    groups = loss.groupby(["arm", "seed"]).increase
    summary = groups.agg(worst="max", mean="mean")
    summary["worst_lang"] = loss.loc[groups.idxmax()].set_index(["arm", "seed"]).lang
    print(summary.round(2).to_string())
    for table, column in ((loss, "increase"), (loss, "per_token"), (loss, "per_char"),
                          (accuracy, "accuracy"), (accuracy, "raw"),
                          (weights, "weight"), (weights, "layer_sd")):
        print(column, table.pivot_table(index="arm", columns="lang", values=column)[
            list(CODES)].round(4).to_string(), sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
