"""Command line: `python -m whopays.cli {run,hash,smoke,grid,plan,parityquant} ...`."""

from __future__ import annotations

import argparse
import logging
import sys

from whopays.config import load_jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whopays")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run a job-list YAML")
    p_run.add_argument("jobs")
    p_run.add_argument("--root", default=None, help="results root (default: platform default)")
    p_run.add_argument("--no-sync", action="store_true", help="do not pull/push the HF dataset")
    p_run.add_argument("--no-push", action="store_true",
                       help="pull from the HF dataset but leave uploads to the caller")

    p_hash = sub.add_parser("hash", help="print run IDs for a job-list YAML")
    p_hash.add_argument("jobs")

    p_smoke = sub.add_parser("smoke", help="end-to-end check: small model, few Belebele items")
    p_smoke.add_argument("--device", default=None, help="cuda / mps / cpu (default: best)")
    p_smoke.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p_smoke.add_argument("--n", type=int, default=20, help="items per language")
    p_smoke.add_argument("--langs", nargs="+", default=["en", "te"])

    p_check = sub.add_parser("gptq-check", help="compare GPTQ weights with the logged run")
    p_check.add_argument("--model", required=True)
    p_check.add_argument("--weight", default="w3_gptq")
    p_check.add_argument("--calib", default="multi")
    p_check.add_argument("--seed", type=int, default=0)
    p_check.add_argument("--score-langs", nargs="*", default=[],
                         help="also compare batched Belebele scoring with the logged runs")

    p_margins = sub.add_parser("exactness-margins",
                               help="log top-two logit gaps, speculative against plain greedy")
    p_margins.add_argument("--model", required=True)
    p_margins.add_argument("--dtype", choices=["fp16", "fp32", "fp64"], required=True)
    p_margins.add_argument("--policies", nargs="+", default=["full", "quant4", "evict"])
    p_margins.add_argument("--langs", nargs="+", default=None, help="default: all 11")
    p_margins.add_argument("--tag", default="", help="separate results folder")

    p_timing = sub.add_parser("worker-timing",
                              help="one process of the one-worker against two-worker test")
    p_timing.add_argument("--model", required=True)
    p_timing.add_argument("--phase", required=True)
    p_timing.add_argument("--gpu", type=int, required=True, help="label only; pin it outside")
    p_timing.add_argument("--out", required=True)
    p_timing.add_argument("--per-language", type=int, default=5)
    p_timing.add_argument("--delay", type=float, default=0.0)

    p_grid = sub.add_parser("grid", help="write job lists for the experiment grids")
    p_grid.add_argument("--out", default="configs")

    p_plan = sub.add_parser("plan", help="GPU-hours and slices from measured FP16 baselines")
    p_plan.add_argument("--root", default="results")
    p_plan.add_argument("--out", default="configs")
    p_plan.add_argument("--load-minutes", type=float, default=0.0,
                        help="measured time to quantize one GPTQ model; 0 until notebook 02")

    p_parity = sub.add_parser("parityquant", help="solve bit maps from a stored profile")
    p_parity.add_argument("--model", required=True)
    p_parity.add_argument("--root", default="results")
    p_parity.add_argument("--out", default="configs")

    p_table = sub.add_parser("langtable", help="all-language markdown table from a long CSV")
    p_table.add_argument("csv")
    p_table.add_argument("--value", required=True)
    p_table.add_argument("--by", nargs="*", default=[], help="columns that become table columns")
    p_table.add_argument("--where", nargs="*", default=[], help="filters as column=value")
    p_table.add_argument("--interval", nargs=2, metavar=("LOW", "HIGH"))
    p_table.add_argument("--digits", type=int, default=2)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.cmd == "hash":
        for cfg in load_jobs(args.jobs):
            print(cfg.run_id, cfg.task, cfg.lang, cfg.model, cfg.weight, cfg.kv)
        return 0

    if args.cmd == "langtable":
        import pandas as pd

        from whopays.report.langtable import language_table

        frame = pd.read_csv(args.csv, keep_default_na=False, na_values=[""])
        for clause in args.where:
            column, value = clause.split("=", 1)
            frame = frame[frame[column].astype(str) == value]
        print(language_table(frame, args.value, args.by, digits=args.digits,
                             interval=tuple(args.interval) if args.interval else None))
        return 0

    if args.cmd == "grid":
        return write_grids(args.out)

    if args.cmd == "plan":
        return plan(args.root, args.out, args.load_minutes)

    if args.cmd == "parityquant":
        return solve_parity(args.model, args.root, args.out)

    if args.cmd == "gptq-check":
        from whopays.gpu_checks import gptq_check

        return gptq_check(args.model, args.weight, args.calib, args.seed,
                          score_langs=args.score_langs)

    if args.cmd == "exactness-margins":
        from whopays.decoding.exactness import margin_summary, run_margins

        chosen = {"languages": args.langs} if args.langs else {}
        rows = run_margins(args.model, args.dtype, policies=args.policies, tag=args.tag, **chosen)
        print(margin_summary(rows).to_string(index=False))
        return 0

    if args.cmd == "worker-timing":
        from whopays.decoding.worker_timing import quantize_forever, run_phase

        if args.phase == "quantizer":
            quantize_forever(args.model, args.out)
        else:
            run_phase(args.model, args.phase, args.gpu, args.out,
                      per_language=args.per_language, delay=args.delay)
        return 0

    if args.cmd == "smoke":
        return smoke(args.model, args.langs, args.n, args.device)

    from whopays.run import run

    results = run(args.jobs, root=args.root, sync=not args.no_sync, push=not args.no_push)
    return int(any(r.status == "failed" for r in results))


def write_grids(out: str) -> int:
    from pathlib import Path

    from whopays import grids

    specs = {"replication": grids.replication_grid(), "audit": grids.audit_grid(),
             "speed": grids.speed_grid() + grids.speed_subset(),
             "exploratory_evict_share": grids.exploratory_evict_share_grid(),
             "pq2_controllability": grids.pq2_controllability_grid()}
    for name, jobs in specs.items():
        jobs = load_jobs(jobs)
        path = grids.write_jobs(jobs, Path(out) / f"{name}.yaml")
        print(f"{path}: {len(jobs)} runs")
    return 0


def plan(root: str, out: str, load_minutes: float) -> int:
    """Print the M0 re-plan table and write audit slices from logged 1.5B baselines."""
    from whopays import grids
    from whopays.io.results import load_runs

    rows = load_runs(root, load_jobs(grids.m0_fp16([grids.K1_MODEL])))
    if rows.empty:
        raise SystemExit(f"no baselines under {root}; pull the results dataset first")
    # Planning assumption until 3B baselines exist: the PRD's 2x from 1.5B to 3B.
    assume = {grids.QWEN["3B"]: (grids.K1_MODEL, 2.0)}
    load = {w: load_minutes * 60 for w in ("w4_gptq", "w3_gptq")}
    jobs = load_jobs(grids.audit_grid())
    costs = grids.project_costs(jobs, grids.measured_rates(rows), assume=assume,
                                load_seconds=load)
    print(grids.compute_plan(jobs, costs).round(1).to_string(index=False))
    paths = grids.write_slices(jobs, costs, out, "audit")
    print(f"wrote {len(paths)} slices to {out}")
    return 0


def solve_parity(model: str, root: str, out: str) -> int:
    """Write ParityQuant job lists from a stored profile; refuses a K2 failure."""
    from whopays.gates import require_k2
    from whopays.parityquant.plan import build_plan, write_plan
    from whopays.parityquant.probe import PROBE_LIMIT, load_profile, sentence_scale

    rows = load_profile(root, model, limit=PROBE_LIMIT)
    require_k2(rows)
    plan = build_plan(rows, model, tokens_per_sentence=sentence_scale(model, PROBE_LIMIT))
    for path in write_plan(plan, out, model.split("-")[-2]):
        print("wrote", path)
    return 0


def smoke(model: str, langs: list[str], n: int, device: str | None) -> int:
    """Run Belebele end to end into a fresh temporary folder. Never a reportable number."""
    import tempfile
    import time
    from functools import partial

    import pandas as pd

    from whopays.models.loader import load
    from whopays.run import run

    root = tempfile.mkdtemp(prefix="whopays-smoke-")
    jobs = [{"model": model, "task": "belebele", "lang": lang, "limit": n, "tag": "smoke"}
            for lang in langs]
    start = time.monotonic()
    results = run(jobs, root=root, loader=partial(load, device=device), sync=False)
    for r in results:
        if r.status == "done":
            df = pd.read_parquet(f"{root}/{r.run_id}/items.parquet")
            print(f"{r.lang}: acc={df.correct.mean():.2f} (n={len(df)}, smoke only) "
                  f"median_input_tokens={int(df.input_tokens.median())} "
                  f"device={df.gpu.iloc[0]}")
    print(f"total {time.monotonic() - start:.0f}s, results in {root}")
    return int(any(r.status != "done" for r in results))


if __name__ == "__main__":
    sys.exit(main())
