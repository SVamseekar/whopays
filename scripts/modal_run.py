"""Run WhoPays work on Modal T4s from the M1.

    python scripts/modal_run.py env                          # smoke test: print the stack
    python scripts/modal_run.py fr3                          # FR-3 check, one T4
    python scripts/modal_run.py batchgate                    # MGSM batch 8 vs 1 per cache
    python scripts/modal_run.py notebook 03_sensitivity_probe
    python scripts/modal_run.py jobs configs/audit.yaml --chunk-minutes 60
    python scripts/modal_run.py --ref <full sha> speed 2      # timed runs, one T4 per weight level

Results stay on the Modal Volume during the grid; `jobs` uploads every finished run in one
hub commit at the end (`--push-each` restores per-run pushes). If the local process dies before
that, re-running the same command skips finished runs and still pushes.

`jobs` fans a job list out over up to 10 T4s in two phases. Phase 1 runs the first chunk of
every quantized model group, which quantizes it once and stores the weights in the Volume's
cache. Phase 2 runs every other chunk, loading those weights instead of quantizing again.
Outputs are the same as a single-process run: each chunk uses the same code, batch sizes and
(verified by digest) the same quantized weights.

The commit must be on GitHub (the image installs it). Needs `modal token new` and the secret
`whopays-hf` holding HF_TOKEN.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


def _plan(spec: str, chunk_minutes: float) -> tuple[list, list]:
    from whopays.config import load_jobs
    from whopays.parallel import chunk_jobs

    chunks = chunk_jobs(load_jobs(spec), chunk_minutes)
    first, rest, seen = [], [], set()
    for chunk in chunks:
        key = chunk[0].model_key()
        quantized = chunk[0].weight in {"w4_gptq", "w3_gptq", "bitmap"}
        (first if quantized and key not in seen else rest).append(chunk)
        seen.add(key)
    return first, rest


def speed_payload(session: int) -> list[list[dict]]:
    """Jobs of one speed session, one list per weight level, in measurement order."""
    from whopays.grids import speed_session

    levels: dict[str, list[dict]] = {}
    for job in speed_session(session):
        levels.setdefault(job.weight, []).append(job.model_dump(mode="json"))
    return list(levels.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    sub.add_parser("fr3", help="FR-3 check on one T4 (K1 gate, ours, references)")
    sub.add_parser("batchgate", help="MGSM batch 8 vs batch 1 per cache policy, 1.5B, one T4")
    sub.add_parser("margins", help="4-bit cache gap check in FP32 and FP64, 1.5B, two T4s")
    n = sub.add_parser("notebook")
    n.add_argument("name")
    s = sub.add_parser("speed", help="one session of the speed grid, one T4 per weight level")
    s.add_argument("session", type=int)
    j = sub.add_parser("jobs")
    j.add_argument("spec")
    j.add_argument("--chunk-minutes", type=float, default=60.0)
    j.add_argument("--no-sync", action="store_true", help="no hub pulls or pushes at all")
    j.add_argument("--push-each", action="store_true",
                   help="push every run as it finishes (default: one commit at the end)")
    j.add_argument("--dry-run", action="store_true", help="print the plan only")
    parser.add_argument("--ref", help="commit to install (default: HEAD, must be on origin)")
    args = parser.parse_args()

    if args.cmd == "jobs" and args.dry_run:
        first, rest = _plan(args.spec, args.chunk_minutes)
        print(f"phase 1: {len(first)} chunks (quantize once), phase 2: {len(rest)} chunks")
        return 0

    from kaggle_run import _head_on_origin

    if args.cmd == "speed":
        if not args.ref:
            parser.error("speed needs --ref: every session must run the same commit")
        os.environ["WHOPAYS_TORCH"] = "torch==2.16.0"
    os.environ["WHOPAYS_SHA"] = args.ref or _head_on_origin()
    import modal
    import modal_app

    with modal.enable_output(), modal_app.app.run(detach=True):
        # Fail fast: a container that cannot start would otherwise be retried, and billed,
        # until the local process is stopped.
        if args.cmd == "env":
            print(modal_app.environment.spawn().get(timeout=20 * 60))
            return 0
        if args.cmd == "fr3":
            code = ("from whopays import replicate; from whopays.grids import K1_MODEL; "
                    "t, v, o = replicate.fr3_check(K1_MODEL); "
                    "print(t.round(3).to_string(index=False)); print(v); "
                    "print('official (secondary):'); print(o.round(3).to_string(index=False)); "
                    "raise SystemExit(0 if v['FR3'] == 'PASS' else 3)")
            return modal_app.python.spawn(code).get(timeout=6 * 3600)
        if args.cmd == "batchgate":
            code = ("from whopays import gates; from whopays.grids import QWEN; "
                    "t, v = gates.batch_gate(QWEN['1.5B']); "
                    "print(t.to_string(index=False)); print('batch gate:', v); "
                    "raise SystemExit(0 if v == 'PASS' else 3)")
            return modal_app.python.spawn(code).get(timeout=6 * 3600)
        if args.cmd == "margins":
            calls = [modal_app.python.spawn(
                "from whopays.cli import main; from whopays.grids import K1_MODEL; "
                f"raise SystemExit(main(['exactness-margins', '--model', K1_MODEL, "
                f"'--dtype', '{d}', '--policies', 'quant4', "
                "'--langs', 'en', 'th', 'bn', '--tag', 'qcheck']))")
                for d in ("fp32", "fp64")]
            return max(c.get(timeout=6 * 3600) for c in calls)
        if args.cmd == "notebook":
            return modal_app.notebook.spawn(args.name).get(timeout=12 * 3600)
        if args.cmd == "speed":
            payload = speed_payload(args.session)
            calls = [modal_app.timed_jobs.spawn(jobs) for jobs in payload]
            print("calls:", [c.object_id for c in calls], flush=True)
            results = [r for c in calls for r in c.get(timeout=12 * 3600)]
            print(f"{len(results)} runs, failed: {sum(r['status'] == 'failed' for r in results)}")
            ids = [r["run_id"] for r in results if r["status"] != "failed"]
            print(f"pushed {len(modal_app.push_results.spawn(ids).get(timeout=3600))} runs")
            return int(len(ids) < len(results))
        first, rest = _plan(args.spec, args.chunk_minutes)
        failed = 0
        for phase, chunks in (("quantize", first), ("evaluate", rest)):
            print(f"{phase}: {len(chunks)} chunks")
            if not chunks:  # `map` over an empty list never returned (2026-12-25)
                continue
            payload = [[c.model_dump(mode="json") for c in chunk] for chunk in chunks]
            kwargs = {"sync": not args.no_sync, "push": args.push_each}
            for results in modal_app.run_jobs.map(payload, kwargs=kwargs,
                                                  return_exceptions=True):
                if isinstance(results, Exception):
                    failed += 1
                    print(f"chunk failed: {results!r}")
                    continue
                for r in results:
                    print(f"[{r['status']:>7}] {r['run_id']} {r['task']:<10} {r['lang']} "
                          f"{r['seconds']}s" + (f"  {r['error']}" if r.get("error") else ""))
                    failed += r["status"] == "failed"
        print("failed:", failed)
        if not args.no_sync and not args.push_each:
            ids = [c.run_id for chunk in first + rest for c in chunk]
            pushed = modal_app.push_results.spawn(ids).get(timeout=60 * 60)
            print(f"pushed {len(pushed)} finished runs to the results dataset in one commit")
        return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
