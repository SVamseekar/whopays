"""Speed tables of the audit from the 264 logged speed runs (CPU, seconds).

    python scripts/speed_tables.py                         # writes docs/paper1/figures/speed_*.csv
    python scripts/speed_tables.py --sessions 0 --out DIR  # interim look, outside docs/

The full tables are written only if every planned run is present, complete and measured with
one code version, torch, transformers and GPU model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from whopays.grids import SPEED_SESSIONS, speed_session
from whopays.io.results import load_runs
from whopays.report import speed

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "paper1" / "figures"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    every = list(range(len(SPEED_SESSIONS)))
    parser.add_argument("--sessions", type=int, nargs="+", choices=every, default=every)
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    if set(args.sessions) != set(every) and args.out.resolve().is_relative_to(ROOT / "docs"):
        parser.error("a partial grid must not be written into docs/; pass --out")
    jobs = [job for n in sorted(set(args.sessions)) for job in speed_session(n)]
    rows = load_runs(ROOT / "results", jobs)
    speed.check_runs(rows, jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, build in (("speculative", speed.speculative_table), ("cache", speed.cache_table),
                        ("h1", speed.h1_speed)):
        table = build(rows)
        table.to_csv(args.out / f"speed_{name}.csv", index=False)
        print(f"speed_{name}.csv: {len(table)} rows")


if __name__ == "__main__":
    main()
