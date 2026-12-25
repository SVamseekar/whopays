"""Build, unpack or describe the public dataset of the audit paper (CPU, about a minute).

    python scripts/release_data.py build  OUT               # from results/ and runs/
    python scripts/release_data.py unpack RELEASE RESULTS   # results/<run_id>/items.parquet

`build` needs the working results, the fetched check folders in runs/release_src and the MGSM
labels in runs/annotation. It uploads nothing. After `unpack` into results/, the table scripts
run unchanged.
"""
import argparse
import shutil
from pathlib import Path

from whopays import release
from whopays.config import load_jobs
from whopays.grids import QWEN, speed_session
from whopays.replicate import reference_jobs

ROOT = Path(__file__).resolve().parents[1]


def subsets() -> dict[str, list]:
    audit = load_jobs(ROOT / "configs" / "audit.yaml")
    inside = {j.run_id for j in audit}
    return {
        "audit": audit,
        "speed": [j for n in range(3) for j in speed_session(n)],
        "replication": [j for j in load_jobs(ROOT / "configs" / "replication.yaml")
                        if j.run_id not in inside],
        "gptqmodel_reference": reference_jobs(QWEN["1.5B"]),
        "proportional_eviction": load_jobs(ROOT / "configs" / "exploratory_evict_share.yaml"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("out", type=Path)
    unpack = sub.add_parser("unpack")
    unpack.add_argument("release", type=Path)
    unpack.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.cmd == "unpack":
        print(f"{release.unpack(args.release, args.results)} runs in {args.results}")
        return
    if args.out.exists():
        parser.error(f"{args.out} exists; build into a new folder")
    source = ROOT / "runs" / "release_src"
    runs = release.build(subsets(), [ROOT / "results", source], args.out)
    release.copy_checks(source, args.out)
    labels = release.reader_labels(ROOT / "runs" / "annotation" / "mgsm_v1")
    labels.to_csv(args.out / "checks" / "mgsm_reader_labels.csv", index=False)
    for path in sorted((ROOT / "release" / "audit").iterdir()):
        shutil.copyfile(path, args.out / path.name)
    release.checksums(args.out)
    print(runs.groupby(["subset", "task"])["items"].agg(["size", "sum"]))


if __name__ == "__main__":
    main()
