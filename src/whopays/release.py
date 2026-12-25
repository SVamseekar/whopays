"""Build the public results dataset of the audit paper from finished run folders.

The working dataset must not be published as it is: its lm-eval logs hold full benchmark items.
This module copies only named runs and named columns, and fails on anything it does not know.
Layout: data/<subset>/<task>/items.parquet with one row per run and item, runs.parquet with one
row per run, calibration/ with the article IDs of every calibration set, and checks/.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

CONFIG = {"batch_size", "bitmap", "budget", "calib", "calib_sha256", "calib_source",
          "code_version", "config_json", "cuda", "draft_model", "gpu", "group_size", "kv",
          "kv_budget", "lang", "limit", "model", "offset", "run_id", "seed", "spec", "spec_k",
          "task", "torch", "transformers", "weight"}
ITEM = {
    "belebele": {"item_id", "context_tokens", "correct", "gold", "gold_logprob", "input_tokens",
                 "kept_context_tokens", "letter_logprobs", "pred", "prefill_reused",
                 "query_tokens", "wall_time_s", "kv_item_budget"},
    "mgsm": {"item_id", "correct", "correct_ascii", "extraction_failed", "gold",
             "hit_max_tokens", "input_tokens", "output_text", "output_tokens", "pred_number",
             "stopped_at_question", "wall_time_s"},
    "flores_nll": {"item_id", "n_bytes", "n_chars", "n_tokens", "nll_per_token", "nll_sum",
                   "wall_time_s"},
}
SPEED = {"accepted_tokens", "batched_scoring", "block_rounds", "cache_storage_bytes",
         "draft_forwards", "draft_prefill_forwards", "effective_batch_size", "proposed_tokens",
         "requested_batch_size", "sequential_rounds", "steps", "stopped_at_eos",
         "stopped_at_stop_string", "target_acceleration_enabled", "target_decode_forwards",
         "target_forward_passes", "target_forwards", "target_prefill_forwards", "timing",
         "verification_mode"}  # columns of the timed MGSM runs
CHECK_FILES = ("exactness-*/*.parquet", "exactness-*/env.json", "exactness-*/table.jsonl",
               "exactness-*/verdict.json", "worker-timing-*/*.parquet",
               "worker-timing-*/quantizer.jsonl")
ITEMS_EXPECTED = {"belebele": 900, "mgsm": 250, "flores_nll": 1012}


def find_run(run_id: str, roots) -> Path:
    for root in roots:
        folder = Path(root) / run_id
        if (folder / "items.parquet").exists() and (folder / "DONE").exists():
            return folder
    raise FileNotFoundError(f"no finished run {run_id}")


def read_run(job, roots) -> tuple[pd.DataFrame, dict]:
    """The rows of one run and its line in runs.parquet; fails on unknown columns."""
    folder = find_run(job.run_id, roots)
    rows = pd.read_parquet(folder / "items.parquet")
    unknown = set(rows.columns) - CONFIG - ITEM[job.task] - SPEED
    if unknown:
        raise ValueError(f"{job.run_id}: columns not cleared for release: {sorted(unknown)}")
    expected = job.limit or ITEMS_EXPECTED[job.task]
    if len(rows) != expected or rows.item_id.duplicated().any():
        raise ValueError(f"{job.run_id}: {len(rows)} rows, expected {expected} distinct items")
    starts = json.loads((folder / "meta.json").read_text())["starts"]
    config = {k: v for k, v in job.model_dump(mode="json").items() if k != "tag"}
    config["bitmap"] = json.dumps(config["bitmap"]) if config.get("bitmap") else None
    line = {"run_id": job.run_id, "items": len(rows), **config,
            **{k: starts[0].get(k) for k in ("platform", "gpu", "torch", "cuda", "transformers",
                                             "python", "code_version", "time_utc")},
            "starts": len(starts), "calibration_file": None}
    calibration = folder / "calibration.json"
    if calibration.exists():
        digest = hashlib.sha256(calibration.read_bytes()).hexdigest()[:12]
        line["calibration_file"] = f"calibration/{digest}.json"
        line["_source"] = calibration
    # Logged values win; fields that older rows did not log come from the run's configuration.
    missing = {k: v for k, v in config.items() if k in CONFIG and k not in rows}
    return rows.assign(**missing), line


def build(subsets: dict[str, list], roots, out: Path) -> pd.DataFrame:
    """Write data/, runs.parquet and calibration/ for {subset: [RunConfig, ...]}."""
    out = Path(out)
    lines, seen = [], set()
    for subset, jobs in subsets.items():
        frames: dict[str, list] = {}
        for job in jobs:
            if job.run_id in seen:
                raise ValueError(f"run {job.run_id} is in two subsets")
            seen.add(job.run_id)
            rows, line = read_run(job, roots)
            frames.setdefault(job.task, []).append(rows)
            lines.append({"subset": subset, **line})
        for task, parts in frames.items():
            folder = out / "data" / subset / task
            folder.mkdir(parents=True, exist_ok=True)
            pd.concat(parts, ignore_index=True).to_parquet(folder / "items.parquet", index=False)
    (out / "calibration").mkdir(parents=True, exist_ok=True)
    for line in lines:
        source = line.pop("_source", None)
        if source:
            shutil.copyfile(source, out / line["calibration_file"])
    runs = pd.DataFrame(lines)
    runs.to_parquet(out / "runs.parquet", index=False)
    return runs


def reader_labels(folder: Path) -> pd.DataFrame:
    """MGSM extraction check: both readers' labels, with the run and item instead of the text."""
    key = pd.read_json(Path(folder) / "KEY_do_not_open.jsonl", lines=True,
                       dtype={"label_id": str, "run_id": str})
    table = key.drop(columns=["output_text"])
    for reader, name in (("ai", "ai_labels.json"), ("author", "owner_labels.json")):
        labels = pd.DataFrame(json.loads((Path(folder) / name).read_text()))
        labels = labels.rename(columns={"id": "label_id", "status": f"{reader}_status",
                                        "value": f"{reader}_value"}).drop(columns="time")
        table = table.merge(labels, on="label_id", how="left", validate="one_to_one")
    return table


def copy_checks(source: Path, out: Path) -> list[Path]:
    """Validity checks of the paper; lm-eval logs are reduced to item IDs and scores."""
    from whopays.crosscheck import read_samples

    source, checks, written = Path(source), Path(out) / "checks", []
    for pattern in CHECK_FILES:
        for path in sorted(source.glob(pattern)):
            target = checks / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            written.append(target)
    for folder in sorted(source.glob("lmeval-*")):
        checks.mkdir(parents=True, exist_ok=True)
        target = checks / f"{folder.name}-scores.parquet"
        read_samples(folder).to_parquet(target, index=False)
        written.append(target)
    return written


def unpack(release: Path, results: Path) -> int:
    """Write results/<run_id>/items.parquet, the layout every analysis script reads."""
    count = 0
    for path in sorted((Path(release) / "data").rglob("items.parquet")):
        for run_id, rows in pd.read_parquet(path).groupby("run_id", sort=False):
            if not re.fullmatch(r"[0-9a-f]{12}", str(run_id)):  # it becomes a folder name
                raise ValueError(f"bad run_id {run_id!r} in {path}")
            folder = Path(results) / run_id
            folder.mkdir(parents=True)  # never write into an existing run
            rows.dropna(axis=1, how="all").to_parquet(folder / "items.parquet", index=False)
            count += 1
    return count


def checksums(out: Path) -> None:
    files = sorted(p for p in Path(out).rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (Path(out) / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files))
