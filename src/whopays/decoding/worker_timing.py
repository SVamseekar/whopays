"""Does a second busy GPU change what the speed grid measures? (DECISIONS 2026-12-23)

The same timed MGSM cells run with one GPU busy, then with both GPUs timing, then with the
other GPU quantizing, on one Kaggle T4 x2 machine. Every phase is a fresh process, as in the
grid. `decide` applies the rule fixed before the run. The accounting phase repeats cells with
the cache-size accounting switched off, to price it.

These rows choose a protocol. They are never pooled with the speed grid.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import pandas as pd

from whopays.config import RunConfig
from whopays.tasks.mgsm import build_prompt, generate_batch

LIMIT = 0.05  # largest relative change of any cell's wall time that allows two workers
ACCOUNTING_LIMIT = 0.01  # above this share of wall time, accounting leaves the timed section
CELLS = (("full", False), ("full", True), ("quant4", False), ("evict", False), ("evict", True))
LANGS = ("en", "te", "th")
KEYS = ["kv", "spec", "lang"]
# (phase, GPUs that time cells, GPU that quantizes). The order is mirrored so that a steady
# drift of the machine cancels in the mean of the two alone phases of each GPU.
PHASES = (("alone_a", (0,), None), ("alone_a", (1,), None), ("both", (0, 1), None),
          ("quantizing", (0,), 1), ("alone_b", (1,), None), ("alone_b", (0,), None),
          ("accounting", (0,), None))
QUANT_HEAD_START_S = 120  # lets the neighbour finish loading and start GPTQ


def _generate(bundle, cfg: RunConfig, question: str) -> dict:
    out = generate_batch(bundle, cfg, [build_prompt(cfg.lang, question)])[0]
    return {"started": time.time(), **{k: out[k] for k in (
        "wall_time_s", "output_tokens", "target_forwards", "cache_storage_bytes")}}


def time_cells(bundle, model: str, items: dict[str, list[dict]], *, accounting: bool = False,
               cells: Sequence[tuple[str, bool]] = CELLS) -> pd.DataFrame:
    """Time every cell x language x item through the grid's own generation path.

    Two untimed-in-the-grid warm-up generations come first and are logged as such. With
    `accounting`, each item runs with and without cache accounting, in alternating order.
    """
    rows = []

    def record(role, cfg, item, with_accounting=True):
        if with_accounting:
            out = _generate(bundle, cfg, item["question"])
        else:
            with mock.patch("whopays.decoding.speculative.cache_bytes", return_value=0):
                out = _generate(bundle, cfg, item["question"])
        rows.append({"role": role, "kv": cfg.kv, "spec": cfg.spec, "lang": cfg.lang,
                     "item_id": item["item_id"], "accounting": with_accounting, **out})

    for kv, spec in cells:
        for lang, group in items.items():
            cfg = RunConfig(model=model, task="mgsm", lang=lang, kv=kv, spec=spec,
                            batch_size=1, timing=True)
            if not rows:
                for _ in range(2):
                    record("warmup", cfg, group[0])
            for i, item in enumerate(group):
                if accounting:
                    for flag in ((True, False) if i % 2 == 0 else (False, True)):
                        record("accounting", cfg, item, flag)
                else:
                    record("cell", cfg, item)
        print(f"timed {kv} spec={spec}", flush=True)
    return pd.DataFrame(rows)


def compare(rows: pd.DataFrame) -> pd.DataFrame:
    """Wall-time ratios per GPU x cell x language: repeat, both, quantizing, and GPU 1 / GPU 0."""
    cells = rows[rows.role == "cell"]
    work = cells.groupby([*KEYS, "item_id"])[["output_tokens", "target_forwards"]].nunique()
    if (work > 1).any().any():
        raise ValueError("phases generated different outputs, so their times are not comparable")
    if cells.groupby(["phase", "gpu"]).size().nunique() != 1:
        raise ValueError("a phase is incomplete")
    wall = cells.pivot_table(index=["gpu", *KEYS], columns="phase", values="wall_time_s",
                             aggfunc="sum")
    alone = (wall.alone_a + wall.alone_b) / 2
    out = pd.DataFrame({"alone_s": alone, "repeat": wall.alone_b / wall.alone_a,
                        "both": wall.both / alone, "quantizing": wall.quantizing / alone})
    out["gpu1_vs_gpu0"] = (alone.loc[1] / alone.loc[0]).reindex(out.index.droplevel("gpu")).values
    return out.reset_index()


def decide(rows: pd.DataFrame) -> tuple[int, str]:
    """Workers per session for the speed grid, by the rule fixed before the run.

    Two workers only if no ratio in `compare` leaves 1 +/- LIMIT. A noisy repeat cannot show
    that two workers are safe, so it also means one.
    """
    table = compare(rows)
    worst = {}
    for name in ("repeat", "both", "quantizing", "gpu1_vs_gpu0"):
        values = table[table.gpu == 0][name] if name == "quantizing" else table[name]
        if values.isna().any():
            raise ValueError(f"{name} was not measured in every cell")
        worst[name] = float((values - 1).abs().max())
    failed = [name for name, value in worst.items() if value > LIMIT]
    detail = ", ".join(f"{k} {100 * v:.1f}%" for k, v in worst.items())
    return (1 if failed else 2), f"largest change: {detail}; over the limit: {failed or 'none'}"


def accounting_cost(rows: pd.DataFrame) -> pd.DataFrame:
    """Share of wall time and ms per target call spent on cache-size accounting, per cell."""
    part = rows[rows.role == "accounting"]
    total = part.groupby(["kv", "spec", "accounting"])[["wall_time_s", "target_forwards"]].sum()
    on, off = total.xs(True, level="accounting"), total.xs(False, level="accounting")
    if (on.target_forwards != off.target_forwards).any():
        raise ValueError("accounting changed the number of target calls")
    extra = on.wall_time_s - off.wall_time_s
    out = pd.DataFrame({"share": extra / on.wall_time_s,
                        "ms_per_call": 1000 * extra / on.target_forwards})
    out["move_out"] = out.share > ACCOUNTING_LIMIT
    return out.reset_index()


def run_phase(model: str, phase: str, gpu: int, out: str | Path, *, per_language: int,
              delay: float = 0.0, langs: Sequence[str] = LANGS, loader=None, items=None) -> None:
    """One process: load the model and its draft, time the cells, write one Parquet file."""
    from whopays.datasets import mgsm
    from whopays.env import env_info
    from whopays.models.loader import load

    bundle = (loader or load)(RunConfig(model=model, task="mgsm", lang="en", spec=True))
    items = items or {lang: mgsm(lang)[:per_language] for lang in langs}
    time.sleep(delay)
    info = env_info()
    frame = time_cells(bundle, model, items, accounting=phase == "accounting")
    frame.assign(phase=phase, gpu=gpu, **{k: info[k] for k in (
        "torch", "transformers", "code_version")}).to_parquet(Path(out) / f"{phase}_{gpu}.parquet")


def quantize_forever(model: str, out: str | Path) -> None:
    """The busy neighbour: W3 GPTQ with a new calibration seed each time, until terminated.

    Logs each start and end, so the overlap with the timed cells can be checked.
    """
    from whopays.models.loader import load

    for seed in range(100, 200):
        start = time.time()
        load(RunConfig(model=model, task="mgsm", lang="en", weight="w3_gptq", calib="multi",
                       seed=seed))
        with (Path(out) / "quantizer.jsonl").open("a") as f:
            f.write(json.dumps({"seed": seed, "started": start, "ended": time.time()}) + "\n")


def run_test(model: str, *, per_language: int = 5, accounting_items: int = 2, root=None,
             sync: bool = True) -> pd.DataFrame:
    """Run every phase on a two-GPU machine; store and return all rows.

    There is no resume: the comparison holds only within one session on one machine.
    """
    from whopays.env import results_root
    from whopays.io import hub_sync

    root = Path(root) if root is not None else results_root()
    folder = root / f"worker-timing-{model.split('/')[-1]}"
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.glob("*.parquet")):
        raise RuntimeError(f"{folder} already holds a test; phases of two sessions cannot mix")

    def spawn(gpu, *args):
        return subprocess.Popen(
            [sys.executable, "-m", "whopays.cli", "worker-timing", "--model", model,
             "--gpu", str(gpu), "--out", str(folder), *map(str, args)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"})

    for phase, gpus, quantizer in PHASES:
        start = time.monotonic()
        neighbour = None if quantizer is None else spawn(quantizer, "--phase", "quantizer")
        n = accounting_items if phase == "accounting" else per_language
        delay = 0 if neighbour is None else QUANT_HEAD_START_S
        try:
            workers = [spawn(g, "--phase", phase, "--per-language", n, "--delay", delay)
                       for g in gpus]
            codes = [w.wait() for w in workers]
            if neighbour is not None and neighbour.poll() is not None:
                raise RuntimeError("the quantizing neighbour stopped before the timed cells did")
        finally:
            if neighbour is not None:
                neighbour.terminate()
                neighbour.wait()
        if any(codes):
            raise RuntimeError(f"phase {phase} on GPUs {gpus} exited with {codes}")
        print(f"phase {phase} GPUs {gpus}: {time.monotonic() - start:.0f} s", flush=True)
        if sync:
            hub_sync.push_run(folder)
    return pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("*.parquet"))],
                     ignore_index=True)
