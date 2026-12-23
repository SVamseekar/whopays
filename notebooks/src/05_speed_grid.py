# %% [markdown]
# # 05 · Speed grid (FR-5)
#
# First 30 MGSM items per language, draft off and on, batch size 1. It runs only once
# `COMPRESSED_BLOCK_VERIFIED` is set from a logged notebook 09 PASS; before that, compressed cells
# would time the sequential correctness control instead of block verification.
#
# **Needs a K1 pass.** **Send back:** the tables.

# %%
import pandas as pd

import whopays
from whopays.config import load_jobs
from whopays.decoding.speculative import COMPRESSED_BLOCK_VERIFIED
from whopays.env import results_root
from whopays.gates import require_k1
from whopays.grids import K1_MODEL, speed_grid, speed_subset
from whopays.parallel import run_parallel

require_k1(results_root())
if not COMPRESSED_BLOCK_VERIFIED:
    raise SystemExit("Run notebook 09 first; set COMPRESSED_BLOCK_VERIFIED from its logged PASS.")

# %%
JOBS = load_jobs(speed_grid() + speed_subset())
run_parallel(JOBS, check=False)  # one worker per T4
results = whopays.run(JOBS)
status = pd.DataFrame([r.__dict__ for r in results])
print(status.groupby("status").size())

# %%
from whopays.io.results import load_runs

rows = load_runs(results_root(), JOBS)
summary = rows.groupby(["model", "weight", "kv", "spec", "lang"], as_index=False).agg(
    items=("item_id", "size"), wall_s=("wall_time_s", "sum"), output=("output_tokens", "sum"))
summary["tokens_per_s"] = summary.output / summary.wall_s
print(summary.round(2).to_string(index=False))
