# %% [markdown]
# # 05 · Speed grid (FR-5)
#
# First 30 MGSM items per language, batch size 1, 264 runs. Draft off for all three cache policies;
# draft on for the full cache and eviction only. The speculative 4-bit-cache cells are left out,
# because their exactness check is unresolved (ninth amendment). FP16 speculative output is not
# identical to plain output on every prompt, so report the agreement rate beside the speed.
#
# One worker (RUN_LOG 28), so the grid takes three Kaggle sessions: set `SESSION` to 0, 1 or 2.
# Each session is resumable.
#
# **Needs a K1 pass.** **Send back:** the tables.

# %%
import pandas as pd

import whopays
from whopays.env import results_root
from whopays.gates import require_k1
from whopays.grids import speed_session
from whopays.parallel import run_parallel

require_k1(results_root())

# %%
SESSION = 0
JOBS = speed_session(SESSION)
run_parallel(JOBS, gpus=1, check=False)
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
