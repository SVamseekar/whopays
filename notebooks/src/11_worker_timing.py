# %% [markdown]
# # 11 · One worker or two for the speed grid
#
# Times the same cells with one T4 busy, with both T4s timing, and with the other T4 running
# GPTQ, then prices the cache-size accounting. The rule was fixed before the run
# (`docs/DECISIONS.md`, 2026-12-23). These times choose a protocol and enter no results table.
#
# Run on Kaggle (Save & Run All, T4 x2). **Send back:** the tables and the decision.

# %%
from whopays.decoding.worker_timing import accounting_cost, compare, decide, run_test
from whopays.grids import K1_MODEL

rows = run_test(K1_MODEL)

# %%
print(rows[rows.role == "warmup"][["phase", "gpu", "wall_time_s"]].to_string(index=False))
print(accounting_cost(rows).round(4).to_string(index=False))
print(compare(rows).round(4).to_string(index=False))
print("workers per session:", *decide(rows))
