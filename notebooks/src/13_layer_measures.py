# whopays: cpu
# %% [markdown]
# # 13 · Which per-layer error follows the final loss? (exploratory, CPU only)
#
# Scores the exact W3 models of the v2 pilot (*energy* and *minimax*, seeds 0–2) with
# gradient-based layer measures on their own calibration windows, in the full-precision model.
# Rule and measures: docs/paper2/decisions/2026-12-25-layer-measure-check.md. No GPU needed.

# %%
import time

from whopays.parityquant.layer_measures import score_pilot

table = score_pilot("Heavy-Dervish1205/whopays-pq2-pilot-weights", "/kaggle/working/layer_measures",
                    rounds=4, window=1024, deadline=time.monotonic() + 10 * 3600)
print(table.groupby(["calib_mix", "seed"]).agg(windows=("window", "nunique"),
                                               layers=("layer", "nunique"), rows=("B1", "size")))
print(table.groupby(["calib_mix", "seed", "lang"])[["A0", "B1", "B2", "B3"]].sum().to_string())
