# %% [markdown]
# # 10 · Why the exactness gate failed: logit gaps in FP16 and FP32
#
# Notebook 09 found 279 of 330 speculative outputs identical to plain greedy. This run repeats
# the same prompts and logs the top-two logit gap at every position up to each first divergence,
# in FP16 (GPU 0) and FP32 (GPU 1). A logic error would also move the FP32 gaps; rounding would
# not. The decision rule was fixed before the run (`docs/DECISIONS.md`, 2026-12-23).
# This is a diagnosis. It does not replace the notebook 09 verdict.
#
# Run on Kaggle (Save & Run All, T4 x2). **Send back:** the summary and the cause per policy.

# %%
import os
import subprocess
import sys

import pandas as pd

from whopays.decoding.exactness import diagnose, margin_summary, run_margins
from whopays.env import results_root
from whopays.gates import require_k1
from whopays.grids import K1_MODEL

require_k1(results_root())
workers = [subprocess.Popen(
    [sys.executable, "-m", "whopays.cli", "exactness-margins", "--model", K1_MODEL,
     "--dtype", dtype], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
    for gpu, dtype in enumerate(["fp16", "fp32"])]
codes = [w.wait() for w in workers]
if any(codes):
    raise SystemExit(f"worker exit codes {codes}; finished policies are stored, so rerun")

# %%
rows = pd.concat([run_margins(K1_MODEL, d) for d in ("fp16", "fp32")], ignore_index=True)
print(margin_summary(rows).round(5).to_string(index=False))
print(rows[rows.diverged].drop(columns=["code_version", "diverged"]).round(5).to_string(index=False))
print("cause per policy:", diagnose(rows))
