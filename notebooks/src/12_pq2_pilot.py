# %% [markdown]
# # 12 · ParityQuant v2 pilot (exploratory)
#
# Act-order GPTQ on Qwen2.5-1.5B with three ways to combine the multilingual calibration
# windows: one pooled Hessian (strong baseline), per-language Hessians at equal output energy,
# and layer-local minimax. W3 with seeds 0–2, W4 with seed 0 (11 quantized models, 242 runs).
# Rule and limits: DECISIONS 2026-12-24. The pilot decides whether the method is preregistered.
#
# Run on Kaggle (Save & Run All, T4 x2). Resumable. **Send back:** the printed tables.

# %%
import json

import whopays
from whopays.config import load_jobs
from whopays.env import results_root, source_root
from whopays.grids import replication_grid
from whopays.io.hub_sync import pull_runs
from whopays.io.results import load_runs
from whopays.parallel import run_parallel
from whopays.parityquant import pilot

JOBS = load_jobs(source_root() / "configs" / "pq2_pilot.yaml")
run_parallel(JOBS, check=False)  # one worker per T4
whopays.run(JOBS, stop_on_error=True)

# %%
FP16 = [c for c in load_jobs(replication_grid()) if c.weight == "fp16"]
pull_runs(results_root(), [c.run_id for c in FP16])
rows = load_runs(results_root(), JOBS + FP16)
table = pilot.increases(rows)
print(table.pivot_table(index=pilot.ARM, columns="lang", values="increase").round(1).to_string())
print(pilot.summary(table).round(2).to_string(index=False))
print(json.dumps(pilot.decide(table), indent=1))
print(pilot.accuracy(rows).pivot_table(index=pilot.ARM, columns="lang", values="calibrated")
      .round(1).to_string())
for cfg in {c.model_key(): c for c in JOBS}.values():
    info = json.loads((results_root() / cfg.run_id / "layer_error.json").read_text())
    print(cfg.weight, cfg.calib_mix, cfg.seed, info["gptq_timing_s"], info.get("solves"))
