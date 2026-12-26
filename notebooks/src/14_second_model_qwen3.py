# %% [markdown]
# # 14. Second model for the mechanism paper: Qwen3-1.7B (exploratory, GPU T4 x2)
#
# Do the claims of the mechanism paper hold outside Qwen2.5-1.5B? FP16 and five W3 arms with
# three calibration seeds, 176 FLORES runs. Rules fixed before any run:
# docs/paper2/decisions/2026-12-26-second-model.md.

# %%
import subprocess
import sys

import whopays
from whopays.config import load_jobs
from whopays.env import source_root

JOBS = load_jobs(source_root() / "configs/second_model_qwen3.yaml")
# In its own process, so no model stays on the GPU. Stops here if memory or scores are wrong.
subprocess.run([sys.executable, "-c", "from whopays.parityquant.second_model import preflight; "
                f"preflight({JOBS[0].model!r})"], check=True)

# %%
from whopays.parallel import run_parallel  # noqa: E402

run_parallel(JOBS, check=False)
results = whopays.run(JOBS)  # skips finished runs, retries failures, gives the status table
print(sum(r.status in ("done", "skipped") for r in results), "of", len(JOBS), "finished")
