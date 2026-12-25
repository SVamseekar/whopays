"""Modal app: WhoPays on Modal T4s, with the same software stack as the Kaggle runs.

Do not run this file directly; `scripts/modal_run.py` sets WHOPAYS_SHA and drives it.

Stack parity with Kaggle (DECISIONS 2026-11-06 log): Tesla T4, Python 3.13, torch 2.15.0+cu132,
transformers 5.19.0 from requirements.lock. The image installs the repository at one pushed
commit, and WHOPAYS_CODE_VERSION carries that commit into every result row, exactly as the
notebook setup cell does.

Storage: the Volume `whopays-results` is the results root (/results), so finished runs outlive
any container, and it holds the quantized-weights cache (/results/.quant-cache), so each model
key is quantized once for all containers.
"""

from __future__ import annotations

import os
import subprocess
import sys

import modal

REPO = "SVamseekar/whopays"
SHA = os.environ.get("WHOPAYS_SHA", "")
TORCH = os.environ.get("WHOPAYS_TORCH", "torch==2.15.0")  # `speed` sets 2.16.0, as on Kaggle
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
GPU = "T4"

app = modal.App("whopays")
volume = modal.Volume.from_name("whopays-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install(TORCH, index_url=TORCH_INDEX)
    .run_commands(
        "git init -q /root/whopays",
        f"git -C /root/whopays remote add origin https://github.com/{REPO}.git",
        f"git -C /root/whopays fetch -q --depth 1 origin {SHA or 'main'}",
        "git -C /root/whopays checkout -q --force FETCH_HEAD",
        "pip install -q -c /root/whopays/requirements.lock '/root/whopays[gpu,stats]'",
    )
    .env({"WHOPAYS_CODE_VERSION": SHA, "WHOPAYS_SHA": SHA,
          "WHOPAYS_QUANT_CACHE": "/results/.quant-cache", "PYTHONUNBUFFERED": "1"})
)


# Function dependencies must be identical when the app is defined locally and inside the
# container, or every container fails at startup ("Function has 3 dependencies but container
# got 2 object ids") and Modal keeps starting new ones. So nothing here may depend on
# environment variables that differ between the M1 and the container.
COMMON = dict(image=image, gpu=GPU, volumes={"/results": volume},
              secrets=[modal.Secret.from_name("whopays-hf")], max_containers=10)


@app.function(timeout=20 * 60, **COMMON)
def environment() -> str:
    """Print the environment block every result row logs; used as a smoke test."""
    out = subprocess.run([sys.executable, "-c", "import whopays.env as e; e.print_env()"],
                         capture_output=True, text=True, cwd="/root/whopays")
    return out.stdout + out.stderr


@app.function(timeout=8 * 3600, **COMMON)
def run_jobs(jobs: list[dict], sync: bool = True, push: bool = False) -> list[dict]:
    """Run one chunk of a job list; finished runs are skipped, so a retry resumes.

    Results land on the Volume, which is durable, so by default nothing is pushed per run:
    `push_results` uploads the whole grid in one commit (HF limits commits per hour).
    """
    volume.reload()
    from whopays.run import run

    try:
        results = run(jobs, sync=sync, push=push)
    finally:
        volume.commit()
    return [r.__dict__ for r in results]


# CPU and memory are reserved because batch-1 decoding is limited by Python and kernel launches:
# 2 physical cores are the 4 vCPUs of a Kaggle T4 session.
@app.function(timeout=12 * 3600, cpu=2.0, memory=16384, **COMMON)
def timed_jobs(jobs: list[dict]) -> list[dict]:
    """Run one weight level of the speed grid, in the given order, alone on one T4.

    Prints the machine first: a second MACHINE line in the log means Modal restarted the
    container, possibly elsewhere, and the pair that was running must be timed again.
    """
    volume.reload()
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    with open("/proc/cpuinfo") as f:
        cpu = next((line.split(":")[1].strip() for line in f if "model name" in line), "?")
    print(f"MACHINE {jobs[0]['weight']} | {gpu} | {cpu}", flush=True)
    from whopays.run import run

    try:
        results = run(jobs, sync=False)
    finally:
        volume.commit()
    return [r.__dict__ for r in results]


@app.function(timeout=60 * 60, image=image, volumes={"/results": volume},
              secrets=[modal.Secret.from_name("whopays-hf")])
def push_results(run_ids: list[str]) -> list[str]:
    """Upload finished run folders from the Volume in one commit. CPU only, no GPU billed."""
    volume.reload()
    from pathlib import Path

    from whopays.io import hub_sync
    from whopays.io.results import is_done

    done = [rid for rid in run_ids if is_done(Path("/results") / rid)]
    return hub_sync.push_runs(Path("/results"), done)


@app.function(timeout=60 * 60, image=image, volumes={"/results": volume},
              secrets=[modal.Secret.from_name("whopays-hf")])
def share_weights(keys: list[str], repo: str) -> list[str]:
    """Copy cached quantized weights to a private hub repository. CPU only, no GPU billed."""
    from pathlib import Path

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.repo_info(repo).private:
        raise RuntimeError(f"{repo} is public; refusing to upload")
    cache = next(Path("/results/.quant-cache").glob("torch-2.15.0*"))
    for key in keys:
        api.upload_folder(repo_id=repo, folder_path=cache / key, path_in_repo=key,
                          commit_message=f"Quantized weights {key}")
    return api.list_repo_files(repo)


@app.function(timeout=12 * 3600, **COMMON)
def notebook(name: str) -> int:
    """Execute notebooks/src/<name>.py (percent-format notebooks are plain Python)."""
    volume.reload()
    try:
        return subprocess.run([sys.executable, f"notebooks/src/{name}.py"],
                              cwd="/root/whopays").returncode
    finally:
        volume.commit()


@app.function(timeout=6 * 3600, **COMMON)
def python(code: str) -> int:
    """Run a short Python snippet against the installed package, e.g. the FR-3 check."""
    volume.reload()
    try:
        return subprocess.run([sys.executable, "-c", code], cwd="/root/whopays").returncode
    finally:
        volume.commit()
