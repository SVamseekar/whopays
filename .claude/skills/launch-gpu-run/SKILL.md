---
name: launch-gpu-run
description: Use in WhoPays whenever work needs a GPU — "run notebook 03", "next GPU run", "launch the grid", a fix that needs GPU verification, or a job list in configs/ to execute. Covers choosing Kaggle or Modal, launching from the M1, monitoring, fetching outputs and the known failure modes of both. Manual Kaggle or Colab steps only when a launch needs the user.
---

# Launch a GPU run

Claude launches, monitors and fetches GPU runs from the M1. The user only acts when a token or
account step is needed. Before launching, run one pass of `efficiency-research-loop` if none
was done since the last run.

## 1. Pick the platform

| Job | Platform | Why |
| --- | --- | --- |
| Job list (`configs/*.yaml`) that fans out by model group | Modal (`modal_run.py jobs`) | Up to 10 T4s in parallel; logged cost 1.61 USD for 141 replication runs (RUN_LOG 14) |
| One long sequential notebook (probe, single model) | Kaggle (`kaggle_run.py push`) | Free, 12 h per session, about 30 GPU-hours a week |
| Short check under about 30 min | Modal (`modal_run.py notebook` or `fr3`) | No queue, no weekly quota |
| Short check while Kaggle is busy | Colab (`colab_run.py run`) | Free single T4, about 3 h per session; the Mac must stay awake |
| Interactive debugging | Colab (manual, section 6) | User drives |

Check money and quota first: `modal billing report` and the Kaggle hours already used this
week (RUN_LOG). Say the choice and the estimated cost in one line. Over 11 h on Kaggle: split.

## 2. Before launching

- Work is committed and pushed; note the SHA. Notebooks regenerated with
  `python scripts/build_notebooks.py` and committed.
- **Estimate from logged evidence only**: per-run rates in `docs/DECISIONS.md` and RUN_LOG, plus
  finished runs on HF (`hf_fs find hf://datasets/Heavy-Dervish1205/whopays-results --name DONE`),
  which skip in about 5 s. Label unmeasured steps. Give a range and the riskiest step.
- `modal_run.py jobs <spec> --dry-run` to see the plan.
- Partial runs from an older commit are refused by the resume guard. Inspect the folder (no
  `DONE`, not on HF) before deleting it from the Volume; never delete a finished run.

## 3. Launch

```bash
source .venv/bin/activate
# Kaggle: one kernel, souramarti/whopays-runner, T4 x2, background run
python scripts/kaggle_run.py push <notebook> [--ref <full sha>]
python scripts/kaggle_run.py wait            # or status
python scripts/kaggle_run.py fetch <notebook>   # log + executed notebook into runs/kaggle/

# Modal: --ref goes BEFORE the subcommand
python scripts/modal_run.py --ref <sha> jobs configs/<spec>.yaml --chunk-minutes 60
python scripts/modal_run.py --ref <sha> notebook <notebook>

# Colab: Google's CLI; allocates, runs, saves the log, releases the VM
python scripts/colab_run.py run <notebook> [--ref <full sha>]
python scripts/colab_run.py stop             # after a failed run
```

- Run long launches in the background and monitor finished run IDs (count unique IDs, not log
  lines; lines repeat).
- `kaggle_run.py push` refuses on a dirty tree. Other agents leave uncommitted files: pass
  `--ref <full sha>` of the pushed commit instead of cleaning their work.
- HF access from the M1: the `.env` `HF_TOKEN` is invalid. Prefix with `env -u HF_TOKEN` so
  the cached `hf` login is used.

## 4. Known failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Modal driver stays in `run_jobs.map` after Modal shows 0 tasks; nothing pushed | Unknown (open item) | Kill the driver; run `modal_app.push_results.remote(ids)` with the finished IDs (one commit) |
| HTTP 429 from HF | Too many commits | Default is one bulk commit per grid; do not use `--push-each` for grids |
| `[gpuN] Rate limited. Waiting 3500s before retry` on Kaggle; a worker idles an hour | Per-run commits from the workers (fixed after RUN_LOG 16, which lost about 10.7 GPU-hours) | `run_parallel` now runs workers with `--no-push` and commits in bulk every 15 min from the parent; if the line reappears, check that the notebook uses `run_parallel` from a commit at or after the fix |
| `git -C /root/whopays fetch -q --depth 1 origin <sha>`: exit status 128 in the Modal image build | `--ref` given a short SHA | Pass the full SHA: `--ref $(git rev-parse <short>)` |
| `refusing to resume` | Partial folder from another commit | Section 2 rule, then rerun |
| `secret HF_TOKEN not available (ConnectionError)` on Kaggle | First secret source failed | Harmless if the private `whopays-secrets` dataset fallback worked; check results reached HF |
| Kaggle status stays `queued` for hours (2.7 h on 2026-11-14) | GPU availability or quota; not visible from the CLI | Not a failure. Pollers must skip `queued` before counting stalls. Merge short slices into one session when logged rates allow, to pay the queue once |
| Weekly Kaggle quota | Kaggle counts session wall hours, not GPU-hours: T4×2 costs the same as one T4 (14.81 h of runs = 14 h 56 min used, 2026-11-15) | Budget sessions in wall hours; the owner reads the remaining quota from kaggle.com settings |
| `run_inventory.py` floods HF with 429 on reads | It downloads every run's files; it also ignores `--help` and starts | Do not run it during a Kaggle grid. Count `DONE` with one `HfApi().list_repo_files` call instead |
| `Cannot access kernel 'souramarti/whopays-runner' (Permission 'kernels.get' was denied)` | Kaggle CLI login expired (`~/.kaggle/credentials.json`); the run itself keeps going | The `!` prompt cannot take the verification code (`kaggle auth login` ends in `EOFError: EOF when reading a line`). User runs `~/.local/bin/kaggle auth login --force --no-launch-browser` in the Terminal app (kaggle is not in `.venv`), or saves a token from kaggle.com Settings → API as `~/.kaggle/kaggle.json` (chmod 600). The browser login expired again about an hour later on 2026-11-14, so prefer the token file. Meanwhile track progress by DONE count on HF (one `list_repo_files` call; not `run_inventory.py`) |
| Background `wait` "completed" but the run is still going | Its output was piped through `tail`, which hides the exit code of a failed status call | Run `kaggle_run.py wait` unpiped in the background; read the output file for the final state |
| A higher-precision check gives an ambiguous result (RUN_LOG 27: FP64 run, change 0.000278 against a 0.0001 limit) | Code inside the path casts to a fixed dtype (`kv.policies.fake_quant` calls `.float()`), so that step never ran in the new precision | Before launch, `grep` the whole path for `.float()`, `.half()` and `torch.float32`, and assert the dtype after each cast in a CPU test |
| `Container terminated due to preemption` on Modal | Modal took the container back and restarts the function | Not a failure; save after each language, not only after each policy, or the finished part is paid for twice |
| A check of one results folder on HF hangs for minutes | `list_repo_files` walks the whole dataset | Use `HfApi().list_repo_tree(repo, "<folder>", repo_type="dataset")` |
| `429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernelSessionOutput` on `fetch`; the new folder holds only a 325-byte log | Kaggle limits log downloads; a second fetch within a minute also fails | Check the size of `kernel_logs.txt`. Confirm results with `DONE` counts on HF first, wait about 2 min, fetch once more |
| `Modal Worker Heartbeat attempt failed` during a timing run, with no restart | The machine stalls for some minutes; the run still ends `done` | Compare time per target call item by item in the runs around that time (`slow_items` in `speed_speculative.csv`): 12 of 30 items were slow on 2026-12-24 |
| `OutOfMemoryError` | GPU memory | Read the last 20 lines; investigate, do not retry blindly |
| `Invalid user token` | HF token revoked | User makes a new Write token; update Modal secret `whopays-hf`, Kaggle dataset `whopays-secrets`, local `.env` |

## 5. After it finishes

Fetch outputs, then follow `ingest-run-log`. Record Modal cost from `modal billing report` in
the RUN_LOG entry and in `docs/EFFICIENCY_LOG.md` when it confirms a projected saving.

## 6. Manual fallback (only when the user must act)

Numbered, plain English steps (not caveman: order matters).

**Kaggle:** 1. Create → New Notebook. 2. File → Import Notebook,
`https://github.com/SVamseekar/whopays/blob/main/notebooks/<NAME>.ipynb`. 3. Session options:
GPU T4 x2, Internet On. 4. Add-ons → Secrets → tick `HF_TOKEN`. 5. Run the first cell only;
expect `platform: kaggle | GPU: Tesla T4, Tesla T4`, no missing-token line, `code_version` at
the pushed SHA or later. 6. Save Version → Save & Run All. 7. Send back the log path.

**Colab:** 1. Open `https://colab.research.google.com/github/SVamseekar/whopays/blob/main/notebooks/<NAME>.ipynb`.
2. Runtime → T4 GPU. 3. Secrets: `HF_TOKEN` with notebook access. 4. Runtime → Run all; keep
the tab open. 5. File → Download .ipynb; send back the path. Sessions die after about 3 h.
