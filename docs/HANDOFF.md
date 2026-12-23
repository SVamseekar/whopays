# Handoff

Read this second, after `CLAUDE.md`, in every new session. It holds the current goal and the next step. Rewrite it (do not append) before ending a session. History belongs in `RUN_LOG.md`, `DECISIONS.md` and `EFFICIENCY_LOG.md`.

**Last updated:** 2026-12-23

## Goal

Two papers at main-conference quality, with released data, code and dashboard:
1. **WhoPays:** per-language audit of weight quantization, cache compression and speculative decoding, in quality and speed.
2. **ParityQuant v2:** a novel method that lowers the worst language's degradation, preregistered before evaluation.

## Session rules

- One session has one goal with a written "done when". Work the queue below from the top.
- End a session after at most two context windows. Before ending: update this file, run `retrospective`, commit and push.
- An investigation gets one investigation pass and one fix. If it still fails, record it here and take the fallback in the queue.
- Never weaken a gate, drop a preregistered cell or hide a negative result to get past a blocker.
- Speed work must keep outputs bit-identical, or be a logged protocol change made before the affected runs.

## In flight

- **Notebook 11** (worker timing test) launched on Kaggle 2026-12-23 at `b8c4a51`, kernel version 15. Rule: DECISIONS 2026-12-23 "One worker or two". Next: `python scripts/kaggle_run.py fetch 11_worker_timing`, ingest, then prepare notebook 05 (worker count, accounting, slices; the warm-up generation is already in `tasks/mgsm.py`) and launch it.
- `scripts/colab_run.py` is ready but untested: the owner has to sign in once with `~/.local/bin/colab usage`.

## Queue

| # | Goal | Done when | If it fails |
| --- | --- | --- | --- |
| 1 | ~~Ingest notebook 08~~ Done 2026-12-23: gate passed for both languages | — | — |
| 2 | ~~Exactness FAIL~~ Closed 2026-12-23 (RUN_LOG 26, 27; ninth amendment): full cache and eviction are rounding and may use block verification; the 4-bit cache is unresolved, so its 44 speculative runs are left out | — | — |
| 3 | **Next.** Speed grid (notebook 05, now 264 runs, all with `timing: true`). First, a short Kaggle test: time the same cells with one worker and with two workers at once. `parallel.py` warns against two for speed runs, but notebook 05 uses `run_parallel`. Also measure the cost of cache-size accounting per target call. Fix the pass limit before the test (DECISIONS names 5%) | Worker setup decided from the test; 264 of 264 `DONE` on HF; H-speed tables | One worker per session; resume in further sessions |
| 4 | Decide on `batched_scoring` for v2 evaluations. T4 comparison logged (RUN_LOG 25): 0 to 6 of 900 predictions change, and only English gets faster | Decision made before the v2 preregistration, same for every arm including FP16 | Keep batch 1 |
| 5 | ParityQuant v2 pilot at 1.5B W3: act-order equal mix (strong baseline) against layer minimax, all arms on one torch version | Effect against seed and rounding-path noise | One fallback design, then the mechanism paper |
| 6 | v2 preregistration amendment, then confirmatory runs at 1.5B and 3B | Amendment committed before any run | Report the result as it is |
| 7 | ~~MGSM extraction validation~~ Done 2026-12-23: answer-word matches both readers more often than the last number; readers agree with each other on 60 of 90 items. Primary score unchanged; MGSM claims still need both extractors (DECISIONS 2026-12-23) | — | — |
| 8 | Audit paper. No draft exists: write the quality half (introduction, method, results, limitations) while the speed grid runs, then the speed section, figures and full prior-art search | `adversarial-review` passed on every claim | — |
| 9 | 7B check, dataset release, dashboard | Release checklist in the PRD | — |

## Needs the owner

- MGSM blind labels (item 7): done on 2026-12-23; nothing more is needed from the owner.
- Account logins or tokens, if Kaggle or HF credentials expire.
