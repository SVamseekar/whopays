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

- **Speed grid session 0** (notebook 05, 1.5B FP16 and W8, 110 runs) launched on Kaggle 2026-12-23 at `ab183e4f0412`, kernel version 16; about 7 h projected after the queue.
- When it ends: `python scripts/kaggle_run.py fetch 05_speed_grid`, ingest. Then set `SESSION = 1` in `notebooks/src/05_speed_grid.py`, rebuild, commit, and push with `--ref` set to the full SHA of `ab183e4`, so all sessions run the same code (a partial run cannot resume under another commit). Then `SESSION = 2`. Projected about 7.4 and 5.6 h; check the Kaggle quota first, the grid needs about 20 h in total.
- `scripts/colab_run.py` is ready but untested: the owner has to sign in once with `~/.local/bin/colab usage`.

## Queue

| # | Goal | Done when | If it fails |
| --- | --- | --- | --- |
| 1 | ~~Ingest notebook 08~~ Done 2026-12-23: gate passed for both languages | — | — |
| 2 | ~~Exactness FAIL~~ Closed 2026-12-23 (RUN_LOG 26, 27; ninth amendment): full cache and eviction are rounding and may use block verification; the 4-bit cache is unresolved, so its 44 speculative runs are left out | — | — |
| 3 | **Running.** Speed grid (notebook 05, 264 runs, all `timing: true`). Worker test done: one worker, cache accounting stays in the timer (RUN_LOG 28). Three sessions, see above. Compare wall times only within a weight level | 264 of 264 `DONE` on HF; H-speed tables | Resume in further sessions |
| 4 | Decide on `batched_scoring` for v2 evaluations. T4 comparison logged (RUN_LOG 25): 0 to 6 of 900 predictions change, and only English gets faster | Decision made before the v2 preregistration, same for every arm including FP16 | Keep batch 1 |
| 5 | ParityQuant v2 pilot at 1.5B W3: act-order equal mix (strong baseline) against layer minimax, all arms on one torch version | Effect against seed and rounding-path noise | One fallback design, then the mechanism paper |
| 6 | v2 preregistration amendment, then confirmatory runs at 1.5B and 3B | Amendment committed before any run | Report the result as it is |
| 7 | ~~MGSM extraction validation~~ Done 2026-12-23: answer-word matches both readers more often than the last number; readers agree with each other on 60 of 90 items. Primary score unchanged; MGSM claims still need both extractors (DECISIONS 2026-12-23) | — | — |
| 8 | Audit paper. No draft exists: write the quality half (introduction, method, results, limitations) while the speed grid runs, then the speed section, figures and full prior-art search | `adversarial-review` passed on every claim | — |
| 9 | 7B check, dataset release, dashboard | Release checklist in the PRD | — |

## Needs the owner

- MGSM blind labels (item 7): done on 2026-12-23; nothing more is needed from the owner.
- Account logins or tokens, if Kaggle or HF credentials expire.
