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

- Modal, app `whopays` at `0c0ce96`: `modal_run.py margins`, the 4-bit cache FP64 check with an FP32 control (en, th, bn). Rows go to HF in `exactness-margins-qcheck-Qwen2.5-1.5B-Instruct-{fp32,fp64}/`. Apply the rule in DECISIONS 2026-12-23 (extra FP64 check), fixed before launch.
- Notebook 10 finished (RUN_LOG 26): full cache and eviction ROUNDING, 4-bit cache BUG under its rule. Next: write the disclosed amendment for the policies that are ROUNDING, then settle in notebook 05 whether two GPU workers at once distort timings (`parallel.py` warns against it).
- `scripts/colab_run.py` is ready but untested: the owner has to sign in once with `~/.local/bin/colab usage`.

## Queue

| # | Goal | Done when | If it fails |
| --- | --- | --- | --- |
| 1 | ~~Ingest notebook 08~~ Done 2026-12-23: gate passed for both languages | — | — |
| 2 | **Next.** Fix the exactness FAIL (RUN_LOG 25: full 93, quant4 91, evict 95 of 110 exact). Use `investigate-then-research`. First log the top-two logit margin at each first divergence, for block and one-token forwards, to test the FP16 near-tie hypothesis against a logic bug. GPTQ identity passed, so the faster pass may be used | Cause shown by logged margins; gate PASS, or a disclosed amendment decided from the evidence | Never relabel the FAIL. One fix, then report speed without the failing speculative cells |
| 3 | Speed grid (notebook 05, 308 runs, about 25 T4-hours projected). **Blocked by item 2** | 308 of 308 `DONE` on HF; H-speed tables | Resume in further sessions |
| 4 | Decide on `batched_scoring` for v2 evaluations. T4 comparison logged (RUN_LOG 25): 0 to 6 of 900 predictions change, and only English gets faster | Decision made before the v2 preregistration, same for every arm including FP16 | Keep batch 1 |
| 5 | ParityQuant v2 pilot at 1.5B W3: act-order equal mix (strong baseline) against layer minimax, all arms on one torch version | Effect against seed and rounding-path noise | One fallback design, then the mechanism paper |
| 6 | v2 preregistration amendment, then confirmatory runs at 1.5B and 3B | Amendment committed before any run | Report the result as it is |
| 7 | ~~MGSM extraction validation~~ Done 2026-12-23: answer-word matches both readers more often than the last number; readers agree with each other on 60 of 90 items. Primary score unchanged; MGSM claims still need both extractors (DECISIONS 2026-12-23) | — | — |
| 8 | Audit paper: speed section, figures, full prior-art search | `adversarial-review` passed on every claim | — |
| 9 | 7B check, dataset release, dashboard | Release checklist in the PRD | — |

## Needs the owner

- MGSM blind labels (item 7): done on 2026-12-23; nothing more is needed from the owner.
- Account logins or tokens, if Kaggle or HF credentials expire.
