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

- Kaggle kernel `souramarti/whopays-runner` version 13: notebook 09 at `745608e` (RUN_LOG 25). Kaggle now ships torch 2.16.0, and the logged audit digests are from 2.15.0. If the GPTQ identity check fails, that alone does not blame the new code: compare with a Telugu-only W3 digest from notebook 08 (old code, torch 2.16.0) first. Check with `python scripts/kaggle_run.py status` (needs `~/.local/bin` on `PATH`).

## Queue

| # | Goal | Done when | If it fails |
| --- | --- | --- | --- |
| 1 | ~~Ingest notebook 08~~ Done 2026-12-23: gate passed for both languages | — | — |
| 2 | Run notebook 09 (push only after notebook 08 has finished: one live run per kernel) | Exactness PASS and GPTQ identity PASS logged; batched Belebele table logged | Exactness FAIL: fix the diverging policy. Identity FAIL: find the operation that differs on CUDA; do not use the faster pass until fixed |
| 3 | Speed grid (notebook 05, 308 runs, about 25 T4-hours projected) | 308 of 308 `DONE` on HF; H-speed tables | Resume in further sessions |
| 4 | Decide on `batched_scoring` for v2 evaluations (code done; T4 comparison on W4 and W3 is in notebook 09) | Accuracy difference and speedup logged; decision made before the v2 preregistration, same for every arm including FP16 | Keep batch 1 |
| 5 | ParityQuant v2 pilot at 1.5B W3: act-order equal mix (strong baseline) against layer minimax, all arms on one torch version | Effect against seed and rounding-path noise | One fallback design, then the mechanism paper |
| 6 | v2 preregistration amendment, then confirmatory runs at 1.5B and 3B | Amendment committed before any run | Report the result as it is |
| 7 | MGSM extraction validation. **Ready to start.** The owner's part is finished: blocks 1 and 2 complete (90 items, the main human check), 39 of 46 in block 3, saved in `runs/annotation/mgsm_v1/owner_labels.json`. Next, in a fresh session, Claude labels all 458 items of `runs/annotation/mgsm_v1/sheet.html` as a declared AI reader (DECISIONS 2026-12-23), under the rules on the page. Do not open the owner's label files before the AI labels are saved; then `python scripts/mgsm_blind.py score <labels.json>`. Do not open or print the key | At least one complete block scored (more is better) and logged in DECISIONS | Paper rests on Belebele, stated as a limitation |
| 8 | Audit paper: speed section, figures, full prior-art search | `adversarial-review` passed on every claim | — |
| 9 | 7B check, dataset release, dashboard | Release checklist in the PRD | — |

## Needs the owner

- MGSM blind labels (item 7): done on 2026-12-23; nothing more is needed from the owner.
- Account logins or tokens, if Kaggle or HF credentials expire.
