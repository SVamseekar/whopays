# Handoff

Read this second, after `CLAUDE.md`, in every new session. It holds the current goal and the next step. Rewrite it (do not append) before ending a session. History belongs in `RUN_LOG.md`, `DECISIONS.md` and `EFFICIENCY_LOG.md`.

**Last updated:** 2026-12-24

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

- **Speed grid session 1** (1.5B W4 and W3, 110 runs): Kaggle kernel version 17 at `ab183e4f0412`, 39 of 110 on HF at 04:15 UTC on 2026-12-24, projected end about 11:00 UTC. Do not push to Kaggle while it runs. When it ends: `python scripts/kaggle_run.py fetch 05_speed_grid`, ingest. If it was stopped, push the same notebook again at the same ref; finished runs are skipped.
- **Speed grid session 2** (3B FP16 and W4, 44 runs): Modal, two T4s, same commit, torch 2.16.0. Log: `runs/modal/speed_session2.log`. Started about 04:15 UTC; projected end about 08:30 UTC. Results stay on the Modal Volume until the driver uploads them to HF. If the driver dies, run `python scripts/modal_run.py --ref ab183e4f0412dcec57cfc0d710314c04f8f8c7ed speed 2` again: finished runs are skipped and then uploaded. A third `MACHINE` line in the log means a restart: time the affected language pair again (DECISIONS 2026-12-24). A heartbeat failed at 04:56:00 UTC: check the rows around it for outliers.
- **After both:** H-speed tables on all 264 runs with `whopays.report.speed`, then `adversarial-review`. Known limit: our loop spends one avoidable target call per round (DECISIONS 2026-12-24).
- Local commits are not on GitHub yet; push them to `main` after session 1 ends.
- `scripts/colab_run.py` is ready but untested: the owner has to sign in once with `~/.local/bin/colab usage`.

## Queue

| # | Goal | Done when | If it fails |
| --- | --- | --- | --- |
| 1 | ~~Ingest notebook 08~~ Done 2026-12-23: gate passed for both languages | — | — |
| 2 | ~~Exactness FAIL~~ Closed 2026-12-23 (RUN_LOG 26, 27; ninth amendment): full cache and eviction are rounding and may use block verification; the 4-bit cache is unresolved, so its 44 speculative runs are left out | — | — |
| 3 | **Running.** Speed grid (notebook 05, 264 runs, all `timing: true`). Worker test done: one worker, cache accounting stays in the timer (RUN_LOG 28). Session 0 done; 1 on Kaggle and 2 on Modal running, see above. Compare wall times only within a weight level | 264 of 264 `DONE` on HF; H-speed tables | Resume in further sessions |
| 4 | Decide on `batched_scoring` for v2 evaluations. T4 comparison logged (RUN_LOG 25): 0 to 6 of 900 predictions change, and only English gets faster | Decision made before the v2 preregistration, same for every arm including FP16 | Keep batch 1 |
| 5 | ParityQuant v2 pilot at 1.5B W3 (notebook 12, code and rule ready, not launched): act-order pooled, energy-normalized and layer-minimax GPTQ, all arms on one torch version | Effect against seed and rounding-path noise | One fallback design, then the mechanism paper |
| 6 | v2 preregistration amendment, then confirmatory runs at 1.5B and 3B | Amendment committed before any run | Report the result as it is |
| 7 | ~~MGSM extraction validation~~ Done 2026-12-23: answer-word matches both readers more often than the last number; readers agree with each other on 60 of 90 items. Primary score unchanged; MGSM claims still need both extractors (DECISIONS 2026-12-23) | — | — |
| 8 | Audit paper. Draft: `docs/preprint/AUDIT_DRAFT.md`. Quality half written 2026-12-24 (introduction, related work, method, Belebele and MGSM results, two-layer Shapley attribution, limitations). Open: speed section, three-layer Shapley check (code and rule ready, DECISIONS 2026-12-24: once session 1 is in `results/`, run `scripts/shapley_three_layers.py`, which prints the verdict per weight level), discussion of the speed results (Section 6.5; Sections 6.1-6.4 written 2026-12-24), speed figure (Figures 1-3 done; Figure 4 code ready: with all 264 runs in `results/`, run `scripts/speed_tables.py`, which refuses an incomplete or mixed grid, then `scripts/paper_figures.py`), abstract. Prior-art search done 2026-12-24 (`docs/literature/audit-prior-art.md`); repeat its arXiv and citation queries in the week of submission. The speed section must credit Sandler et al. for acceptance on our 3B pair | `adversarial-review` passed on every claim | — |
| 9 | 7B check, dataset release, dashboard | Release checklist in the PRD | — |

## Needs the owner

- MGSM blind labels (item 7): done on 2026-12-23; nothing more is needed from the owner.
- Account logins or tokens, if Kaggle or HF credentials expire.
