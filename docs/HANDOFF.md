# Handoff

Read this second, after `CLAUDE.md`, in every new session. It holds the current goal and the next step. Rewrite it (do not append) before ending a session. History belongs in `RUN_LOG.md`, `DECISIONS.md` and `EFFICIENCY_LOG.md`.

**Last updated:** 2026-12-26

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

**Run C on Kaggle** (second models for the mechanism paper; rules in `docs/paper2/decisions/2026-12-26-second-model.md`): notebook 14 (Qwen3-1.7B) first, then notebook 15 (Phi-4-mini) with the same `--ref`. One kernel, so one at a time. When a model is complete: `env -u HF_TOKEN python scripts/second_model_report.py {qwen3,phi4} --fetch`, then ingest. No rule changes after a score is read.

- **ParityQuant v2 pilot: NO-GO** (2026-12-25, RUN_LOG 32, DECISIONS). Layer-local minimax raised the worst language's (Telugu's) NLL increase from 44.9 to 55.0 nats at W3. The layer error it equalizes ranks languages almost in reverse of the final NLL loss.
- **Layer measure check: no measure passes** (2026-12-25, RUN_LOG 33, DECISIONS). Seven per-layer measures, three of them gradient-based, rank languages less well than tokens per sentence alone. Telugu is worst per sentence and least affected per token.
- **Mechanism paper outlined** (2026-12-25, `docs/paper2/MECHANISM_OUTLINE.md`). Claim: relative layer error ranks languages in reverse of their loss per sentence, so equalizing it harms the worst language. Both CPU checks are done: Telugu is least harmed only per token, and sentence length explains an unresolved part of that (0.31 [0.05, 0.55]). The rules of runs A and B are fixed (`docs/paper2/decisions/2026-12-25-mechanism-runs.md`). **Both are done** (RUN_LOG 34): act-order gain CONFIRMED in 33 of 33 cells; run B SUPPORTED, so changing only the unit of the layer error reverses whether Telugu is protected. Unplanned: token weighting also lowers the worst of 11 below the pooled baseline by 8.3 nats; not a method claim. **H5 is done: NEGATIVE** (2026-12-26, RUN_LOG 35, `docs/paper2/decisions/2026-12-26-h5-method-test.md`): the worst language gains 9.9 nats, but the accuracy limit is missed and there is no gain over the fixed mixes. No method is claimed and no seed may be added.
- **Mechanism paper: sections 3 to 5 are drafted** (`docs/paper2/MECHANISM_DRAFT.md`). **Next step:** figures 1 to 3, then sections 1, 2 and 6 to 9. A fallback that weights languages by their loss in the finished model stays possible only with a rule and new seeds fixed first; it has to beat the act-order pooled baseline (44.1–45.9 nats for Telugu).
- The private HF repository `Heavy-Dervish1205/whopays-pq2-pilot-weights` (about 16 GB, six W3 models) is no longer needed for the check. Delete it only with the owner's approval.
- `scripts/colab_run.py` is ready but untested: the owner has to sign in once with `~/.local/bin/colab usage`.

## Queue

| # | Goal | Done when | If it fails |
| --- | --- | --- | --- |
| 1 | ~~Ingest notebook 08~~ Done 2026-12-23: gate passed for both languages | — | — |
| 2 | ~~Exactness FAIL~~ Closed 2026-12-23 (RUN_LOG 26, 27; ninth amendment): full cache and eviction are rounding and may use block verification; the 4-bit cache is unresolved, so its 44 speculative runs are left out | — | — |
| 3 | ~~Speed grid~~ Done 2026-12-24, 264 of 264 (RUN_LOG 29–31): speculative decoding slower in all 110 language cells of our setup; claim narrowed because our loop makes two avoidable calls per round (DECISIONS 2026-12-24) | — | — |
| 4 | Decide on `batched_scoring` for v2 evaluations. T4 comparison logged (RUN_LOG 25): 0 to 6 of 900 predictions change, and only English gets faster | Decision made before the v2 preregistration, same for every arm including FP16 | Keep batch 1 |
| 5 | ~~ParityQuant v2 pilot~~ Done 2026-12-25: NO-GO, and no layer measure passes. Now: the mechanism paper | Sections 3 to 5 drafted 2026-12-26; H5 NEGATIVE; figures and the other sections remain | Report v2 as a negative result in `PARITYQUANT_NEGATIVE.md` |
| 6 | Only if a fallback passes its pilot: v2 preregistration amendment, then confirmatory runs at 1.5B and 3B | Amendment committed before any run | Report the result as it is |
| 7 | ~~MGSM extraction validation~~ Done 2026-12-23: answer-word matches both readers more often than the last number; readers agree with each other on 60 of 90 items. Primary score unchanged; MGSM claims still need both extractors (DECISIONS 2026-12-23) | — | — |
| 8 | Audit paper. Draft: `docs/paper1/AUDIT_DRAFT.md`, all sections and four figures written 2026-12-24. Read through against its source tables on 2026-12-24 (DECISIONS). Dataset public since 2026-12-25: `Heavy-Dervish1205/whopays-audit`, built by `scripts/release_data.py` (never publish `whopays-results`: `lmeval-*` and its history hold benchmark text). References and statements on release, ethics and AI assistance added 2026-12-25. Open: venue format, author block, the owner's confirmation of the AI statement, a tag on the code version, and the prior-art queries of `docs/paper1/literature/audit-prior-art.md` repeated in the week of submission. Optional: a timed 3B run of a leaner speculative loop, with its rule fixed first | `adversarial-review` passed on every claim | — |
| 9 | 7B check, dataset release, dashboard | Release checklist in the PRD | — |

## Needs the owner

- MGSM blind labels (item 7): done on 2026-12-23; nothing more is needed from the owner.
- Account logins or tokens, if Kaggle or HF credentials expire.
