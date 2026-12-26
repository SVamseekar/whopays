# Efficiency log

A running record of the `efficiency-research-loop` passes: where the compute goes, what was made
cheaper, what was rejected and why, and what is queued. Numbers come from logged runs
(`docs/RUN_LOG.md`, `docs/DECISIONS.md`); savings are marked *projected* until a run measures them.

## Savings so far

| Date | Change | Validity | Saving | Source |
| --- | --- | --- | --- | --- |
| 2026-11-12 | Belebele prefill reuse (900 questions share 488 passages) | Exact; verified on a Modal T4 at `b820e74` | 30.6–33.0% of tokens removed (en, te, zh, bn) | DECISIONS 2026-11-12 |
| 2026-11-13 | Modal fan-out for the replication grid (T4 ×≤10) | Same code path as Kaggle | Remaining 141 runs finished for $1.61 in about 1.9 summed T4-hours | RUN_LOG entry 14 |
| 2026-11-13 | One bulk HF commit per Modal grid; background interval pushes | Upload only | Removes HTTP 429 waits | DECISIONS 2026-11-13 |
| 2026-11-14 | Batched MGSM eviction (batch 8, per-row sink and positions) | Numeric (FP16 batch shape only; fp32 rows equal); T4 batch gate PASS, 0 correctness flips (RUN_LOG 17, 18) | **Measured on audit slice 0 (RUN_LOG 19):** MGSM `evict` median 5.6 min per 1.5B language run, against about 27 min projected at batch 1 (19.7 h for 44 runs), so about 15.6 of 19.7 h saved at 1.5B; 3B (34.3 h projected) is still projected. Earlier projection: about 40 of 54 T4-hours; the T4 gate measured eviction 4.4–6.4× faster per problem at batch 8 (1.5B, en and te). Also removes the batch-shape confound in the KV contrast | DECISIONS 2026-11-14 |
| 2026-11-14 | Kaggle grids: workers never push; the parent commits finished runs in bulk every 15 min; skipped runs re-sent in one commit | Upload only | **Confirmed on audit slice 0 (RUN_LOG 19): 0 rate-limit waits in 222 runs.** About 10.7 idle GPU-hours on the 1.5B ParityQuant grid (11 hour-long HTTP 429 waits), *projected* to drop to near zero | RUN_LOG 16 |
| 2026-11-13 | 4-bit KV cache: per-token HQQ groups, batched MGSM generation (batch 8) | Numeric change, new run IDs (`KV_QUANT_RECIPE = 2`) | About 68 T4-hours, *projected*; T4 check of batch 8 versus batch 1 pending | DECISIONS 2026-11-13 |

## Backlog

| Lever | Candidate | Why it might pay | Status |
| --- | --- | --- | --- |
| Cheaper method | Per-language sensitivity proxy (Fisher or Hessian trace from calibration gradients) validated against the measured 1.5B probe | The 500-sentence probe took about 5.2 h on Kaggle; 3B would cost more. A validated proxy could also be a contribution | Not started; needs `researching-design-choices` and a K4 search |
| Cheaper method | Warm-start the 3B profile from the 1.5B profile (probe only the blocks that rank differently) | Fewer probe passes at 3B | Not started |
| Idle hardware | Fix the Modal driver hang after `run_jobs.map` | Each grid currently needs a manual `push_results.remote` | Open (RUN_LOG open items) |
| Cheaper measurement | Plan the 693 remaining audit runs and 308 speed runs by logged per-cell rates; route by cost (Modal versus Kaggle) | Largest remaining compute | Not started |

## Passes

### 2026-12-26: after H5
- Measured: 10.37 USD for 32 models and 715 runs (RUN_LOG 35), against about 12 projected. No GPU work is queued; the next possible cost is run C, not estimated.
- Biggest weakness: accuracy noise. Paired differences have a seed standard deviation of 5.8 points, against 3.2 assumed.
- Candidates. *Repeated work:* H5's models already give the unit reversal on new seeds, so no run is needed for it (done, `scripts/method_followup.py`). *Idle hardware:* none waiting. *Cheaper measurement:* fetching 715 runs took 413 s because `items.jsonl` is downloaded beside the Parquet file; `is_done` requires both, so left as it is. *Cheaper method:* a fixed mix needs one solve per layer in place of four and did no worse here. *Statistical efficiency:* size any later accuracy check from the spread of paired differences, not from the spread of one arm.
- Next in queue: logged rates for a second model before run C is priced.

### 2026-12-25: after mechanism runs A and B
- Measured: 3.38 USD and 51 minutes for 15 models on up to ten T4s (RUN_LOG 34), against 3.4 projected. Leaving out Belebele paid for one more arm in three seeds.
- Candidates. *Repeated work:* these 15 models serve as the seen seeds of any later design. *Idle hardware:* 15 models on ten T4s need two waves; ten or fewer models finish in one. *Cheaper measurement:* score only sentences 500 to 1011, rejected again: it changes batches against the FP16 reference. *Cheaper method:* a fixed mix with the average weights of *minimax_tokens* needs one solve per layer in place of four, and is also the missing baseline. *Statistical efficiency:* arms paired by seed.
- Next in queue: logged rates for a second model before its cost is estimated.

### 2026-12-25: after the layer measure check
- Measured: 3.3 h on a free Kaggle CPU session, 0 GPU-hours, for six models (RUN_LOG 33). It replaced a GPU pilot of a new layer-local target, which the check shows has no support.
- Candidates. *Repeated work:* the mechanism paper starts from logged tables only. *Idle hardware:* CPU sessions for forward and backward passes at 1.5B, as here. *Cheaper measurement:* two windows instead of four, rejected: ranking verdicts differ between halves. *Cheaper method:* the gradient proxies for the probe backlog item get no support as a language ranking; as a ranking of layers they are untested. *Statistical efficiency:* measure how well an outcome agrees between seeds before setting a per-seed limit on it; here it agreed at only 0.17 to 0.62.
- Next in queue: list which mechanism claims need new runs before planning any.

### 2026-12-25: after the ParityQuant v2 pilot
- Measured: 3.96 USD and 1.4 h wall for 242 runs on Modal, one T4 per model (RUN_LOG 32). *Minimax* spends 728–741 s in solves per W3 model against 109–113 s for *pooled*; forward passes take 331–392 s in every arm.
- Candidates. *Repeated work:* keep the 11 models' logged rows as fixed baselines for a fallback pilot on the same torch version, so only the new arm and new seeds need a GPU. *Idle hardware:* skip empty Modal phases, which hung the driver before the upload (done, `0807844`). *Cheaper measurement:* score FLORES only until the rule passes, since Belebele does not enter it. *Cheaper method:* check on logged layer errors whether a proxy ranks languages as the final NLL does before any GPU run; this pilot's proxy ranks them in reverse. *Statistical efficiency:* pair arms by seed, as here.
- Acted: the driver fix. The proxy check goes first in the next design.

### 2026-12-24: after the speed grid, before the ParityQuant v2 pilot
- Measured: session 1 took 11.0 h of Kaggle wall time for 110 runs; session 2 cost 3.75 USD on Modal for 44 runs. Remaining: v2 pilot, planning bound 10.5 GPU-hours, about 5.3 h wall on T4×2; the minimax solve time is unmeasured.
- Candidates. *Idle hardware:* the pilot needs no timing, so both T4s work. *Repeated work:* reuse the logged multilingual W3 models as the baseline, rejected: other torch version and no act-order. *Cheaper measurement:* score only held-out FLORES items, rejected for now: Belebele is wanted beside NLL, and dropping the first 500 items changes batches against the FP16 reference. *Cheaper method:* fewer reweighting rounds, only after the first timings. *Statistical efficiency:* arms are paired by calibration seed.
- Acted: job order puts the baseline and the method first, one per GPU, so the first hour gives both timings.
- Next in queue: read forward and solve time of the first two pilot models before confirmatory runs are sized.

### 2026-12-23: before the worker test (notebook 11) and the speed grid
- Remaining: 264 speed runs, 7,920 timed generations at batch 1. The logged projection of about 25 T4-hours was for 308 runs and predates the single timing loop, so it needs new rates. Kaggle counts session wall hours, so one worker costs about twice the quota of two.
- Candidates. Repeated work: save the quantized weights of W4 and W3 so a later session does not repeat GPTQ (567–589 s per 1.5B model, RUN_LOG 25); worth it only if the grid spans sessions. Idle hardware: two workers, which notebook 11 tests; if only the quantizing phase fails, quantizing everything first and then timing is a possible later design, but the fixed rule still gives one worker now. Cheaper measurement: fewer than 30 items per language, rejected (preregistered). Cheaper method: price the cache accounting and move it out of the timed section if it matters. Statistical: draft off and on are paired by item already.
- Acted: notebook 11 built. Its rows also give per-cell rates to slice the grid. Its own duration is unmeasured; seven phases in one session, about 1 to 1.5 h expected.
- Next in queue: slice the 264 runs from notebook 11's rates.
- After the run (RUN_LOG 28): one worker. Loading the draft for every timed run removes three repeated GPTQ passes (two at 1.5B, 567–589 s each; one at 3B, 1429 s), about 0.7 T4-hours, *projected*. Projected from notebook 11's mean of 38.1 s per item over the five cells: 3.5 h per 1.5B weight level, so sessions 0 and 1 take about 7.0 and 7.4 h. Session 2 is about 5.6 h if 3B takes twice as long as 1.5B, which is unmeasured for this loop. These rates come from en, te and th only. Total about 20 h of Kaggle session time.
- After session 0 (RUN_LOG 29): 9.0 h, not 7.0. English and Telugu have shorter outputs than most languages, so the three-language rate was too low. New projections from session 0's own times: session 1 about 9.3 h with two GPTQ passes, session 2 about 7.6 h if 3B takes twice as long as 1.5B (unmeasured).

### 2026-12-23: exactness diagnosis, before notebook 10
- Cost: notebook 09's gate took at most 2.2 h on one T4 for the same prompts. Notebook 10 runs FP16 and FP32 side by side, about 2–3 h wall; the FP32 rate is unmeasured.
- Candidates. Cheaper measurement: only the 51 failing outputs (rejected: a logic error can move logits without flipping a token, and the FP32 count needs all prompts). Idle hardware: both GPUs are used. Repeated work: each finished policy is stored, so a dead session loses at most one policy per precision.
- Acted: one run answers both questions, near-ties in FP16 and correctness in FP32.

### 2026-12-23: GPTQ pass, before notebook 09
- Repeated work found in `_gptq_blocks`: each decoder block ran in full once per stage (four times) to collect Hessians, although each stage needs the block only up to its own inputs; `q/k/v` and `gate/up` receive the same tensor, but each accumulated its own Hessian and factorized it separately.
- Acted: `run_stage` stops each pass at the stage's inputs, and projections that share an input share one Hessian and one factorization. The weight digests of four seeded tiny models are unchanged on CPU, and a test compares the pass with the plain algorithm. The per-language pass (`parityquant.langgptq`) uses the same code.
- T4 saving: not measured yet. Notebook 09 compares the digest with the logged audit weights (run `055e11a89832`) and prints the timing split. The logged 1.5B time is about 650 s per model.
- Fixed: `gptq_timing_s` was computed but never written to the run folder. It is now in `layer_error.json`. Notebook 08 runs on the older commit and will not have it.
- Notebook 05 no longer repeats the exactness gate in each session; notebook 09 holds the gate.
- Built, not adopted: `RunConfig.batched_scoring` scores Belebele in right-padded single-pass batches of at most 8,192 padded tokens. It is hashed when on, and older run IDs are unchanged. On CPU in fp32 it matches item scoring within 2e-5. Notebook 09 measures the FP16 agreement and speed on a T4. If adopted, it applies to every arm of the v2 evaluation, FP16 included; the audit stays item by item.

### 2026-11-18: planning ParityQuant v2, before the controllability gate
- Cost picture: remaining WhoPays GPU work is the speed grid (308 runs, about 25 T4-hours projected 2026-11-14). ParityQuant v2 has no logged runs. The prepared gate is 88 runs on 4 quantized 1.5B models, about 2.2 T4-hours (about 1.1 h wall on T4×2), from logged rates: GPTQ about 650 s per 1.5B model, Belebele 62–158 s per language, FLORES devtest about 7 minutes per model.
- Candidates. Repeated work: reuse the replication grid's multilingual W3 seeds 0–2 and FP16 runs as the gate's comparison (done: same fields, so the runs pair by item without new GPU time; saves 3 models, about 1.6 T4-hours). Idle hardware: run the 0.5B v2 pilot on the M1 instead of a T4 (done; exploratory only). Cheaper measurement: gate on held-out FLORES NLL first and add Belebele only if the gate passes (rejected: Belebele is 40% of each model's time, and the owner wants calibrated accuracy beside NLL from the start). Cheaper method: drop the global outer loop (5–8 GPTQ passes per model) for a single pass with layer-local reweighting; the M1 run measures the solve overhead of K steps before any T4 cost. Statistical efficiency: pair seeds across methods (common calibration draws), so method contrasts do not pay the 5–7 nat seed spread twice; to be written into the amendment.
- Acted: gate prepared, M1 pilot launched, `gptq_timing_s` logging added so the next GPTQ run on Kaggle measures the forward-versus-solve split on a T4 (the M1 shows solves dominate at small calibration size: `down_proj` 1.27 s per solve on CPU).
- Next in queue: if K-step minimax costs too much in solves, solve only layers whose worst/mean error ratio exceeds a threshold (the one-step variant is already in the pilot).

### 2026-11-14: after audit slice 1, before slice 2
- Measured (RUN_LOG 20): 5.12 h wall against about 5 projected; 1.5B GPTQ about 650 s per model, confirmed on eight models. Kaggle queue wait of about 2.7 h before the run started: the largest new delay, and outside our control.
- Candidates unchanged from the slice 0 pass; none passes both gates at under half a day. Queue waits: launching the next slice right after ingest keeps one run queued at all times; Modal stays reserved for the notebook 05 gate.
- Next: slice 2 measures the 3B rate and 3B GPTQ time; re-check slices 03–05 against the 10-hour cap.

### 2026-11-14: after audit slice 0, before slice 1
- Measured (RUN_LOG 19): slice 0 took 5.04 h wall, about 10.1 GPU-hours, against 9.9 projected from its own logged rates. Rates: Belebele 0.088 s per item, MGSM 1.54 s per problem (1.5B, batch 8); GPTQ about 640 s per 1.5B model.
- Remaining: audit slices 01–06, 680 runs, about 53 GPU-hours projected (3B at the planning assumption of 2× the 1.5B rate, first measured in slice 2); speed grid 308 runs; notebook 05 gate. Kaggle's weekly quota (about 30 h) is the binding limit, about two weeks of audit. Modal 8.40 USD.
- Candidates. Repeated work: cache quantized GPTQ models for the speed grid (about 4 models × 11–21 min, about 1 GPU-hour), backlogged as small. Idle hardware: move slice 06 (9 runs, 2.3 GPU-hours) to Modal (about 2 USD) to save one Kaggle session, rejected for now because Modal money is kept for the notebook 05 gate. Cheaper measurement: copy Belebele `evict` rows from the full-cache run for items whose prompt fits the 256-token budget (no eviction happens there, so outputs should be identical; about 3 GPU-hours over the remaining Belebele `evict` runs), rejected: it ties one run's rows to another run and blurs provenance for a 6% saving. Cheaper method: none applies (the audit tests no method). Statistical: MGSM in te, sw and bn is near the floor (0.8–5.2% at FP16), so those cells carry little information. Cutting them would remove preregistered cells, which needs the owner's approval, so they stay.
- Acted: nothing new; the batching and bulk-commit savings are now measured (table above). Slices 01–06 stay as written; their projections from slice 0's rates are 10.1, 10.3, 9.8, 10.2, 10.5 and 2.3 GPU-hours.
- Next in queue: measure the 3B rate and the 3B GPTQ time in slice 2, then re-check slices 03–05 (each is all 3B, so a rate above 2× could exceed a session).

### 2026-11-14: after stopping ParityQuant, before the audit
- Remaining work: 693 audit runs (about 61 T4-hours as planned 2026-11-06, plus the 2026-11-13 MGSM re-plan), 308 speed runs (about 25 T4-hours, batch 1 by design), 44 exploratory `evict_share` runs, two gates. Modal 8.40 USD; Kaggle quota resets weekly.
- Largest single cost: MGSM eviction cells at batch 1, 19.7 h (1.5B) + 34.3 h (3B), projected from logged rates.
- Candidates. Repeated work: KV policies already share each quantized model (`group_by_model`); speed-grid runs never overlap audit IDs (batch 1 against batch 8), so no reuse without changing the speed protocol, rejected. Idle hardware: bulk HF commits (done today); Modal for the short gate. Cheaper measurement: **batched eviction (done)**; stopping generation once the final answer is extracted, rejected (changes the preregistered 256-token stopping rule). Cheaper method: none applies to the audit (no method). Statistical: fewer calibration or seed replicates, rejected (third amendment fixes them; would cut a preregistered cell).
- Acted: batched eviction, tested on CPU; the gate run measures the real rate before re-slicing the audit by logged rates.
- Next in queue: re-slice `configs/audit_slice_*` by logged per-run rates once the gate gives the batched MGSM rates; 3B GPTQ time is still unmeasured.

### 2026-11-14: after the 1.5B ParityQuant run
- Measured: 10.8 h wall for 19.69 summed job-hours on T4×2, against a projection of about 6 h wall. The gap is HTTP 429 waits on per-run commits: 11 waits of 3,065–3,596 s, about 10.7 GPU-hours. GPU 0's own work took about 4.5 of its 9.3 h.
- Fixed: `hub_sync.BulkPush` and `run_parallel(push_interval=900)`; `whopays.run` re-sends skipped runs in one commit. Commits per grid drop from about one per run to about one per 15 minutes.
- Per-run rates confirmed (no 429): Belebele 62–75 s for Latin, Han, Kana and Thai; 106–123 s for Bengali; 137–158 s for Telugu; about 730–810 s for English including GPTQ. Held-out FLORES 12–55 s.
- Not run: 3B ParityQuant. It waits on the Belebele investigation (DECISIONS 2026-11-14).

### 2026-11-14: before the 1.5B ParityQuant launch
- Cost picture (projected from logged rates, DECISIONS 2026-11-12): per quantized 1.5B model about
  20 T4-min GPTQ, 13 Belebele (18.7 less the logged 31% prefill saving), 4 held-out FLORES
  (7.2 for all of devtest, about half the items). 18 models: about 11 T4-hours, about 6 h wall
  on Kaggle T4 x2.
- Rejected, Modal fan-out: at about 0.85 USD per T4-hour (logged: 1.61 USD for 1.9 T4-hours)
  the grid costs about 9 USD, above the 8.40 left.
- Rejected, reuse of the replication grid's uniform W3/W4 models for the uniform comparators:
  the code path is the same (`resolve_bitmap` expands an int and an all-equal block map to the
  same per-layer widths), but held-out FLORES would come from runs batched over all of devtest,
  so batch composition differs (near-tie FP16 numerics) in the baseline arm of the H4
  comparison. Saving about 2.5 of 11 T4-hours on free Kaggle time does not justify that caveat.
- Launched on Kaggle at `2a7caef`.

### 2026-11-14: H4 unit change
Held-out FLORES evaluation adds one NLL job per bit map (about 9 T4-minutes, projected). The
per-sentence conversion reuses the existing profile: no new probe run. Two candidates added to
the backlog (uniform-map reuse, Modal for the ParityQuant grid).

### 2026-11-13: seeded
Log created from the savings already recorded in DECISIONS and RUN_LOG. Next pass: before the
ParityQuant 1.5B evaluation launch.
