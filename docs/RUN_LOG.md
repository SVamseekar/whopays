# Run log

This is the timeline of every GPU run and of every check whose numbers someone might cite. It runs oldest first: append new entries at the bottom. The **why** behind each result lives in `DECISIONS.md`, and task status lives in `BUILD_PLAN.md`. This file only records **what ran, where, at which commit, what it wrote to the results dataset, and what came out**.

**Rules**
- Write one entry per session, including sessions that failed, were stopped or were superseded. If a run produced no result rows, say so.
- Give times in UTC. Session times come from the run folders' `meta.json` start stamps, Kaggle's `lastRunTime` or the log's elapsed seconds. If an entry uses another source, name it.
- Copy numbers only from a logged run or from the results dataset. Never write numbers from the M1 here except as plumbing checks, and label them as such.
- To refresh the dataset snapshot at the end of this file, run `python scripts/run_inventory.py`.
- Superseded runs stay in the dataset with their own run IDs. Mark them superseded here, never delete them.

## Summary

| # | Date (UTC) | Platform | Notebook / job | Commit | Outcome | Rows written |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-10-21 | Colab T4 | 00 env check, 4 runs | `10f9bee` → `187dd94` | 12/12 checks pass on run 4 | none |
| 2 | 2026-10-28 | M1 (local) | `cli smoke` | `a9e2ae5` | plumbing check only | 2 runs (0.5B, 20 items), not results |
| 3 | ≤ 2026-10-31 | Colab T4 | 01 FP16 baselines, 3 failed setups | various | quoted wheel path; `torchvision::nms`; torchaudio CUDA mismatch | none |
| 4 | 2026-10-31 | Colab T4 | 01 FP16 baselines | wheel (unmapped) | 33 FP16 baselines done; lm-eval OOM | 33 runs |
| 5 | 2026-11-06 | Kaggle T4 | 01, first session | before `200cea5` | `platform: colab`, no `HF_TOKEN` | none |
| 6 | 2026-11-06 | Kaggle T4×2 | 01 K1 rerun | `200cea5` | **K1 PASS** | lm-eval outputs |
| 7 | 2026-11-06 | Kaggle T4×2 | 02 replication | `dd7d538` | **FR-3 FAIL** (vs official checkpoint); superseded | 297 runs |
| 8 | 2026-11-07 | Kaggle T4×2 | 02 replication | `ee25c07` | **FR-3 FAIL** (vs GPTQModel, recipe 1); reference superseded | 22 runs |
| 9 | 2026-11-12 | Modal T4 | FR-3 check | `6e01035` | **FR-3 PASS** | 11 runs |
| 10 | 2026-11-12 | Modal T4 | Belebele prefill reuse; MGSM batch-1 timings | `b820e74` | reuse exact; timings for planning | none |
| 11 | 2026-11-12 | Modal T4 | 02 replication grid | `b820e74` | **stopped after 1.4 h**; 112 done, 6 partial | 118 runs |
| 12 | 2026-11-12 | Kaggle T4×2 | 03 sensitivity probe | `b820e74` | CUDA OOM in first baseline pass | none |
| 13 | 2026-11-12 | Kaggle T4×2 | 03 sensitivity probe | `974c16a` | **K2 PASS, noise-limited** | probe profile, 2,464 rows |
| 14 | 2026-11-13 | Modal T4 ×≤10 | 02 replication grid, resumed | `4ac29ab` | **grid complete, 308/308**; gap direction not reproduced in raw points (floor effect) | 135 new runs; 286 runs pushed in one commit |
| 15 | 2026-11-13 | Kaggle T4×2 | 03 sensitivity probe, 500 sentences per language | `4ac29ab` | **K2 PASS**; flag `noise_limited` still true (es 0.892), but differences survive disattenuation | `probe-6f52db8b4007`, 2,464 rows |
| 16 | 2026-11-14 | Kaggle T4×2 | 06 ParityQuant evaluation, 1.5B | `2a7caef` | **running** | — |

## Entries

### 1. 2026-10-21, Colab T4: env check (notebook 00), runs 1–4
- Environment: Python 3.13.15, torch 2.11.0+cu130, CUDA 13.0, transformers 5.19.0, T4 (sm75, 14.6 GB).
- Run 1 (fixed in `eab7eff`): two failures. The quantized-cache crop does not rewind `cumulative_length`, and venvs could not be created because there is no ensurepip.
- Run 2 (`24052ec`): HQQ cache works and the patched crop is exact. Quanto's CUDA extension does not build. kvpress fails on an old `fire`, and GPTQModel's Marlin kernel fails on sm75.
- Run 3 (`3492f80`): GPTQModel 7.6.0 with `BACKEND.GPTQ_TORCH` loads the GPTQ-Int4 checkpoint in 31 s. kvpress fails at model load.
- Run 4 (`187dd94`): **all 12 checks pass**. Assisted generation matches greedy on 10/10 prompts. Two-pass scoring max logit difference is 0.027.
- Rows written: none. Details: DECISIONS 2026-10-21, "Env check, first Colab T4 run".

### 2. 2026-10-28 11:31, M1: `cli smoke`
- 0.5B, Belebele en and te, 20 items each, FP16, run IDs `88856f7d7524` and `1b5c168dbc55` (tag `smoke`), Python 3.11.15, torch 2.14.1.
- This is a plumbing check, not a result (CLAUDE.md: the M1 never produces table numbers).

### 3. Before 2026-10-31, Colab T4: notebook 01, three failed setups
- Attempt A: the wheel path form value held literal quotes. Fixed in `b617c50`.
- Attempt B: an optional import hit `torchvision::nms`. Fixed by a text-runtime import probe.
- Attempt C: a torchaudio CUDA build mismatch (13.2 vs 13.0). The probe now checks both companions.
- No items were scored. Exact dates were not logged. Details: BUILD_PLAN notebook 01 notes; DECISIONS 2026-10-31.

### 4. 2026-10-31 09:34–11:47, Colab T4: notebook 01
- 33 FP16 baselines for 1.5B (Belebele 900, MGSM 250, FLORES 1,012 items per language × 11 languages). Python 3.13.16, torch 2.15.0+cu132.
- `code_version` is recorded as the wheel content identity, not a commit (DECISIONS 2026-11-03, baseline provenance).
- lm-eval then hit CUDA OOM at 32 of 39,600 requests, so K1 was untested.
- These 33 runs are the FP16 reference reused by every later notebook.

### 5. 2026-11-06, Kaggle T4×2: notebook 01, first session
- The session printed `platform: colab` and then `secret HF_TOKEN not available (TimeoutException)`. Kaggle sets `COLAB_RELEASE_TAG`.
- Fixed in `200cea5`, which checks for Kaggle first. Rows written: none.

### 6. 2026-11-06, Kaggle T4×2 (one GPU used): notebook 01, K1 rerun at `200cea5`
- The 33 baselines were reused. lm-eval 0.4.13 ran on all items in about 74 min. Outputs are in `lmeval-Qwen2.5-1.5B-Instruct/` (results stamped 08:46 and 09:44 UTC).
- **K1 PASS.**
  - Belebele: mean |ours − lm-eval| 0.11 points, max 0.33 (ja), agreement 99.8%.
  - MGSM: mean 0.80 points, max 1.60 (de), agreement 98.4%.
- Throughput (GPU-minutes per 1.5B sweep): Belebele 18.7, MGSM 68.1, FLORES 7.2. MGSM is 2.27× the assumption, so a re-plan was triggered.
- Details: DECISIONS 2026-11-06.

### 7. 2026-11-06 12:40–20:01, Kaggle T4×2: notebook 02 at `dd7d538`
- 297 new runs: W3/W4 GPTQ over calibration en/multi × 3 seeds on Belebele and FLORES, W8 RTN, and Qwen's official GPTQ-Int4 (`prequant`) on FLORES.
- Session length 7.4 h.
- **FR-3 FAIL** against the official checkpoint: mean 7.5%, Russian 25.8%.
- Cause: calibration was 128 single FLORES sentences, too few tokens.
- **Superseded.** These GPTQ runs use the legacy calibration and have their own run IDs. The W8 RTN and `prequant` runs keep their IDs and are still valid.
- Details: DECISIONS 2026-11-07.

### 8. 2026-11-07 05:16–06:11, Kaggle T4×2: notebook 02 at `ee25c07`
- 22 runs: our W4 GPTQ on 128 × 2,048 Wikipedia windows, plus the GPTQModel reference (recipe 1), both on FLORES.
- Session length 1.13 h.
- **FR-3 FAIL**: mean 4.32%, max 10.96% (es). Our W4 beat the reference in 7 of 11 languages.
- Cause: the reference ran in bfloat16 and saved in v1 `gptq` format with asymmetric zeros.
- **Reference superseded.** Recipe-1 runs such as `8e8544b892fa` stay as a record. Our 11 W4 runs are reused.
- Details: DECISIONS 2026-11-07.

### 9. 2026-11-12 08:32–08:47, Modal T4: FR-3 check at `6e01035`
- 11 new GPTQModel reference runs (FP16, `gptq_v2`, recipe 2). Our W4 runs from entry 8 were reused.
- Environment: Python 3.13.18, torch 2.15.0+cu132, transformers 5.19.0.
- **FR-3 PASS**: mean 1.72% (limit 2%).
  - Above 2%: es 4.75%, fr 4.53%, sw 2.50%.
  - Ours is lower than the reference in 10 of 11 languages (bn is the exception).
- Details: DECISIONS 2026-11-12.

### 10. 2026-11-12, Modal T4: Belebele prefill reuse and MGSM batch-1 timings at `b820e74`
- Prefill reuse:
  - 300 en and 300 te items gave identical letter log-probabilities with and without reuse.
  - The same items were identical to the logged FP16 rows.
  - Wall time fell 12% in en and 31% in te.
- MGSM timings (8 problems per cell) gave planning numbers only.
  - Speculative decoding was 0.73–0.81× plain greedy.
  - The quantized cache hit the 256-token cap on all 8 te problems at 1.5B.
- Rows written: none. Details: DECISIONS 2026-11-12.

### 11. 2026-11-12 08:50–10:15, Modal T4: notebook 02 replication grid at `b820e74`
- 118 runs started, 112 finished: Belebele W4 ×66, Belebele W3 ×38, FLORES W4 ×14, all Wikipedia calibration.
- The last start stamp is 10:15:45. No later activity is in the dataset, and no Modal app is running (checked 2026-11-13).
- **The grid stopped. It did not finish.**
  - The stop cause was not logged.
  - The grid was launched attached, before `274bd85` (09:31 UTC) made Modal apps detached. A dropped connection from the M1 would end it.
- Six runs are partial, with no `DONE`. Resume finishes them: `0ca4b77238e4`, `1bf8eb84ac13`, `2fdde0dd55ed`, `64b2087b9e06`, `76044670ebc8`, `bee9e4d7c59b`.
- `configs/replication.yaml` status: 167 of 308 done, 6 partial, 135 not started.
  - Not started: all FLORES W3 (66), most FLORES W4 seeds, and the Belebele W3 multi seeds 1–2.
- BUILD_PLAN said "replication grid running on Modal" until 2026-11-13. That note was stale.

### 12. 2026-11-12, Kaggle T4×2: notebook 03 probe at `b820e74`
- Failed in the first baseline pass. `nll_batch` at batch 32 converted the full logits to float32 (4.66 GiB), which ran out of memory.
- Fixed in `974c16a` with `nll_batch_low_memory`. Rows written: none. Details: DECISIONS 2026-11-12.

### 13. 2026-11-12 09:00 – about 13:00, Kaggle T4×2: notebook 03 probe at `974c16a`
- Kernel `souramarti/whopays-runner`, status `COMPLETE`. Environment: torch 2.15.0+cu132, CUDA 13.2, transformers 5.19.0, Python 3.13.16, Tesla T4.
- Profile `probe-e537cbad92f7`: 28 blocks × bits {2, 3, 4, 8} × 11 languages × 2 halves = 2,464 rows. Settings: GPTQ, group 128, batch 32, 100 FLORES devtest sentences per language.
- **K2: PASS, noise-limited.**
  - `min_spearman` 0.348 (te, zh), limit ≤ 0.9.
  - `split_half_min` 0.548. Spearman-Brown correction gives about 0.71, which is ≤ 0.9, so `noise_limited = True`.
  - The literal gate passes. But at 100 sentences per language, the measured differences between languages cannot be separated from sampling noise.
  - I recomputed `k2_verdict` on the M1 from the dataset rows. It gives the same values.
- Time:
  - The session took about 4.0 h. Setup ended at 365 s.
  - Two HF commit rate limits (HTTP 429) each paused the job for about 1 h: one at 487 s, one at 4,691 s.
  - Blocks took about 220–300 s each, so the 28 blocks took about 1.9 h.
  - The final printed projection was 3.87 h, which includes the waits.
  - The first 429 came while the Modal grid (entry 11) was pushing to the same dataset. Both jobs counted against one HF account's commit limit.
- Log: `runs/kaggle/latest/20261113T073657Z/whopays-runner.log` (local, gitignored).

### 14. 2026-11-13 08:15–08:56 UTC (first pass) and about 11:20 UTC (rerun), Modal T4 ×≤10: notebook 02 replication grid resumed at `4ac29ab`
- Job list: the 141 unfinished runs of `configs/replication.yaml`. These were 11 chunks of whole model groups, and the quantized weights for 11 model groups were already cached on the Volume.
- First pass:
  - 131 runs done. 6 were skipped: the 6 runs that looked partial on HF had actually finished on the Volume on 2026-11-12, but were never pushed.
  - 4 runs were refused by the resume guard: `bb2d3522d696`, `6d47d388601a`, `946da8c66189`, `1eb45efe5c96`. Each had a partial folder on the Volume started at `b820e74`, so resuming at `4ac29ab` would have mixed commits within a run.
  - Those 4 folders had no `DONE`, were not on HF, and were deleted from the Volume. The rerun finished them in 53–98 s each.
- Per-run wall time: 1.82 h summed over the first pass's 131 runs, plus 0.08 h for the 4 reruns. **Modal cost: $1.61** (`modal billing report`: $1.41 + $0.19 + $0.01).
- Driver hang:
  - In both passes, the M1 driver stayed in `run_jobs.map(...)` after every chunk had returned and Modal showed 0 tasks. `push_results` therefore never started. Cause unknown.
  - Workaround: kill the driver, then call `modal_app.push_results.remote(ids)` directly. One commit uploaded 286 finished run folders from the Volume.
- Commits mixed across runs: `b820e74` (2026-11-12) and `4ac29ab`. Between them, `src/` changed only in hub sync, the probe and a probe-only scorer (`nll_batch_low_memory`). FLORES and Belebele task scoring is identical, and each run sits under a single commit.
- **Gap direction** (computed on the M1 from these logged rows):
  - Method: paired bootstrap over parallel Belebele items, 2,000 resamples, accuracy change versus FP16 minus English's change, W4/W3 averaged over 3 seeds per item. Table: `docs/paper1/figures/replication_gap_direction.csv`.
  - W8 RTN: English −0.11 points; no language differs from English.
  - W4 GPTQ, English calibration: English −3.70 points. Russian (−3.96, CI −6.67 to −1.52) and Thai (−3.48, CI −6.33 to −0.48) lose more than English. The other 8 CIs include 0.
  - W4 GPTQ, multilingual calibration: English −6.26 points. No language loses more than English; Telugu (+4.44) and Chinese (+2.56) lose less.
  - W3 GPTQ: English −44.96 (English calibration) and −47.41 (multilingual calibration) points. Bengali, Swahili and Telugu lose only 6–17 points, because their FP16 accuracy (29.9–39.8%) already sits near the 25% chance level of 4-way choice.
  - **The published direction (non-Latin-script and lower-resource languages hurt more, Marchisio et al. 2024) is not reproduced in raw accuracy points.** The low-resource languages hit the chance floor, so a raw-points gap cannot show the published direction. Any metric that corrects for headroom would be a post-hoc choice and needs a preregistration amendment (DECISIONS 2026-11-13).

### 15. 2026-11-13, Kaggle T4×2: notebook 03 probe at 500 sentences per language, `4ac29ab`
- Kernel `souramarti/whopays-runner` version 5, status `COMPLETE`. Session about 5.2 h, with 18,797 s from start to the K2 line. Blocks took about 640 s each, and the final projection was 5.12 h. No HF rate-limit waits occurred: the background upload thread committed about every 10 min.
- The log shows `secret HF_TOKEN not available (ConnectionError)` from the first secret source. The private-dataset fallback supplied the token, and the profile is complete on HF: `probe-6f52db8b4007`, 2,464 rows, all at `4ac29ab`.
- **K2: PASS.** `min_spearman` 0.420 (te, zh), limit ≤ 0.9. `split_half_min` 0.806 (es), about 0.892 after Spearman-Brown correction, so the `noise_limited` flag is still true under its rule, by 0.008.
- Corrected split-half reliability for all 11 languages: es 0.892, ru 0.899, en 0.900, ja 0.905, de 0.912, zh 0.928, th 0.948, fr 0.949, sw 0.952, bn 0.985, te 0.985 (`docs/paper2/figures/k2_probe500_reliability.csv`).
- Disattenuation (M1 analysis): each pairwise Spearman divided by the geometric mean of the two languages' reliabilities. 45 of 55 pairs stay below 0.9. Lowest: te–zh 0.44, en–te 0.50, bn–en 0.53, bn–zh 0.55, en–sw 0.56. Bengali and Telugu share a profile (0.89), as do Russian and Thai (0.91). Full matrix: `docs/paper2/figures/k2_probe500_pairwise.csv`.
- Agreement with the 100-sentence profile, Spearman per language at 4 bits: 0.86 (de, zh) to 0.97 (bn).
- Log: `runs/kaggle/03_sensitivity_probe/20261113T134448Z/whopays-runner.log` (local, gitignored).

### 16. 2026-11-14, Kaggle T4×2: notebook 06 ParityQuant evaluation, 1.5B, `2a7caef`
- Kernel `souramarti/whopays-runner` version 6, launched from the M1 with `kaggle_run.py push --ref 2a7caef`.
- Job list `configs/parityquant_1.5B.yaml` (sixth amendment): 18 quantized models, 396 runs (198 Belebele, 198 held-out FLORES devtest items after the first 500).
- Projected about 11 T4-hours, about 6 h wall (EFFICIENCY_LOG 2026-11-14).
- Outcome: complete, reached the end of the notebook. 396 of 396 runs done and on HF, plus the 22 FP16 references. Wall time 38,796 s (10.8 h); summed job time 19.69 h.
- About 10.7 of those GPU-hours were idle. Eleven HTTP 429 responses on the per-run HF commit (`run.py`, `pusher(force=True)` in the worker thread) each made a worker sleep about an hour (5 on GPU 0, 6 on GPU 1). Fix planned: bulk background commits for Kaggle grids.
- Result (confirmatory, H4 under the sixth amendment): **K3 NEGATIVE_RESULT**. Worst-language (Telugu) held-out FLORES NLL increase per sentence, minimax against the best baseline (the average objective): +1.50 nats [0.06, 2.98] at 3.0 bits, −1.89 [−2.69, −1.20] at 3.5, −2.23 [−2.70, −1.80] at 4.0. Both sensitivity-aware maps cut Telugu's increase against uniform-multi (85.4 / 56.0 / 38.4).
- Belebele accuracy (secondary): at 3.5 bits the minimax model is at chance in all 11 languages (20.9–26.0%). At 4.0 bits both allocators trail uniform by 3–11 points in the high-resource languages. The 3.5-bit minimax map has four middle blocks at 2 bits (9, 12, 13, 14); the average map has one. Under investigation (DECISIONS 2026-11-14).
- Tables: `docs/paper2/figures/parityquant_1.5B_{h4,languages,bits_to_parity}.csv` from `scripts/parity_eval.py 1.5B`.
- Log: `runs/kaggle/06_parityquant_eval/20261114T053729Z/whopays-runner.log` (local, gitignored).

### 17. 2026-11-14, Modal T4: MGSM batch gate at `22993ed`
- `modal_run.py --ref <full sha> batchgate`; Qwen2.5-1.5B, 16 MGSM problems, en and te, batch 8 against batch 1 for full, quant4 and evict. Nothing written to the results dataset. The first launch failed in the image build: Modal cannot fetch a short SHA (`git fetch ... origin 22993ed` exit 128); pass the full SHA.
- Verdict under the rule set before the run (at most 2 of 16 correctness flips per policy and language): **PASS**, 0 flips everywhere.
- Seconds per problem, batch 1 → batch 8: full 6.19 → 1.23 (en), 6.72 → 1.36 (te); quant4 11.26 → 1.59, 11.63 → 1.83; evict 4.79 → 1.09, 7.05 → 1.09.
- Identical text, batch 8 against batch 1: full 15/16 (en), 16/16 (te); evict 13/16, 15/16; quant4 0/16, 3/16.
- Correct: full 7/16 (en), 0/16 (te); evict 7/16, 1/16; **quant4 0/16 (en) at both batch sizes**. The 4-bit cache loses every English problem the full cache solves; under investigation before any audit launch.

### 18. 2026-11-14, Modal T4: MGSM batch gate rerun at `9eec962` (KIVI-4 cache)
- Same gate as entry 17 after the eighth amendment. **PASS**, 0 flips everywhere.
- quant4 now matches the full cache on correctness: 7/16 (en) and 0/16 (te), against 0/16 in entry 17. Identical text batch 8 against batch 1: quant4 12/16 (en), 11/16 (te); full 15/16, 16/16; evict 13/16, 15/16.
- Seconds per problem, batch 1 → batch 8: full 7.32 → 1.61 (en), 8.42 → 1.74 (te); quant4 7.84 → 1.72, 10.74 → 1.98; evict 5.96 → 1.35, 8.70 → 1.36. Planning numbers only.

### 19. 2026-11-14, Kaggle T4×2: notebook 04 audit slice 0 at `3f6f753`
- Kernel `souramarti/whopays-runner` version 7. Job list: `configs/audit_slice_00.yaml` (178 runs, 1.5B; 11 already done) plus `configs/exploratory_evict_share.yaml` (44 runs, seventh amendment): 222 runs.
- First run with bulk HF commits, batched MGSM eviction and the KIVI-4 cache (recipe 3).
- Projected from logged rates: about 11 T4-hours, about 6 h wall.
- Outcome: complete. 222 of 222 runs done (156 Belebele, 66 MGSM), 0 failed, 0 HF rate-limit waits, notebook reached its end; 5.04 h wall on two T4s (about 10.1 GPU-hours). torch 2.15.0+cu132, transformers 5.19.0, Tesla T4. All 222 run IDs have `DONE` on the HF dataset.
- Measured rates (1.5B, batch 8): Belebele 0.088 s per item; MGSM 1.54 s per problem. Median minutes per language run: MGSM full 6.3, quant4 7.3, evict 5.6; Belebele about 1.1–1.5. GPTQ quantization of one 1.5B model: about 640 s (four groups, 707–717 s from load to the end of the first run).
- Belebele, FP16 weights, delta against the full cache (points, 900 items per language): `quant4` within 1.1 points in all 11 languages, none significant after BH; `evict` 0.0 to −2.0 (bn −2.0, th −1.2, te −0.2), none significant.
- Fixed 256-token eviction only removes context where the prompt is longer than 256 tokens: median prompt 99 tokens (en) to 688 (te). Mean retained share: te 0.41, bn 0.55, th 0.90, sw 0.98, ru 0.99, others 1.00. In eight languages the `evict` cell is close to the full cache by construction.
- `evict_share` (exploratory) evicted nothing: its per-item budget (256 × item tokens / English item tokens) exceeds every item's own length because English prompts are under 256 tokens. Its outputs equal the full cache's in every language at FP16 and W8. The cell is uninformative at this budget (DECISIONS 2026-11-14). (Correction 2026-11-15: two items, f113cc691f-q1 and -q2, have an English prompt of 280 tokens, so they lost about 9% of their prompt in every language; predictions were unchanged at FP16 and W8. Found by an external blinded check.)
- W3 GPTQ (multilingual calibration, `evict_share`): 23.8–33.6% in all 11 languages, at the 25% chance level.
- W4 GPTQ (English calibration): seed 0 versus seed 1 full-cache accuracy differs by up to 4.9 points (ja 56.4 vs 61.3), as large as many KV-policy deltas.
- MGSM at FP16: bn 5.2%, sw 2.8%, te 0.8% with the full cache, near the floor, so MGSM deltas in those languages carry little information.
- No hypothesis is tested on this slice; H1–H3 are run once the preregistered cells are complete. Interim table: `docs/paper1/figures/audit_interim_slice00_langconfig.csv`.

### 20. 2026-11-14, Kaggle T4×2: notebook 04 audit slice 1 at `a3af608`
- Kernel `souramarti/whopays-runner` version 8. Job list: `configs/audit_slice_01.yaml` (265 runs: 232 Belebele, 33 MGSM, 1.5B).
- Projected from slice 0's logged rates: about 10.1 GPU-hours, about 5 h wall.
- Queued on Kaggle for about 2.7 h (launched about 13:30 UTC, running from 16:13 UTC); the cause is not visible from the CLI (GPU availability or weekly quota).
- Outcome: complete. 265 of 265 runs done (232 Belebele, 33 MGSM; 77 were already done), 0 failed, 0 HF rate-limit waits, notebook reached its end, 5.12 h wall. All 265 have `DONE` on HF. GPTQ: 744–789 s from model load to the end of the first run, eight 1.5B models (about 650 s of quantization each).
- Belebele, KV policy against the same quantized model's full cache (points, per seed): every delta is within ±2.6 in all 11 languages. Eviction is negative in th (−0.1 to −2.2) and mostly in bn (to −2.6), the two languages it actually truncates besides te (RUN_LOG 19). `quant4` shows no consistent sign.
- W4 GPTQ full-cache seed range over three seeds: 0.9–4.9 points per language (English calibration), 0.8–4.0 (multilingual). This is larger than every KV-policy delta, so KV contrasts must stay paired within one quantized model.
- W4 calibration language (three seeds each, full cache): multilingual calibration lowers en (70.3–74.0 against 73.8–76.6) and raises ru (64.6–66.0 against 62.8–63.9). Exploratory; not tested.
- W3 GPTQ, English calibration: 20.3–42.1%, at or near the 25% chance level except English and Chinese at some seeds; English seed range 15.2 points. Floor-limited.
- MGSM, W4 multilingual calibration, seed 0, full cache: en 46.4% against 61.2% at FP16 (−14.8), es −15.2, zh −19.6, against −5 to −8 points on Belebele for the same weights. Generation degrades more than multiple choice under W4.
- No hypothesis tested (3B and the remaining 1.5B cells are not done). Interim per-cell table: `docs/paper1/figures/audit_interim_slices00-01_accuracy.csv`.
- Dataset snapshot not refreshed: `run_inventory.py` downloads every run's files and hit HF read 429s; the DONE count comes from one `list_repo_files` call instead.

### 21. 2026-11-15, Kaggle T4×2: notebook 04 audit slice 2
- Job list: `configs/audit_slice_02.yaml` (190 runs: 1.5B Belebele 118 and MGSM 33; first 3B runs, Belebele 33 and MGSM 6).
- Projected about 10.3 GPU-hours with 3B at the planning assumption of 2× the 1.5B rate; 3B GPTQ time unmeasured.
- Outcome: complete at `e31b9d3`. 190 of 190 runs done (157 new: 118 Belebele, 39 MGSM), 0 failed, 0 HF rate-limit waits, notebook reached its end, 4.65 h wall. All on HF.
- First measured 3B rates (FP16): Belebele 0.152 s per item, 1.79× the 1.5B rate (by cache: full 1.32×, quant4 1.53×, evict 1.81×); MGSM full cache 1.22× the 1.5B rate on the same six languages (en, de, fr, es, ru, zh). The PRD's 2× planning factor was too high. 3B GPTQ time is still unmeasured (this slice had no 3B GPTQ model).
- Slices 03–06 re-projected from these rates: 6.2, 6.3–6.9, 6.5–7.2 and 1.3–1.7 GPU-hours (range over a 3B GPTQ time of 650–1950 s), against about 10 each as planned. They are merged into two sessions, 03+04 and 05+06 (DECISIONS 2026-11-15).
- 3B FP16 Belebele, full cache: en 87.1, de 81.8, fr 82.0, es 81.0, ru 80.8, zh 84.4, ja 76.2, th 74.7, bn 58.9, sw 37.3, te 38.0. `quant4` within 0.4 points everywhere. `evict`: bn −9.0, th −3.3, te −2.1, others 0.0 to −0.4. The eviction cost in Bengali is much larger than at 1.5B (−2.0), where Bengali sits nearer the floor (39.8). Unpaired-significance not yet computed; descriptive.

### 22. 2026-11-15, Kaggle T4×2: notebook 04 audit slices 3 and 4 combined
- Job lists: `configs/audit_slice_03.yaml` + `configs/audit_slice_04.yaml`, 144 runs, all 3B (FP16, W8 RTN, W4 GPTQ multilingual seed 0). First 3B GPTQ timing.
- Projected 12.9 GPU-hours at a pessimistic 3B GPTQ time of 1950 s; about 7.5 h wall on the busier GPU (groups 5.4 h; 4.1 + 3.4 h).
- Kaggle quota at launch (owner's screenshot of the settings page, 2026-11-15 about 02:40 UTC): 15 h 4 min of 30 h GPU left this week. Slices 0–2 used about 14.8 h of session time since Saturday, so the reset falls at or before slice 0 (Saturday); the owner thinks it may be today (2026-11-15) and will confirm. Reset day unconfirmed. Kaggle counts session hours, not GPU-hours: T4×2 costs the same as one T4. Budget: slices 03+04 about 7.5–8 h, then 05+06 about 6 h, leaving about 1 h; the speed grid waits for the next reset.
- Outcome: complete at `1cfa018`. 144 of 144 runs done (66 Belebele, 78 MGSM), 0 failed, 0 HF rate-limit waits, notebook reached its end, 7.75 h wall (13.46 summed GPU-hours against 12.9 projected).
- 3B GPTQ (W4, multilingual, seed 0): 1417 s from model load to the end of the first run, so about 1250–1300 s of quantization, about 2× the 1.5B time. 3B rates over slices 2–4: Belebele 0.148 s per item, MGSM 1.94 s per problem.
- Within-model KV contrasts (`kv_within_model_table`, slices 0–4): 5 of 506 survive Benjamini–Hochberg, all 3B Belebele eviction: Bengali −9.0 (FP16), −9.2 (W8), −7.2 (W4); Thai −3.3 (FP16), −3.0 (W8). Bengali keeps 50% of its prompt, Thai 86%.
- 3B Belebele, full cache: FP16 en 87.1 … te 38.0 (RUN_LOG 21); W8 within 0.7 points of FP16 in every language; W4 (multilingual, seed 0) 2.3–4.0 points lower in ten languages and +0.9 in Telugu.
- 3B MGSM FP16 full cache: en 52.0, de 55.6, fr 50.0, es 44.4, ru 47.2, zh 67.2, ja 38.0, th 30.0, bn 12.4, sw 4.8, te 4.0. English is below 1.5B's 61.2 while every other language is higher, and 52% of 3B English answers hit the 256-token cap against 22% at 1.5B. This points at the last-number extractor reading run-on text (DECISIONS 2026-11-15), not at an English regression; the MGSM re-score must precede any MGSM claim. W4 3B MGSM en 31.6 with 86% cap hits.
- Interim table: `docs/paper1/figures/audit_interim_kv_within_model.csv` (refreshed).

### 23. 2026-11-15, Kaggle T4×2: notebook 04 audit slices 5 and 6 combined
- Job lists: `configs/audit_slice_05.yaml` + `configs/audit_slice_06.yaml`, 81 runs, all 3B (W4 multilingual seed 0 remainder, W3 multilingual seed 0). Last audit session.
- Projected about 8 GPU-hours; the busier GPU carries the W3 group, about 5.7 h with a 3B GPTQ time of about 1300 s. Kaggle quota left before launch: about 7.3 h (15 h 4 min minus slices 3+4).
- Outcome: complete at `5bf9e69`. 81 of 81 runs done (33 Belebele, 48 MGSM), 0 failed, 0 HF rate-limit waits, notebook reached its end, 5.86 h wall (8.15 summed GPU-hours against about 8 projected). 3B W3 GPTQ: 1987 s from model load to the end of the first run; 3B W4: 1429 s. **The audit grid is complete: 858 of 858 runs have `DONE` on HF.**

### 24. 2026-12-23, Kaggle T4×2: notebook 08 ParityQuant v2 controllability gate
- Job list: `configs/pq2_controllability.yaml`, 88 runs, 1.5B W3 GPTQ with Telugu-only and Bengali-only calibration, seeds 0–1, at `c917d2e`. Kernel version 12.
- Projected about 1.1 h wall (EFFICIENCY_LOG 2026-11-18). None of the 88 runs existed on HF before launch.
- Outcome: complete. 88 of 88 runs done, 0 failed, all on HF; notebook reached its end; 1.22 h wall by the poller (09:28 to 10:42 IST), 2.16 summed GPU-hours. **Gate: CONTROLLABLE for Telugu and Bengali** (exploratory; DECISIONS 2026-12-23).
- Kaggle's image moved to **torch 2.16.0+cu132**. The multilingual comparison runs used 2.15.0+cu132.
- Log: `runs/kaggle/08_pq2_controllability/20261223T051202Z/`.

### 25. 2026-12-23, Kaggle T4×2: notebook 09 exactness gate and GPTQ identity check
- At `745608e`, kernel version 13; torch 2.16.0+cu132, transformers 5.19.0, Tesla T4 ×2; about 2.2 h. Log: `runs/kaggle/09_exactness_and_gptq_check/20261223T081551Z/`.
- **Exactness gate: FAIL.** Outputs identical to plain greedy: full cache 93 of 110 prompts, 4-bit cache 91 of 110, eviction 95 of 110. German (full, 4-bit), French (full), Russian (4-bit, eviction) and Bengali (eviction) were 10 of 10. The uncompressed full cache fails about as often as the compressed ones, so compressed-block replay is not the only cause. Rounding differences in FP16 between block and one-token forwards at near-tied tokens are the leading hypothesis; the gate did not log logit margins, so this is untested. The speed grid stays blocked and `COMPRESSED_BLOCK_VERIFIED` stays False.
- **GPTQ identity: PASS.** The faster pass gives the logged digests at W4 (`84daa482...`) and W3 (`0e7de015...`), although torch changed from 2.15.0 to 2.16.0.
- **Batched Belebele against logged batch 1** (900 items each; changed predictions; accuracy logged/new; seconds logged/new): W4 en 0, 70.33/70.33, 47.6/24.9; th 2, 54.33/54.33, 54.5/59.1; te 5, 29.00/29.22, 117.8/171.4. W3 en 4, 27.33/27.56, 60.1/24.5; th 6, 23.78/23.44, 54.0/58.2; te 6, 24.11/23.89, 112.4/168.5. Faster for English only.

### 26. 2026-12-23, Kaggle T4×2: notebook 10, why the exactness gate failed
- At `c7ad8d1`, kernel version 14; torch 2.16.0+cu132, Tesla T4 ×2; queued 25 min, then about 2.3 h. Log: `runs/kaggle/10_exactness_margins/20261223T112216Z/`; rows on HF in `exactness-margins-Qwen2.5-1.5B-Instruct-{fp16,fp32}/`.
- **Cause by the rule fixed before launch (DECISIONS 2026-12-23): full cache ROUNDING, eviction ROUNDING, 4-bit cache BUG.** The notebook 09 FAIL stands.
- **FP32:** speculative output equals plain greedy on 110 of 110 prompts under every policy. Largest change of a top-two gap, in logits: full 0.00026, eviction 0.00024, 4-bit 0.0248 (4 of 28,160 positions above the 0.01 limit).
- **FP16:** the notebook 09 counts repeat (93, 91 and 95 of 110 exact). At all 51 divergences the rival token is the runner-up and its gap is at most 0.031 logits. The stock Transformers forward, without our decoding code, picks a different token than the one-token path on 19 of 110 prompts.

### 27. 2026-12-23, Modal T4 ×2: 4-bit cache exactness in FP64, with an FP32 control
- At `0c0ce96`; torch 2.15.0+cu132; 30 prompts (en, th, bn), 7,680 positions per precision. Modal preempted the FP64 container once and restarted it. Cost: $1.00. Rows on HF in `exactness-margins-qcheck-Qwen2.5-1.5B-Instruct-{fp32,fp64}/`.
- **Verdict by the rule fixed before launch (DECISIONS 2026-12-23): UNRESOLVED.** The largest FP64 change of a top-two gap is 0.000278 logits, above the ROUNDING limit of 0.0001 and below the BUG limit of 0.01.
- **FP32 control:** informative. Its largest change is 0.0248, as on Kaggle (RUN_LOG 26); 4 positions exceed 0.01 and 545 exceed 0.0001.
- **FP64:** no position exceeds 0.001 and 10 exceed 0.0001. No prompt diverged in either precision.
- **Flaw in the test, found afterwards:** `kv.policies.fake_quant` computes in FP32 whatever the model precision, so the 4-bit rounding step was never in FP64. This may explain the remaining change; it was not tested.

### 28. 2026-12-23, Kaggle T4×2: notebook 11, one worker or two for the speed grid
- At `b8c4a51`, kernel version 15; torch 2.16.0+cu132, Tesla T4 ×2; queued about 25 min, then 1.26 h by the poller. 601 rows on HF in `worker-timing-Qwen2.5-1.5B-Instruct/`. Log: `runs/kaggle/11_worker_timing/20261223T143721Z/`. Outputs were the same in every phase.
- **Verdict by the rule fixed before launch (DECISIONS 2026-12-23): ONE worker.** Largest change of any cell's wall time, against a 5% limit: alone repeated 6.2% (GPU 1, eviction with draft, Thai), both GPUs timing 2.5%, the other GPU quantizing 5.3% (4-bit cache, Telugu), GPU 1 against GPU 0 3.9%.
- The failure is mostly the machine's own drift between repeats. Two GPUs timing at once stayed inside the limit. The first GPTQ pass of the neighbour covered most of its phase; a second one was starting when the timed cells ended.
- **Cache accounting:** at most 0.95% of wall time (full cache with draft; 0.97 ms per target call), under the 1% limit, so it stays in the timed section. Estimates run from -0.2% to 0.95%, so they are near the noise.
- **Warm-up:** the first generation after a load took 10 to 13% longer than its repeat (7 processes).
- **Exploratory, 5 items in 3 languages, not a result:** speculative decoding halved target calls (for example Thai full cache 256 to 132) but took longer: mean 8.83 s against 5.31 s per item with the full cache, 10.73 against 6.41 with eviction.

### 29. 2026-12-23/24, Kaggle T4×2, one worker: speed grid session 0
- Notebook 05, `SESSION = 0`: 1.5B FP16 and W8, 110 runs, at `ab183e4`, kernel version 16; torch 2.16.0+cu132, transformers 5.19.0, Tesla T4. Queued 30 min, then 9.0 h by the poller against about 7.0 projected. Log: `runs/kaggle/05_speed_grid/20261224T001303Z/`.
- Outcome: complete. 110 of 110 `DONE` on HF, 3,300 rows, 0 failed. Every speculative run used block verification.
- **Interim, no hypothesis verdict (154 runs open): speculative decoding is slower in every language and cell.** Plain time divided by draft-on time is 0.558 to 0.632 over 44 language cells. The draft is accepted often and target calls fall by almost half, but the wall time rises.
- Agreement of speculative with plain output text: FP16 291 of 330 (full) and 293 of 330 (eviction); W8 302 and 302 of 330.
- FP16, full cache, 30 items per language:

| Language | Plain s | Draft on s | Speedup | Acceptance | Tokens per target call | Same output |
| --- | --- | --- | --- | --- | --- | --- |
| en | 159.0 | 265.1 | 0.600 | 0.722 | 1.925 | 28 of 30 |
| de | 233.7 | 411.6 | 0.568 | 0.667 | 1.822 | 29 of 30 |
| fr | 251.6 | 441.8 | 0.569 | 0.667 | 1.817 | 26 of 30 |
| es | 190.5 | 336.2 | 0.567 | 0.658 | 1.806 | 26 of 30 |
| ru | 228.6 | 391.8 | 0.583 | 0.687 | 1.864 | 23 of 30 |
| zh | 199.6 | 337.7 | 0.591 | 0.696 | 1.879 | 28 of 30 |
| ja | 233.1 | 416.7 | 0.560 | 0.662 | 1.812 | 23 of 30 |
| th | 250.9 | 410.1 | 0.612 | 0.736 | 1.956 | 26 of 30 |
| bn | 250.5 | 405.1 | 0.618 | 0.743 | 1.971 | 28 of 30 |
| sw | 245.7 | 391.2 | 0.628 | 0.765 | 2.018 | 26 of 30 |
| te | 166.2 | 267.9 | 0.620 | 0.742 | 1.962 | 28 of 30 |

- **Read with care:** most outputs in seven or more languages hit the 256-token cap (FP16 full: 0.20 of items in English, 1.00 in French and Thai), so seconds per item are capped times, not times to an answer.

### 30. 2026-12-24, Kaggle T4×2, one worker: speed grid session 1
- Notebook 05, `SESSION = 1`: 1.5B W4 and W3 GPTQ, 110 runs, at `ab183e4`, kernel version 17; torch 2.16.0+cu132, transformers 5.19.0, Tesla T4. First run started 00:19:57 UTC, last 11:07:40; 11.0 h by the log, close to the 12 h session limit. Log: `runs/kaggle/05_speed_grid/20261224T112231Z/`. The first fetches returned HTTP 429 from Kaggle.
- Outcome: complete. 110 of 110 `DONE` on HF, 3,300 rows, no run restarted, all speculative runs with block verification.

### 31. 2026-12-24, Modal, two T4s: speed grid session 2
- 3B FP16 and W4 GPTQ, full cache, 44 runs, at `ab183e4`, app `ap-qbxQ6mbaJmj7sdXnd28FvO`; torch 2.16.0+cu132, transformers 5.19.0. First run started 04:16:02 UTC, last 07:07:30. Cost 3.75 USD (`modal billing report`), against about 7 projected. Log: `runs/modal/speed_session2.log`.
- Outcome: complete. 44 of 44 `DONE` on HF, 1,320 rows, 0 failed, no container restart. Worker heartbeats failed at 04:56:00 and 05:35:32 UTC. The first falls inside the W4 German run with the draft: 12 of its 30 problems took more than 10% longer per target call than the run's median. Plain W4 time per token moved from about 50 to 45 ms during the session.

**Speed grid complete, 264 of 264.** Speculative decoding is slower in all 110 language cells (plain over speculative time 0.515 to 0.728), exploratory. Tables with all languages: `docs/paper1/figures/speed_speculative.csv`, `speed_cache.csv`, `speed_h1.csv`; verdict and limits in DECISIONS 2026-12-24.

### 32. 2026-12-25, Modal, one T4 per model: ParityQuant v2 pilot
- `configs/pq2_pilot.yaml`: 1.5B, act-order GPTQ, W3 *pooled*, *energy* and *minimax* at seeds 0–2, W4 *pooled* and *minimax* at seed 0; 11 models, 242 runs (Belebele and FLORES), at `a30431c`; torch 2.15.0+cu132, transformers 5.19.0, Tesla T4. First run started 04:29:21 UTC, last 05:52:10. Apps `ap-vYK5ItuUso2Agfy1vbLCJb` (first model) and `ap-i8pq6G0yBtz3b4eSIiYGGM` (other ten). Cost 3.96 USD including the uploads (`modal billing report` on the same day, which may still rise), against about 5.5 projected. Logs: `runs/modal/pq2_first.log`, `runs/modal/pq2_rest.log`.
- Outcome: complete, 242 of 242 `DONE` on HF, 0 failed. One container was preempted and restarted; one heartbeat warning. Solve time per W3 model: 109–113 s *pooled*, 185–216 s *energy*, 728–741 s *minimax*; forward passes 331–392 s.
- Both drivers hung after printing `evaluate: 0 chunks`, before the upload. The results were pushed with `push_results` directly. `scripts/modal_run.py` now skips an empty phase (`0807844`); not yet confirmed on a run.
- Verdict: **NO-GO** (DECISIONS 2026-12-25). Tables: `docs/paper2/figures/pq2_pilot_*.csv`, written by `scripts/pq2_pilot_report.py`.

### 33. 2026-12-25, Kaggle, CPU only: per-layer measures on the pilot's W3 models
- Notebook 13 at `af84c4f`, kernel version 18; torch 2.16.0+cu132 on CPU, transformers 5.19.0, no GPU quota used. Weights of the six W3 *energy* and *minimax* models came from a private HF repository. Four rounds per seed, 06:37 to 09:33 UTC, 15 to 17 minutes per round; 3.3 h by the log against the 10 h limit.
- Outcome: complete. 12 files, 51,744 rows (6 models, 11 languages, 4 windows, 196 layers), no missing values. As a check, the relative error recomputed here correlates at 0.99 with the one logged during quantization (ratio 0.89 to 1.08; other text windows).
- Verdict: **no measure passes** (`docs/paper2/decisions/2026-12-25-layer-measure-check.md`, DECISIONS). The rows are kept locally in `runs/kaggle/13_layer_measures/20261225T093459Z/`, not on HF.

### 34. 2026-12-25, Modal, up to ten T4s: mechanism runs A and B
- `configs/mechanism.yaml`: 1.5B, W3, equal multilingual calibration, seeds 3 to 5; *plain*, *pooled*, *energy*, *minimax* and *minimax_tokens*; 15 models, 165 FLORES runs, at `7ea5838`; torch 2.15.0+cu132, transformers 5.19.0, Tesla T4. App `ap-kqhG3NrmeZDTczx1N45AIU`, 12:03 to 12:54 UTC. Cost 3.38 USD (`modal billing report` on the same day, which may still rise), against 3.4 projected. Log: `runs/modal/mechanism.log`.
- Outcome: complete, 165 of 165 `DONE` on HF, 0 failed. Solve time per model: 109–128 s *plain* and *pooled*, 190–228 s *energy*, 721–931 s for both minimax arms.
- The driver printed `evaluate: 0 chunks`, uploaded in one commit and ended by itself. This confirms the fix of `0807844`.
- Verdicts: run A **CONFIRMED**, run B **SUPPORTED** (`docs/paper2/decisions/2026-12-25-mechanism-runs.md`).

### 35. 2026-12-25, Modal, Tesla T4: H5, the preregistered method test
- `configs/method_test.yaml`: 1.5B, W3, act-order; *pooled*, *token_share*, *fixed_mean* and *minimax_tokens* at seeds 6 to 13; 32 models, 715 runs (FLORES dev with FP16 reference, Belebele), all at `0af9a89`; torch 2.15.0+cu132, transformers 5.19.0. First run started 13:10:15 UTC, last 15:07:34; last upload 15:16:05. Cost 10.37 USD (`modal billing report`, app `ap-jgLTMGypX1rQqYorH1V56y`, matched to this grid by size and date), against about 12 projected.
- Outcome: complete, 715 of 715 `DONE` on HF, ingested on 2026-12-26. One run was started twice. No driver log was found in `runs/modal/`, so the wave count and any warnings are not recorded.
- The first `method_report.py --fetch` fetched nothing and reported all runs missing: `pull_runs` found no token and only logged it at info level. The script now uses the cached login and stops with a message. No score had been read.
- Verdict: **NEGATIVE** (`docs/paper2/decisions/2026-12-26-h5-method-test.md`). Output: `runs/modal/method_test_report.txt`.

## Results dataset snapshot (2026-11-13)

Superseded: on 2026-12-23 the dataset holds `DONE` for all 858 audit and 308 replication runs, and none of the speed runs. On 2026-12-24 all 264 speed runs are done too (the plan dropped from 308 with the ninth amendment).


`Heavy-Dervish1205/whopays-results` (refreshed after entry 14): 618 run folders, 618 with `DONE`, plus `lmeval-Qwen2.5-1.5B-Instruct/` and `probe-e537cbad92f7/`. Generated by `python scripts/run_inventory.py`.

| First start (UTC) | Last start (UTC) | Platform | Commit | Runs | Done | Cells |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-10-28T11:31 | 11:32 | local | `a9e2ae5` | 2 | 2 | 0.5B belebele fp16 ×2 |
| 2026-10-31T09:34 | 11:47 | colab | `wheel:s` | 33 | 33 | 1.5B belebele fp16 ×11; 1.5B flores_nll fp16 ×11; 1.5B mgsm fp16 ×11 |
| 2026-11-06T12:40 | 20:01 | kaggle | `dd7d538` | 297 | 297 | 1.5B belebele w3_gptq ×66; 1.5B belebele w4_gptq ×66; 1.5B belebele w8_rtn ×11; 1.5B flores_nll prequant ×11; 1.5B flores_nll w3_gptq ×66; 1.5B flores_nll w4_gptq ×66; 1.5B flores_nll w8_rtn ×11 |
| 2026-11-07T05:16 | 06:11 | kaggle | `ee25c07` | 22 | 22 | 1.5B flores_nll w4_gptq wikipedia_128x2048 ×11; 1.5B flores_nll w4_gptqmodel wikipedia_128x2048 ×11 |
| 2026-11-12T08:32 | 08:47 | modal | `6e01035` | 11 | 11 | 1.5B flores_nll w4_gptqmodel wikipedia_128x2048 ×11 |
| 2026-11-12T08:50 | 10:15 | modal | `b820e74` | 118 | 118 | 1.5B belebele w3_gptq wikipedia_128x2048 ×38; 1.5B belebele w4_gptq wikipedia_128x2048 ×66; 1.5B flores_nll w4_gptq wikipedia_128x2048 ×14 |
| 2026-11-13T08:15 | 08:56 | modal | `4ac29ab` | 135 | 135 | 1.5B belebele w3_gptq wikipedia_128x2048 ×28; 1.5B flores_nll w3_gptq wikipedia_128x2048 ×66; 1.5B flores_nll w4_gptq wikipedia_128x2048 ×41 | 

| Job list | Runs | Done | Partial | Not started |
| --- | --- | --- | --- | --- |
| `configs/replication.yaml` | 308 | 308 | 0 | 0 |
| `configs/audit.yaml` | 858 | 165 | 0 | 693 |
| `configs/speed.yaml` | 308 | 0 | 0 | 308 |

The audit's 165 done runs are Belebele full-cache cells shared with the replication grid.

## Open items (2026-11-13)
- Replication gap direction: resolved by the fifth amendment. It is reproduced on FLORES NLL in 9 of 10 languages and on Belebele retention in 5 of 10 (no new GPU runs; DECISIONS 2026-11-13).
- Modal driver hangs after `run_jobs.map` returns. Likely cause found 2026-12-25: `map` over an empty phase. Skipped since `0807844`; confirmed in entry 34. Closed.
- K2: passed at 500 sentences per language (entry 15). The global noise flag is still on by 0.008, but the pairwise differences survive disattenuation.
- HF uploads: fixed 2026-11-13 for Modal (one commit at the end). Kaggle grids still committed once per run and lost about 10.7 GPU-hours to HTTP 429 in entry 16; fixed 2026-11-14 with bulk commits from the parent every 15 minutes.
