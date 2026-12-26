# Build plan

This is an ordered task list for Claude Code. Take the first unchecked task, finish it with tests, and tick it. Each task cites the PRD requirement it implements. "GPU check" means the user has to run a notebook and paste back the output.

**31 Oct 2026 reconciliation:** software existed beyond the checked milestones in the
starting working tree. See [the repository/research review](REVIEW_2026-10-31.md).
CPU implementation checks below do not complete GPU acceptance gates. **Updated 2026-12-24:** the
audit and speed grids are complete; the ParityQuant v2 pilot (notebook 12) ran on 2026-12-25 with verdict NO-GO. No downstream
experiment is authorized by a passing unit test alone.

## M0 — Harness (weeks 1–2, Oct 26 – Nov 8)

### Project skeleton
- [x] `pyproject.toml` (package `whopays`, Python 3.11), with extras `dev`, `gpu`, `stats`, `space`. Add `requirements.lock`, `.gitignore`, Apache-2.0 `LICENSE` and `README.md` (short, no results).
- [x] `src/whopays/env.py`: `platform()` returning colab/kaggle/local, `device()` returning cuda/mps/cpu, `get_secret(name)`, `results_root()`. Tests mock each platform.
- [x] GitHub Actions workflow running ruff + pytest on CPU.
- [x] `scripts/build_notebooks.py`: builds `notebooks/*.ipynb` from `notebooks/src/*.py` (jupytext percent format) and prepends the shared setup cell (see `docs/NOTEBOOKS.md`). Add a `--bundle` flag that also builds a wheel.

### Config and results (FR-1, FR-7, FR-8)
- [x] `config.py`: a pydantic (or dataclass) `RunConfig` and `stable_hash()` over canonical JSON. Test that hashes are identical across key order and float formatting.
- [x] `io/results.py`: JSONL writer that flushes every 50 items, `done_ids()` for resume, and `to_parquet()`. Test: kill mid-run, resume, and check the final file is byte-identical to an uninterrupted run.
- [x] `io/hub_sync.py`: push and pull a run folder to a private HF dataset `Heavy-Dervish1205/whopays-results`, with a no-op when there is no token.
- [x] `run.py`: `run(job_list)` loads configs, skips finished runs, dispatches to tasks and syncs results.

### Models and tasks (FR-2, FR-6, FR-9)
- [x] `models/loader.py`: FP16 loading only (other modes come in M1). Use `torch_dtype=float16` on CUDA, float32 on CPU and float16 on MPS.
- [x] `tasks/belebele.py`: prompt template, scoring with A/B/C/D letter logits, and a gold-answer logprob. Pin the dataset revision. Include a calibrated-accuracy option.
- [x] `tasks/mgsm.py`: greedy generation, final-number extraction, and an extraction-failure flag per item.
- [x] `tasks/flores_nll.py`: per-token NLL on devtest.
- [x] `tokens/premium.py`: token premium table for 11 languages on Belebele passages.
- [x] `cli.py smoke`: 0.5B on MPS, 20 Belebele items × 2 languages, under 3 minutes on the M1.
- [x] Notebook `00_env_check` (built 2026-10-21; 4 Colab runs; all 12 checks pass on the fourth, 2026-10-21. Answers in `DECISIONS.md`).
- [x] Notebook `01_fp16_baselines` (built 2026-10-21; **K1 PASS on Kaggle T4, 2026-11-06**, commit `200cea5`; see DECISIONS 2026-11-06). **GPU check, K1 gate:** FP16 within 1 point of lm-evaluation-harness, plus measured throughput. Re-plan the compute budget if throughput is more than 2× slower than assumed.
  - [x] CPU reliability follow-up: stop on baseline errors, checkpoint consistent live
    lm-eval SQLite caches, compare the unrounded throughput ratio; regenerate notebook 01.
  - Latest Colab T4 attempt stopped in setup because the wheel form value contained
    literal quotes; tolerate pasted quotes and clarify the form hint. No K1 scores were
    produced, so the gate remains untested. `HF_TOKEN` was also absent in that attempt.
  - Subsequent attempt reached model loading, then failed on `torchvision::nms` in an
    optional vision import. No baseline items were scored. Add a text-runtime import
    probe/removal for broken torchvision; retry K1 after restarting the Colab session.
  - After removing torchvision, model import reached torchaudio and failed on a CUDA
    build mismatch (torch 13.2 versus torchaudio 13.0). Extend the probe to both optional
    companions together. K1 score agreement and throughput remain untested.
  - 31 Oct T4 run, read from the results dataset on 3 Nov: all 33 FP16 baselines for 1.5B
    finished (Belebele 900, MGSM 250, FLORES 1,012 items per language), then lm-eval died
    with CUDA OOM at 32 of 39,600 requests. K1 is untested, not failed.
  - [x] CPU fix: lm-eval per task (Belebele batch 2, MGSM batch 8); throughput prints before
    lm-eval; a rejected HF token raises. **Next GPU check:** re-run notebook 01. Finished
    runs skip, so only throughput and lm-eval execute.
  - Start-stamp estimates (not the gate figure): MGSM about 76 min against 30 assumed;
    Belebele about 30 min against 15. The gate uses summed `wall_time_s`; if it exceeds 2×,
    re-plan the compute budget before M2.
  - 2026-11-06 Kaggle T4 run: K1 PASS. Belebele mean |ours − lm-eval| 0.11 points (max 0.33),
    MGSM 0.80 (max 1.60, German). Logged throughput: Belebele 18.7 GPU-min (1.25× assumed),
    MGSM 68.1 (2.27× assumed, so `replan` is true), FLORES 7.2. The re-plan is the next task.

## M1 — Replicate + probe (weeks 3–4)
- [x] `quant/rtn.py` and `quant/fakequant.py`: group-wise asymmetric RTN with a per-layer bit map. Unit-test the reconstruction error bounds. CPU verified 2026-10-31.
- [x] `quant/gptq.py`: minimal GPTQ (Hessian from calibration activations, damping 0.01, group 128). Test it on a tiny model so that GPTQ error is below RTN error. CPU verified 2026-10-31; FR-3 GPU reference comparison remains open.
- [x] Calibration sampler: English-only and multilingual, with a seed. CPU verified 2026-10-31 on FLORES dev; replaced 2026-11-07 by 128 × 2,048-token Wikipedia windows (fourth amendment).
- [x] Loader: a fake-quant mode driven by a bit map. CPU verified 2026-10-31.
- [x] Notebook `02_replicate_uniform` (FR-3 PASS 2026-11-12; direction reproduced under the fifth amendment, 2026-11-13). **GPU check:** FR-3 is within 2% of a GPTQModel W4 checkpoint, and the per-language gap goes in the published direction.
  - [x] CPU: notebook built; `replicate.py` runs the checkpoint in an isolated venv and computes both checks; `gates.require_k1` blocks it until K1 passes. GPU evidence is absent.
  - 2026-11-06 Kaggle run (all 308 runs, 7.4 h): FR-3 FAIL against Qwen's official GPTQ-Int4,
    mean 7.5% (Russian 25.8%). Cause: 128 single FLORES sentences gave a few thousand calibration
    tokens, fewer than the widest layer's 8,960 inputs. Gap direction mixed (DECISIONS 2026-11-07).
  - [x] CPU fix (fourth amendment): 128 × 2,048-token Wikipedia calibration, GPTQModel on the same
    windows as the primary FR-3 reference, layer-by-layer GPTQ pass. All GPTQ runs re-run; FP16
    and W8 runs keep their IDs. **Next GPU check:** re-run notebook 02; FR-3 now runs first and
    stops the notebook on failure.
  - 2026-11-07 Kaggle run (`ee25c07`, 1.13 h): FR-3 FAIL against GPTQModel, mean 4.32%, max
    10.96% (Spanish); our W4 beat the reference in 7 of 11 languages. Cause: the reference ran in
    bfloat16 and saved asymmetric zeros in the lossy v1 format (DECISIONS 2026-11-07).
  - [x] CPU fix: GPTQModel pinned to FP16 and `gptq_v2`; reference run IDs moved (recipe 2); our
    W4 runs reused. **Next GPU check:** re-run notebook 02 (FR-3 about 50 min, then the grid).
  - [x] CPU (2026-11-12): the grid now runs one worker per T4 (`whopays.parallel`), so the grid
    projects to about half its single-GPU wall time; `scripts/kaggle_run.py` launches and
    collects the run from the M1. **Next GPU check:** `kaggle_run.py push 02_replicate_uniform`.
  - 2026-11-12 Modal run (`6e01035`): **FR-3 PASS**, mean 1.72% (limit 2%), max 4.75% (Spanish;
    French 4.53%, Swahili 2.50% also above 2%); ours lower than GPTQModel in 10 of 11 languages
    (DECISIONS 2026-11-12).
  - 2026-11-12 Modal replication grid (`b820e74`, 08:50–10:15 UTC) **stopped, not finished**:
    167 of 308 runs done, 6 partial, 135 not started (RUN_LOG entry 11). **Next GPU check:**
    resume the grid (finished runs skip), then the gap-direction check.
  - 2026-11-13 Modal (`4ac29ab`, $1.61): **grid complete, 308/308** (RUN_LOG entry 14). Gap
    direction **not reproduced in raw Belebele points**. W4: only ru and th are worse than en with
    English calibration, none with multilingual calibration. W3 collapses toward chance, and the
    low-resource languages hit the 25% floor. The owner must choose between raw points and a
    headroom-corrected metric (fifth amendment) before this task is ticked (DECISIONS 2026-11-13).
  - 2026-11-13: fifth amendment adopted. FLORES NLL rises significantly more than English's in
    9 of 10 languages (W4, English calibration); Belebele retention is lower for 5 of 10 languages
    and higher for none. Direction reproduced (DECISIONS 2026-11-13).
- [x] `parityquant/profile.py` and notebook `03_sensitivity_probe` (K2 PASS at 500 sentences, 2026-11-13; noise flag disclosed with disattenuation). **GPU check, K2 gate:** minimum pairwise Spearman correlation of layer-sensitivity vectors across languages ≤ 0.9.
  - [x] CPU: profile resume rejects a different code version, GPU, torch, transformers, CUDA build or model identity. K2 diversity and timing remain open.
  - [x] CPU: notebook built; `parityquant/probe.py` runs a resumable profile, decides K2 at 4 bits and reports split-half reliability. A full profile would take about 33 h, so the default is 100 sentences per language (DECISIONS 2026-11-03).
  - 2026-11-12 Kaggle run (`b820e74`) ran out of T4 memory in the first baseline pass (float32
    logits at batch 32). Fixed with a per-sequence scorer (`974c16a`); rerun on Kaggle.
  - 2026-11-12 Kaggle run (`974c16a`, about 4.0 h, about 2 h of it HF 429 waits): **K2 PASS** at the
    literal threshold, min Spearman 0.348 (te, zh) ≤ 0.9, but `noise_limited` is true (split-half
    min 0.548). Profile `probe-e537cbad92f7`, 2,464 rows (RUN_LOG entry 13). M4 is not killed.
    Left unticked: re-profile with more sentences per language before M4 allocation uses it.
  - 2026-11-13 Kaggle (`4ac29ab`, about 5.2 h): K2 PASS, min Spearman 0.420 (te, zh). The noise flag is on (es reliability 0.892 vs 0.9), but 45 of 55 pairs stay below 0.9 after disattenuation (RUN_LOG entry 15; DECISIONS 2026-11-13).

## M2 — Audit grid (weeks 5–8)
- [x] Write and commit `PREREGISTRATION.md` (dated) from PRD §Research questions and §Statistical protocol. Prospective draft amended and committed 2026-10-31, before any M2 run. Remaining H2 inference and fractional-budget comparator specifications are explicitly open in that file.
- [ ] `kv/policies.py`: full, 4-bit quantized cache, fixed 256-token eviction, behind one interface (FR-4).
  - [x] CPU (2026-11-13): 4-bit cache uses per-token HQQ groups (axis 1) and MGSM batches it;
    batch-4 equals batch-1 in fp32; `KV_QUANT_RECIPE` in quant4 run IDs (DECISIONS 2026-11-13).
    **Next GPU check:** quant4 batch 8 vs batch 1 on 16 MGSM problems (en, te), about 0.3 h.
  - [x] CPU (2026-11-14): 4-bit cache is now KIVI-4 (eighth amendment) after recipe 2 collapsed MGSM (RUN_LOG 17). T4 gate rerun PASS (RUN_LOG 18): quant4 7/16 en, equal to full.
  - [x] CPU (2026-11-14): eviction cells also batch (`tasks/mgsm._generate_evicting`); fp32 rows equal the sequential loop. The GPU check is now `modal_run.py batchgate`: full, quant4 and evict, batch 8 vs 1, 16 problems (en, te), PASS if at most 2 of 16 correctness flips per policy and language.
  - [x] Implement interface, eviction, residual-only rollback and cache storage accounting;
    CPU tests including absolute RoPE positions. Actual HQQ/T4 acceptance remains open.
- [ ] `decoding/speculative.py`: greedy draft-verify, k = 4, logging. The exactness test against plain greedy is mandatory (FR-5).
  - [x] CPU exactness, rejection/EOS/stop/boundary tests and MGSM integration. Full cache
    uses block verification; compressed caches use a labelled sequential correctness control.
  - [x] CPU: exact block verification for eviction and quantized caches, enabled per policy by `BLOCK_POLICIES`; gate code in `decoding/exactness.py`.
  - [x] Multilingual T4 exactness gate (notebook 09): FAIL in FP16 (RUN_LOG 25). Diagnosed as rounding for the full cache and eviction, unresolved for the 4-bit cache (RUN_LOG 26, 27); ninth amendment.
- [ ] `configs/` generator for the 12-cell × 2-model grid, plus job-list slices sized at ≤ 10 h each.
  - [x] CPU: `whopays.cli grid` writes the job lists; `whopays.cli plan` projects GPU-hours and writes slices from logged baselines.
  - [x] Audit cut and slices (2026-11-06): calibration and seed replication on 1.5B only (third preregistration amendment); 858 runs, about 61 projected GPU-hours; `configs/audit_slice_00`–`06`. GPTQ load time is unmeasured (DECISIONS 2026-11-06).
  - [x] Slice 0 done 2026-11-14 (RUN_LOG 19): 222 of 222 runs, 5.04 h wall on T4×2. GPTQ about 640 s per 1.5B model. Slice 1 done 2026-11-14 (RUN_LOG 20): 265 of 265, 5.12 h wall. Slices 2–6 done 2026-11-15/16 (RUN_LOG 21–23). **Audit grid complete: 858 of 858.** H1–H3 run once on the full grid 2026-11-16 (DECISIONS): H1 supported in 9 of 22 configurations, H2 supported (floor-driven in Bengali), H3 not supported. Adversarial review and `h1` fixes done 2026-12-23 (raw-points H1 added; DECISIONS). **Next:** the exactness gate, then the speed grid.
- [x] Notebooks `04_audit_grid` and `05_speed_grid` built. CPU only; each needs a K1 pass to run.
  - [x] Worker test for the speed grid (notebook 11) 2026-12-23: one worker, cache accounting stays in the timer (RUN_LOG 28).
  - [x] Speed grid, 264 runs (`grids.speed_session`): sessions 0 and 1 on Kaggle, session 2 on Modal. Done 2026-12-24 (RUN_LOG 29–31); tables, Figure 4 and draft Section 5 written.

- [x] Exploratory MGSM re-score (CPU only, after the audit). **Done 2026-12-24:** 87 of 242 contrasts pass both extractors, all losses under weight quantization; reviewed and in the paper draft (DECISIONS 2026-12-24). **2026-11-15:** second extractor built and tested (`extract_after_answer_word`); decision: report both extractors per contrast, claim only where they agree (DECISIONS 2026-11-15). **2026-12-23:** blind reader check done; answer-word is the better validated extractor for both readers, last number stays primary, reader agreement 66.7% (DECISIONS 2026-12-23). Open: `adversarial-review` before use in the paper. Original note: the primary score is lm-eval's last-number extraction, matched at K1. With FP16 weights and full cache, 22% (en) to 100% (fr, sw) of outputs hit the 256-token cap (preliminary, slice 0), often continuing past the answer ("You are an AI assistant ..."), so the last number may come from the continuation. Re-score from saved `output_text`, cut at the first answer statement or the first new prompt in any language, and report it beside the primary score, labelled exploratory. Run through `adversarial-review` before use. **2026-11-15 check:** lm-eval 0.4.13's own second filter for `mgsm_native_cot` (strict-match: the first number after the language's answer phrase, e.g. `సమాధానం (\-?[0-9\.\,]+)`; Bengali's pattern is English) cannot serve: on 1.5B FP16 full-cache outputs the phrase appears in 0–12.4% of answers (strict accuracy 0–7.6% against 0.8–61.2% primary), because it was written for few-shot prompts that show the phrase. The 256-token cap is hit by 21.6% (en) to 99.6% (fr, sw) of answers, 80% or more in eight languages. Any other cut rule is a new design written after seeing outputs: settle it with `researching-design-choices`, label it exploratory, and keep flexible-extract (the K1-validated score) primary.
- [x] Exploratory `evict_share` cell (seventh amendment): `configs/exploratory_evict_share.yaml`, 44 runs, 1.5B Belebele. Ran with audit slice 0 (RUN_LOG 19). It evicted nothing: English Belebele prompts are under 256 tokens, so every scaled budget exceeds its item's length. Uninformative; no claim uses it (DECISIONS 2026-11-14). A sub-English budget (for example 64 tokens) is backlogged and needs the owner's approval.

## M3 — Decomposition (weeks 9–10, M1 only)
- [ ] `stats/bootstrap.py`, `stats/mixed.py`, `stats/shapley.py`, `stats/oaxaca.py`, `stats/inequality.py`, each tested on synthetic planted effects (FR-10, FR-11).
  - [x] CPU estimator tests and Oaxaca group-identification guard. Complete H2 interaction
    inference before claiming FR-10: variational credible intervals do not supply BH p-values.
  - [x] H2 p-values: language-specific weight × KV Wald tests from an item-clustered binomial GEE, with BH limited to that family. The variational fit stays descriptive. GPU evidence remains absent.
- [x] `analysis.ipynb` and `report/figures.py`. CPU-tested on synthetic rows; H1-H4 tables come from `report/hypotheses.py`.
- [ ] Draft the audit preprint.
  - [x] Methods draft without results: `docs/paper1/AUDIT_DRAFT.md`. Results sections wait for M2.

## M4 — ParityQuant (weeks 11–14)
- [ ] `parityquant/allocate.py`: the minimax MILP (PuLP + CBC), the average objective, uniform and soft-max variants. Test that the budget is met exactly.
  - [x] CPU: `matched_uniform`, the sensitivity-free exact-budget comparator used when the target is not an allowed width. K3 remains open.
  - [x] CPU: `parityquant/plan.py` and `whopays.cli parityquant` solve 4 methods × 3 budgets, write job lists and compute H4; a K2 failure stops them.
  - [x] 2026-11-14, sixth amendment: sensitivities in nats per parallel sentence; H4 primary on held-out FLORES devtest (items after the probe's 500); accuracy cost on Belebele. 1.5B maps solved: `configs/parityquant_1.5B.yaml`, 18 models, 396 runs.
- [ ] Notebook `06_parityquant_eval`. **GPU check, K3 gate.**
  - [x] CPU: notebook built. Needs K1 and K2 passes, then bit maps solved locally.
  - [x] 2026-11-14, Kaggle T4×2 at `2a7caef` (RUN_LOG 16): 1.5B evaluated, 396 runs. **K3 NEGATIVE_RESULT**: minimax beats the average objective only at 3.0 bits (+1.50 nats per sentence, CI [0.06, 2.98]) and loses at 3.5 and 4.0. Per the PRD, ParityQuant is reported as a negative result. CPU check: the additive single-block model breaks in step with the number of 2-bit blocks, which also explains the Belebele collapse (DECISIONS 2026-11-14).
  - [x] 2026-11-15, owner's decision reversed: two papers. ParityQuant reopens as a method paper needing a novel method (DECISIONS 2026-11-15). The K3 negative for the original allocator stands. Next: wide research for the new method, then a new preregistration amendment before any new evaluation.
  - [x] 2026-11-14, owner's decision: ParityQuant stops here. No width-capped rerun and no 3B evaluation. It is written up as a negative result plus the NLL-versus-accuracy caution (exploratory). All further GPU time goes to the audit (M2) and the speed grid.
- [ ] ParityQuant v2 (DECISIONS 2026-11-18): layer-local minimax inside GPTQ (A+B).
  - [x] Pilot code: act-order, `calib_mix`, job list, notebook 12, decision rule (DECISIONS 2026-12-24).
  - [x] Pilot run (242 runs, Modal, one T4 per model) and verdict: NO-GO, 2026-12-25 (RUN_LOG 32, DECISIONS). Telugu's held-out NLL increase at W3 is 55.0 nats with minimax against 44.9 with the pooled baseline.
  - [x] Choose a fallback design or the mechanism paper: the layer measure check (notebook 13, RUN_LOG 33) found no passing measure, so the mechanism paper (DECISIONS 2026-12-25).
  - [x] Outline the mechanism paper from the logged tables; prior-art search; `adversarial-review` (`docs/paper2/MECHANISM_OUTLINE.md`, 2026-12-25).
  - [x] CPU: loss per token against sentence length; loss per byte and per character (2026-12-25, `docs/paper2/decisions/2026-12-25-length-and-units.md`). Length share of Telugu's gap unresolved: 0.31 [0.05, 0.55].
  - [x] Rules of runs A (act-order) and B (minimax on error × tokens) fixed before any run (`docs/paper2/decisions/2026-12-25-mechanism-runs.md`).
  - [x] Run A and B on Modal (165 runs, RUN_LOG 34): A CONFIRMED, B SUPPORTED, 2026-12-25.
  - [x] Preregister the method test of token weighting: H5, tenth amendment, 2026-12-25.
  - [x] Build H5's runs: *token_share* and *fixed_mean* arms, `flores_split: dev` with FP16 reference, `configs/method_test.yaml` (715 runs, 32 quantized models), `scripts/method_report.py`.
  - [x] Run `configs/method_test.yaml` on Modal, then `scripts/method_report.py --fetch`. 715 of 715 runs at `0af9a89` (RUN_LOG 35). **H5: NEGATIVE**, 2026-12-26: worst language +9.9 nats [7.0, 12.8], but accuracy bound −8.4 against −3, and no gain over the fixed mixes.
  - [x] Owner's decision: a second model for the mechanism paper (2026-12-26: go on if compute allows).
  - [x] Run C: models, arms and rules fixed before any run (`docs/paper2/decisions/2026-12-26-second-model.md`).
  - [ ] Run C on Kaggle: notebooks 14 (Qwen3-1.7B) and 15 (Phi-4-mini), 176 runs each; then `scripts/second_model_report.py`.
  - [x] Draft sections 3 to 5 of the mechanism paper (`docs/paper2/MECHANISM_DRAFT.md`, 2026-12-26).
  - [ ] Figures 1 to 3 of the mechanism paper, then sections 1, 2 and 6 to 9.
  - [x] CPU: `parityquant/langgptq.py` (per-language Hessians in one sequential pass, mixing, energy normalization, envelope, layer-local minimax, output Fisher), `parityquant/explore.py`, `scripts/m1_langgptq.py`; tested on the tiny model (equal mix equals pooled GPTQ).
  - [ ] M1 0.5B diagnostics (exploratory): Hessian geometry, timing split, variants, layer-band ablation. Late-block ladder done (DECISIONS 2026-11-19): act-order is the large lever. Full-model runs are not logged.
  - [x] CPU: controllability gate prepared: `configs/pq2_controllability.yaml` (88 runs), notebook 08, `parityquant/controllability.py`, thresholds fixed (te < 76.1, bn < 63.5 nats).
  - [ ] Kaggle: notebook 08. Done 2026-12-23: CONTROLLABLE for Telugu and Bengali (RUN_LOG 24, DECISIONS). Then a preregistration amendment, only if the gate passes.
- [x] ~~Optional: `parityquant/refine.py` (FR-14).~~ Dropped: K3 negative (DECISIONS 2026-11-14).
- [x] Write the ParityQuant negative-result section (confirmatory K3, exploratory 2-bit and Belebele findings), after `adversarial-review`. Draft: `docs/paper2/PARITYQUANT_NEGATIVE.md` (2026-11-15); the Belebele gap figure from the review was corrected while drafting.

## M5 — Scale + release (weeks 15–16)
- [ ] Notebook `07_scale_7b`.
  - [x] CPU: notebook built; 7B loads across T4×2. GPU run is exploratory and needs a K1 pass.
- [ ] `report/card.py` (FR-16) and `space/app.py` (FR-15).
  - [x] CPU: both exist and card tests pass. FR-15's 10-second load needs the released Parquet.
- [ ] Release checklist: every figure regenerates from released Parquet in under 10 minutes on the M1.
  - [x] CPU: `scripts/release_check.py` measures it. Needs the released Parquet to pass.
  - [x] Clean dataset built locally 2026-12-25 (`scripts/release_data.py`); the paper's tables rebuild from it alone (DECISIONS).
  - [x] Uploaded 2026-12-25 as `Heavy-Dervish1205/whopays-audit`. `scripts/release_check.py` on the published audit files: 132 s, within the limit. It does not redraw the paper's figures.
