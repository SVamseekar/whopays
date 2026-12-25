# WhoPays + ParityQuant preregistration

Draft date: 2026-10-22. Amended: 2026-10-31, 2026-11-03 (twice). Status: prospective protocol;
the original file was uncommitted at this review. Registration requires a recorded commit
before M2 execution; this file's existence alone is not evidence of registration.
Source of truth: docs/PRD.md and the dated decisions log. This document contains
hypotheses and planned thresholds, not measured results.

## Scope

Qwen2.5-Instruct 1.5B and 3B; 0.5B draft. Languages: en, de, fr, es, ru, zh,
ja, th, bn, sw, te. Belebele is the primary quality outcome; MGSM provides
generation quality and speed; FLORES dev supplies calibration only and devtest
supplies held-out NLL and sensitivity measurements.

Quality: FP16, W8 RTN, W4 GPTQ, W3 GPTQ crossed with full, quant4 and
256-token eviction caches. W4/W3 use English and multilingual calibration with
three subsample seeds. Speed compares speculative off/on with four draft tokens
on the fixed first 30 MGSM items per language. Greedy token identity is mandatory.

## Confirmatory hypotheses

- H1: language gaps grow with token premium and lower FP16 accuracy. Falsified
  when both Spearman correlation confidence intervals include zero.
- H2: at least one pairwise interaction is nonzero after Benjamini–Hochberg
  correction; weight precision × fixed-budget eviction is the leading candidate.
- H3: endowment explains less than half of the gap for at least three non-Latin
  languages. Report signed components; shares are undefined for zero total gaps.
- H4: minimax allocation improves worst-language degradation at equal average
  bits (3.0, 3.5, 4.0), with mean accuracy cost no greater than one percentage
  point. Falsified if improvement intervals include zero at two or more budgets.

## Analysis

Report changes against FP16 on identical items with paired 95% bootstrap
intervals using 2,000 resamples; preserve item pairing across parallel languages
and compared configurations. Report calibration seed spread separately; do not
count seed repetitions as independent questions. Correct language × configuration
comparisons with Benjamini–Hochberg at q=0.05.

Fit mixed-effects logistic regression `correct ~ W*K*language + (1|item)`.
Use all eight cells of each binary factorial sub-grid for Shapley attribution,
and report pairwise interaction residuals. Missing cells are an analysis error.
Oaxaca–Blinder uses pooled reference coefficients with token count, item length,
and FP16 gold log-probability; report descriptive endowment and treatment
components with paired bootstrap intervals and disclose rank deficiencies.

Report worst-language degradation, max–min spread, Gini and Atkinson (epsilon=1).
Nonnegative-index conventions and treatment of improvements must be disclosed.
ParityQuant compares minimax, average objective, uniform and multilingual
calibration baselines at matching parameter-weighted bit budgets. A null result
is publishable. Other analyses, refinements and 7B confirmation are exploratory.

## Gates and integrity

Apply K1–K4 exactly as specified in docs/PRD.md. No M2 execution before K1
validation and the preregistration commit. Never treat local CPU/MPS checks as
research measurements. Store item-level results, stable config hashes, code and
library versions, GPU identity and resume metadata. Report theoretical weight
storage separately from measured memory and speed. Protocol amendments must be
dated, committed, justified and distinguished from this original protocol.

## Amendment — 2026-10-31, before research results

Exclude script from English-versus-language Oaxaca fits, and reject any design whose
covariate span contains the language-group indicator. In those comparisons, differing
scripts identify group exactly, making pooled least squares fit both group means and
forcing the treatment residual to zero. This is an identification failure, not evidence
against H3. H3 and its threshold remain unchanged; script analyses require a separate
exploratory specification across languages. The implementation now rejects such designs.

Two specifications still need resolution before the relevant analyses: the current
variational mixed logistic implementation yields credible intervals, not the frequentist
interaction p-values required for H2/BH; a uniform baseline cannot express a fractional
average bit budget, so the sensitivity-independent matched-budget comparator must be
defined before H4 evaluation. Neither requirement is considered complete in this
31 Oct amendment. Both are specified by the 3 Nov amendment below.

## Amendment — 2026-11-03, before research results

H2's confirmatory family is one test per language of the weight × KV interaction
on the logit of item correctness. The mean formula remains
`correct ~ W * K * language`. Item dependence uses a binomial GEE with an
independence working correlation and the Mancl–DeRouen bias-reduced covariance
clustered by item. The contrast in language l is
logit(W=1,K=1,l) − logit(W=1,K=0,l) − logit(W=0,K=1,l) + logit(W=0,K=0,l).
Two-sided p-values use a t reference with degrees of freedom equal to the number
of items minus one. Benjamini–Hochberg at q=0.05 applies to this family only.
If any of the four cells in a language has no outcome variation, the logit
interaction is undefined and the analysis stops; that language is not dropped.
The variational random-intercept fit stays a descriptive conditional summary and
is not an input to BH.

This is the population-averaged logit interaction, not the conditional
coefficient of `correct ~ W*K*language + (1|item)`. The pinned statsmodels
release has no frequentist likelihood for that binomial GLMM. Its conditional
logit, the fixed-item-intercept alternative, did not return a covariance on this
saturated within-item design. The substitution is declared here, before any M2
result is analysed. A later frequentist GLMM likelihood can replace the GEE
p-values only by a further dated amendment.

H4's sensitivity-independent comparator is `matched_uniform`. Among assignments
that meet the exact parameter-weighted bit budget, it minimises the
parameter-weighted mean squared deviation of layer widths from the target
average. Ties break toward higher widths on earlier layers. The objective does
not read sensitivities. Uniform remains the comparator when the target is an
allowed width. At 3.5 bits, uniform is undefined and `matched_uniform` is the
baseline. Minimax, average and softmax remain the sensitivity-using objectives.

## Second amendment — 2026-11-03, before research results

No quantized, KV or speculative result exists; the results dataset holds FP16 baselines and
two labelled smoke runs only. These specify points the protocol above left open.

**Grid.** The PRD's "12 quality cells × 2 models, extra seeds on Belebele" is operationalized:
MGSM runs the 12 cells at multilingual calibration, seed 0. Calibration language and the three
seeds replicate on Belebele only. The speed grid runs those 12 cells draft off and on for 1.5B
(24 cells). 3B runs FP16 and W4 with a full cache, draft off and on (4 cells).

**K2.** The vector is one language's 4-bit sensitivities across decoder blocks. The PRD
threshold (minimum pairwise Spearman at most 0.9) stays literal. The profile uses two disjoint
text halves per language, and their Spearman-Brown-corrected reliability is reported as a
separate `noise_limited` warning. The warning does not change the gate.

**Speculative decoding.** FR-5 exactness runs on 10 prompts per language (110 in total) under
each cache policy, past EOS, up to 256 tokens. Compressed-cache block verification may replace
the labelled sequential control only after that gate passes on a T4.

**Oaxaca covariates.** Item length is the English token count of the parallel item, so it
carries no token premium. Token count is the language's own count for that item.

## Third amendment — 2026-11-06, before research results

K1 passed on 2026-11-06. No quantized, KV or speculative result exists; the results dataset
holds FP16 baselines, the lm-eval reference and two labelled smoke runs only.

**Compute.** Logged FP16 throughput projects the 1,188-run audit at 80.1 T4 GPU-hours against
the PRD's 60. Calibration language and the three subsample seeds now replicate on 1.5B
Belebele only. 3B runs the 12 quality cells (four weight levels × three cache policies) on
Belebele and MGSM at multilingual calibration, seed 0. The audit becomes 858 runs and about
61 GPU-hours, of which 1.4 are FP16 baselines already logged.

**Why this cut.** H1 to H3 and the Shapley attribution need every cell of each factorial on both
models, and this keeps them. Calibration language is not a confirmatory hypothesis. A 3B
calibration contrast would need its own seed spread to be interpretable, and that spread is
the cost being removed. Dropping 3B MGSM eviction instead would remove a cell of the weight ×
eviction factorial that H2 names as its leading candidate. 3B calibration effects are out of
scope and are not reported.

## Fourth amendment — 2026-11-07, after the FR-3 replication result, before audit results

**Disclosure.** This amendment follows a failed FR-3 check. On 2026-11-06 notebook 02 ran the
1.5B replication grid. Our W4 differed from Qwen's official GPTQ-Int4 checkpoint by 7.5% mean
FLORES devtest perplexity (limit 2%). Those W4 and W3 replication runs are superseded, kept in
the results dataset and reported as a deviation. No audit (M2) result exists.

**Calibration data.** GPTQ calibration changes from 128 single FLORES dev sentences (a few
thousand tokens, below the 8,960 inputs of the widest layer, so its Hessians were
rank-deficient) to 128 windows of 2,048 tokens (262,144 tokens). The windows come from native-language Wikipedia
(`wikimedia/wikipedia`, dump 20231101, pinned commit `b04c8d1c`), using at most 512 tokens per
article. English and multilingual sets have equal token budgets. The multilingual set gives each
of the 11 languages 11 or 12 windows; the seed rotates the remainder. Seeds select the shard, row
groups and articles. FLORES dev is no longer used for calibration. FLORES devtest stays the
held-out NLL set.

**FR-3 reference.** The primary reference is GPTQModel 7.6.0 quantizing the same model on the
same windows. Its settings are pinned to ours: asymmetric, group 128, no act-order, no
group-aware reordering, damping 0.01, true-sequential. The pass rule is unchanged: mean
absolute perplexity gap ≤ 2%. The official checkpoint is reported descriptively only.

**Unchanged.** Hypotheses, grids, budgets, gates and analysis are unchanged. Every GPTQ cell
runs with the new calibration. FP16 and W8 RTN runs do not use calibration and are reused.

**Correction, 2026-11-07, after the first FR-3 run under this amendment.** That run failed
(mean gap 4.32%). The GPTQModel reference had run in bfloat16 and saved its asymmetric zero
points in the v1 format, which GPTQModel's own source says overflows. The reference now runs in
FP16 and saves `gptq_v2`; its runs get new IDs and the earlier ones are kept as superseded. Our
quantizer, the calibration and the 2% rule are unchanged.


## Fifth amendment — 2026-11-13, after the replication gap-direction result, before audit results are analysed

**Disclosure.** This amendment follows a seen result. The finished 1.5B replication grid (308
runs) did not reproduce the published gap direction when measured in raw Belebele accuracy
points. Under W4 with English calibration, only Russian and Thai lost significantly more than
English. Under W3, Bengali, Swahili and Telugu lost fewer points than English. The cause is
mechanical. At FP16 those languages score 29.9–39.8% against a 25% chance level, so a raw-points
drop is capped by a floor. Quantized letter scoring also collapses toward one letter (up to 83%
of answers for Japanese at W3). The 165 audit runs already finished are Belebele full-cache cells
shared with this grid, so their FP16, W8, W4 and W3 accuracies have been seen. No H1–H4 statistic
has been computed. The investigation is in docs/DECISIONS.md (2026-11-13).

**Replication direction.** The direction is judged on two measures, each with paired 95%
bootstrap intervals (2,000 resamples, one draw shared across parallel items, calibration seeds
averaged per item):
1. Primary: the relative increase in total FLORES devtest NLL per language, minus English's
   (`replicate.nll_gap_direction`).
2. Secondary: the share of above-chance calibrated Belebele accuracy retained,
   (acc_q − 0.25)/(acc_fp16 − 0.25), minus English's share
   (`replicate.retention_gap_direction`). Calibrated accuracy is the PRD's existing letter-bias
   mitigation.

The direction counts as reproduced when, in the W4 English-calibration cell, more non-English
languages are significantly worse than English on the primary measure than are significantly
better. This rule was written after the results were seen. Other cells and raw points are
reported descriptively.

**H1.** A language's loss becomes the share of above-chance FP16 accuracy lost,
1 − (acc_q − c)/(acc_fp16 − c), with c = 0.25 for Belebele and 0 for MGSM
(`report.hypotheses.relative_loss`). It is undefined for a language with no headroom above
chance. The falsification rule is unchanged: both Spearman intervals include zero. Raw-points H1
is reported alongside.

**Unchanged.** H2–H4, the grids, budgets, gates, FR-3 and the K1–K4 kill criteria.

## Sixth amendment — 2026-11-14, before any ParityQuant result

**Disclosure.** No minimax, average or matched-uniform allocation has been run, and no H4
statistic has been computed. Already seen: the 1.5B uniform W4 and W3 GPTQ results on Belebele
and on all 1,012 FLORES devtest sentences (replication grid), which are the uniform comparators'
widths at budgets 3.0 and 4.0, and the K2 sensitivity profile (`probe-6f52db8b4007`, 500
sentences per language), which is the allocator's input. The reason for this amendment was seen
in that profile: in the original per-token units, Telugu and Bengali rank 11th and 10th of 11 by
4-bit summed sensitivity because their FLORES sentences need about 191 and 140 tokens against
English's 29. The research record is docs/paper2/decisions/2026-11-13-h4-degradation-metric.md.

**Allocator unit.** The sensitivity s(l, j, b) is the increase in total NLL per parallel FLORES
sentence (nats per sentence): the profiled per-token increase of each text half times that
half's mean scored tokens per sentence, counted with the model's tokenizer
(`parityquant.probe.to_sentence_units`). Parallel sentences hold content fixed, so this unit does
not depend on segmentation (Mielke et al., ACL 2019; Yang, Wilcox and Arnett, EMNLP 2026). K2 is
unaffected: rescaling a language's vector by a constant leaves its Spearman ranks unchanged.

**H4 primary measure.** A language's degradation is its mean increase in total NLL per sentence
against FP16, on FLORES devtest items after the first 500 by item ID (the sentences the profile
did not use; 512 per language). Worst-language degradation, the best baseline reselected in
each resample, and the paired percentile interval (2,000 item resamples, one draw shared across
parallel languages) follow `report.hypotheses.h4_budget`.

**H4 rule.** Unchanged in form: H4 is falsified if the improvement interval includes zero at two
or more of the three budgets, or if the mean accuracy cost exceeds one percentage point at two
or more budgets. Mean accuracy cost is Belebele accuracy averaged over items and languages: the
baseline that is best on the primary measure (point estimate) minus minimax, with a paired
interval (`parityquant.plan.parity_report`).

**Secondary, descriptive.** Belebele worst-language accuracy drop and above-chance retention;
relative NLL increase; answer flips against FP16; and a CPU comparison of the bit maps solved
under per-sentence, per-token and relative units (`parityquant.plan.compare_units`).

**Limitations stated in advance.** NLL gains need not become accuracy gains (perplexity-accuracy
disconnect; arXiv 2608.11786), which is why the accuracy condition stays. Belebele passages come
from FLORES-200 and may include probe sentences; Belebele is therefore not fully held out from
the allocator.

**Unchanged.** H1–H3, the budgets (3.0, 3.5, 4.0), the four methods, the seeds, K1–K4.

## Seventh amendment — 2026-11-14, exploratory, before any eviction result

**Disclosure.** No eviction result exists: the 165 finished audit runs are full-cache cells, and
no `evict` run has been made. This amendment follows reading "Equal Tokens, Unequal Losses"
(anonymous ACL submission 2026, OpenReview 57mHZnnuEe), which reports that fixed token budgets
for KV-cache eviction penalize high-fertility languages and that retention-matched budgets
remove the mean gap.

**Added cell (exploratory, not confirmatory).** `kv = evict_share` on 1.5B Belebele at the four
weight levels (FP16, W8 RTN, W4 and W3 GPTQ at multilingual calibration, seed 0): 44 runs,
`configs/exploratory_evict_share.yaml`. Each item keeps sink plus recent tokens up to
max(8, round(256 × its context tokens / the parallel English item's context tokens)), so every
language keeps the share of its passage that 256 tokens is of English's (`tasks.belebele.share_budget`).
English items get exactly the `evict` cell's budget.

**Use.** Descriptive only: each language's gap under `evict` beside its gap under `evict_share`,
and the weight × eviction interaction under each, with paired bootstrap intervals. No
hypothesis, gate or multiple-comparison family changes. The preregistered `evict` cell (fixed
256 tokens) stays in H2 and the Shapley attribution unchanged. Retained context share per item
(`kept_context_tokens / context_tokens`) is reported for both eviction cells.

**Unchanged.** H1–H4, grids, budgets, gates, K1–K4.

## Eighth amendment — 2026-11-14, before any 4-bit-cache audit result

**Disclosure.** No audit run of the `quant4` cell exists. A pipeline gate (RUN_LOG 17: 16 MGSM
problems, en and te, Qwen2.5-1.5B, batch 8 against batch 1, not an audit result) showed the
4-bit cache as then implemented (HQQ, per-token groups of 64 for keys and values) solving 0 of
16 English problems the full cache solves 7 of; a CPU fp32 rerun gave degenerate text. Cause:
Qwen2.5 keys carry outlier channels (layer 0: up to |k| about 320 against a median of 4), and
per-token key groups spend the 4-bit range on them. The 2026-11-13 decision that chose that
recipe also misdescribed it as KIVI's setting.

**Change.** The `quant4` cell now uses KIVI as published (Liu et al., ICML 2024): keys
quantized per channel and values per token, asymmetric round-to-nearest 4-bit, groups of 32,
the 128 most recent tokens kept in FP16, each token quantized once (fake quantization; storage
counted from bits). Run IDs carry `kv_recipe: 3`. The recipe was chosen from the literature,
not tuned on any audit result, and was not re-checked for accuracy beyond confirming the
collapse is gone.

**Consequence for analysis.** With an FP16 residual, the share of each item's tokens held in
4 bits depends on its length (fewer for short English MGSM prompts, more for long Telugu
Belebele passages), as it does for anyone deploying KIVI. Each item's quantized share is
deterministic from its logged token counts (floor((tokens − 128) / 32) × 32 over tokens, per
row) and is reported per language beside the `quant4` gaps, as the retained share is for
eviction.

**Unchanged.** H1–H4, the cells, languages, models, budgets, gates and K1–K4.

## Ninth amendment — 2026-12-23, after the exactness results, before any speed result

**Disclosure.** This amendment follows seen results. The FR-5 exactness gate failed: speculative
output equalled plain greedy in FP16 on 93 (full cache), 91 (4-bit cache) and 95 (eviction) of
110 prompts (RUN_LOG 25). That FAIL stands. No speed run exists. Two diagnostic runs followed,
each with a decision rule fixed before its launch (DECISIONS 2026-12-23).

**Evidence.** In FP32 all three policies equalled plain greedy on 110 of 110 prompts, and every
FP16 divergence was a near-tie between the top two tokens (gap at most 0.031 logits). Under the
fixed rules the cause is ROUNDING for the full cache and eviction. For the 4-bit cache it was BUG
in the first run (RUN_LOG 26) and UNRESOLVED in the extra FP64 check (RUN_LOG 27).

**Change 1, logic test.** For the full cache and eviction, token identity in FP32 on the same
110 prompts replaces token identity in FP16. The speed section reports the FP16 agreement rate per
language and never claims that speculative output is identical to plain output.

**Change 2, cells.** The four speculative 4-bit-cache cells (1.5B, 11 languages, 44 runs) are not
run. Plain decoding with the 4-bit cache stays. The speed grid has 264 runs instead of 308. The
paper names the missing cells and the reason.

**Change 3, timing.** Plain and speculative speed runs use the same generation loop. Before this,
plain runs would have used the Transformers `generate` function and speculative runs our own loop,
so part of any speed difference would have come from the loop. Speed runs carry `timing: true` in
their run IDs; IDs of all earlier runs are unchanged.

**Unchanged.** H1–H4, languages, models, prompts, draft length, budgets and K1–K4.

## Tenth amendment — 2026-12-25, a new hypothesis (H5), before any of its runs

**Disclosure.** H4 was tested and falsified (RUN_LOG 16) and stays falsified. H5 is a new hypothesis
about a different method, and it was formed after seeing results. Layer-local minimax on relative
error failed its pilot (RUN_LOG 32). In a mechanism test on seeds 3 to 5 (RUN_LOG 34), the same
procedure on error times tokens per sentence lowered the worst language's loss below act-order
GPTQ by 2.6, 10.6 and 11.8 nats per sentence. That comparison was not planned. It raised the mean
over languages by 1.3 nats, and eight languages lost. No accuracy was measured. Not seen: any
model of the arms below at seeds 6 to 13, any loss on FLORES dev, any Belebele score of a
token-weighted model, and any model of the two fixed mixes.

**H5.** On Qwen2.5-1.5B-Instruct at 3 bits, layer-local minimax on error times tokens per sentence
gives the worst of 11 languages a smaller loss than act-order GPTQ with an equal mix, and than
fixed language mixes that do not adapt to the layer, without a larger loss of reading accuracy.

**Arms.** All use act-order GPTQ, 3 bits, group 128, and the same 128 multilingual calibration
windows within a seed. The last three rescale each language's Hessian to equal output energy.

| Arm | Language weights |
| --- | --- |
| *pooled* (baseline) | one Hessian over all windows |
| *token_share* | the same in every layer, proportional to tokens per sentence |
| *fixed_mean* | the same in every layer, equal to the method's own average weights at seeds 3 to 5 |
| *minimax_tokens* (method) | per layer, recipe of RUN_LOG 34 unchanged |

| Weight | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *token_share* | .0382 | .0594 | .0600 | .0580 | .0680 | .0397 | .0542 | .0973 | .1911 | .0732 | .2610 |
| *fixed_mean* | .0279 | .0424 | .0429 | .0388 | .0412 | .0275 | .0364 | .0997 | .2800 | .0304 | .3328 |

Weights are divided by their sum. *fixed_mean* is the hardest rival: it knows which languages the
method favours and lacks only the choice per layer.

**Data.** Calibration seeds 6 to 13, eight per arm, 32 models. Loss: all 997 sentences of FLORES-200
*dev*, which no run of ours has scored; devtest has been used to form H5 and is not used again.
A language's loss is its mean increase in NLL per sentence over FP16, scored on the same stack.
Accuracy: Belebele, 900 items per language, letter-prior calibrated
(`tasks.belebele.calibrated_accuracy`), averaged over the eight languages whose FP16 accuracy
exceeds 60% (en, de, fr, es, ru, zh, ja, th). Telugu, Bengali and Swahili are near chance in FP16
and cannot show a loss.

**Rule** (`parityquant.method_test.decide`). For each seed, a model's worst loss is the largest of its
11 languages. Differences are paired by seed, with t intervals over the eight seeds.

1. **Worst language.** The 95% interval of *pooled* minus *minimax_tokens* in worst loss lies above 0.
2. **Layer choice.** The same holds against *token_share* and against *fixed_mean*, each.
3. **Accuracy.** The one-sided 95% lower bound of the method's accuracy minus *pooled*'s is above −3
   points.
4. **Price.** The method's mean loss over 11 languages exceeds *pooled*'s by at most 2.1 nats on
   average.

| Outcome | Condition | What the paper may say |
| --- | --- | --- |
| METHOD | 1 to 4 hold | H5 is supported for this model at 3 bits |
| NO_LAYER_GAIN | 1, 3 and 4 hold, 2 does not | No evidence that choosing weights per layer adds anything. H5 is not supported and no method is claimed |
| NEGATIVE | 1, 3 or 4 fails | H5 is not supported. Published as a negative result |

METHOD needs every condition, so no correction for multiple tests is applied. A fixed mix may be
recommended only if it meets conditions 1, 3 and 4 itself; that finding is labelled secondary.

**Why these limits.** Eight seeds give 98% power for condition 1 if the gain is the 8.3 nats seen,
with its standard deviation of 5.0, and 68% for a gain of 5 nats. The seen gain is probably too
high, because it prompted this test. No difference between the method and the fixed mixes is known,
so condition 2 may fail for lack of power; a failure is reported as no evidence, not as equality.
For condition 3, H4 allowed one point. With the seed spread of the pilot (3.2 points), eight seeds
would confirm one point with a power of 20% and three points with 77%, if the true loss is zero.
The wider margin is a real weakening against H4 and is stated wherever the result is. For
condition 4, 2.1 nats is 10% of *pooled*'s mean loss at seeds 0 to 5.

**Conduct.** All 32 models are made before any is analysed. No interim look, no added seed, no tuning.
A failed run is repeated with the same configuration. With a run missing the outcome is
INCOMPLETE. If the FP16 loss on dev differs from devtest in a way that suggests a data fault, the
fault is fixed before quantized scores are read. Compute: Modal T4, one commit and one stack for
every run.

**Reported whatever the outcome.** All 11 languages for every arm and seed; which languages pay; loss
per token and per character; raw accuracy; each condition's interval; intervals that also resample
sentences.

**After METHOD.** Claims stay at this model and 3 bits. 4 bits and a second model need a further
amendment before their runs.

**Unchanged.** H1 to H4 and their verdicts, K1 to K4, and every earlier grid.
