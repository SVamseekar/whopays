# Does any per-layer measure rank languages as the final loss does?

**Status:** exploratory. Sections 1 to 4 were written and committed before any measure below was computed. No GPU is used.

## 1. Question

The v2 pilot failed because its per-layer error (relative output error) ranks languages almost in reverse of the final loss (DECISIONS 2026-12-25). Is there a per-layer measure that ranks them correctly and also responds correctly when the calibration mix changes? If not, a layer-local method has no target, and the work goes to the mechanism paper.

**Already seen:** NLL increases per sentence for all pilot arms; relative output errors and weights per language, averaged over layers; the rank correlation of −0.92. So the direction of measure A0 is known. Token counts per sentence were not computed for this purpose, but the languages' token premium is known from the audit, and Telugu is known to have the most tokens. Measures that contain the token count can therefore be expected to do well on ranking. That is why the token count alone is a control, and why ranking alone is not enough to pass.

## 2. Measures

Outcome: held-out FLORES NLL increase per sentence over FP16 (the pilot's outcome). Each measure is summed over the 196 linear layers.

| ID | Measure | Needs |
| --- | --- | --- |
| A0 | Relative output error (the pilot's target) | logged |
| A1 | A0 × mean tokens per held-out sentence | logged |
| A2 | A0 × FP16 NLL per sentence | logged |
| A3 | A0 weighted by each block's measured cost in that language (K2 probe, 3 bits), per sentence | logged |
| C1 | Control: tokens per sentence alone | logged |
| C2 | Control: FP16 NLL per sentence alone | logged |
| B1 | Absolute output error | cached weights, one forward pass |
| B2 | Output error weighted by the squared loss gradient of each output channel, per sentence | cached weights, forward and backward pass |
| B3 | Squared first-order loss change, (gradient · output error)² per token, per sentence | as B2 |

A2 and A3 use only quantities available from calibration text and the FP16 model or a probe. A3 is not a cheap measure: the probe took hours on a GPU.

## 3. Rule

A measure passes if all three hold. Models: *energy* and *minimax* at W3, seeds 0 to 2.

1. **Ranking.** Spearman correlation with the outcome over 11 languages is at least 0.8 in each of the six models, and Telugu ranks first.
2. **Response.** From *energy* to *minimax* at the same seed, the relative change of the measure and the relative change of the outcome have a Spearman correlation of at least 0.6 over 11 languages in each of the three seeds. A control cannot pass this, because it does not change.
3. **More than size.** Its ranking correlation, averaged over the six models, is at least that of the better control.

A measure that passes 1 and 2 but not 3 is reported as "a language-size factor times the old error".

**Order.** The logged measures come first. The B measures are computed only if no logged measure passes, or if the logged result leaves open whether the languages' scale factor comes from the layers.

## 4. Limits, stated beforehand

One model, W3, 11 languages, two arms. The same six models serve to choose and to judge, so a pass is a reason to design a pilot and nothing more. The per-sentence unit follows the parallel design (the content is the same in every language); per-token results are reported beside it.

## 5. Result (2026-12-25): no measure passes

Sections 1 to 4 are unchanged. The logged measures were computed first and none passed, so the B measures were run on Kaggle (CPU only, RUN_LOG 33): 4 windows of 1,024 tokens per language, 196 layers, six models. Exploratory.

Needed: ranking at least 0.8 in every model with Telugu first; response at least 0.6 in every seed; mean ranking at least that of the better control (0.96).

| Measure | Ranking: lowest / mean of six | Telugu first in all | Response: lowest / mean of three seeds | Verdict |
| --- | --- | --- | --- | --- |
| A0 relative error | −0.94 / −0.87 | no | 0.37 / 0.68 | fail |
| A1 error × tokens | 0.80 / 0.85 | yes | 0.37 / 0.68 | fail |
| A2 error × FP16 NLL | 0.74 / 0.85 | no | 0.37 / 0.68 | fail |
| A3 error × block cost | 0.86 / 0.93 | no | 0.47 / 0.57 | fail |
| B1 absolute error | 0.77 / 0.85 | yes | 0.50 / 0.63 | fail |
| B2 Fisher-weighted error | 0.83 / 0.89 | yes | 0.36 / 0.62 | fail |
| B3 first-order loss change | 0.89 / 0.93 | yes | 0.40 / 0.59 | fail |
| C1 tokens alone (control) | 0.95 / 0.96 | yes | none | control |
| C2 FP16 NLL alone (control) | 0.82 / 0.87 | no | none | control |

B2 and B3 meet the ranking condition. Every measure misses the response condition, and every measure ranks languages less well than the token count alone, so "a language-size factor times the old error" is not reached either.

| Mean of three seeds | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NLL increase, nats (*energy*) | 10.5 | 22.7 | 16.6 | 15.9 | 18.3 | 10.1 | 13.9 | 24.6 | 38.3 | 23.5 | 45.5 |
| Tokens per sentence | 26.8 | 41.8 | 42.6 | 40.8 | 46.3 | 25.8 | 37.1 | 67.9 | 135.1 | 52.4 | 191.6 |
| NLL increase per token, nats | 0.39 | 0.54 | 0.39 | 0.39 | 0.40 | 0.39 | 0.37 | 0.36 | 0.28 | 0.45 | 0.24 |
| B1, thousands | 321 | 493 | 500 | 469 | 549 | 299 | 413 | 711 | 1190 | 390 | 1314 |
| B2 | 18.8 | 49.6 | 58.0 | 35.0 | 37.9 | 25.1 | 35.6 | 59.7 | 99.5 | 59.7 | 136.1 |
| B3 | 16.7 | 39.8 | 35.8 | 29.9 | 32.5 | 22.3 | 30.6 | 50.6 | 88.4 | 51.0 | 110.1 |
| Outcome change to *minimax*, % | -5.2 | -4.7 | -4.9 | -6.2 | -3.2 | -5.1 | -5.5 | -3.6 | +17.0 | +9.2 | +21.3 |
| B1 change, % | -4.5 | -0.3 | -0.9 | -0.7 | -0.4 | -3.5 | -1.5 | +1.1 | +11.4 | +12.1 | +19.3 |
| B2 change, % | -3.3 | +0.6 | -0.3 | -1.0 | -0.5 | -2.7 | -1.8 | +0.7 | +14.9 | +12.9 | +23.9 |
| B3 change, % | -2.1 | -0.5 | -2.9 | -3.2 | -0.6 | -4.2 | -1.6 | +3.0 | +14.8 | +8.4 | +23.3 |

**Window noise.** With only two of the four windows, the ranking verdicts change: none of B1 to B3 meets it on the first half, and only B1 and B3 do on the second. No half passes the full rule. The ranking results of the B measures should not be read as firm.

**Limit of the response test, found after the verdict.** The outcome's own change from *energy* to *minimax* agrees weakly between seeds (Spearman 0.17, 0.62 and 0.35 for the three pairs), because for eight languages the change is small and mostly shifts with the seed. A limit of 0.6 in every seed was therefore close to what noise allows, and missing it is not evidence that the measures fail to respond. For the mean over the three seeds the correlations are 0.88 (A0), 0.72 (A3), 0.85 (B1), 0.86 (B2) and 0.86 (B3). The rule is not changed. These means do not rescue a new measure: the pilot's own target A0 does as well as any of them. All measures see that Bengali, Swahili and Telugu get worse when weight leaves them. What a layer does not show is how much each language's error matters in the finished model.

**What ranks the languages is length.** The outcome is a sum over a sentence's tokens. Per token, Telugu has the smallest increase of the 11 languages. A measure that puts Telugu first mainly does so through its number of tokens.

## 6. Consequence

As section 1 says: a layer-local method has no target here, and the work goes to the mechanism paper. No GPU pilot follows from this check. Weighting languages by their loss in the finished model is not layer-local and was not tested; it would need its own rule and new seeds.

Tables: `docs/paper2/figures/pq2_measures_{values,verdict,changes}.csv`, from `python scripts/pq2_layer_measures.py --scored <folder>`.
