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
