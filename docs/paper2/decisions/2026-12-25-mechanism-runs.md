# Runs A and B of the mechanism paper: arms and rules

**Status:** exploratory. Written and committed before any of these models was made. The rules are code: `whopays.parityquant.mechanism`, tested on planted values.

## 1. Questions

- **A.** Does act-order lower the W3 loss of all 11 languages at once? In the pilot it did, but that comparison was not planned.
- **B.** The pilot's layer minimax chose the worst language by relative output error, moved weight away from Telugu and raised its loss. Does the same procedure move weight towards Telugu and lower its loss when only the unit changes, from relative error to error times tokens per sentence?

**Already seen:** seeds 0 to 2 of *plain*, *pooled*, *energy* and *minimax*; the logged measure A1 (error times tokens), which ranks Telugu first but failed the rule of the layer measure check; and that Telugu-only calibration lowers Telugu's loss. **Not seen:** any model quantized with token-weighted errors, and any model at seeds 3 to 5.

## 2. Arms

Qwen2.5-1.5B-Instruct, GPTQ W3, group 128, equal multilingual calibration, seeds 3, 4 and 5 (new calibration text). Within a seed all arms use the same calibration windows.

| Arm | Act-order | Hessian |
| --- | --- | --- |
| *plain* | no | pooled over all windows |
| *pooled* | yes | pooled over all windows |
| *energy* | yes | per language, equal output energy, averaged; the starting point of both minimax arms |
| *minimax* | yes | three reweighting rounds towards the largest relative error |
| *minimax_tokens* | yes | the same rounds, error multiplied by tokens per sentence |

The token counts are means over FLORES devtest sentences 0 to 499, which are not used for evaluation. They are fixed in `config.TOKENS_PER_SENTENCE` and part of the run ID. Step size, anchor, number of rounds and the choice of the best round are those of the pilot; nothing is tuned.

15 models, 165 runs (`configs/mechanism.yaml`). Outcome: mean NLL increase per sentence over FP16 on the 512 held-out FLORES sentences, as in the pilot.

## 3. Rules

**Run A** (*plain* against *pooled*).
- CONFIRMED: *pooled* is lower in all 33 language and seed cells, and it lowers the worst language's increase in every seed, by more on average than the range of *plain*'s worst over seeds.
- PARTIAL: only the second condition holds.
- Otherwise NOT_CONFIRMED.

**Run B** (both minimax arms against *energy*, for Telugu). The first that applies:
1. MANIPULATION_FAILED: Telugu's mean weight over the 196 layers is not above 1/11 in every seed with tokens, or not below 1/11 in every seed with relative error.
2. NOT_SUPPORTED: with tokens, Telugu's mean increase is not below that of *energy*.
3. SUPPORTED: with tokens, Telugu's increase is below *energy* in every seed, by more on average than the range of *energy* over seeds; and with relative error it is above *energy* in every seed.
4. Otherwise UNRESOLVED.

**Reported beside them, outside the rules:** all 11 languages for every arm and seed; the worst of 11 languages and the mean over languages in *minimax_tokens* against *pooled* and *energy*; which languages pay.

## 4. Limits, stated beforehand

- SUPPORTED means that the unit decides which language the procedure protects. It does not make token weighting a good method. That Telugu gains when it gets weight is already known; the test is whether changing the unit alone reverses the direction. Other languages are expected to lose, and the worst of 11 may get worse.
- Three seeds. Under no effect, one arm is lower than another in all three with probability 1/8.
- The range of *energy* was 7.1 nats over seeds 0 to 2, so run B needs a large gain and may end UNRESOLVED.
- One model, one bit width. Belebele is not run, so nothing is said about accuracy.
- A changed Hessian changes the rounding path, so paired differences contain path noise.

## 5. Cost

Projected 3.4 USD: 4.6 T4-hours from the pilot's logged step times, at the pilot's 0.74 USD per hour including overhead. The pilot's `minimax` solve time (728 to 741 s per model) is assumed for *minimax_tokens*, which does the same number of solves.

If a run fails, only that run is repeated, from the same commit. No arm or seed is added after results are seen.
