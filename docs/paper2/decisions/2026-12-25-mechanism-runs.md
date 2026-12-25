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

## 6. Results (2026-12-25)

Sections 1 to 5 are unchanged. RUN_LOG 34: 165 of 165 runs, commit `7ea5838`, torch 2.15.0, Tesla T4, 3.38 USD. Verdicts are printed by `python scripts/mechanism_report.py`; tables are `docs/paper2/figures/mechanism_runs_{flores,weights,summary}.csv`.

**Run A: CONFIRMED.**

| Condition | Observed | Needed |
| --- | --- | --- |
| Cells in which *pooled* is lower than *plain* | 33 of 33 | 33 of 33 |
| Gain for the worst language | 44.0 on average, at least 41.7 | above 0 in every seed, mean above 8.6 |

**Run B: SUPPORTED.**

| Condition, Telugu | Observed | Needed |
| --- | --- | --- |
| Mean weight with tokens | 0.333 | above 0.091 in every seed |
| Mean weight with relative error | 0.043 | below 0.091 in every seed |
| Gain of *minimax_tokens* over *energy* | 8.3 on average; 3.7, 12.0 and 9.1 by seed | above 0 in every seed, mean above 2.9 |
| Harm of *minimax* over *energy* | 8.8 on average; 12.0, 9.3 and 5.0 by seed | above 0 in every seed |

| Mean of seeds 3 to 5, nats | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *plain* | 27.4 | 47.5 | 35.2 | 32.3 | 45.1 | 28.1 | 32.2 | 52.7 | 75.3 | 38.9 | 88.6 |
| *pooled* | 10.3 | 22.0 | 15.8 | 15.0 | 18.5 | 9.6 | 13.8 | 24.4 | 37.4 | 23.7 | 44.5 |
| *energy* | 10.3 | 21.8 | 16.2 | 15.5 | 18.5 | 9.6 | 13.8 | 24.0 | 38.4 | 21.9 | 44.1 |
| *minimax* | 10.6 | 22.3 | 16.5 | 15.6 | 19.2 | 10.7 | 13.9 | 25.2 | 45.4 | 24.1 | 52.9 |
| *minimax_tokens* | 13.0 | 25.5 | 19.9 | 18.6 | 21.0 | 12.5 | 17.1 | 24.8 | 31.9 | 28.9 | 35.8 |

| Mean weight over 196 layers | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *minimax* | 0.144 | 0.109 | 0.105 | 0.098 | 0.078 | 0.122 | 0.102 | 0.092 | 0.057 | 0.049 | 0.043 |
| *minimax_tokens* | 0.028 | 0.042 | 0.043 | 0.039 | 0.041 | 0.028 | 0.036 | 0.100 | 0.280 | 0.030 | 0.333 |

**Who pays.** Against *pooled*, token weighting lowers Telugu by 8.7 and Bengali by 5.5 nats. Thai is about level (+0.4). The other eight lose 2.5 to 5.2 nats each, Swahili most. The mean over the 11 languages rises by 1.3 nats.

**Unplanned observation.** The worst of 11 languages is lower with *minimax_tokens* than with *pooled* in every seed: by 2.6, 10.6 and 11.8 nats, 8.3 on average, against a range of 5.1 for *pooled*. Put in the place of *minimax* in the pilot's rule of 2026-12-24, it would pass all three checks. That rule was not written for this arm, and these seeds have now been seen, so this is a reason for a new test and not a result for a method.

## 7. Adversarial review

| Attack | Verdict |
| --- | --- |
| Any factor that favours Telugu would do this; tokens are not special | **Stands.** The runs show that the unit reverses the direction, not that token count is the best or the only such factor. The claim says "the unit", never "tokens are the right weight" |
| A fixed calibration mix with more Telugu and Bengali could do as well, without any layer step | **Stands for a method claim.** Not tested. It is the first baseline of any method test |
| Seed noise | Every sign holds in three seeds, and the mean gain exceeds the range of *energy*. The gain itself varies from 3.7 to 12.0 |
| The harm of relative minimax was a feature of seeds 0 to 2 | Answered: repeated on three new seeds. With the pilot, six of six |
| The act-order gain came from different commits | Answered: one commit, one stack, new seeds |
| The outcome is itself per sentence, so weighting by sentence length must win | Partly true, and it is the point: a layer target has to be in the unit of the outcome. By loss per token the same change would count as harm |
| Usable models? | Unknown. Belebele was not run |

## 8. Consequence

The causal wording held back in the outline may now be used in this form: *with the procedure fixed, the unit of the layer error decides whether Telugu is protected or harmed.* Limits: one model, W3, NLL only.

A method test is possible again. It would need its own rule, new seeds, and as baselines *pooled* and a fixed mix with the same average language weights; the preregistration would be amended first. That is a separate decision. *(Taken the same day: H5, tenth amendment.)*
