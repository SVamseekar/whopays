# Outline: why layer-local quantization protects the wrong language

**Status:** outline, 2026-12-25, updated after runs A and B and, on 2026-12-26, after H5. Sections 3 to 5 are drafted in `MECHANISM_DRAFT.md`. Every number comes from a logged table named beside it. All results except H4 (section 3.5) and H5 (section 3.3) are exploratory. Setting unless stated: Qwen2.5-1.5B-Instruct, GPTQ with fake quantization at 3 bits, T4 FP16, 11 languages, NLL increase over FP16 on 512 held-out FLORES devtest sentences per language.

**Working title:** *Worst for Whom? Layer-Local Error Protects the Wrong Language in Multilingual Quantization*

## 1. Thesis

A quantizer that tries to protect the worst-served language has to measure harm inside a layer. Relative output error, the natural layer measure, says that Telugu is harmed least. The finished model harms Telugu most when harm is counted per sentence. A minimax step on the layer measure therefore takes protection away from the language it should help. The conflict is partly one of units: per token, Telugu does lose least.

**One-sentence claim for the abstract:** On Qwen2.5-1.5B, equalizing relative layer error across languages raised the worst language's loss by 10.1 nats per sentence; the languages with the smallest layer error tend to be those with the largest loss per sentence.

## 2. What is new and what is not

| Statement | Status |
| --- | --- |
| Local reconstruction error is a poor guide to a quantized model's loss | **Known.** Shown across methods and bit widths ([Xu et al., IJCNN 2025](https://arxiv.org/abs/2410.14570)) and across layers ([2609.01587](https://arxiv.org/abs/2609.01587)). Cite, never claim |
| Per-token metrics mislead when languages are compared | **Known** for uncompressed models ([Apples to Apples, EMNLP 2026](https://arxiv.org/abs/2608.25089)). [Iakovenko and Dupont, ESANN 2025](https://doi.org/10.14428/esann/2025.es2025-190) already use a perplexity normalized by English token counts for quantized models |
| A worst-group step on a local score can backfire | **Known for pruning** with data sources as groups: a hard-max trajectory ended 32.7% worse than pooled ([2608.02940](https://arxiv.org/abs/2608.02940)) |
| Calibration language moves per-language loss under GPTQ | **Known** ([Calibrating Beyond English, EACL 2026](https://arxiv.org/abs/2601.18306)) |
| Relative layer error ranks *languages* in reverse of their loss per sentence, and equalizing it harms the worst language | **Candidate contribution.** Not found in the searches of 2026-12-25 |
| The language that quantization harms most and the one it harms least can be the same language, depending on the unit | **Candidate contribution.** The papers above change the unit; none that we read reports this reversal for compression damage |
| Act-order lowers the loss of all 11 languages at once | **Candidate observation, repeated.** Act-order is standard GPTQ practice; no per-language report was found |

## 3. Results, in the order of the paper

### 3.1 The worst language depends on the unit
In all 14 models calibrated on the multilingual mix (3 without act-order, 11 with; W3 and W4), Telugu has the largest increase per sentence and the smallest per token. As a share of FP16 NLL, Bengali is worst in 13 of 14 and Russian in one.

| W3 act-order, equal mix, mean of 3 seeds | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Per sentence, nats | 9.8 | 21.7 | 15.9 | 14.9 | 17.9 | 9.5 | 13.3 | 24.2 | 37.9 | 22.7 | 44.9 |
| Per token, nats | 0.37 | 0.52 | 0.37 | 0.37 | 0.39 | 0.37 | 0.36 | 0.36 | 0.28 | 0.43 | 0.23 |
| Share of FP16 NLL, % | 10.9 | 17.2 | 14.4 | 12.6 | 15.4 | 9.3 | 10.9 | 17.4 | 20.6 | 9.2 | 18.8 |

**Two more units.** Per character, Telugu is worst in 13 of the 14 models and English least harmed in all. Per UTF-8 byte, Swahili is worst in 11 and German in 3; Thai or Russian is least harmed. Telugu is least harmed only per token.

| W3 act-order, equal mix | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Per byte, nats | 0.076 | 0.142 | 0.098 | 0.095 | 0.070 | 0.081 | 0.081 | 0.068 | 0.113 | 0.169 | 0.128 |
| Per character, nats | 0.076 | 0.144 | 0.101 | 0.097 | 0.129 | 0.232 | 0.240 | 0.198 | 0.303 | 0.169 | 0.344 |

**Is it length?** With content held fixed, loss grows with tokens to the power 0.90 [0.82, 0.985], so finer splitting lowers the loss per token slightly. That explains an estimated 31% [5%, 55%] of Telugu's gap to the other languages; whether it is most of the gap is unresolved. Without act-order the values are 0.71 and 67% [53%, 81%].

*Source:* `mechanism_units.csv`, `mechanism_ranks.csv`, `mechanism_bytes.csv`, `mechanism_length.csv`; rule in `decisions/2026-12-25-length-and-units.md`. *Caution:* the sentence value is the token value times the token count, so its correlation with token count (0.90 to 0.97) is partly built in. The result is the reversal, not that correlation. Which unit is right depends on what is held equal; we argue for the parallel sentence and report all five.

### 3.2 Relative layer error follows no unit well
Under *energy* and *minimax* (six models), the Spearman correlation of relative layer error with the increase is −0.94 to −0.75 per sentence, −0.65 to −0.32 as a share and 0.11 to 0.51 per token. Per byte it is −0.60 to −0.30 and per character −0.78 to −0.53, so in these six models the token is the only one of five units in which layer error has the right sign. In H5's 24 models with logged errors the sign per sentence (−0.97 to −0.75) and per token (0.23 to 0.61) repeats, but per byte it is −0.14 to 0.36, so the word "only" is not carried into the paper. Telugu is the worst language in none of 196 layers. Per token, the sign is right but the link is weak.
*Source:* `mechanism_ranks.csv`, `pq2_pilot_layers.csv`.

### 3.3 Acting on that error backfires
Layer-local minimax cut Telugu's mean weight in the calibration from 0.091 to 0.042 and raised English's to 0.143. The largest layer error fell, as designed. Telugu's increase went from 44.9 (*pooled*) and 45.5 (*energy*) to 55.0 nats; worse in each of three seeds. Rule fixed before the run; verdict NO-GO.
*Source:* `pq2_pilot_{flores,summary,layers}.csv`, RUN_LOG 32.

**Same procedure, other unit (run B, rule fixed first, seeds 3 to 5): SUPPORTED.** With relative error, Telugu's mean weight falls to 0.043 and its loss rises by 8.8 nats over *energy*. With error times tokens per sentence, its weight rises to 0.333 and its loss falls by 8.3. Both signs hold in all three seeds.

| Mean of seeds 3 to 5, nats | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *plain* | 27.4 | 47.5 | 35.2 | 32.3 | 45.1 | 28.1 | 32.2 | 52.7 | 75.3 | 38.9 | 88.6 |
| *pooled* | 10.3 | 22.0 | 15.8 | 15.0 | 18.5 | 9.6 | 13.8 | 24.4 | 37.4 | 23.7 | 44.5 |
| *energy* | 10.3 | 21.8 | 16.2 | 15.5 | 18.5 | 9.6 | 13.8 | 24.0 | 38.4 | 21.9 | 44.1 |
| *minimax* | 10.6 | 22.3 | 16.5 | 15.6 | 19.2 | 10.7 | 13.9 | 25.2 | 45.4 | 24.1 | 52.9 |
| *minimax_tokens* | 13.0 | 25.5 | 19.9 | 18.6 | 21.0 | 12.5 | 17.1 | 24.8 | 31.9 | 28.9 | 35.8 |

Bengali gains too, Thai is about level, the other eight languages lose, and the mean rises by 1.3 nats against *pooled*.
*Source:* `mechanism_runs_*.csv`, RUN_LOG 34, `decisions/2026-12-25-mechanism-runs.md`. *Unplanned:* the worst of 11 languages is also lower than with *pooled*, by 8.3 nats on average; not a result for a method.

**Confirmatory test of that observation (H5, tenth amendment): NEGATIVE.** Eight new seeds, FLORES dev. The worst language gains 9.9 nats [7.0, 12.8] over *pooled*, but the accuracy limit is missed (−4.5 points, lower bound −8.4, limit −3), and there is no evidence of a gain over two fixed mixes (0.6 [−1.8, 3.1] and −0.9 [−2.4, 0.7]). No method is claimed. The accuracy result means "a loss of 3 points is not ruled out", not "accuracy fell".
*Source:* `method_test*.csv`, RUN_LOG 35, `decisions/2026-12-26-h5-method-test.md`.

### 3.4 Better layer measures do not repair it
Six more measures, three of them gradient-based, were tested under a rule fixed first. None passes. The best ranks languages at 0.93 on average; token count alone reaches 0.96. *Must be stated with it:* the response limit was close to seed noise, so only the comparison with token count carries the conclusion.
*Source:* `pq2_measures_{verdict,values,changes}.csv`, RUN_LOG 33.

### 3.5 Allocating bits across blocks fails for a second reason
Confirmatory H4: a minimax bit allocation showed no advantage over an average objective (+1.50, −1.89 and −2.23 nats at 3.0, 3.5 and 4.0 bits). This allocator already used nats per sentence, so the unit was right. It failed because single-block sensitivities stop adding up when several blocks are at 2 bits. Known effect ([CASA, 2609.25916](https://arxiv.org/abs/2609.25916)); here it is the second case, not a contribution. It also shows that the right unit alone is not sufficient.
*Source:* `parityquant_1.5B_h4.csv`, `PARITYQUANT_NEGATIVE.md`.

### 3.6 What does move the worst language
- **Calibration share, at a price.** Without act-order, Telugu's increase is 193.9 nats with English-only, 86.4 with the equal mix and 49.4 with Telugu-only calibration. Under Telugu-only, Thai becomes the worst language at 109.1.
- **Act-order, at no price between languages.** With the same equal mix, act-order divides the increase by 1.7 (Swahili) to 2.8 (Chinese). All 11 languages gain, in all three seeds, and Telugu goes from 86.4 to 44.9. It does more for Telugu than Telugu-only calibration did.

*Source:* `pq2_controllability_flores.csv`, `pq2_pilot_flores.csv`. **Repeated under a rule fixed first (run A, seeds 3 to 5): CONFIRMED.** Lower in 33 of 33 language and seed cells, by a factor of 1.6 (Swahili) to 2.9 (Chinese); the worst language gains 44.0 nats. *Source:* `mechanism_runs_flores.csv`. *Caution:* the single-language models ran on torch 2.16.0 and the others on 2.15.0.

### 3.7 Lower NLL is not a better model
The 3.5-bit minimax allocation has low NLL loss and chance-level Belebele accuracy. Known in general; a boundary on every claim above. Telugu, Swahili and Bengali are near the 25% floor already at FP16, so accuracy cannot say which language is worst here.
*Source:* `parityquant_1.5B_belebele.csv`.

## 4. Paper structure

1. Introduction: the protective step that harmed the language it was built for.
2. Background: GPTQ, calibration mixes, units for comparing languages.
3. Five units and four different worst languages (3.1). **Figure 1:** rank of each language per unit.
4. Layer error against final loss (3.2, 3.4). **Figure 2:** error against loss, 11 languages. **Table 1:** seven measures and two controls.
5. Three methods to protect the worst language, none of which holds up (3.3, 3.5). **Figure 3:** change in weight against change in loss.
6. What moves the worst language (3.6). **Figure 4:** Telugu against the other languages, by calibration, with and without act-order.
7. Recommendations: name the unit; test a layer target against token count before using it; use act-order as the baseline.
8. Related work. 9. Limitations. Appendix: all languages and seeds, both rules as committed.

## 5. Adversarial review of the thesis

| Attack | Evidence | Verdict |
| --- | --- | --- |
| "Local error misleads" is known | Section 2 | Narrow to *which language*, and to the harm from acting on it |
| The reversal is arithmetic: Telugu has 192 tokens per sentence, English 27 | True in part | Keep, stated openly. The per-token value does not have to fall with length; at fixed content it falls only slightly (3.1), so arithmetic and splitting do not account for the whole gap by our best estimate, though this is unresolved |
| One model, one size | Every result is Qwen2.5-1.5B | **Hold for a main conference.** Largest gap |
| Causal wording: did the unit cause the backfire? | Run B changes only the unit, and the direction reverses in three of three seeds | Keep as: the unit decides whether Telugu is protected or harmed. Not: tokens are the right weight |
| Act-order found by chance | Repeated on new seeds under a rule fixed first: 33 of 33 cells | Keep, for this model and W3 |
| Eleven languages, rank correlations | Wide uncertainty | Report every model's value, never only the mean |
| Selection | 3.1 covers all multilingual models. In the seven English-, Telugu- and Bengali-only models the pattern is weaker: Telugu is worst per sentence in five | Report these seven in the same table |

**Strongest opposite view.** Per token, layer error points roughly the right way and Telugu is the best-protected language. The minimax step then did its job, and the failure lies in choosing the sentence as the unit after the method had chosen the layer. *Answer:* the sentence unit was fixed on 2026-11-14, before any ParityQuant run, and readers receive sentences, not tokens.

## 6. What is missing

| | Work | Tests | Cost |
| --- | --- | --- | --- |
| ~~CPU 1~~ | Done 2026-12-25: length lowers loss per token slightly; its share of Telugu's gap is unresolved | | |
| ~~CPU 2~~ | Done 2026-12-25: bytes and characters added to 3.1 | | |
| ~~Run A~~ | Done 2026-12-25: CONFIRMED (3.6) | | |
| ~~Run B~~ | Done 2026-12-25: SUPPORTED (3.3) | | 3.38 USD for both |
| Run C | Units, layer error and minimax on a second model | Whether the finding is more than one model | Not estimated; needs the owner's decision |

**Order:** the owner's decision on run C; figures 1 to 3; then sections 1, 2 and 6 to 9. The method test of token weighting (H5) is done: NEGATIVE.

**Venue.** With one model: a workshop or Findings. With run C: main conference is realistic.
