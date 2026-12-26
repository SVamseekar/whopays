# Worst for Whom? Layer-Local Error Protects the Wrong Language in Multilingual Quantization

**Status, 2026-12-26: partial draft, sections 3 to 5 only.** Plan and review: `MECHANISM_OUTLINE.md`. Numbers come from the tables in `docs/paper2/figures/` named after each subsection. Everything is exploratory unless marked *confirmatory*. Figures 1 to 3 are not drawn yet.

**Common setting (will move to Section 2).** Qwen2.5-1.5B-Instruct, GPTQ with simulated 3-bit weights in groups of 128, FP16 arithmetic on a T4, 11 languages. *Loss* is the increase in negative log-likelihood (NLL) over the FP16 model on parallel FLORES-200 sentences. Seeds change the calibration text. *Pooled* is act-order GPTQ calibrated on an equal mix of the 11 languages.

| Seeds | Evaluation sentences per language | Used in |
| --- | --- | --- |
| 0 to 2 | 512 of devtest | 3.1, 3.2, 4, 5.1 |
| 3 to 5 | the same 512 | 5.2 |
| 6 to 13 | all 997 of dev, never scored before | 3.3, 5.3 |

## 3. The worst-served language depends on the unit

### 3.1 Five units, four worst languages

To say which language a quantizer harms most, one must first choose what the harm is divided by. FLORES gives the same sentence in every language, so loss can be counted per sentence. It can also be counted per token, per character, per UTF-8 byte, or as a share of the FP16 NLL. Table 1 shows all five for the same three models.

**Table 1.** Loss under *pooled*, mean of seeds 0 to 2. Bold marks the most harmed language, italics the least harmed.

| Unit | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sentence, nats | 9.8 | 21.7 | 15.9 | 14.9 | 17.9 | *9.5* | 13.3 | 24.2 | 37.9 | 22.7 | **44.9** |
| Token, nats | 0.37 | **0.52** | 0.37 | 0.37 | 0.39 | 0.37 | 0.36 | 0.36 | 0.28 | 0.43 | *0.23* |
| Share of FP16 NLL, % | 10.9 | 17.2 | 14.4 | 12.6 | 15.4 | 9.3 | 10.9 | 17.4 | **20.6** | *9.2* | 18.8 |
| Byte, nats | 0.076 | 0.142 | 0.098 | 0.095 | 0.070 | 0.081 | 0.081 | *0.068* | 0.113 | **0.169** | 0.128 |
| Character, nats | *0.076* | 0.144 | 0.101 | 0.097 | 0.129 | 0.232 | 0.240 | 0.198 | 0.303 | 0.169 | **0.344** |

Four languages take the first place in at least one unit. Telugu takes both ends: it loses most per sentence and per character, and least per token. This holds beyond Table 1. In all 14 models with multilingual calibration (with and without act-order, at 3 and 4 bits), Telugu loses most per sentence and least per token. In seven models calibrated on one language only, the pattern is weaker: Telugu is worst per sentence in five of them.

Part of the reversal is arithmetic. A sentence takes 192 tokens on average in Telugu and 27 in English, and loss per sentence is loss per token times the number of tokens. The arithmetic does not say by itself that loss per token must be lowest in Telugu. Section 3.2 asks how much of that follows from length.

*Which unit is right?* The choice depends on what is held equal. We use the sentence, because a reader receives sentences and the content is the same in every language. Related work on uncompressed models reaches the same choice for a different reason: sentence NLL was the least biased of the units compared ([Apples to Apples, 2026](https://arxiv.org/abs/2608.25089)). That per-token values mislead across languages is therefore known. What we add is that the unit can move one language from least to most harmed by compression.

*Source:* `mechanism_units.csv`, `mechanism_ranks.csv`, `mechanism_bytes.csv`, `mechanism_bytes_ranks.csv`.

### 3.2 Length explains part of it

Does splitting the same content into more tokens lower the loss per token in any language? We fitted loss = sentence effect × language effect × tokens^E, so that content is held fixed. The rule was written before the fit.

For *pooled*, E is 0.90 (95% interval 0.82 to 0.985; 2,000 resamples of sentences). Finer splitting lowers the loss per token, but only slightly. Extrapolated to Telugu's token count, this accounts for 31% of its gap to the other ten languages (5% to 55%). Our rule asked whether the share lies above or below one half, and that remains unresolved. Without act-order the estimates are 0.71 and 67% (53% to 81%), so the answer also depends on the quantizer. We offer length as a partial explanation and leave the rest open.

*Source:* `mechanism_length.csv`, `decisions/2026-12-25-length-and-units.md`.

### 3.3 The reversal repeats on new sentences and seeds

The runs of Section 5.3 give an independent look, with eight new calibration seeds and 997 sentences that had not been used. No rule was fixed for this comparison. Under *pooled*, Telugu again loses most per sentence and per character and least per token, in eight of eight seeds. German is worst per token, Swahili per byte and Bengali as a share, each in eight of eight.

In the other 24 models of that experiment the calibration favours Telugu and Bengali. Telugu still loses least per token in all 24. Per sentence it is now worst in 16, Bengali in seven and Swahili in one. Which language is worst per sentence can thus be changed by calibration.

*Source:* `method_test_units.csv`, `method_test_ranks.csv`.

## 4. Layer error does not show which language loses most

### 4.1 Relative error runs against the loss

Layer-wise quantizers do not see the final loss. They see how far a layer's output moves. The natural way to compare languages inside a layer is the relative output error: the squared change of the output on that language's text over the squared output.

We logged this error for every language in all 196 linear layers of six models. Telugu is the most affected language in none of the 196. It has the smallest, or joint smallest, mean error of all languages; English has the largest error in 139 to 166 layers. Across the 11 languages, a smaller layer error goes with a larger loss per sentence: the Spearman correlation lies between −0.94 and −0.75.

**Table 2.** Spearman correlation between relative layer error (mean over layers) and loss, 11 languages; lowest and highest value over the models.

| Unit of loss | Seeds 0 to 2, six models | Seeds 6 to 13, 24 models |
| --- | --- | --- |
| Sentence | −0.94 to −0.75 | −0.97 to −0.75 |
| Character | −0.78 to −0.53 | −0.70 to −0.21 |
| Share of FP16 NLL | −0.65 to −0.32 | −0.45 to 0.29 |
| Byte | −0.60 to −0.30 | −0.14 to 0.36 |
| Token | 0.11 to 0.51 | 0.23 to 0.61 |

The sign is negative per sentence and positive per token in all 30 models. For bytes and shares it is not stable. The second column needs care: those models give extra calibration weight to Telugu and Bengali, which lowers their layer error directly. Even where the sign is right, per token, the relation is weak to moderate.

That local error is a poor guide to a quantized model's quality is known ([Xu et al., 2025](https://arxiv.org/abs/2410.14570)), also across layers ([2609.01587](https://arxiv.org/abs/2609.01587)). One study finds that a local signal-to-noise measure does order compression settings consistently ([2608.08188](https://doi.org/10.48550/arxiv.2608.08188)). Our comparison is a different one. We hold the setting fixed and compare languages, and there the order is close to reversed.

*Source:* `mechanism_ranks.csv`, `mechanism_bytes_ranks.csv`, `pq2_pilot_layers.csv`, `method_test_ranks.csv`.

### 4.2 Six other measures do not beat a token count

Would a better layer measure rank the languages correctly? We tested seven under a rule fixed before they were computed. A measure had to rank the 11 languages as the loss per sentence does (at least 0.8 in each of six models, Telugu first), respond when the calibration changes (at least 0.6 in each of three seeds), and rank at least as well as the number of tokens per sentence, which uses no layer at all.

**Table 3.** Rank correlation with loss per sentence, and response to a change of calibration.

| Measure | Ranking: lowest / mean | Response: lowest / mean | Passes |
| --- | --- | --- | --- |
| Relative error | −0.94 / −0.87 | 0.37 / 0.68 | no |
| Relative error × tokens | 0.80 / 0.85 | 0.37 / 0.68 | no |
| Relative error × FP16 NLL | 0.74 / 0.85 | 0.37 / 0.68 | no |
| Relative error × measured block cost | 0.86 / 0.93 | 0.47 / 0.57 | no |
| Absolute error | 0.77 / 0.85 | 0.50 / 0.63 | no |
| Error weighted by squared gradients | 0.83 / 0.89 | 0.36 / 0.62 | no |
| Squared first-order loss change | 0.89 / 0.93 | 0.40 / 0.59 | no |
| *Control:* tokens per sentence | 0.95 / 0.96 | none | |
| *Control:* FP16 NLL per sentence | 0.82 / 0.87 | none | |

None passes. The informative column is the ranking. Several measures put Telugu first, but none ranks languages better than the token count. What they add over relative error is mostly the size of a sentence.

The response column carries less weight. We found afterwards that the loss itself agrees weakly between seeds in how it responds (0.17 to 0.62), so a limit of 0.6 was near what noise allows. The ranking of the gradient measures also changes when half of their text is used. We therefore conclude only that no tested measure beat the token count, and not that no such measure exists.

*Source:* `pq2_measures_verdict.csv`, `pq2_measures_values.csv`, `decisions/2026-12-25-layer-measure-check.md`.

## 5. Three methods to protect the worst language, none of which holds up

We tested three methods that use such information to protect the worst-served language (5.1, 5.3 and 5.4), and ran one experiment on why the first failed (5.2). No method passed its test, and the reasons differ.

| Section | Unit of the target | Result for the worst language | Verdict |
| --- | --- | --- | --- |
| 5.1 Layer minimax on relative error | relative error | loss rises by 10.1 nats | wrong unit |
| 5.2 The same on error × tokens | sentence | loss falls (exploratory) | the unit sets the direction |
| 5.3 Confirmatory test of 5.2 | sentence | loss falls by 9.9 nats | accuracy limit missed; no gain over fixed mixes |
| 5.4 Minimax bit widths per block | sentence | no advantage | block sensitivities do not add up |

### 5.1 Equalizing relative error harms Telugu

The method keeps one Hessian per language in each layer and starts from equal weights. It quantizes the layer, raises the weight of the language with the largest error, and repeats this three times. It did what it was built to do: the largest relative error fell in the average layer. But the largest error belongs to English, not to Telugu. English's mean weight rose from 0.091 to 0.143 and Telugu's fell to 0.042. Telugu's loss went from 44.9 nats under *pooled* to 55.0, and it was worse in each of three seeds. The rule for continuing, fixed before the runs, said stop.

A similar backfire is known from pruning, where the groups were data sources: a strict worst-group step ended 32.7% worse than pooled calibration ([2608.02940](https://arxiv.org/abs/2608.02940)).

*Source:* `pq2_pilot_flores.csv`, `pq2_pilot_summary.csv`, `pq2_pilot_layers.csv`.

### 5.2 Changing only the unit reverses the direction

To test the role of the unit, we ran the same procedure twice on three new seeds. One arm used relative error and the other used relative error times tokens per sentence. Both start from the same equal-energy mix (*energy*). The rule was fixed first.

**Table 4.** Telugu, mean of seeds 3 to 5.

| Arm | Mean weight | Loss, nats | Change against *energy* | By seed |
| --- | --- | --- | --- | --- |
| *energy* | 0.091 | 44.1 | | |
| Relative error | 0.043 | 52.9 | +8.8 | +12.0, +9.3, +5.0 |
| Error × tokens | 0.333 | 35.8 | −8.3 | −3.7, −12.0, −9.1 |

With the procedure fixed, the unit of the layer error decides whether Telugu is protected or harmed. This does not show that tokens are the right factor. Any factor that favours Telugu would act in the same direction.

*Source:* `mechanism_runs_flores.csv`, `mechanism_runs_weights.csv`, `decisions/2026-12-25-mechanism-runs.md`.

### 5.3 The right unit lowers the loss but gives no method (*confirmatory*)

In the runs of 5.2 the token-weighted arm also had a lower worst-language loss than *pooled*. That comparison was not planned, so we preregistered a test of it (H5) with eight new seeds and unseen sentences. Two rivals use fixed weights that are the same in every layer: *token share* sets them in proportion to tokens per sentence, and *fixed mean* sets them to the method's own average weights. They separate the choice per layer from the choice of the mix. Reading accuracy is measured on Belebele in the eight languages in which the FP16 model exceeds 60%.

**Table 5.** The method (minimax on error × tokens) against the preregistered conditions. Intervals are t intervals over eight seeds.

| Condition | Observed | Needed | Result |
| --- | --- | --- | --- |
| Worst-language gain over *pooled* | 9.9 nats [7.0, 12.8] | interval above 0 | pass |
| Gain over *token share* | 0.6 nats [−1.8, 3.1] | interval above 0 | fail |
| Gain over *fixed mean* | −0.9 nats [−2.4, 0.7] | interval above 0 | fail |
| Change in accuracy | −4.5 points, one-sided 95% bound −8.4 | bound above −3 | fail |
| Extra mean loss, 11 languages | 0.35 nats | at most 2.1 | pass |

H5 is not supported. The loss of the worst language does fall, in eight of eight seeds. But two conditions fail, and either one is enough to rule out a method claim.

**Layer choice.** We find no evidence that choosing weights per layer adds anything to a fixed mix. That a calibration mix moves the loss between languages is known ([Calibrating Beyond English, 2026](https://arxiv.org/abs/2601.18306)).

**Accuracy.** The test could not rule out a loss of three points or more. It does not show that accuracy fell: the two-sided interval is −9.3 to 0.3 points. The differences varied more between seeds than we had planned for (standard deviation 5.8 points against an assumed 3.2). With that spread, the method would have had to gain about 0.9 points to pass. Both fixed mixes miss the same limit, with bounds of −5.1 and −4.3 points, so we recommend neither. The margin of three points was itself wider than the one point allowed in our earlier hypothesis.

**Table 6.** Loss in nats per sentence and Belebele accuracy in percent (corrected for letter preference), mean of eight seeds.

| Arm | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Loss, *pooled* | 10.0 | 21.4 | 15.5 | 14.8 | 18.4 | 10.1 | 14.0 | 24.3 | 35.9 | 21.6 | 42.2 |
| Loss, *token share* | 11.2 | 24.0 | 17.7 | 16.9 | 20.1 | 12.2 | 15.9 | 24.8 | 30.5 | 24.3 | 32.8 |
| Loss, *fixed mean* | 12.0 | 25.3 | 18.6 | 17.5 | 20.7 | 12.4 | 16.7 | 25.2 | 28.6 | 27.1 | 31.1 |
| Loss, method | 11.6 | 24.3 | 17.7 | 17.2 | 20.1 | 12.1 | 16.3 | 24.4 | 30.4 | 25.8 | 32.0 |
| Accuracy, *pooled* | 55.5 | 43.4 | 44.2 | 43.6 | 45.4 | 52.4 | 43.1 | 38.5 | 30.2 | 27.5 | 27.8 |
| Accuracy, *token share* | 51.4 | 41.2 | 43.7 | 42.6 | 42.8 | 49.6 | 41.7 | 37.3 | 30.7 | 28.9 | 27.4 |
| Accuracy, *fixed mean* | 53.3 | 40.7 | 43.9 | 42.6 | 44.0 | 51.2 | 41.0 | 39.1 | 31.7 | 28.3 | 27.6 |
| Accuracy, method | 48.8 | 37.7 | 40.3 | 39.2 | 40.7 | 48.0 | 40.9 | 34.4 | 30.8 | 27.6 | 26.7 |

Telugu gains 10.2 nats and Bengali 5.4. Thai stays level, and the other eight languages lose 1.6 to 4.2 nats each. Telugu's gain does not appear in its accuracy, which is near the 25% chance level in every arm. These are weak models: across the eight languages accuracy averages 45.8% under *pooled*, against 70.4% in FP16.

*Source:* `method_test.json`, `method_test_loss.csv`, `method_test_accuracy.csv`, `method_test_changes.csv`, `decisions/2026-12-26-h5-method-test.md`; `PREREGISTRATION.md`, tenth amendment.

### 5.4 Minimax bit widths fail for another reason (*confirmatory*)

Our first method (H4) chose a bit width per block, at a fixed average, to minimize the largest predicted language loss. Its target was already in nats per sentence. It still showed no advantage over minimizing the average: the worst language's loss changed by 1.50 [0.06, 2.98], −1.89 [−2.69, −1.20] and −2.23 [−2.70, −1.80] nats at 3.0, 3.5 and 4.0 bits, where positive values favour minimax. These intervals resample sentences and not seeds, and the differences are smaller than the spread between seeds.

The predicted loss of an allocation was the sum of the losses measured with one block quantized at a time. That sum stops describing the model once several blocks are at 2 bits, an effect also reported by [CASA (2026)](https://arxiv.org/abs/2609.25916). So a target in the right unit is not sufficient. It must also predict the finished model.

*Source:* `parityquant_1.5B_h4.csv`, `PARITYQUANT_NEGATIVE.md`.

## Open points before these sections are final

- Figures 1 (rank per unit), 2 (layer error against loss) and 3 (change in weight against change in loss).
- One model and one main bit width. Run C, a second model, is the owner's decision.
- Prior art: read the ICMLA 2026 paper on component type; repeat the search in the week of submission.
- Citations by arXiv number need authors; move them to a BibTeX file as in paper 1.
