# H5: token-weighted layer minimax is not supported (NEGATIVE)

**Status:** confirmatory for the verdict (tenth amendment, `PREREGISTRATION.md`; rule `whopays.parityquant.method_test.decide`, committed before any run). Sections 3 and 4 are exploratory. Runs: RUN_LOG 35, 715 of 715, commit `0af9a89`, torch 2.15.0+cu132, transformers 5.19.0, Tesla T4. No score was read before every run was done.

## 1. Verdict

Qwen2.5-1.5B-Instruct, 3 bits, seeds 6 to 13, all 997 FLORES dev sentences. *Pooled* is act-order GPTQ with an equal mix.

| Condition | Observed | Needed | Result |
| --- | --- | --- | --- |
| 1. Worst language, gain over *pooled* | 9.9 nats [7.0, 12.8] | interval above 0 | pass |
| 2a. Gain over *token_share* | 0.6 [−1.8, 3.1] | interval above 0 | fail |
| 2b. Gain over *fixed_mean* | −0.9 [−2.4, 0.7] | interval above 0 | fail |
| 3. Belebele accuracy against *pooled*, eight languages | −4.5 points, one-sided lower bound −8.4 | bound above −3 | **fail** |
| 4. Extra mean loss over 11 languages | 0.35 nats | at most 2.1 | pass |

Condition 3 fails, so the outcome is **NEGATIVE**: H5 is not supported and is published as a negative result. Condition 2 fails as well, so a pass on accuracy would have given NO_LAYER_GAIN and still no method.

**Fixed mixes (secondary).** Both lower the worst language's loss (*token_share* 9.2 nats [6.7, 11.8], *fixed_mean* 10.8 [8.5, 13.0]) and keep the price limit. Both miss the accuracy limit (lower bounds −5.1 and −4.3), so neither may be recommended.

## 2. All languages

| Loss, nats per sentence, mean of 8 seeds | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *pooled* | 10.0 | 21.4 | 15.5 | 14.8 | 18.4 | 10.1 | 14.0 | 24.3 | 35.9 | 21.6 | 42.2 |
| *token_share* | 11.2 | 24.0 | 17.7 | 16.9 | 20.1 | 12.2 | 15.9 | 24.8 | 30.5 | 24.3 | 32.8 |
| *fixed_mean* | 12.0 | 25.3 | 18.6 | 17.5 | 20.7 | 12.4 | 16.7 | 25.2 | 28.6 | 27.1 | 31.1 |
| *minimax_tokens* | 11.6 | 24.3 | 17.7 | 17.2 | 20.1 | 12.1 | 16.3 | 24.4 | 30.4 | 25.8 | 32.0 |

| Belebele, letter-prior calibrated, % | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *pooled* | 55.5 | 43.4 | 44.2 | 43.6 | 45.4 | 52.4 | 43.1 | 38.5 | 30.2 | 27.5 | 27.8 |
| *token_share* | 51.4 | 41.2 | 43.7 | 42.6 | 42.8 | 49.6 | 41.7 | 37.3 | 30.7 | 28.9 | 27.4 |
| *fixed_mean* | 53.3 | 40.7 | 43.9 | 42.6 | 44.0 | 51.2 | 41.0 | 39.1 | 31.7 | 28.3 | 27.6 |
| *minimax_tokens* | 48.8 | 37.7 | 40.3 | 39.2 | 40.7 | 48.0 | 40.9 | 34.4 | 30.8 | 27.6 | 26.7 |

**Who pays, with the method:** Telugu gains 10.2 nats and Bengali 5.4. Thai is level (+0.1 [−1.2, 1.5]). The other eight lose 1.6 to 4.2 nats, Swahili most, and all eight intervals exclude zero.

## 3. How strong is the accuracy failure? (exploratory)

- The verdict says that a loss of 3 points or more was **not ruled out**. It does not say that accuracy fell: the two-sided 95% interval is −4.5 [−9.3, 0.3], and with raw accuracy −3.1 [−7.7, 1.4].
- The differences are uneven: −13.5 and −13.2 points at seeds 8 and 10, −3.6 to +1.3 at the other six.
- The paired differences have a standard deviation over seeds of 5.8 points. The power calculation in the amendment assumed 3.2. At 5.8, the method would have had to score about 0.9 points *above* *pooled* to pass. The test had little chance to pass even without a true loss. That is a fault of our planning; the rule and the verdict stand.
- No seed is added and the margin is not changed.

## 4. The reversal repeats on new sentences and new seeds (exploratory)

No rule was fixed for this. In all 32 models Telugu has the smallest loss per token. Under *pooled* it also has the largest loss per sentence and per character in eight of eight seeds; Swahili is worst per byte, German per token and Bengali as a share of FP16 NLL, each in eight of eight. The arms that favour Telugu and Bengali change the worst language per sentence: Telugu in 16 of 24 models, Bengali in 7, Swahili in 1.

Relative layer error against loss, Spearman over 11 languages, 24 models with logged errors: −0.97 to −0.75 per sentence, −0.70 to −0.21 per character, −0.45 to 0.29 as a share, −0.14 to 0.36 per byte and 0.23 to 0.61 per token. In these arms the weights lower Telugu's and Bengali's error directly, so this is not a clean repeat of the pilot's correlation. It does correct one sentence of the outline: that the token is the only unit in which layer error has the right sign held in the pilot's six models and not here.

## 5. Adversarial review

| Attack | Verdict |
| --- | --- |
| "Token weighting harms accuracy" | **Cut.** The interval includes zero. Say: a loss of 3 points could not be ruled out |
| "Token weighting protects the worst language" | **Narrow.** It lowers the worst language's NLL per sentence. Telugu's accuracy is near chance in every arm and shows no gain |
| "Layer choice is useless" | **Cut.** Say: no evidence that it adds to a fixed mix with the same average weights. The interval against *fixed_mean* allows a gain of up to 0.7 nats |
| The NLL gain is seed noise | Answered: positive in eight of eight seeds for all three arms; new seeds and unseen sentences |
| Weighting by sentence length must win a per-sentence score | Partly true and stated. By loss per token, only Telugu and Bengali improve; the other nine are worse or level |
| Are these models usable? | Poorly. The eight languages average 45.8% under *pooled*, against 70.4% in FP16 (FP16 runs of the replication grid). All claims are about 3 bits |
| One model | **Stands.** Largest gap |

**Strongest opposite view.** All three weightings cut the worst language's loss by about a quarter at almost no average cost, and the accuracy test was too noisy to say anything. A better-powered test could have passed a fixed mix. *Answer:* possible, and it would need a new amendment, new seeds and many more of them. It would then be a claim about choosing the calibration mix, which is prior art, and not about a new method.

## 6. Consequence

No method is claimed in paper 2. H5 enters the mechanism paper as its third protective attempt: it corrects the unit, lowers the targeted loss and still does not yield a method. ParityQuant v2 is closed.

Tables: `docs/paper2/figures/method_test{_loss,_accuracy,_weights,_units,_ranks,_changes}.csv` and `method_test.json`, from `python scripts/method_report.py` and `python scripts/method_followup.py`.
