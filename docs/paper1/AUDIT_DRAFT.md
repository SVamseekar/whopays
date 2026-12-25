# Who pays for faster inference? A per-language audit of LLM serving optimizations

**Status, 2026-12-25: complete working draft, read through against its source tables; references and statements added; Table 5 corrected after outside review.** Open points are listed after the conclusion. Numbers come from `docs/paper1/figures/audit_full_*.csv`, `docs/paper1/figures/speed_*.csv` and the logged rows of the 858 audit runs and 264 speed runs.

## Abstract

Language models are often served with several optimizations at once: low-bit weights, a compressed key-value cache and speculative decoding. Studies across languages mostly test one at a time. We audit combinations in Qwen2.5-Instruct (1.5B and 3B) across 11 languages, with preregistered hypotheses and simulated quantization. On reading comprehension, 8-bit weights change accuracy by less than one point in every language, while 3-bit weights cost up to 52. English tests can miss the harm: at 3B with 4-bit weights and a cache cut to 256 tokens, English loses 2.3 points and Bengali 9.2, of which Shapley values assign 8.1 to the cache. Which languages lose most depends on the metric. As a share of above-chance accuracy, losses follow token count or low baseline accuracy in 9 of 22 configurations; in points they do so in 2 and point the other way in 7. We find no significant case where low-bit weights and cache eviction make each other worse. In our timed setup (one T4, batch size 1, a 0.5B draft), speculative decoding runs at 0.52 to 0.73 times plain speed, slower in every language. We recommend reporting each language, in points and as a share, beside its accuracy before optimization.

## 1. Introduction

Teams that serve language models rarely use one optimization alone. They store weights in fewer bits, compress the key-value (KV) cache, and let a small draft model propose tokens for a larger one to verify. Each technique is usually judged by an average score, often on English. An average can hide a cost that falls on a few languages.

There are reasons to expect such costs. The same passage needs more tokens in some languages than in others ([Petrov et al., 2023](https://arxiv.org/abs/2305.15425); [Ahia et al., 2023](https://doi.org/10.18653/v1/2023.emnlp-main.614)). In our data a Telugu prompt takes 6.45 times as many tokens as its English parallel, and a Bengali prompt 4.68 times. A cache budget fixed in tokens therefore keeps less of a Telugu text. Languages also differ in how well the model handles them before any optimization, which limits how much accuracy they can lose.

Earlier work has studied these techniques one at a time across languages, or in combination without comparing languages (Section 2). In a search up to 24 December 2026 we found no study that does both. This paper asks what happens when they are combined, with three questions:

1. How does each optimization change quality and speed in each language?
2. Do the losses from weight and cache compression add up, or do they interact?
3. How much of the gap between English and another language is associated with its items (length, difficulty) and how much with a different response to the optimization?

We audit Qwen2.5-Instruct at 1.5B and 3B parameters in 11 languages. The design crosses four weight precisions with three cache policies, and adds a timed grid with speculative decoding on and off. Hypotheses and analysis were preregistered, and every later change is a dated amendment (Appendix B).

The quality results are:

- **Weight precision has the largest effect.** With the full cache, 8-bit weights change Belebele accuracy by less than one point in every language. 3-bit GPTQ costs up to 51.6 points at 1.5B and 35.7 at 3B.
- **Which languages lose most depends on the metric.** Measured as a share of above-chance accuracy, losses follow token premium or low baseline accuracy in 9 of 22 configurations. Measured in raw points, they do so in 2 and run the opposite way in 7.
- **We find no significant case where weight compression and cache eviction make each other worse.** The two significant interactions with eviction are both sub-additive, and one of them is a floor effect. One marginal case with the 4-bit cache does point to compounding (Japanese, Section 4.4).
- **The layer that harms the worst-served language changes with the setup.** At 3B with 4-bit weights and eviction, the cache accounts for 8.1 of the 9.2 points lost by Bengali, the worst-affected language. With 3-bit weights, the weights account for most of it.
- **Item properties do not settle the third question.** Only 69 of 220 gaps to English can be told apart from zero, and in 61 of them English loses more points. Our hypothesis about the item share is not supported.

The speed result, which is exploratory, is:

- **Speculative decoding saves no time in any language in our setup.** On a T4 at batch size 1, decoding with a 0.5B draft runs at 0.52 to 0.73 times the plain speed. At 1.5B, languages with a high token premium lose the least time, the opposite of what H1 predicts.

## 2. Related work

**Weight quantization across languages.** [Marchisio et al. (2024)](https://doi.org/10.18653/v1/2024.findings-emnlp.935) report that quantization harms non-Latin-script languages most, in models of 8B to 103B parameters. [Marie and Fujita (2025)](https://arxiv.org/abs/2508.20893) cover machine translation in 55 languages and find larger losses in low-resource languages and smaller models. [John et al. (2026)](https://arxiv.org/abs/2610.18343) report effects that depend on model and method, and [Borgersen and Goodwin (2025)](https://arxiv.org/abs/2503.03592) find for Llama 3.3 70B no significant change in English or Norwegian accuracy when the importance matrix is built from English, Norwegian or Malayalam text. We therefore treat unequal harm as a hypothesis and not as a premise. Calibration language also matters: multilingual calibration improves quantized multilingual models ([Chimoto et al., 2026](https://doi.org/10.18653/v1/2026.eacl-long.223)), and [Waskito et al. (2026)](https://doi.org/10.18653/2026.findings-aacl.9) cross calibration language with bit width.

**KV-cache compression across languages.** "Equal Tokens, Unequal Losses" ([Anonymous, 2026](https://openreview.net/forum?id=57mHZnnuEe)) shows that eviction budgets fixed in tokens penalize languages that need more tokens, and that budgets set as a share of the input remove the mean gap. Our eviction cell reproduces that kind of penalty. We do not claim it as a finding; we use it as one factor of the combined design. KV-CoRE ([Chen et al., 2026](https://arxiv.org/abs/2602.05929)) finds that the low-rank compressibility of the cache varies across languages. We test scalar 4-bit quantization of the cache instead. Our 4-bit cache follows KIVI ([Liu et al., 2024](https://arxiv.org/abs/2402.02750)).

**Speculative decoding across languages.** [Sandler et al. (2025)](https://arxiv.org/abs/2510.02128) show that draft acceptance differs between languages and rises with accuracy in the language. One of their settings is the pair we use at 3B, Qwen2.5-0.5B drafting for Qwen2.5-3B, on MGSM, so we do not claim per-language acceptance for that pair as new. [Paudel et al. (2026)](https://arxiv.org/abs/2605.30580) find moderate evidence that speculation helps low-resource languages less. [Yang (2026)](https://www.alphaxiv.org/abs/2610.speculative-decoding-token-tax-languages) measures built-in drafters in 21 languages and finds that all others trail English. We found no study of this kind that also varies weight precision or cache compression.

**Combined optimizations.** [Waheed et al. (2026)](https://doi.org/10.21203/rs.3.rs-10796407/v1) use a factorial design over weight, cache and speculative-decoding changes to study safety. [Billah and Jasia (2026)](https://arxiv.org/abs/2612.29477) measure all 32 combinations of five factors on Qwen2.5 models and show that a technique that helps alone can slow down a stack. MoEXBench ([Benazir et al., 2026](https://arxiv.org/abs/2608.21693)) finds that losses from stacked compression are not additive in mixture-of-experts models, and [Ahmed et al. (2026)](https://arxiv.org/abs/2508.00305) find that pruning and quantization compound each other's errors. None of these compares languages. We apply a factorial design to differences between languages, in quality and speed.

**Explaining language gaps.** DEPART ([Uppadhyay et al., 2026](https://doi.org/10.18653/2026.findings-emnlp.2328)) decomposes the variance of multilingual scores into language, model and benchmark parts, without compression. In paired English and Ukrainian items, [Kholodniak (2026)](https://arxiv.org/abs/2612.23549) finds that quantization changes more answers in Ukrainian, and that at 4 bits most of this excess disappears for Qwen2.5-3B and Llama-3.2-3B once answers are matched on their full-precision margin. Our Oaxaca–Blinder analysis asks a similar question with 11 languages, and our Shapley analysis divides the loss between optimization layers.

## 3. Method

### 3.1 Models, languages and tasks

The target models are Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct. Qwen2.5-0.5B-Instruct is the draft model ([Qwen Team, 2024](https://arxiv.org/abs/2412.15115)). The 11 languages appear in both Belebele and MGSM: English (en), German (de), French (fr), Spanish (es), Russian (ru), Chinese (zh), Japanese (ja), Thai (th), Bengali (bn), Swahili (sw) and Telugu (te).

**Belebele** ([Bandarkar et al., 2024](https://doi.org/10.18653/v1/2024.acl-long.44); 900 parallel items per language, four choices) is the primary quality outcome. We score the logits of the answer letters. **MGSM** ([Shi et al., 2023](https://arxiv.org/abs/2210.03057); 250 problems per language) measures generated answers, with greedy decoding and at most 256 new tokens; its first 30 problems per language are the speed workload. **FLORES-200** devtest ([NLLB Team, 2024](https://doi.org/10.1038/s41586-024-07335-x)) gives negative log-likelihood (NLL) on parallel sentences.

Table 1 shows what each language brings before any optimization.

**Table 1.** Belebele at FP16. Token premium is the mean ratio of prompt tokens to the English parallel. The last three columns describe the compressed caches of Section 3.2: passages cut and tokens kept by eviction to 256 tokens, and tokens held in 4 bits by the 4-bit cache. Chance accuracy is 25%.

| Language | Script | Token premium | 1.5B FP16 accuracy | 3B FP16 accuracy | Passages truncated | Passage tokens kept | Passage tokens in 4 bits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| en | Latin | 1.00 | 78.9 | 87.1 | 0.2% | 99.9% | 2.0% |
| de | Latin | 1.47 | 70.4 | 81.8 | 2.8% | 99.1% | 17.4% |
| fr | Latin | 1.53 | 71.8 | 82.0 | 3.2% | 99.1% | 17.2% |
| es | Latin | 1.45 | 70.8 | 81.0 | 2.6% | 99.4% | 16.2% |
| ru | Cyrillic | 1.70 | 71.1 | 80.8 | 10.2% | 97.7% | 24.0% |
| zh | Han | 1.08 | 76.3 | 84.4 | 0.2% | 99.9% | 4.6% |
| ja | Kana/Kanji | 1.44 | 63.7 | 76.2 | 1.7% | 99.7% | 14.0% |
| th | Thai | 2.36 | 60.8 | 74.7 | 47.2% | 86.1% | 45.0% |
| bn | Bengali | 4.68 | 39.8 | 58.9 | 96.9% | 50.0% | 71.9% |
| sw | Latin | 1.86 | 33.1 | 37.3 | 16.2% | 96.7% | 28.9% |
| te | Telugu | 6.45 | 29.9 | 38.0 | 99.4% | 36.4% | 79.7% |

### 3.2 Optimizations

**Weights.** FP16; 8-bit round-to-nearest (W8); 4-bit and 3-bit GPTQ ([Frantar et al., 2023](https://arxiv.org/abs/2210.17323); W4, W3) with groups of 128. GPTQ calibration uses 128 windows of 2,048 tokens from Wikipedia, either English only or an equal mix of the 11 languages. Quantization is simulated: weights are quantized, converted back to FP16 and run with standard kernels. This measures quality. It does not measure the memory use or speed of real low-bit kernels.

**KV cache.** The full FP16 cache; a 4-bit cache following KIVI (keys per channel, values per token, groups of 32, the latest 128 tokens in FP16); or eviction to 256 tokens, which keeps the first 4 and the most recent tokens ([Xiao et al., 2024](https://arxiv.org/abs/2309.17453)). In Belebele the policy is applied to the passage before the question is read, so it cannot use the question. In MGSM it is applied after the prompt and kept up during generation.

**Speculative decoding** ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192); [Chen et al., 2023](https://arxiv.org/abs/2302.01318)). Off, or greedy with four draft tokens per round. It is timed with the full cache and with eviction.

### 3.3 Design

The quality grid crosses four weight levels and three cache policies on both models and both tasks. The main analysis uses multilingual calibration and one calibration seed. On 1.5B Belebele, W4 and W3 are repeated with both calibration sets and three seeds. This gives 858 runs. H1 to H3 are tested on Belebele with multilingual calibration, seed 0; MGSM and the calibration comparison are descriptive.

The speed grid has 264 runs at batch size 1. At 1.5B it times all 12 cells without a draft model, and the 8 cells with the full cache or eviction also with one. At 3B it times FP16 and W4 with the full cache, with and without the draft. The combination of speculative decoding and the 4-bit cache is missing because its exactness check was not resolved (Section 3.4).

### 3.4 Validity checks

- **Baselines.** The FP16 harness was compared item by item with lm-evaluation-harness ([Gao et al., 2024](https://doi.org/10.5281/zenodo.12608602)) and passed the preset limit of one point per task.
- **GPTQ.** Our W4 differs from GPTQModel ([ModelCloud.ai, 2024](https://github.com/ModelCloud/GPTQModel)), with the same calibration windows, by a mean absolute perplexity gap of 1.72% on FLORES (limit 2%). An earlier version failed this check, and its runs were replaced (Appendix B).
- **Published direction.** In raw Belebele points, our 1.5B replication did not reproduce the published result that quantization harms other languages more than English. In FLORES NLL, under W4 with English calibration, the relative increase is significantly larger than English's in 9 of 10 languages and smaller in Swahili. The rule that counts this as reproduced was written after the raw-points result was seen.
- **Speculative decoding.** We required speculative output to equal plain greedy output token for token. In FP16 this failed: 93 of 110 prompts matched with the full cache, 95 with eviction and 91 with the 4-bit cache. In FP32 all 110 matched under each policy, and every FP16 difference started at a near-tie between the two most likely tokens (at most 0.031 logits apart). These prompts used the 1.5B FP16 model. For the full cache and eviction, our preset diagnostic rule attributes the differences to rounding. For the 4-bit cache it did not reach a verdict. We therefore report the agreement rate beside every speed result and do not call the outputs identical.

### 3.5 Analysis

All quality effects are changes from FP16 with the full cache on the same items. Intervals are 95% percentile intervals from 2,000 bootstrap resamples of items ([Efron, 1979](https://doi.org/10.1214/aos/1176344552)), with one draw shared across languages. Tests of single changes are corrected with the [Benjamini and Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) procedure at q = 0.05 over all 814 comparisons of a language and configuration on both tasks. This family includes the repeats over calibration sets and seeds. Restricted to the 484 comparisons of the main grid, the correction changes three results from significant to not significant and none the other way: Russian at 3B W4 with eviction on Belebele, and two last-number MGSM results that we do not claim.

- **H1: gaps grow with token premium and with lower FP16 accuracy.** For each configuration we compute the Spearman correlation of each language's loss with each predictor, over the ten languages other than English. H1 holds if at least one interval excludes zero on the predicted side. Loss is the share of above-chance accuracy lost. This metric was chosen after raw points had shown a floor effect in the replication data, so raw points are always reported beside it. FP16 accuracy is also part of this metric, through its denominator, so noise in it can create a correlation between the two. Token premium is not part of the metric.
- **H2: at least one language has a weight × cache interaction.** We test the interaction on the logit of correctness with a binomial generalized estimating equation (GEE; [Liang and Zeger, 1986](https://doi.org/10.1093/biomet/73.1.13)) clustered by item, fitted in statsmodels ([Seabold and Perktold, 2010](https://doi.org/10.25080/Majora-92bf1922-011)), corrected within each family of 11 languages.
- **H3: item properties explain less than half of the gap in at least three languages with non-Latin scripts.** A pooled Oaxaca–Blinder decomposition ([Oaxaca, 1973](https://doi.org/10.2307/2525981); [Blinder, 1973](https://doi.org/10.2307/144855)) compares each language with English, using token count, item length and FP16 gold log-probability. It is descriptive, not causal.

Speed is measured as plain time divided by treated time on the same problems, within one model and one weight level. Because low-bit weights are simulated, times are not compared between weight levels.

## 4. Quality results

This section uses multilingual calibration, seed 0, except Section 4.8, which compares calibration sets and seeds. All parts report Belebele, the primary outcome, except Section 4.6, which reports MGSM.

### 4.1 Weight precision has the largest effect

![Figure 1: change in Belebele accuracy for 8-bit, 4-bit and 3-bit weights in 11 languages](figures/paper/fig1_precision.png)

**Figure 1.** Change in Belebele accuracy from FP16 for each weight precision, with the full cache. Lines are 95% intervals; for 8-bit weights most are shorter than the marker. Tables 2 and 3 give the values.

**Table 2.** Change in Belebele accuracy (points) from FP16 with the full cache, Qwen2.5-1.5B. Each column names the weights and then the cache, so "W8 4-bit" means 8-bit weights with the 4-bit cache. An asterisk marks a change that is significant after correction.

| Language | FP16 4-bit | FP16 evict | W8 full | W8 4-bit | W8 evict | W4 full | W4 4-bit | W4 evict | W3 full | W3 4-bit | W3 evict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | −0.1 | 0.0 | −0.1 | −0.3 | −0.1 | −8.6\* | −8.9\* | −8.6\* | −51.6\* | −51.7\* | −51.6\* |
| de | −0.7 | 0.0 | −0.1 | −0.6 | −0.1 | −6.2\* | −6.3\* | −5.9\* | −42.8\* | −42.8\* | −43.1\* |
| fr | +0.3 | −0.1 | −0.1 | +0.2 | 0.0 | −9.4\* | −9.9\* | −9.4\* | −44.8\* | −44.6\* | −45.1\* |
| es | −0.2 | +0.2 | +0.3 | 0.0 | +0.6 | −9.3\* | −10.3\* | −9.2\* | −43.3\* | −43.7\* | −43.3\* |
| ru | −0.2 | −0.3 | +0.1 | −0.3 | −0.3 | −5.3\* | −6.1\* | −5.4\* | −40.6\* | −38.8\* | −40.2\* |
| zh | +0.1 | 0.0 | +0.3 | +0.3 | +0.3 | −3.1\* | −3.0\* | −3.1\* | −42.8\* | −42.6\* | −42.8\* |
| ja | +1.1 | 0.0 | +0.7 | +1.9\* | +0.7 | −4.1\* | −5.0\* | −4.1\* | −38.9\* | −38.7\* | −38.9\* |
| th | −0.2 | −1.2 | +0.1 | +0.4 | −1.4 | −6.4\* | −7.2\* | −7.3\* | −37.0\* | −37.1\* | −37.2\* |
| bn | 0.0 | −2.0 | 0.0 | +0.9 | −2.6 | −6.4\* | −8.3\* | −6.8\* | −14.9\* | −14.7\* | −16.7\* |
| sw | −0.7 | −0.6 | 0.0 | 0.0 | −0.4 | −3.8\* | −4.3\* | −4.0\* | −6.2\* | −6.3\* | −5.7\* |
| te | +0.2 | −0.2 | +0.3 | −0.2 | −1.1 | −0.9 | −1.4 | −1.4 | −5.8\* | −5.8\* | −5.8\* |

**Table 3.** The same for Qwen2.5-3B.

| Language | FP16 4-bit | FP16 evict | W8 full | W8 4-bit | W8 evict | W4 full | W4 4-bit | W4 evict | W3 full | W3 4-bit | W3 evict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | 0.0 | 0.0 | −0.2 | −0.2 | −0.2 | −2.3\* | −2.6\* | −2.3\* | −33.1\* | −32.3\* | −33.1\* |
| de | +0.2 | 0.0 | 0.0 | +0.1 | 0.0 | −2.7\* | −3.1\* | −2.8\* | −35.7\* | −35.1\* | −35.9\* |
| fr | +0.3 | 0.0 | +0.1 | +0.3 | +0.2 | −2.4\* | −2.7\* | −2.4\* | −33.0\* | −31.8\* | −33.2\* |
| es | −0.4 | 0.0 | −0.3 | −0.6 | −0.3 | −2.1 | −2.8\* | −2.0 | −28.8\* | −28.8\* | −28.8\* |
| ru | +0.4 | −0.1 | +0.3 | +0.3 | +0.2 | −2.3\* | −3.2\* | −2.2\* | −28.7\* | −28.7\* | −28.2\* |
| zh | −0.1 | 0.0 | 0.0 | 0.0 | 0.0 | −2.8\* | −2.8\* | −2.8\* | −29.2\* | −29.3\* | −29.2\* |
| ja | −0.3 | −0.1 | −0.1 | 0.0 | −0.2 | −3.1\* | −3.2\* | −3.1\* | −21.3\* | −20.1\* | −21.4\* |
| th | 0.0 | −3.3\* | −0.7 | +0.1 | −3.7\* | −4.0\* | −5.3\* | −6.7\* | −18.9\* | −18.7\* | −19.6\* |
| bn | −0.1 | −9.0\* | +0.6 | +0.1 | −8.7\* | −2.0 | −0.9 | −9.2\* | −32.1\* | −33.8\* | −30.6\* |
| sw | +0.4 | −0.4 | +0.8 | +1.3 | 0.0 | −0.7 | −1.2 | −0.9 | −7.6\* | −9.0\* | −7.3\* |
| te | 0.0 | −2.1 | +0.3 | +0.2 | −2.3 | +0.9 | −1.0 | −3.3 | −10.4\* | −9.1\* | −9.6\* |

W8 with the full cache stays within one point of FP16 in every language, and no change is significant. W4 lowers accuracy significantly in ten of eleven languages at 1.5B and in seven at 3B. W3 is severe at both sizes. At 1.5B it brings every language to between about 24% and 34%, near the 25% chance level.

Small losses must be read against Table 1. Telugu and Swahili lose only about six points under W3 at 1.5B, but they start at 29.9% and 33.1%. They have little to lose, so this does not show robustness.

### 4.2 Cache compression

With FP16 weights, the 4-bit cache changes accuracy by at most 1.1 points in any language, and no change is significant. This does not prove that the 4-bit cache is harmless: the 128 most recent tokens stay in FP16, so it holds only 2% of the English passage tokens in 4 bits, against 72% in Bengali and 80% in Telugu (Table 1). One change with quantized weights is a gain: Japanese at 1.5B with W8 and the 4-bit cache (+1.9).

Eviction matters only where prompts exceed the budget. It truncates almost all Telugu and Bengali passages and about half of the Thai ones. At 3B with FP16 weights it costs 9.0 points in Bengali [6.1, 12.0] and 3.3 in Thai [2.0, 4.8]. Telugu, the most truncated language, shows no significant loss, but its baseline is only 38.0%. The penalty itself agrees with prior work on fixed budgets.

### 4.3 H1: the answer depends on the metric

H1 is supported in 9 of 22 configurations when loss is the share of above-chance accuracy lost. In raw points it is supported in 2, and in 7 an interval excludes zero on the opposite side, including all six W3 configurations (Appendix A).

Both readings describe the same data. Under 3-bit weights, languages the model handles well lose more points at both sizes. Measured as a share, that pattern disappears: at 3B the loss rises with token premium, while its link to FP16 accuracy is uncertain at both sizes. Neither metric should be reported alone. The choice matters when results are compared with earlier work: Marchisio et al. mainly report loss relative to FP16, while [John et al. (2026)](https://arxiv.org/abs/2610.18343) report percentage points and find that a lower baseline does not make Bavarian more fragile.

![Figure 2: accuracy loss under 3-bit weights against FP16 accuracy, in points and as a share of above-chance accuracy](figures/paper/fig2_metric.png)

**Figure 2.** The same losses under W3 with the full cache, in points (left) and as a share of above-chance accuracy (right), against FP16 accuracy. ρ is the Spearman correlation with its 95% interval over the ten languages other than English. Values above 100% mean accuracy below chance. In the 3B panels, Russian and Spanish almost coincide.

Three cautions apply. Five of the nine supported configurations involve eviction, where the link to token premium follows almost directly from a budget fixed in tokens. The contrast between the metrics does not depend on them: in the 14 configurations without eviction, H1 is supported in four as a share and in none in points, where five point the opposite way. Second, FP16 accuracy enters both sides of its own correlation with the share lost (Section 3.5). None of the nine supports rests on that correlation alone: in each, the interval for token premium also excludes zero. Third, the 22 configurations share items and a baseline, and no correction across them was preregistered. In an exploratory check without the languages that score below 40% at FP16, all nine supports remain. The other two calibration seeds at 1.5B give a less regular picture (exploratory). At W4, H1 as a share is supported in four of six further configurations; at W3, where the main seed gives no support, it is supported in three of six, all with the same seed. In points it is supported in none of these twelve.

### 4.4 H2: no significant compounding of weight and eviction damage

H2 is supported by the preregistered rule, in 3 of 132 tests. Two of them concern 3B W3 with eviction, in Bengali and Thai, and both are sub-additive: the combined loss is smaller than the sum of the parts. For Bengali this is a floor effect. W3 alone leaves it at 26.8%, so eviction has almost nothing left to remove. Thai is not at the floor (55.8%); there, eviction costs 3.3 points with FP16 weights and 0.7 with W3.

The third case, Japanese under 1.5B W4 with the 4-bit cache, has the opposite sign: the two together cost 5.0 points, more than the parts suggest (4.1 lost with W4 alone, 1.1 gained with the cache alone). It is marginal (corrected p = 0.049). Only the Bengali interaction survives correction over all 132 tests. So we have no evidence of compounding with eviction, and one weak case with the 4-bit cache. This does not contradict reports of compounding between pruning and quantization ([Ahmed et al., 2026](https://arxiv.org/abs/2508.00305)), which we do not test.

### 4.5 H3: not supported

The item share is the part of a gap to English that the decomposition assigns to token count, item length and difficulty. In no configuration is this share below one half for three languages with non-Latin scripts. Most shares cannot be interpreted, because only 69 of 220 gaps have an interval that excludes zero. Of these 69, seven have a share below one half, all in Chinese at 1.5B. In 61 of the 69, English is the language that loses more raw points. FP16 log-probability also carries the floor effect, so a large item share is not evidence that languages are treated equally.

### 4.6 Generated answers (MGSM, exploratory)

MGSM answers are free text, so a score depends on how the final answer is read. Our primary score takes the last number in the output, as lm-evaluation-harness does. A second score takes the first number after the last answer word, such as "answer" or its equivalent in each language. We wrote the second one after seeing outputs. In a blind check, two readers judged a sample of outputs: a language model (Claude), which read 440, and one of the authors, who read 88 of them in the main check. The author does not read most of the 11 languages and worked from English translations written by the same language model, so the two readers are not independent (see the statement on AI assistance). The answer word matched both readers more often than the last number did, but neither extractor matched a reader's answer on much more than half of the outputs. More than half of the misses are outputs in which the reader found no final answer but the extractor still returned a number. Where the reader did find one, the answer word matched it in 75% of outputs (Claude) and 79% (the author), and the last number in 66% and 70%. The two readers differ mostly on the same question, whether an answer was stated at all; where both read a number, they agree on 48 of 52. We therefore claim a change only if both scores give the same sign and both are significant after correction.

**Table 4.** MGSM accuracy at FP16 (%) and change from it (points), full cache: last number / answer word. An asterisk marks a change that is significant with both.

| Language | 1.5B FP16 | 1.5B W8 | 1.5B W4 | 1.5B W3 | 3B FP16 | 3B W8 | 3B W4 | 3B W3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | 61.2 / 61.2 | +1.6 / +1.6 | −14.8 / −11.2\* | −57.6 / −57.2\* | 52.0 / 53.6 | +0.8 / +3.2 | −20.4 / −19.2\* | −34.4 / −31.6\* |
| de | 22.4 / 27.2 | +2.4 / +0.8 | −4.4 / −7.2 | −19.6 / −23.6\* | 55.6 / 56.8 | −2.4 / −2.0 | −12.8 / −12.8\* | −46.4 / −48.4\* |
| fr | 34.0 / 38.4 | −2.8 / −3.6 | −6.8 / −11.6 | −30.4 / −34.8\* | 50.0 / 51.6 | −4.0 / −2.0 | −13.6 / −10.4\* | −41.6 / −39.2\* |
| es | 42.0 / 45.2 | 0.0 / −1.6 | −15.2 / −12.4\* | −39.6 / −42.8\* | 44.4 / 48.0 | −2.4 / −3.6 | −1.6 / −4.8 | −26.8 / −29.6\* |
| ru | 20.8 / 36.4 | +2.4 / −0.8 | +2.8 / −5.2 | −16.8 / −32.8\* | 47.2 / 49.6 | 0.0 / 0.0 | −6.0 / +2.4 | −39.2 / −33.6\* |
| zh | 51.2 / 51.2 | −2.8 / −2.8 | −19.6 / −10.4\* | −46.4 / −46.0\* | 67.2 / 66.8 | −1.6 / −2.8 | −12.8 / −10.8\* | −53.6 / −47.2\* |
| ja | 16.0 / 20.0 | +0.8 / −0.8 | −6.8 / −7.2\* | −14.0 / −17.6\* | 38.0 / 36.8 | −1.6 / +3.2 | −14.4 / −16.0\* | −32.8 / −30.0\* |
| th | 11.2 / 18.0 | −2.8 / −0.4 | −6.4 / −6.0 | −10.0 / −17.2\* | 30.0 / 36.8 | −1.2 / +0.4 | −13.2 / −9.6\* | −26.4 / −32.8\* |
| bn | 5.2 / 5.2 | −0.8 / −0.4 | +0.8 / +0.8 | −4.0 / −4.4\* | 12.4 / 12.0 | −3.6 / −3.2\* | −7.2 / −7.6\* | −9.2 / −8.4\* |
| sw | 2.8 / 2.8 | −0.4 / −0.4 | −1.2 / −1.2 | −2.0 / −1.6 | 4.8 / 2.4 | −0.8 / +0.4 | −1.2 / −0.4 | −3.6 / −1.2 |
| te | 0.8 / 0.4 | +1.2 / +1.2 | +2.0 / +2.0 | −0.4 / 0.0 | 4.0 / 3.6 | +1.2 / +1.6 | −1.2 / −1.2 | −3.2 / −2.8 |

Of the 242 MGSM comparisons, 87 pass, and all 87 are losses. Of these, 56 are at W3, 29 at W4 and 2 at W8 (3B Bengali, with the full cache and with eviction). Twelve further comparisons are significant with only one extractor. With FP16 weights, neither cache policy produces a significant change with either extractor.

The pattern agrees with Belebele: weight precision has the largest effect, and languages with a higher baseline tend to lose more points. Languages that solve few problems at FP16 cannot lose many. Telugu solves 0.8% at 1.5B and 4.0% at 3B, so it shows no significant loss under both scores.

The 256-token limit is part of the result. Under W3 and W4, outputs reach the limit more often in most languages, though not in all. By the last-number score, 84% of the answers lost at 3B W4 had reached the limit. Truncation is not the whole explanation: among problems where neither output reached the limit, accuracy at 3B still falls from 73.6% to 67.3% under W4 and to 35.2% under W3 (from 72.5%; the sets of problems differ). These problems are a selected and easier group, so the figures describe them only. The changes in Table 4 are losses of accuracy within a fixed output budget, not a pure measure of reasoning.

### 4.7 Which layer causes the loss?

We split each loss between weight quantization and cache compression with Shapley values ([Shapley, 1953](https://doi.org/10.1515/9781400881970-018)). For two layers, the share of one layer is the average of its effect alone and its effect when the other layer is already in place. The two shares add up to the total loss. The analysis is descriptive: it carries no hypothesis test and no correction, and we show all combinations.

The preregistered version also includes speculative decoding as a third layer. That needs quality data for every combination, which exists only for 30 MGSM problems. If speculative decoding leaves the output unchanged, its share is zero and the other two shares stay as reported here. In FP16 this holds for most outputs but not all (Section 3.4). We therefore computed the three-layer version on those problems (1.5B with eviction), under a rule fixed beforehand: leaving speculative decoding out may move the other two shares by at most one problem (3.3 points) in any language and one point in the mean. The rule is met at W8, W4 and W3 under both answer extractors. The largest shift is 2.8 points in one language and 0.7 in the mean. Turning on the draft changed correctness in 30 of 2,640 cases with the last-number score (17 lost, 13 gained) and 29 with the answer word (13 lost, 16 gained). This supports the two-layer analysis at 1.5B on MGSM. It does not test Belebele or 3B.

**Table 5.** The language that loses most on Belebele in each combination, with its own loss in accuracy points split by layer [95% interval]. The last two columns give the total loss in English and the mean over the 11 languages, for comparison. Parts may not add up exactly because of rounding.

| Model | Weights | Cache | Language | From weights | From cache | Total | English loss | Mean loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5B | W8 | 4-bit | de | 0.0 [−0.7, 0.7] | 0.6 [−0.2, 1.3] | 0.6 [−0.4, 1.6] | 0.3 | −0.2 |
| 1.5B | W8 | evict | bn | 0.3 [−0.4, 0.9] | 2.3 [−0.7, 5.2] | 2.6 [−0.4, 5.7] | 0.1 | 0.4 |
| 1.5B | W4 | 4-bit | es | 9.7 [6.8, 12.6] | 0.6 [0.0, 1.3] | 10.3 [7.3, 13.2] | 8.9 | 6.4 |
| 1.5B | W4 | evict | fr | 9.4 [6.7, 12.1] | 0.1 [−0.1, 0.2] | 9.4 [6.8, 12.1] | 8.6 | 5.9 |
| 1.5B | W3 | 4-bit | en | 51.6 [47.8, 55.4] | 0.1 [0.0, 0.3] | 51.7 [48.0, 55.6] | 51.7 | 33.3 |
| 1.5B | W3 | evict | en | 51.6 [47.9, 55.4] | 0.0 [0.0, 0.0] | 51.6 [47.9, 55.4] | 51.6 | 33.7 |
| 3B | W8 | 4-bit | es | 0.2 [−0.2, 0.7] | 0.3 [0.1, 0.7] | 0.6 [0.0, 1.1] | 0.2 | −0.2 |
| 3B | W8 | evict | bn | −0.4 [−1.2, 0.3] | 9.1 [6.2, 12.1] | 8.7 [5.7, 11.7] | 0.2 | 1.4 |
| 3B | W4 | 4-bit | th | 4.7 [2.6, 6.7] | 0.7 [0.0, 1.3] | 5.3 [3.1, 7.6] | 2.6 | 2.6 |
| 3B | W4 | evict | bn | 1.1 [−0.9, 3.1] | 8.1 [5.4, 10.8] | 9.2 [6.0, 12.7] | 2.3 | 3.4 |
| 3B | W3 | 4-bit | de | 35.5 [32.0, 39.1] | −0.4 [−1.2, 0.5] | 35.1 [31.6, 38.6] | 32.3 | 25.2 |
| 3B | W3 | evict | de | 35.8 [32.2, 39.3] | 0.1 [−0.2, 0.4] | 35.9 [32.3, 39.4] | 33.1 | 25.2 |

With 3-bit weights, the weights account for nearly all of the largest loss at both sizes. At 3B with 8-bit or 4-bit weights and eviction, the largest loss is in Bengali and comes mostly from the cache: all of the 8.7 points under W8, and 8.1 of 9.2 under W4. The measured cells in Table 3 show the same. Starting from W4 with eviction, keeping the full cache lowers the largest loss in any language from 9.2 points (Bengali) to 4.0 (Thai), while returning to FP16 weights leaves it at 9.0 (Bengali).

**Table 6.** The same split for each language under eviction: from weights / from cache. An asterisk marks an uncorrected 95% interval that excludes zero.

| Language | 1.5B W8 | 1.5B W4 | 1.5B W3 | 3B W8 | 3B W4 | 3B W3 |
| --- | --- | --- | --- | --- | --- | --- |
| en | 0.1 / 0.0 | 8.6\* / 0.0 | 51.6\* / 0.0 | 0.2 / 0.0 | 2.3\* / 0.0 | 33.1\* / 0.0 |
| de | 0.1 / 0.0 | 6.1\* / −0.2 | 42.9\* / 0.2 | 0.0 / 0.0 | 2.7\* / 0.1 | 35.8\* / 0.1 |
| fr | 0.0 / 0.0 | 9.4\* / 0.1 | 44.9\* / 0.2 | −0.2 / −0.1 | 2.4\* / 0.0 | 33.1\* / 0.1 |
| es | −0.3 / −0.2 | 9.4\* / −0.2 | 43.4\* / −0.1 | 0.3 / 0.0 | 2.1\* / −0.1 | 28.8\* / 0.0 |
| ru | −0.1 / 0.4\* | 5.2\* / 0.2 | 40.2\* / 0.0 | −0.3 / 0.1 | 2.2\* / 0.0 | 28.4\* / −0.2 |
| zh | −0.3 / 0.0 | 3.1\* / 0.0 | 42.8\* / 0.0 | 0.0 / 0.0 | 2.8\* / 0.0 | 29.2\* / 0.0 |
| ja | −0.7 / 0.0 | 4.1\* / 0.0 | 38.9\* / 0.0 | 0.1 / 0.1 | 3.1\* / 0.1 | 21.3\* / 0.1 |
| th | 0.1 / 1.4\* | 6.3\* / 1.1 | 36.5\* / 0.7 | 0.5 / 3.2\* | 3.7\* / 3.0\* | 17.6\* / 2.0\* |
| bn | 0.3 / 2.3 | 5.6\* / 1.2 | 14.8\* / 1.9\* | −0.4 / 9.1\* | 1.1 / 8.1\* | 26.8\* / 3.7\* |
| sw | −0.1 / 0.5 | 3.6\* / 0.4 | 5.7\* / 0.0 | −0.6 / 0.6 | 0.6 / 0.3 | 7.2\* / 0.1 |
| te | 0.3 / 0.8 | 1.1 / 0.4 | 5.7\* / 0.1 | −0.1 / 2.4 | 0.2 / 3.2\* | 8.9\* / 0.6 |

![Figure 3: Belebele accuracy loss from 4-bit weights and from cache eviction in 11 languages](figures/paper/fig3_attribution.png)

**Figure 3.** Loss under W4 with eviction, split between the two layers. Lines are 95% intervals. Values below zero are gains.

The two layers reach different languages. Weight quantization at 4 bits costs the well-served languages 2 to 9 points. Eviction costs almost nothing there and falls on Thai, Bengali and Telugu, whose passages exceed the budget. The share of the 4-bit cache is within 1.2 points of zero in every language, and the largest value is a gain (Japanese, 1.5B W8).

Two cautions apply to Table 5. The language is chosen because its loss is the largest, so noise pushes its total upward, and small totals are overstated. The intervals treat the choice of language as fixed; at 1.5B W4 with eviction, for example, French and Spanish are only 0.2 points apart.

Our analysis plan also named a split of the maximum itself, which takes the largest loss of any language separately for each layer and for both. We do not interpret it, because its parts can come from different languages. At 3B W3 with eviction it assigns 4.6 points to the cache, more than the cache costs in any single language (Table 6). The values are in `docs/paper1/figures/audit_full_shapley.csv` (target `worst`).

### 4.8 Calibration language (descriptive)

At 1.5B we repeated GPTQ with English-only calibration and with three seeds per calibration set (Table 7). No test is attached.

**Table 7.** Change in Belebele accuracy (points) from FP16 at 1.5B with the full cache, by calibration set: mean of three seeds [lowest, highest seed].

| Language | W4, English | W4, multilingual | W3, English | W3, multilingual |
| --- | --- | --- | --- | --- |
| en | −3.7 [−5.1, −2.3] | −6.3 [−8.6, −4.9] | −45.0 [−52.1, −36.9] | −47.4 [−51.7, −39.0] |
| de | −6.3 [−7.3, −5.1] | −5.8 [−6.2, −5.3] | −44.5 [−47.9, −42.3] | −41.6 [−42.8, −40.9] |
| fr | −5.3 [−7.0, −4.0] | −8.0 [−9.4, −5.4] | −42.7 [−47.8, −39.0] | −41.4 [−44.8, −38.1] |
| es | −4.1 [−4.4, −3.6] | −6.9 [−9.3, −5.4] | −43.6 [−46.7, −41.7] | −39.6 [−43.3, −35.3] |
| ru | −7.7 [−8.3, −7.2] | −5.7 [−6.6, −5.1] | −42.6 [−45.6, −39.7] | −40.0 [−40.6, −39.4] |
| zh | −5.1 [−5.9, −4.0] | −3.7 [−4.3, −3.1] | −43.3 [−46.8, −37.2] | −44.9 [−48.7, −42.8] |
| ja | −4.8 [−7.2, −2.3] | −4.4 [−5.7, −3.4] | −37.4 [−38.2, −35.8] | −36.1 [−38.9, −31.2] |
| th | −7.2 [−7.9, −6.8] | −6.0 [−6.4, −5.7] | −36.7 [−37.9, −35.4] | −34.0 [−37.0, −30.6] |
| bn | −4.7 [−5.7, −3.3] | −4.4 [−6.4, −3.2] | −16.8 [−17.8, −16.1] | −15.8 [−16.4, −14.9] |
| sw | −2.7 [−3.3, −1.6] | −3.6 [−4.2, −2.9] | −10.9 [−11.1, −10.7] | −7.7 [−9.3, −6.2] |
| te | −2.7 [−3.7, −1.1] | −1.8 [−2.7, −0.9] | −8.0 [−9.1, −7.3] | −5.7 [−6.9, −4.6] |

Averaged over languages, the two sets differ little next to the spread between seeds: at W4 the mean loss is 4.5 to 5.6 points with English windows and 4.7 to 5.8 with multilingual ones. For single languages the seed ranges separate in five cases. At W4, multilingual calibration loses less in Russian and Thai and more in Spanish. At W3 it loses less in Swahili and Telugu. Three seeds are few, and the W3 accuracies are near chance, so we draw no conclusion about which set to prefer. The spread itself matters for the rest of Section 4: in one language, two seeds of the same setup can differ by several points.

The seed of the main analysis, seed 0, lies on the harsh side. With the full cache, its loss is the largest of the three seeds in six of eleven languages at W4 and in six at W3. Its mean loss is 5.8 points at W4, against 5.1 over the three seeds, and 33.5 at W3, against 32.2. In English at W4 it is 8.6 against 6.3. The 1.5B losses in Tables 2, 5 and 6 should be read with this in mind. The main pattern holds for every seed: W4 lowers accuracy significantly in nine or ten languages, and W3 in all eleven. The 3B models have one seed each, so we cannot say where they lie.

## 5. Speed results

All speed results are exploratory, because the rules for the tables were fixed after the first of three sessions had been read. The setting is one Tesla T4, batch size 1, a 0.5B draft in FP16, blocks of four proposed tokens, and our own decoding loop on the first 30 MGSM problems. Ratios are comparable only within one model and weight level. The 1.5B runs used Kaggle and the 3B runs Modal.

### 5.1 Speculative decoding is slower in every language

In all 110 combinations of language and configuration, decoding with the draft takes longer than plain decoding. The speedup lies between 0.52 and 0.73, and no 95% interval goes above 0.747 (Table 8, Figure 4). Results with eviction are close to those with the full cache (`docs/paper1/figures/speed_speculative.csv` lists all of them).

**Table 8.** Speedup from speculative decoding with the full cache: plain time divided by speculative time [95% interval over problems]. Below 1 is slower.

| Language | 1.5B FP16 | 1.5B W8 | 1.5B W4 | 1.5B W3 | 3B FP16 | 3B W4 |
| --- | --- | --- | --- | --- | --- | --- |
| en | 0.60 [0.58, 0.62] | 0.59 [0.57, 0.62] | 0.59 [0.57, 0.61] | 0.56 [0.53, 0.59] | 0.73 [0.71, 0.75] | 0.73 [0.71, 0.75] |
| de | 0.57 [0.55, 0.59] | 0.57 [0.54, 0.59] | 0.59 [0.57, 0.61] | 0.59 [0.57, 0.61] | 0.61 [0.60, 0.63] | 0.52 [0.49, 0.56]† |
| fr | 0.57 [0.55, 0.59] | 0.57 [0.55, 0.58] | 0.56 [0.55, 0.58] | 0.52 [0.50, 0.55] | 0.63 [0.60, 0.65] | 0.66 [0.63, 0.69] |
| es | 0.57 [0.55, 0.59] | 0.56 [0.54, 0.58] | 0.57 [0.55, 0.58] | 0.56 [0.52, 0.61] | 0.61 [0.58, 0.63] | 0.59 [0.57, 0.61] |
| ru | 0.58 [0.56, 0.60] | 0.58 [0.57, 0.60] | 0.57 [0.54, 0.60] | 0.54 [0.51, 0.57] | 0.66 [0.64, 0.69] | 0.62 [0.57, 0.66] |
| zh | 0.59 [0.57, 0.61] | 0.59 [0.57, 0.60] | 0.56 [0.54, 0.58] | 0.52 [0.50, 0.54] | 0.67 [0.65, 0.70] | 0.64 [0.61, 0.67] |
| ja | 0.56 [0.54, 0.58] | 0.56 [0.54, 0.58] | 0.58 [0.57, 0.60] | 0.59 [0.56, 0.62] | 0.60 [0.58, 0.62] | 0.57 [0.54, 0.59] |
| th | 0.61 [0.59, 0.63] | 0.61 [0.59, 0.63] | 0.58 [0.56, 0.60] | 0.65 [0.62, 0.67] | 0.69 [0.67, 0.71] | 0.67 [0.65, 0.69] |
| bn | 0.62 [0.60, 0.64] | 0.62 [0.60, 0.64] | 0.61 [0.58, 0.63] | 0.60 [0.59, 0.62] | 0.64 [0.62, 0.66] | 0.65 [0.62, 0.68] |
| sw | 0.63 [0.61, 0.65] | 0.63 [0.62, 0.65] | 0.65 [0.63, 0.67] | 0.64 [0.60, 0.66] | 0.67 [0.63, 0.70] | 0.66 [0.63, 0.70] |
| te | 0.62 [0.59, 0.65] | 0.60 [0.57, 0.63] | 0.64 [0.62, 0.66] | 0.66 [0.63, 0.68] | 0.70 [0.68, 0.73] | 0.66 [0.63, 0.69] |

† A slow period of the machine covers 12 of these 30 problems; without them the value is 0.59 (Section 5.4).

![Figure 4: speedup from speculative decoding in 11 languages, below 1 in every configuration](figures/paper/fig4_speed.png)

**Figure 4.** Speedup from speculative decoding in all timed configurations. The dashed line marks no change. Compare values only within a panel. Lines are 95% intervals over problems and leave out machine drift. The low German value at 3B, 4-bit is affected by a slow machine (Section 5.4). Many outputs stop at the 256-token limit (Table 9).

The draft is not rejected often. Between 58% and 80% of its tokens are accepted, and the number of target calls falls by almost half. The time is lost elsewhere. In this setup one draft call takes about 0.88 of a 1.5B target call and 0.70 to 0.73 of a 3B one, although the draft has three to six times fewer parameters, and each round needs five of them.

**Table 9.** Full cache: accepted draft tokens (%) / outputs identical to plain decoding (of 30) / speculative outputs that reach the 256-token limit (%).

| Language | 1.5B FP16 | 1.5B W8 | 1.5B W4 | 1.5B W3 | 3B FP16 | 3B W4 |
| --- | --- | --- | --- | --- | --- | --- |
| en | 72 / 28 / 20 | 71 / 28 / 23 | 71 / 27 / 37 | 66 / 23 / 87 | 76 / 24 / 60 | 75 / 28 / 90 |
| de | 67 / 29 / 87 | 66 / 28 / 80 | 70 / 23 / 83 | 71 / 24 / 97 | 60 / 27 / 53 | 58 / 27 / 50 |
| fr | 67 / 26 / 100 | 66 / 25 / 100 | 66 / 23 / 100 | 58 / 20 / 97 | 62 / 27 / 40 | 64 / 23 / 80 |
| es | 66 / 26 / 47 | 65 / 26 / 43 | 67 / 24 / 73 | 62 / 23 / 97 | 62 / 26 / 63 | 62 / 27 / 67 |
| ru | 69 / 23 / 77 | 70 / 28 / 83 | 66 / 22 / 57 | 64 / 26 / 97 | 67 / 24 / 47 | 64 / 25 / 53 |
| zh | 70 / 28 / 40 | 69 / 28 / 43 | 65 / 24 / 80 | 60 / 24 / 87 | 69 / 27 / 27 | 65 / 29 / 30 |
| ja | 66 / 23 / 90 | 65 / 29 / 83 | 69 / 28 / 100 | 70 / 24 / 100 | 58 / 28 / 43 | 58 / 25 / 80 |
| th | 74 / 26 / 100 | 73 / 28 / 97 | 69 / 28 / 100 | 79 / 27 / 100 | 69 / 26 / 87 | 69 / 25 / 97 |
| bn | 74 / 28 / 97 | 75 / 28 / 97 | 74 / 24 / 93 | 72 / 25 / 100 | 63 / 25 / 100 | 65 / 25 / 97 |
| sw | 77 / 26 / 97 | 77 / 26 / 97 | 79 / 25 / 100 | 78 / 28 / 100 | 67 / 23 / 100 | 68 / 23 / 100 |
| te | 74 / 28 / 60 | 73 / 28 / 57 | 79 / 27 / 93 | 80 / 26 / 97 | 73 / 25 / 87 | 67 / 26 / 80 |

### 5.2 How much of this is our loop?

Our loop feeds the correction token of each round to the target and to the draft in calls of their own. A leaner loop would start the next block with that token and save both calls. From the logged times we project what this would give. Saving the target call alone leaves every combination slower than plain decoding (at most 0.89). Saving both calls still leaves every 1.5B combination slower (at most 0.93). At 3B it would put English at 1.05 in FP16 and W4, and Telugu at 1.01 in FP16; the other languages stay below 1. These are projections and not measurements. They show that the slowdown at 1.5B does not depend on this detail, and that the result at 3B may.

### 5.3 Which languages lose least time?

Languages in which more draft tokens are accepted lose less time (Spearman ρ between 0.89 and 0.99 within each configuration). This is mostly mechanical. The order of the languages is less expected. Applied to speed, H1 predicts that languages with a higher token premium gain less than English. At 1.5B the opposite holds in all eight configurations: the correlation is between −0.69 and −0.87, and every interval excludes zero. Swahili or Telugu has the highest ratio in seven of the eight configurations and Thai in the other. Low FP16 accuracy also goes with smaller slowdowns there. At 3B the token-premium correlation is −0.52 in FP16 and −0.44 in W4, with intervals that exclude zero (the second barely, and in the cell with the slow machine), and the accuracy correlation is not distinguishable from zero. English has the highest ratio at 3B. The configurations share problems and a draft model, so they are not independent confirmations.

[Sandler et al. (2025)](https://arxiv.org/abs/2510.02128) report per-language acceptance for our 3B pair on this task and find that acceptance rises with accuracy. Our 1.5B pair leans the other way. We did not test why. One possible reason is that the 0.5B and 1.5B models make similar, predictable errors in languages they handle poorly.

Compressed caches do not speed up plain decoding at 1.5B. Our simulated 4-bit cache costs 7% to 10% more time per token in every language and weight level. Eviction changes the time per token by at most 3%. It can still change the time per answer through the length of the output: in Telugu, answers take 1.45 times as long under FP16 and 1.51 times under W8, because they become longer.

### 5.4 Reliability of the timings

- **Output changes.** Speculative and plain outputs are identical in 269 to 302 of 330 problems per configuration. Section 3.4 attributes such differences to rounding for the 1.5B FP16 model. We did not repeat that diagnosis for quantized weights or for 3B, where agreement is lower in some configurations.
- **Capped outputs.** Between 64% and 97% of outputs per configuration reach the token limit. Seconds per problem are therefore capped times and not times to an answer.
- **Machine drift.** On Kaggle, repeated cells moved by up to 6.2%. At 3B W4 on Modal, time per target call moved by about 10% during the session. In the German run with the draft, 12 of 30 problems were more than 10% slower per call than the median of that run, around a lost connection to the machine. Without them the ratio is 0.59 instead of 0.52. The same check applied to every run changes the other ratios by about 0.01 at most.

## 6. Discussion

### 6.1 An English test or an average can mislead in both directions

At 3B with 4-bit weights and eviction, English loses 2.3 points, the mean over the 11 languages is 3.4, and Bengali loses 9.2 (Tables 3 and 5). With 8-bit weights and eviction the three values are 0.2, 1.4 and 8.7. Someone who tested the second setup only in English would see almost no cost.

The error can also go the other way. With 3-bit weights at 1.5B, English loses more points than any other language. A test in English would then overstate the loss in points elsewhere, although not the share of skill lost, because every language ends close to chance.

The remedy is simple in principle: report each language, with its accuracy before optimization. A single worst-case number is useful for comparing setups, but it hides which language is affected and it is pushed upward by noise.

### 6.2 The useful repair depends on which layer does the harm

In the example above, the loss of the worst-served language comes mostly from the cache. Restoring FP16 weights leaves the worst loss at 9.0 points. Keeping the full cache lowers it to 4.0. More precise weights therefore cannot repair this setup, however they are allocated across the network, if FP16 is the best they can reach. With 3-bit weights the reverse holds: the weights account for most of the loss.

An audit of one technique at a time would find both harms. Measuring them together shows how the loss of a real configuration divides between them, and tests whether one changes the other.

For eviction, prior work suggests a direct remedy: set the budget as a share of the input and not as a number of tokens (Section 2). We added an exploratory cell for this at 1.5B (Appendix B), but it tested nothing: almost all English passages are shorter than 256 tokens, so the scaled budgets never cut any passage.

Our results do not rank the two cache policies. The 4-bit cache cost much less accuracy than eviction in the languages with long prompts, but the two do not save the same amount of memory, and in short prompts much of the 4-bit cache is still in FP16. A fair ranking needs matched memory and longer inputs.

### 6.3 Points and shares answer different questions

A loss in points says how many more answers are wrong. A loss as a share of above-chance accuracy says how much of the measured skill is gone. Under 3-bit weights, points lost rise clearly with FP16 accuracy, while the share lost leans the other way, with intervals that include zero. The reason is partly arithmetic: a language that starts near chance has few points to lose.

This matters for the claim that compression harms low-resource languages most. On our data the claim can look right or wrong depending on the metric. Studies that report only one of the two are hard to compare. We suggest reporting both, together with the FP16 score and the chance level, and treating languages near chance as uninformative and not as robust.

The share has its own weakness. Its denominator is small for weak languages, so the same number of changed answers moves it more. At 1.5B, Telugu is only 4.9 points above chance.

### 6.4 What the hypothesis tests do and do not show

We found no significant case where weight compression and cache eviction make each other worse. This is not proof that the damages add up. Interactions are harder to detect than single effects, three languages score below 40% at 1.5B, and few languages have prompts long enough for eviction to matter. We also tested one eviction policy with one budget.

H3 is not supported, but most gaps between English and another language were too uncertain to divide. Where they could be divided, English was usually the language that lost more points. The analysis therefore says little about why a weaker language would lose more, which was the original question.

Our results also differ in direction from those of [Marie and Fujita (2025)](https://arxiv.org/abs/2508.20893), who find that in machine translation languages with lower baselines suffer more. Their metric has no chance floor, and ours does. That may explain the difference, and our FLORES results fit this reading. NLL has no such floor, and at 1.5B under W4 with multilingual calibration its relative increase is significantly larger than in English in eight of ten languages; Spanish does not differ and Swahili increases less. At W3 it is larger in six, smaller in Japanese and Swahili, and not different in Spanish and Chinese. We did not test this explanation directly.

### 6.5 Speed

In our setting speculative decoding helps no language. The result is about one GPU, one request at a time, one small draft and one decoding loop, and it should not be read as a statement about speculative decoding in general. It does show that the acceptance rate is not enough to judge a draft model: 58% to 80% of the proposals were accepted, and decoding was still slower, because each round needs five draft calls and one of them costs 0.70 to 0.88 of a target call.

The costs of the layers do not fall on the same languages. Eviction at 3B hurts Bengali, Telugu and Thai most in accuracy (Section 4.7), while Thai and Telugu are among the languages that lose least time to speculative decoding there. An audit that measures one layer, or only quality or only speed, would name different languages as the ones that pay. The speed grid has no 3B runs with eviction, so we have not measured both costs in one configuration at that size.

## 7. Limitations

- **One model family, two small sizes.** Results may differ for other families and larger models. At 1.5B, three languages score below 40% at FP16, which limits what their losses can show.
- **One speed setup.** All timings use a T4, batch size 1, a 0.5B draft and our own loop, which makes two avoidable calls per round (Section 5.2). 30 problems per language were timed, mostly at the token limit.
- **Simulated quantization.** We measure quality, not the memory or speed of low-bit kernels.
- **Chance level.** Under W3 at 1.5B every language is within nine points of chance, so differences there say little.
- **Eleven languages.** Correlations across ten languages have wide intervals, and token premium and baseline accuracy are themselves related.
- **One calibration seed in the main analysis.** At 1.5B W4 with multilingual calibration, accuracy in one language varies by up to 4.0 points across three seeds with the full cache (Table 7) and up to 5.1 with the 4-bit cache (Spanish). The main seed gives larger losses than the average seed (Section 4.8). Item intervals do not include this variation, and at 3B we did not measure it.
- **A fixed eviction budget** is partly a token-premium treatment by construction.
- **Analysis choices made after seeing data.** The H1 loss metric and the replication rule followed the replication results. Appendix B lists the amendments.
- **Generated answers.** MGSM scores depend on answer extraction and on the 256-token limit. We require two extractors to agree, but both can miss an answer in the same way.
- **The two readers in the extraction check are not independent.** One is a language model, and the other used its translations. They agreed on 60 of the 90 labels in the main check, which include two repeated outputs.
- **Letter scoring.** Under heavy quantization, answers collapse toward one letter, so Belebele then measures letter preference as well as reading.

## 8. Conclusion

We measured how low-bit weights, compressed caches and speculative decoding affect 11 languages in two small models. Averages and English scores can hide a large loss in one language, and can also overstate it. The layer that causes the loss changes with the setup, so the repair does too. Whether low-resource languages lose most depends on whether loss is counted in points or as a share of skill. In our timed setup, speculative decoding helped no language. We recommend that evaluations of a serving stack report every language, in points and as a share of above-chance accuracy, with the accuracy before optimization, and test the stack as it will be deployed.

*To do before submission (not part of the paper):*

- Repeat the prior-art search in the week of submission.
- Venue format and author block. Confirm the statements below against the venue's policy, and use an anonymized copy of the code and data if review is double-blind.
- Release: the dataset is public since 25 December 2026. Still to do: tag the code version. The working dataset `Heavy-Dervish1205/whopays-results` is private and should stay so: its `lmeval-*` folder and its history hold full benchmark items with answers.
- The author must confirm the statement on AI assistance, above all what the author checked in person, and add the model versions.
- Optional: a timed 3B run of the leaner decoding loop.

## Data and code availability

**Code.** The code, run configurations, notebooks, tests, preregistration with its amendments, and the tables behind every figure are public at https://github.com/SVamseekar/whopays under the Apache License 2.0. The preregistration's version history is part of the repository; it was not lodged with an external registry.

**Results.** We release the logged rows of the 858 audit runs, the 264 speed runs, the FLORES replication, the exploratory eviction cell, and the validity checks of Section 3.4 as a Hugging Face dataset at https://huggingface.co/datasets/Heavy-Dervish1205/whopays-audit (revision `44f515e`). The lm-evaluation-harness logs contain full benchmark items, so we release only their item IDs and scores. Each row records the run configuration and its hash, item ID, prediction, code version, library versions and GPU. Belebele rows hold item IDs, answer indices and scores, not passages or questions. MGSM rows also hold the generated text, which can repeat parts of a problem. The licence is CC BY-SA 4.0, the licence of the benchmarks. The reader labels of Section 4.6 are included. We do not release quantized weights; the code and the logged calibration article IDs allow them to be rebuilt.

**Third-party material.** We do not redistribute the benchmarks or models. Their licences, as stated on their Hugging Face pages on 25 December 2026, are in the table.

| Material | Version used | Licence |
| --- | --- | --- |
| Belebele (`facebook/belebele`) | `7899cdf` | CC BY-SA 4.0 |
| MGSM (`juletxara/mgsm`) | `b2f13d4` | CC BY-SA 4.0 |
| FLORES-200 (`facebook/flores`) | `71abf77` | CC BY-SA 4.0; access terms must be accepted |
| Wikipedia, dump of 1 November 2023 (`wikimedia/wikipedia`), for calibration | `b04c8d1` | CC BY-SA 3.0 and GFDL |
| Qwen2.5-0.5B-Instruct and 1.5B-Instruct | — | Apache 2.0 |
| Qwen2.5-3B-Instruct | — | Qwen Research License (non-commercial use) |

**Software and compute.** All reported runs used one Tesla T4 per job, `transformers` 5.19.0 ([Wolf et al., 2020](https://doi.org/10.18653/v1/2020.emnlp-demos.6)) and PyTorch ([Paszke et al., 2019](https://arxiv.org/abs/1912.01703)), version 2.15.0 for the audit runs and 2.16.0 for the speed runs. The five main audit sessions took 28.4 hours on a Kaggle machine with two T4s. The speed grid took 20.0 hours on Kaggle and 3.75 USD of T4 time on Modal. Baselines, replication, checks and failed runs are extra; the run log in the repository lists them.

## Ethics statement

The study uses public benchmarks and models and collects no personal data. The only human annotation is by one of the authors (Section 4.6).

Our results can be misused in two ways. A small loss in points for a weak language can be read as "compression is safe for this language", when the model could hardly do the task before. And a result for two small models of one family can be read as a fact about a language. We report the accuracy before optimization beside the losses and limit our claims to the tested setup for this reason.

The benchmarks are parallel texts, largely translated, so they may not reflect how people write or what they ask in each language. The 11 languages were chosen because both benchmarks cover them. Many languages with fewer resources are not included, and we make no claim about them. The authors do not read most of the 11 languages, so no fluent reader checked the generated answers in those languages.

## Statement on AI assistance

We used Claude (Anthropic), through the Claude Code tool, throughout this project. It wrote most of the code and tests, launched and monitored the GPU runs, ran the statistical analyses, searched for prior work, prepared the reference list and drafted the text of this paper. A second language model (Gemini) was used for one check of our notes. One of the authors set the research questions and made the decisions on scope and design that the decision log in the repository marks as the owner's.

Claude was also one of the two readers in the MGSM extraction check (Section 4.6). It labelled 440 outputs without access to the gold answers, the model settings or the extractor results. It also helped the human reader: it gave the answer to one item, hinted at the answer to a second, wrote the labelling rule that decided a third, and supplied English translations of nearly all outputs in the main check. Without those three items the two readers agree on 57 of 87 labels, against 60 of 90 with them. All of the paper's claims about MGSM require both extractors to agree, whatever the reader check says. The evaluated models are all from the Qwen family; Claude is not one of the evaluated models.

The authors are responsible for the content of the paper.

## References

<!-- references:start -->
- Orevaoghene Ahia, Sachin Kumar, Hila Gonen, Jungo Kasai, David R. Mortensen, Noah A. Smith, and Yulia Tsvetkov. 2023. Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pages 9904–9923. [doi.org/10.18653/v1/2023.emnlp-main.614](https://doi.org/10.18653/v1/2023.emnlp-main.614)
- Ammar Ahmed, Sheng Di, Franck Cappello, Zirui Liu, Jingoo Han, and Ali Anwar. 2026. Systematic Evaluation of Optimization Techniques for Long-Context Language Models. In *2026 IEEE International Conference on Cluster Computing (CLUSTER)*, pages 437–448. [arxiv.org/abs/2508.00305](https://arxiv.org/abs/2508.00305)
- Anonymous. 2026. Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize High-Fertility Languages. Anonymous ACL submission, OpenReview. [openreview.net/forum?id=57mHZnnuEe](https://openreview.net/forum?id=57mHZnnuEe)
- Anthony B. Atkinson. 1970. On the Measurement of Inequality. *Journal of Economic Theory*, 2(3):244–263. [doi.org/10.1016/0022-0531(70)90039-6](https://doi.org/10.1016/0022-0531(70)90039-6)
- Lucas Bandarkar, Davis Liang, Benjamin Muller, Mikel Artetxe, Satya Narayan Shukla, Donald Husa, Naman Goyal, Abhinandan Krishnan, Luke Zettlemoyer, and Madian Khabsa. 2024. The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 749–775. [doi.org/10.18653/v1/2024.acl-long.44](https://doi.org/10.18653/v1/2024.acl-long.44)
- Afsara Benazir, Chen Chen, Rongxiao Qu, Jiabo Huang, Jingtao Li, and Lingjuan Lyu. 2026. Benchmarking Composable Compression Techniques in Mixture-of-Experts LLMs. arXiv:2608.21693. [arxiv.org/abs/2608.21693](https://arxiv.org/abs/2608.21693)
- Yoav Benjamini and Yosef Hochberg. 1995. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society Series B*, 57(1):289–300. [doi.org/10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
- Arif Billah and Jarin Anan Jasia. 2026. Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine. arXiv:2612.29477. [arxiv.org/abs/2612.29477](https://arxiv.org/abs/2612.29477)
- Alan S. Blinder. 1973. Wage Discrimination: Reduced Form and Structural Estimates. *The Journal of Human Resources*, 8(4):436–455. [doi.org/10.2307/144855](https://doi.org/10.2307/144855)
- Karl Audun Kagnes Borgersen and Morten Goodwin. 2025. English K\_Quantization of LLMs Does Not Disproportionately Diminish Multilingual Performance. In *Artificial Intelligence XLII*, pages 106–115. [arxiv.org/abs/2503.03592](https://arxiv.org/abs/2503.03592)
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318. [arxiv.org/abs/2302.01318](https://arxiv.org/abs/2302.01318)
- Jian Chen, Zhuoran Wang, Jiayu Qin, Ming Li, Meng Wang, Changyou Chen, Yin Chen, Qizhen Weng, and Yirui Liu. 2026. KV-CoRE: Benchmarking Data-Dependent Low-Rank Compressibility of KV-Caches in LLMs. arXiv:2602.05929. [arxiv.org/abs/2602.05929](https://arxiv.org/abs/2602.05929)
- Everlyn Asiko Chimoto, Mostafa Elhoushi, and Bruce A. Bassett. 2026. Calibrating Beyond English: Language Diversity for Better Quantized Multilingual LLMs. In *Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 4822–4838. [doi.org/10.18653/v1/2026.eacl-long.223](https://doi.org/10.18653/v1/2026.eacl-long.223)
- Bradley Efron. 1979. Bootstrap Methods: Another Look at the Jackknife. *The Annals of Statistics*, 7(1):1–26. [doi.org/10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)
- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2023. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. In *International Conference on Learning Representations (ICLR)*. [arxiv.org/abs/2210.17323](https://arxiv.org/abs/2210.17323)
- Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, et al. 2024. The Language Model Evaluation Harness. Zenodo; version 0.4.13 used here. [doi.org/10.5281/zenodo.12608602](https://doi.org/10.5281/zenodo.12608602)
- Jophin John, Michael Hoffmann, Piroska Lendvai, and Florent Dufour. 2026. Lightweight but Linguistically Fair? Quantisation Robustness across Bavarian, German, and English. arXiv:2610.18343. [arxiv.org/abs/2610.18343](https://arxiv.org/abs/2610.18343)
- Oleksandr Kholodniak. 2026. Which Correct Answers Survive Quantisation? Paired Evidence from Ukrainian and English Questions in Small GGUF Language Models. arXiv:2612.23549. [arxiv.org/abs/2612.23549](https://arxiv.org/abs/2612.23549)
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In *International Conference on Machine Learning (ICML)*. [arxiv.org/abs/2211.17192](https://arxiv.org/abs/2211.17192)
- Kung-Yee Liang and Scott L. Zeger. 1986. Longitudinal Data Analysis Using Generalized Linear Models. *Biometrika*, 73(1):13–22. [doi.org/10.1093/biomet/73.1.13](https://doi.org/10.1093/biomet/73.1.13)
- Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. 2024. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. In *International Conference on Machine Learning (ICML)*. [arxiv.org/abs/2402.02750](https://arxiv.org/abs/2402.02750)
- Kelly Marchisio, Saurabh Dash, Hongyu Chen, Dennis Aumiller, Ahmet Üstün, Sara Hooker, and Sebastian Ruder. 2024. How Does Quantization Affect Multilingual LLMs? In *Findings of the Association for Computational Linguistics: EMNLP 2024*, pages 15928–15947. [doi.org/10.18653/v1/2024.findings-emnlp.935](https://doi.org/10.18653/v1/2024.findings-emnlp.935)
- Benjamin Marie and Atsushi Fujita. 2025. The Uneven Impact of Post-Training Quantization in Machine Translation. arXiv:2508.20893. [arxiv.org/abs/2508.20893](https://arxiv.org/abs/2508.20893)
- ModelCloud.ai. 2024. GPT-QModel. Software; version 7.6.0 used here. [github.com/ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel)
- NLLB Team. 2024. Scaling Neural Machine Translation to 200 Languages. *Nature*, 630(8018):841–846. [doi.org/10.1038/s41586-024-07335-x](https://doi.org/10.1038/s41586-024-07335-x)
- Ronald Oaxaca. 1973. Male-Female Wage Differentials in Urban Labor Markets. *International Economic Review*, 14(3):693–709. [doi.org/10.2307/2525981](https://doi.org/10.2307/2525981)
- Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, et al. 2019. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In *Advances in Neural Information Processing Systems (NeurIPS)*. [arxiv.org/abs/1912.01703](https://arxiv.org/abs/1912.01703)
- Nirajan Paudel, Michael Ginn, Luc De Nardi, and Alexis Palmer. 2026. Speculative Decoding and the Curse of Multilinguality. arXiv:2605.30580; accepted at EACL 2027. [arxiv.org/abs/2605.30580](https://arxiv.org/abs/2605.30580)
- Aleksandar Petrov, Emanuele La Malfa, Philip H. S. Torr, and Adel Bibi. 2023. Language Model Tokenizers Introduce Unfairness Between Languages. In *Advances in Neural Information Processing Systems (NeurIPS)*. [arxiv.org/abs/2305.15425](https://arxiv.org/abs/2305.15425)
- Qwen Team. 2024. Qwen2.5 Technical Report. arXiv:2412.15115. [arxiv.org/abs/2412.15115](https://arxiv.org/abs/2412.15115)
- Jameson Sandler, Ahmet Üstün, Marco Romanelli, Sara Hooker, and Ferdinando Fioretto. 2025. The Disparate Impacts of Speculative Decoding. arXiv:2510.02128. [arxiv.org/abs/2510.02128](https://arxiv.org/abs/2510.02128)
- Skipper Seabold and Josef Perktold. 2010. Statsmodels: Econometric and Statistical Modeling with Python. In *Proceedings of the 9th Python in Science Conference*, pages 92–96. [doi.org/10.25080/Majora-92bf1922-011](https://doi.org/10.25080/Majora-92bf1922-011)
- Lloyd S. Shapley. 1953. A Value for n-Person Games. In *Contributions to the Theory of Games (AM-28), Volume II*, pages 307–318. [doi.org/10.1515/9781400881970-018](https://doi.org/10.1515/9781400881970-018)
- Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. 2023. Language Models are Multilingual Chain-of-Thought Reasoners. In *International Conference on Learning Representations (ICLR)*. [arxiv.org/abs/2210.03057](https://arxiv.org/abs/2210.03057)
- Manan Uppadhyay, Prashant Kodali, Pranjal Chitale, Reshma Ramaprasad, Himanshu Beniwal, and Sunayana Sitaram. 2026. DEPART: DEcomposing PARiTy across Multilingual LLMs. In *Findings of the Association for Computational Linguistics: EMNLP 2026*, pages 50003–50026. [doi.org/10.18653/2026.findings-emnlp.2328](https://doi.org/10.18653/2026.findings-emnlp.2328)
- Abdul Waheed, Sayed Hassan Ijaz, Najam Ul Hassan, and Muhammad Zaheer Nazir. 2026. Speculative Decoding Shortcuts Can Undermine Language Model Safety Guarantees. Preprint, Research Square. [doi.org/10.21203/rs.3.rs-10796407/v1](https://doi.org/10.21203/rs.3.rs-10796407/v1)
- Muhammad Rafif Priyo Waskito, Alfan Farizki Wicaksono, Alham Fikri Aji, and Haryo Akbarianto Wibowo. 2026. Multilinguality after Quantization: Low-Bits, Calibration Languages, Mixed-Precisions, and Cross-Linguality. In *Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026*, pages 155–180. [doi.org/10.18653/2026.findings-aacl.9](https://doi.org/10.18653/2026.findings-aacl.9)
- Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, et al. 2020. Transformers: State-of-the-Art Natural Language Processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 38–45. [doi.org/10.18653/v1/2020.emnlp-demos.6](https://doi.org/10.18653/v1/2020.emnlp-demos.6)
- Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. 2024. Efficient Streaming Language Models with Attention Sinks. In *International Conference on Learning Representations (ICLR)*. [arxiv.org/abs/2309.17453](https://arxiv.org/abs/2309.17453)
- Hanyu Yang. 2026. No Refund for the Token Tax: Built-in Speculative Drafters Fall Behind English in 21 Languages. Preprint, alphaXiv, version of 1 December 2026. [www.alphaxiv.org/abs/2610.speculative-decoding-token-tax-languages](https://www.alphaxiv.org/abs/2610.speculative-decoding-token-tax-languages)
<!-- references:end -->

## Appendix A. H1 in all configurations

**Table 10.** Spearman ρ [95% interval] over ten languages. H1 predicts a positive correlation with token premium and a negative one with FP16 accuracy. "Opposite" means that an interval excludes zero on the other side.

| Model | Configuration | Premium ρ | Accuracy ρ | Relative loss | Premium ρ (raw) | Accuracy ρ (raw) | Raw points |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5B | FP16 4-bit | 0.03 [−0.43, 0.77] | −0.08 [−0.71, 0.52] | no | 0.21 [−0.29, 0.63] | −0.19 [−0.55, 0.42] | no |
| 1.5B | FP16 evict | 0.88 [−0.07, 0.94] | −0.68 [−0.86, 0.21] | no | 0.82 [−0.06, 0.93] | −0.53 [−0.81, 0.21] | no |
| 1.5B | W8 full | 0.07 [−0.58, 0.76] | 0.19 [−0.60, 0.79] | no | 0.38 [−0.34, 0.76] | −0.04 [−0.59, 0.57] | no |
| 1.5B | W8 4-bit | 0.15 [−0.55, 0.52] | −0.07 [−0.41, 0.83] | no | 0.12 [−0.30, 0.52] | 0.05 [−0.36, 0.60] | no |
| 1.5B | W8 evict | 0.94 [0.11, 0.96] | −0.71 [−0.84, 0.22] | supports | 0.92 [0.26, 0.96] | −0.62 [−0.80, 0.09] | supports |
| 1.5B | W4 full | 0.56 [0.12, 0.85] | −0.52 [−0.82, −0.05] | supports | −0.03 [−0.43, 0.15] | 0.31 [0.07, 0.64] | opposite |
| 1.5B | W4 4-bit | 0.73 [0.14, 0.87] | −0.67 [−0.86, −0.10] | supports | −0.05 [−0.30, 0.21] | 0.28 [−0.01, 0.54] | no |
| 1.5B | W4 evict | 0.83 [0.16, 0.89] | −0.76 [−0.87, −0.09] | supports | −0.04 [−0.38, 0.31] | 0.32 [−0.05, 0.61] | no |
| 1.5B | W3 full | 0.53 [−0.26, 0.76] | −0.47 [−0.92, 0.30] | no | −0.72 [−0.85, −0.54] | 0.89 [0.76, 0.98] | opposite |
| 1.5B | W3 4-bit | 0.42 [−0.31, 0.75] | −0.47 [−0.92, 0.30] | no | −0.70 [−0.85, −0.56] | 0.87 [0.73, 0.96] | opposite |
| 1.5B | W3 evict | 0.55 [−0.08, 0.75] | −0.49 [−0.89, 0.15] | no | −0.66 [−0.84, −0.53] | 0.85 [0.75, 0.98] | opposite |
| 3B | FP16 4-bit | −0.32 [−0.82, 0.39] | 0.14 [−0.55, 0.67] | no | −0.32 [−0.77, 0.31] | 0.14 [−0.46, 0.58] | no |
| 3B | FP16 evict | 0.81 [0.14, 0.96] | −0.88 [−0.89, −0.18] | supports | 0.82 [0.15, 0.94] | −0.85 [−0.85, −0.14] | supports |
| 3B | W8 full | −0.53 [−0.67, 0.27] | 0.49 [−0.20, 0.71] | no | −0.52 [−0.66, 0.22] | 0.48 [−0.19, 0.68] | no |
| 3B | W8 4-bit | −0.74 [−0.82, 0.35] | 0.60 [−0.25, 0.82] | no | −0.57 [−0.77, 0.31] | 0.37 [−0.21, 0.75] | no |
| 3B | W8 evict | 0.47 [−0.05, 0.84] | −0.53 [−0.87, 0.13] | no | 0.46 [−0.02, 0.82] | −0.53 [−0.81, 0.05] | no |
| 3B | W4 full | −0.01 [−0.55, 0.56] | −0.22 [−0.68, 0.61] | no | −0.55 [−0.71, 0.10] | 0.53 [−0.02, 0.76] | no |
| 3B | W4 4-bit | 0.35 [−0.47, 0.73] | −0.59 [−0.79, 0.53] | no | −0.42 [−0.59, 0.19] | 0.32 [−0.12, 0.70] | no |
| 3B | W4 evict | 0.68 [0.10, 0.89] | −0.72 [−0.89, −0.02] | supports | 0.39 [−0.12, 0.72] | −0.21 [−0.61, 0.30] | no |
| 3B | W3 full | 0.55 [0.25, 0.64] | −0.33 [−0.49, 0.10] | supports | −0.38 [−0.55, −0.16] | 0.75 [0.50, 0.87] | opposite |
| 3B | W3 4-bit | 0.55 [0.13, 0.64] | −0.43 [−0.49, 0.03] | supports | −0.33 [−0.49, −0.14] | 0.67 [0.46, 0.81] | opposite |
| 3B | W3 evict | 0.52 [0.09, 0.64] | −0.32 [−0.48, 0.18] | supports | −0.38 [−0.59, −0.20] | 0.75 [0.53, 0.89] | opposite |

## Appendix B. Amendments that affect this paper

The preregistration also names the Gini and Atkinson indices ([Atkinson, 1970](https://doi.org/10.1016/0022-0531(70)90039-6)) of the losses over languages. They are in `docs/paper1/figures/audit_full_inequality.csv` and are not interpreted here. They count gains as zero, and the Atkinson index then equals 1 whenever one language loses nothing, which happens in 11 of the 22 configurations.

| Date | Change | Results already seen |
| --- | --- | --- |
| 2026-10-31 | Script is left out of the H3 decomposition, because it identifies the language | No research results |
| 2026-11-03 | H2 uses an item-clustered GEE, because the planned mixed model has no frequentist fit in the pinned software | No research results |
| 2026-11-06 | Calibration language and seeds repeated on 1.5B Belebele only, to fit the compute budget | FP16 baselines |
| 2026-11-07 | GPTQ calibration changed from single FLORES sentences to Wikipedia windows; GPTQModel becomes the reference | A failed quantization check |
| 2026-11-13 | H1 loss becomes the share of above-chance accuracy lost; raw points reported beside it; rule for reproducing the published direction | 1.5B replication, including 165 audit cells |
| 2026-11-14 | Exploratory eviction cell with a budget proportional to the passage | No eviction results |
| 2026-11-14 | 4-bit cache changed to KIVI | A pipeline test in which the earlier recipe failed |
| 2026-12-23 | FP32 replaces FP16 for the exactness test; speculative runs with the 4-bit cache dropped; one timing loop for both arms | Exactness results; no speed results |
