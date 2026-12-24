# Who pays for faster inference? A per-language audit of LLM serving optimizations

**Status, 2026-12-24: working draft.** Introduction, related work, method, quality results (Belebele and MGSM), limitations, the quality part of the discussion and a draft abstract are written. Pending: the speed results, their discussion and their sentence in the abstract (two of three grid sessions are running), and the three-layer attribution check. The final prior-art search was done on 2026-12-24 (`docs/literature/audit-prior-art.md`). Quality numbers come from `docs/figures/audit_full_*.csv` and the logged rows of the 858 audit runs.

## Abstract

*Draft. The speed sentence waits for the complete grid. Quantization is simulated, so no memory or speed gain from low-bit weights is claimed.*

Language models are often served with several optimizations at once: weights in fewer bits, a compressed key-value cache, and speculative decoding. Studies across languages mostly test one technique at a time. We audit combinations in Qwen2.5-Instruct (1.5B and 3B) across 11 languages: weights and cache for quality, and all three for speed. Hypotheses were preregistered, with dated amendments. On reading comprehension, 8-bit weights change accuracy by less than one point in every language, while 3-bit weights cost up to 52 points. Tests in English can miss the harm. At 3B with 4-bit weights and a cache cut to 256 tokens, English loses 2.3 points and Bengali 9.2, and Shapley values assign 7.1 points of that worst loss to the cache. Which languages lose most depends on the metric: losses follow token count or low baseline accuracy in 9 of 22 configurations when measured as a share of above-chance accuracy, but in 2 when measured in points, and 7 point the other way. We find no significant case where weight and cache compression make each other worse. In our timed setup (one T4, batch size 1, a 0.5B draft), speculative decoding is slower than plain decoding in every language, at 0.52 to 0.73 times its speed, although most draft tokens are accepted. We recommend reporting each language, in points and as a share, beside its accuracy before optimization.

## 1. Introduction

Teams that serve language models rarely use one optimization alone. They store weights in fewer bits, compress the key-value (KV) cache, and let a small draft model propose tokens for a larger one to verify. Each technique is usually judged by an average score, often on English. An average can hide a cost that falls on a few languages.

There are reasons to expect such costs. The same passage needs more tokens in some languages than in others. In our data a Telugu prompt takes 6.45 times as many tokens as its English parallel, and a Bengali prompt 4.68 times. A cache budget fixed in tokens therefore keeps less of a Telugu text. Languages also differ in how well the model handles them before any optimization, which limits how much accuracy they can lose.

Earlier work has studied these techniques one at a time across languages, or in combination without comparing languages (Section 2). In a search up to 24 December 2026 we found no study that does both. This paper asks what happens when they are combined, with three questions:

1. How does each optimization change quality and speed in each language?
2. Do the losses from weight and cache compression add up, or do they interact?
3. How much of the gap between English and another language is associated with its items (length, difficulty) and how much with a different response to the optimization?

We audit Qwen2.5-Instruct at 1.5B and 3B parameters in 11 languages. The design crosses four weight precisions with three cache policies, and adds a timed grid with speculative decoding on and off. Hypotheses and analysis were preregistered, and every later change is a dated amendment (Appendix B).

The quality results are:

- **Weight precision has the largest effect.** With the full cache, 8-bit weights change Belebele accuracy by less than one point in every language. 3-bit GPTQ costs up to 51.6 points at 1.5B and 35.7 at 3B.
- **Which languages lose most depends on the metric.** Measured as a share of above-chance accuracy, losses follow token premium or low baseline accuracy in 9 of 22 configurations. Measured in raw points, they do so in 2 and run the opposite way in 7.
- **We find no significant case where weight compression and cache eviction make each other worse.** The two significant interactions with eviction are both sub-additive, and one of them is a floor effect.
- **The layer that harms the worst-served language changes with the setup.** At 3B with 4-bit weights and eviction, the cache accounts for 7.1 of the 9.2 points lost by the worst-affected language. With 3-bit weights, the weights account for most of it.

The speed result, which is exploratory, is:

- **Speculative decoding saves no time in any language in our setup.** On a T4 at batch size 1, decoding with a 0.5B draft runs at 0.52 to 0.73 times the plain speed. At 1.5B, languages with a high token premium lose the least time, the opposite of what we had predicted.

## 2. Related work

**Weight quantization across languages.** [Marchisio et al. (2024)](https://arxiv.org/abs/2407.03211) report that quantization harms non-Latin-script languages most, in models of 8B to 103B parameters. A [study of machine translation](https://arxiv.org/abs/2508.20893) covers 55 languages and finds larger losses in low-resource languages and smaller models. [Lightweight but Linguistically Fair?](https://arxiv.org/abs/2610.18343) reports effects that depend on model and method, and a [study of Llama 3.3 70B](https://arxiv.org/abs/2503.03592) finds no significant change in English or Norwegian accuracy when the importance matrix is built from English, Norwegian or Malayalam text. We therefore treat unequal harm as a hypothesis and not as a premise. Calibration language also matters: multilingual calibration improves quantized multilingual models ([Chimoto et al., EACL 2026](https://arxiv.org/abs/2601.18306)), and [Waskito et al. (2026)](https://doi.org/10.18653/2026.findings-aacl.9) cross calibration language with bit width.

**KV-cache compression across languages.** "Equal Tokens, Unequal Losses" (anonymous submission, OpenReview `57mHZnnuEe`) shows that eviction budgets fixed in tokens penalize languages that need more tokens, and that budgets set as a share of the input remove the mean gap. Our eviction cell reproduces that kind of penalty. We do not claim it as a finding; we use it as one factor of the combined design. [KV-CoRE](https://arxiv.org/abs/2602.05929) finds that the low-rank compressibility of the cache varies across languages. We test scalar 4-bit quantization of the cache instead. Our 4-bit cache follows [KIVI](https://arxiv.org/abs/2402.02750).

**Speculative decoding across languages.** [Sandler et al.](https://arxiv.org/abs/2510.02128) show that draft acceptance differs between languages and rises with accuracy in the language. One of their settings is the pair we use at 3B, Qwen2.5-0.5B drafting for Qwen2.5-3B, on MGSM, so we do not claim per-language acceptance for that pair as new. [Paudel et al.](https://arxiv.org/abs/2605.30580) find moderate evidence that speculation helps low-resource languages less. [Yang (2026)](https://www.alphaxiv.org/abs/2610.speculative-decoding-token-tax-languages) measures built-in drafters in 21 languages and finds that all others trail English. We found no study of this kind that also varies weight precision or cache compression.

**Combined optimizations.** [Waheed et al. (2026)](https://www.researchsquare.com/article/rs-10796407/v1) use a factorial design over weight, cache and speculative-decoding changes to study safety. A [study of stacked optimizations](https://arxiv.org/abs/2612.29477) measures all 32 combinations of five factors on Qwen2.5 models and shows that a technique that helps alone can slow down a stack. [MoE-XBench](https://arxiv.org/abs/2608.21693) finds that losses from stacked compression are not additive in mixture-of-experts models, and [Ahmed et al.](https://arxiv.org/abs/2508.00305) find that pruning and quantization compound each other's errors. None of these compares languages. We apply a factorial design to differences between languages, in quality and speed.

**Explaining language gaps.** [DEPART](https://arxiv.org/abs/2605.28163) decomposes the variance of multilingual scores into language, model and benchmark parts, without compression. A [paired study of English and Ukrainian](https://arxiv.org/abs/2612.23549) finds that quantization changes more answers in Ukrainian, and that at 4 bits most of this excess disappears for Qwen2.5-3B and Llama-3.2-3B once answers are matched on their full-precision margin. Our Oaxaca–Blinder analysis asks a similar question with 11 languages, and our Shapley analysis divides the loss between optimization layers.

## 3. Method

### 3.1 Models, languages and tasks

The target models are Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct. Qwen2.5-0.5B-Instruct is the draft model. The 11 languages appear in both Belebele and MGSM: English (en), German (de), French (fr), Spanish (es), Russian (ru), Chinese (zh), Japanese (ja), Thai (th), Bengali (bn), Swahili (sw) and Telugu (te).

**Belebele** (900 parallel items per language, four choices) is the primary quality outcome. We score the logits of the answer letters. **MGSM** (250 problems per language) measures generated answers, with greedy decoding and at most 256 new tokens; its first 30 problems per language are the speed workload. **FLORES-200** devtest gives negative log-likelihood (NLL) on parallel sentences.

Table 1 shows what each language brings before any optimization.

**Table 1.** Belebele at FP16. Token premium is the mean ratio of prompt tokens to the English parallel. The last two columns describe the 256-token eviction budget of Section 3.2. Chance accuracy is 25%.

| Language | Script | Token premium | 1.5B FP16 accuracy | 3B FP16 accuracy | Passages truncated | Context tokens kept |
| --- | --- | --- | --- | --- | --- | --- |
| en | Latin | 1.00 | 78.9 | 87.1 | 0.2% | 99.9% |
| de | Latin | 1.47 | 70.4 | 81.8 | 2.8% | 99.1% |
| fr | Latin | 1.53 | 71.8 | 82.0 | 3.2% | 99.1% |
| es | Latin | 1.45 | 70.8 | 81.0 | 2.6% | 99.4% |
| ru | Cyrillic | 1.70 | 71.1 | 80.8 | 10.2% | 97.7% |
| zh | Han | 1.08 | 76.3 | 84.4 | 0.2% | 99.9% |
| ja | Kana/Kanji | 1.44 | 63.7 | 76.2 | 1.7% | 99.7% |
| th | Thai | 2.36 | 60.8 | 74.7 | 47.2% | 86.1% |
| bn | Bengali | 4.68 | 39.8 | 58.9 | 96.9% | 50.0% |
| sw | Latin | 1.86 | 33.1 | 37.3 | 16.2% | 96.7% |
| te | Telugu | 6.45 | 29.9 | 38.0 | 99.4% | 36.4% |

### 3.2 Optimizations

**Weights.** FP16; 8-bit round-to-nearest (W8); 4-bit and 3-bit GPTQ (W4, W3) with groups of 128. GPTQ calibration uses 128 windows of 2,048 tokens from Wikipedia, either English only or an equal mix of the 11 languages. Quantization is simulated: weights are quantized, converted back to FP16 and run with standard kernels. This measures quality. It does not measure the memory use or speed of real low-bit kernels.

**KV cache.** The full FP16 cache; a 4-bit cache following KIVI (keys per channel, values per token, groups of 32, the latest 128 tokens in FP16); or eviction to 256 tokens, which keeps the first 4 and the most recent tokens. In Belebele the policy is applied to the passage before the question is read, so it cannot use the question. In MGSM it is applied after the prompt and kept up during generation.

**Speculative decoding.** Off, or greedy with four draft tokens per round. It is timed with the full cache and with eviction.

### 3.3 Design

The quality grid crosses four weight levels and three cache policies on both models and both tasks. The main analysis uses multilingual calibration and one calibration seed. On 1.5B Belebele, W4 and W3 are repeated with both calibration sets and three seeds. This gives 858 runs.

The speed grid has 264 runs at batch size 1. At 1.5B it times all 12 cells without a draft model, and the 8 cells with the full cache or eviction also with one. At 3B it times FP16 and W4 with the full cache, with and without the draft. The combination of speculative decoding and the 4-bit cache is missing because its exactness check was not resolved (Section 3.4).

### 3.4 Validity checks

- **Baselines.** The FP16 harness was compared item by item with lm-evaluation-harness and passed the preset limit of one point per task.
- **GPTQ.** Our W4 differs from GPTQModel, with the same calibration windows, by a mean absolute perplexity gap of 1.72% on FLORES (limit 2%). An earlier version failed this check, and its runs were replaced (Appendix B).
- **Published direction.** In raw Belebele points, our 1.5B replication did not reproduce the published result that quantization harms other languages more than English. In FLORES NLL, under W4 with English calibration, the relative increase is significantly larger than English's in 9 of 10 languages and smaller in Swahili. The rule that counts this as reproduced was written after the raw-points result was seen.
- **Speculative decoding.** We required speculative output to equal plain greedy output token for token. In FP16 this failed: 93 of 110 prompts matched with the full cache, 95 with eviction and 91 with the 4-bit cache. In FP32 all 110 matched under each policy, and every FP16 difference started at a near-tie between the two most likely tokens (at most 0.031 logits apart). For the full cache and eviction, our preset diagnostic rule attributes the differences to rounding. For the 4-bit cache it did not reach a verdict. We therefore report the agreement rate beside every speed result and do not call the outputs identical.

### 3.5 Analysis

All quality effects are changes from FP16 with the full cache on the same items. Intervals are 95% percentile intervals from 2,000 resamples of items, with one draw shared across languages. Tests of single changes are corrected with Benjamini–Hochberg at q = 0.05 over all language and configuration comparisons.

- **H1: gaps grow with token premium and with lower FP16 accuracy.** For each configuration we compute the Spearman correlation of each language's loss with each predictor, over the ten languages other than English. H1 holds if at least one interval excludes zero on the predicted side. Loss is the share of above-chance accuracy lost. This metric was chosen after raw points had shown a floor effect in the replication data, so raw points are always reported beside it.
- **H2: at least one language has a weight × cache interaction.** We test the interaction on the logit of correctness with a binomial GEE clustered by item, corrected within each family of 11 languages.
- **H3: item properties explain less than half of the gap in at least three languages with non-Latin scripts.** A pooled Oaxaca–Blinder decomposition compares each language with English, using token count, item length and FP16 gold log-probability. It is descriptive, not causal.

Speed is measured as plain time divided by treated time on the same problems, within one model and one weight level. Because low-bit weights are simulated, times are not compared between weight levels.

## 4. Quality results

This section uses multilingual calibration, seed 0. All parts report Belebele, the primary outcome, except Section 4.6, which reports MGSM.

### 4.1 Weight precision has the largest effect

![Figure 1: change in Belebele accuracy for 8-bit, 4-bit and 3-bit weights in 11 languages](../figures/paper/fig1_precision.png)

**Figure 1.** Change in Belebele accuracy from FP16 for each weight precision, with the full cache. Lines are 95% intervals; for 8-bit weights most are shorter than the marker. Tables 2 and 3 give the values.

**Table 2.** Change in Belebele accuracy (points) from FP16 with the full cache, Qwen2.5-1.5B. An asterisk marks a change that is significant after correction.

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

With FP16 weights, the 4-bit cache changes accuracy by at most 1.1 points in any language, and no change is significant. This does not prove that the 4-bit cache is harmless: the 128 most recent tokens stay in FP16, so a short prompt is only partly quantized.

Eviction matters only where prompts exceed the budget. It truncates almost all Telugu and Bengali passages and about half of the Thai ones. At 3B with FP16 weights it costs 9.0 points in Bengali [6.1, 12.0] and 3.3 in Thai [2.0, 4.8]. Telugu, the most truncated language, shows no significant loss, but its baseline is only 38.0%. The penalty itself agrees with prior work on fixed budgets.

### 4.3 H1: the answer depends on the metric

H1 is supported in 9 of 22 configurations when loss is the share of above-chance accuracy lost. In raw points it is supported in 2, and in 7 an interval excludes zero on the opposite side, including all six W3 configurations (Appendix A).

Both readings describe the same data. Under 3-bit weights, languages the model handles well lose more points at both sizes. Measured as a share, that pattern disappears: at 3B the loss rises with token premium, while its link to FP16 accuracy is uncertain at both sizes. Neither metric should be reported alone. The choice matters when results are compared with earlier work: Marchisio et al. mainly report loss relative to FP16, while [Lightweight but Linguistically Fair?](https://arxiv.org/abs/2610.18343) reports percentage points and finds that a lower baseline does not make Bavarian more fragile.

![Figure 2: accuracy loss under 3-bit weights against FP16 accuracy, in points and as a share of above-chance accuracy](../figures/paper/fig2_metric.png)

**Figure 2.** The same losses under W3 with the full cache, in points (left) and as a share of above-chance accuracy (right), against FP16 accuracy. ρ is the Spearman correlation with its 95% interval over the ten languages other than English. Values above 100% mean accuracy below chance. In the 3B panels, Russian and Spanish almost coincide.

Two cautions apply. Five of the nine supported configurations involve eviction, where the link to token premium follows almost directly from a budget fixed in tokens. And the 22 configurations share items and a baseline, and no correction across them was preregistered. In an exploratory check without the languages that score below 40% at FP16, all nine supports remain.

### 4.4 H2: no significant compounding of weight and eviction damage

H2 is supported by the preregistered rule, in 3 of 132 tests. Two of them concern 3B W3 with eviction, in Bengali and Thai, and both are sub-additive: the combined loss is smaller than the sum of the parts. For Bengali this is a floor effect. W3 alone leaves it at 26.8%, so eviction has almost nothing left to remove. Thai is not at the floor (55.8%); there, eviction costs 3.3 points with FP16 weights and 0.7 with W3.

The third case, Japanese under 1.5B W4 with the 4-bit cache, is negative and marginal (corrected p = 0.049). Only the Bengali interaction survives correction over all 132 tests. These results cover weight and cache compression. They do not contradict reports of compounding between pruning and quantization ([Ahmed et al.](https://arxiv.org/abs/2508.00305)), which we do not test.

### 4.5 H3: not supported

In no configuration is the item share below one half for three languages with non-Latin scripts. Most shares cannot be interpreted, because only 69 of 220 gaps have an interval that excludes zero. Of these 69, seven have a share below one half, all in Chinese at 1.5B. In most of the 69, English is the language that loses more raw points. FP16 log-probability also carries the floor effect, so a large item share is not evidence that languages are treated equally.

### 4.6 Generated answers (MGSM, exploratory)

MGSM answers are free text, so a score depends on how the final answer is read. Our primary score takes the last number in the output, as lm-evaluation-harness does. A second score takes the first number after the last answer word, such as "answer" or its equivalent in each language. We wrote the second one after seeing outputs. In a blind check it matched two readers more often than the last number did, but neither extractor matched a reader's answer on much more than half of the outputs. We therefore claim a change only if both scores give the same sign and both are significant after correction.

**Table 4.** Change in MGSM accuracy (points) from FP16, full cache: last number / answer word. An asterisk marks a change that is significant with both.

| Language | 1.5B W8 | 1.5B W4 | 1.5B W3 | 3B W8 | 3B W4 | 3B W3 |
| --- | --- | --- | --- | --- | --- | --- |
| en | +1.6 / +1.6 | −14.8 / −11.2\* | −57.6 / −57.2\* | +0.8 / +3.2 | −20.4 / −19.2\* | −34.4 / −31.6\* |
| de | +2.4 / +0.8 | −4.4 / −7.2 | −19.6 / −23.6\* | −2.4 / −2.0 | −12.8 / −12.8\* | −46.4 / −48.4\* |
| fr | −2.8 / −3.6 | −6.8 / −11.6 | −30.4 / −34.8\* | −4.0 / −2.0 | −13.6 / −10.4\* | −41.6 / −39.2\* |
| es | 0.0 / −1.6 | −15.2 / −12.4\* | −39.6 / −42.8\* | −2.4 / −3.6 | −1.6 / −4.8 | −26.8 / −29.6\* |
| ru | +2.4 / −0.8 | +2.8 / −5.2 | −16.8 / −32.8\* | 0.0 / 0.0 | −6.0 / +2.4 | −39.2 / −33.6\* |
| zh | −2.8 / −2.8 | −19.6 / −10.4\* | −46.4 / −46.0\* | −1.6 / −2.8 | −12.8 / −10.8\* | −53.6 / −47.2\* |
| ja | +0.8 / −0.8 | −6.8 / −7.2\* | −14.0 / −17.6\* | −1.6 / +3.2 | −14.4 / −16.0\* | −32.8 / −30.0\* |
| th | −2.8 / −0.4 | −6.4 / −6.0 | −10.0 / −17.2\* | −1.2 / +0.4 | −13.2 / −9.6\* | −26.4 / −32.8\* |
| bn | −0.8 / −0.4 | +0.8 / +0.8 | −4.0 / −4.4\* | −3.6 / −3.2\* | −7.2 / −7.6\* | −9.2 / −8.4\* |
| sw | −0.4 / −0.4 | −1.2 / −1.2 | −2.0 / −1.6 | −0.8 / +0.4 | −1.2 / −0.4 | −3.6 / −1.2 |
| te | +1.2 / +1.2 | +2.0 / +2.0 | −0.4 / 0.0 | +1.2 / +1.6 | −1.2 / −1.2 | −3.2 / −2.8 |

Of 242 comparisons across all weight and cache settings, 87 pass, and all 87 are losses. Of these, 56 are at W3, 29 at W4 and 2 at W8 (3B Bengali, with the full cache and with eviction). Twelve further comparisons are significant with only one extractor. With FP16 weights, neither cache policy produces a significant change with either extractor.

The pattern agrees with Belebele: weight precision has the largest effect, and languages with a higher baseline tend to lose more points. Languages that solve few problems at FP16 cannot lose many. Telugu solves 0.8% at 1.5B and 4.0% at 3B, so it shows no significant loss under both scores.

The 256-token limit is part of the result. Under W3 and W4, outputs reach the limit more often in most languages, though not in all. At 3B W4, 84% of the answers that were lost had reached the limit. Truncation is not the whole explanation: among problems where neither output reached the limit, accuracy at 3B still falls from 73.6% to 67.3% under W4 and to 35.2% under W3 (from 72.5%; the sets of problems differ). These problems are a selected and easier group, so the figures describe them only. The changes in Table 4 are losses of accuracy within a fixed output budget, not a pure measure of reasoning.

### 4.7 Which layer causes the loss?

We split each loss between weight quantization and cache compression with Shapley values. For two layers, the share of one layer is the average of its effect alone and its effect when the other layer is already in place. The two shares add up to the total loss. The analysis is descriptive: it carries no hypothesis test and no correction, and we show all combinations.

The preregistered version also includes speculative decoding as a third layer. That needs quality data for every combination, which exists only for 30 MGSM problems. If speculative decoding leaves the output unchanged, its share is zero and the other two shares stay as reported here. In FP16 this holds for most outputs but not all (Section 3.4). We therefore computed the three-layer version on those problems (1.5B with eviction), under a rule fixed beforehand: leaving speculative decoding out may move the other two shares by at most one problem (3.3 points) in any language and one point in the mean. The rule is met at W8, W4 and W3 under both answer extractors. The largest shift is 2.8 points in one language and 0.7 in the mean. Turning on the draft changed correctness in 30 of 2,640 cases with the last-number score (17 lost, 13 gained) and 29 with the answer word (13 lost, 16 gained). This supports the two-layer analysis at 1.5B on MGSM. It does not test Belebele or 3B.

**Table 5.** Loss of the worst-affected language on Belebele, in accuracy points, split by layer [95% interval]. The last two columns give the total loss in English and the mean over the 11 languages, for comparison.

| Model | Weights | Cache | From weights | From cache | Total | English loss | Mean loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5B | W8 | 4-bit | 0.0 [−0.3, 0.8] | 0.6 [0.2, 1.3] | 0.6 | 0.3 | −0.2 |
| 1.5B | W8 | evict | 0.3 [0.1, 1.0] | 2.2 [0.6, 5.1] | 2.6 | 0.1 | 0.4 |
| 1.5B | W4 | 4-bit | 9.6 [8.1, 12.4] | 0.8 [0.3, 1.6] | 10.3 | 8.9 | 6.4 |
| 1.5B | W4 | evict | 8.4 [6.8, 11.4] | 1.0 [0.3, 2.6] | 9.4 | 8.6 | 5.9 |
| 1.5B | W3 | 4-bit | 51.3 [47.4, 54.9] | 0.4 [0.2, 0.9] | 51.7 | 51.7 | 33.3 |
| 1.5B | W3 | evict | 50.6 [46.6, 54.3] | 1.0 [0.3, 2.6] | 51.6 | 51.6 | 33.7 |
| 3B | W8 | 4-bit | 0.4 [−0.1, 0.8] | 0.2 [−0.1, 0.9] | 0.6 | 0.2 | −0.2 |
| 3B | W8 | evict | 0.2 [−0.3, 0.7] | 8.5 [5.6, 11.6] | 8.7 | 0.2 | 1.4 |
| 3B | W4 | 4-bit | 4.4 [3.2, 6.4] | 0.9 [0.2, 1.6] | 5.3 | 2.6 | 2.6 |
| 3B | W4 | evict | 2.1 [0.9, 3.9] | 7.1 [4.3, 9.9] | 9.2 | 2.3 | 3.4 |
| 3B | W3 | 4-bit | 35.2 [32.8, 38.6] | −0.1 [−0.7, 1.4] | 35.1 | 32.3 | 25.2 |
| 3B | W3 | evict | 31.3 [28.4, 35.2] | 4.6 [3.1, 6.1] | 35.9 | 33.1 | 25.2 |

With 3-bit weights, the weights account for most of the worst loss at both sizes. At 3B with 8-bit or 4-bit weights and eviction, the cache does: 8.5 of 8.7 points under W8 and 7.1 of 9.2 under W4. The measured cells in Table 3 show the same. Starting from W4 with eviction, keeping the full cache lowers the worst loss from 9.2 to 4.0 points, while returning to FP16 weights leaves it at 9.0.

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

![Figure 3: Belebele accuracy loss from 4-bit weights and from cache eviction in 11 languages](../figures/paper/fig3_attribution.png)

**Figure 3.** Loss under W4 with eviction, split between the two layers. Lines are 95% intervals. Values below zero are gains.

The two layers reach different languages. Weight quantization at 4 bits costs the well-served languages 2 to 9 points. Eviction costs almost nothing there and falls on Thai, Bengali and Telugu, whose passages exceed the budget. The share of the 4-bit cache is within 1.2 points of zero in every language, and the largest value is a gain (Japanese, 1.5B W8).

Two cautions apply. A maximum over languages is pushed upward by noise, so small totals in Table 5 are overstated. And the loss of the worst language under both layers is smaller than the sum of the two worst losses partly because different languages are the worst case. That difference is not evidence that the damages overlap within a language; Section 4.4 tests this directly.

## 5. Speed results

*All speed results are exploratory: the tables' rules were fixed after the first of three sessions had been read.* The setting is one Tesla T4, batch size 1, a 0.5B draft in FP16, blocks of four proposed tokens, and our own decoding loop on the first 30 MGSM problems. Ratios are comparable only within one model and weight level. The 1.5B runs used Kaggle and the 3B runs Modal.

### 5.1 Speculative decoding is slower in every language

In all 110 combinations of language and configuration, decoding with the draft takes longer than plain decoding. The speedup lies between 0.52 and 0.73, and no 95% interval reaches 0.75 (Table 7, Figure 4). Results with eviction are close to those with the full cache (`docs/figures/speed_speculative.csv` lists all of them).

**Table 7.** Speedup from speculative decoding with the full cache: plain time divided by speculative time [95% interval over problems]. Below 1 is slower.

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

![Figure 4: speedup from speculative decoding in 11 languages, below 1 in every configuration](../figures/paper/fig4_speed.png)

**Figure 4.** Speedup from speculative decoding in all timed configurations. The dashed line marks no change. Compare values only within a panel. Lines are 95% intervals over problems and leave out machine drift. The low German value at 3B, 4-bit is affected by a slow machine (Section 5.4). Many outputs stop at the 256-token limit (Table 8).

The draft is not rejected often. Between 58% and 80% of its tokens are accepted, and the number of target calls falls by almost half. The time is lost elsewhere. In this setup one draft call takes about 0.88 of a 1.5B target call and 0.70 to 0.73 of a 3B one, although the draft has three to six times fewer parameters, and each round needs five of them.

**Table 8.** Full cache: accepted draft tokens (%) / outputs identical to plain decoding (of 30) / speculative outputs that reach the 256-token limit (%).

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

Languages in which more draft tokens are accepted lose less time (Spearman ρ between 0.89 and 0.99 within each configuration). This is mostly mechanical. The order of the languages is less expected. H1 predicts that languages with a higher token premium gain less speed than English. At 1.5B the opposite holds in all eight configurations: the correlation is between −0.69 and −0.87, and every interval excludes zero. Swahili or Telugu has the highest ratio in seven of the eight configurations and Thai in the other. Low FP16 accuracy also goes with smaller slowdowns there. At 3B the token-premium correlation is −0.52 in FP16 and −0.44 in W4, with intervals that exclude zero (the second barely, and in the cell with the slow machine), and the accuracy correlation is not distinguishable from zero. English has the highest ratio at 3B. The configurations share problems and a draft model, so they are not independent confirmations.

[Sandler et al.](https://arxiv.org/abs/2510.02128) report per-language acceptance for our 3B pair on this task and find that acceptance rises with accuracy. Our 1.5B pair leans the other way. We did not test why. One possible reason is that the 0.5B and 1.5B models make similar, predictable errors in languages they handle poorly.

Compressed caches do not speed up plain decoding at 1.5B. Our simulated 4-bit cache costs 7% to 10% more time per token in every language and weight level. Eviction changes the time per token by at most 3%. It can still change the time per answer through the length of the output: in Telugu, answers take 1.45 times as long under FP16 and 1.51 times under W8, because they become longer.

### 5.4 Reliability of the timings

- **Output changes.** Speculative and plain outputs are identical in 269 to 302 of 330 problems per configuration. Differences are attributed to rounding in Section 3.4.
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

For eviction, prior work suggests a direct remedy: set the budget as a share of the input and not as a number of tokens (Section 2). We did not test that remedy with low-bit weights.

Our results do not rank the two cache policies. The 4-bit cache cost much less accuracy than eviction in the languages with long prompts, but the two do not save the same amount of memory, and in short prompts much of the 4-bit cache is still in FP16. A fair ranking needs matched memory and longer inputs.

### 6.3 Points and shares answer different questions

A loss in points says how many more answers are wrong. A loss as a share of above-chance accuracy says how much of the measured skill is gone. Under 3-bit weights, points lost rise clearly with FP16 accuracy, while the share lost leans the other way with wide intervals. The reason is partly arithmetic: a language that starts near chance has few points to lose.

This matters for the claim that compression harms low-resource languages most. On our data the claim can look right or wrong depending on the metric. Studies that report only one of the two are hard to compare. We suggest reporting both, together with the FP16 score and the chance level, and treating languages near chance as uninformative and not as robust.

The share has its own weakness. Its denominator is small for weak languages, so the same number of changed answers moves it more. At 1.5B, Telugu is only 4.9 points above chance.

### 6.4 What the unsupported hypotheses do and do not show

We found no significant case where weight compression and cache eviction make each other worse. This is not proof that the damages add up. Interactions are harder to detect than single effects, three languages are close to chance at 1.5B, and few languages have prompts long enough for eviction to matter. We also tested one eviction policy with one budget.

H3 is not supported, but most gaps between English and another language were too uncertain to divide. Where they could be divided, English was usually the language that lost more points. The analysis therefore says little about why a weaker language would lose more, which was the original question.

Our results also differ in direction from [a study of machine translation](https://arxiv.org/abs/2508.20893), which finds that languages with lower baselines suffer more. Its metric has no chance floor, and ours does. That may explain the difference, and our FLORES results fit this reading. NLL has no such floor, and at 1.5B under W4 with multilingual calibration its relative increase is significantly larger than in English in eight of ten languages; Spanish does not differ and Swahili increases less. We did not test this explanation directly.

### 6.5 Speed

In our setting speculative decoding helps no language. The result is about one GPU, one request at a time, one small draft and one decoding loop, and it should not be read as a statement about speculative decoding in general. It does show that the acceptance rate is not enough to judge a draft model: 58% to 80% of the proposals were accepted, and decoding was still slower, because a call to the draft cost almost as much time as a call to the target.

The costs of the layers do not fall on the same languages. Eviction at 3B hurts Bengali, Telugu and Thai most in accuracy (Section 4.7), while Thai and Telugu are among the languages that lose least time to speculative decoding there. An audit that measures one layer, or only quality or only speed, would name different languages as the ones that pay. The speed grid has no 3B runs with eviction, so we have not measured both costs in one configuration at that size.

## 7. Limitations

- **One model family, two small sizes.** Results may differ for other families and larger models. At 1.5B, three languages score below 40% at FP16, which limits what their losses can show.
- **One speed setup.** All timings use a T4, batch size 1, a 0.5B draft and our own loop, which makes two avoidable calls per round (Section 5.2). 30 problems per language were timed, mostly at the token limit.
- **Simulated quantization.** We measure quality, not the memory or speed of low-bit kernels.
- **Eleven languages.** Correlations across ten languages have wide intervals, and token premium and baseline accuracy are themselves related.
- **One calibration seed in the main analysis.** At 1.5B W4, accuracy varies by up to 4.9 points per language across seeds. Item intervals do not include this variation.
- **A fixed eviction budget** is partly a token-premium treatment by construction.
- **Analysis choices made after seeing data.** The H1 loss metric and the replication rule followed the replication results. Appendix B lists the amendments.
- **Generated answers.** MGSM scores depend on answer extraction and on the 256-token limit. We require two extractors to agree, but both can miss an answer in the same way.
- **Letter scoring.** Under heavy quantization, answers collapse toward one letter, so Belebele then measures letter preference as well as reading.

## 8. Still to add

- **Repeat the prior-art search** in the week of submission.
- **Optional:** a timed run of the leaner decoding loop at 3B, if the paper is to say more about speculative decoding at that size.

## Appendix A. H1 in all configurations

**Table 9.** Spearman ρ [95% interval] over ten languages. H1 predicts a positive correlation with token premium and a negative one with FP16 accuracy. "Opposite" means that an interval excludes zero on the other side.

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

| Date | Change | Results already seen |
| --- | --- | --- |
| 2026-11-03 | H2 uses an item-clustered GEE, because the planned mixed model has no frequentist fit in the pinned software | No research results |
| 2026-11-06 | Calibration language and seeds repeated on 1.5B Belebele only, to fit the compute budget | FP16 baselines |
| 2026-11-07 | GPTQ calibration changed from single FLORES sentences to Wikipedia windows; GPTQModel becomes the reference | A failed quantization check |
| 2026-11-13 | H1 loss becomes the share of above-chance accuracy lost; raw points reported beside it | 1.5B replication, including 165 audit cells |
| 2026-11-14 | 4-bit cache changed to KIVI | A pipeline test in which the earlier recipe failed |
| 2026-12-23 | FP32 replaces FP16 for the exactness test; speculative runs with the 4-bit cache dropped; one timing loop for both arms | Exactness results; no speed results |
