# Who pays for faster inference? A per-language audit of LLM serving optimizations

**Status: draft with quality results; speed results pending.** Design values come from `PREREGISTRATION.md`. Every number below comes from `docs/figures/audit_full_*.csv`, computed from 858 logged runs.

## Question

Serving teams routinely combine weight quantization, KV-cache compression and speculative decoding. Each is usually evaluated in aggregate, or on English. This audit asks how each one changes quality and speed per language, whether the effects add up when combined, and how much of each language's gap is explained by its items rather than by the optimization treating it differently.

## Design

**Models.** Qwen2.5-Instruct 1.5B and 3B, with 0.5B as the speculative draft model.

**Languages.** English, German, French, Spanish, Russian, Chinese, Japanese, Thai, Bengali, Swahili and Telugu.

**Tasks.** Belebele reading comprehension is the primary quality outcome. MGSM provides generation quality and speed. FLORES-200 dev supplies calibration only, and devtest supplies held-out NLL.

**Factors.**
- Weights: FP16, W8 RTN, W4 GPTQ and W3 GPTQ. Quantization is fake: weights are quantized and dequantized to FP16, so memory savings are computed from bit counts and never measured.
- Calibration: English or a multilingual mix, with three subsample seeds, replicated on 1.5B Belebele only. 3B and MGSM use multilingual calibration, seed 0.
- KV cache: full, 4-bit quantized, or eviction to a fixed 256-token budget that keeps the first 4 tokens and the most recent tokens. The policy applies to the context before the question is scored, so it never sees the question.
- Speculative decoding: off, or greedy with four draft tokens. Output must equal plain greedy token for token; any difference is treated as a harness bug.

## Validity checks

K1 compares the FP16 harness with lm-evaluation-harness item by item, and must agree within one point per task. FR-3 compares fake quantization with a real GPTQ checkpoint on FLORES perplexity, within 2%. FR-5 checks speculative exactness under every cache policy, across 11 languages.

## Analysis

All effects are changes against FP16 on identical items, with paired bootstrap 95% intervals over 2,000 resamples, and Benjamini–Hochberg correction at q = 0.05 across language × configuration comparisons.

- **H1.** Language gaps grow with token premium and with lower FP16 accuracy. Falsified if both Spearman intervals include zero.
- **H2.** At least one language has a nonzero weight × KV interaction on the logit of correctness, after correction. Tests use an item-clustered binomial GEE with the Mancl–DeRouen covariance and a t reference on items − 1. This is a population-averaged contrast. The pinned software has no frequentist likelihood for the random-intercept model originally written.
- **H3.** A pooled Oaxaca–Blinder decomposition of item degradation, English against each language, using token count, item length and FP16 gold log-probability. Endowment below half of the gap in at least three non-Latin-script languages supports H3. The split is descriptive, not causal. Script is excluded because it exactly identifies the group in a pairwise fit.
- **Attribution.** Exact Shapley values over each eight-cell factorial. Missing cells are an error.
- **Disparity.** Worst-language degradation, max–min spread, and Gini and Atkinson indices over nonnegative harms.

## Results

All quality results below are Belebele, multilingual calibration, seed 0, changes in accuracy points against FP16 with full cache.

### Weight precision dominates

| Model | Configuration | English | Range over 11 languages |
| --- | --- | --- | --- |
| 1.5B | W8 | −0.1 | −0.1 to +0.7 |
| 1.5B | W4 GPTQ | −8.6 | −9.4 (fr) to −0.9 (te) |
| 1.5B | W3 GPTQ | −51.6 | −51.6 (en) to −5.8 (te) |
| 3B | W8 | −0.2 | −0.7 (th) to +0.8 (sw) |
| 3B | W4 GPTQ | −2.3 | −4.0 (th) to +0.9 (te) |
| 3B | W3 GPTQ | −33.1 | −35.7 (de) to −7.6 (sw) |

W3 leaves the 1.5B model near chance in every language, so its small Telugu and Swahili losses reflect low FP16 accuracy (29.9% and 33.1%, chance 25%), not robustness.

### Cache compression

The 4-bit cache changes FP16 accuracy by at most 1.1 points in any language, and no such change is significant after correction. Eviction to 256 tokens leaves most languages untouched because their prompts fit. It costs the 3B FP16 model 9.0 points in Bengali and 3.3 in Thai. This fixed-budget penalty is prior art; we report it as one cell of the composed grid.

### H1: the answer depends on the metric

On the primary metric, the share of above-chance accuracy lost, H1 is supported in 9 of 22 configurations. In raw points it is supported in 2 and reversed in 7, including all six W3 configurations. Heavy weight quantization takes more points from languages the model handles well and a larger share of headroom from languages it handles poorly. No correction across the 22 correlated configurations was preregistered. Excluding languages below 40% at FP16 (exploratory) keeps all nine supports.

### H2: no compounding of weight and cache damage in the eviction cases

H2 is supported by the preregistered rule in 3 of 132 tests. Bengali and Thai under 3B W3 with eviction are sub-additive; Bengali is at 26.8%, so eviction has nothing left to remove. The third, Japanese under 1.5B W4 with a 4-bit cache, is negative and marginal (corrected p = 0.049). Only Bengali survives correction over all 132 tests.

### H3: not supported

Endowment is not below half of the gap in three non-Latin-script languages in any configuration. Only 69 of 220 gaps have an interval that excludes zero, so most shares are not interpretable. Seven of those 69 have an endowment share below one half, all in Chinese under 1.5B.

### Pending

Speed and speculative-decoding results wait for the T4 exactness gate and the speed grid. MGSM claims wait for blind validation of answer extraction.

## Limitations to state with the results

Fake quantization measures quality, not real kernels. One model family is audited. Eleven languages give a narrow base for correlations across languages, which is why intervals are reported. Fixed-budget eviction is partly a token-premium treatment by construction. Primary cells use one GPTQ seed, and the 1.5B W4 seed spread reaches 4.9 points per language. The prior-art boundaries in `docs/REVIEW_2026-10-31.md` must be re-read before submission.
