# Literature corpus: prior art for the audit paper (final search)

Search date: 2026-12-24. Question: does any published work already cover a claim of
`docs/preprint/AUDIT_DRAFT.md`? The claims were written down before searching.

## Method

- OpenAlex: 12 keyword queries, plus forward citations of 2407.03211, 2508.20893, 2605.30580,
  2406.16758, 2510.02128, 2605.28163 and Waheed et al.
- arXiv API: 7 abstract queries sorted by date, newest result 2026-12-21.
- Web: 11 searches, including searches for evidence against our claims.
- Every arXiv id in the first table was confirmed with `litsearch.py check`, except 2610.31479,
  which was opened directly.
- Limits: OpenReview blocks automated reading, so anonymous submissions under review are mostly
  invisible to this search. A negative result means "not found", not "does not exist".

## Works opened

| Work | Read | What it covers | Effect on our claims |
| --- | --- | --- | --- |
| Sandler et al., The Disparate Impacts of Speculative Decoding, [2510.02128](https://arxiv.org/abs/2510.02128) | Relevant sections | Acceptance by language, including **Qwen2.5-0.5B drafting for Qwen2.5-3B on MGSM**, our pair and task. Acceptance rises with per-language accuracy; lowest in Japanese | **Narrows claim 6.** Per-language acceptance for this pair is not ours. Its speed-ups are derived from acceptance; ours are wall times |
| Paudel et al., Speculative Decoding and the Curse of Multilinguality, [2605.30580](https://arxiv.org/abs/2605.30580) | Relevant sections | 9 low- and 4 high-resource languages, Qwen 3.5 and Llama 3.2; "moderate evidence"; reports speed-up and throughput | Narrows claim 6 |
| Yang, No Refund for the Token Tax, [alphaXiv](https://www.alphaxiv.org/abs/2610.speculative-decoding-token-tax-languages) (version of 2026-12-01) | Abstract and overview | Built-in drafters of Qwen3.5-9B and Gemma 4, 21 languages | Narrows claim 6. The title changed to "Built-in Speculative Drafters Fall Behind English in 21 Languages" |
| Stacking LLM Inference Optimizations, [2612.29477](https://arxiv.org/abs/2612.29477) (Dec 2026) | Design and main results | All 32 combinations of prompt-lookup speculation, SnapKV, windowed attention, int4 and batch size on three Qwen2.5 sizes; speed and quality; tasks such as GSM8K and HotpotQA; no per-language analysis | **Closest design.** Factorial stacking on Qwen2.5 is not ours; the language dimension is |
| MoE-XBench, [2608.21693](https://arxiv.org/abs/2608.21693) | Main results | Pruning, weight and KV quantization stacked in 10 MoE models. Losses "not additive"; 8-bit KV adds little | Stacked weight and cache quality is not new. Agrees that cache quantization adds little |
| Ahmed et al., [2508.00305](https://arxiv.org/abs/2508.00305) | Main results | Pairs of optimizations on long context. Pruning with quantization compounds errors; W4 with KV quantization costs little | **Evidence against a general "no compounding" claim**; it concerns pruning, which we do not test |
| Inference Engineering Pareto Atlas, [2609.17863](https://arxiv.org/abs/2609.17863) | Abstract, setup | Stacked optimizations on Qwen2.5-7B, partly simulated; no per-language analysis | Adjacent |
| Kaplan, A Calibrated Instrument, [2609.18005](https://arxiv.org/abs/2609.18005) | Abstract only | Several optimizations with one judge; English and Chinese. No difference at 4 bits; at 3 bits 0.5 points lost in English prose, 0.9 in Chinese | One technique at a time, two languages. Same pattern: harm appears at 3 bits |
| Which Correct Answers Survive Quantisation?, [2612.23549](https://arxiv.org/abs/2612.23549) (Dec 2026) | Main results | Paired English and Ukrainian items, small GGUF models including Qwen2.5-3B. More correct answers lost in Ukrainian in all 12 configurations. Standardizing for the FP16 margin cuts the excess of changed answers at 4 bits from 12.8 to 4.6 points for Qwen2.5-3B and from 8.1 to 1.0 for Llama 3.2 3B; for Gemma 3 the sign flips | **Narrows claim 2.** Explaining a language gap by FP16 confidence has a precedent |
| DEPART, [2605.28163](https://arxiv.org/abs/2605.28163) (Findings of EMNLP 2026) | Abstract, introduction | Bayesian variance decomposition of multilingual performance into language, model and benchmark parts | Narrows claim 2. Decomposing language gaps is not new; it does not study compression |
| Borgersen and Goodwin, [2503.03592](https://arxiv.org/abs/2503.03592) | Most of the text | Llama 3.3 70B, English and Norwegian, k-quants with English, Norwegian and Malayalam importance matrices: the matrix language has no significant effect on English or Norwegian accuracy | **Dissenting**, but narrow. It compares calibration languages; it does not test whether Norwegian loses more than English. One 70B model |
| Lightweight but Linguistically Fair?, [2610.18343](https://arxiv.org/abs/2610.18343) | Relevant sections | 14 models; Bavarian's lower baseline does not make it more fragile, in percentage points | **Dissenting**, and in line with our raw-point results |
| The Uneven Impact of PTQ in MT, [2508.20893](https://arxiv.org/abs/2508.20893) | Relevant sections | "The worse the baseline score of a language, the more it suffers", in COMET. Lists KV-cache quantization as future work | Opposite direction to our raw points; translation metric, no chance floor |
| Marchisio et al., [2407.03211](https://arxiv.org/abs/2407.03211) | Relevant sections | Primarily reports loss relative to FP16, without a chance correction | Supports the point behind claim 4: the published result uses a relative metric |
| Equal Tokens, Unequal Losses (OpenReview `57mHZnnuEe`) | Full text, 2026-11-14 | Eviction only. Its loss share divides by the gain from the passage | A baseline-normalized loss across languages is not ours |
| KV-CoRE, [2602.05929](https://arxiv.org/abs/2602.05929) | Main results | Rank of keys and values in 15 non-English languages; perplexity under low-rank truncation | Narrows claim 5: per-language KV compressibility has been studied, for low-rank methods. It uses the same VisR-Bench data as the OpenReview paper `0noVRtnzJt` and is probably a version of it (inference, not confirmed) |
| Evaluating Inference Optimizations on Apple Silicon, [2610.31479](https://arxiv.org/abs/2610.31479) | Abstract only | All tested speculative methods were slower on Apple machines | A slowdown from speculation is not unusual off server GPUs |
| The Language Energy Tax, [2612.18774](https://arxiv.org/abs/2612.18774) | Abstract | Token counts explain 92.6 to 98.9% of energy variation on short prompts | Context for the speed section |

Seen in listings or snippets only, so not to be cited as read: a repository on cross-lingual
calibration of low-rank KV compression (Disentangle-Lab/kv-cache-low-resources), ML-QuantBench
(30 languages, weights only), a Bangla quantization study (2608.24615), and the UNLP 2026 paper on
dictionary-based drafting.

## Verdict per claim

| Claim | Result |
| --- | --- |
| 1. Per-language audit of combined weight, cache and speculative changes | Not found elsewhere. Combination studies have no language dimension; language studies test one technique |
| 2. Attribution of language gaps | Narrowed. Shapley shares per optimization layer by language were not found. Decomposing gaps, and explaining them by FP16 confidence, have precedents |
| 3. Weight × eviction interaction by language | Not found per language. Non-additivity in general is known |
| 4. Raw points and relative loss disagree on which languages lose | No study found that reports the reversal on the same data. Both metrics are standard |
| 5. 4-bit cache quality per language | Not found for scalar cache quantization. Low-rank compressibility per language is known |
| 6. Per-language speculative speed | Not new alone, including for our 3B pair. What remains is measured time, and the combination with low-bit weights and eviction |

**K4:** no study found covers the audit. The claims above are narrowed and the works are cited.
