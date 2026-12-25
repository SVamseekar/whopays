# Speculative decoding against plain greedy in finite precision (2026-12-23)

Gathered under `investigate-then-research` after the FR-5 gate failed (RUN_LOG 25).
Grades: A = relevant sections read, B = abstract or extracted summary only.

| Source | Type | Claim used | Setting | Matches ours | Grade |
| --- | --- | --- | --- | --- | --- |
| Koziev et al., [arXiv 2609.15504](https://arxiv.org/abs/2609.15504) | Preprint, 2026 | Speculative output equals plain greedy on 1,190 of 1,190 prompts in FP32, 87% in FP16, 43–45% in BF16. Offers no test that separates a logic bug from rounding | Orthrus-Qwen3-1.7B, RTX 3090, eager attention, 128 tokens | Partly | A |
| Khan and Kumar, [arXiv 2611.27554](https://arxiv.org/abs/2611.27554) | Preprint, 2026 | 4-token verification changes 60% of 150 outputs; 296 pooled first divergences have gaps of at most 0.375 (median 0.125, 39.2% exact ties). Margin fallback with a stale cache does not help (58 against 61 of 100); a rebuilt cache gives 0 of 100 at 7.24 passes per token; fixed-width passes make drafted and plain output agree, but neither equals the one-token reference | Qwen3-0.6B, BF16, one GPU | Partly | A |
| Yuan et al., NeurIPS 2025, [arXiv 2506.09501](https://arxiv.org/abs/2506.09501) | Peer-reviewed | Batch size, GPU count and GPU type change greedy output; far less in FP32 than in 16-bit | 7B and 8B models, vLLM, A100 and L40S | Partly | A |
| MarginGate, [arXiv 2605.30218](https://arxiv.org/abs/2605.30218) | Preprint, 2026 | Flips concentrate at small top-two gaps; for one reasoning model only 69.7% stay within the top two. Dissenting detail against a pure near-tie account | BF16, 1B–14B | Partly | A |
| LLM-42, SOSP 2026, [arXiv 2601.17768](https://arxiv.org/abs/2601.17768) | Peer-reviewed | Replays windows under a fixed shape to make output deterministic | Llama-3.1-8B, H100 | No | A |
| [arXiv 2609.26621](https://arxiv.org/abs/2609.26621) (TMLR 2026) | Peer-reviewed | Cross-precision divergence depends mainly on the top-two margin | 1.1B–7B | Partly | B |
| [vLLM documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/) | Docs | Lossless "up to the precision limits of hardware numerics" | — | — | A |

No opened source argues that such divergences are something other than rounding. That does not
show our loop is free of bugs, hence the FP32 run and the stock-forward control in notebook 10.
