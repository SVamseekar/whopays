# Run C: do the mechanism paper's claims hold outside Qwen2.5-1.5B?

**Status:** exploratory. Written and committed before any of these models was made. The rules are code: `whopays.parityquant.second_model`, tested on planted values.

## 1. Question

Every result of the mechanism paper comes from one model. Two claims carry it:

- the relative layer error ranks languages against their loss per sentence;
- a minimax step on that error raises the loss of the worst-served language.

Both could belong to Qwen2.5, or to its tokenizer, which splits a Telugu sentence into 190 tokens against 28 in English.

**Already seen:** all Qwen2.5-1.5B results. **Seen for the new models:** their configuration files and token counts, nothing else.

## 2. Models

| Model | Parameters | Licence | Hub commit at selection | Why |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3-1.7B` | 2.03 B | Apache 2.0 | `70d244cc` | Another model with **exactly the same** token counts: changes the model, keeps the tokenizer |
| `microsoft/Phi-4-mini-instruct` | 3.84 B | MIT | `cfbefacb` | Another developer and tokenizer: Telugu is split far less |

| Tokens per sentence | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 and Qwen3 | 27.8 | 43.3 | 43.7 | 42.3 | 49.5 | 29.0 | 39.5 | 70.9 | 139.2 | 53.3 | 190.1 |
| Phi-4-mini | 27.0 | 35.7 | 36.9 | 35.7 | 39.1 | 34.2 | 44.9 | 53.0 | 45.9 | 40.1 | 51.3 |

Not chosen: Llama-3.2 and Gemma 3 are gated without access; Qwen3.5 mixes attention types, which our GPTQ code refuses; SmolLM3 and Granite 4 split Telugu as finely as Qwen and add little to Qwen3.

## 3. Arms

As in runs A and B: *plain*, *pooled*, *energy*, *minimax* (relative error) and *minimax_tokens*, with the same recipe, W3, group 128 and the equal multilingual mix. Seeds 0, 1 and 2. *minimax_tokens* uses each model's own token counts. Per model 16 models including FP16, and 176 FLORES devtest runs (`configs/second_model_{qwen3,phi4}.yaml`). Loss is measured on the same 512 held-out sentences. Belebele is not run, so nothing is said about accuracy.

## 4. Rules, for each model

No rule names a language, because the worst-served one may differ.

| Verdict | Condition |
| --- | --- |
| **Unit:** DEPENDS | Under *pooled*, the worst language per sentence and per token differ in every seed (SAME if in none, else MIXED) |
| **Layer error:** REVERSED | Under *energy*, the Spearman correlation of relative layer error with loss per sentence is below 0 in every seed and at most −0.5 on average (ALIGNED if above 0 in every seed, else UNRESOLVED) |
| **Relative minimax:** BACKFIRES | The worst of 11 languages loses more under *minimax* than under *energy* in every seed (PROTECTS if less in every seed, else UNRESOLVED) |
| **Token minimax:** HELPS | The worst of 11 loses less under *minimax_tokens* than under *energy* in every seed, by more on average than the range of *energy* (HARMS if more in every seed, else UNRESOLVED) |
| **Act-order** | The rule of run A, unchanged |

The thesis **HOLDS** for a model if its layer error is REVERSED and relative minimax BACKFIRES. It is **CONTRADICTED** if the error is ALIGNED or relative minimax PROTECTS. Otherwise it is UNRESOLVED.

| Qwen3 | Phi-4-mini | What the paper may say |
| --- | --- | --- |
| HOLDS | HOLDS | The pattern holds in three models and two tokenizers |
| HOLDS | CONTRADICTED | It holds where Telugu is split finely; the tokenizer is the likely reason |
| HOLDS | UNRESOLVED | It holds in Qwen2.5 and Qwen3 and is open for other tokenizers |
| anything else | any | The claim stays at Qwen2.5-1.5B, and the exceptions are shown |

Both models are reported whatever comes out.

## 5. Limits, stated beforehand

- Three seeds. Under no effect, a sign agrees in all three with probability 1/4 when either direction counts, and several verdicts are read per model. Only the pattern as a whole carries weight.
- Phi-4-mini differs from Qwen in tokenizer, size, training data and architecture. A different outcome fits the tokenizer explanation and does not prove it.
- Phi-4-mini does not list Telugu, Bengali or Swahili as supported. A language the model hardly knows has a high FP16 loss and may have little left to lose.
- The rules use seeds 0 to 2 in place of 3 to 5. Calibration articles are the same as for Qwen2.5 at those seeds; the windows differ with the tokenizer.
- Kaggle runs torch 2.16.0 and the first model ran on 2.15.0. Every comparison is within one model and one stack.

## 6. Compute

Kaggle T4×2, 30.00 free hours on 2026-12-26. Logged for Qwen2.5-1.5B: about 3 T4-hours of quantization and 1.5 of scoring for the 15 models of `mechanism.yaml`. Scaled by layer sizes, *not measured*: Qwen3-1.7B 5 to 7 T4-hours (about 3 to 4 h of session) and Phi-4-mini 9 to 13 (about 5 to 7 h). The riskiest step is Phi's memory, estimated at about 14 of 14.6 GiB; each notebook starts with a check of two blocks with the heaviest arm and stops if it fails.

If a run fails, it is repeated from the same commit. No arm, seed or model is added after a score is read. If Phi does not fit, a memory change that keeps outputs identical is allowed and is noted here.
