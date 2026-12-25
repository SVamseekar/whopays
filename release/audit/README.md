---
license: cc-by-sa-4.0
language: [en, de, fr, es, ru, zh, ja, th, bn, sw, te]
pretty_name: "WhoPays audit: per-language effects of LLM serving optimizations"
tags: [quantization, kv-cache, speculative-decoding, multilingual, evaluation]
configs:
  - config_name: audit_belebele
    default: true
    data_files: data/audit/belebele/items.parquet
  - config_name: audit_mgsm
    data_files: data/audit/mgsm/items.parquet
  - config_name: speed_mgsm
    data_files: data/speed/mgsm/items.parquet
  - config_name: replication_flores
    data_files: data/replication/flores_nll/items.parquet
  - config_name: gptqmodel_reference_flores
    data_files: data/gptqmodel_reference/flores_nll/items.parquet
  - config_name: proportional_eviction_belebele
    data_files: data/proportional_eviction/belebele/items.parquet
  - config_name: runs
    data_files: runs.parquet
---

# WhoPays audit results

Item-level results for the paper *Who pays for faster inference? A per-language audit of LLM serving optimizations*. We ran Qwen2.5-Instruct (1.5B and 3B) in 11 languages with low-bit weights, compressed KV caches and speculative decoding. Code, preregistration and paper tables: https://github.com/SVamseekar/whopays

Weight quantization is **simulated** (quantized, then converted back to FP16). The data shows effects on quality. It does not show the memory use or speed of real low-bit kernels.

## Contents

| Subset | Runs | Items per run | What it holds |
| --- | --- | --- | --- |
| `data/audit/belebele` | 594 | 900 | Main audit, reading comprehension |
| `data/audit/mgsm` | 264 | 250 | Main audit, generated answers to math problems |
| `data/speed/mgsm` | 264 | 30 | Timed runs at batch size 1, with and without a draft model |
| `data/replication/flores_nll` | 154 | 1,012 | Negative log-likelihood on FLORES-200 devtest, 1.5B |
| `data/gptqmodel_reference/flores_nll` | 11 | 1,012 | GPTQModel 7.6.0 reference for our 4-bit weights |
| `data/proportional_eviction/belebele` | 44 | 900 | Exploratory cell. The scaled budgets never cut a passage, so it tests nothing |

- `runs.parquet`: one row per run, with its configuration, software versions, GPU, code commit and start time.
- `calibration/`: the Wikipedia article IDs behind each GPTQ calibration set.
- `checks/`: exactness of speculative decoding, timing stability, lm-evaluation-harness scores, and the labels of both readers in the MGSM extraction check. `ai` is a language model (Claude). `author` is one of the authors, who worked from Claude's English translations, so the two readers are not independent.
- `SHA256SUMS`: checksums of all other files.

## Main columns

| Column | Meaning |
| --- | --- |
| `run_id`, `item_id` | Together they identify a row. The same `item_id` is the same question in every language |
| `model`, `lang`, `task`, `limit` | Model, language, benchmark, and number of items if fewer than all |
| `weight` | `fp16`, `w8_rtn`, `w4_gptq`, `w3_gptq`; `prequant` for the GPTQModel reference |
| `calib`, `seed` | Calibration text (`none`, `en`, `multi`) and calibration seed. The paper's main analysis uses `none` or `multi` with seed 0 |
| `kv` | `full`, `quant4` (4-bit cache), `evict` (256 tokens), `evict_share` (budget as a share of the passage) |
| `spec` | Speculative decoding on or off |
| `correct`, `pred`, `gold`, `letter_logprobs` | Belebele score, chosen and correct option (counted from 0), and log-probability of each letter |
| `context_tokens`, `kept_context_tokens` | Passage length, and tokens left after eviction |
| `output_text`, `pred_number`, `hit_max_tokens` | MGSM output, the last number in it, and whether it reached the 256-token limit |
| `nll_sum`, `n_tokens` | FLORES negative log-likelihood in nats, and token count |
| `wall_time_s` | Time per item. Only the `speed` runs are made for timing; compare them only within one model and weight level |

## Rebuilding the paper's tables

```bash
git clone https://github.com/SVamseekar/whopays && cd whopays
pip install -e ".[dev,stats]"
python scripts/release_data.py unpack <this dataset> results
python scripts/speed_tables.py      # and the other table scripts in scripts/
```

## Limits

- `output_text` is raw model output. It can be wrong, repeat parts of a problem, or stop mid-sentence. Nobody has reviewed all of it.
- At 1.5B with 3-bit weights, Belebele accuracy is close to chance (25%) in every language.
- MGSM scores depend on how the answer is read from the text. The paper requires two extractors to agree.
- The benchmarks are parallel and largely translated texts.
- Do not train on this data if you plan to report Belebele or MGSM: it contains the answer keys.

## Licence and sources

CC BY-SA 4.0 (see `LICENSE`). We do not include benchmark passages or questions. The data derives from:

- [Belebele](https://huggingface.co/datasets/facebook/belebele), [MGSM](https://huggingface.co/datasets/juletxara/mgsm) and [FLORES-200](https://huggingface.co/datasets/facebook/flores), all CC BY-SA 4.0;
- outputs of Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct (Apache 2.0), and of Qwen2.5-3B-Instruct ([Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), non-commercial use). If you use outputs of the 3B model to train or improve a model that you distribute, that licence asks you to display "Built with Qwen" or "Improved using Qwen".
