# Does sentence length explain why Telugu loses least per token?

**Status:** exploratory, logged rows only, no GPU. Sections 1 to 4 were written and committed before anything below was computed.

## 1. Question

With multilingual calibration, Telugu has the largest W3 loss per sentence and the smallest per token (`docs/paper2/MECHANISM_OUTLINE.md`, 3.1). Its tokenizer splits the same content into about seven times as many tokens as English. Two readings are possible: splitting content into more tokens lowers the loss per token in any language, or Telugu differs for another reason.

**Already seen:** each language's mean loss, mean token count and mean loss per token in every model. **Not seen:** any relation between length and loss within a language, and any loss per byte or per character.

## 2. Check 1: length within a language

Data: the 512 held-out FLORES devtest sentences, the same content in all 11 languages. Loss is the NLL increase over FP16, averaged over seeds 0 to 2 of the W3 act-order equal-mix model (*pooled*).

- **Pooled elasticity E:** expected loss = sentence effect × language effect × tokens^E, fitted by Poisson pseudo-likelihood, which allows single negative losses. The sentence effect holds the content fixed, so E uses only how finely a language splits a sentence compared with the other languages. E = 1 means that loss grows in step with tokens; E < 1 means that extra tokens for the same content lower the loss per token. Loss is not divided by tokens on the left side, which would build in a negative relation.
- An earlier linear version of this estimator failed its test on planted data (it returned about 0.7 for a true 0.4) and was replaced before any real sentence was analysed.
- **Share explained:** with E, the expected log gap in loss per token between Telugu and the mean of the other ten languages is (1 − E) × (log tokens of Telugu − mean log tokens of the others). The share is this over the observed log gap.
- 2,000 bootstrap resamples of sentences, 95% percentile intervals.

**Rule.**
1. Splitting lowers loss per token if the interval of E lies below 1. If it lies above 1, it raises it. Otherwise unresolved.
2. Length explains most of Telugu's position if the interval of the share lies above 0.5; it does not if the interval lies below 0.5; otherwise unresolved.

**Reported beside it, outside the rule:** E with each language left out in turn, the slope per language without content control, and the same analysis for the *energy*, *minimax* and plain multilingual models.

## 3. Check 2: loss per byte and per character

For all 21 models of `mechanism_units.csv`: summed loss over summed UTF-8 bytes and over summed characters, with the worst and the least harmed language and the Spearman correlation with relative layer error. Descriptive, no rule. Whatever comes out is added to the table in 3.1 of the outline, whether or not it supports the claim that the worst language depends on the unit.

## 4. Limits, stated beforehand

- Observational. Within a language, sentences that split finely hold rarer words and names, which may differ in loss for other reasons.
- Within a language, token counts at fixed content vary far less than between Telugu and English. The share is an extrapolation.
- The intervals resample sentences, not GPTQ seeds, and 11 languages are fixed.
- Bytes and characters are not neutral either: Indic scripts use three bytes for most characters, and a Chinese character holds more content than a Latin letter.

## 5. Results (2026-12-25)

Sections 1 to 4 are unchanged; rule and code were committed first (`5e6c894`). Tables: `docs/paper2/figures/mechanism_{length,length_languages,bytes,bytes_ranks}.csv`, from `python scripts/length_and_units.py`.

### Check 1

| Model | E [95% interval] | Against 1 | Share explained [95% interval] | Against 0.5 |
| --- | --- | --- | --- | --- |
| **W3 act-order, equal mix (rule)** | 0.90 [0.82, 0.985] | below | 0.31 [0.05, 0.55] | **unresolved** |
| W3 act-order, *energy* | 0.89 [0.82, 0.97] | below | 0.32 [0.10, 0.53] | unresolved |
| W3 act-order, *minimax* | 0.93 [0.84, 1.01] | unresolved | 0.36 [−0.07, 0.79] | unresolved |
| W3 plain, equal mix | 0.71 [0.65, 0.77] | below | 0.67 [0.53, 0.81] | above |

1. **Splitting content into more tokens lowers the loss per token, slightly.** The interval ends just below 1 and does not include GPTQ seed noise.
2. **Whether length explains most of Telugu's position is unresolved.** The best estimate is about a third with act-order. Without act-order it is about two thirds, so the answer depends on the quantizer.

| W3 act-order, equal mix | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slope without content control | 0.79 | 0.75 | 0.78 | 0.75 | 0.89 | 0.90 | 0.88 | 0.86 | 1.00 | 0.94 | 0.97 |
| E with this language left out | 0.94 | 0.91 | 0.91 | 0.94 | 0.92 | 0.84 | 0.90 | 0.92 | 0.86 | 0.86 | 0.87 |

E stays between 0.86 and 0.94 whichever language is left out.

### Check 2

| W3 act-order, equal mix | en | de | fr | es | ru | zh | ja | th | bn | sw | te |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Per byte, nats | 0.076 | 0.142 | 0.098 | 0.095 | 0.070 | 0.081 | 0.081 | 0.068 | 0.113 | 0.169 | 0.128 |
| Per character, nats | 0.076 | 0.144 | 0.101 | 0.097 | 0.129 | 0.232 | 0.240 | 0.198 | 0.303 | 0.169 | 0.344 |

In the 14 models with multilingual calibration:

| Unit | Worst language | Least harmed | Spearman with layer error, six models |
| --- | --- | --- | --- |
| Byte | Swahili 11, German 3 | Thai 10, Russian 4 | −0.60 to −0.30 |
| Character | Telugu 13, Chinese 1 | English 14 | −0.78 to −0.53 |

Telugu is least harmed only when loss is counted per token. Layer error runs against the loss in every unit except the token (sentence, share of FP16 NLL, byte and character).

## 6. Consequence for the paper

- "Telugu loses least per token because it is split finely" may be offered as a partial explanation only, with the estimate and its interval.
- The claim that the worst language depends on the unit holds with five units. The statement that the token is the unit that disagrees is new and is added.
- No GPU run follows from this. More sentences would narrow the share; the extrapolation from within-language variation would remain.
