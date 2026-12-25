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
