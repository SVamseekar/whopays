# Adversarial review: H1–H3 on the full audit (2026-12-23)

Claims reviewed before they enter `docs/paper1/AUDIT_DRAFT.md`. Data: the 858 audit runs, Belebele, primary cells (multilingual calibration, seed 0), 2,000 item resamples. Tables: `docs/paper1/figures/audit_full_*.csv`.

## H1: "language gaps grow with token premium and lower FP16 accuracy"

- **Metric dependence (needs a narrower claim).** The fifth amendment requires raw-points H1 beside the primary headroom-relative version. It had not been computed. In raw points only 2 of 22 configurations support H1 (1.5B W8 + eviction, 3B FP16 + eviction). Seven have an interval that excludes zero on the opposite side: all six W3 configurations, and 1.5B W4 with full cache. Under W3, higher-accuracy languages lose more points and low-accuracy languages lose a larger share of their headroom. Under eviction of an otherwise intact model, the two metrics agree.
- **Floor (survives, with disclosure).** Languages under 40% at FP16 (1.5B: bn, sw, te; 3B: sw, te) have little headroom, so their relative loss is unstable. A post hoc rerun without them keeps all nine supports and gives 14 of 22, on 7 or 8 languages. It is exploratory.
- **Mechanism (needs a narrower claim).** Eviction supports are close to mechanical: a fixed 256-token budget only truncates Telugu, Bengali and Thai prompts to a meaningful degree. That penalty is prior art ("Equal Tokens, Unequal Losses").
- **Multiplicity (disclose).** The 22 configurations share items and the FP16 baseline and are not independent. No correction was preregistered.
- **Seed (disclose).** One GPTQ seed per cell. The 1.5B W4 seed spread reaches 4.9 points per language.
- **Verdict: narrow.** "Relative to above-chance accuracy, loss rises with token premium or falls with FP16 accuracy in 9 of 22 configurations. In raw points the relation holds in 2 and reverses in 7."

## H2: "at least one weight × KV interaction is nonzero"

- **Floor.** Bengali under 3B W3 + eviction is at 26.8% (chance 25%); the positive interaction means that nothing was left to lose.
- **Multiplicity.** Only Bengali survives correction over all 132 tests. The Japanese 1.5B W4 × 4-bit cache result (p_BH 0.049) is marginal.
- **Verdict: narrow.** "Supported by the preregistered rule in 3 of 132 tests. We find no evidence that weight and cache compression compound super-additively in the two eviction cases; both are sub-additive." The Japanese term is negative and marginal, and is reported as such.

## H3: "endowment explains less than half the gap"

- **Undefined quantity (needs a narrower claim).** Of 220 language gaps, only 69 have an interval excluding zero. A share of a gap that may be zero carries no information. Among the 69, 7 have an endowment share below one half, and all 7 are Chinese.
- **Sign.** Most of the 69 gaps are negative: under GPTQ, English loses more raw points than the other language. The decomposition therefore mostly explains why English loses more.
- **Collinearity.** FP16 gold log-probability is a difficulty covariate that also carries the floor, so a large endowment share is not evidence of equal treatment.
- **Verdict: narrow.** "H3 is not supported in any configuration. The earlier reading that gaps are mostly explained by endowments applies only to the 69 gaps distinguishable from zero, and is descriptive."

## Novelty

Two web searches on 2026-12-23 (composed multilingual audit; chance-normalised degradation) found no competing composed audit. This is a light check, not the pre-submission search. Marchisio et al. (arXiv 2407.03211) remain the reference for non-Latin harm under quantization, using change relative to FP16.

## Strongest opposite claim

Weight quantization does not hurt high-premium languages more; it hurts the languages the model is good at, and the reverse appears only after dividing by a small headroom. The raw-points table supports this under W3. The paper must show both metrics side by side and let neither stand alone.
