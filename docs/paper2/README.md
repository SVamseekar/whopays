# Paper 2: ParityQuant

Everything written for the method paper: quantization that lowers the loss of the worst-served language. The first allocator gave a preregistered negative result. A second method (v2, layer-local minimax) failed its exploratory pilot on 2026-12-25, and a [check of seven per-layer measures](decisions/2026-12-25-layer-measure-check.md) found none that could replace its target. A corrected version with token-weighted errors was [tested under a preregistered rule](decisions/2026-12-26-h5-method-test.md) (H5) and was negative on 2026-12-26. The work now goes into a paper on the mechanism.

| Path | What it is |
| --- | --- |
| [PARITYQUANT_NEGATIVE.md](PARITYQUANT_NEGATIVE.md) | The negative result of the first allocator |
| [MECHANISM_OUTLINE.md](MECHANISM_OUTLINE.md) | Outline of the mechanism paper: claims, sources, review, missing runs |
| [MECHANISM_DRAFT.md](MECHANISM_DRAFT.md) | Draft of the mechanism paper: sections 3 to 5 so far |
| [decisions/](decisions/) | How degradation is measured, the review of the first allocator, and the choice of the v2 method |
| [literature/](literature/) | Literature on degradation metrics and on worst-language quantization |
| [figures/](figures/) | Tables: `k2_probe500_*` (layer sensitivity), `parityquant_*` (first allocator), `pq2_*` (v2), `mechanism_*` (loss in five units, runs A and B), `method_test*` (H5) |

Some files stay where they are: [preregistration](../../PREREGISTRATION.md), [decision log](../DECISIONS.md) (including the v2 pilot rule), [run log](../RUN_LOG.md) and [research context](../RESEARCH_CONTEXT.md) serve both papers. Job lists are in [configs/](../../configs/) (`parityquant_*`, `pq2_*`) and code is in [src/whopays/parityquant/](../../src/whopays/parityquant/).

Paper 1 (the audit) is in [docs/paper1/](../paper1/README.md).
