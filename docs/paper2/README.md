# Paper 2: ParityQuant

Everything written for the method paper: quantization that lowers the loss of the worst-served language. The first allocator gave a preregistered negative result. A second method (v2, layer-local minimax) failed its exploratory pilot on 2026-12-25, and a [check of seven per-layer measures](decisions/2026-12-25-layer-measure-check.md) found none that could replace its target. The next step is a paper on the mechanism.

| Path | What it is |
| --- | --- |
| [PARITYQUANT_NEGATIVE.md](PARITYQUANT_NEGATIVE.md) | The negative result of the first allocator |
| [MECHANISM_OUTLINE.md](MECHANISM_OUTLINE.md) | Outline of the mechanism paper: claims, sources, review, missing runs |
| [decisions/](decisions/) | How degradation is measured, the review of the first allocator, and the choice of the v2 method |
| [literature/](literature/) | Literature on degradation metrics and on worst-language quantization |
| [figures/](figures/) | Tables: `k2_probe500_*` (layer sensitivity), `parityquant_*` (first allocator), `pq2_*` (v2), `mechanism_*` (loss in three units) |

Some files stay where they are: [preregistration](../../PREREGISTRATION.md), [decision log](../DECISIONS.md) (including the v2 pilot rule), [run log](../RUN_LOG.md) and [research context](../RESEARCH_CONTEXT.md) serve both papers. Job lists are in [configs/](../../configs/) (`parityquant_*`, `pq2_*`) and code is in [src/whopays/parityquant/](../../src/whopays/parityquant/).

Paper 1 (the audit) is in [docs/paper1/](../paper1/README.md).
