# Paper 1: the audit

Everything written for *Who pays for faster inference? A per-language audit of LLM serving optimizations*.

| Path | What it is |
| --- | --- |
| [AUDIT_DRAFT.md](AUDIT_DRAFT.md) | The paper |
| [references.bib](references.bib) | Its references. `scripts/build_references.py` writes the list in the draft |
| [figures/paper/](figures/paper/) | The four figures (`scripts/paper_figures.py`) |
| [figures/](figures/) | The tables behind the paper: `audit_full_*`, `speed_*` and `replication_*`. `audit_interim_*` are early looks and are not cited |
| [literature/](literature/) | Prior-art search and method background |
| [decisions/](decisions/) | Reviews and long decision notes about the audit |

Some files serve both papers and stay where they are: [preregistration](../../PREREGISTRATION.md), [decision log](../DECISIONS.md), [run log](../RUN_LOG.md) and [research context](../RESEARCH_CONTEXT.md). The public dataset is [whopays-audit](https://huggingface.co/datasets/Heavy-Dervish1205/whopays-audit); its card and licence are in [release/audit/](../../release/audit/).

Paper 2 (ParityQuant) is not in this folder. That includes [the negative result of the first allocator](../preprint/PARITYQUANT_NEGATIVE.md).
