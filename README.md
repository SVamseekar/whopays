# WhoPays + ParityQuant

**Who pays for fast inference?** This project measures how LLM inference optimizations (weight quantization, KV-cache compression and speculative decoding) change quality and speed differently across languages. It attributes each gap to the layer that causes it. It also introduces **ParityQuant**, a mixed-precision quantizer that minimizes the worst language's degradation at a fixed memory budget.

Status: the quality audit is complete (858 runs, Qwen2.5 1.5B and 3B, 11 languages); draft
results are in [the audit draft](docs/paper1/AUDIT_DRAFT.md). The first ParityQuant allocator
gave a [negative result](docs/paper2/PARITYQUANT_NEGATIVE.md), and a new method is being
tested. The speed grid is complete (264 runs). See the [build plan](docs/BUILD_PLAN.md).

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -c requirements.lock -e ".[dev,stats]"
pytest -q && ruff check src tests scripts
WHOPAYS_SLOW=1 pytest -q -m slow           # also tests that download data
python -m whopays.cli smoke --device mps   # 0.5B, 20 Belebele items x en/te
python scripts/build_notebooks.py          # regenerate notebooks/*.ipynb
python -m whopays.cli hash configs/x.yaml  # print run IDs for a job list
```

- Audit paper (draft, figures, tables, notes): [docs/paper1](docs/paper1/README.md)
- ParityQuant paper (results, tables, notes): [docs/paper2](docs/paper2/README.md)
- Spec: `docs/PRD.md`
- Build order: `docs/BUILD_PLAN.md`
- Decisions: `docs/DECISIONS.md`
- Running on Colab / Kaggle: `docs/NOTEBOOKS.md`
- Technical project map: [PNG](docs/figures/whopays-technical-map-2026-10-31.png)
- Architecture, formulas and interview questions: [interview guide](docs/INTERVIEW_GUIDE.md)
- Instructions for Claude Code: `CLAUDE.md`

Data: [whopays-audit](https://huggingface.co/datasets/Heavy-Dervish1205/whopays-audit) (item-level results of the audit paper).

Licence: Apache-2.0 (code), CC BY-SA 4.0 (data).
