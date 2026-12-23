"""FR-5 gate: speculative output must equal plain greedy, token for token.

Generation runs past EOS so every prompt reaches `max_new_tokens`, which forces eviction and
quantized residual flushes. A divergence is a harness bug, never a finding.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import torch

from whopays.config import RunConfig
from whopays.decoding.speculative import generate
from whopays.languages import CODES

POLICIES = ("full", "quant4", "evict")
# Largest FP32 change of a top-two logit gap that still counts as rounding (DECISIONS 2026-12-23).
FP32_LIMIT = 0.01


def report(bundle, model: str, prompts: dict[str, list[list[int]]], *, max_new_tokens: int = 256,
           policies: Sequence[str] = POLICIES, kv_budget: int = 256,
           compressed_block: bool = True) -> pd.DataFrame:
    """Per policy × language: prompts compared, exact outputs, first divergence, target calls."""
    rows = []
    for kv in policies:
        for lang, group in prompts.items():
            cfg = RunConfig(model=model, task="mgsm", lang=lang, kv=kv, kv_budget=kv_budget,
                            spec=True)
            plain_cfg = cfg.model_copy(update={"spec": False})
            exact, first, plain_calls, spec_calls = 0, None, 0, 0
            for ids in group:
                plain = generate(bundle, plain_cfg, ids, max_new_tokens=max_new_tokens,
                                 eos_token_id=[])
                spec = generate(bundle, cfg, ids, max_new_tokens=max_new_tokens, eos_token_id=[],
                                compressed_block=compressed_block)
                plain_calls += plain["target_forwards"]
                spec_calls += spec["target_forwards"]
                if plain["token_ids"] == spec["token_ids"]:
                    exact += 1
                elif first is None:
                    pairs = zip(plain["token_ids"], spec["token_ids"], strict=False)
                    first = next((i for i, (a, b) in enumerate(pairs) if a != b),
                                 min(len(plain["token_ids"]), len(spec["token_ids"])))
            rows.append({"kv": kv, "lang": lang, "n_prompts": len(group), "exact": exact,
                         "first_divergence": first, "plain_target_forwards": plain_calls,
                         "spec_target_forwards": spec_calls})
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame, *, min_prompts: int = 100,
            languages: Sequence[str] | None = None) -> str:
    """FAIL on any divergence; INCOMPLETE below `min_prompts` per policy or a missing language."""
    if (table.exact < table.n_prompts).any():
        return "FAIL"
    covered = all(set(g.lang) >= set(languages or []) and g.n_prompts.sum() >= min_prompts
                  for _, g in table.groupby("kv"))
    return "PASS" if covered else "INCOMPLETE"


def mgsm_prompts(tokenizer, per_language: int = 10, languages: Sequence[str] = CODES):
    """Fixed first MGSM prompts per language, as token IDs."""
    from whopays.datasets import mgsm
    from whopays.tasks.mgsm import build_prompt

    return {lang: [tokenizer.encode(build_prompt(lang, item["question"]), add_special_tokens=True)
                   for item in mgsm(lang)[:per_language]] for lang in languages}


def run_gate(model: str, *, per_language: int = 10, root=None, sync: bool = True, loader=None):
    """Run the T4 gate over 11 languages and store its table in the results dataset."""
    from whopays.env import env_info, results_root
    from whopays.io import hub_sync
    from whopays.models.loader import load

    root = Path(root) if root is not None else results_root()
    folder = root / f"exactness-{model.split('/')[-1]}"
    if sync and not folder.exists():
        hub_sync.pull_runs(root, [folder.name])
    stored = folder / "verdict.json"
    if stored.exists():
        record = json.loads(stored.read_text())
        if record["verdict"] == "PASS" and record["code_version"] == env_info()["code_version"]:
            return pd.read_json(folder / "table.jsonl", lines=True), "PASS"
    cfg = RunConfig(model=model, task="mgsm", lang="en", spec=True)
    bundle = (loader or load)(cfg)
    table = report(bundle, model, mgsm_prompts(bundle.tokenizer, per_language))
    state = verdict(table, min_prompts=100, languages=CODES)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_json(folder / "table.jsonl", orient="records", lines=True)
    (folder / "verdict.json").write_text(json.dumps({"verdict": state, **env_info()}) + "\n")
    if sync:
        hub_sync.push_run(folder)
    return table, state


def compare_paths(reference: torch.Tensor, other: torch.Tensor, tokens: Sequence[int],
                  other_tokens: Sequence[int]) -> list[dict]:
    """Top-two logit gaps of two decoding paths, up to and including their first divergence.

    Row i of each logits tensor chose token i. Up to the first divergence both paths have seen
    the same tokens, so any difference between rows is numerical or a bug. `margin` is the
    reference token's lead over the rival (the other path's token at a divergence, otherwise
    the runner-up), `margin_other` the same lead in the other path, `shift` their difference.
    """
    rows = []
    for i, (a, b) in enumerate(zip(tokens, other_tokens, strict=True)):
        ref, alt = reference[i].float(), other[i].float()
        masked = ref.clone()
        masked[a] = -torch.inf
        rival = b if b != a else int(masked.argmax())
        margin, margin_other = float(ref[a] - ref[rival]), float(alt[a] - alt[rival])
        rows.append({"position": i, "token": a, "rival": rival, "diverged": a != b,
                     "rival_rank": int((masked > ref[rival]).sum()) + 1,
                     "margin": margin, "margin_other": margin_other,
                     "shift": abs(margin - margin_other),
                     "max_logit_diff": float((ref - alt).abs().max())})
        if a != b:
            break
    return rows


@torch.no_grad()
def margin_rows(bundle, model: str, prompts: dict[str, list[list[int]]], kv: str, *,
                max_new_tokens: int = 256, kv_budget: int = 256) -> pd.DataFrame:
    """Per-position gaps of speculative against plain decoding under one cache policy.

    `path == "stock"` rows (full cache only) are a control without our decoding code: one
    ordinary Transformers forward over the plain output, against the one-token path.
    """
    rows = []
    for lang, group in prompts.items():
        cfg = RunConfig(model=model, task="mgsm", lang=lang, kv=kv, kv_budget=kv_budget,
                        spec=True)
        for item, ids in enumerate(group):
            traces, tokens = {}, {}
            for name in ("plain", "spec"):
                traces[name] = []
                tokens[name] = generate(
                    bundle, cfg.model_copy(update={"spec": name == "spec"}), ids,
                    max_new_tokens=max_new_tokens, eos_token_id=[], compressed_block=True,
                    trace=traces[name])["token_ids"]
            if kv == "full":
                sequence = torch.tensor([[*ids, *tokens["plain"][:-1]]], device=bundle.device)
                traces["stock"] = bundle.model(
                    input_ids=sequence, use_cache=False,
                    logits_to_keep=len(tokens["plain"])).logits[0]
                tokens["stock"] = traces["stock"].argmax(dim=-1).tolist()
            for path in tokens.keys() - {"plain"}:
                rows += [{"kv": kv, "lang": lang, "item": item, "path": path, **row}
                         for row in compare_paths(traces["plain"], traces[path],
                                                  tokens["plain"], tokens[path])]
        print(f"margins {kv} {lang} done", flush=True)
    return pd.DataFrame(rows)


def margin_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Per dtype × policy × path: divergences, their margins, and shifts where outputs agree."""
    out = []
    for (dtype, kv, path), g in rows.groupby(["dtype", "kv", "path"]):
        split, same = g[g.diverged], g[~g.diverged]
        out.append({"dtype": dtype, "kv": kv, "path": path,
                    "prompts": len(g[["lang", "item"]].drop_duplicates()),
                    "diverged": len(split), "positions": len(g),
                    "margin_med": split.margin.median(), "margin_max": split.margin.max(),
                    "shift_max_split": split["shift"].max(),
                    "worst_rank": split.rival_rank.max(),
                    "shift_med_same": same["shift"].median(),
                    "shift_p999_same": same["shift"].quantile(0.999),
                    "shift_max_same": same["shift"].max()})
    return pd.DataFrame(out)


def diagnose(rows: pd.DataFrame) -> dict[str, str]:
    """Cause per cache policy, by the rule fixed before the run (DECISIONS 2026-12-23).

    A logic error moves logits in any precision, and at agreeing positions too, so FP32 decides:
    BUG if any FP32 gap moves by more than `FP32_LIMIT`. Otherwise ROUNDING if every FP16
    divergence has a margin no larger than the largest gap change in the FP16 stock control,
    and UNRESOLVED if one is larger.
    """
    spec = rows[rows.path == "spec"]
    stock = rows[(rows.path == "stock") & (rows.dtype == "fp16")]
    if stock.empty or set(spec.dtype) != {"fp16", "fp32"}:
        raise ValueError("diagnose needs fp16 and fp32 rows and the fp16 stock control")
    limit = stock["shift"].max()
    out = {}
    for kv, g in spec.groupby("kv"):
        exact, half = g[g.dtype == "fp32"], g[(g.dtype == "fp16") & g.diverged]
        if exact.empty or not (g.dtype == "fp16").any():
            raise ValueError(f"{kv} lacks one precision")
        if not exact["shift"].max() <= FP32_LIMIT:  # NaN is a failure too
            out[kv] = "BUG"
        else:
            out[kv] = "ROUNDING" if (half.margin <= limit).all() else "UNRESOLVED"
    return out


def run_margins(model: str, dtype: str, *, per_language: int = 10, max_new_tokens: int = 256,
                policies: Sequence[str] = POLICIES, languages: Sequence[str] = CODES,
                tag: str = "", root=None, sync: bool = True, loader=None) -> pd.DataFrame:
    """Log the gaps for one precision, one file per policy; finished policies are reused.

    FP32 and FP64 upcast the same FP16 weights, so only the arithmetic changes. In FP64 the
    draft stays in FP16 to fit a T4; it only proposes tokens. `tag` names a separate folder.
    """
    from whopays.env import env_info, results_root
    from whopays.io import hub_sync
    from whopays.models.loader import load

    if dtype not in ("fp16", "fp32", "fp64"):
        raise ValueError("dtype must be fp16, fp32 or fp64")
    root = Path(root) if root is not None else results_root()
    folder = root / f"exactness-margins{tag and '-' + tag}-{model.split('/')[-1]}-{dtype}"
    if sync and not folder.exists():
        hub_sync.pull_runs(root, [folder.name])
    folder.mkdir(parents=True, exist_ok=True)
    info, bundle, frames = env_info(), None, []
    for kv in policies:
        path = folder / f"{kv}.parquet"
        if path.exists():
            stored = pd.read_parquet(path)
            if set(stored.code_version) == {info["code_version"]}:
                frames.append(stored)
                continue
        if bundle is None:
            bundle = (loader or load)(RunConfig(model=model, task="mgsm", lang="en", spec=True))
            if dtype == "fp32":
                bundle.model.float()
                bundle.draft.float()
            elif dtype == "fp64":
                bundle.model.double()
            prompts = mgsm_prompts(bundle.tokenizer, per_language, languages)
        frame = margin_rows(bundle, model, prompts, kv, max_new_tokens=max_new_tokens)
        frame = frame.assign(dtype=dtype, code_version=info["code_version"])
        partial = path.with_suffix(".tmp")
        frame.to_parquet(partial)
        partial.replace(path)
        (folder / "env.json").write_text(json.dumps(info) + "\n")
        if sync:
            hub_sync.push_run(folder)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
