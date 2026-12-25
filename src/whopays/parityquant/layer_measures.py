"""Per-layer error measures that use the gradient of the loss (measures B1 to B3).

For one linear layer with input x_t, full-precision weight W and quantized weight Q, the layer's
output error at token t is e_t = (W − Q) x_t, and g_t is the gradient of the text's summed
next-token NLL with respect to the layer's output. Per window, averaged over tokens:

- B1: |e_t|², the absolute output error;
- B2: Σ_r mean(g_tr²) · mean(e_tr²), the error weighted by each output channel's squared gradient;
- B3: (g_t · e_t)², the squared first-order change of the loss;
- A0: |e_t|² relative to |W x_t|², the pilot's target.

All are taken in the full-precision model, one layer's error at a time: errors made earlier in a
quantized model are not in the inputs. Protocol:
docs/paper2/decisions/2026-12-25-layer-measure-check.md.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping

import torch

from whopays.quant.fakequant import linear_layers

Deltas = Mapping[str, Mapping[str, torch.Tensor]]  # {model tag: {layer: W − Q}}


def window_measures(model, input_ids: torch.Tensor, deltas: Deltas) -> list[dict]:
    """One row per model tag and layer for one window; one forward and one backward pass."""
    layers = linear_layers(model)
    names = set(next(iter(deltas.values())))
    if any(set(d) != names for d in deltas.values()) or not names <= set(layers):
        raise ValueError("every model needs the same known layers")
    rows, handles = [], []

    def score(name, x, y, grad):
        g = grad.reshape(-1, grad.shape[-1])
        x = x.reshape(-1, x.shape[-1])
        size = float(y.reshape(g.shape).pow(2).sum(1).mean())
        fisher = g.pow(2).mean(0)
        for tag, delta in deltas.items():
            e = x @ delta[name].T
            absolute = float(e.pow(2).sum(1).mean())
            rows.append({"tag": tag, "layer": name, "A0": absolute / size, "B1": absolute,
                         "B2": float((fisher * e.pow(2).mean(0)).sum()),
                         "B3": float((g * e).sum(1).pow(2).mean())})

    def hook(name):
        def forward(_module, args, output):
            x, y = args[0].detach(), output.detach()
            output.register_hook(lambda grad: score(name, x, y, grad.detach()))
        return forward

    flags = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    handles.append(model.get_input_embeddings().register_forward_hook(
        lambda _m, _a, output: output.requires_grad_(True)))
    handles += [layers[n].register_forward_hook(hook(n)) for n in names]
    try:
        with torch.enable_grad():
            logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1].float()
            torch.nn.functional.cross_entropy(logits, input_ids[0, 1:],
                                              reduction="sum").backward()
    finally:
        for handle in handles:
            handle.remove()
        for n, p in model.named_parameters():
            p.requires_grad_(flags[n])
    if len(rows) != len(names) * len(deltas):
        raise RuntimeError("a layer received no gradient")
    return rows


def run_rounds(model, windows: Mapping[str, list], deltas: Deltas, *, deadline: float,
               on_round: Callable[[list[dict]], None], clock=time.monotonic) -> int:
    """Round k scores window k of every language, so every finished round covers all of them.

    Stops before a round that would probably end after `deadline`. Returns the rounds done.
    """
    longest, rounds = 0.0, min(len(w) for w in windows.values())
    for k in range(rounds):
        start = clock()
        if start + longest > deadline:
            return k
        rows = []
        for lang, ids in windows.items():
            rows += [{"lang": lang, "window": k, **r}
                     for r in window_measures(model, ids[k], deltas)]
        on_round(rows)
        longest = max(longest, clock() - start)
    return rounds


def weight_deltas(model, quantized: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """W − Q per layer, for the stored weights of one quantized model."""
    layers = linear_layers(model)
    if set(quantized) != set(layers):
        raise ValueError("stored weights do not cover the model's linear layers")
    return {n: layers[n].weight.detach().float() - q.float() for n, q in quantized.items()}


def language_windows(batches: Iterable[dict], languages: Iterable[str], length: int) -> dict:
    """The first `length` tokens of each calibration window, grouped by language."""
    out: dict[str, list] = {}
    for lang, batch in zip(languages, batches, strict=True):
        out.setdefault(lang, []).append(batch["input_ids"][:, :length])
    return out


def score_pilot(repo: str, out: str, *, rounds: int, window: int, deadline: float,
                seeds: tuple[int, ...] = (0, 1, 2), arms: tuple[str, ...] = ("energy", "minimax")):
    """Measures of the pilot's W3 models from their cached weights, one file per seed and round.

    Each seed gets an equal part of the time left. Arms of one seed share the calibration
    windows, so one pass over the full-precision model scores them together.
    """
    import json
    from pathlib import Path

    import pandas as pd
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from whopays.config import RunConfig
    from whopays.quant.calibration import calibration_set
    from whopays.quant.fakequant import weights_digest

    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    configs = {(arm, seed): RunConfig(
        model="Qwen/Qwen2.5-1.5B-Instruct", task="flores_nll", lang="en", weight="w3_gptq",
        calib="multi", seed=seed, act_order=True, calib_mix=arm) for seed in seeds for arm in arms}
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(name)
    # FP16 as in the pilot, then float32: W − Q uses the weights that were quantized.
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).float().eval()
    for left, seed in zip(range(len(seeds), 0, -1), seeds, strict=True):
        deltas, digest = {}, None
        for arm in arms:
            key = configs[arm, seed].model_key()
            path = hf_hub_download(repo, f"{key}/weights.safetensors", local_dir="/tmp/pq2")
            info = json.loads(Path(hf_hub_download(repo, f"{key}/quantization.json",
                                                   local_dir="/tmp/pq2")).read_text())
            weights = load_file(path)
            holders = {n: torch.nn.Linear(1, 1, bias=False) for n in weights}
            for n, q in weights.items():
                holders[n].weight = torch.nn.Parameter(q, requires_grad=False)
            if weights_digest(holders, info["bitmap"]) != info["weights_sha256"]:
                raise RuntimeError(f"{key}: weights do not match their recorded digest")
            digest = info["calibration"]["sha256"]
            deltas[arm] = weight_deltas(model, weights)
            del weights, holders
            Path(path).unlink()
        batches, provenance = calibration_set(tokenizer, "multi", seed)
        if provenance["sha256"] != digest:
            raise RuntimeError(f"seed {seed}: calibration windows differ from the pilot's")
        windows = {lang: w[:rounds] for lang, w in language_windows(
            batches, provenance["window_languages"], window).items()}

        def save(rows, seed=seed):
            frame = pd.DataFrame(rows).rename(columns={"tag": "calib_mix"}).assign(seed=seed)
            k = int(frame.window.iloc[0])
            frame.to_parquet(folder / f"seed{seed}-round{k}.parquet", index=False)
            print(f"seed {seed} round {k} done at {time.strftime('%H:%M:%S')}", flush=True)

        now = time.monotonic()
        run_rounds(model, windows, deltas, deadline=now + (deadline - now) / left, on_round=save)
        del deltas
    return pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("seed*-round*.parquet"))],
                     ignore_index=True)
