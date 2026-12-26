"""Apply quantized/dequantized weights in place, retaining the model's float dtype.

Linear projections within decoder blocks are quantized; embeddings, norms and lm_head
remain at reference precision. Memory numbers are theoretical bit counts, not allocations.
"""
from contextlib import suppress

import torch

from whopays.quant.gptq import factorize, factorize_ordered, quantize_weight
from whopays.quant.rtn import quantize


def linear_layers(model):
    return {name: module for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear) and name != 'lm_head'}


def resolve_bitmap(model, bits):
    layers = linear_layers(model)
    if isinstance(bits, int):
        result = dict.fromkeys(layers, bits)
    else:
        result = {}
        used = set()
        for name in layers:
            matches = [k for k in bits if name == k or name.startswith(k + '.')]
            if not matches:
                raise ValueError(f'bit map missing {name}')
            key = max(matches, key=len)
            result[name] = bits[key]
            used.add(key)
        if set(bits) - used:
            raise ValueError(f'unknown or shadowed bit map keys: {set(bits) - used}')
    if not result or not set(result.values()) <= {2, 3, 4, 8}:
        raise ValueError('bit map must contain supported bits for decoder projections')
    return result


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(_move(v, device) for v in value)
    if isinstance(value, list):
        return [_move(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    return value


@torch.no_grad()
def capture_block_inputs(model, block, batches):
    """Cache one block's reference inputs on CPU; stop before executing that block."""
    class Captured(Exception):
        pass

    captured = []
    device = next(model.parameters()).device

    def collect(_module, args, kwargs):
        captured.append((_move(args, 'cpu'), _move(kwargs, 'cpu')))
        raise Captured

    hook = block.register_forward_pre_hook(collect, with_kwargs=True)
    try:
        for batch in batches:
            with suppress(Captured):
                model(**_move(batch, device), use_cache=False)
    finally:
        hook.remove()
    if len(captured) != len(batches):
        raise ValueError('calibration did not reach decoder block')
    return captured


@torch.no_grad()
def activation_hessian(model, module, batches, *, block=None, captured=None):
    device = module.weight.device
    h = torch.zeros(module.in_features, module.in_features, device=device, dtype=torch.float32)
    count = 0

    def collect(_module, args):
        nonlocal count
        x = args[0].detach().reshape(-1, module.in_features).float()
        h.addmm_(x.T, x)
        count += len(x)

    hook = module.register_forward_pre_hook(collect)
    try:
        if captured is not None:
            for args, kwargs in captured:
                block(*_move(args, device), **_move(kwargs, device))
        else:
            for batch in batches:
                model(**{k: v.to(device) for k, v in batch.items()}, use_cache=False)
    finally:
        hook.remove()
    if not count:
        raise ValueError('empty calibration activations')
    return h / count


# Projections whose inputs do not depend on each other, quantized after one shared pass, as in
# GPTQ's true-sequential order (and GPTQModel's): attention inputs, attention output, MLP
# inputs, MLP output. Projections not listed get a stage of their own, in module order.
# Phi-3 and Phi-4-mini fuse the first and third stage and list o_proj before qkv_proj.
STAGES = (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("self_attn.qkv_proj",),
          ("self_attn.o_proj",), ("mlp.gate_proj", "mlp.up_proj"), ("mlp.gate_up_proj",),
          ("mlp.down_proj",))


def _stages(block_name, names):
    local = [n[len(block_name) + 1:] for n in names]
    stages = [[f"{block_name}.{m}" for m in stage if m in local] for stage in STAGES]
    known = {m for stage in STAGES for m in stage}
    stages += [[f"{block_name}.{m}"] for m in local if m not in known]
    return [s for s in stages if s]


class StageDone(Exception):
    """Raised once every projection of a stage has seen its input: the rest of the block
    cannot change the statistics, so it is not computed."""


def run_stage(block, inputs, modules, collect):
    """Feed `inputs` through `block`, calling `collect(x)` once per batch with the input the
    stage's projections share, and stop each pass there.

    Projections of one stage receive the same tensor object (`STAGES`), so one collection
    serves all of them; a model where that does not hold is refused.
    """
    seen = []

    def hook(_module, args):
        if seen and args[0] is not seen[0]:
            raise ValueError('projections of one GPTQ stage do not share their input')
        seen.append(args[0])
        if len(seen) == len(modules):
            collect(args[0].detach())
            raise StageDone

    hooks = [m.register_forward_pre_hook(hook) for m in modules]
    try:
        for args, kwargs in inputs:
            seen.clear()
            with suppress(StageDone):
                block(*args, **kwargs)
            if len(seen) != len(modules):
                raise ValueError('empty calibration activations for a GPTQ stage')
    finally:
        seen.clear()
        for h in hooks:
            h.remove()


@torch.no_grad()
def _gptq_blocks(model, bitmap, calibration, group_size, timing=None, act_order=False):
    """Layer-by-layer GPTQ: capture the first block's inputs once, then feed each quantized
    block's outputs to the next (Frantar et al., 2023). Equivalent to recapturing every
    block's inputs from the partly quantized model, at one forward pass instead of L.

    Each stage's pass stops at the projections it measures, and projections that share an
    input share one Hessian and one factorization. Both skip repeated work only: the weights
    are bit-identical to running every pass in full (tests/test_quant.py).

    Returns each layer's relative output error on its calibration inputs,
    tr(D H D^T) / tr(W H W^T) with D = W - Q and H = E[x x^T]: the GPTQ objective
    (Frantar et al., 2023, eq. 1) normalised by the layer's output energy. It is read only;
    the quantized weights are the same with or without it. `timing`, if given, receives the
    seconds spent in block forward passes and in per-layer solves (DECISIONS 2026-11-18); it
    does not affect the weights."""
    import time

    timing = {} if timing is None else timing
    timing.update(forward_s=0.0, solve_s=0.0)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    errors: dict[str, float] = {}
    layers = linear_layers(model)
    blocks: dict[str, list[str]] = {}
    for name in bitmap:
        parts = name.split('.')
        if len(parts) < 4 or not parts[2].isdigit():
            raise ValueError(f'GPTQ supports decoder-block projections only: {name}')
        blocks.setdefault('.'.join(parts[:3]), []).append(name)
    order = sorted(blocks, key=lambda b: int(b.split('.')[2]))
    kinds = {getattr(model.get_submodule(b), 'attention_type', None) for b in order}
    if len(kinds) > 1:
        raise ValueError('blocks with different attention types need per-block masks')
    first = model.get_submodule(order[0])
    device = next(first.parameters()).device
    inputs = [(_move(a, device), _move(k, device))
              for a, k in capture_block_inputs(model, first, calibration)]
    for index, block_name in enumerate(order):
        block = model.get_submodule(block_name)
        if index and int(block_name.split('.')[2]) != int(order[index - 1].split('.')[2]) + 1:
            raise ValueError('GPTQ blocks must be consecutive to propagate inputs')
        for stage in _stages(block_name, blocks[block_name]):
            width = layers[stage[0]].in_features
            h = torch.zeros(width, width, device=device, dtype=torch.float32)
            count = 0

            def collect(x, h=h, width=width):
                nonlocal count
                x = x.reshape(-1, width).float()
                h.addmm_(x.T, x)
                count += len(x)

            sync()
            t0 = time.perf_counter()
            run_stage(block, inputs, [layers[n] for n in stage], collect)
            sync()
            timing["forward_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            h /= count
            if not torch.isfinite(h).all():
                raise ValueError(f'non-finite calibration activations for {stage}')
            factor = factorize_ordered(h) if act_order else factorize(h)
            for n in stage:
                w = layers[n].weight.float()
                q = quantize_weight(layers[n].weight, h, bitmap[n], group_size, factor=factor,
                                    act_order=act_order)
                d = w - q.float()
                energy = float(((w @ h) * w).sum())
                errors[n] = float(((d @ h) * d).sum()) / energy if energy > 0 else 0.0
                layers[n].weight.copy_(q)
                del w, q, d
            del h, factor, collect
            sync()
            timing["solve_s"] += time.perf_counter() - t0
        if index + 1 < len(order):
            t0 = time.perf_counter()
            outputs = []
            for args, kwargs in inputs:
                out = block(*args, **kwargs)
                hidden = out[0] if isinstance(out, tuple) else out
                outputs.append(((hidden, *args[1:]), kwargs))
            inputs = outputs
            sync()
            timing["forward_s"] += time.perf_counter() - t0
    return errors


@torch.no_grad()
def apply(model, bits, method='rtn', calibration=None, group_size=128, act_order=False):
    bitmap = resolve_bitmap(model, bits)
    if method not in ('rtn', 'gptq'):
        raise ValueError('method must be rtn or gptq')
    if act_order and method != 'gptq':
        raise ValueError('act_order applies to GPTQ only')
    if method == 'gptq' and not calibration:
        raise ValueError('GPTQ requires calibration batches')
    layers = linear_layers(model)
    errors, timing = None, {}
    if method == 'gptq':
        errors = _gptq_blocks(model, bitmap, calibration, group_size, timing, act_order)
    else:
        for name, bit in bitmap.items():
            layers[name].weight.copy_(quantize(layers[name].weight, bit, group_size))
    summary = bit_summary(model, bitmap, method)
    if errors is not None:
        summary['layer_error'] = {n: round(e, 8) for n, e in errors.items()}
        summary['weights_sha256'] = weights_digest(layers, bitmap)
        summary['gptq_timing_s'] = {k: round(v, 2) for k, v in timing.items()}
    return summary


def bit_summary(model, bitmap, method) -> dict:
    """Bit map, method and the theoretical weight size in bits (never a measured size)."""
    layers = linear_layers(model)
    quantized = sum(layers[n].weight.numel() for n in bitmap)
    total = sum(p.numel() for p in model.parameters())
    return {'bitmap': bitmap, 'method': method, 'memory_kind': 'computed_weight_bits',
            'weight_bits': sum(layers[n].weight.numel() * b for n, b in bitmap.items())
            + (total - quantized) * 16}


def weights_digest(layers, names) -> str:
    """SHA-256 over the quantized weights, in name order. Runs that quantize the same model
    key in different processes (whopays.parallel.chunk_jobs) must report the same digest."""
    import hashlib
    h = hashlib.sha256()
    for name in sorted(names):
        h.update(name.encode())
        h.update(layers[name].weight.detach().to('cpu', torch.float16).contiguous()
                 .view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
