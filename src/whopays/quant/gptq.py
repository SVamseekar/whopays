"""GPTQ error compensation with a damped activation Hessian, optionally in act-order."""
import torch

from whopays.quant.rtn import parameters, reconstruct


@torch.no_grad()
def factorize(hessian, damping=0.01):
    """(upper Cholesky factor of the damped inverse Hessian, dead-input mask).

    It depends on the Hessian only, so projections that share their input share one factor.
    """
    h = hessian.float().clone()
    dead = h.diag() == 0
    h[dead, dead] = 1
    h.diagonal().add_(damping * h.diag().mean())
    inv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    return inv, dead


def column_order(hessian):
    """Act-order: input columns by descending Hessian diagonal (ties keep their order)."""
    return torch.argsort(hessian.diag(), descending=True, stable=True)


@torch.no_grad()
def factorize_ordered(hessian, damping=0.01):
    """(factor, dead mask, column order) for act-order: `factorize` of the permuted Hessian."""
    order = column_order(hessian)
    return *factorize(hessian[order][:, order], damping), order


@torch.no_grad()
def quantize_weight(weight, hessian, bits=4, group_size=128, damping=0.01, factor=None,
                    act_order=False):
    """Quantize one weight.

    `factor` reuses `factorize(hessian, damping)` from a sibling, or `factorize_ordered` with
    act_order. Act-order rounds the columns with the largest inputs first, so later columns can
    absorb their error. Scales are fixed beforehand per contiguous group of the original weight
    (GPTQ's `static_groups`), so the storage format and the bit count do not change.
    """
    if weight.ndim != 2 or group_size < 1 or damping <= 0:
        raise ValueError('invalid weight shape, group size or damping')
    if hessian.shape != (weight.shape[1], weight.shape[1]):
        raise ValueError('Hessian shape must match input features')
    if not torch.isfinite(weight).all() or not torch.isfinite(hessian).all():
        raise ValueError('weights and Hessian must be finite')
    w = weight.float().clone()
    if act_order:
        return _quantize_ordered(w, factor if factor is not None else factorize_ordered(
            hessian.to(w.device), damping), bits, group_size).to(weight.dtype)
    inv, dead = factor if factor is not None else factorize(hessian.to(w.device), damping)
    w[:, dead] = 0
    q = torch.empty_like(w)
    # Process a group at a time: local sequential corrections, then one GEMM for
    # all remaining columns. This avoids a full-width rank-one update per column.
    for start in range(0, w.shape[1], group_size):
        end = min(start + group_size, w.shape[1])
        block = w[:, start:end].clone()
        errors = torch.zeros_like(block)
        scale, zero = parameters(block, bits)
        for local, j in enumerate(range(start, end)):
            q[:, j:j+1] = reconstruct(block[:, local:local+1], scale, zero, bits)
            error = (block[:, local] - q[:, j]) / inv[j, j]
            errors[:, local] = error
            block[:, local:] -= error[:, None] * inv[j, j:end][None, :]
        w[:, end:] -= errors @ inv[start:end, end:]
    return q.to(weight.dtype)


def _quantize_ordered(w, factor, bits, group_size):
    inv, dead, order = factor
    w[:, order[dead]] = 0
    grids = [parameters(w[:, s:s + group_size], bits) for s in range(0, w.shape[1], group_size)]
    groups = (order // group_size).tolist()
    w = w[:, order]
    q = torch.empty_like(w)
    for start in range(0, w.shape[1], group_size):
        end = min(start + group_size, w.shape[1])
        block = w[:, start:end].clone()
        errors = torch.zeros_like(block)
        for local, j in enumerate(range(start, end)):
            q[:, j:j+1] = reconstruct(block[:, local:local+1], *grids[groups[j]], bits)
            error = (block[:, local] - q[:, j]) / inv[j, j]
            errors[:, local] = error
            block[:, local:] -= error[:, None] * inv[j, j:end][None, :]
        w[:, end:] -= errors @ inv[start:end, end:]
    out = torch.empty_like(q)
    out[:, order] = q
    return out
