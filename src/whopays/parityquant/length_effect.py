"""Does splitting the same content into more tokens change a language's quantization loss?

Rule and definitions: docs/paper2/decisions/2026-12-25-length-and-units.md. Inputs are aligned
sentence x language arrays of NLL increase and token count on parallel sentences.
"""
from __future__ import annotations

import numpy as np


def _score(e: float, loss: np.ndarray, x: np.ndarray, lang: np.ndarray) -> tuple[float, np.ndarray]:
    """Profile score of the elasticity; sentence and language effects are fitted by rescaling."""
    w = np.exp(e * x)
    rows, columns = loss.sum(1), loss.sum(0)
    for _ in range(200):
        sentence = rows / (w @ lang)
        new = columns / (sentence @ w)
        done = np.abs(new / lang - 1).max() < 1e-10
        lang = new
        if done:
            break
    fitted = (rows / (w @ lang))[:, None] * w * lang
    return float((x * (loss - fitted)).sum()), lang


def elasticity(loss: np.ndarray, tokens: np.ndarray) -> float:
    """E in: expected loss = sentence effect x language effect x tokens^E.

    Poisson pseudo-likelihood with two-way effects, which needs no positive losses, only a
    positive total per sentence and language. Languages are scaled to the same mean first.
    """
    loss = loss / loss.mean(0)
    if (loss.sum(1) <= 0).any():
        raise ValueError("a sentence has no positive total loss")
    x = np.log(tokens)
    x = x - x.mean(0)
    a, b, lang = 0.5, 1.5, np.ones(loss.shape[1])
    fa, lang = _score(a, loss, x, lang)
    for _ in range(50):
        fb, lang = _score(b, loss, x, lang)
        if abs(b - a) < 1e-7 or fb == fa:
            return float(b)
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
    raise RuntimeError("elasticity did not converge")


def share_explained(loss: np.ndarray, tokens: np.ndarray, target: int) -> float:
    """Part of the target's log gap in loss per token that the elasticity predicts."""
    others = np.arange(loss.shape[1]) != target
    size = np.log(tokens.mean(0))
    per_token = np.log(loss.mean(0)) - size
    gap = per_token[others].mean() - per_token[target]
    expected = (1 - elasticity(loss, tokens)) * (size[target] - size[others].mean())
    return float(expected / gap)


def raw_slopes(loss: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Per language: slope of relative loss on relative tokens, content not held fixed."""
    y, x = loss / loss.mean(0) - 1, tokens / tokens.mean(0) - 1
    return (x * y).sum(0) / (x * x).sum(0)


def bootstrap(loss: np.ndarray, tokens: np.ndarray, statistic, n: int = 2000,
              seed: int = 0) -> np.ndarray:
    """95% percentile interval over sentences; the first axis is low and high."""
    rng = np.random.default_rng(seed)
    draws = [statistic(loss[i], tokens[i])
             for i in (rng.integers(0, len(loss), len(loss)) for _ in range(n))]
    return np.percentile(draws, [2.5, 97.5], axis=0)
