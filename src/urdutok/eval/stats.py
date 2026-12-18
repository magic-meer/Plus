from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence


def _percentile_ci(samples: list[float], alpha: float = 0.05) -> tuple[float, float]:
    ordered = sorted(samples)
    n = len(ordered)
    lo = ordered[int((alpha / 2) * n)]
    hi = ordered[min(n - 1, int((1 - alpha / 2) * n))]
    return lo, hi


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[list[float]], float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    vals = list(values)
    if not vals:
        raise ValueError("values must be non-empty")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    rng = random.Random(seed)
    n = len(vals)
    samples = [stat([vals[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples)]
    return _percentile_ci(samples)


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    a_vals, b_vals = list(a), list(b)
    if len(a_vals) != len(b_vals):
        raise ValueError("paired samples must have equal length")
    diffs = [x - y for x, y in zip(a_vals, b_vals)]
    return bootstrap_ci(diffs, lambda xs: sum(xs) / len(xs), n_resamples=n_resamples, seed=seed)


def mcnemar(b: int, c: int) -> float:
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2.0 * tail)
