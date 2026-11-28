"""Quantile treatment effects (median, p90, p95 ...) with bootstrap confidence intervals.

Use these when the mean hides what matters: latency guardrails (p95 load time),
heavy-tailed revenue, or effects that only move one end of the distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class QuantileEffectResult:
    q: float
    quantile_a: float
    quantile_b: float
    effect: float  # quantile_b - quantile_a
    relative_effect: float  # effect / quantile_a (nan if quantile_a == 0)
    se: float  # bootstrap standard error of the effect
    p_value: float  # two-sided, normal approximation with the bootstrap SE
    ci_low: float  # percentile bootstrap CI
    ci_high: float


def quantile_effect(
    a,
    b,
    q: float = 0.5,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int | None = 0,
) -> QuantileEffectResult:
    """Difference in the q-th quantile (B - A), resampling each arm independently.

    a, b: per-unit metric values for control and treatment (one value per
    randomization unit; resample users, not events, or the CI will be too narrow).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or len(a) < 2 or len(b) < 2:
        raise ValueError("a and b must be 1-D with at least 2 values each")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("a and b must be finite")
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100")
    rng = np.random.default_rng(seed)
    qa, qb = float(np.quantile(a, q)), float(np.quantile(b, q))
    boot_a = np.quantile(a[rng.integers(0, len(a), (n_boot, len(a)))], q, axis=1)
    boot_b = np.quantile(b[rng.integers(0, len(b), (n_boot, len(b)))], q, axis=1)
    diffs = boot_b - boot_a
    effect = qb - qa
    se = float(diffs.std(ddof=1))
    p = float(2 * norm.sf(abs(effect) / se)) if se > 0 else float(effect == 0)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    rel = effect / qa if qa != 0 else float("nan")
    return QuantileEffectResult(q, qa, qb, effect, rel, se, p, float(lo), float(hi))
