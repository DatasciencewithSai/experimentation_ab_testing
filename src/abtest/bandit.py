"""Multi-armed bandits (Thompson sampling) for conversion rates.

A bandit shifts traffic toward the arm that looks best as data arrives, which
earns more conversions during the test (less regret) at the price of a weaker,
biased estimate of how much better the winner is. Use it for short-lived
choices (headlines, promos); use a fixed-split A/B test when you need an
unbiased effect size for a lasting decision.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def prob_best(
    conversions: Sequence[int],
    trials: Sequence[int],
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    draws: int = 100_000,
    seed: int | None = 0,
) -> np.ndarray:
    """Posterior probability that each arm has the highest conversion rate
    (Beta-Binomial). Thompson sampling allocates the next traffic in these proportions.
    """
    c = np.asarray(conversions, dtype=float)
    n = np.asarray(trials, dtype=float)
    if c.ndim != 1 or c.shape != n.shape or len(c) < 2:
        raise ValueError("conversions and trials must be 1-D, same length, >= 2 arms")
    if np.any(n < 0) or np.any(c < 0) or np.any(c > n):
        raise ValueError("need 0 <= conversions <= trials")
    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError("prior parameters must be > 0")
    if draws < 1:
        raise ValueError("draws must be >= 1")
    rng = np.random.default_rng(seed)
    samples = rng.beta(prior_alpha + c, prior_beta + n - c, size=(draws, len(c)))
    return np.bincount(samples.argmax(axis=1), minlength=len(c)) / draws


@dataclass(frozen=True)
class BanditSimulation:
    trials: np.ndarray  # users sent to each arm
    conversions: np.ndarray
    regret: float  # expected conversions lost vs always showing the best arm
    regret_fixed_split: float  # same, for an equal-split A/B test of the same size
    share_best_arm: float  # share of traffic the best arm received


def simulate_thompson(
    true_rates: Sequence[float],
    n_users: int,
    batch_size: int = 100,
    seed: int | None = 0,
) -> BanditSimulation:
    """Simulate batched Thompson sampling against an equal split with the same users.

    Each batch is allocated by one posterior draw per user (Beta(1, 1) priors),
    then the posteriors are updated with that batch's outcomes.
    """
    p = np.asarray(true_rates, dtype=float)
    if p.ndim != 1 or len(p) < 2 or np.any((p < 0) | (p > 1)):
        raise ValueError("true_rates must be >= 2 rates in [0, 1]")
    if n_users < 1 or batch_size < 1:
        raise ValueError("n_users and batch_size must be >= 1")
    rng = np.random.default_rng(seed)
    k = len(p)
    trials, conv = np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.int64)
    done = 0
    while done < n_users:
        m = min(batch_size, n_users - done)
        draws = rng.beta(1 + conv, 1 + trials - conv, size=(m, k))
        alloc = np.bincount(draws.argmax(axis=1), minlength=k)
        trials += alloc
        conv += rng.binomial(alloc, p)
        done += m
    best = p.max()
    regret = float(n_users * best - trials @ p)
    regret_fixed = float(n_users * (best - p.mean()))
    return BanditSimulation(trials, conv, regret, regret_fixed, float(trials[p.argmax()] / n_users))
