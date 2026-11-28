"""Bayesian comparison of two arms: Beta-Binomial for conversion rates,
Student-t posteriors (flat prior) for means."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BayesResult:
    prob_b_beats_a: float
    expected_lift: float  # E[(p_b - p_a) / p_a]
    expected_loss_choosing_b: float  # E[max(p_a - p_b, 0)]
    expected_loss_choosing_a: float  # E[max(p_b - p_a, 0)]


def beta_binomial_test(
    conversions_a: int,
    n_a: int,
    conversions_b: int,
    n_b: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    draws: int = 200_000,
    seed: int | None = 0,
) -> BayesResult:
    """Monte Carlo posterior comparison of two Beta-Binomial conversion rates."""
    rng = np.random.default_rng(seed)
    pa = rng.beta(prior_alpha + conversions_a, prior_beta + n_a - conversions_a, draws)
    pb = rng.beta(prior_alpha + conversions_b, prior_beta + n_b - conversions_b, draws)
    diff = pb - pa
    return BayesResult(
        prob_b_beats_a=float((diff > 0).mean()),
        expected_lift=float((diff / pa).mean()),
        expected_loss_choosing_b=float(np.maximum(-diff, 0).mean()),
        expected_loss_choosing_a=float(np.maximum(diff, 0).mean()),
    )


def bayesian_means_test(
    mean_a: float,
    var_a: float,
    n_a: int,
    mean_b: float,
    var_b: float,
    n_b: int,
    draws: int = 200_000,
    seed: int | None = 0,
) -> BayesResult:
    """Monte Carlo comparison of two means from summary statistics.

    With a flat prior on (mean, log sd), each arm's mean has a Student-t posterior
    with n - 1 degrees of freedom, centred on the sample mean with scale sqrt(var / n).
    expected_lift is E[(mu_b - mu_a) / mu_a] evaluated at the posterior draws, so it is
    only meaningful when mean_a is far from 0.
    """
    if n_a < 2 or n_b < 2:
        raise ValueError("need at least 2 observations per arm")
    if var_a < 0 or var_b < 0:
        raise ValueError("variances must be >= 0")
    if draws < 1:
        raise ValueError("draws must be >= 1")
    rng = np.random.default_rng(seed)
    mu_a = mean_a + np.sqrt(var_a / n_a) * rng.standard_t(n_a - 1, draws)
    mu_b = mean_b + np.sqrt(var_b / n_b) * rng.standard_t(n_b - 1, draws)
    diff = mu_b - mu_a
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = float((diff / mu_a).mean())
    return BayesResult(
        prob_b_beats_a=float((diff > 0).mean()),
        expected_lift=lift,
        expected_loss_choosing_b=float(np.maximum(-diff, 0).mean()),
        expected_loss_choosing_a=float(np.maximum(diff, 0).mean()),
    )
