"""
Bayesian sequential testing — Beta-Binomial (binary) and t-posterior (continuous).

Thin wrappers over `abtest.beta_binomial_test` and `abtest.bayesian_means_test`
that keep the app-facing names and verdict strings.

Binary:     Beta(1, 1) prior updated with conversions.
Continuous: flat prior, posterior of each mean ~ t(n-1, x̄, SE).
"""

from abtest import bayesian_means_test, beta_binomial_test


def bayesian_prob_binary(
    x_conversions: int,
    x_n: int,
    y_conversions: int,
    y_n: int,
    n_samples: int = 50_000,
    seed: int | None = None,
) -> float:
    """P(rate_treatment > rate_control) under Beta(1, 1) priors. 0.5 with no data."""
    if x_n == 0 or y_n == 0:
        return 0.5
    return beta_binomial_test(
        x_conversions, x_n, y_conversions, y_n, draws=n_samples, seed=seed
    ).prob_b_beats_a


def bayesian_prob_continuous(
    x_mean: float,
    x_var: float,
    x_n: int,
    y_mean: float,
    y_var: float,
    y_n: int,
    n_samples: int = 50_000,
    seed: int | None = None,
) -> float:
    """P(mean_treatment > mean_control) with t posteriors (flat prior). 0.5 with no data."""
    if x_n < 2 or y_n < 2:
        return 0.5
    return bayesian_means_test(
        x_mean,
        max(x_var, 1e-12),
        x_n,
        y_mean,
        max(y_var, 1e-12),
        y_n,
        draws=n_samples,
        seed=seed,
    ).prob_b_beats_a


def get_bayesian_verdict(prob: float, threshold: float = 0.95) -> str:
    """
    PM-readable verdict from a posterior probability.

    threshold=0.95 means: stop when we're 95% sure which group is better.
    """
    if prob >= threshold:
        return "Stop — Treatment Wins"
    if prob <= 1.0 - threshold:
        return "Stop — Control Wins"
    return "Continue"
