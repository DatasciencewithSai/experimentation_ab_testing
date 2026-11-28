"""
mSPRT (mixture Sequential Probability Ratio Test) — Bernoulli and continuous.
Based on Johari et al. (2019) "Always Valid Inference" — arXiv:1512.04922

The statistics come from the `abtest` library at the repo root; this module keeps
the app-facing names, the day-by-day simulators and the verdict strings.
"""

import numpy as np
import pandas as pd
from scipy import stats

from abtest import msprt_means, msprt_proportions, two_proportion_ztest


def msprt_statistic(
    x_conversions: int, x_n: int, y_conversions: int, y_n: int, tau: float
) -> float:
    """
    mSPRT likelihood ratio for Bernoulli outcomes (control x, treatment y).

    Thin wrapper over abtest.msprt_proportions (Johari et al.): mixing prior
    N(0, tau^2) on the difference in rates, unpooled variance of the difference.
    Values >= 1/alpha mean there is enough evidence to stop.
    """
    if x_n == 0 or y_n == 0:
        return 1.0
    return msprt_proportions(x_conversions, x_n, y_conversions, y_n, tau=tau).likelihood_ratio


def simulate_experiment(
    baseline_rate: float,
    mde: float,
    n_days: int,
    daily_traffic: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a day-by-day A/B test with a true lift equal to mde.

    Returns a DataFrame with cumulative columns:
        day, control_conversions, treatment_conversions, n_control, n_treatment
    """
    rng = np.random.default_rng(seed)
    treatment_rate = baseline_rate + mde

    rows = []
    cum_ctrl_conv = 0
    cum_trt_conv = 0
    cum_ctrl_n = 0
    cum_trt_n = 0

    for day in range(1, n_days + 1):
        ctrl_obs = rng.binomial(daily_traffic, baseline_rate)
        trt_obs = rng.binomial(daily_traffic, treatment_rate)

        cum_ctrl_conv += ctrl_obs
        cum_trt_conv += trt_obs
        cum_ctrl_n += daily_traffic
        cum_trt_n += daily_traffic

        rows.append(
            {
                "day": day,
                "control_conversions": cum_ctrl_conv,
                "treatment_conversions": cum_trt_conv,
                "n_control": cum_ctrl_n,
                "n_treatment": cum_trt_n,
            }
        )

    return pd.DataFrame(rows)


def compute_classical_pvalue(x_conversions: int, x_n: int, y_conversions: int, y_n: int) -> float:
    """Two-proportion z-test p-value (two-sided, pooled). Returns 1.0 on degenerate inputs."""
    if x_n == 0 or y_n == 0:
        return 1.0
    if x_conversions + y_conversions in (0, x_n + y_n):
        return 1.0
    return two_proportion_ztest(x_conversions, x_n, y_conversions, y_n).p_value


def msprt_statistic_continuous(
    x_mean: float,
    x_var: float,
    x_n: int,
    y_mean: float,
    y_var: float,
    y_n: int,
    tau: float,
) -> float:
    """
    mSPRT likelihood ratio for continuous outcomes (revenue, time, etc.).

    Thin wrapper over abtest.msprt_means; tau is the prior spread of the effect
    in metric units (typically the MDE).
    """
    if x_n < 2 or y_n < 2:
        return 1.0
    return msprt_means(
        x_mean, max(x_var, 1e-12), x_n, y_mean, max(y_var, 1e-12), y_n, tau=tau
    ).likelihood_ratio


def simulate_experiment_continuous(
    baseline_mean: float,
    baseline_std: float,
    mde: float,
    n_days: int,
    daily_traffic: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a day-by-day continuous-metric A/B test (e.g. revenue per user).

    Returns a DataFrame with cumulative columns:
        day, ctrl_mean, ctrl_var, trt_mean, trt_var, n_control, n_treatment
    """
    rng = np.random.default_rng(seed)
    treatment_mean = baseline_mean + mde

    cum_ctrl_sum = cum_ctrl_sq = 0.0
    cum_trt_sum = cum_trt_sq = 0.0
    cum_n = 0
    rows = []

    for day in range(1, n_days + 1):
        ctrl_obs = rng.normal(baseline_mean, baseline_std, daily_traffic)
        trt_obs = rng.normal(treatment_mean, baseline_std, daily_traffic)

        cum_ctrl_sum += ctrl_obs.sum()
        cum_ctrl_sq += (ctrl_obs**2).sum()
        cum_trt_sum += trt_obs.sum()
        cum_trt_sq += (trt_obs**2).sum()
        cum_n += daily_traffic

        ctrl_mean = cum_ctrl_sum / cum_n
        trt_mean = cum_trt_sum / cum_n
        # Unbiased sample variance via sum-of-squares identity
        ctrl_var = max((cum_ctrl_sq - cum_n * ctrl_mean**2) / (cum_n - 1), 1e-12)
        trt_var = max((cum_trt_sq - cum_n * trt_mean**2) / (cum_n - 1), 1e-12)

        rows.append(
            {
                "day": day,
                "ctrl_mean": ctrl_mean,
                "ctrl_var": ctrl_var,
                "trt_mean": trt_mean,
                "trt_var": trt_var,
                "n_control": cum_n,
                "n_treatment": cum_n,
            }
        )

    return pd.DataFrame(rows)


def compute_classical_pvalue_continuous(
    x_mean: float,
    x_var: float,
    x_n: int,
    y_mean: float,
    y_var: float,
    y_n: int,
) -> float:
    """Welch two-sample t-test p-value (two-sided) for continuous metrics."""
    if x_n < 2 or y_n < 2:
        return 1.0
    _, p = stats.ttest_ind_from_stats(
        mean1=y_mean,
        std1=np.sqrt(max(y_var, 1e-12)),
        nobs1=y_n,
        mean2=x_mean,
        std2=np.sqrt(max(x_var, 1e-12)),
        nobs2=x_n,
        equal_var=False,
    )
    return float(p)


def get_verdict(lambda_n: float, alpha: float) -> str:
    """
    Returns a PM-readable verdict string.

    "Stop — Significant":  evidence strong enough to call a winner
    "Stop — Futile":       lambda has been very low for long (not implemented here,
                           caller can use context)
    "Continue":            keep collecting data
    """
    threshold = 1.0 / alpha
    if lambda_n >= threshold:
        return "Stop — Significant"
    return "Continue"


# ---------------------------------------------------------------------------
# Inline unit tests
# ---------------------------------------------------------------------------


def _run_tests():
    # --- msprt_statistic ---
    # Equal rates → sqrt(SE²/(SE²+τ²)) < 1, exp term = 1 → Λ < 1
    lam_null = msprt_statistic(50, 1000, 50, 1000, tau=0.02)
    assert lam_null < 1.0, f"Expected Λ<1 for null (no evidence for H1), got {lam_null}"

    # Large true effect with 1000 obs/group → Λ should be enormous (well above threshold)
    lam_effect = msprt_statistic(100, 1000, 200, 1000, tau=0.1)
    assert lam_effect > 1e6, f"Expected very high lambda for strong effect, got {lam_effect}"

    # Edge: zero observations
    assert msprt_statistic(0, 0, 0, 0, tau=0.02) == 1.0

    # --- simulate_experiment ---
    df = simulate_experiment(baseline_rate=0.10, mde=0.02, n_days=30, daily_traffic=500)
    assert list(df.columns) == [
        "day",
        "control_conversions",
        "treatment_conversions",
        "n_control",
        "n_treatment",
    ]
    assert len(df) == 30
    assert df["n_control"].iloc[-1] == 30 * 500
    assert df["control_conversions"].is_monotonic_increasing
    assert df["treatment_conversions"].is_monotonic_increasing

    # --- compute_classical_pvalue ---
    p_equal = compute_classical_pvalue(100, 1000, 100, 1000)
    assert p_equal > 0.5, f"Equal groups should have high p-value, got {p_equal}"

    p_diff = compute_classical_pvalue(50, 1000, 200, 1000)
    assert p_diff < 0.001, f"Large difference should have tiny p-value, got {p_diff}"

    # --- get_verdict ---
    assert get_verdict(25.0, alpha=0.05) == "Stop — Significant"  # 1/0.05=20
    assert get_verdict(10.0, alpha=0.05) == "Continue"

    print("All msprt.py tests passed.")


if __name__ == "__main__":
    _run_tests()
