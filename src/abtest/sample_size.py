"""Sample size, power and MDE calculations for A/B tests.

The `sample_size_*` functions give the per-arm n for a plain 50/50 two-arm test.
`plan_proportions` / `plan_means` add the knobs real experiments need: unequal
splits, several variants against one control (Bonferroni), CUPED variance
reduction, cluster randomization (design effect) and a duration estimate.
`power_*` and `mde_*` answer the reverse questions for a fixed sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq
from scipy.stats import norm


def _z(alpha: float, power: float, two_sided: bool) -> tuple[float, float]:
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be in (0, 1)")
    z_alpha = norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)
    return z_alpha, norm.ppf(power)


def sample_size_proportions(
    baseline: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
    relative: bool = False,
    two_sided: bool = True,
) -> int:
    """Per-arm sample size to detect a change in a conversion rate.

    baseline: control conversion rate, e.g. 0.10.
    mde: minimum detectable effect; absolute (0.01 = +1pp) unless relative=True.
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be in (0, 1)")
    p2 = baseline * (1 + mde) if relative else baseline + mde
    if not 0 < p2 < 1 or p2 == baseline:
        raise ValueError("baseline + mde must be in (0, 1) and differ from baseline")
    z_a, z_b = _z(alpha, power, two_sided)
    p_bar = (baseline + p2) / 2
    num = (
        z_a * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_b * math.sqrt(baseline * (1 - baseline) + p2 * (1 - p2))
    ) ** 2
    return math.ceil(num / (p2 - baseline) ** 2)


def sample_size_means(
    std: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """Per-arm sample size to detect an absolute difference `mde` in means."""
    if std <= 0 or mde == 0:
        raise ValueError("std must be > 0 and mde non-zero")
    z_a, z_b = _z(alpha, power, two_sided)
    return math.ceil(2 * (z_a + z_b) ** 2 * std**2 / mde**2)


def sample_size_noninferiority(
    baseline: float,
    margin: float,
    alpha: float = 0.05,
    power: float = 0.8,
    true_effect: float = 0.0,
) -> int:
    """Per-arm sample size for a non-inferiority ("do no harm") test on a conversion rate.

    Tests H0: B - A <= -margin against H1: B - A > -margin, one-sided at `alpha`.
    baseline: control conversion rate, e.g. 0.10.
    margin: largest tolerated drop, absolute and positive (0.005 = -0.5pp).
    true_effect: the B - A difference assumed when computing power (0 = "truly neutral").
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be in (0, 1)")
    if margin <= 0:
        raise ValueError("margin must be > 0 (the tolerated drop, as a positive number)")
    if true_effect <= -margin:
        raise ValueError("true_effect must be greater than -margin")
    p2 = baseline + true_effect
    if not 0 < p2 < 1:
        raise ValueError("baseline + true_effect must be in (0, 1)")
    z_a, z_b = _z(alpha, power, two_sided=False)
    var = baseline * (1 - baseline) + p2 * (1 - p2)
    return math.ceil((z_a + z_b) ** 2 * var / (true_effect + margin) ** 2)


# --------------------------------------------------------------------------- planning


@dataclass(frozen=True)
class ExperimentPlan:
    n_control: int
    n_per_variant: int  # each treatment arm
    n_variants: int
    total: int
    alpha_per_comparison: float  # Bonferroni-adjusted when n_variants > 1
    inflation: float  # (1 - variance_reduction) * design_effect, applied to the plain n
    days: int | None  # ceil(total / daily_traffic), None without daily_traffic


def design_effect(cluster_size: float, icc: float) -> float:
    """Variance inflation when whole clusters (e.g. users with several sessions,
    stores, cities) are randomized but the metric is analyzed per unit:
    1 + (m - 1) * ICC (Kish).

    cluster_size: average units per cluster (m >= 1).
    icc: intra-cluster correlation in [0, 1].
    """
    if cluster_size < 1:
        raise ValueError("cluster_size must be >= 1")
    if not 0 <= icc <= 1:
        raise ValueError("icc must be in [0, 1]")
    return 1 + (cluster_size - 1) * icc


def _check_design(ratio: float, n_variants: int, variance_reduction: float, deff: float) -> float:
    if ratio <= 0:
        raise ValueError("ratio (n_variant / n_control) must be > 0")
    if not isinstance(n_variants, int) or n_variants < 1:
        raise ValueError("n_variants must be a positive integer")
    if not 0 <= variance_reduction < 1:
        raise ValueError("variance_reduction (CUPED R^2) must be in [0, 1)")
    if deff < 1:
        raise ValueError("design_effect must be >= 1")
    return (1 - variance_reduction) * deff


def _treatment_rate(baseline: float, mde: float, relative: bool) -> float:
    if not 0 < baseline < 1:
        raise ValueError("baseline must be in (0, 1)")
    p2 = baseline * (1 + mde) if relative else baseline + mde
    if not 0 < p2 < 1 or p2 == baseline:
        raise ValueError("baseline + mde must be in (0, 1) and differ from baseline")
    return p2


def _n_control_proportions(p1: float, p2: float, z_a: float, z_b: float, k: float) -> float:
    # Fleiss et al. unequal-allocation formula; n_variant = k * n_control.
    p_bar = (p1 + k * p2) / (1 + k)
    num = (
        z_a * math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / k))
        + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / k)
    ) ** 2
    return num / (p2 - p1) ** 2


def _plan(raw_nc: float, k: float, n_variants: int, alpha: float, infl: float, daily_traffic):
    n_c = math.ceil(raw_nc * infl - 1e-9)
    n_v = math.ceil(k * raw_nc * infl - 1e-9)
    total = n_c + n_variants * n_v
    days = None
    if daily_traffic is not None:
        if daily_traffic <= 0:
            raise ValueError("daily_traffic must be > 0")
        days = math.ceil(total / daily_traffic)
    return ExperimentPlan(n_c, n_v, n_variants, total, alpha / n_variants, infl, days)


def plan_proportions(
    baseline: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
    relative: bool = False,
    two_sided: bool = True,
    ratio: float = 1.0,
    n_variants: int = 1,
    variance_reduction: float = 0.0,
    design_effect: float = 1.0,
    daily_traffic: float | None = None,
) -> ExperimentPlan:
    """Full sample-size plan for a conversion-rate test.

    ratio: n_variant / n_control (0.25 for an 80/20 split; 1 for 50/50).
    n_variants: treatment arms each compared with control; alpha is split
        Bonferroni-style so the family-wise error rate stays at `alpha`.
    variance_reduction: CUPED R^2 (share of metric variance explained by the
        pre-period covariate); n shrinks by (1 - R^2).
    design_effect: from `design_effect()` when clusters are randomized.
    daily_traffic: eligible units per day across all arms, for `days`.

    With the defaults this equals `sample_size_proportions` exactly.
    """
    infl = _check_design(ratio, n_variants, variance_reduction, design_effect)
    p2 = _treatment_rate(baseline, mde, relative)
    z_a, z_b = _z(alpha / n_variants, power, two_sided)
    raw = _n_control_proportions(baseline, p2, z_a, z_b, ratio)
    return _plan(raw, ratio, n_variants, alpha, infl, daily_traffic)


def plan_means(
    std: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    ratio: float = 1.0,
    n_variants: int = 1,
    variance_reduction: float = 0.0,
    design_effect: float = 1.0,
    daily_traffic: float | None = None,
) -> ExperimentPlan:
    """Full sample-size plan for a difference in means (same knobs as `plan_proportions`).

    With the defaults this equals `sample_size_means` exactly.
    """
    infl = _check_design(ratio, n_variants, variance_reduction, design_effect)
    if std <= 0 or mde == 0:
        raise ValueError("std must be > 0 and mde non-zero")
    z_a, z_b = _z(alpha / n_variants, power, two_sided)
    raw = (z_a + z_b) ** 2 * std**2 * (1 + 1 / ratio) / mde**2
    return _plan(raw, ratio, n_variants, alpha, infl, daily_traffic)


def _z_alpha(alpha: float, two_sided: bool) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    return norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)


def _effective_n(n_control: float, variance_reduction: float, deff: float) -> float:
    if n_control <= 0:
        raise ValueError("n_control must be > 0")
    return n_control / _check_design(1.0, 1, variance_reduction, deff)


def power_proportions(
    n_control: float,
    baseline: float,
    mde: float,
    alpha: float = 0.05,
    relative: bool = False,
    two_sided: bool = True,
    ratio: float = 1.0,
    variance_reduction: float = 0.0,
    design_effect: float = 1.0,
) -> float:
    """Power of a two-proportion z-test with `n_control` and `ratio * n_control` units.

    Inverse of `plan_proportions` (same normal approximation, opposite tail ignored).
    """
    _check_design(ratio, 1, variance_reduction, design_effect)
    p1, p2 = baseline, _treatment_rate(baseline, mde, relative)
    n = _effective_n(n_control, variance_reduction, design_effect)
    z_a = _z_alpha(alpha, two_sided)
    k = ratio
    p_bar = (p1 + k * p2) / (1 + k)
    z_b = (
        abs(p2 - p1) * math.sqrt(n) - z_a * math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / k))
    ) / math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / k)
    return float(norm.cdf(z_b))


def power_means(
    n_control: float,
    std: float,
    mde: float,
    alpha: float = 0.05,
    two_sided: bool = True,
    ratio: float = 1.0,
    variance_reduction: float = 0.0,
    design_effect: float = 1.0,
) -> float:
    """Power of a two-sample z/t-test on means (normal approximation)."""
    _check_design(ratio, 1, variance_reduction, design_effect)
    if std <= 0 or mde == 0:
        raise ValueError("std must be > 0 and mde non-zero")
    n = _effective_n(n_control, variance_reduction, design_effect)
    se = std * math.sqrt((1 + 1 / ratio) / n)
    return float(norm.cdf(abs(mde) / se - _z_alpha(alpha, two_sided)))


def mde_proportions(
    n_control: float,
    baseline: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    ratio: float = 1.0,
    variance_reduction: float = 0.0,
    design_effect: float = 1.0,
    direction: int = 1,
) -> float:
    """Smallest absolute lift (B - A) detectable with the given sample, in the
    direction `direction` (+1 for an increase, -1 for a decrease)."""
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    if not 0 < baseline < 1:
        raise ValueError("baseline must be in (0, 1)")
    hi = (1 - baseline if direction == 1 else baseline) * (1 - 1e-9)

    def gap(d):
        return (
            power_proportions(
                n_control,
                baseline,
                direction * d,
                alpha,
                two_sided=two_sided,
                ratio=ratio,
                variance_reduction=variance_reduction,
                design_effect=design_effect,
            )
            - power
        )

    lo = 1e-12
    if gap(hi) < 0:
        raise ValueError("sample too small: no effect within (0, 1) reaches that power")
    return direction * float(brentq(gap, lo, hi, xtol=1e-12))


def mde_means(
    n_control: float,
    std: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    ratio: float = 1.0,
    variance_reduction: float = 0.0,
    design_effect: float = 1.0,
) -> float:
    """Smallest absolute difference in means detectable with the given sample."""
    _check_design(ratio, 1, variance_reduction, design_effect)
    if std <= 0:
        raise ValueError("std must be > 0")
    n = _effective_n(n_control, variance_reduction, design_effect)
    z_a, z_b = _z(alpha, power, two_sided)
    return float((z_a + z_b) * std * math.sqrt((1 + 1 / ratio) / n))
