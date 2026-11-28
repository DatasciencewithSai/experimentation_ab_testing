import math

import numpy as np
import pytest
from scipy.stats import norm

from abtest import (
    design_effect,
    mde_means,
    mde_proportions,
    plan_means,
    plan_proportions,
    power_means,
    power_proportions,
    sample_size_means,
    sample_size_proportions,
)


@pytest.mark.parametrize("baseline", [0.02, 0.1, 0.35, 0.7])
@pytest.mark.parametrize("mde", [0.05, 0.1, -0.1, 0.3])
@pytest.mark.parametrize("two_sided", [True, False])
def test_plan_defaults_match_simple_formula(baseline, mde, two_sided):
    plan = plan_proportions(baseline, mde, relative=True, two_sided=two_sided)
    n = sample_size_proportions(baseline, mde, relative=True, two_sided=two_sided)
    assert plan.n_control == plan.n_per_variant == n
    assert plan.total == 2 * n


def test_plan_means_defaults_match():
    assert plan_means(std=3.0, mde=0.4).n_control == sample_size_means(std=3.0, mde=0.4)


def test_unequal_allocation_means_closed_form():
    # n_c = (1 + 1/k) / 2 * n_equal; total minimized at k = 1
    equal = plan_means(1.0, 0.1)
    plan = plan_means(1.0, 0.1, ratio=0.25)  # 80/20 split
    assert plan.n_control == pytest.approx(equal.n_control * (1 + 4) / 2, abs=1)
    assert plan.n_per_variant == pytest.approx(plan.n_control / 4, abs=1)
    assert plan.total > equal.total


def test_unequal_allocation_proportions_simulated_power():
    rng = np.random.default_rng(7)
    plan = plan_proportions(0.10, 0.015, ratio=0.25)
    n_a, n_b, reps = plan.n_control, plan.n_per_variant, 20000
    pa = rng.binomial(n_a, 0.10, reps) / n_a
    pb = rng.binomial(n_b, 0.115, reps) / n_b
    pool = (pa * n_a + pb * n_b) / (n_a + n_b)
    z = (pb - pa) / np.sqrt(pool * (1 - pool) * (1 / n_a + 1 / n_b))
    assert np.mean(np.abs(z) > norm.ppf(0.975)) == pytest.approx(0.80, abs=0.015)


def test_multiple_variants_use_bonferroni():
    plan = plan_proportions(0.1, 0.01, n_variants=3)
    single = sample_size_proportions(0.1, 0.01, alpha=0.05 / 3)
    assert plan.alpha_per_comparison == pytest.approx(0.05 / 3)
    assert plan.n_control == plan.n_per_variant == single
    assert plan.total == 4 * single


def test_variance_reduction_and_design_effect_scale_n():
    base = plan_means(2.0, 0.1)
    cuped = plan_means(2.0, 0.1, variance_reduction=0.5)
    clustered = plan_means(2.0, 0.1, design_effect=design_effect(11, 0.1))
    assert cuped.n_control == pytest.approx(base.n_control / 2, abs=1)
    assert clustered.n_control == pytest.approx(base.n_control * 2, abs=1)
    assert clustered.inflation == pytest.approx(2.0)


def test_design_effect_known_value():
    assert design_effect(1, 0.3) == 1
    assert design_effect(20, 0.05) == pytest.approx(1.95)


def test_days():
    plan = plan_proportions(0.1, 0.02, daily_traffic=1000)
    assert plan.days == math.ceil(plan.total / 1000)


@pytest.mark.parametrize("ratio", [1.0, 0.25, 3.0])
def test_power_inverts_plan(ratio):
    plan = plan_proportions(0.08, 0.01, power=0.9, ratio=ratio)
    assert power_proportions(plan.n_control, 0.08, 0.01, ratio=ratio) >= 0.9
    assert power_proportions(plan.n_control - 2, 0.08, 0.01, ratio=ratio) < 0.9
    m = plan_means(5.0, 0.3, power=0.9, ratio=ratio)
    assert power_means(m.n_control, 5.0, 0.3, ratio=ratio) >= 0.9
    assert power_means(m.n_control - 2, 5.0, 0.3, ratio=ratio) < 0.9


def test_mde_round_trip():
    d = mde_proportions(5000, 0.1)
    assert power_proportions(5000, 0.1, d) == pytest.approx(0.8, abs=1e-8)
    down = mde_proportions(5000, 0.1, direction=-1)
    assert down < 0 and power_proportions(5000, 0.1, down) == pytest.approx(0.8, abs=1e-8)
    # means: closed form (z_a + z_b) * sigma * sqrt(2 / n)
    expected = (norm.ppf(0.975) + norm.ppf(0.8)) * 2.0 * math.sqrt(2 / 400)
    assert mde_means(400, 2.0) == pytest.approx(expected)


def test_power_means_simulated():
    rng = np.random.default_rng(11)
    n, reps = 200, 20000
    a = rng.normal(0, 1, (reps, n)).mean(axis=1)
    b = rng.normal(0.25, 1, (reps, n)).mean(axis=1)
    sim = np.mean(np.abs(b - a) / math.sqrt(2 / n) > norm.ppf(0.975))
    assert power_means(n, 1.0, 0.25) == pytest.approx(sim, abs=0.015)


def test_planning_invalid_inputs():
    with pytest.raises(ValueError):
        plan_proportions(0.1, 0.01, ratio=0)
    with pytest.raises(ValueError):
        plan_proportions(0.1, 0.01, n_variants=0)
    with pytest.raises(ValueError):
        plan_proportions(0.1, 0.01, variance_reduction=1.0)
    with pytest.raises(ValueError):
        plan_means(1.0, 0.1, design_effect=0.5)
    with pytest.raises(ValueError):
        plan_means(1.0, 0.1, daily_traffic=0)
    with pytest.raises(ValueError):
        design_effect(0.5, 0.1)
    with pytest.raises(ValueError):
        design_effect(10, 1.5)
    with pytest.raises(ValueError):
        power_proportions(0, 0.1, 0.01)
    with pytest.raises(ValueError):
        mde_proportions(100, 0.1, direction=0)
    with pytest.raises(ValueError):
        mde_proportions(1, 0.5, power=0.999999)
    with pytest.raises(ValueError):
        mde_means(100, 0)
