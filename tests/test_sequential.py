import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from abtest import group_sequential_design, msprt_means, msprt_proportions


def test_detects_large_effect():
    r = msprt_proportions(1000, 10000, 1300, 10000)
    assert r.reject


def test_p_value_monotone():
    r1 = msprt_proportions(100, 1000, 130, 1000)
    r2 = msprt_proportions(200, 2000, 205, 2000, previous_p=r1.always_valid_p)
    assert r2.always_valid_p <= r1.always_valid_p


def test_controls_false_positives_under_peeking():
    rng = np.random.default_rng(42)
    sims, rejections = 300, 0
    for _ in range(sims):
        a = rng.random(5000) < 0.1
        b = rng.random(5000) < 0.1
        p = 1.0
        for n in range(250, 5001, 250):
            r = msprt_proportions(int(a[:n].sum()), n, int(b[:n].sum()), n, previous_p=p)
            p = r.always_valid_p
            if r.reject:
                rejections += 1
                break
    assert rejections / sims <= 0.08


# ---------------------------------------------------------------- mSPRT for means


def test_msprt_means_matches_closed_form():
    var = 4.0 / 500 + 4.0 / 500
    diff, tau = 0.5, 0.3
    lr = math.sqrt(var / (var + tau**2)) * math.exp(diff**2 * tau**2 / (2 * var * (var + tau**2)))
    r = msprt_means(10.0, 4.0, 500, 10.5, 4.0, 500, tau=tau)
    assert r.likelihood_ratio == pytest.approx(lr)
    assert r.always_valid_p == pytest.approx(min(1, 1 / lr))


def test_msprt_means_controls_false_positives_under_peeking():
    rng = np.random.default_rng(3)
    sims, rejections = 300, 0
    for _ in range(sims):
        a, b = rng.exponential(10, 4000), rng.exponential(10, 4000)
        p = 1.0
        for n in range(200, 4001, 200):
            r = msprt_means(
                a[:n].mean(),
                a[:n].var(ddof=1),
                n,
                b[:n].mean(),
                b[:n].var(ddof=1),
                n,
                tau=1.0,
                previous_p=p,
            )
            p = r.always_valid_p
            if r.reject:
                rejections += 1
                break
    assert rejections / sims <= 0.08


def test_msprt_invalid_inputs():
    with pytest.raises(ValueError):
        msprt_means(0, 1, 1, 0, 1, 10)
    with pytest.raises(ValueError):
        msprt_means(0, -1, 10, 0, 1, 10)
    with pytest.raises(ValueError):
        msprt_proportions(10, 100, 10, 100, tau=0)
    with pytest.raises(ValueError):
        msprt_proportions(200, 100, 10, 100)


# ---------------------------------------------------------------- group sequential


def test_obf_and_pocock_match_published_bounds():
    # Lan-DeMets spending, 5 equally spaced looks, two-sided alpha 0.05
    # (DeMets & Lan 1994; same values as R ldbounds / gsDesign)
    obf = group_sequential_design(5, spending="obf")
    assert obf.z_bounds == pytest.approx([4.8769, 3.3569, 2.6803, 2.2898, 2.0310], abs=2e-3)
    poc = group_sequential_design(5, spending="pocock")
    assert poc.z_bounds == pytest.approx([2.4380, 2.4268, 2.4101, 2.3966, 2.3859], abs=2e-3)
    assert obf.cumulative_alpha[-1] == pytest.approx(0.05)
    assert poc.inflation_factor > obf.inflation_factor > 1


def test_single_look_is_fixed_test():
    d = group_sequential_design(1)
    assert d.z_bounds[0] == pytest.approx(1.95996, abs=1e-4)
    assert d.inflation_factor == pytest.approx(1.0, abs=1e-4)


def test_bounds_against_scipy_multivariate_normal():
    t = np.array([0.3, 0.6, 1.0])
    d = group_sequential_design(list(t), spending="pocock")
    c = np.array(d.z_bounds)
    corr = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
    no_reject = multivariate_normal(np.zeros(3), corr).cdf(c, lower_limit=-c)
    assert 1 - no_reject == pytest.approx(0.05, abs=1e-3)


def test_simulated_size_and_power():
    rng = np.random.default_rng(2026)
    d = group_sequential_design(4, power=0.8, spending="obf")
    t = np.array(d.info_fractions)
    theta = (1.959964 + 0.841621) * math.sqrt(d.inflation_factor)  # drift at max sample
    reps = 40000
    inc = rng.normal(size=(reps, 4)) * np.sqrt(np.diff(np.concatenate([[0], t])))
    w = np.cumsum(inc, axis=1)
    z0 = w / np.sqrt(t)
    z1 = (w + theta * t) / np.sqrt(t)
    bounds = np.array(d.z_bounds)
    assert np.mean((np.abs(z0) >= bounds).any(axis=1)) == pytest.approx(0.05, abs=0.005)
    assert np.mean((np.abs(z1) >= bounds).any(axis=1)) == pytest.approx(0.80, abs=0.01)


def test_one_sided_and_invalid():
    one = group_sequential_design(3, alpha=0.025, two_sided=False)
    two = group_sequential_design(3, alpha=0.05)
    assert one.z_bounds == pytest.approx(two.z_bounds, abs=1e-3)
    with pytest.raises(ValueError):
        group_sequential_design(0)
    with pytest.raises(ValueError):
        group_sequential_design([0.5, 0.4, 1.0])
    with pytest.raises(ValueError):
        group_sequential_design([0.5, 0.9])
    with pytest.raises(ValueError):
        group_sequential_design(3, spending="haybittle")
