import math

import numpy as np
import pytest

from abtest import quantile_effect


def test_median_se_matches_asymptotic_formula():
    # Var(sample median) of N(0, s^2) ~ pi * s^2 / (2n); difference of two arms doubles it
    rng = np.random.default_rng(1)
    n, s = 2000, 3.0
    r = quantile_effect(rng.normal(0, s, n), rng.normal(0, s, n), q=0.5, seed=1)
    assert r.se == pytest.approx(math.sqrt(2 * math.pi * s**2 / (2 * n)), rel=0.1)


def test_detects_tail_shift_that_mean_test_would_dilute():
    rng = np.random.default_rng(2)
    a = rng.lognormal(0, 0.5, 5000)
    b = np.where(rng.random(5000) < 0.1, a + 2, rng.lognormal(0, 0.5, 5000))
    r = quantile_effect(a, b, q=0.95, seed=2)
    assert r.effect > 0 and r.p_value < 0.01
    assert r.ci_low > 0
    assert r.quantile_b - r.quantile_a == pytest.approx(r.effect)


def test_null_coverage():
    rng = np.random.default_rng(3)
    covered = 0
    for i in range(200):
        r = quantile_effect(
            rng.exponential(1, 400), rng.exponential(1, 400), 0.9, n_boot=500, seed=i
        )
        covered += r.ci_low <= 0 <= r.ci_high
    assert covered / 200 == pytest.approx(0.95, abs=0.04)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        quantile_effect([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        quantile_effect([1.0, 2.0], [1.0, 2.0], q=1.0)
    with pytest.raises(ValueError):
        quantile_effect([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError):
        quantile_effect([1.0, 2.0], [1.0, 2.0], n_boot=10)
