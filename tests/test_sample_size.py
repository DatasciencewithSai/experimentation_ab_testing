import numpy as np
import pytest
from scipy.stats import norm

from abtest import sample_size_means, sample_size_noninferiority, sample_size_proportions


def test_proportions_known_value():
    # 10% -> 12%, alpha .05 two-sided, 80% power: ~3841 per arm (standard formula)
    n = sample_size_proportions(0.10, 0.02)
    assert 3800 <= n <= 3900


def test_relative_mde_matches_absolute():
    assert sample_size_proportions(0.10, 0.2, relative=True) == sample_size_proportions(0.10, 0.02)


def test_means_known_value():
    # d = 0.5 -> ~63 per arm
    assert sample_size_means(std=1.0, mde=0.5) == 63


def test_invalid_inputs():
    with pytest.raises(ValueError):
        sample_size_proportions(1.2, 0.01)
    with pytest.raises(ValueError):
        sample_size_means(0, 1)


def test_noninferiority_known_value():
    # 10% baseline, -0.5pp margin, true effect 0, one-sided alpha .05, 80% power:
    # (1.6449 + 0.8416)^2 * 2 * 0.09 / 0.005^2 = 44514.4
    assert sample_size_noninferiority(0.10, 0.005) == 44515


def test_noninferiority_margin_scaling():
    # n scales with 1 / margin^2: halving the margin roughly quadruples n
    ratio = sample_size_noninferiority(0.10, 0.005) / sample_size_noninferiority(0.10, 0.01)
    assert ratio == pytest.approx(4, rel=1e-3)


def test_noninferiority_simulated_power_and_size():
    rng = np.random.default_rng(20261128)
    p, m, reps = 0.10, 0.005, 20000
    n = sample_size_noninferiority(p, m, true_effect=0.0025)
    z_crit = norm.ppf(0.95)

    def reject_rate(p_b):
        xa = rng.binomial(n, p, reps) / n
        xb = rng.binomial(n, p_b, reps) / n
        se = np.sqrt(xa * (1 - xa) / n + xb * (1 - xb) / n)
        return np.mean((xb - xa + m) / se > z_crit)

    assert reject_rate(p + 0.0025) == pytest.approx(0.80, abs=0.015)  # power
    assert reject_rate(p - m) == pytest.approx(0.05, abs=0.01)  # type I error at the margin


def test_noninferiority_invalid_inputs():
    with pytest.raises(ValueError):
        sample_size_noninferiority(0.10, 0)
    with pytest.raises(ValueError):
        sample_size_noninferiority(0.10, 0.01, true_effect=-0.01)
    with pytest.raises(ValueError):
        sample_size_noninferiority(1.0, 0.01)
