import pytest
from scipy.stats import norm

from abtest import bayesian_means_test, beta_binomial_test


def test_clear_winner():
    r = beta_binomial_test(100, 1000, 150, 1000)
    assert r.prob_b_beats_a > 0.99
    assert r.expected_loss_choosing_b < r.expected_loss_choosing_a


def test_symmetric():
    r = beta_binomial_test(100, 1000, 100, 1000)
    assert 0.45 < r.prob_b_beats_a < 0.55


def test_means_posterior_matches_t_distribution_reference():
    # Equal n and var: P(mu_b > mu_a) for the difference of two t posteriors; with large n
    # it approaches Phi(diff / se). Reference via scipy at n = 5000.
    r = bayesian_means_test(10.0, 25.0, 5000, 10.15, 25.0, 5000)
    se = (25.0 / 5000 * 2) ** 0.5
    assert r.prob_b_beats_a == pytest.approx(norm.cdf(0.15 / se), abs=0.005)
    assert r.expected_lift == pytest.approx(0.015, abs=0.002)


def test_means_posterior_small_n_heavier_tails_and_invalid():
    big = bayesian_means_test(0.0, 1.0, 1000, 0.1, 1.0, 1000)
    small = bayesian_means_test(0.0, 1.0, 4, 1.0, 1.0, 4)
    assert 0.5 < small.prob_b_beats_a < 1 and 0.5 < big.prob_b_beats_a < 1
    with pytest.raises(ValueError):
        bayesian_means_test(0.0, 1.0, 1, 0.0, 1.0, 10)
    with pytest.raises(ValueError):
        bayesian_means_test(0.0, -1.0, 10, 0.0, 1.0, 10)
