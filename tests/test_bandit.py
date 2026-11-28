import numpy as np
import pytest

from abtest import beta_binomial_test, prob_best, simulate_thompson


def test_two_arm_prob_best_matches_beta_binomial():
    pb = prob_best([100, 130], [1000, 1000], draws=200_000)
    ref = beta_binomial_test(100, 1000, 130, 1000).prob_b_beats_a
    assert pb[1] == pytest.approx(ref, abs=0.005)
    assert pb.sum() == pytest.approx(1.0)


def test_identical_arms_split_evenly():
    pb = prob_best([50, 50, 50], [500, 500, 500])
    assert pb == pytest.approx([1 / 3] * 3, abs=0.01)


def test_thompson_beats_fixed_split_on_regret():
    sim = simulate_thompson([0.05, 0.06, 0.08], n_users=20000, batch_size=200, seed=4)
    assert sim.trials.sum() == 20000
    assert sim.regret < 0.5 * sim.regret_fixed_split
    assert sim.share_best_arm > 0.6
    again = simulate_thompson([0.05, 0.06, 0.08], n_users=20000, batch_size=200, seed=4)
    assert np.array_equal(sim.trials, again.trials)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        prob_best([1], [10])
    with pytest.raises(ValueError):
        prob_best([11, 1], [10, 10])
    with pytest.raises(ValueError):
        simulate_thompson([0.1, 1.2], 100)
    with pytest.raises(ValueError):
        simulate_thompson([0.1, 0.2], 0)
