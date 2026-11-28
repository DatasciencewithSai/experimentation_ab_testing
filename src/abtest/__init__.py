"""abtest: design and analyze A/B tests."""

from abtest.bandit import prob_best, simulate_thompson
from abtest.bayesian import bayesian_means_test, beta_binomial_test
from abtest.diagnostics import aa_test_simulation, srm_test
from abtest.frequentist import two_proportion_ztest, welch_ttest
from abtest.quantile import quantile_effect
from abtest.ratio import delta_method_ratio, ratio_metric_test, relative_lift
from abtest.sample_size import (
    ExperimentPlan,
    design_effect,
    mde_means,
    mde_proportions,
    plan_means,
    plan_proportions,
    power_means,
    power_proportions,
    sample_size_means,
    sample_size_noninferiority,
    sample_size_proportions,
)
from abtest.scorecard import Metric, adjust_p_values, scorecard
from abtest.sequential import group_sequential_design, msprt_means, msprt_proportions
from abtest.variance_reduction import cuped

__all__ = [
    "ExperimentPlan",
    "Metric",
    "aa_test_simulation",
    "adjust_p_values",
    "bayesian_means_test",
    "beta_binomial_test",
    "cuped",
    "delta_method_ratio",
    "design_effect",
    "group_sequential_design",
    "mde_means",
    "mde_proportions",
    "msprt_means",
    "msprt_proportions",
    "plan_means",
    "plan_proportions",
    "power_means",
    "power_proportions",
    "prob_best",
    "quantile_effect",
    "ratio_metric_test",
    "relative_lift",
    "sample_size_means",
    "sample_size_noninferiority",
    "sample_size_proportions",
    "scorecard",
    "simulate_thompson",
    "srm_test",
    "two_proportion_ztest",
    "welch_ttest",
]

__version__ = "0.1.0"
