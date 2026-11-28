# experimentation_ab_testing

A Python toolkit for designing and analyzing A/B tests.

| Module | What it does |
|---|---|
| `abtest.sample_size` | Sample size, power and MDE for proportions and means; full plans with unequal splits, multiple variants, CUPED and cluster design effect |
| `abtest.frequentist` | Two-proportion z-test and Welch's t-test with confidence intervals |
| `abtest.bayesian` | Beta-Binomial posterior: P(B > A), expected lift, expected loss |
| `abtest.sequential` | mSPRT (proportions and means) with always-valid p-values; group sequential designs with O'Brien-Fleming / Pocock alpha spending |
| `abtest.quantile` | Bootstrap quantile treatment effects (median, p95 latency, heavy-tailed revenue) |
| `abtest.bandit` | Thompson sampling: probability each arm is best, and a bandit-vs-A/B regret simulation |
| `abtest.diagnostics` | Sample ratio mismatch (SRM) check; A/A simulator that replays random splits to validate an analysis |
| `abtest.variance_reduction` | CUPED: adjust with pre-experiment data for tighter CIs, same effect |
| `abtest.scorecard` | OEC + guardrails + secondary metrics in one report with a ship decision; multiple-testing correction |
| `abtest.ratio` | Delta-method variance and z-test for ratio metrics (CTR, revenue per session) |

## Sample size calculator (web)

**[datasciencewithsai.github.io/experimentation_ab_testing](https://datasciencewithsai.github.io/experimentation_ab_testing/)**:
a free, static calculator for conversion rates or averages with unequal splits, multiple variants,
CUPED, cluster randomization and group sequential (peeking) plans, plus "what can I detect by day N"
and power-by-day charts. Every input is in the URL, so a plan can be shared as a link.

It lives in [`site/`](site/) (plain HTML/JS, no build step) and is deployed by
[`.github/workflows/pages.yml`](.github/workflows/pages.yml) on every push to `main` that touches `site/`.
`tests/test_site_parity.py` runs `site/calc.js` in Node and checks it against the Python functions.
To run it locally, open `site/index.html` in a browser.

## Apps

| App | Run it |
|---|---|
| [Sequential test monitor](apps/sequential_monitor/) — mSPRT + Bayesian, peek-safe | `cd apps/sequential_monitor && pip install -r requirements.txt && python app.py` |
| [Sample size calculator](apps/sample_size_calculator/) — power curve and test duration | `cd apps/sample_size_calculator && pip install -r requirements.txt && python app.py` |

Both were copied from their original repos and still use their own math for now;
see [docs/REPO_PLAN.md](docs/REPO_PLAN.md) for the plan to move them onto the library.

## Install

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from abtest import (
    sample_size_proportions,
    two_proportion_ztest,
    beta_binomial_test,
    msprt_proportions,
    srm_test,
    ratio_metric_test,
    cuped,
    aa_test_simulation,
)

sample_size_proportions(baseline=0.10, mde=0.10, relative=True)  # per-arm n
two_proportion_ztest(100, 1000, 130, 1000)  # z, p, CI
beta_binomial_test(100, 1000, 130, 1000).prob_b_beats_a
msprt_proportions(100, 1000, 130, 1000).always_valid_p

srm_test([821_588, 815_482]).srm_detected  # True: p ≈ 1.8e-6, don't trust results
# per-user clicks and page views for control and treatment
ratio_metric_test(clicks_a, views_a, clicks_b, views_b).relative_effect
# in-experiment metric and the same metric from the pre-period, per user
cuped(y_a, pre_a, y_b, pre_b).variance_reduction
# does the analysis give ~5% false positives on historical data with no treatment?
aa_test_simulation(historical_metric).looks_valid
```

### Planning

```python
from abtest import design_effect, group_sequential_design, mde_proportions, plan_proportions

# 80/20 split, CUPED R^2 = 0.3, 5,000 users/day
plan = plan_proportions(
    0.10, 0.10, relative=True, ratio=0.25, variance_reduction=0.3, daily_traffic=5000
)
plan.n_control, plan.n_per_variant, plan.days

# three variants vs control (Bonferroni), randomized by store (40 users/store, ICC 0.02)
plan_proportions(0.10, 0.01, n_variants=3, design_effect=design_effect(40, 0.02))

mde_proportions(n_control=20_000, baseline=0.10)  # smallest absolute lift detectable

# peek 4 times: stop at look k if |z| >= z_bounds[k]; plan inflation_factor x the fixed n
gs = group_sequential_design(4, spending="obf")
gs.z_bounds, gs.inflation_factor
```

### Scorecard

```python
from abtest import Metric, scorecard

card = scorecard(
    [
        Metric.mean(
            "revenue_per_user", rev_a, rev_b, covariate_a=pre_a, covariate_b=pre_b, role="oec"
        ),  # CUPED
        Metric.mean(
            "page_load_s", load_a, load_b, role="guardrail", higher_is_better=False, margin=0.02
        ),  # at most 2% slower
        Metric.ratio("ctr", clicks_a, views_a, clicks_b, views_b),
        Metric.proportion("conversion", 500, 5000, 540, 5000),
    ],
    sample_counts=[n_a, n_b],  # SRM check
)
card.decision  # "ship" | "don't ship" | "inconclusive" | "invalid"
print(card.to_markdown())
```

## Development

```bash
pytest
ruff check . && ruff format --check .
```

CI runs both on every push and pull request (Python 3.10–3.13).
