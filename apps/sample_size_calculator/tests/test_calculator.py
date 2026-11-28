"""Tests for the sample size app's calculator module (run from this folder: pytest -q)."""

import math
import sys
from pathlib import Path

import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calculator import (  # noqa: E402
    CalculatorInputs,
    build_effect_comparison,
    build_power_curve,
    calculate_sample_size,
    cohens_h,
    validate_inputs,
)

BASE = CalculatorInputs(
    baseline_rate=0.10, expected_rate=0.12, alpha=0.05, power=0.8, daily_visitors=1000
)


def test_sample_size_known_value():
    # Pooled-variance formula, 10% -> 12%, two-sided alpha .05, 80% power
    za, zb = norm.ppf(0.975), norm.ppf(0.8)
    p1, p2 = 0.10, 0.12
    pbar = (p1 + p2) / 2
    n = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    expected = math.ceil(n**2 / (p2 - p1) ** 2)
    r = calculate_sample_size(BASE)
    assert r.sample_per_group == expected
    assert r.total_sample_size == 2 * expected
    assert r.estimated_days == math.ceil(2 * expected / 1000)
    assert r.relative_effect == pytest.approx(0.2)


def test_cohens_h():
    assert cohens_h(0.5, 0.5) == 0
    assert cohens_h(0.10, 0.12) == pytest.approx(0.0640, abs=1e-4)


def test_power_curve_crosses_target_at_sample_size():
    r = calculate_sample_size(BASE)
    sizes, powers = build_power_curve(BASE, r.sample_per_group)
    assert (powers[1:] >= powers[:-1]).all()
    assert (
        powers[sizes < r.sample_per_group].max() < 0.8 <= powers[sizes >= r.sample_per_group].min()
    )


def test_effect_comparison_shrinks_with_bigger_effects():
    rates, sizes, lifts = build_effect_comparison(0.10, 0.05, 0.8)
    assert len(rates) == len(sizes) == len(lifts)
    above = rates > 0.10
    assert (sizes[above][1:] <= sizes[above][:-1]).all()


def test_validation():
    bad = CalculatorInputs(1.5, 0.1, 0.05, 0.8, 0)
    errors = validate_inputs(bad)
    assert len(errors) >= 2
    assert validate_inputs(BASE) == []
