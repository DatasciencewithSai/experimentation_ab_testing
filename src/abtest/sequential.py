"""Sequential testing: check results before the end without inflating false positives.

Two families:

* mSPRT (`msprt_proportions`, `msprt_means`): always-valid p-values you can check
  after every batch. Reference: Johari, Pekelis & Walsh (2017), "Always Valid Inference".
* Group sequential (`group_sequential_design`): a few pre-planned looks with
  Lan-DeMets alpha-spending boundaries (O'Brien-Fleming or Pocock type). Fewer looks,
  but more power per user than mSPRT. Reference: Jennison & Turnbull (2000),
  "Group Sequential Methods with Applications to Clinical Trials", ch. 7 and 19.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class SequentialResult:
    likelihood_ratio: float
    always_valid_p: float
    reject: bool


def msprt_proportions(
    conversions_a: int,
    n_a: int,
    conversions_b: int,
    n_b: int,
    alpha: float = 0.05,
    tau: float = 0.01,
    previous_p: float = 1.0,
) -> SequentialResult:
    """mSPRT for difference in proportions with a normal mixing prior N(0, tau^2).

    Pass the always-valid p-value from the previous look as `previous_p`
    so the returned p-value is the running minimum, as the method requires.
    """
    if n_a <= 0 or n_b <= 0:
        raise ValueError("sample sizes must be positive")
    if not 0 <= conversions_a <= n_a or not 0 <= conversions_b <= n_b:
        raise ValueError("conversions must be between 0 and n")
    p_a, p_b = conversions_a / n_a, conversions_b / n_b
    var = p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b
    return _msprt(p_b - p_a, var, alpha, tau, previous_p)


def msprt_means(
    mean_a: float,
    var_a: float,
    n_a: int,
    mean_b: float,
    var_b: float,
    n_b: int,
    alpha: float = 0.05,
    tau: float = 1.0,
    previous_p: float = 1.0,
) -> SequentialResult:
    """mSPRT for a difference in means (revenue, time spent) from running summaries.

    var_a, var_b: sample variances; tau: prior spread of the effect, in metric units
    (a common choice is the MDE). Pass the previous look's p-value as `previous_p`.
    """
    if n_a < 2 or n_b < 2:
        raise ValueError("need at least 2 observations per arm")
    if var_a < 0 or var_b < 0:
        raise ValueError("variances must be >= 0")
    return _msprt(mean_b - mean_a, var_a / n_a + var_b / n_b, alpha, tau, previous_p)


def _msprt(diff: float, var: float, alpha: float, tau: float, previous_p: float):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if tau <= 0:
        raise ValueError("tau must be > 0")
    if not 0 < previous_p <= 1:
        raise ValueError("previous_p must be in (0, 1]")
    if var == 0:
        return SequentialResult(1.0, previous_p, previous_p <= alpha)
    t2 = tau**2
    log_lr = 0.5 * math.log(var / (var + t2)) + diff**2 * t2 / (2 * var * (var + t2))
    lr = math.exp(min(log_lr, 700.0))
    p = min(previous_p, math.exp(-log_lr) if log_lr < 700 else 0.0)
    return SequentialResult(lr, p, p <= alpha)


# ------------------------------------------------------------------ group sequential


@dataclass(frozen=True)
class GroupSequentialDesign:
    info_fractions: tuple[float, ...]  # share of the max sample at each look
    z_bounds: tuple[float, ...]  # reject at look k if |z| (or z, one-sided) >= bound
    nominal_alpha: tuple[float, ...]  # same bounds as p-value thresholds per look
    cumulative_alpha: tuple[float, ...]  # alpha spent by each look
    inflation_factor: float  # max sample / fixed-horizon sample for the same power
    expected_sample_h1: float  # expected sample under H1, as a share of fixed-horizon n


def _spending(t: np.ndarray, alpha: float, kind: str, two_sided: bool) -> np.ndarray:
    if kind == "obf":
        # one-sided level a: 2 - 2 * Phi(z_{1 - a/2} / sqrt(t)); two-sided splits alpha per side
        a, sides = (alpha / 2, 2) if two_sided else (alpha, 1)
        return sides * 2 * norm.sf(norm.ppf(1 - a / 2) / np.sqrt(t))
    if kind == "pocock":
        return alpha * np.log(1 + (math.e - 1) * t)
    raise ValueError("spending must be 'obf' or 'pocock'")


class _Recursion:
    """Armitage-McPherson-Rowe numerical integration on the score scale
    S_k = Z_k * sqrt(t_k) (Brownian motion with drift `theta`)."""

    def __init__(self, t: np.ndarray, theta: float, two_sided: bool, grid: int = 801):
        self.t, self.theta, self.two_sided, self.grid = t, theta, two_sided, grid
        self.nodes = None  # grid of S values in the continuation region of the last look
        self.dens = None  # sub-density of S at those nodes (trapezoid weights folded in)

    def _lower(self, k: int, b: float) -> float:
        return -b if self.two_sided else self.theta * self.t[k] - 10 * math.sqrt(self.t[k])

    def cross_prob(self, k: int, c: float) -> float:
        """P(continue to look k, then cross at look k) for z-bound c."""
        tk, b = self.t[k], c * math.sqrt(self.t[k])
        if k == 0:
            m, sd = self.theta * tk, math.sqrt(tk)
            up = norm.sf((b - m) / sd)
            return float(up + (norm.cdf((-b - m) / sd) if self.two_sided else 0.0))
        dt = tk - self.t[k - 1]
        m, sd = self.nodes + self.theta * dt, math.sqrt(dt)
        up = norm.sf((b - m) / sd)
        if self.two_sided:
            up = up + norm.cdf((-b - m) / sd)
        return float(self.dens @ up)

    def advance(self, k: int, c: float) -> None:
        """Store the density of S_k on its continuation region (-b, b)."""
        tk, b = self.t[k], c * math.sqrt(self.t[k])
        x = np.linspace(self._lower(k, b), b, self.grid)
        w = np.full(self.grid, x[1] - x[0])
        w[0] = w[-1] = w[0] / 2
        if k == 0:
            f = norm.pdf(x, self.theta * tk, math.sqrt(tk))
        else:
            dt = tk - self.t[k - 1]
            sd = math.sqrt(dt)
            kern = norm.pdf((x[:, None] - self.nodes[None, :] - self.theta * dt) / sd) / sd
            f = kern @ self.dens
        self.nodes, self.dens = x, f * w


def _power(t: np.ndarray, bounds: Sequence[float], theta: float, two_sided: bool):
    rec = _Recursion(t, theta, two_sided)
    total, expected = 0.0, 0.0
    for k, c in enumerate(bounds):
        p = rec.cross_prob(k, c)
        total += p
        expected += p * t[k]
        if k < len(bounds) - 1:
            rec.advance(k, c)
    expected += (1 - total) * t[-1]
    return total, expected


def group_sequential_design(
    looks: int | Sequence[float] = 5,
    alpha: float = 0.05,
    power: float = 0.8,
    spending: str = "obf",
    two_sided: bool = True,
) -> GroupSequentialDesign:
    """Efficacy boundaries for a group sequential test with Lan-DeMets alpha spending.

    looks: number of equally spaced looks, or the information fractions of each
        look (increasing, last = 1), e.g. [0.25, 0.5, 1.0].
    spending: "obf" (O'Brien-Fleming type: very strict early, close to the fixed
        test at the end) or "pocock" (similar bound at every look, easier to stop
        early, larger max sample).

    Stop and reject H0 at the first look where the z-statistic of the usual
    fixed-horizon test crosses `z_bounds[k]`. Plan the maximum sample as
    `inflation_factor` times the fixed-horizon n (e.g. from `plan_proportions`).
    """
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be in (0, 1)")
    if isinstance(looks, int):
        if looks < 1:
            raise ValueError("looks must be >= 1")
        t = np.arange(1, looks + 1) / looks
    else:
        t = np.asarray(looks, dtype=float)
        if t.ndim != 1 or len(t) == 0 or np.any(np.diff(t) <= 0) or t[0] <= 0:
            raise ValueError("info fractions must be positive and strictly increasing")
        if not math.isclose(t[-1], 1.0):
            raise ValueError("last info fraction must be 1")
        t[-1] = 1.0
    cum = _spending(t, alpha, spending, two_sided)
    cum[-1] = alpha
    spend = np.diff(np.concatenate([[0.0], cum]))

    rec, bounds = _Recursion(t, 0.0, two_sided), []
    for k in range(len(t)):
        target = spend[k]
        if target < 1e-15:  # practically nothing to spend: no early stop at this look
            c = 40.0
        else:
            c = brentq(lambda c, k=k, target=target: rec.cross_prob(k, c) - target, 0.0, 40.0)
        bounds.append(float(c))
        if k < len(t) - 1:
            rec.advance(k, c)

    z_a = norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)
    theta_fixed = z_a + norm.ppf(power)
    theta = brentq(
        lambda th: _power(t, bounds, th, two_sided)[0] - power, 0.5 * theta_fixed, 3 * theta_fixed
    )
    inflation = (theta / theta_fixed) ** 2
    _, expected = _power(t, bounds, theta, two_sided)
    nominal = [(2 if two_sided else 1) * float(norm.sf(c)) for c in bounds]
    return GroupSequentialDesign(
        info_fractions=tuple(float(x) for x in t),
        z_bounds=tuple(bounds),
        nominal_alpha=tuple(nominal),
        cumulative_alpha=tuple(float(x) for x in cum),
        inflation_factor=float(inflation),
        expected_sample_h1=float(expected * inflation),
    )
