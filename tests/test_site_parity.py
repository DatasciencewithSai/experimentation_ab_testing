"""The static calculator (site/calc.js) must give the same numbers as the library.

Runs calc.js in Node; skipped when Node is not installed (CI has it).
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from scipy.stats import norm

import abtest

CALC = Path(__file__).resolve().parents[1] / "site" / "calc.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def run_js(calls):
    """calls: list of [function_name, kwargs]; returns results (or {'error': msg})."""
    script = f"""
const c = require({json.dumps(str(CALC))});
const calls = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = calls.map(([fn, o]) => {{
  try {{ return c[fn](o); }} catch (e) {{ return {{ error: e.message }}; }}
}});
process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run(
        [NODE, "-e", script], input=json.dumps(calls), capture_output=True, text=True, check=True
    )
    return json.loads(res.stdout)


def test_normal_functions():
    xs = [-8, -3.2, -1.0, -0.1, 0.0, 0.5, 1.96, 4.0, 7.5]
    ps = [1e-10, 1e-4, 0.0125, 0.025, 0.3, 0.5, 0.8, 0.975, 0.9999]
    script = f"""
const c = require({json.dumps(str(CALC))});
const out = [{json.dumps(xs)}.map(c.normCdf), {json.dumps(ps)}.map(c.normPpf)];
process.stdout.write(JSON.stringify(out));
"""
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout
    cdf, ppf = json.loads(out)
    for x, v in zip(xs, cdf, strict=True):
        assert v == pytest.approx(norm.cdf(x), rel=1e-12, abs=1e-14)
    for p, v in zip(ps, ppf, strict=True):
        assert v == pytest.approx(norm.ppf(p), rel=1e-9)


PLAN_CASES = [
    dict(baseline=0.1, mde=0.02),
    dict(baseline=0.1, mde=0.1, relative=True),
    dict(baseline=0.03, mde=-0.15, relative=True, two_sided=False),
    dict(baseline=0.42, mde=0.01, alpha=0.01, power=0.9),
    dict(baseline=0.1, mde=0.01, ratio=0.25),
    dict(baseline=0.1, mde=0.01, ratio=3.0, n_variants=3),
    dict(baseline=0.2, mde=0.05, relative=True, variance_reduction=0.3, design_effect=1.4),
    dict(baseline=0.05, mde=0.005, daily_traffic=12345),
]


def to_js(kw):
    names = {
        "two_sided": "twoSided",
        "n_variants": "nVariants",
        "variance_reduction": "varianceReduction",
        "design_effect": "designEffect",
        "daily_traffic": "dailyTraffic",
        "n_control": "nControl",
    }
    return {names.get(k, k): v for k, v in kw.items()}


def test_plan_proportions_and_means():
    mean_cases = [dict(std=c["baseline"] * 30, mde=c["mde"] * 10, **_knobs(c)) for c in PLAN_CASES]
    calls = [["planProportions", to_js(c)] for c in PLAN_CASES]
    calls += [["planMeans", to_js(c)] for c in mean_cases]
    js = run_js(calls)
    py = [abtest.plan_proportions(**c) for c in PLAN_CASES]
    py += [abtest.plan_means(**c) for c in mean_cases]
    for p, j in zip(py, js, strict=True):
        assert (p.n_control, p.n_per_variant, p.total, p.days) == (
            j["nControl"],
            j["nPerVariant"],
            j["total"],
            j["days"],
        )
        assert j["alphaPerComparison"] == pytest.approx(p.alpha_per_comparison)


def _knobs(c):
    keep = ("alpha", "power", "two_sided", "ratio", "n_variants", "variance_reduction")
    return {k: v for k, v in c.items() if k in keep}


def test_power_and_mde():
    cases = [
        dict(n_control=4000, baseline=0.1, mde=0.02),
        dict(n_control=900, baseline=0.3, mde=-0.05, two_sided=False, ratio=0.5),
        dict(n_control=25000, baseline=0.02, mde=0.1, relative=True, variance_reduction=0.2),
    ]
    mean_cases = [dict(n_control=300, std=2.0, mde=0.4, ratio=2.0, design_effect=1.5)]
    mde_cases = [
        dict(n_control=5000, baseline=0.1),
        dict(n_control=800, baseline=0.6, direction=-1, power=0.9, ratio=0.25),
    ]
    mde_mean = [dict(n_control=400, std=3.0, alpha=0.1, variance_reduction=0.4)]
    calls = [["powerProportions", to_js(c)] for c in cases]
    calls += [["powerMeans", to_js(c)] for c in mean_cases]
    calls += [["mdeProportions", to_js(c)] for c in mde_cases]
    calls += [["mdeMeans", to_js(c)] for c in mde_mean]
    js = run_js(calls)
    py = [abtest.power_proportions(**c) for c in cases]
    py += [abtest.power_means(**c) for c in mean_cases]
    py += [abtest.mde_proportions(**c) for c in mde_cases]
    py += [abtest.mde_means(**c) for c in mde_mean]
    assert js == pytest.approx(py, rel=1e-9)


@pytest.mark.parametrize(
    "kw",
    [
        dict(looks=5, spending="obf"),
        dict(looks=4, spending="pocock", power=0.9),
        dict(looks=[0.2, 0.5, 1.0], spending="obf", alpha=0.025, two_sided=False),
        dict(looks=1),
    ],
)
def test_group_sequential(kw):
    p = abtest.group_sequential_design(**kw)
    (j,) = run_js([["groupSequentialDesign", to_js(kw)]])
    assert j["zBounds"] == pytest.approx(p.z_bounds, abs=1e-7)
    assert j["inflationFactor"] == pytest.approx(p.inflation_factor, rel=1e-6)
    assert j["expectedSampleH1"] == pytest.approx(p.expected_sample_h1, rel=1e-6)


def test_invalid_inputs_raise_in_js():
    js = run_js(
        [
            ["planProportions", {"baseline": 1.2, "mde": 0.01}],
            ["planMeans", {"std": 0, "mde": 1}],
            ["planProportions", {"baseline": 0.1, "mde": 0.01, "varianceReduction": 1}],
            ["groupSequentialDesign", {"looks": [0.6, 0.5, 1]}],
        ]
    )
    assert all("error" in r for r in js)
