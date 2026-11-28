/*
 * Sample size math for the static calculator, ported from src/abtest/sample_size.py
 * and src/abtest/sequential.py. tests/test_site_parity.py runs this file in Node
 * and checks every function against the Python library, so keep the two in sync.
 *
 * Works as a browser global (window.ABCalc) and as a CommonJS module.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ABCalc = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ------------------------------------------------------------ normal distribution

  // Standard normal CDF, double precision (Hart 1968 via West 2005, |error| < 1e-14).
  function normCdf(x) {
    const ax = Math.abs(x);
    let c;
    if (ax > 37) {
      c = 0;
    } else {
      const e = Math.exp((-ax * ax) / 2);
      if (ax < 7.07106781186547) {
        let b = 3.52624965998911e-2 * ax + 0.700383064443688;
        b = b * ax + 6.37396220353165;
        b = b * ax + 33.912866078383;
        b = b * ax + 112.079291497871;
        b = b * ax + 221.213596169931;
        b = b * ax + 220.206867912376;
        c = e * b;
        b = 8.83883476483184e-2 * ax + 1.75566716318264;
        b = b * ax + 16.064177579207;
        b = b * ax + 86.7807322029461;
        b = b * ax + 296.564248779674;
        b = b * ax + 637.333633378831;
        b = b * ax + 793.826512519948;
        b = b * ax + 440.413735824752;
        c = c / b;
      } else {
        let b = ax + 0.65;
        b = ax + 4 / b;
        b = ax + 3 / b;
        b = ax + 2 / b;
        b = ax + 1 / b;
        c = e / b / 2.506628274631;
      }
    }
    return x > 0 ? 1 - c : c;
  }

  const normSf = (x) => normCdf(-x);
  const normPdf = (x) => Math.exp((-x * x) / 2) / 2.5066282746310002;

  // Inverse normal CDF: Acklam's rational approximation plus one Halley step.
  function normPpf(p) {
    if (!(p > 0 && p < 1)) throw new RangeError("p must be in (0, 1)");
    const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
    const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
    const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
    const lo = 0.02425;
    let x;
    if (p < lo) {
      const q = Math.sqrt(-2 * Math.log(p));
      x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else if (p <= 1 - lo) {
      const q = p - 0.5;
      const r = q * q;
      x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    } else {
      const q = Math.sqrt(-2 * Math.log(1 - p));
      x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    for (let i = 0; i < 2; i++) {
      const e = (p < 0.5 ? normCdf(x) - p : -(normSf(x) - (1 - p)));
      const u = e * 2.5066282746310002 * Math.exp((x * x) / 2);
      x = x - u / (1 + (x * u) / 2);
    }
    return x;
  }

  // Brent's root finder (same role as scipy.optimize.brentq).
  function brent(f, a, b, tol = 1e-12, maxIter = 200) {
    let fa = f(a);
    let fb = f(b);
    if (fa * fb > 0) throw new RangeError("root not bracketed");
    let c = a;
    let fc = fa;
    let d = b - a;
    let e = d;
    for (let i = 0; i < maxIter; i++) {
      if (fb * fc > 0) {
        c = a;
        fc = fa;
        d = e = b - a;
      }
      if (Math.abs(fc) < Math.abs(fb)) {
        a = b;
        b = c;
        c = a;
        fa = fb;
        fb = fc;
        fc = fa;
      }
      const tol1 = 2 * Number.EPSILON * Math.abs(b) + tol / 2;
      const xm = (c - b) / 2;
      if (Math.abs(xm) <= tol1 || fb === 0) return b;
      if (Math.abs(e) >= tol1 && Math.abs(fa) > Math.abs(fb)) {
        const s = fb / fa;
        let p;
        let q;
        if (a === c) {
          p = 2 * xm * s;
          q = 1 - s;
        } else {
          const qq = fa / fc;
          const r = fb / fc;
          p = s * (2 * xm * qq * (qq - r) - (b - a) * (r - 1));
          q = (qq - 1) * (r - 1) * (s - 1);
        }
        if (p > 0) q = -q;
        p = Math.abs(p);
        if (2 * p < Math.min(3 * xm * q - Math.abs(tol1 * q), Math.abs(e * q))) {
          e = d;
          d = p / q;
        } else {
          d = xm;
          e = d;
        }
      } else {
        d = xm;
        e = d;
      }
      a = b;
      fa = fb;
      b += Math.abs(d) > tol1 ? d : xm > 0 ? tol1 : -tol1;
      fb = f(b);
    }
    return b;
  }

  // ------------------------------------------------------------------ fixed horizon

  function check(cond, msg) {
    if (!cond) throw new RangeError(msg);
  }

  function zPair(alpha, power, twoSided) {
    check(alpha > 0 && alpha < 1 && power > 0 && power < 1, "alpha and power must be in (0, 1)");
    return [twoSided ? normPpf(1 - alpha / 2) : normPpf(1 - alpha), normPpf(power)];
  }

  function zAlpha(alpha, twoSided) {
    check(alpha > 0 && alpha < 1, "alpha must be in (0, 1)");
    return twoSided ? normPpf(1 - alpha / 2) : normPpf(1 - alpha);
  }

  function inflationOf(o) {
    const ratio = o.ratio ?? 1;
    const nVariants = o.nVariants ?? 1;
    const vr = o.varianceReduction ?? 0;
    const deff = o.designEffect ?? 1;
    check(ratio > 0, "ratio (n_variant / n_control) must be > 0");
    check(Number.isInteger(nVariants) && nVariants >= 1, "number of variants must be a positive integer");
    check(vr >= 0 && vr < 1, "variance reduction must be in [0, 1)");
    check(deff >= 1, "design effect must be >= 1");
    return (1 - vr) * deff;
  }

  function treatmentRate(baseline, mde, relative) {
    check(baseline > 0 && baseline < 1, "baseline must be in (0, 1)");
    const p2 = relative ? baseline * (1 + mde) : baseline + mde;
    check(p2 > 0 && p2 < 1 && p2 !== baseline, "baseline + MDE must be in (0, 1) and differ from baseline");
    return p2;
  }

  function designEffect(clusterSize, icc) {
    check(clusterSize >= 1, "cluster size must be >= 1");
    check(icc >= 0 && icc <= 1, "ICC must be in [0, 1]");
    return 1 + (clusterSize - 1) * icc;
  }

  function finishPlan(raw, o, alpha, infl) {
    const k = o.ratio ?? 1;
    const nVariants = o.nVariants ?? 1;
    const nControl = Math.ceil(raw * infl - 1e-9);
    const nPerVariant = Math.ceil(k * raw * infl - 1e-9);
    const total = nControl + nVariants * nPerVariant;
    let days = null;
    if (o.dailyTraffic != null) {
      check(o.dailyTraffic > 0, "daily traffic must be > 0");
      days = Math.ceil(total / o.dailyTraffic);
    }
    return { nControl, nPerVariant, nVariants, total, alphaPerComparison: alpha / nVariants, inflation: infl, days };
  }

  // o: { baseline, mde, alpha, power, relative, twoSided, ratio, nVariants,
  //      varianceReduction, designEffect, dailyTraffic }
  function planProportions(o) {
    const alpha = o.alpha ?? 0.05;
    const infl = inflationOf(o);
    const p1 = o.baseline;
    const p2 = treatmentRate(p1, o.mde, o.relative ?? false);
    const [za, zb] = zPair(alpha / (o.nVariants ?? 1), o.power ?? 0.8, o.twoSided ?? true);
    const k = o.ratio ?? 1;
    const pBar = (p1 + k * p2) / (1 + k);
    const num = (za * Math.sqrt(pBar * (1 - pBar) * (1 + 1 / k)) + zb * Math.sqrt(p1 * (1 - p1) + (p2 * (1 - p2)) / k)) ** 2;
    return finishPlan(num / (p2 - p1) ** 2, o, alpha, infl);
  }

  // o: { std, mde, ...same knobs }
  function planMeans(o) {
    const alpha = o.alpha ?? 0.05;
    const infl = inflationOf(o);
    check(o.std > 0 && o.mde !== 0, "std must be > 0 and MDE non-zero");
    const [za, zb] = zPair(alpha / (o.nVariants ?? 1), o.power ?? 0.8, o.twoSided ?? true);
    const k = o.ratio ?? 1;
    return finishPlan(((za + zb) ** 2 * o.std ** 2 * (1 + 1 / k)) / o.mde ** 2, o, alpha, infl);
  }

  function effectiveN(o) {
    check(o.nControl > 0, "n_control must be > 0");
    return o.nControl / inflationOf({ ...o, nVariants: 1 });
  }

  function powerProportions(o) {
    inflationOf({ ...o, nVariants: 1 });
    const p1 = o.baseline;
    const p2 = treatmentRate(p1, o.mde, o.relative ?? false);
    const n = effectiveN(o);
    const za = zAlpha(o.alpha ?? 0.05, o.twoSided ?? true);
    const k = o.ratio ?? 1;
    const pBar = (p1 + k * p2) / (1 + k);
    const zb = (Math.abs(p2 - p1) * Math.sqrt(n) - za * Math.sqrt(pBar * (1 - pBar) * (1 + 1 / k))) / Math.sqrt(p1 * (1 - p1) + (p2 * (1 - p2)) / k);
    return normCdf(zb);
  }

  function powerMeans(o) {
    check(o.std > 0 && o.mde !== 0, "std must be > 0 and MDE non-zero");
    const n = effectiveN(o);
    const k = o.ratio ?? 1;
    const se = o.std * Math.sqrt((1 + 1 / k) / n);
    return normCdf(Math.abs(o.mde) / se - zAlpha(o.alpha ?? 0.05, o.twoSided ?? true));
  }

  // Smallest absolute lift detectable with nControl (direction +1 up, -1 down).
  function mdeProportions(o) {
    const dir = o.direction ?? 1;
    const power = o.power ?? 0.8;
    check(dir === 1 || dir === -1, "direction must be 1 or -1");
    check(power > 0 && power < 1, "power must be in (0, 1)");
    check(o.baseline > 0 && o.baseline < 1, "baseline must be in (0, 1)");
    const hi = (dir === 1 ? 1 - o.baseline : o.baseline) * (1 - 1e-9);
    const gap = (d) => powerProportions({ ...o, mde: dir * d, relative: false }) - power;
    check(gap(hi) >= 0, "sample too small: no effect within (0, 1) reaches that power");
    return dir * brent(gap, 1e-12, hi, 1e-12);
  }

  function mdeMeans(o) {
    check(o.std > 0, "std must be > 0");
    const n = effectiveN(o);
    const [za, zb] = zPair(o.alpha ?? 0.05, o.power ?? 0.8, o.twoSided ?? true);
    const k = o.ratio ?? 1;
    return (za + zb) * o.std * Math.sqrt((1 + 1 / k) / n);
  }

  // ------------------------------------------------------------- group sequential

  function spendingFn(t, alpha, kind, twoSided) {
    if (kind === "obf") {
      const [a, sides] = twoSided ? [alpha / 2, 2] : [alpha, 1];
      const z = normPpf(1 - a / 2);
      return t.map((ti) => sides * 2 * normSf(z / Math.sqrt(ti)));
    }
    if (kind === "pocock") return t.map((ti) => alpha * Math.log(1 + (Math.E - 1) * ti));
    throw new RangeError("spending must be 'obf' or 'pocock'");
  }

  // Armitage-McPherson-Rowe recursion on the score scale S_k = Z_k sqrt(t_k).
  function Recursion(t, theta, twoSided, grid = 801) {
    this.t = t;
    this.theta = theta;
    this.twoSided = twoSided;
    this.grid = grid;
    this.nodes = null;
    this.dens = null;
  }
  Recursion.prototype.crossProb = function (k, c) {
    const tk = this.t[k];
    const b = c * Math.sqrt(tk);
    const th = this.theta;
    if (k === 0) {
      const m = th * tk;
      const sd = Math.sqrt(tk);
      return normSf((b - m) / sd) + (this.twoSided ? normCdf((-b - m) / sd) : 0);
    }
    const dt = tk - this.t[k - 1];
    const sd = Math.sqrt(dt);
    let total = 0;
    for (let i = 0; i < this.nodes.length; i++) {
      const m = this.nodes[i] + th * dt;
      let up = normSf((b - m) / sd);
      if (this.twoSided) up += normCdf((-b - m) / sd);
      total += this.dens[i] * up;
    }
    return total;
  };
  Recursion.prototype.advance = function (k, c) {
    const tk = this.t[k];
    const b = c * Math.sqrt(tk);
    const lower = this.twoSided ? -b : this.theta * tk - 10 * Math.sqrt(tk);
    const n = this.grid;
    const h = (b - lower) / (n - 1);
    const x = new Float64Array(n);
    const f = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = lower + i * h;
    if (k === 0) {
      const sd = Math.sqrt(tk);
      for (let i = 0; i < n; i++) f[i] = normPdf((x[i] - this.theta * tk) / sd) / sd;
    } else {
      const dt = tk - this.t[k - 1];
      const sd = Math.sqrt(dt);
      const shift = this.theta * dt;
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < this.nodes.length; j++) s += normPdf((x[i] - this.nodes[j] - shift) / sd) * this.dens[j];
        f[i] = s / sd;
      }
    }
    for (let i = 0; i < n; i++) f[i] *= i === 0 || i === n - 1 ? h / 2 : h;
    this.nodes = x;
    this.dens = f;
  };

  function gsPower(t, bounds, theta, twoSided) {
    const rec = new Recursion(t, theta, twoSided);
    let total = 0;
    let expected = 0;
    for (let k = 0; k < bounds.length; k++) {
      const p = rec.crossProb(k, bounds[k]);
      total += p;
      expected += p * t[k];
      if (k < bounds.length - 1) rec.advance(k, bounds[k]);
    }
    expected += (1 - total) * t[t.length - 1];
    return [total, expected];
  }

  // o: { looks (int or array of info fractions), alpha, power, spending, twoSided }
  function groupSequentialDesign(o) {
    const alpha = o.alpha ?? 0.05;
    const power = o.power ?? 0.8;
    const spending = o.spending ?? "obf";
    const twoSided = o.twoSided ?? true;
    check(alpha > 0 && alpha < 1 && power > 0 && power < 1, "alpha and power must be in (0, 1)");
    let t;
    const looks = o.looks ?? 5;
    if (typeof looks === "number") {
      check(Number.isInteger(looks) && looks >= 1, "looks must be >= 1");
      t = Array.from({ length: looks }, (_, i) => (i + 1) / looks);
    } else {
      t = looks.slice();
      check(t.length > 0 && t[0] > 0 && t.every((v, i) => i === 0 || v > t[i - 1]), "info fractions must be positive and strictly increasing");
      check(Math.abs(t[t.length - 1] - 1) < 1e-9, "last info fraction must be 1");
      t[t.length - 1] = 1;
    }
    const cum = spendingFn(t, alpha, spending, twoSided);
    cum[cum.length - 1] = alpha;
    const rec = new Recursion(t, 0, twoSided);
    const bounds = [];
    for (let k = 0; k < t.length; k++) {
      const target = cum[k] - (k ? cum[k - 1] : 0);
      const c = target < 1e-15 ? 40 : brent((c) => rec.crossProb(k, c) - target, 0, 40, 1e-12);
      bounds.push(c);
      if (k < t.length - 1) rec.advance(k, c);
    }
    const za = twoSided ? normPpf(1 - alpha / 2) : normPpf(1 - alpha);
    const thetaFixed = za + normPpf(power);
    const theta = brent((th) => gsPower(t, bounds, th, twoSided)[0] - power, 0.5 * thetaFixed, 3 * thetaFixed, 1e-10);
    const inflation = (theta / thetaFixed) ** 2;
    const expected = gsPower(t, bounds, theta, twoSided)[1];
    return {
      infoFractions: t,
      zBounds: bounds,
      nominalAlpha: bounds.map((c) => (twoSided ? 2 : 1) * normSf(c)),
      cumulativeAlpha: cum,
      inflationFactor: inflation,
      expectedSampleH1: expected * inflation,
    };
  }

  return {
    normCdf,
    normPpf,
    designEffect,
    planProportions,
    planMeans,
    powerProportions,
    powerMeans,
    mdeProportions,
    mdeMeans,
    groupSequentialDesign,
  };
});
