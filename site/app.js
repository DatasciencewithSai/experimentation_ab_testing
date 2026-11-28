/* UI for the sample size calculator. All math lives in calc.js (window.ABCalc). */
(function () {
  "use strict";
  const C = window.ABCalc;
  const $ = (id) => document.getElementById(id);
  const form = $("form");
  const FIELDS = ["metric", "baseline", "mean", "std", "mde", "mdeType", "traffic", "alpha", "power", "sides", "variants", "control", "r2", "cluster", "icc", "seq", "looks"];

  const fmtInt = (n) => Math.round(n).toLocaleString("en-US");
  const fmtNum = (x, d = 2) => Number(x).toLocaleString("en-US", { maximumFractionDigits: d });
  const fmtPct = (x, d = 2) => `${fmtNum(x * 100, d)}%`;

  // ------------------------------------------------------------- state <-> URL

  function readForm() {
    const fd = new FormData(form);
    const s = {};
    for (const k of FIELDS) s[k] = fd.get(k);
    return s;
  }

  function writeForm(s) {
    for (const [k, v] of Object.entries(s)) {
      if (!FIELDS.includes(k)) continue;
      const els = form.elements[k];
      if (!els) continue;
      if (els instanceof RadioNodeList) {
        for (const el of els) el.checked = el.value === v;
      } else {
        els.value = v;
      }
    }
  }

  function stateFromHash() {
    const h = new URLSearchParams(location.hash.slice(1));
    const s = {};
    for (const k of FIELDS) if (h.has(k)) s[k] = h.get(k);
    return s;
  }

  function hashFromState(s) {
    return "#" + new URLSearchParams(s).toString();
  }

  // ------------------------------------------------------------- model

  const gsCache = new Map();
  function gsDesign(looks, alpha, power, spending, twoSided) {
    const key = [looks, alpha, power, spending, twoSided].join("|");
    if (!gsCache.has(key)) gsCache.set(key, C.groupSequentialDesign({ looks, alpha, power, spending, twoSided }));
    return gsCache.get(key);
  }

  function num(v, name) {
    const x = Number(v);
    if (v === "" || v == null || !Number.isFinite(x)) throw new RangeError(`${name} is missing`);
    return x;
  }

  function model(s) {
    const isProp = s.metric === "prop";
    const alpha = num(s.alpha, "Significance") / 100;
    const power = num(s.power, "Power") / 100;
    const twoSided = s.sides === "2";
    const nVariants = Math.round(num(s.variants, "Treatment variants"));
    const control = num(s.control, "Control share") / 100;
    if (!(control > 0 && control < 1)) throw new RangeError("Control share must be between 0 and 100%");
    const ratio = (1 - control) / nVariants / control;
    const traffic = num(s.traffic, "Users per day");
    const varianceReduction = num(s.r2, "R²") / 100;
    const deff = C.designEffect(num(s.cluster, "Units per cluster"), num(s.icc, "ICC"));
    const mdeIn = num(s.mde, "MDE");
    if (mdeIn === 0) throw new RangeError("MDE must be non-zero");
    const relative = s.mdeType === "rel";

    const common = { alpha, power, twoSided, ratio, nVariants, varianceReduction, designEffect: deff, dailyTraffic: traffic };
    let plan;
    let baseline;
    let target;
    let mdeAbs;
    if (isProp) {
      baseline = num(s.baseline, "Baseline rate") / 100;
      mdeAbs = relative ? (baseline * mdeIn) / 100 : mdeIn / 100;
      target = baseline + mdeAbs;
      plan = C.planProportions({ ...common, baseline, mde: mdeAbs });
    } else {
      baseline = num(s.mean, "Baseline mean");
      const std = num(s.std, "Standard deviation");
      mdeAbs = relative ? (baseline * mdeIn) / 100 : mdeIn;
      if (mdeAbs === 0) throw new RangeError("MDE must be non-zero (relative MDE needs a non-zero baseline mean)");
      target = baseline + mdeAbs;
      plan = C.planMeans({ ...common, std, mde: mdeAbs });
    }

    let gs = null;
    let nControl = plan.nControl;
    let nVariant = plan.nPerVariant;
    if (s.seq !== "fixed") {
      const looks = Math.round(num(s.looks, "Number of looks"));
      if (looks < 2 || looks > 10) throw new RangeError("Number of looks must be between 2 and 10");
      gs = gsDesign(looks, alpha / nVariants, power, s.seq, twoSided);
      nControl = Math.ceil(plan.nControl * gs.inflationFactor);
      nVariant = Math.ceil(plan.nPerVariant * gs.inflationFactor);
    }
    const total = nControl + nVariants * nVariant;
    const days = Math.ceil(total / traffic);
    return { s, isProp, alpha, power, twoSided, nVariants, control, ratio, traffic, varianceReduction, deff, relative, baseline, target, mdeAbs, plan, gs, nControl, nVariant, total, days };
  }

  // Effective (fixed-horizon-equivalent) control size after `day` days.
  function nControlAt(m, day) {
    const n = day * m.traffic * m.control;
    return m.gs ? n / m.gs.inflationFactor : n;
  }

  function mdeAt(m, day) {
    const o = { nControl: nControlAt(m, day), alpha: m.alpha / m.nVariants, power: m.power, twoSided: m.twoSided, ratio: m.ratio, varianceReduction: m.varianceReduction, designEffect: m.deff };
    try {
      if (m.isProp) return C.mdeProportions({ ...o, baseline: m.baseline, direction: m.mdeAbs > 0 ? 1 : -1 });
      return (m.mdeAbs > 0 ? 1 : -1) * C.mdeMeans({ ...o, std: Number(m.s.std) });
    } catch (e) {
      return NaN;
    }
  }

  function powerAt(m, day) {
    const o = { nControl: nControlAt(m, day), alpha: m.alpha / m.nVariants, twoSided: m.twoSided, ratio: m.ratio, varianceReduction: m.varianceReduction, designEffect: m.deff, mde: m.mdeAbs };
    return m.isProp ? C.powerProportions({ ...o, baseline: m.baseline }) : C.powerMeans({ ...o, std: Number(m.s.std) });
  }

  // ------------------------------------------------------------- rendering

  function describeEffect(m) {
    if (m.isProp) {
      const rel = m.mdeAbs / m.baseline;
      return `a ${fmtPct(Math.abs(rel), 1)} relative ${m.mdeAbs > 0 ? "lift" : "drop"} (${fmtPct(m.baseline)} → ${fmtPct(m.target)}, ${m.mdeAbs > 0 ? "+" : "−"}${fmtNum(Math.abs(m.mdeAbs) * 100, 3)} pp)`;
    }
    const rel = m.baseline !== 0 ? ` (${fmtPct(Math.abs(m.mdeAbs / m.baseline), 1)})` : "";
    return `a ${m.mdeAbs > 0 ? "rise" : "fall"} of ${fmtNum(Math.abs(m.mdeAbs), 4)}${rel} in the mean (${fmtNum(m.baseline, 4)} → ${fmtNum(m.target, 4)})`;
  }

  function summaryText(m) {
    const arms = m.nVariants === 1 ? "per arm" : "in control";
    const split = Math.abs(m.ratio - 1) < 1e-9 ? "" : ` (${fmtInt(m.nVariant)} in each treatment arm)`;
    const sides = m.twoSided ? "two-sided" : "one-sided";
    let text = `To detect ${describeEffect(m)} with ${fmtPct(m.power, 1)} power at α = ${fmtPct(m.alpha, 2)} (${sides}`;
    if (m.nVariants > 1) text += `, ${m.nVariants} variants at α/${m.nVariants} each`;
    text += `), you need ${fmtInt(m.nControl)} users ${arms}${split}: ${fmtInt(m.total)} in total, about ${m.days} day${m.days === 1 ? "" : "s"} at ${fmtInt(m.traffic)} users/day.`;
    const extras = [];
    if (m.varianceReduction > 0) extras.push(`CUPED cuts the sample by ${fmtPct(m.varianceReduction, 1)}`);
    if (m.deff > 1) extras.push(`clustering inflates it ×${fmtNum(m.deff, 3)}`);
    if (m.gs) extras.push(`the ${m.gs.zBounds.length}-look ${m.s.seq === "obf" ? "O'Brien-Fleming" : "Pocock"} plan adds ${fmtPct(m.gs.inflationFactor - 1, 1)} to the maximum, but if the effect is real you stop at about ${fmtPct(m.gs.expectedSampleH1, 0)} of the fixed-test sample on average`);
    if (extras.length) text += " " + extras.join("; ").replace(/^./, (c) => c.toUpperCase()) + ".";
    return text;
  }

  function renderSeq(m) {
    const panel = $("seqPanel");
    if (!m.gs) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;
    const name = m.s.seq === "obf" ? "O'Brien-Fleming" : "Pocock";
    $("seqIntro").textContent = `${name} boundaries for the usual z-test (${m.twoSided ? "two-sided" : "one-sided"}${m.nVariants > 1 ? `, per variant at α/${m.nVariants}` : ""}). At each look, stop and call a winner if the result crosses the threshold; otherwise keep going. If no look crosses, the test ends with no significant difference.`;
    const rows = m.gs.infoFractions.map((t, i) => {
      const users = Math.ceil(m.total * t);
      const day = Math.ceil(users / m.traffic);
      return `<tr><td>${i + 1}${i === m.gs.infoFractions.length - 1 ? " (final)" : ""}</td><td>${day}</td><td>${fmtInt(users)}</td><td>${fmtNum(m.gs.zBounds[i], 3)}</td><td>${m.gs.nominalAlpha[i] < 1e-4 ? m.gs.nominalAlpha[i].toExponential(1) : fmtNum(m.gs.nominalAlpha[i], 4)}</td></tr>`;
    });
    $("seqBody").innerHTML = rows.join("");
  }

  function render() {
    const s = readForm();
    document.querySelectorAll("[data-show]").forEach((el) => (el.hidden = el.dataset.show !== s.metric));
    $("looksField").hidden = s.seq === "fixed";
    $("mdeType").options[1].textContent = s.metric === "prop" ? "pp absolute" : "absolute (units)";
    history.replaceState(null, "", hashFromState(s));

    let m;
    try {
      m = model(s);
    } catch (e) {
      $("error").hidden = false;
      $("error").textContent = e.message.replace(/^./, (c) => c.toUpperCase()) + ".";
      $("out").classList.add("stale");
      return;
    }
    $("error").hidden = true;
    $("out").classList.remove("stale");

    $("mdeHint").textContent = m.isProp ? `Treatment rate you want to be able to detect: ${fmtPct(m.target)}.` : `Treatment mean you want to be able to detect: ${fmtNum(m.target, 4)}.`;
    const vShare = (1 - m.control) / m.nVariants;
    $("splitHint").textContent = m.nVariants === 1 ? `Split: ${fmtPct(m.control, 1)} control / ${fmtPct(vShare, 1)} treatment.` : `Split: ${fmtPct(m.control, 1)} control, ${fmtPct(vShare, 1)} to each of ${m.nVariants} variants. Tip: control ≈ 1/(1+√k) of traffic minimises the total.`;

    $("cDays").textContent = `${fmtInt(m.days)} day${m.days === 1 ? "" : "s"}`;
    const weeks = Math.ceil(m.days / 7);
    $("cWeeks").textContent = `${fmtNum(m.days / 7, 1)} weeks; round up to ${weeks} full week${weeks === 1 ? "" : "s"}`;
    $("cTotal").textContent = fmtInt(m.total);
    $("cTotalSub").textContent = m.gs ? `maximum; fixed test: ${fmtInt(m.plan.total)}` : `${m.nVariants + 1} arms`;
    $("cControl").textContent = fmtInt(m.nControl);
    $("cVariantLabel").textContent = m.nVariants === 1 ? "Treatment" : `Each of ${m.nVariants} variants`;
    $("cVariant").textContent = fmtInt(m.nVariant);
    $("summary").textContent = summaryText(m);
    renderSeq(m);

    const maxDay = Math.max(14, Math.ceil(m.days * 2));
    const step = Math.max(1, Math.ceil(maxDay / 120));
    const days = [];
    for (let d = 1; d <= maxDay; d += step) days.push(d);
    const mdes = days.map((d) => mdeAt(m, d));
    const mdeY = m.isProp ? mdes.map((x) => Math.abs(x / m.baseline) * 100) : mdes.map((x) => Math.abs(x));
    lineChart($("mdeChart"), {
      xs: days,
      ys: mdeY,
      marker: { x: m.days, y: m.isProp ? Math.abs(m.mdeAbs / m.baseline) * 100 : Math.abs(m.mdeAbs), label: "your plan" },
      xLabel: "Days running",
      yLabel: m.isProp ? "Smallest detectable relative change (%)" : "Smallest detectable change (units)",
      yFmt: (v) => (m.isProp ? `${fmtNum(v, 1)}%` : fmtNum(v, 3)),
      yMax: Math.min(Math.max(...mdeY.filter(Number.isFinite)), (m.isProp ? Math.abs(m.mdeAbs / m.baseline) * 100 : Math.abs(m.mdeAbs)) * 4),
    });
    const powers = days.map((d) => powerAt(m, d) * 100);
    lineChart($("powerChart"), {
      xs: days,
      ys: powers,
      marker: { x: m.days, y: m.power * 100, label: "target power" },
      hline: m.power * 100,
      xLabel: "Days running",
      yLabel: "Power (%)",
      yFmt: (v) => `${fmtNum(v, 1)}%`,
      yMin: 0,
      yMax: 100,
    });
    lastModel = m;
  }

  // ------------------------------------------------------------- tiny SVG chart

  function niceTicks(lo, hi, n = 5) {
    const span = hi - lo || 1;
    const raw = span / n;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => span / s <= n) || 10 * mag;
    const ticks = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(+v.toFixed(10));
    return ticks;
  }

  function lineChart(el, o) {
    // Draw at the container's real width so text stays readable on phones.
    const W = Math.max(280, Math.round(el.clientWidth || 640));
    const H = W < 480 ? 220 : 260;
    const P = { l: 52, r: 12, t: 14, b: 40 };
    const pts = o.xs.map((x, i) => [x, o.ys[i]]).filter(([, y]) => Number.isFinite(y));
    if (!pts.length) {
      el.innerHTML = '<p class="hint">Not enough traffic to reach that power in this window.</p>';
      return;
    }
    const xMin = o.xs[0];
    const xMax = o.xs[o.xs.length - 1];
    const yMin = o.yMin ?? 0;
    let yMax = o.yMax ?? Math.max(...pts.map((p) => p[1]));
    if (!(yMax > yMin)) yMax = yMin + 1;
    const sx = (x) => P.l + ((x - xMin) / (xMax - xMin || 1)) * (W - P.l - P.r);
    const sy = (y) => P.t + (1 - (Math.min(Math.max(y, yMin), yMax) - yMin) / (yMax - yMin)) * (H - P.t - P.b);
    const path = pts.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join("");
    const xt = niceTicks(xMin, xMax, W < 480 ? 4 : 6);
    const yt = niceTicks(yMin, yMax, 5);
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.yLabel} by ${o.xLabel}">`;
    for (const y of yt) svg += `<line class="grid" x1="${P.l}" x2="${W - P.r}" y1="${sy(y)}" y2="${sy(y)}"/><text class="tick" x="${P.l - 8}" y="${sy(y) + 4}" text-anchor="end">${o.yFmt(y)}</text>`;
    for (const x of xt) svg += `<text class="tick" x="${sx(x)}" y="${H - P.b + 18}" text-anchor="middle">${fmtInt(x)}</text>`;
    svg += `<line class="axis" x1="${P.l}" x2="${W - P.r}" y1="${H - P.b}" y2="${H - P.b}"/>`;
    svg += `<text class="label" x="${(P.l + W - P.r) / 2}" y="${H - 4}" text-anchor="middle">${o.xLabel}</text>`;
    if (o.hline != null) svg += `<line class="ref" x1="${P.l}" x2="${W - P.r}" y1="${sy(o.hline)}" y2="${sy(o.hline)}"/>`;
    svg += `<path class="line" d="${path}"/>`;
    if (o.marker && o.marker.x <= xMax) {
      const mx = sx(o.marker.x);
      const my = sy(o.marker.y);
      svg += `<line class="ref" x1="${mx}" x2="${mx}" y1="${P.t}" y2="${H - P.b}"/><circle class="dot" cx="${mx}" cy="${my}" r="5"/>`;
      svg += `<text class="mlabel" x="${mx + (mx > W * 0.7 ? -8 : 8)}" y="${P.t + 12}" text-anchor="${mx > W * 0.7 ? "end" : "start"}">${o.marker.label}: day ${fmtInt(o.marker.x)}</text>`;
    }
    svg += `<line class="hover" id="hl" x1="0" x2="0" y1="${P.t}" y2="${H - P.b}" visibility="hidden"/><circle class="hdot" r="4" visibility="hidden"/>`;
    svg += `<rect class="hit" x="${P.l}" y="${P.t}" width="${W - P.l - P.r}" height="${H - P.t - P.b}"/></svg>`;
    el.innerHTML = `<div class="ylab">${o.yLabel}</div>${svg}<div class="tip" hidden></div>`;

    const svgEl = el.querySelector("svg");
    const hl = svgEl.querySelector(".hover");
    const hd = svgEl.querySelector(".hdot");
    const tip = el.querySelector(".tip");
    const hide = () => {
      hl.setAttribute("visibility", "hidden");
      hd.setAttribute("visibility", "hidden");
      tip.hidden = true;
    };
    svgEl.querySelector(".hit").addEventListener("pointermove", (ev) => {
      const r = svgEl.getBoundingClientRect();
      const x = ((ev.clientX - r.left) / r.width) * W;
      let best = pts[0];
      for (const p of pts) if (Math.abs(sx(p[0]) - x) < Math.abs(sx(best[0]) - x)) best = p;
      const px = sx(best[0]);
      const py = sy(best[1]);
      hl.setAttribute("x1", px);
      hl.setAttribute("x2", px);
      hl.setAttribute("visibility", "visible");
      hd.setAttribute("cx", px);
      hd.setAttribute("cy", py);
      hd.setAttribute("visibility", "visible");
      tip.hidden = false;
      tip.textContent = `Day ${fmtInt(best[0])}: ${o.yFmt(best[1])}`;
      const left = (px / W) * r.width;
      tip.style.left = `${Math.min(Math.max(left, 60), r.width - 60)}px`;
      tip.style.top = `${(py / H) * r.height}px`;
    });
    svgEl.querySelector(".hit").addEventListener("pointerleave", hide);
  }

  // ------------------------------------------------------------- wiring

  let lastModel = null;
  let timer = null;
  const schedule = () => {
    clearTimeout(timer);
    timer = setTimeout(render, 120);
  };
  form.addEventListener("input", (ev) => {
    if (ev.target.name === "variants") {
      const v = Math.round(Number(ev.target.value));
      if (v >= 1) form.elements.control.value = String(+(100 / (v + 1)).toFixed(2));
    }
    schedule();
  });
  form.addEventListener("change", schedule);
  form.addEventListener("submit", (ev) => ev.preventDefault());

  function flashCopied() {
    const el = $("copied");
    el.hidden = false;
    setTimeout(() => (el.hidden = true), 1500);
  }
  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      flashCopied();
    } catch (e) {
      window.prompt("Copy this:", text);
    }
  }
  $("copyLink").addEventListener("click", () => copy(location.href));
  $("copyText").addEventListener("click", () => lastModel && copy(summaryText(lastModel) + "\n" + location.href));

  window.addEventListener("hashchange", () => {
    writeForm(stateFromHash());
    render();
  });
  let lastWidth = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth !== lastWidth) {
      lastWidth = window.innerWidth;
      schedule();
    }
  });

  writeForm(stateFromHash());
  if (form.elements.r2.value !== "0" || form.elements.cluster.value !== "1") $("advanced").open = true;
  render();
})();
