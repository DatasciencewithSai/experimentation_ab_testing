// Shared engine for the three-part "hypothesis tests" series (two-sided, one-sided, do-no-harm).
// Each page sets window.EP = 1 | 2 | 3 before loading this file. Everything is drawn from time t alone.
(() => {
const W = 1080, H = 1350;
const cv = document.getElementById('c');
const ctx = cv.getContext('2d');
const EPN = window.EP || 1;

const C = {
  card:'#FFFFFF', card2:'#F3F0E9', line:'#E3DDD1',
  text:'#15171C', muted:'#6B675F', dim:'#B3AC9F',
  A:'#8F897E', B:'#2F5BFF', green:'#0F8A5F', amber:'#B86200'
};
const SANS = 'Inter, system-ui, sans-serif';
const MONO = '"JetBrains Mono", monospace';

// Running example for all three episodes: checkout redesign, baseline conversion 10%,
// alpha 0.05, power 80%. Sample sizes from the abtest package:
//   sample_size_proportions(0.10, 0.01)                   -> 14,751  (two-sided)
//   sample_size_proportions(0.10, 0.01, two_sided=False)  -> 11,620  (one-sided)
//   sample_size_noninferiority(0.10, 0.005)               -> 44,515  (do-no-harm, margin 0.5pp, true effect 0)
//   sample_size_noninferiority(0.10, 0.01)                -> 11,129  (margin 1pp)
//   sample_size_noninferiority(0.10, 0.005, true_effect=0.0025) -> 20,004
//   44,515 x 0.70 (CUPED removes 30% of variance)          -> 31,160
const N2 = 14751, N1 = 11620, NNI = 44515;
const P1 = 0.10;

// The power curve in block 2 uses the same normal formulas as the package, so at the planned
// n it lands on 80%.
const EPS = {
  1: {
    name:'Two-sided test', tag:'1 / 3',
    q:['Did the new checkout change', 'conversion, up or down?'],
    h0:['H₀', 'B − A = 0', 'no change'], h1:['H₁', 'B − A ≠ 0', 'changed, either way'],
    ruleSub:'Where B − A must land',
    nF:N2, lo:-1.6, hi:2.2, h0c:0, h1c:1.0, z:1.959964, tails:2,
    h1Label:'if B truly lifts +1 pp',
    formula:[['n = ( '], ['z', '1−α/2', 1], [' + '], ['z', '1−β'], [' )² · '], ['σ²'], [' / '], ['δ²']],
    chips:[['α 0.05 split over 2 tails → z = 1.96', 1], ['80% power → z = 0.84', 0], ['δ = MDE = 1 pp', 0]],
    vs:null,
    use:['Default on Optimizely, GrowthBook and', 'Statsig. Sees wins and harms alike.', 'Use it when either direction matters.'],
    trap:['“Not significant” is not “no harm”.', 'It never proves B is safe. That needs', 'its own test (episode 3).'],
    note:['Two-sided is the platform', 'default: it guards both', 'directions.'],
    next:'Next: the one-sided test, same question with fewer users →',
  },
  2: {
    name:'One-sided test', tag:'2 / 3',
    q:['Is the new checkout', 'better than the old one?'],
    h0:['H₀', 'B − A ≤ 0', 'not better'], h1:['H₁', 'B − A > 0', 'B is better'],
    ruleSub:'All of α sits in one tail',
    nF:N1, lo:-1.6, hi:2.2, h0c:0, h1c:1.0, z:1.644854, tails:1,
    h1Label:'if B truly lifts +1 pp',
    formula:[['n = ( '], ['z', '1−α', 1], [' + '], ['z', '1−β'], [' )² · '], ['σ²'], [' / '], ['δ²']],
    chips:[['α 0.05 in 1 tail → z = 1.645 (was 1.96)', 1], ['80% power → z = 0.84', 0], ['δ = MDE = 1 pp', 0]],
    vs:['21% fewer than two-sided', 'ink'],
    use:['You only act if B wins: a drop and', '“no change” lead to the same call', '(keep A). Common for launch tests.'],
    trap:['Choose the direction before launch.', 'Picking the tail after peeking doubles', 'α to 10%. And it is blind to harm.'],
    note:['Same MDE, one tail:', '21% fewer users. But it', 'cannot see a drop.'],
    next:'Next: the do-no-harm test, proving B is not worse →',
  },
  3: {
    name:'Do-no-harm test', tag:'3 / 3',
    q:['Is the new checkout no worse', 'than A by more than 0.5 pp?'],
    h0:['H₀', 'B − A ≤ −0.5 pp', 'B is harmful'], h1:['H₁', 'B − A > −0.5 pp', 'harm ruled out'],
    ruleSub:'Beat the margin, not zero',
    nF:NNI, lo:-1.5, hi:1.0, h0c:-0.5, h1c:0.0, z:1.644854, tails:1,
    h1Label:'if B is truly neutral (Δ = 0)',
    formula:[['n = ( '], ['z', '1−α'], [' + '], ['z', '1−β'], [' )² · '], ['σ²'], [' / '], ['(m + Δ)²', null, 1]],
    chips:[['1 tail → z = 1.645', 0], ['80% power → z = 0.84', 0], ['margin m = 0.5 pp, assumed Δ = 0', 1]],
    vs:['3.0× two-sided', 'amber'],
    note:['How Spotify ships: at least', 'one success metric wins and', 'every guardrail passes this.'],
    next:'Pick the question first. The test and the sample size follow.',
  },
};
const E = EPS[EPN] || EPS[3]; // EP 4 is the recap, drawn by renderRecap

// ---------- helpers ----------
const clamp = (x, a=0, b=1) => Math.max(a, Math.min(b, x));
const lerp = (a, b, k) => a + (b - a) * k;
const eio = k => k < .5 ? 4*k*k*k : 1 - Math.pow(-2*k + 2, 3) / 2;
const eout = k => 1 - Math.pow(1 - k, 3);
const eback = k => { const c1 = 1.5, c3 = c1 + 1; return 1 + c3*Math.pow(k-1,3) + c1*Math.pow(k-1,2); };
const P = (t, a, b, f=eio) => f(clamp((t - a) / (b - a)));
const fmt = n => Math.round(n).toLocaleString('en-US');
function erf(x){ // Abramowitz & Stegun 7.1.26
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + .3275911 * x);
  const y = 1 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - .284496736)*t + .254829592)*t * Math.exp(-x*x);
  return s * y;
}
const Phi = x => .5 * (1 + erf(x / Math.SQRT2));

function rr(x, y, w, h, r){ ctx.beginPath(); ctx.roundRect(x, y, w, h, r); }
function alpha(a, fn){ if (a <= 0.001) return; ctx.save(); ctx.globalAlpha *= clamp(a); fn(); ctx.restore(); }
function text(s, x, y, o={}){
  ctx.save();
  ctx.font = `${o.w||500} ${o.size||20}px ${o.font||SANS}`;
  ctx.fillStyle = o.color || C.text;
  ctx.textAlign = o.align || 'left';
  ctx.textBaseline = o.base || 'alphabetic';
  if (o.ls) ctx.letterSpacing = o.ls + 'px';
  ctx.fillText(s, x, y);
  ctx.restore();
}
function measure(s, size, w=500, font=SANS){ ctx.save(); ctx.font = `${w} ${size}px ${font}`; const m = ctx.measureText(s).width; ctx.restore(); return m; }
function card(x, y, w, h, o={}){
  ctx.save(); rr(x, y, w, h, o.r || 18);
  ctx.fillStyle = o.fill || C.card; ctx.fill();
  if (o.stroke !== 'none'){ ctx.lineWidth = o.lw || 1.5; ctx.strokeStyle = o.stroke || C.line; if (o.dash) ctx.setLineDash(o.dash); ctx.stroke(); }
  ctx.restore();
}
function chip(s, x, y, o={}){
  const size = o.size || 14, padX = o.padX || 12, h = o.h || size + 14;
  const w = measure(s, size, o.w || 600, o.font || MONO) + padX * 2 + (o.ls ? s.length * o.ls : 0);
  const x0 = o.align === 'center' ? x - w / 2 : o.align === 'right' ? x - w : x;
  ctx.save(); rr(x0, y, w, h, h / 2); ctx.fillStyle = o.fill || C.card2; ctx.fill();
  if (o.stroke){ ctx.strokeStyle = o.stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  ctx.restore();
  text(s, x0 + w / 2, y + h / 2 + 1, { size, w:o.w||600, font:o.font||MONO, color:o.color||C.muted, align:'center', base:'middle', ls:o.ls });
  return w;
}
function check(x, y, s, color, k=1, lw){
  if (k <= 0) return;
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw || s * .16; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  const p = [[-.42,.02],[-.12,.32],[.45,-.3]];
  const l1 = Math.hypot(.3,.3), l2 = Math.hypot(.57,.62), d = k * (l1 + l2);
  ctx.beginPath(); ctx.moveTo(x + p[0][0]*s, y + p[0][1]*s);
  if (d <= l1){ const f = d/l1; ctx.lineTo(x + lerp(p[0][0],p[1][0],f)*s, y + lerp(p[0][1],p[1][1],f)*s); }
  else { ctx.lineTo(x + p[1][0]*s, y + p[1][1]*s); const f = (d-l1)/l2; ctx.lineTo(x + lerp(p[1][0],p[2][0],f)*s, y + lerp(p[1][1],p[2][1],f)*s); }
  ctx.stroke(); ctx.restore();
}
function lines(arr, x, y, lh, o){ arr.forEach((s, i) => text(s, x, y + i*lh, o)); }

// ---------- layout ----------
const MX = 48, BW = W - 2*MX;
const BLOCKS = [
  { title:'Question',      sub:'Fix it before you see data', y:200,  h:170 },
  { title:'Decision rule', sub:E.ruleSub,                     y:386,  h:290 },
  { title:'Sample size',   sub:'Per arm, for 80% power',      y:692,  h:220 },
  { title: EPN === 3 ? 'Make it feasible' : 'Use it when…', sub: EPN === 3 ? 'The 3× is a worst case' : 'and the trap', y:928, h:180 },
  { title:'Scoreboard',    sub:'Users per arm, same example', y:1124, h:180 },
];
const TIMES = [[2, 10.5], [10.5, 25], [25, 36.5], [36.5, 46.5], [46.5, 53.5]];
const TOTAL = EPN === 4 ? 30 : 60;

// ---------- background & header ----------
function background(){
  const g = ctx.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, '#F6F3EC'); g.addColorStop(1, '#ECE8DE');
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  const rg = ctx.createRadialGradient(W*.85, 60, 10, W*.85, 60, 640);
  rg.addColorStop(0, 'rgba(255,255,255,.75)'); rg.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = rg; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = 'rgba(21,23,28,.045)';
  for (let x = 30; x < W; x += 36) for (let y = 30; y < H; y += 36) ctx.fillRect(x, y, 2, 2);
}
function header(){
  chip(`HYPOTHESIS TESTS · ${E.tag}`, MX, 40, { size:15, color:C.text, fill:'rgba(21,23,28,.06)', ls:2, h:30 });
  // series pills, current one dark
  let x = W - MX;
  ['Do-no-harm', 'One-sided', 'Two-sided'].forEach((s, j) => {
    const i = 3 - j, cur = i === EPN;
    const w = chip(s, x, 40, { size:13, h:30, align:'right', color: cur ? '#FFFFFF' : C.muted, fill: cur ? C.text : 'rgba(21,23,28,.06)' });
    x -= w + 8;
  });
  text(E.name, MX, 128, { size:54, w:800, ls:-1.2 });
  text('Checkout redesign · baseline conversion 10% · α 0.05 · power 80%', MX, 170, { size:20, w:500, color:C.muted });
}

// ---------- block contents (local coords 0..BW x 0..h) ----------
function cQuestion(lt){
  alpha(P(lt, .2, .7, eout), () => {
    text('THE QUESTION', 24, 96, { size:12, w:700, font:MONO, color:C.muted, ls:1.5 });
    lines(E.q, 24, 128, 32, { size:25, w:700 });
  });
  [E.h0, E.h1].forEach(([k, f, plain], i) => {
    alpha(P(lt, 1.6 + i*1.2, 2.2 + i*1.2, eout), () => {
      const x = 520, y = 70 + i*48, w = BW - 24 - x;
      card(x, y, w, 40, { fill: i ? 'rgba(47,91,255,.07)' : C.card2, r:10, stroke: i ? 'rgba(47,91,255,.35)' : 'none' });
      text(k, x + 14, y + 26, { size:16, w:800, color: i ? C.B : C.text });
      text(f, x + 52, y + 26, { size:17, w:700, font:MONO, color: i ? C.B : C.text });
      text(plain, x + w - 14, y + 26, { size:14, w:500, color:C.muted, align:'right' });
    });
  });
}

// Normal curves for the estimate B − A (in pp) at sample size n per arm.
function seAt(n){
  if (EPN === 3){ const s = Math.sqrt(2 * P1 * (1 - P1) / n) * 100; return { s0:s, s1:s }; }
  const p2 = P1 + .01, pb = (P1 + p2) / 2;
  return { s0: Math.sqrt(2 * pb * (1 - pb) / n) * 100, s1: Math.sqrt((P1*(1-P1) + p2*(1-p2)) / n) * 100 };
}
function cRule(lt){
  const x0 = 24, x1 = 640, base = 222, X = v => lerp(x0, x1, (v - E.lo) / (E.hi - E.lo));
  const k = P(lt, 4.5, 10.5);
  const n = E.nF * Math.pow(10, -(1 - k));
  const { s0, s1 } = seAt(n);
  const crit = E.h0c + E.z * s0;           // right critical value
  const critL = E.h0c - E.z * s0;          // left (two-sided only)
  const power = Phi((E.h1c - crit) / s1) + (E.tails === 2 ? Phi((critL - E.h1c) / s1) : 0);
  const sF = seAt(E.nF).s0, hK = 105 * sF;  // peak height 105px at the planned n
  const yv = (v, m, s) => base - (hK / s) * Math.exp(-.5 * ((v - m) / s) ** 2);
  const grow0 = P(lt, .5, 1.6, eout), grow1 = P(lt, 2.6, 3.6, eout);

  // axis + ticks
  alpha(P(lt, .2, .5), () => {
    ctx.save(); ctx.strokeStyle = C.line; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, base); ctx.lineTo(x1, base); ctx.stroke(); ctx.restore();
    for (let v = Math.ceil(E.lo * 2) / 2; v <= E.hi + 1e-9; v += .5){
      ctx.save(); ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(X(v), base); ctx.lineTo(X(v), base + 5); ctx.stroke(); ctx.restore();
      const isM = EPN === 3 && Math.abs(v + .5) < 1e-9, key = Math.abs(v) < 1e-9 || isM;
      text(isM ? '−0.5 = −m' : (v > 0 ? '+' : '') + (Math.abs(v) < 1e-9 ? '0' : v.toFixed(1).replace('-', '−')), X(v), base + 20, { size:11, w: key ? 700 : 600, font:MONO, color: key ? C.text : C.dim, align:'center' });
    }
    text('B − A, in percentage points', x1, base + 42, { size:12, w:500, color:C.muted, align:'right' });
  });
  const path = (m, s, g, from, to) => {
    ctx.beginPath(); ctx.moveTo(X(from), base);
    for (let v = from; v <= to + 1e-9; v += .01) ctx.lineTo(X(v), lerp(base, yv(v, m, s), g));
    ctx.lineTo(X(to), base); ctx.closePath();
  };
  const outline = (m, s, g, col, lw) => {
    ctx.save(); ctx.beginPath();
    for (let v = E.lo; v <= E.hi + 1e-9; v += .01){ const y = lerp(base, yv(v, m, s), g); v === E.lo ? ctx.moveTo(X(v), y) : ctx.lineTo(X(v), y); }
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke(); ctx.restore();
  };
  ctx.save(); ctx.beginPath(); ctx.rect(x0, 60, x1 - x0, base - 60); ctx.clip();
  // H1 curve with power area
  if (grow1 > 0){
    ctx.save(); path(E.h1c, s1, grow1, E.lo, E.hi); ctx.fillStyle = 'rgba(47,91,255,.07)'; ctx.fill(); ctx.restore();
    alpha(P(lt, 3.6, 4.2), () => { ctx.save(); path(E.h1c, s1, grow1, crit, E.hi); ctx.fillStyle = 'rgba(47,91,255,.22)'; ctx.fill(); ctx.restore(); });
    outline(E.h1c, s1, grow1, C.B, 2.5);
  }
  // H0 curve with rejection region(s)
  if (grow0 > 0){
    ctx.save(); path(E.h0c, s0, grow0, E.lo, E.hi); ctx.fillStyle = 'rgba(143,137,126,.14)'; ctx.fill(); ctx.restore();
    alpha(P(lt, 1.6, 2.2), () => {
      ctx.save(); path(E.h0c, s0, grow0, crit, E.hi); ctx.fillStyle = 'rgba(21,23,28,.55)'; ctx.fill();
      if (E.tails === 2){ path(E.h0c, s0, grow0, E.lo, critL); ctx.fill(); }
      ctx.restore();
    });
    outline(E.h0c, s0, grow0, C.A, 2.5);
  }
  ctx.restore();
  // critical lines
  alpha(P(lt, 1.6, 2.2), () => {
    const cl = E.tails === 2 ? [critL, crit] : [crit];
    cl.forEach(c => {
      if (X(c) < x0 || X(c) > x1) return;
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = C.text; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(X(c), base); ctx.lineTo(X(c), 82); ctx.stroke(); ctx.restore();
    });
    const lab = EPN === 1 ? 'reject H₀ in either tail (2.5% each)' : EPN === 2 ? 'reject H₀ only on the right (5%)' : 'ship only if the result clears the bar';
    text(lab, clamp(X(crit) + 8, x0, x1 - measure(lab, 13, 600)), 76, { size:13, w:600 });
  });
  // legend
  alpha(P(lt, 1.0, 1.5), () => {
    ctx.save(); ctx.fillStyle = C.A; ctx.fillRect(x0, 256, 18, 4); ctx.restore();
    text(EPN === 3 ? 'if B is exactly at the margin (H₀)' : 'if H₀ is true (no lift)', x0 + 26, 263, { size:12, w:500, color:C.muted });
  });
  alpha(P(lt, 3.0, 3.5), () => {
    const xo = x0 + 26 + measure(EPN === 3 ? 'if B is exactly at the margin (H₀)' : 'if H₀ is true (no lift)', 12) + 24;
    ctx.save(); ctx.fillStyle = C.B; ctx.fillRect(xo, 256, 18, 4); ctx.restore();
    text(E.h1Label, xo + 26, 263, { size:12, w:500, color:C.muted });
  });
  // side panel: n grows, curves narrow, power climbs
  const px = 672, pw = BW - 24 - px;
  alpha(P(lt, 4.0, 4.5, eout), () => {
    card(px, 72, pw, 196, { fill:C.card2, r:14, stroke:'none' });
    text('USERS PER ARM', px + 16, 98, { size:11, w:700, font:MONO, color:C.muted, ls:1.2 });
    text(fmt(n), px + 16, 132, { size:30, w:800 });
    text('POWER', px + 16, 166, { size:11, w:700, font:MONO, color:C.muted, ls:1.2 });
    const pv = Math.min(power, .999);
    text(`${(100 * pv).toFixed(0)}%`, px + 16, 202, { size:30, w:800, color:C.B });
    ctx.save(); rr(px + 16, 214, pw - 32, 8, 4); ctx.fillStyle = '#E3DDD1'; ctx.fill();
    rr(px + 16, 214, (pw - 32) * clamp(pv), 8, 4); ctx.fillStyle = C.B; ctx.fill(); ctx.restore();
    ctx.save(); ctx.strokeStyle = C.text; ctx.lineWidth = 2; const mx = px + 16 + (pw - 32) * .8; ctx.beginPath(); ctx.moveTo(mx, 210); ctx.lineTo(mx, 226); ctx.stroke(); ctx.restore();
    text('target 80%', px + pw - 16, 246, { size:11, w:600, font:MONO, color:C.muted, align:'right' });
    text('more users → narrower curves', px + 16, 260, { size:11, w:500, color:C.muted });
  });
}

function cSize(lt){
  // formula with highlighted term
  let x = 24; const y = 104, fs = 30;
  alpha(P(lt, .3, .9, eout), () => {
    E.formula.forEach(([s, sub, hl]) => {
      const w = measure(s, fs, 700) + (sub ? measure(sub, 15, 600) + 2 : 0);
      if (hl){
        const k = P(lt, 1.2, 1.7, eout);
        alpha(k, () => card(x - 3, y - 30, w + 6, 42, { fill:'rgba(21,23,28,.06)', stroke:C.text, lw:2, r:8 }));
      }
      text(s, x, y, { size:fs, w:700 });
      if (sub) text(sub, x + measure(s, fs, 700) + 1, y + 8, { size:15, w:600, color:C.muted });
      x += w;
    });
  });
  alpha(P(lt, 1.0, 1.5), () => {
    const sig = EPN === 3 ? 'σ² = 2 · 0.10 · 0.90 = 0.18' : 'σ² = p₁(1−p₁) + p₂(1−p₂) ≈ 0.19';
    text(sig, BW - 24, y - 4, { size:14, w:600, font:MONO, color:C.muted, align:'right' });
  });
  let cx = 24;
  E.chips.forEach(([s, hl], i) => {
    const w = measure(s, 13, 600, MONO) + 24;
    alpha(P(lt, 2.0 + i*.4, 2.4 + i*.4, eout), () => chip(s, cx, 128, { size:13, h:28, color: hl ? C.text : C.muted, fill: hl ? '#FFFFFF' : C.card2, stroke: hl ? C.text : null }));
    cx += w + 10;
  });
  const k = P(lt, 4.0, 6.2, eout);
  alpha(P(lt, 3.9, 4.2), () => {
    text(fmt(E.nF * k), 24, 202, { size:54, w:800, ls:-1 });
    const nx = 24 + measure(fmt(E.nF), 54, 800) - 6 + 16;
    text('users per arm', nx, 182, { size:16, w:600 });
    text(`${fmt(2 * E.nF)} users in total`, nx, 202, { size:14, w:500, color:C.muted });
  });
  if (E.vs) alpha(P(lt, 6.4, 6.9, eback), () => {
    const amber = E.vs[1] === 'amber';
    chip(E.vs[0], BW - 24, 168, { size:16, h:36, align:'right', w:700, color: amber ? C.amber : C.text,
      fill: amber ? 'rgba(184,98,0,.12)' : '#FFFFFF', stroke: amber ? 'rgba(184,98,0,.6)' : C.text });
  });
}

function tile(x, y, w, h, label, col, body, a){
  alpha(a, () => {
    card(x, y, w, h, { fill: col === C.amber ? 'rgba(184,98,0,.07)' : C.card2, stroke: col === C.amber ? 'rgba(184,98,0,.45)' : 'none', r:12 });
    text(label, x + 16, y + 24, { size:12, w:700, font:MONO, color:col, ls:1.4 });
    lines(body, x + 16, y + 48, 21, { size:15, w:500 });
  });
}
function cUse(lt){
  const w = (BW - 48 - 16) / 2;
  if (EPN !== 3){
    tile(24, 68, w, 100, 'USE IT WHEN', C.text, E.use, P(lt, .3, .8, eout));
    tile(24 + w + 16, 68, w, 100, '⚠ THE TRAP', C.amber, E.trap, P(lt, 3.5, 4.0, eout));
    return;
  }
  alpha(P(lt, .3, .8, eout), () => {
    card(24, 68, w, 100, { fill:C.card2, r:12, stroke:'none' });
    text('LEVER', 40, 92, { size:11, w:700, font:MONO, color:C.muted, ls:1.2 });
    text('USERS / ARM', 24 + w - 16, 92, { size:11, w:700, font:MONO, color:C.muted, ls:1.2, align:'right' });
  });
  [['Accept a −1 pp margin', 11129], ['Expect a small win (+0.25 pp)', 20004], ['CUPED cuts 30% of variance', 31160]].forEach(([s, v], i) => {
    alpha(P(lt, 1.0 + i*1.1, 1.5 + i*1.1, eout), () => {
      const y = 118 + i*21;
      text(s, 40, y, { size:14, w:600 });
      text(fmt(v), 24 + w - 16, y, { size:14, w:800, font:MONO, align:'right' });
    });
  });
  tile(24 + w + 16, 68, w, 100, '⚠ THE TRAP', C.amber,
    ['Agree the margin before launch and', 'never widen it after. Keep 2–3 real', 'guardrails; just monitor the rest.'], P(lt, 5.0, 5.5, eout));
}

function cScore(lt){
  const rows = [['Two-sided', N2, 1], ['One-sided', N1, 2], ['Do-no-harm', NNI, 3]];
  const bx = 150, bmax = 400;
  rows.forEach(([s, v, ep], i) => {
    const y = 78 + i*32, cur = ep === EPN, seen = ep <= EPN;
    alpha(P(lt, .3 + i*.3, .8 + i*.3, eout), () => {
      text(s, 24, y + 19, { size:15, w: cur ? 800 : 600, color: seen ? C.text : C.dim });
      if (!seen){
        card(bx, y + 3, bmax * .35, 22, { fill:'rgba(0,0,0,0)', stroke:'rgba(140,132,118,.5)', dash:[5, 5], r:6 });
        text(`episode ${ep}`, bx + bmax * .35 + 12, y + 19, { size:13, w:600, font:MONO, color:C.dim });
        return;
      }
      const k = cur ? P(lt, 1.2, 2.6, eout) : 1;
      ctx.save(); rr(bx, y + 3, Math.max(8, bmax * v / NNI * k), 22, 6); ctx.fillStyle = cur ? C.text : C.dim; ctx.fill(); ctx.restore();
      text(fmt(v * k), bx + bmax * v / NNI * k + 12, y + 19, { size:15, w:800, font:MONO, color: cur ? C.text : C.muted });
    });
  });
  alpha(P(lt, 2.8, 3.4, eout), () => {
    const x = 690, w = BW - 24 - x;
    card(x, 70, w, 94, { fill:'#FFFFFF', stroke:C.text, lw:1.5, r:12 });
    lines(E.note, x + 16, 100, 22, { size:15, w:600 });
  });
}

const CONTENT = [cQuestion, cRule, cSize, cUse, cScore];

function block(i, t){
  const b = BLOCKS[i], [s, e] = TIMES[i];
  const appear = P(t, .3 + i*.12, .9 + i*.12, eout);
  if (appear <= 0) return;
  const state = t < s ? 'pending' : t < e ? 'active' : 'done';
  const act = P(t, s - .2, s + .3) * (1 - P(t, e - .2, e + .3));
  alpha(appear, () => {
    ctx.save(); ctx.translate(MX, b.y + (1 - appear) * 14);
    ctx.save();
    ctx.shadowColor = `rgba(21,23,28,${.06 + .10*act})`; ctx.shadowBlur = 26 + 18*act; ctx.shadowOffsetY = 8 + 6*act;
    rr(0, 0, BW, b.h, 20); ctx.fillStyle = C.card; ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.lineWidth = 1.5 + act; ctx.strokeStyle = act > .05 ? `rgba(21,23,28,${.25 + .75*act})` : C.line; ctx.stroke();
    ctx.restore();
    const done = state === 'done', dk = P(t, e, e + .4, eout);
    ctx.save(); ctx.beginPath(); ctx.arc(38, 40, 17, 0, Math.PI*2);
    ctx.fillStyle = done ? 'rgba(15,138,95,.18)' : state === 'active' ? C.text : C.card2; ctx.fill();
    if (done){ ctx.strokeStyle = C.green; ctx.lineWidth = 2; ctx.stroke(); }
    ctx.restore();
    if (done) check(38, 41, 18, C.green, dk, 3);
    else text(String(i + 1).padStart(2, '0'), 38, 41, { size:13, w:700, font:MONO, align:'center', base:'middle', color: state === 'active' ? '#fff' : C.muted });
    text(b.title, 66, 48, { size:24, w:800, color: state === 'pending' ? C.muted : C.text });
    text(b.sub, BW - 24, 46, { size:14, w:500, color: state === 'pending' ? C.dim : C.muted, align:'right' });
    if (state === 'pending'){
      ctx.save(); ctx.strokeStyle = 'rgba(140,132,118,.35)'; ctx.setLineDash([6, 6]); ctx.lineWidth = 1.5;
      rr(24, 70, BW - 48, b.h - 88, 12); ctx.stroke(); ctx.restore();
    } else {
      CONTENT[i](t - s);
    }
    ctx.restore();
  });
}

function footer(t){
  alpha(P(t, 54, 55, eout), () => text(E.next, W/2, 1336, { size:18, w:600, align:'center', color:C.muted }));
}


// ---------- recap (EP 4): the three tests side by side ----------
const RECAP = [
  { name:'Two-sided', q:['Did B change conversion,', 'up or down?'], h1:'B − A ≠ 0', n:N2, h0c:0, z:1.959964, tails:2,
    vs:['reference', C.muted], use:['Either direction matters.', 'The platform default.'], trap:['“Not significant” is', 'not “no harm”.'] },
  { name:'One-sided', q:['Is B better than A?', ''], h1:'B − A > 0', n:N1, h0c:0, z:1.644854, tails:1,
    vs:['21% fewer users', C.text], use:['You ship only if B wins;', 'a drop changes nothing.'], trap:['Pick the direction before', 'launch. Blind to drops.'] },
  { name:'Do-no-harm', q:['Is B no worse than A', 'by more than 0.5 pp?'], h1:'B − A > −0.5 pp', n:NNI, h0c:-.5, z:1.644854, tails:1,
    vs:['3.0× (worst case)', C.amber], use:['B must not hurt: speed,', 'refactors, guardrails.'], trap:['Agree the margin before', 'launch. Never widen it.'] },
];
function recapSe(r){
  if (r.h0c !== 0) return Math.sqrt(2 * P1 * (1 - P1) / r.n) * 100;
  const pb = P1 + .005; return Math.sqrt(2 * pb * (1 - pb) / r.n) * 100;
}
function miniChart(r, x0, x1, base, k){
  const lo = -1.5, hi = 1.5, X = v => lerp(x0, x1, (v - lo) / (hi - lo)), s = recapSe(r);
  const crit = r.h0c + r.z * s, critL = r.h0c - r.z * s, hK = 70 * .2011;
  const y = v => base - (hK / s) * Math.exp(-.5 * ((v - r.h0c) / s) ** 2) * k;
  const area = (a, b) => { ctx.beginPath(); ctx.moveTo(X(a), base); for (let v = a; v <= b + 1e-9; v += .01) ctx.lineTo(X(v), y(v)); ctx.lineTo(X(b), base); ctx.closePath(); };
  ctx.save(); ctx.strokeStyle = C.line; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, base); ctx.lineTo(x1, base); ctx.stroke(); ctx.restore();
  ctx.save(); area(lo, hi); ctx.fillStyle = 'rgba(143,137,126,.14)'; ctx.fill();
  ctx.fillStyle = 'rgba(21,23,28,.6)'; area(crit, hi); ctx.fill(); if (r.tails === 2){ area(lo, critL); ctx.fill(); }
  ctx.beginPath(); for (let v = lo; v <= hi + 1e-9; v += .01) v === lo ? ctx.moveTo(X(v), y(v)) : ctx.lineTo(X(v), y(v));
  ctx.strokeStyle = C.A; ctx.lineWidth = 2.5; ctx.stroke(); ctx.restore();
  ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = C.text; ctx.lineWidth = 1.5;
  (r.tails === 2 ? [critL, crit] : [crit]).forEach(c => { ctx.beginPath(); ctx.moveTo(X(c), base); ctx.lineTo(X(c), base - 84); ctx.stroke(); });
  ctx.restore();
  text('0', X(0), base + 16, { size:11, w:700, font:MONO, align:'center' });
  if (r.h0c) text('−m', X(r.h0c), base + 16, { size:11, w:700, font:MONO, align:'center' });
  text(r.tails === 2 ? 'α split over 2 tails' : r.h0c ? 'clear the margin' : 'all α on the right', x1, base - 90, { size:12, w:600, color:C.muted, align:'right' });
}
function renderRecap(t){
  chip('HYPOTHESIS TESTS · RECAP', MX, 40, { size:15, color:C.text, fill:'rgba(21,23,28,.06)', ls:2, h:30 });
  text('Which test should you run?', MX, 128, { size:54, w:800, ls:-1.2 });
  text('Checkout redesign · baseline conversion 10% · α 0.05 · power 80%', MX, 170, { size:20, w:500, color:C.muted });
  const gap = 18, cw = (BW - 2 * gap) / 3, cy = 204, ch = 650;
  RECAP.forEach((r, i) => {
    const t0 = 1.2 + i * 2.6, a = P(t, t0, t0 + .6, eout), x = MX + i * (cw + gap);
    alpha(a, () => {
      ctx.save(); ctx.translate(x, cy + (1 - a) * 14);
      ctx.save(); ctx.shadowColor = 'rgba(21,23,28,.08)'; ctx.shadowBlur = 26; ctx.shadowOffsetY = 8;
      rr(0, 0, cw, ch, 20); ctx.fillStyle = C.card; ctx.fill(); ctx.restore();
      ctx.save(); rr(0, 0, cw, ch, 20); ctx.strokeStyle = C.line; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore();
      text(`EPISODE ${i + 1}`, 20, 36, { size:11, w:700, font:MONO, color:C.muted, ls:1.4 });
      text(r.name, 20, 70, { size:28, w:800, ls:-.5 });
      lines(r.q, 20, 100, 21, { size:15, w:500, color:C.muted });
      card(20, 132, cw - 40, 36, { fill:'rgba(47,91,255,.07)', stroke:'rgba(47,91,255,.35)', r:10 });
      text('H₁', 34, 156, { size:14, w:800, color:C.B });
      text(r.h1, 64, 156, { size:14, w:700, font:MONO, color:C.B });
      miniChart(r, 20, cw - 20, 288, P(t, t0 + .3, t0 + 1.2, eout));
      text('USERS PER ARM', 20, 340, { size:11, w:700, font:MONO, color:C.muted, ls:1.2 });
      const k = P(t, t0 + .6, t0 + 1.8, eout);
      text(fmt(r.n * k), 20, 388, { size:44, w:800, ls:-1 });
      ctx.save(); rr(20, 402, cw - 40, 10, 5); ctx.fillStyle = C.card2; ctx.fill();
      rr(20, 402, (cw - 40) * r.n / NNI * k, 10, 5); ctx.fillStyle = C.text; ctx.fill(); ctx.restore();
      text(r.vs[0], 20, 436, { size:14, w:700, font:MONO, color:r.vs[1] });
      text('USE WHEN', 20, 476, { size:11, w:700, font:MONO, color:C.text, ls:1.2 });
      lines(r.use, 20, 500, 21, { size:15, w:500 });
      card(12, 548, cw - 24, 86, { fill:'rgba(184,98,0,.07)', stroke:'rgba(184,98,0,.45)', r:12 });
      text('⚠ TRAP', 26, 572, { size:11, w:700, font:MONO, color:C.amber, ls:1.2 });
      lines(r.trap, 26, 596, 21, { size:15, w:500 });
      ctx.restore();
    });
  });
  const gy = 874, gh = 380;
  alpha(P(t, 9.6, 10.2, eout), () => {
    card(MX, gy, BW, gh, { r:20 });
    text('Pick by the decision you will make', MX + 24, gy + 46, { size:24, w:800 });
    text('then size the test for it', MX + BW - 24, gy + 44, { size:14, w:500, color:C.muted, align:'right' });
  });
  [['Any change, up or down, would change the call', 'Two-sided'],
   ['You only ship if B is better', 'One-sided'],
   ['B must not hurt: speed work, refactors, guardrails', 'Do-no-harm']].forEach(([q, ans], i) => {
    const a = P(t, 10.6 + i * 1.8, 11.2 + i * 1.8, eout), y = gy + 80 + i * 66;
    alpha(a, () => {
      card(MX + 24, y, BW - 48, 54, { fill:C.card2, stroke:'none', r:12 });
      text(q, MX + 44, y + 33, { size:17, w:600 });
      ctx.save(); ctx.strokeStyle = C.text; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(MX + 690, y + 27); ctx.lineTo(MX + 690 + 60 * P(t, 10.8 + i * 1.8, 11.6 + i * 1.8), y + 27); ctx.stroke(); ctx.restore();
      chip(ans, MX + BW - 44, y + 12, { size:15, h:30, w:700, align:'right', color:'#FFFFFF', fill:C.text });
    });
  });
  alpha(P(t, 16.4, 17.0, eout), () => {
    const y = gy + 290;
    card(MX + 24, y, BW - 48, 66, { fill:'#FFFFFF', stroke:C.text, lw:1.5, r:12 });
    text('How Spotify combines them: success metrics use a superiority test,', MX + 44, y + 28, { size:16, w:600 });
    text('guardrails use do-no-harm. Ship only if one wins and none harm.', MX + 44, y + 50, { size:16, w:600 });
  });
  alpha(P(t, 18, 19, eout), () => text('MDE 1 pp · do-no-harm margin 0.5 pp · sample sizes from the abtest package', W/2, 1300, { size:15, w:500, align:'center', color:C.muted }));
}

function render(t){
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1;
  background();
  if (EPN === 4){ renderRecap(t); return; }
  header();
  for (let i = 0; i < BLOCKS.length; i++) block(i, t);
  footer(t);
}

// ---------- playback ----------
const RENDER = new URLSearchParams(location.search).has('render');
if (RENDER) document.body.classList.add('render');
window.TOTAL = TOTAL;
window.renderAt = t => render(t);
window.ready = Promise.all(['800','700','600','500'].map(w => document.fonts.load(`${w} 40px Inter`))
  .concat(['700','600','500'].map(w => document.fonts.load(`${w} 20px "JetBrains Mono"`)))).catch(() => {}).then(() => { render(0); return true; });

if (!RENDER){
  const btn = document.getElementById('play'), scrub = document.getElementById('scrub'), tl = document.getElementById('time');
  let playing = true, t = 0, last = null;
  const loop = now => {
    if (last == null) last = now;
    const dt = (now - last) / 1000; last = now;
    if (playing){ t += dt; if (t >= TOTAL) t = 0; }
    render(t); scrub.value = Math.round(t / TOTAL * 1000); tl.textContent = `${t.toFixed(1)}s / ${TOTAL}s`;
    requestAnimationFrame(loop);
  };
  window.ready.then(() => requestAnimationFrame(loop));
  btn.onclick = () => { playing = !playing; btn.textContent = playing ? 'Pause' : 'Play'; };
  cv.onclick = btn.onclick;
  scrub.oninput = () => { t = scrub.value / 1000 * TOTAL; };
}
})();
