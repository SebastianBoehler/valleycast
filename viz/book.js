const WIN = 90;           // s of history in the 3-D view
const HALF_BP = 50;       // 3-D price half-window around the (smoothed) centre of the visible mid range
const NC = 440;           // price columns in the 3-D mesh
const WX = 12;            // world width of the 3-D price window
const KZ = 22 / WIN;      // world units per second along time
const HGT = 1.1;          // world height of typical depth at the window edge
const BACK = 45, FWD = 6; // 2-D time window around the playhead (s)
const FPR = 64, TPF = 18; // book texture: frames per texture row, texels per frame
const PAD = { l: 0, r: 68, t: 12, b: 38 }; // 2-D plot margins (CSS px)

// ---------------------------------------------------------------- data loading
function loadScript(src) {
  return new Promise(res => { const s = document.createElement('script'); s.src = src; s.onload = s.onerror = res; document.head.append(s); });
}
async function inflate(b64) {
  const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const stream = new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
// Decode format-2 book frames into an RGBA float texture: per frame 17 knot texels
// (bidP, bidCum, askP, askCum) + 1 header texel (mid, bid0, ask0, 0); prices relative to price_base.
async function decodeBook(S, THREE) {
  const B = S.book, N = S.n_frames, K = B.knots;
  const bytes = await inflate(B.data);
  const u = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
  for (let c = 0; c < 4 * K; c++) { let a = 0; const o = c * N; for (let i = 0; i < N; i++) { a = (a + u[o + i]) & 0xffff; u[o + i] = a; } }
  const tick = B.price_tick, c0 = B.cum_c0, L = B.cum_log_range / 65535;
  const rows = Math.ceil(N / FPR), W = FPR * TPF, tex = new Float32Array(W * rows * 4);
  const mid = new Float64Array(N), bid = new Float64Array(N), ask = new Float64Array(N);
  for (let f = 0; f < N; f++) {
    const base = ((f / FPR | 0) * W + (f % FPR) * TPF) * 4;
    for (let k = 0; k < K; k++) {
      const o = base + k * 4;
      tex[o] = u[k * N + f] * tick;                                  // bid price
      tex[o + 2] = u[(K + k) * N + f] * tick;                        // ask price
      tex[o + 1] = c0 * Math.expm1(u[(2 * K + k) * N + f] * L);      // bid cum
      tex[o + 3] = c0 * Math.expm1(u[(3 * K + k) * N + f] * L);      // ask cum
    }
    bid[f] = tex[base]; ask[f] = tex[base + 2]; mid[f] = (bid[f] + ask[f]) / 2;
    const h = base + 17 * 4; tex[h] = mid[f]; tex[h + 1] = bid[f]; tex[h + 2] = ask[f];
  }
  const t = new THREE.DataTexture(tex, W, rows, THREE.RGBAFormat, THREE.FloatType);
  t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; t.needsUpdate = true;
  return { tex, texture: t, mid, bid, ask, N, W };
}
// CPU twin of the GLSL depth function (used for normalisation only): cumulative depth at relative price p.
function depthCPU(BK, f, p) {
  const base = ((f / FPR | 0) * BK.W + (f % FPR) * TPF) * 4, T = BK.tex;
  if (p >= BK.ask[f]) {
    let pp = BK.ask[f], pc = 0;
    for (let k = 0; k < 17; k++) { const P = T[base + k * 4 + 2], Cc = T[base + k * 4 + 3]; if (p < P) return pc + (Cc - pc) * (p - pp) / Math.max(P - pp, 1e-4); pp = P; pc = Cc; }
    return pc;
  }
  if (p <= BK.bid[f]) {
    let pp = BK.bid[f], pc = 0;
    for (let k = 0; k < 17; k++) { const P = T[base + k * 4], Cc = T[base + k * 4 + 1]; if (p > P) return pc + (Cc - pc) * (pp - p) / Math.max(pp - P, 1e-4); pp = P; pc = Cc; }
    return pc;
  }
  return 0;
}
// Median cumulative depth at distance δ (USD) beyond the touch, both sides pooled: sets colour/height scales.
function depthProfile(BK) {
  const prof = new Float32Array(401), vals = [];
  for (let dd = 0; dd <= 400; dd++) {
    vals.length = 0;
    for (let f = 0; f < BK.N; f += 25) { vals.push(depthCPU(BK, f, BK.ask[f] + dd * 0.5), depthCPU(BK, f, BK.bid[f] - dd * 0.5)); }
    vals.sort((a, b) => a - b); prof[dd] = vals[vals.length >> 1];
  }
  return d => prof[Math.max(0, Math.min(400, Math.round(d / 0.5)))] || 1e-3;
}

// ---------------------------------------------------------------- state
const st = { t: 0, playing: false, revealed: false, speed: 4, show: 0, revealAnim: 0, midS: 0, lo2: 0, hi2: 1, ease: null };
let dirty = true;
const fc = sec => { const q = S.forecasts_bp[model]?.[sec]; return q && q.every(Number.isFinite) ? q : null; };
const fAt = t => Math.max(0, Math.min(BK.N - 1, Math.floor(t / dt + 1e-6)));
const pAbs = p => p + S.book.price_base;
const tMax = () => S.length - 1;
const isPaused = () => !st.playing && !st.ease;
const pausedSec = () => isPaused() ? Math.round(st.t) : -1;

function niceStep(x) { const e = Math.pow(10, Math.floor(Math.log10(x))), f = x / e; return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e; }
let S, BK, dt, model, modelKeys, profile;
const $ = id => document.getElementById(id);
const C = {bg:'#0c1015', muted:'#a7b3bf', mid:'#edf1f5', bid:'#84dbcf', ask:'#ffcd88', fan:'#c4a4ff', real:'#f8fbff'};
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const UH = {};
let R2;
