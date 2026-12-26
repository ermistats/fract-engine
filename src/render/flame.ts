/**
 * Flame: a fractal flame IFS (Draves & Reckase), drawn with Canvas2D.
 * Renderer contract: ./registry.ts.
 *
 * How it draws
 *  - Chaos game: a point jumps through randomly chosen maps, each an affine map followed by a blend
 *    of non-linear variations. Every landing is added to a Float32 histogram (hit count and colour
 *    sum) at a reduced "render scale", and the histogram is tone-mapped flat onto the palette
 *    background with a log-density curve. One reused ImageData; drafts are scaled up smoothly.
 *  - Per song (flameSignature, cached per Analysis and seeded from the music, never the id):
 *    3–5 maps (complexity), 1–5-fold rotational symmetry (tempo), the variation blend (timbre,
 *    energy, texture) and a fit (centre and radius from probe points). Each map leans on one or
 *    two variations drawn from the blend (an even five-way mix in every map reads as mush, and
 *    spherical everywhere punches the same hole in every flame). Up to six candidate map sets are
 *    drawn from the same seeded stream and the best-filled attractor is kept, so no song gets a
 *    degenerate speck, dust or a solid blob.
 *  - Live: loudness swells the maps and the exposure, brightness counter-rotates neighbouring maps
 *    (the flame twists), texture trades sinusoidal for swirl, a beat makes the old density fade
 *    fast so the new shape strikes and kicks the scale, and the phase slowly turns the whole flame.
 *  - Progressive: while things move, the histogram decays (a moving long exposure). When still,
 *    points accumulate over several frames until about 1.4 per histogram pixel have landed in
 *    view (≤ ~2.5M at home; zoomed views iterate longer, capped), then draw() stops asking for
 *    frames. `still: true` finishes in one call; thumbnails use a fixed, deterministic count.
 *    Decay costs nothing per pixel: new points are added with weight 1/gain, and the gain
 *    shrinks instead (renormalised now and then). The tone map is relative to the density, so
 *    the gain cancels out.
 */
import type { Analysis } from '../core/types.ts';
import { hashString, pingPong, type Palette } from '../core/palettes.ts';
import { complexityOf } from '../core/derive.ts';
import { profileOf, type FrameState } from './frameState.ts';
import { juliaSignature } from './julia.ts';
import type { Canvas2DTarget, DrawParams, FractalRenderer, SongContext, StyleImpl } from './registry.ts';

// ─── per-song signature ───────────────────────────────────────────────────────

/** Variation slots, in this order everywhere: linear, sinusoidal, spherical, swirl, horseshoe. */
const NV = 5;
const V_SIN = 1, V_SPH = 2, V_SWIRL = 3;

interface FlameMap {
  theta: number;
  s: number;
  /** Second axis scale relative to s. */
  aspect: number;
  shear: number;
  tx: number;
  ty: number;
  weight: number;
  /** Colour index (0..1) this map pulls the point's colour towards. */
  color: number;
  /** Variation blend (sums to 1). */
  v: Float64Array;
}

export interface FlameSignature {
  /** Number of real maps (3..5) and rotational symmetry order (1..5). */
  n: number;
  sym: number;
  maps: FlameMap[];
  /** Total weight of the real maps (the symmetry maps share the same total). */
  weightSum: number;
  /** Palette phase (shared with the Julia signature, so a song keeps its colour across styles). */
  hue: number;
  /** Portrait fit in flame space: centre and radius that hold ~97% of the points. */
  fit: Fit;
  /** Seed for the chaos game RNG (deterministic portraits). */
  seed: number;
}

interface Fit {
  cx: number;
  cy: number;
  r: number;
}

const TAU = Math.PI * 2;
const norm = (v: number, lo: number, hi: number) => Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
const zc = (z: number) => Math.max(-2, Math.min(2, z));
const BRIGHT_LO = 600, BRIGHT_HI = 4200;

function mulberry32(a: number): () => number {
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const sigCache = new WeakMap<Analysis, FlameSignature>();

/** The song's flame: maps, symmetry, blend and fit. Pure function of the music; cached. */
export function flameSignature(analysis: Analysis): FlameSignature {
  const hit = sigCache.get(analysis);
  if (hit) return hit;
  const st = analysis.stats;
  const prof = profileOf(analysis);
  const fdRaw = complexityOf(analysis);
  const fd = Number.isFinite(fdRaw) ? fdRaw : 1.5;
  const b = norm(Math.log2(Math.max(50, st.brightness || 0)), Math.log2(BRIGHT_LO), Math.log2(BRIGHT_HI));
  const fdN = norm(fd, 1.3, 1.75);
  const tempo = norm(st.bpm || 0, 70, 160);
  const e = Math.max(0, Math.min(1, st.energy || 0));
  const mT = Math.max(0, Math.min(1, prof.meanTex));
  const seed = hashString([
    Math.round((st.bpm || 0) * 10), Math.round(st.brightness || 0), Math.round(fd * 1000),
    Math.round(prof.meanAmp * 1000), Math.round(prof.meanTex * 1000),
  ].join('|'));
  const rng = mulberry32(seed);
  const n = 3 + Math.round(2 * fdN);
  const sym = 1 + Math.round(4 * tempo);
  const blend = [0.35 * (1 - b), 0.2 + 0.5 * b, 0.15 + 0.5 * e, 0.1 + 0.6 * mT, 0.3 * (1 - e)];
  // the lead variation of a map: spherical leads less often (it throws a haze of far points)
  const leadW = blend.map((w, k) => (k === V_SPH ? 0.35 * w : w));
  const leadSum = leadW.reduce((a, x) => a + x, 0);
  const pick = (w: number[], u: number) => {
    let x = u * leadSum;
    for (let k = 0; k < NV; k++) { x -= w[k]; if (x < 0) return k; }
    return NV - 1;
  };

  const makeMaps = (): FlameMap[] => {
    const maps: FlameMap[] = [];
    for (let i = 0; i < n; i++) {
      const theta = (TAU * i) / n + 0.6 * rng() + 0.9 * b;
      const s = 0.42 + 0.22 * rng() + 0.1 * e;
      const aspect = 0.8 + 0.4 * rng();
      const shear = 0.3 * (rng() - 0.5);
      const tr = 0.35 + 0.45 * rng();
      const ta = TAU * rng();
      const weight = 0.5 + rng();
      // each map leans on one variation drawn from the song's blend (an even five-way mix of
      // every variation in every map reads as mush), over a little of the whole blend
      const v = new Float64Array(NV);
      const lead = pick(leadW, rng()), second = pick(leadW, rng());
      for (let k = 0; k < NV; k++) v[k] = k === V_SPH ? 0 : 0.2 * (leadW[k] / leadSum) * (1 + 0.3 * (rng() - 0.5));
      v[lead] += 0.55;
      v[second] += 0.25;
      let sum = 0;
      for (let k = 0; k < NV; k++) sum += v[k];
      for (let k = 0; k < NV; k++) v[k] /= sum;
      maps.push({ theta, s, aspect, shear, tx: tr * Math.cos(ta), ty: tr * Math.sin(ta), weight, color: n > 1 ? i / (n - 1) : 0, v });
    }
    return maps;
  };

  // best of six candidates (all from the same seeded stream): a well-filled, bounded attractor
  let best: FlameMap[] | null = null;
  let bestScore = -Infinity;
  const game = new ChaosGame();
  for (let k = 0; k < 6; k++) {
    const maps = makeMaps();
    const draft: FlameSignature = { n, sym, maps, weightSum: sumW(maps), hue: 0, fit: { cx: 0, cy: 0, r: 1 }, seed };
    game.load(draft, null);
    const score = game.score(seed ^ (k * 0x9e3779b1), 8000);
    if (score > bestScore) { bestScore = score; best = maps; }
    if (score > -0.04) break; // good enough: keep the earliest (the "intended" one)
  }
  const maps = best!;
  const sig: FlameSignature = {
    n, sym, maps, weightSum: sumW(maps), hue: juliaSignature(analysis).hue, fit: { cx: 0, cy: 0, r: 1 }, seed,
  };
  game.load(sig, null);
  sig.fit = game.probeFit(seed, 20000) ?? { cx: 0, cy: 0, r: 1 };
  sigCache.set(analysis, sig);
  return sig;
}

/** Coarse character of live sound for the Flame: tempo, brightness and complexity bins. */
function liveFlameKey(analysis: Analysis): string {
  const st = analysis.stats;
  return [
    Math.round((st.bpm || 0) / 8),
    Math.round(Math.log2(Math.max(50, st.brightness || 0)) * 3),
    Math.round((Number.isFinite(st.complexity) ? st.complexity : 1.5) * 12),
  ].join('|');
}

function sumW(maps: FlameMap[]) {
  let s = 0;
  for (const m of maps) s += m.weight;
  return s;
}

// ─── live parameters ──────────────────────────────────────────────────────────

/** The music's live state in per-song spread units (all 0 for the portrait). */
interface LiveZ {
  za: number;
  zf: number;
  zt: number;
}

function liveZ(fs: FrameState): LiveZ {
  if (fs.time === null) return { za: 0, zf: 0, zt: 0 };
  const pr = fs.profile;
  return {
    za: zc((fs.amp - pr.meanAmp) / pr.ampSpread),
    zf: zc((fs.freq - pr.meanFreq) / pr.freqSpread),
    zt: zc((fs.tex - pr.meanTex) / pr.texSpread),
  };
}

/** Coefficients per map: a b c d e f, 5 variation weights, colour, symmetry flag. */
const STRIDE = 13;
const BIG = 1e6;
const TABLE = 1024;
/** The fit radius holds this share of the points (the faint outer haze may leave the frame). */
const FIT_Q = 0.94;
/** World radius (frame half-sides) the fit radius is drawn at: a quiet margin around the flame. */
const FIT_WORLD = 0.8;
/** A probe cell reads as part of the flame at this share of the density-weighted mean cell count. */
const VIS_REL = 0.25;
/** While playing the visible flame may grow to this radius (frame half-sides) before the fit catches up. */
const LIVE_MAX_WORLD = 1.1;

/**
 * The chaos game: map coefficients, a weighted selection table, and the orbit state (kept across
 * calls so progressive accumulation is independent of how the work is split into frames).
 */
class ChaosGame {
  coef = new Float64Array(STRIDE * 10);
  table = new Uint8Array(TABLE);
  count = 0;
  // orbit state
  x = 0;
  y = 0;
  c = 0;
  rng = 1;
  left = 0;
  skip = 0;
  /** The points of the last probeFit (reused by score). */
  private probed: { pts: Float32Array; got: number } | null = null;

  /** Build the maps for `sig` under the live state `z` (null = portrait). */
  load(sig: FlameSignature, z: LiveZ | null): void {
    const za = z ? Math.tanh(z.za) : 0, zf = z ? z.zf : 0, zt = z ? Math.tanh(z.zt) : 0;
    const total = sig.n + sig.sym - 1;
    if (this.coef.length < total * STRIDE) this.coef = new Float64Array(total * STRIDE);
    const C = this.coef;
    const weights: number[] = [];
    for (let i = 0; i < sig.n; i++) {
      const m = sig.maps[i];
      const th = m.theta + 0.12 * zf * (i % 2 ? -1 : 1);
      const s = m.s * (1 + 0.1 * za);
      const s2 = s * m.aspect;
      const cs = Math.cos(th), sn = Math.sin(th);
      const o = i * STRIDE;
      C[o] = cs * s; C[o + 1] = cs * s * m.shear - sn * s2; C[o + 2] = m.tx;
      C[o + 3] = sn * s; C[o + 4] = sn * s * m.shear + cs * s2; C[o + 5] = m.ty;
      // texture: more swirl, less sinusoidal (renormalised)
      let sum = 0;
      for (let k = 0; k < NV; k++) {
        let w = m.v[k];
        if (k === V_SWIRL) w += 0.15 * zt;
        else if (k === V_SIN) w -= 0.1 * zt;
        w = Math.max(0, w);
        C[o + 6 + k] = w;
        sum += w;
      }
      for (let k = 0; k < NV; k++) C[o + 6 + k] /= sum || 1;
      C[o + 11] = m.color;
      C[o + 12] = 0;
      weights.push(m.weight);
    }
    // flam3-style symmetry: pure rotations by 2πk/S, colour speed 0, same total weight as the maps
    for (let k = 1; k < sig.sym; k++) {
      const a = (TAU * k) / sig.sym;
      const o = (sig.n + k - 1) * STRIDE;
      C[o] = Math.cos(a); C[o + 1] = -Math.sin(a); C[o + 2] = 0;
      C[o + 3] = Math.sin(a); C[o + 4] = Math.cos(a); C[o + 5] = 0;
      for (let v = 0; v < NV; v++) C[o + 6 + v] = v === 0 ? 1 : 0;
      C[o + 11] = 0;
      C[o + 12] = 1;
      weights.push(sig.weightSum / (sig.sym - 1));
    }
    this.count = total;
    // weighted selection table
    let wsum = 0;
    for (const w of weights) wsum += w;
    let acc = 0, j = 0;
    for (let i = 0; i < total; i++) {
      acc += weights[i] / wsum;
      const end = i === total - 1 ? TABLE : Math.round(acc * TABLE);
      for (; j < end; j++) this.table[j] = i;
    }
  }

  /** Restart the orbit from a seeded state (deterministic accumulation from here on). */
  reseed(seed: number): void {
    this.rng = (seed | 0) || 0x2545f491;
    this.left = 0;
  }

  /**
   * Iterate `n` points. Each landing (after the warm-up) goes through the affine projection
   * (P0..P5, flame space → histogram px) into the histogram with weight `inc`, or into `sink`
   * (raw flame-space points) when given. Returns the number of points that landed inside.
   */
  run(
    n: number, cnt: Float32Array | null, col: Float32Array | null, W: number, H: number,
    P0: number, P1: number, P2: number, P3: number, P4: number, P5: number, inc: number,
    sink?: Float32Array,
  ): number {
    const C = this.coef, T = this.table;
    let s = this.rng, x = this.x, y = this.y, c = this.c, left = this.left, skip = this.skip;
    let hits = 0, si = 0;
    for (let i = 0; i < n; i++) {
      if (--left <= 0) {
        // restart every 10k points (and after an escape), skip the first 20 iterations
        s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
        x = ((s >>> 0) / 4294967296) * 2 - 1;
        s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
        y = ((s >>> 0) / 4294967296) * 2 - 1;
        s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
        c = (s >>> 0) / 4294967296;
        left = 10000;
        skip = 20;
      }
      s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
      const o = T[s & (TABLE - 1)] * STRIDE;
      const ax = C[o] * x + C[o + 1] * y + C[o + 2];
      const ay = C[o + 3] * x + C[o + 4] * y + C[o + 5];
      let nx: number, ny: number;
      if (C[o + 12] !== 0) {
        nx = ax; ny = ay; // symmetry: a pure rotation, colour unchanged
      } else {
        const r2 = ax * ax + ay * ay + 1e-9;
        const wl = C[o + 6], ws = C[o + 7], wp = C[o + 8], ww = C[o + 9], wh = C[o + 10];
        nx = wl * ax; ny = wl * ay;
        if (ws !== 0) { nx += ws * Math.sin(ax); ny += ws * Math.sin(ay); }
        if (wp !== 0) { const k = wp / r2; nx += k * ax; ny += k * ay; }
        if (ww !== 0) {
          const sn = Math.sin(r2), cs = Math.cos(r2);
          nx += ww * (ax * sn - ay * cs); ny += ww * (ax * cs + ay * sn);
        }
        if (wh !== 0) { const k = wh / Math.sqrt(r2); nx += k * (ax - ay) * (ax + ay); ny += k * 2 * ax * ay; }
        c = (c + C[o + 11]) * 0.5;
      }
      // NaN fails both comparisons: an escaped orbit restarts
      if (!(nx > -BIG && nx < BIG && ny > -BIG && ny < BIG)) { left = 0; continue; }
      x = nx; y = ny;
      if (skip > 0) { skip--; continue; }
      if (sink) {
        if (si + 3 <= sink.length) { sink[si++] = x; sink[si++] = y; sink[si++] = c; }
        continue;
      }
      const px = P0 * x + P1 * y + P2;
      const py = P3 * x + P4 * y + P5;
      if (px >= 0 && px < W && py >= 0 && py < H) {
        const idx = (py | 0) * W + (px | 0);
        cnt![idx] += inc;
        col![idx] += c * inc;
        hits++;
      }
    }
    this.rng = s; this.x = x; this.y = y; this.c = c; this.left = left; this.skip = skip;
    return sink ? si / 3 : hits;
  }

  /** Centre and radius that frame `n` probe points (null: the orbit escapes or collapses). */
  probeFit(seed: number, n: number): Fit | null {
    const pts = new Float32Array(n * 3);
    this.reseed(seed);
    const got = this.run(n, null, null, 0, 0, 0, 0, 0, 0, 0, 0, 0, pts);
    this.probed = { pts, got };
    if (got < n * 0.25) return null;
    const xs = new Float32Array(got), ys = new Float32Array(got);
    for (let i = 0; i < got; i++) { xs[i] = pts[i * 3]; ys[i] = pts[i * 3 + 1]; }
    const sx = Float32Array.from(xs).sort(), sy = Float32Array.from(ys).sort();
    const q = (a: Float32Array, f: number) => a[Math.min(a.length - 1, Math.floor(a.length * f))];
    // centre: between the box (2nd–98th percentile) and the median, so lopsided shapes sit centred
    const cx = 0.5 * ((q(sx, 0.02) + q(sx, 0.98)) / 2) + 0.5 * q(sx, 0.5);
    const cy = 0.5 * ((q(sy, 0.02) + q(sy, 0.98)) / 2) + 0.5 * q(sy, 0.5);
    const d = new Float32Array(got);
    for (let i = 0; i < got; i++) d[i] = Math.hypot(xs[i] - cx, ys[i] - cy);
    d.sort();
    // radius: what reads as the flame. The tone map shows a pixel at density x (relative to the
    // density-weighted mean) with alpha ~ log(1 + 1.6x); below ~¼ of that mean it is a faint haze.
    // So: the points in cells at least VIS_REL of the density-weighted mean cell count (98% of
    // them). A tight bright core with a wide invisible halo then frames the core (not a speck in
    // an empty card), and a soft hazy flame frames its visible haze (not cropped at the edges).
    const R0 = q(d, 0.99) || 1;
    const G = 48;
    const grid = new Uint16Array(G * G);
    const cell = new Int32Array(got);
    let inGrid = 0;
    for (let i = 0; i < got; i++) {
      const gx = Math.floor(((xs[i] - cx) / R0 * 0.5 + 0.5) * G), gy = Math.floor(((ys[i] - cy) / R0 * 0.5 + 0.5) * G);
      if (gx < 0 || gy < 0 || gx >= G || gy >= G) { cell[i] = -1; continue; }
      const k = gy * G + gx;
      cell[i] = k;
      grid[k]++;
      inGrid++;
    }
    let s2 = 0;
    for (let k = 0; k < grid.length; k++) s2 += grid[k] * grid[k];
    const th = Math.max(2, VIS_REL * (s2 / Math.max(1, inGrid)));
    const dd = new Float32Array(got);
    let m = 0;
    for (let i = 0; i < got; i++) if (cell[i] >= 0 && grid[cell[i]] >= th) dd[m++] = Math.hypot(xs[i] - cx, ys[i] - cy);
    const dense = dd.subarray(0, m).sort();
    const r = m > 50 ? q(dense, 0.98) : q(d, FIT_Q);
    if (!(r > 1e-4 && r < 1e4) || !Number.isFinite(cx) || !Number.isFinite(cy)) return null;
    return { cx, cy, r };
  }

  /**
   * How good the attractor looks, ≤ 0 (0 = ideal), on a 40×40 grid over the fitted disc: about 40%
   * of the disc should be inked (≥ 2 hits; a speck, dust or a thin curve scores low, a solid blob
   * too), no handful of cells should hold most of the points, and orbits should not escape.
   */
  score(seed: number, n: number): number {
    const fit = this.probeFit(seed, n);
    if (!fit || !this.probed) return -10;
    const { pts, got } = this.probed;
    const G = 40;
    const grid = new Uint16Array(G * G);
    let inside = 0;
    for (let i = 0; i < got; i++) {
      const gx = Math.floor(((pts[i * 3] - fit.cx) / fit.r * 0.5 + 0.5) * G);
      const gy = Math.floor(((pts[i * 3 + 1] - fit.cy) / fit.r * 0.5 + 0.5) * G);
      if (gx < 0 || gy < 0 || gx >= G || gy >= G) continue;
      inside++;
      grid[gy * G + gx]++;
    }
    // inked = cells the tone map shows (see probeFit), not merely hit: a dusting of lone points
    // over the disc reads as empty
    let s2 = 0;
    for (let i = 0; i < grid.length; i++) s2 += grid[i] * grid[i];
    const th = Math.max(2, VIS_REL * (s2 / Math.max(1, inside)));
    let inked = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] >= th) inked++;
    const sorted = Uint16Array.from(grid).sort();
    let top = 0;
    for (let i = grid.length - 32; i < grid.length; i++) top += sorted[i];
    const fill = inked / (Math.PI * (G / 2) * (G / 2));
    const conc = inside ? top / inside : 1;
    const escaped = 1 - got / n;
    // sparse dust (< 15 % of the disc inked) or a solid blob (> 70 %) is rejected outright
    const reject = fill < 0.15 || fill > 0.7 ? 1 : 0;
    return -reject - Math.abs(fill - 0.4) - Math.max(0, conc - 0.25) - 0.5 * escaped - (inside < got * 0.8 ? 0.2 : 0);
  }
}

// ─── tone mapping ─────────────────────────────────────────────────────────────

const COLS = 64;
const ALPHAS = 128;
const XLUT = 1024;
/** Density (relative to the density-weighted mean) at which a pixel is fully inked. */
const X_SAT = 7;
const GAMMA_TOE = 0.18;

class ToneMap {
  /** Packed RGBA (little-endian) for [colour index × alpha index]. */
  lut = new Uint32Array(COLS * ALPHAS);
  /** Relative density → alpha index (log-density curve with gamma 2.2). */
  alpha = new Uint8Array(XLUT);
  bg = 0;
  private key = '';

  update(pal: Palette, hue: number, exposure: number): void {
    const key = `${pal.id}|${hue.toFixed(4)}|${exposure.toFixed(3)}`;
    if (key === this.key) return;
    this.key = key;
    const [br, bgc, bb] = pal.bg;
    const top = pal.rgb(1);
    const pack = (r: number, g: number, b: number) =>
      (255 << 24) | (Math.round(Math.max(0, Math.min(1, b)) * 255) << 16) |
      (Math.round(Math.max(0, Math.min(1, g)) * 255) << 8) | Math.round(Math.max(0, Math.min(1, r)) * 255);
    this.bg = pack(br, bgc, bb) >>> 0;
    for (let ci = 0; ci < COLS; ci++) {
      // structural colour: the map history picks a ramp position, kept clear of the background end
      const t = 0.3 + 0.7 * pingPong(hue + 0.85 * (ci / (COLS - 1)));
      const [cr, cg, cb] = pal.rgb(t);
      for (let ai = 0; ai < ALPHAS; ai++) {
        const a = ai / (ALPHAS - 1);
        // the densest cores saturate towards the last stop (ink on Paper, bone on Ink)
        const h = a <= 0.8 ? 0 : 0.45 * ((a - 0.8) / 0.2) ** 2;
        const r = cr + (top[0] - cr) * h, g = cg + (top[1] - cg) * h, b = cb + (top[2] - cb) * h;
        this.lut[ci * ALPHAS + ai] = pack(br + (r - br) * a, bgc + (g - bgc) * a, bb + (b - bb) * a) >>> 0;
      }
    }
    const k = 1.6 * exposure;
    const den = Math.log1p(k * X_SAT);
    for (let i = 0; i < XLUT; i++) {
      const x = (i / (XLUT - 1)) * X_SAT;
      const a = Math.min(1, Math.log1p(k * x) / den);
      // gamma 2.2 with a soft toe (cf. flam3's gamma threshold): lone sparse hits stay faint
      // instead of reading as a starfield; structure above the toe keeps the full curve
      const g = a < GAMMA_TOE ? Math.pow(GAMMA_TOE, 1 / 2.2) * (a / GAMMA_TOE) ** 3 : Math.pow(a, 1 / 2.2);
      this.alpha[i] = Math.round(g * (ALPHAS - 1));
    }
  }
}

// ─── the renderer ─────────────────────────────────────────────────────────────

/** Points to accumulate for a finished still image of `px` histogram pixels. */
function stillPoints(px: number, purpose: DrawParams['purpose']): number {
  if (purpose === 'thumbnail') return Math.round(Math.max(300_000, Math.min(900_000, px * 3.6)));
  return Math.round(Math.max(600_000, Math.min(3_000_000, px * 1.6)));
}

/** Iterations a still image may spend looking for points in view (deep zooms into sparse areas). */
const MAX_ITERATIONS = 24_000_000;
/** Largest histogram (px) for drafts and for still frames: memory and tone-map cost. */
const MAX_DRAFT_PX = 1_100_000;
const MAX_FULL_PX = 3_200_000;
/** Per-second fade of the histogram while the music moves it: 0.86 per 60 Hz frame, 0.60 on a full beat. */
const FADE_CALM = -Math.log(0.86) * 60;
const FADE_BEAT = -Math.log(0.6) * 60;

class FlameRenderer implements FractalRenderer {
  private readonly ctx: CanvasRenderingContext2D;
  private sig: FlameSignature | null = null;
  private analysis: Analysis | null = null;
  // live sound: the flame's character key (see liveFlameKey) and a candidate waiting to be adopted
  private liveKey = '';
  private pendingKey = '';
  private pendingCount = 0;
  private game = new ChaosGame();
  private tone = new ToneMap();
  // histogram
  private hw = 0;
  private hh = 0;
  private cnt = new Float32Array(0);
  private col = new Float32Array(0);
  private gain = 1;
  /** Points iterated / landed in view since the last clear (decayed with the histogram). */
  private total = 0;
  private hits = 0;
  private image: ImageData | null = null;
  private blit: HTMLCanvasElement | null = null;
  private blitCtx: CanvasRenderingContext2D | null = null;
  // change tracking
  private geoKey = '';
  private parKey = '';
  private lastNow = 0;
  /** Live fit (eased towards probes of the live attractor while playing). */
  private fit: Fit = { cx: 0, cy: 0, r: 1 };
  private fitTarget: Fit = { cx: 0, cy: 0, r: 1 };
  private fitFrames = 0;
  private probe = new ChaosGame();
  // adaptive cost
  private nsPerPoint = 60;
  private draftScale = 0.625;
  private draftCost = 0;
  private lastScaleChange = 0;
  private disposed = false;

  constructor(ctx: CanvasRenderingContext2D) {
    this.ctx = ctx;
  }

  setSong(song: SongContext): void {
    if (song.analysis === this.analysis && this.sig) return;
    if (song.live && this.sig) {
      // Live sound: a new snapshot every 0.5 s. The seeded maps would re-roll on every small drift
      // of the stats, so the flame is kept until its coarse character (tempo, brightness,
      // complexity) has changed for 10 snapshots in a row (a new track), then it eases to the new one.
      this.analysis = song.analysis;
      const key = liveFlameKey(song.analysis);
      if (key === this.liveKey) { this.pendingKey = ''; return; }
      if (key !== this.pendingKey) { this.pendingKey = key; this.pendingCount = 0; }
      if (++this.pendingCount < 10) return;
      this.liveKey = key;
      this.pendingKey = '';
      this.sig = flameSignature(song.analysis);
      this.fitTarget = { ...this.sig.fit };
      this.geoKey = '';
      this.parKey = '';
      return;
    }
    this.liveKey = song.live ? liveFlameKey(song.analysis) : '';
    this.pendingKey = '';
    this.analysis = song.analysis;
    this.sig = flameSignature(song.analysis);
    this.fit = { ...this.sig.fit };
    this.fitTarget = { ...this.sig.fit };
    this.geoKey = '';
    this.parKey = '';
  }

  draw(p: DrawParams): boolean {
    if (this.disposed) return false;
    const t0 = performance.now();
    const fs = p.fs;
    if (!this.sig || this.analysis !== fs.analysis) this.setSong({ analysis: fs.analysis } as SongContext);
    const sig = this.sig!;
    const portrait = fs.time === null;
    const z = liveZ(fs);
    const dt = this.lastNow ? Math.min(0.1, Math.max(0, (t0 - this.lastNow) / 1000)) : 1 / 60;
    this.lastNow = t0;

    // ── histogram resolution ──
    const { width: W, height: H } = p;
    // DPR capped at 1.5 (thumbnails: the canvas as given)
    const dprCap = p.purpose === 'thumbnail' ? 1 : Math.min(1, 1.5 / Math.max(p.dpr, 1e-3));
    const draft = !p.still && p.quality === 'draft';
    let hs = draft ? dprCap * (p.purpose === 'preview' ? 0.75 : this.draftScale) : dprCap;
    const maxPx = draft ? MAX_DRAFT_PX : MAX_FULL_PX;
    if (W * H * hs * hs > maxPx) hs = Math.sqrt(maxPx / (W * H));
    const hw = Math.max(1, Math.round(W * hs)), hh = Math.max(1, Math.round(H * hs));

    // ── maps and fit for this frame ──
    this.game.load(sig, portrait ? null : z);
    if (portrait) {
      this.fit = { ...sig.fit };
      this.fitTarget = { ...sig.fit };
    } else if (p.still) {
      // a one-call snapshot of a playing moment: frame that moment's attractor directly
      this.probe.load(sig, z);
      const f = this.probe.probeFit(sig.seed ^ 0x51ed27, 3000);
      if (f) {
        const r = Math.max(sig.fit.r * 0.5, Math.min(sig.fit.r * 2.2, f.r));
        this.fit = { cx: f.cx, cy: f.cy, r };
        this.fitTarget = { ...this.fit };
      }
    } else if (draft) {
      // keep the flame in frame as the music reshapes it, slowly enough that the swell still shows
      if (++this.fitFrames >= 8) {
        this.fitFrames = 0;
        this.probe.load(sig, z);
        const f = this.probe.probeFit(sig.seed ^ 0x51ed27, 3000);
        if (f) {
          const r = Math.max(sig.fit.r * 0.5, Math.min(sig.fit.r * 2.2, f.r));
          this.fitTarget = { cx: f.cx, cy: f.cy, r };
        }
      }
      const k = 1 - Math.exp(-dt / 1.6);
      this.fit.cx += (this.fitTarget.cx - this.fit.cx) * k;
      this.fit.cy += (this.fitTarget.cy - this.fit.cy) * k;
      // growing (a loud swell) is followed faster than shrinking, and never lets the visible flame
      // (drawn at FIT_WORLD · target / fit) pass LIVE_MAX_WORLD frame half-sides
      const kr = this.fitTarget.r > this.fit.r ? 1 - Math.exp(-dt / 0.5) : k;
      this.fit.r += (this.fitTarget.r - this.fit.r) * kr;
      this.fit.r = Math.max(this.fit.r, this.fitTarget.r * (FIT_WORLD / LIVE_MAX_WORLD));
    }

    // ── projection: flame space → world (final transform: turn and beat kick about the fit
    //    centre) → backing px (view, frame) → histogram px ──
    const { frame, view } = p;
    const ang = 0.05 * fs.phase;
    const kick = 1 + 0.04 * fs.pulse;
    const fitScale = (FIT_WORLD / this.fit.r) * kick;
    const unit = frame.half * view.zoom * (hw / W); // histogram px per world unit
    const cs = Math.cos(ang) * fitScale * unit, sn = Math.sin(ang) * fitScale * unit;
    const ox = (frame.cx - view.x * frame.half * view.zoom) * (hw / W);
    const oy = (frame.cy - view.y * frame.half * view.zoom) * (hh / H);
    const P0 = cs, P1 = -sn, P3 = sn, P4 = cs;
    const P2 = ox - (cs * this.fit.cx - sn * this.fit.cy);
    const P5 = oy - (sn * this.fit.cx + cs * this.fit.cy);

    // ── what changed: geometry clears, music fades, nothing → keep accumulating ──
    const geoKey = `${hw}x${hh}|${W}x${H}|${view.x}|${view.y}|${view.zoom}|${frame.cx}|${frame.cy}|${frame.half}`;
    const parKey = `${fs.amp}|${fs.freq}|${fs.tex}|${fs.pulse}|${fs.phase}|${fs.time}|${this.fit.cx}|${this.fit.cy}|${this.fit.r}`;
    let cleared = false;
    if (p.still || geoKey !== this.geoKey || hw !== this.hw || hh !== this.hh) {
      this.alloc(hw, hh);
      cleared = true;
    } else if (parKey !== this.parKey) {
      if (draft) {
        const fade = Math.exp(-dt * (FADE_CALM + (FADE_BEAT - FADE_CALM) * fs.pulse));
        this.gain *= fade;
        this.total *= fade;
        this.hits *= fade;
        if (this.gain < 1e-3) this.renormalise();
      } else {
        this.clear();
        cleared = true;
      }
    }
    this.geoKey = geoKey;
    this.parKey = parKey;
    if (cleared) this.game.reseed(sig.seed);

    // ── accumulate ──
    // Thumbnails draw a fixed number of points (deterministic). Otherwise the goal is a number of
    // points landing in view, so zooming in keeps the density (iterations capped for empty areas).
    const run = (count: number) => {
      const ta = performance.now();
      this.hits += this.game.run(count, this.cnt, this.col, hw, hh, P0, P1, P2, P3, P4, P5, 1 / this.gain);
      const ms = performance.now() - ta;
      if (count >= 20_000 && ms > 0) this.nsPerPoint = this.nsPerPoint * 0.7 + ((ms * 1e6) / count) * 0.3;
      this.total += count;
    };
    const goal = Math.round(stillPoints(hw * hh, p.purpose) * (p.purpose === 'thumbnail' ? 1 : 0.85));
    const maxIter = Math.max(goal, MAX_ITERATIONS);
    const unfinished = () => this.hits < goal && this.total < maxIter;
    if (p.still) {
      if (p.purpose === 'thumbnail') run(goal);
      else while (unfinished()) run(Math.min(1_000_000, maxIter - this.total));
    } else {
      const budgetMs = p.purpose === 'preview' || p.lite ? 3 : draft ? 6 : 12;
      // a fresh histogram gets a head start (a draft may stay on screen: previews under reduced motion)
      let n = Math.round((budgetMs * 1e6) / this.nsPerPoint * (cleared ? (draft ? 2.5 : 1.6) : 1));
      n = Math.max(15_000, Math.min(draft ? 400_000 : 800_000, n));
      if (draft || unfinished()) run(n);
    }

    // ── tone map and blit ──
    const hue = sig.hue + p.hue + (portrait ? 0 : 0.15 * fs.progress);
    this.tone.update(p.palette, hue, 1 + 0.25 * Math.tanh(z.za));
    this.toneMap();
    this.present(W, H);

    // ── adapt the draft resolution to the time spent (stepwise, at most once a second) ──
    if (draft && p.purpose === 'view') {
      const cost = performance.now() - t0;
      this.draftCost = this.draftCost ? this.draftCost * 0.85 + cost * 0.15 : cost;
      if (t0 - this.lastScaleChange > 1000) {
        const steps = [0.5, 0.625, 0.75];
        const i = steps.indexOf(this.draftScale);
        if (this.draftCost > 13 && i > 0) { this.draftScale = steps[i - 1]; this.lastScaleChange = t0; }
        else if (this.draftCost < 8 && i < steps.length - 1) { this.draftScale = steps[i + 1]; this.lastScaleChange = t0; }
      }
    }
    return !p.still && !draft && unfinished();
  }

  private alloc(w: number, h: number) {
    if (w !== this.hw || h !== this.hh || this.cnt.length !== w * h) {
      this.hw = w;
      this.hh = h;
      this.cnt = new Float32Array(w * h);
      this.col = new Float32Array(w * h);
      this.image = null;
    } else {
      this.cnt.fill(0);
      this.col.fill(0);
    }
    this.gain = 1;
    this.total = 0;
    this.hits = 0;
  }

  private clear() {
    this.cnt.fill(0);
    this.col.fill(0);
    this.gain = 1;
    this.total = 0;
    this.hits = 0;
  }

  /** Fold the gain back into the histogram (decayed values shrink; tiny ones become 0). */
  private renormalise() {
    const g = this.gain, cnt = this.cnt, col = this.col;
    for (let i = 0; i < cnt.length; i++) {
      const v = cnt[i];
      if (v === 0) continue;
      if (v * g < 1e-3) { cnt[i] = 0; col[i] = 0; } else { cnt[i] = v * g; col[i] *= g; }
    }
    this.gain = 1;
  }

  /** Histogram → ImageData: log density (relative to the density-weighted mean) and mean colour. */
  private toneMap() {
    const cnt = this.cnt, col = this.col, n = cnt.length;
    if (!this.image || this.image.width !== this.hw || this.image.height !== this.hh) {
      this.image = new ImageData(this.hw, this.hh);
    }
    const out = new Uint32Array(this.image.data.buffer);
    // density-weighted mean density: robust to sparse speckle and faded trails
    let s1 = 0, s2 = 0;
    for (let i = 0; i < n; i++) { const v = cnt[i]; s1 += v; s2 += v * v; }
    const bg = this.tone.bg;
    if (s1 <= 0) { out.fill(bg); return; }
    const ref = s2 / s1;
    const xk = (XLUT - 1) / (X_SAT * ref);
    const A = this.tone.alpha, L = this.tone.lut;
    for (let i = 0; i < n; i++) {
      const v = cnt[i];
      if (v === 0) { out[i] = bg; continue; }
      let xi = (v * xk) | 0;
      if (xi > XLUT - 1) xi = XLUT - 1;
      let ci = ((col[i] / v) * (COLS - 1) + 0.5) | 0;
      if (ci > COLS - 1) ci = COLS - 1;
      out[i] = L[ci * ALPHAS + A[xi]];
    }
  }

  private present(W: number, H: number) {
    const ctx = this.ctx;
    const img = this.image!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.filter = 'none';
    if (this.hw === W && this.hh === H) {
      ctx.putImageData(img, 0, 0);
      return;
    }
    if (!this.blit) {
      this.blit = document.createElement('canvas');
      this.blitCtx = this.blit.getContext('2d', { alpha: false });
    }
    const b = this.blit, bc = this.blitCtx;
    if (!bc) return;
    if (b.width !== this.hw) b.width = this.hw;
    if (b.height !== this.hh) b.height = this.hh;
    bc.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(b, 0, 0, this.hw, this.hh, 0, 0, W, H);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.cnt = new Float32Array(0);
    this.col = new Float32Array(0);
    this.image = null;
    if (this.blit) { this.blit.width = this.blit.height = 1; }
    this.blit = null;
    this.blitCtx = null;
  }
}

export const FLAME_STYLE: StyleImpl<Canvas2DTarget> = {
  maxZoom: 12,
  create: target => new FlameRenderer(target.ctx),
};
