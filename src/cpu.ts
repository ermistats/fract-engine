/**
 * CPU rasteriser for Julia sets, at any depth. Every pixel goes through DeepJulia; the colour model
 * is the GLSL one of render/julia.ts (flat ground, a tone hugging the set, one contour line per
 * octave of distance, crisp filaments), all functions of the distance estimate in pixels. The only
 * iteration-dependent term is the field hue, and `periodic` switches it off so that a self-similar
 * zoom also repeats its colours.
 */
import type { C } from './dynamics/complex.ts';
import type { FixC } from './dynamics/fixed.ts';
import { DeepJulia, type OrbitSample } from './dynamics/perturb.ts';
import type { Palette, Vec3 } from './core/palettes.ts';
import { dragon, dragonIndex } from './dynamics/dragon.ts';

export interface Look {
  stops: readonly [Vec3, Vec3, Vec3, Vec3];
  bg: Vec3;
  hue: number;
  /** Beat 0..1, loudness 0..1, texture 0..1. */
  pulse: number;
  glow: number;
  detail: number;
  /** Colours depend on distance only (for self-similar zooms). */
  periodic?: boolean;
  /** Skip contour lines (they alias on coarse terminal cells). */
  plain?: boolean;
}

export const lookOf = (p: Palette, x: Partial<Look> = {}): Look =>
  ({ stops: p.stops, bg: p.bg, hue: 0.2, pulse: 0, glow: 0.5, detail: 0.5, ...x });

export interface Camera {
  /** Complex half-extent of the shorter side. */
  scale: number;
  /** Clockwise turn of the picture on screen, radians. */
  rot?: number;
  /** Offset of the view centre from the engine's reference point. */
  dx?: number;
  dy?: number;
}

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (a: number, b: number, x: number) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const pp = (t: number) => { const u = t - 2 * Math.floor(t / 2); return u > 1 ? 2 - u : u; };

export function ramp(st: Look['stops'], t: number, out: number[]): number[] {
  const u = clamp01(t) * 3, i = Math.min(2, Math.floor(u));
  let k = u - i;
  k = k * k * (3 - 2 * k);
  for (let j = 0; j < 3; j++) out[j] = st[i][j] + (st[i + 1][j] - st[i][j]) * k;
  return out;
}

/** Colour of one orbit. `px` = complex units per pixel, `res` = shorter side in pixels. */
export function shade(s: OrbitSample, px: number, res: number, l: Look, col: number[], tmp: number[]): number[] {
  const { bg, stops, pulse } = l;
  if (s.escaped) {
    const dpx = s.de / px, dv = dpx / res;
    const tone = Math.exp(-dv * (150 - 65 * l.glow) * (1 - 0.25 * pulse));
    const wash = Math.exp(-dv * 7);
    const field = l.periodic ? 0.5 : pp(l.hue + 0.14 * Math.log2(Math.max(1, s.n - Math.log2(Math.log2(s.m2)) + 4)));
    ramp(stops, 0.36 + 0.5 * field, tmp);
    const f = clamp01(0.035 * wash + 0.4 * tone * tone);
    for (let j = 0; j < 3; j++) col[j] = bg[j] + (tmp[j] - bg[j]) * f;
    if (!l.plain) {
      const x = Math.log2(Math.max(dv, 1e-9)) * 1.25 + 0.6 * pulse + 0.5;
      const line = 1 - smooth(0, 1.25 / Math.max(dpx * Math.LN2, 1e-3), Math.abs(x - Math.floor(x) - 0.5));
      const iso = line * smooth(3, 14, dpx) * (0.22 + 0.38 * l.detail) * (0.35 + 0.65 * wash);
      ramp(stops, 0.78, tmp);
      for (let j = 0; j < 3; j++) col[j] += (tmp[j] - col[j]) * iso;
    }
    const edge = clamp01(Math.exp(-dpx * 0.8));
    ink(l, tmp);
    for (let j = 0; j < 3; j++) col[j] += (tmp[j] - col[j]) * edge;
    return col;
  }
  // not escaped: on the set when the derivative says chaotic, else interior
  if (!s.interior && s.logdz > -2 * Math.log(px)) return ink(l, col);
  const tr = Math.sqrt(s.trap);
  ramp(stops, 0.3 + 0.35 * pp(l.hue + tr * 0.6), tmp);
  const k = 0.06 + 0.12 * Math.exp(-tr * 4);
  for (let j = 0; j < 3; j++) col[j] = bg[j] + (tmp[j] - bg[j]) * k;
  return col;
}

function ink(l: Look, out: number[]): number[] {
  ramp(l.stops, 0.8, out);
  const k = 0.25 + 0.35 * l.pulse;
  for (let j = 0; j < 3; j++) out[j] += (l.stops[3][j] - out[j]) * k;
  return out;
}

const TAPS: readonly (readonly [number, number])[][] = [
  [[0, 0]],
  [[-0.25, -0.25], [0.25, 0.25]],
  [[-0.125, 0.375], [0.375, 0.125], [0.125, -0.375], [-0.375, -0.125]],
];

export interface JuliaJob {
  c: C;
  center: FixC;
  camera: Camera;
  look: Look;
  width: number;
  height: number;
  /** Samples per pixel: 1, 2 or 4. */
  taps: number;
  maxIter: number;
}

/** Iterations a view needs: symbols consumed on the way down, plus room to escape. */
export const iterationsForScale = (scale: number): number => Math.round(1200 + 40 * Math.max(0, -Math.log2(scale)));

/** Rows [y0, y1) as RGB bytes. */
export function rasterJulia(j: JuliaJob, y0 = 0, y1 = j.height, engine = new DeepJulia(j.c, j.center, j.maxIter)): Uint8Array {
  const { width: w, height: h, camera: cam } = j;
  const res = Math.min(w, h);
  const px = (2 * cam.scale) / res;
  const taps = TAPS[j.taps >= 4 ? 2 : j.taps >= 2 ? 1 : 0];
  const cos = Math.cos(cam.rot ?? 0), sin = Math.sin(cam.rot ?? 0);
  const ox = cam.dx ?? 0, oy = cam.dy ?? 0;
  const out = new Uint8Array(Math.max(0, y1 - y0) * w * 3);
  const col = [0, 0, 0], tmp = [0, 0, 0];
  let o = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0;
      for (const [tx, ty] of taps) {
        const a = (x + 0.5 + tx - w / 2) * px, e = (h / 2 - (y + 0.5 + ty)) * px;
        shade(engine.sample(ox + cos * a - sin * e, oy + sin * a + cos * e), px, res, j.look, col, tmp);
        r += col[0]; g += col[1]; b += col[2];
      }
      const k = taps.length;
      out[o++] = Math.round(clamp01(r / k) * 255);
      out[o++] = Math.round(clamp01(g / k) * 255);
      out[o++] = Math.round(clamp01(b / k) * 255);
    }
  }
  return out;
}

// ─── the dragon ───────────────────────────────────────────────────────────────

export interface DragonJob {
  order: number;
  /** One loudness and one brightness value (0..1) per slice, 2^order of each. */
  loud: Float32Array;
  bright: Float32Array;
  look: Look;
  width: number;
  height: number;
  /** Fraction of the track already played: the rest is drawn dim. Default 1. */
  played?: number;
}

const figures = new Map<number, ReturnType<typeof dragonIndex>>();

/** The track on its dragon: ramp position from brightness, weight from loudness. */
export function rasterDragon(j: DragonJob): Uint8Array {
  let fig = figures.get(j.order);
  if (!fig) { fig = dragonIndex(dragon(j.order)); figures.set(j.order, fig); }
  const { w: gw, h: gh, index } = fig;
  const { width: w, height: h, look } = j;
  // cells per pixel; the longer side of the figure lies along the longer side of the picture
  const turn = gw >= gh !== w >= h;
  const fw = turn ? gh : gw, fh = turn ? gw : gh;
  const k = Math.max(fw / (w * 0.94), fh / (h * 0.94));
  const ss = Math.max(1, Math.min(4, Math.ceil(k)));
  const out = new Uint8Array(w * h * 3);
  const n = index.length, slices = j.loud.length;
  const head = (j.played ?? 1) * slices;
  const col = [0, 0, 0];
  let o = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0;
      for (let q = 0; q < ss * ss; q++) {
        const a = Math.floor((x + ((q % ss) + 0.5) / ss - w / 2) * k + fw / 2);
        const e = Math.floor((y + (Math.floor(q / ss) + 0.5) / ss - h / 2) * k + fh / 2);
        const cu = turn ? e : a, cv = turn ? a : e;
        const at = cu >= 0 && cv >= 0 && cu < gw && cv < gh ? cv * gw + cu : n;
        const s = at < n ? index[at] : -1;
        if (s < 0) { r += look.bg[0]; g += look.bg[1]; b += look.bg[2]; continue; }
        const m = (0.1 + 0.9 * j.loud[s] ** 1.4) * (s <= head ? 1 : 0.22);
        ramp(look.stops, 0.25 + 0.75 * j.bright[s], col);
        const f = s <= head && head - s < slices / 180 && j.played !== undefined && j.played < 1 ? 1 : 0;
        r += look.bg[0] + (col[0] - look.bg[0]) * m * (1 - f) + (look.stops[3][0] - look.bg[0]) * f;
        g += look.bg[1] + (col[1] - look.bg[1]) * m * (1 - f) + (look.stops[3][1] - look.bg[1]) * f;
        b += look.bg[2] + (col[2] - look.bg[2]) * m * (1 - f) + (look.stops[3][2] - look.bg[2]) * f;
      }
      const c = ss * ss;
      out[o++] = Math.round(clamp01(r / c) * 255);
      out[o++] = Math.round(clamp01(g / c) * 255);
      out[o++] = Math.round(clamp01(b / c) * 255);
    }
  }
  return out;
}

/** Loudness and brightness of 2^order equal slices of a track, 0..1. */
export function slicesOf(pcm: Float32Array, freq: Float32Array, order: number): { loud: Float32Array; bright: Float32Array } {
  const n = 2 ** order;
  const db = new Float32Array(n), bright = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const a = Math.floor((k * pcm.length) / n), b = Math.max(a + 1, Math.floor(((k + 1) * pcm.length) / n));
    let s = 0;
    for (let i = a; i < b; i++) s += pcm[i] * pcm[i];
    db[k] = 10 * Math.log10(s / (b - a) + 1e-9);
    bright[k] = freq[Math.min(freq.length - 1, Math.floor((k * freq.length) / n))];
  }
  const sorted = db.slice().sort();
  const lo = sorted[Math.floor(n * 0.05)], hi = sorted[Math.floor(n * 0.98)];
  return { loud: db.map(v => clamp01((v - lo) / Math.max(1e-6, hi - lo))), bright };
}
