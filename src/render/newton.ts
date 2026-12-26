/**
 * Newton: Newton's method basins for a polynomial whose roots are the song's sections, WebGL2.
 * Renderer contract: ./registry.ts.
 *
 * The polynomial p(z) = Π (z − r_k) has one root per section of the song (n = 3..6 equal time
 * segments, more for more complex songs). Root k sits clockwise from 12 o'clock in song order, at a
 * radius set by how loud that section is, so the root polygon is the song's loudness form. Every
 * pixel z₀ is iterated with relaxed Newton plus a Nova beat kick,
 *
 *     z ← z − a / Σ_k 1/(z − r_k) + κ          (p'/p = Σ 1/(z − r_k): no coefficients needed)
 *
 * until a step is shorter than 1e−3 (the relaxed method converges linearly, |z − r| shrinks by
 * |1 − a| per step), and coloured by the root it converges to (a flat basin fill), by a smooth
 * iteration count ν (iteration contours, like the topographic lines of the Julia style) and by the
 * lace: a flat tone where orbits needed many steps more than a direct run into their root, and a
 * crisp ink line where the contours pile up faster than pixels can show (the basin boundary).
 *
 * The orbit derivative dz/dz₀ is carried through the iteration (N'(z) = 1 − a·T/S², S = Σ w_k,
 * T = Σ w_k², w_k = 1/(z − r_k)), which gives |∇ν| analytically: contour lines are anti-aliased
 * to one rendered px without screen-space derivatives and the ink lace is resolution-correct at
 * any zoom (it resolves into finer bulbs as you zoom in, exactly like the true fractal). The root
 * count is a compile-time constant (one small program per n = 3..6, compiled on first use), so the
 * inner loops unroll.
 *
 * Portrait (fs.time === null) is a pure function of the song's statistics: root radius
 * 0.6 + 0.8·(section loudness, normalised), a = (0.9 + 0.8·energy)·e^{i·1.2(b − 0.5)}; basins
 * alternate dark / light halves of the ramp (fill 0.28, 0.42 for the active section). While playing:
 *   section    the section now playing lights up (stronger basin fill, its root dot grows) and its
 *              radius follows the live loudness: ρ_k* += 0.12·tanh(za)
 *   brightness all roots turn by 0.18·zf rad and arg(a) += 0.12·zf (the lace twists)
 *   loudness   |a| += 0.12·tanh(za), clamped to 1.75 (the boundaries bloom into wider lace)
 *   texture    contour strength 0.22 + 0.38·tex (tex = 0.5 + 0.25·zt), roots wobble by
 *              0.03·zt·sin(0.7·phase + k)
 *   beat       Nova kick κ = 0.05·pulse·e^{i·0.9·phase} flares the boundaries, contours ripple
 *              by +0.6·pulse
 */
import type { Analysis } from '../core/types.ts';
import { complexityOf } from '../core/derive.ts';
import type { DrawParams, FractalRenderer, GLTarget, SongContext, StyleImpl } from './registry.ts';
import { beginFrame, createQuadProgram, GLSL_PALETTE, PALETTE_UNIFORMS, setPaletteUniforms, type QuadProgram } from './glquad.ts';

/** Complex half-extent of the frame's shorter side at zoom 1. */
export const NEWTON_SCALE = 1.6;
export const NEWTON_MAX_ZOOM = 2000;
const MAX_ROOTS = 6;
/** |a| limit: at a = 2 the relaxed method stops converging (|1 − a| = 1). */
const A_MAX = 1.75;

const TAU = Math.PI * 2;
const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);
const norm = (v: number, lo: number, hi: number) => clamp((v - lo) / (hi - lo), 0, 1);
const clampZ = (z: number) => clamp(z, -2, 2);

// ─── song signature ───────────────────────────────────────────────────────────

export interface NewtonSignature {
  /** Number of roots (3..6). */
  n: number;
  /** Base angle of each root (radians, math orientation: 12 o'clock = π/2). */
  angle: Float32Array;
  /** Base radius of each root (0.6..1.4: the section’s mean loudness). */
  radius: Float32Array;
  /** Relaxation a = |a|·e^{i·arg}. */
  aMag: number;
  aArg: number;
  /** Palette phase (the Julia signature's hue, so a song keeps its colour across styles). */
  hue: number;
}

const sigCache = new WeakMap<Analysis, NewtonSignature>();

/** The song's polynomial and relaxation (pure, cached per Analysis). */
export function newtonSignature(analysis: Analysis, hue: number): NewtonSignature {
  const hit = sigCache.get(analysis);
  if (hit && hit.hue === hue) return hit;
  const stats = analysis.stats;
  const fdRaw = complexityOf(analysis);
  const fdN = norm(Number.isFinite(fdRaw) ? fdRaw : 1.5, 1.3, 1.75);
  const n = clamp(3 + Math.round(3 * fdN), 3, MAX_ROOTS);
  const b = norm(Math.log2(Math.max(50, stats.brightness || 0)), Math.log2(600), Math.log2(4200));
  const e = clamp(stats.energy || 0, 0, 1);

  // mean loudness of each of n equal time segments
  const amp = analysis.features.amp;
  const len = amp.length;
  const seg = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    if (!len) { seg[k] = 0; continue; }
    const i0 = Math.floor((k * len) / n);
    const i1 = Math.max(i0 + 1, Math.min(len, Math.floor(((k + 1) * len) / n)));
    let s = 0;
    for (let i = i0; i < i1; i++) s += amp[i];
    seg[k] = s / (i1 - i0);
  }
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < n; k++) { lo = Math.min(lo, seg[k]); hi = Math.max(hi, seg[k]); }
  const flat = !(hi - lo >= 0.03);

  const angle = new Float32Array(n);
  const radius = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    angle[k] = Math.PI / 2 - (TAU * k) / n + 0.5 * Math.PI * hue;
    radius[k] = flat ? 1 : 0.6 + 0.8 * norm(seg[k], lo, hi);
  }
  const sig: NewtonSignature = {
    n, angle, radius,
    // wide per-song relaxation so the lace twists differently from song to song
    aMag: Math.min(A_MAX, 0.9 + 0.8 * e),
    aArg: 1.2 * (b - 0.5),
    hue,
  };
  sigCache.set(analysis, sig);
  return sig;
}

// ─── live parameters ──────────────────────────────────────────────────────────

interface Live {
  roots: Float32Array;   // 2 × MAX_ROOTS (re, im)
  weights: Float32Array; // active-section weight per root (0..1)
  a: [number, number];
  kick: [number, number];
  iso: number;           // contour strength
  pulse: number;
}

/**
 * Active-section weights: 1 inside section k, cross-fading over the last / first 5% of a section,
 * so the highlight hands over smoothly instead of popping. All 0 for the portrait.
 */
function sectionWeights(n: number, progress: number, out: Float32Array) {
  out.fill(0);
  const x = clamp(progress, 0, 1) * n;
  for (let k = 0; k < n; k++) {
    const d = Math.max(0, Math.max(k + 0.05 - x, x - (k + 0.95)));
    const u = clamp(d / 0.1, 0, 1);
    out[k] = 1 - u * u * (3 - 2 * u);
  }
}

function liveParams(sig: NewtonSignature, p: DrawParams, out: Live): Live {
  const fs = p.fs;
  const pr = fs.profile;
  const portrait = fs.time === null;
  const za = portrait ? 0 : clampZ((fs.amp - pr.meanAmp) / pr.ampSpread);
  const zf = portrait ? 0 : clampZ((fs.freq - pr.meanFreq) / pr.freqSpread);
  const zt = portrait ? 0 : clampZ((fs.tex - pr.meanTex) / pr.texSpread);
  const pulse = portrait ? 0 : clamp(fs.pulse, 0, 1);
  const phase = portrait ? 0 : fs.phase;
  const loud = Math.tanh(za);

  if (portrait) out.weights.fill(0);
  else sectionWeights(sig.n, fs.progress, out.weights);

  const rot = 0.18 * zf;
  for (let k = 0; k < MAX_ROOTS; k++) {
    if (k >= sig.n) { out.roots[2 * k] = out.roots[2 * k + 1] = 0; continue; }
    const rho = sig.radius[k] + 0.12 * loud * out.weights[k] + 0.03 * zt * Math.sin(0.7 * phase + k);
    const th = sig.angle[k] + rot;
    out.roots[2 * k] = rho * Math.cos(th);
    out.roots[2 * k + 1] = rho * Math.sin(th);
  }
  const mag = clamp(sig.aMag + 0.12 * loud, 0.6, A_MAX);
  const arg = sig.aArg + 0.12 * zf;
  out.a = [mag * Math.cos(arg), mag * Math.sin(arg)];
  const km = 0.05 * pulse;
  out.kick = [km * Math.cos(0.9 * phase), km * Math.sin(0.9 * phase)];
  out.iso = 0.22 + 0.38 * clamp(0.5 + 0.25 * zt, 0, 1);
  out.pulse = pulse;
  return out;
}

/** Iteration budget: 64 full / 36 draft / 24 lite, a little more when zoomed in. */
export function newtonIterations(zoom: number, quality: 'draft' | 'full', lite: boolean): number {
  const base = lite ? 24 : quality === 'full' ? 64 : 36;
  const extra = Math.round((lite ? 4 : 8) * Math.log2(Math.max(1, zoom)));
  return Math.min(MAX_ITER, base + extra);
}
const MAX_ITER = 160;

// ─── shader ───────────────────────────────────────────────────────────────────

/*
 * Flat, print-like colouring (works for dark palettes and for Paper):
 *   fill    the background tinted by the root's ramp colour (stronger for the active section)
 *   iso     iteration contours of the smooth count ν, 1 rendered px, faded where they crowd
 *   lace    a flat tone by excess steps (zoom-normalised), and an ink line where the contours are
 *           far denser than one per device px (the basin boundary, resolved at any zoom)
 *   roots   3 px ink dots knocked out of the drawing; the active section's root grows to 6 px
 */
const fragFor = (n: number) => `#version 300 es
precision highp float;
#define NR ${n}
${GLSL_PALETTE}
uniform vec2  u_origin;   // frame centre in GL px (y up)
uniform vec2  u_center;   // complex point at the frame centre
uniform float u_px;       // complex units per rendered px
uniform float u_aa;       // device px per rendered px (≥ 1)
uniform float u_dot;      // root dot radius in rendered px
uniform float u_ring;     // knock-out ring width in rendered px
uniform vec2  u_roots[${MAX_ROOTS}];
uniform float u_w[${MAX_ROOTS}];
uniform int   u_iter;
uniform int   u_taps;
uniform vec2  u_a;
uniform vec2  u_kick;
uniform float u_hue;
uniform float u_pulse;
uniform float u_iso;
uniform float u_deep;     // excess steps that zooming in adds near the boundary (keeps the tone even)
out vec4 o;

const float EPS = 1e-3;    // converged when a step is shorter than this
// lace: tone over 3..16 excess steps; ink from 15 to 400 contours per device px (log scale)
const float TONE_LO = 3.0, TONE_HI = 16.0, TONE_A = 0.45;
const float INK_LO = 2.70805, INK_HI = 5.991465, INK_A = 0.75;    // log(15), log(400)

vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 cinv(vec2 a) { float m = max(dot(a, a), 1e-30); return vec2(a.x, -a.y) / m; }

// neighbouring basins alternate dark / light ramp halves so each root's basin reads on its own
vec3 basinCol(int k) {
  float t = pp(u_hue + 0.85 * float(k) / float(NR));
  return (k % 2 == 0) ? ramp(0.16 + 0.4 * t) : ramp(0.62 + 0.36 * t);
}

vec3 shade(vec2 z) {
  vec2 dz = vec2(1.0, 0.0);
  float dPrev = 4.0, dCur = 4.0;
  int it = 0;
  bool conv = false, blown = false;
  for (int i = 0; i < ${MAX_ITER}; i++) {
    if (i >= u_iter) break;
    vec2 S = vec2(0.0), T = vec2(0.0);
    for (int k = 0; k < NR; k++) {
      vec2 w = cinv(z - u_roots[k]);
      S += w;
      T += cmul(w, w);
    }
    vec2 inv = cinv(S);
    vec2 zn = z - cmul(u_a, inv) + u_kick;
    // N'(z) = 1 − a·T/S²
    dz = cmul(vec2(1.0, 0.0) - cmul(u_a, cmul(T, cmul(inv, inv))), dz);
    dPrev = dCur;
    dCur = length(zn - z);
    z = zn;
    it = i + 1;
    if (dCur < EPS) { conv = true; break; }
    if (dot(dz, dz) > 1e30) { blown = true; break; }
  }

  // the root this orbit went to: the nearest (the Nova kick moves the fixed points by κ/a)
  int kr = 0;
  float best = 1e30;
  for (int k = 0; k < NR; k++) {
    vec2 d = z - u_roots[k];
    float m = dot(d, d);
    if (m < best) { best = m; kr = k; }
  }
  float act = u_w[kr];

  vec3 base = basinCol(kr);
  vec3 lace = ramp(0.82);
  vec3 inkc = mix(lace, u_ink, 0.35);

  // per-step contraction; ≤ 0 means the orbit was not settling (cycle / chaos): pure lace
  float L = log(max(dPrev, 1e-30) / max(dCur, 1e-30));
  if (blown || L < 0.02 || (!conv && dCur > 0.05)) {
    return mix(mix(u_bg, base, 0.2), inkc, 0.85);
  }

  // smooth count ν (log-interpolated between the last two steps; extrapolated if not converged)
  float nu = float(it - 1) + log(max(dPrev, 1e-30) / EPS) / L;
  // |∇ν| per complex unit: |dz|/|z − z*| / L, with |z − z*| ≈ dCur²/(dPrev·|a|)
  float dist = (dCur * dCur / max(dPrev, 1e-30)) / (length(u_a) * max(length(dz), 1e-30));
  float g = 1.0 / max(dist * L, 1e-30);
  float densR = g * u_px;                 // contours per rendered px
  float densD = densR / u_aa;             // ... per device px

  float fillA = mix(0.28, 0.42, act);
  vec3 col = mix(u_bg, base, fillA);

  // iteration contours (ripple outwards on beats)
  float x = nu + 0.6 * u_pulse;
  float fr = abs(fract(x + 0.5) - 0.5);
  float line = 1.0 - smoothstep(0.0, 1.15 * densR, fr);
  float crowd = 1.0 - smoothstep(0.1, 0.32, densR);
  vec3 lineCol = mix(base, lace, 0.45);
  col = mix(col, lineCol, line * crowd * u_iso * mix(0.75, 1.0, act));

  // lace. nuX = steps beyond a direct run into the root: ~0 in the open basin, growing towards
  // the boundary (and never at the root's preimages, where ν dips instead).
  float nuX = nu - log(4.0 / EPS) / L;
  float tone = smoothstep(TONE_LO, TONE_HI, nuX - u_deep);
  col = mix(col, lace, TONE_A * tone);
  float edge = smoothstep(INK_LO, INK_HI, log(max(densD, 1e-6))) * smoothstep(1.0, 4.0, nuX);
  col = mix(col, inkc, edge * INK_A);
  return col;
}

vec2 tapOffset(int i, int n) {
  if (n == 1) return vec2(0.0);
  if (n == 2) return i == 0 ? vec2(-0.25, 0.25) : vec2(0.25, -0.25);
  if (i == 0) return vec2(-0.125, -0.375);
  if (i == 1) return vec2(0.375, -0.125);
  if (i == 2) return vec2(0.125, 0.375);
  return vec2(-0.375, 0.125);
}

void main() {
  vec2 frag = gl_FragCoord.xy;
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (i >= u_taps) break;
    vec2 p = (frag + tapOffset(i, u_taps) - u_origin) * u_px;
    acc += shade(u_center + p);
  }
  vec3 col = acc / float(u_taps);

  // the roots: the song's sections, as 3 px ink dots knocked out of the drawing by a 1 px
  // background ring; the root of the section now playing grows to a 6 px dot
  vec2 zc = u_center + (frag - u_origin) * u_px;
  for (int k = 0; k < NR; k++) {
    float d = length(zc - u_roots[k]) / u_px;      // rendered px
    float r = u_dot * (1.0 + u_w[k]);
    float knock = 1.0 - smoothstep(r + u_ring - 0.5, r + u_ring + 0.5, d);
    float dotA = 1.0 - smoothstep(r - 0.5, r + 0.5, d);
    col = mix(col, u_bg, 0.85 * knock);
    col = mix(col, u_ink, dotA);
  }
  o = vec4(col, 1.0);
}
`;

const UNIFORMS = [
  'u_origin', 'u_center', 'u_px', 'u_aa', 'u_dot', 'u_ring', 'u_roots', 'u_w', 'u_iter', 'u_taps',
  'u_a', 'u_kick', 'u_hue', 'u_pulse', 'u_iso', 'u_deep', ...PALETTE_UNIFORMS,
] as const;
type U = (typeof UNIFORMS)[number];

// ─── renderer ─────────────────────────────────────────────────────────────────

class NewtonRenderer implements FractalRenderer {
  private readonly gl: WebGL2RenderingContext;
  /** One program per root count (3..6): the root loops are unrolled at compile time. */
  private progs = new Map<number, QuadProgram<U>>();
  private disposed = false;
  private sig: NewtonSignature | null = null;
  private live: Live = {
    roots: new Float32Array(2 * MAX_ROOTS),
    weights: new Float32Array(MAX_ROOTS),
    a: [1, 0], kick: [0, 0], iso: 0.41, pulse: 0,
  };

  constructor(target: GLTarget) {
    this.gl = target.gl;
    this.program(3); // compile one variant up front, so create() fails cleanly when it cannot
  }

  private program(n: number): QuadProgram<U> {
    let prog = this.progs.get(n);
    if (!prog) {
      prog = createQuadProgram(this.gl, fragFor(n), UNIFORMS, `newton-${n}`);
      this.progs.set(n, prog);
    }
    return prog;
  }

  setSong(song: SongContext): void {
    this.sig = newtonSignature(song.analysis, song.signature.hue);
  }

  draw(p: DrawParams): boolean {
    const gl = this.gl;
    if (this.disposed || gl.isContextLost()) return false;
    const sig = this.sig ?? newtonSignature(p.fs.analysis, 0);
    const prog = this.program(sig.n);
    const lv = liveParams(sig, p, this.live);
    const W = Math.max(1, Math.round(p.width)), H = Math.max(1, Math.round(p.height));
    const f = p.frame;
    const zoom = p.view.zoom;
    const px = NEWTON_SCALE / (Math.max(1, f.half) * zoom);
    const aa = Math.max(1, p.pxScale || 1);

    beginFrame(gl, W, H);
    prog.use();
    const u = prog.u;
    setPaletteUniforms(gl, u, p.palette);
    // GL fragment y runs upwards: the frame centre (y from the top) becomes H − cy. World y grows
    // downwards and the imaginary axis upwards (im = −y·SCALE), exactly as in julia.ts, so every
    // pan / zoom anchor stays put and 12 o'clock is up.
    gl.uniform2f(u.u_origin, f.cx, H - f.cy);
    gl.uniform2f(u.u_center, p.view.x * NEWTON_SCALE, -p.view.y * NEWTON_SCALE);
    gl.uniform1f(u.u_px, px);
    gl.uniform1f(u.u_aa, aa);
    // 3 CSS px dots (1.5 px radius), never below ~1 rendered px
    const cssPx = Math.max(1, p.dpr); // rendered px per CSS px
    gl.uniform1f(u.u_dot, Math.max(1.1, 1.5 * cssPx));
    gl.uniform1f(u.u_ring, Math.max(0.8, cssPx));
    gl.uniform2fv(u.u_roots, lv.roots);
    gl.uniform1fv(u.u_w, lv.weights);
    gl.uniform1i(u.u_iter, newtonIterations(zoom, p.quality, p.lite));
    const big = W * H > 6e6;
    gl.uniform1i(u.u_taps, p.quality === 'full' ? (big ? 2 : 4) : p.lite || big ? 1 : 2);
    gl.uniform2f(u.u_a, lv.a[0], lv.a[1]);
    gl.uniform2f(u.u_kick, lv.kick[0], lv.kick[1]);
    gl.uniform1f(u.u_hue, sig.hue + p.hue);
    gl.uniform1f(u.u_pulse, lv.pulse);
    gl.uniform1f(u.u_iso, lv.iso);
    gl.uniform1f(u.u_deep, 0.6 * Math.log2(Math.max(1, zoom)));
    prog.draw();
    return false;
  }

  liveConstant(): [number, number] | null {
    return null;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const prog of this.progs.values()) prog.dispose();
    this.progs.clear();
  }
}

export const NEWTON_STYLE: StyleImpl<GLTarget> = {
  maxZoom: NEWTON_MAX_ZOOM,
  adaptive: true,
  minDraftScale: 0.6,
  settleDelayMs: 100,
  create(target) {
    try {
      return new NewtonRenderer(target);
    } catch (err) {
      console.error('[newton] renderer could not be created', err);
      return null;
    }
  },
};
