/**
 * Lyapunov: a Markus–Lyapunov fractal of the logistic map, driven by the song's rhythm. WebGL2.
 * Renderer contract: ./registry.ts.
 *
 * One bar of 8 eighth notes becomes a continuous A/B sequence: r_n = mix(A, B, w[n mod 8]), with
 * w the song's accent pattern (0 = A, 1 = B). Each pixel is a point (A, B) of the growth-rate plane;
 * the logistic map x ← r_n·x·(1 − x) is iterated from x0 and the Lyapunov exponent
 * λ = mean log|r_n·(1 − 2x_n)| decides between order (λ < 0) and chaos (λ > 0).
 *
 * ─── the song → picture mapping ─────────────────────────────────────────────────────────────────
 * Portrait (fs.time === null: thumbnails, before playback), a pure function of the analysis:
 *   rhythm  the onset curve folded onto 8 eighth-note slots (one slot = 30 / bpm s, 120 bpm when
 *           the tempo is invalid), in 4-bar chunks: each chunk picks the sub-slot grid offset with
 *           the most contrast and is rotated onto the running sum (tempo drift and the unknown
 *           downbeat do not smear the pattern; λ is invariant under cyclic rotation anyway).
 *           w_j = mean onset in slot j, min–max normalised. Contrast (max − min) / max < 0.2 →
 *           a tempo-dependent classic pattern (AABB, AB or BBBBAAAA).
 *   window  centre A = 3.0 + 0.75·(fdN + b)/2, B = 3.0 + 0.75·(tempo + energy)/2 (b = log
 *           brightness over 600..4200 Hz, fdN = complexity over 1.3..1.75); half-size 0.3 + 0.3·energy
 *           per world unit (the frame's shorter half side); rotated by 0.8·sin(7b + 11e + 13·tempo +
 *           5·fdN) rad. The 8 weights go 30 % of the way to a smoothstep before upload (a little
 *           crisper, still continuous so live changes never pop, and distinct rhythms stay distinct).
 *   colour  order starts at λ < −0.04 (a finite-N estimate of a weakly chaotic orbit dips just
 *           below 0 and would scatter ordered specks through the chaos); with λ' = λ + 0.04:
 *           ordered: mix(bg, ramp(pp(hue + 0.6·clamp(−λ' / 1.5))), fill); ink contour lines every
 *           0.25 of λ' (1 device px, anti-aliased with fwidth, faded where they would crowd); a
 *           crisp ink edge (1.4 px) on the ordered side of the order / chaos boundary; chaos: the
 *           background with a quiet ink grain min(0.1, 0.06·λ); outside the logistic map's domain
 *           (the orbit leaves [0, 1], r > 4): a flat 2.5 % ink field. ±½ LSB dither on output.
 * Live (while playing), z = (value − song mean) / song spread, clamped to ±2:
 *   rhythm      w eases at 4/s (music time) towards mix(song pattern, last-2-bars pattern, 0.5),
 *               the local pattern rotated onto the song's; the ordered islands re-form with the groove.
 *   brightness  window centre += 0.05·zf·(1, 1) / zoom      (along the diagonal)
 *   texture     window centre += 0.04·zt·(1, −1) / zoom     (across it: asymmetric shapes)
 *               and contour ink 0.32 + 0.12·tanh(zt)
 *   loudness    half-size ×= 1 − 0.06·tanh(za) (louder zooms in about the view centre),
 *               fill exposure 0.85 + 0.15·tanh(za)
 *   beat        λ contours ripple outwards by 0.6·pulse of a contour step; x0 = 0.5 + 0.02·pulse
 *               shimmers the chaotic edges; ordered fill += 0.12·pulse; the order / chaos edge
 *               widens from 1.4 to 3 px.
 * The live centre shift is divided by the view zoom so the music moves the picture by the same
 * number of pixels at every depth (at zoom 400 an unscaled shift would fling the view around);
 * pan / zoom anchoring stays exact while the music is paused.
 *
 * ─── cost ───────────────────────────────────────────────────────────────────────────────────────
 * Warm-up 48 iterations (32 lite), then 160 (full) / 96 (draft) / 64 (lite) accumulated; the log
 * is taken once per 4 steps (4 derivatives multiplied, clamped to [1e−30, 1e30]). 4 taps for still
 * frames (2 on very large canvases), 2 for drafts, 1 lite.
 */
import { barPattern, bestShift, contrastOf, slotMean, SLOTS } from '../audio/rhythm.ts';
import { complexityOf } from '../core/derive.ts';
import type { Analysis } from '../core/types.ts';
import type { DrawParams, FractalRenderer, GLTarget, SongContext, StyleImpl } from './registry.ts';
import { beginFrame, createQuadProgram, GLSL_PALETTE, PALETTE_UNIFORMS, setPaletteUniforms, type QuadProgram } from './glquad.ts';

/** (A, B) half-extent of the frame's shorter side at zoom 1: the per-song range (by energy). */
const WIN_SCALE_LO = 0.3;
const WIN_SCALE_HI = 0.6;
/** Range of the per-song window centre on both axes, and the largest window rotation (radians). */
const WIN_LO = 3.0;
const WIN_HI = 3.75;
const WIN_ROT = 0.8;
export const LYAP_MAX_ZOOM = 400;

const W_EASE = 4; // 1/s
const clampZ = (z: number) => Math.max(-2, Math.min(2, z));
const norm = (v: number, lo: number, hi: number) => Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

// ─── the song's rhythm and window ─────────────────────────────────────────────

interface LyapSong {
  /** The song's bar pattern, 8 weights in 0..1 (0 = A, 1 = B). */
  pattern: Float32Array;
  /** True when the rhythm was too even and a classic pattern stands in. */
  fallback: boolean;
  /** Contrast of the measured pattern, (max − min) / max. */
  contrast: number;
  /** One eighth note in seconds. */
  slotSec: number;
  /** Window centre in the (A, B) plane at zoom 1. */
  cA: number;
  cB: number;
  /** Window half-size (A, B units per world unit) and rotation (radians) at zoom 1. */
  scale: number;
  rot: number;
  onset: Float32Array;
}

const songCache = new WeakMap<Analysis, LyapSong>();

/** Classic patterns for songs whose accents are too even to read (by tempo). */
const FALLBACKS: readonly (readonly number[])[] = [
  [0, 0, 1, 1, 0, 0, 1, 1], // AABB: slow
  [0, 1, 0, 1, 0, 1, 0, 1], // AB: the classic "swallow"
  [1, 1, 1, 1, 0, 0, 0, 0], // BBBBAAAA: fast, the Zircon Zity family
];

function lyapSong(analysis: Analysis, profileOnset: Float32Array): LyapSong {
  const hit = songCache.get(analysis);
  if (hit) return hit;
  const st = analysis.stats;
  const bpm = Number.isFinite(st.bpm) && st.bpm >= 40 && st.bpm <= 260 ? st.bpm : 120;
  const onset = profileOnset;
  const { slotSec, weights, contrast } = barPattern(onset, bpm);
  const tempo = norm(bpm, 70, 160);
  const fallback = weights === null;
  const pattern = weights ?? Float32Array.from(FALLBACKS[tempo < 0.34 ? 0 : tempo < 0.67 ? 1 : 2]);

  const b = norm(Math.log2(Math.max(50, st.brightness || 0)), Math.log2(600), Math.log2(4200));
  const e = clamp(st.energy || 0, 0, 1);
  const fdRaw = complexityOf(analysis);
  const fdN = norm(Number.isFinite(fdRaw) ? fdRaw : 1.5, 1.3, 1.75);
  // the window: where in the (A, B) plane, how wide and at what angle. Spread over the varied
  // region (3.0–3.75; below ~3 everything is order) so songs with similar accents still differ
  const scale = WIN_SCALE_LO + (WIN_SCALE_HI - WIN_SCALE_LO) * e;
  const s: LyapSong = {
    pattern,
    fallback,
    contrast,
    slotSec,
    cA: WIN_LO + (WIN_HI - WIN_LO) * (0.5 * fdN + 0.5 * b),
    cB: WIN_LO + (WIN_HI - WIN_LO) * (0.5 * tempo + 0.5 * e),
    scale,
    // a well-scattered angle from the song's stats (continuous: near songs stay near)
    rot: WIN_ROT * Math.sin(7 * b + 11 * e + 13 * tempo + 5 * fdN),
    onset,
  };
  songCache.set(analysis, s);
  return s;
}

/**
 * The rhythm target at playback time t: mix(song pattern, the last 2 bars' pattern rotated onto
 * it, 0.5). An even (or silent) local stretch leaves the song pattern.
 */
function rhythmTarget(s: LyapSong, t: number, out: Float32Array, scratch: Float32Array): void {
  out.set(s.pattern);
  const k = Math.floor(t / s.slotSec);
  const start = k - 2 * SLOTS; // the last two complete bars
  if (start < 0) return;
  scratch.fill(0);
  for (let i = 0; i < 2 * SLOTS; i++) {
    const slot = start + i;
    scratch[slot % SLOTS] += slotMean(s.onset, slot * s.slotSec, s.slotSec) / 2;
  }
  const c = contrastOf(scratch);
  if (c.c < 0.2 || c.hi < 0.02) return;
  const centred = new Float32Array(SLOTS);
  let mean = 0;
  for (let j = 0; j < SLOTS; j++) mean += s.pattern[j];
  mean /= SLOTS;
  for (let j = 0; j < SLOTS; j++) centred[j] = s.pattern[j] - mean;
  const sh = bestShift(centred, scratch);
  for (let j = 0; j < SLOTS; j++) {
    const local = (scratch[(j + sh) % SLOTS] - c.lo) / (c.hi - c.lo);
    out[j] = 0.5 * s.pattern[j] + 0.5 * local;
  }
}

/** The song's bar pattern (8 weights, 0 = A, 1 = B) and whether a classic pattern stands in. */
export function lyapunovPattern(analysis: Analysis, onset: Float32Array): { pattern: Float32Array; fallback: boolean; contrast: number } {
  const s = lyapSong(analysis, onset);
  return { pattern: s.pattern, fallback: s.fallback, contrast: s.contrast };
}

/**
 * Shape the weights a little towards 0 / 1 (crisper forms, still continuous). Only 30 % of a
 * smoothstep: a full one pushed most accent patterns onto the same few A/B sequences.
 */
const W_SHAPE = 0.3;
const shapeW = (w: number) => { const u = clamp(w, 0, 1); return u + W_SHAPE * (u * u * (3 - 2 * u) - u); };

// ─── shader ───────────────────────────────────────────────────────────────────

/** One logistic step at weight slot j, accumulating the derivative into d. */
const step = (j: number) => `d *= r${j} * (1.0 - 2.0 * x); x = r${j} * x * (1.0 - x);`;
const stepNoD = (j: number) => `x = r${j} * x * (1.0 - x);`;

const FRAG = `#version 300 es
precision highp float;
${GLSL_PALETTE}
uniform vec2  u_res;
uniform vec2  u_origin;
uniform vec2  u_center;
uniform float u_px;
uniform vec2  u_rot;    // (cos, sin) of the window rotation
uniform float u_w[8];
uniform float u_x0;
uniform int   u_warm;   // warm-up bars (8 steps each)
uniform int   u_bars;   // accumulated bars
uniform int   u_taps;
uniform float u_aa;     // final device px per rendered px
uniform float u_hue;
uniform float u_pulse;
uniform float u_fill;
uniform float u_lineA;
uniform float u_edge;   // order / chaos edge width, device px
out vec4 o;

const float OUTSIDE = 1e4;
// order starts a hair below λ = 0: a finite-N estimate of a weakly chaotic orbit dips just below
// zero, which would scatter isolated ordered specks through the chaos
const float EDGE = -0.04;

// λ at (A, B); OUTSIDE when the orbit leaves [0, 1] (r > 4 somewhere in the bar)
float lyap(vec2 ab) {
  float r0 = mix(ab.x, ab.y, u_w[0]), r1 = mix(ab.x, ab.y, u_w[1]);
  float r2 = mix(ab.x, ab.y, u_w[2]), r3 = mix(ab.x, ab.y, u_w[3]);
  float r4 = mix(ab.x, ab.y, u_w[4]), r5 = mix(ab.x, ab.y, u_w[5]);
  float r6 = mix(ab.x, ab.y, u_w[6]), r7 = mix(ab.x, ab.y, u_w[7]);
  float x = u_x0;
  for (int b = 0; b < 16; b++) {
    if (b >= u_warm) break;
    ${[0, 1, 2, 3].map(stepNoD).join(' ')}
    x = clamp(x, -2.0, 2.0);
    ${[4, 5, 6, 7].map(stepNoD).join(' ')}
    x = clamp(x, -2.0, 2.0);
  }
  float s = 0.0;
  float d;
  for (int b = 0; b < 32; b++) {
    if (b >= u_bars) break;
    d = 1.0;
    ${[0, 1, 2, 3].map(step).join(' ')}
    s += log(clamp(abs(d), 1e-30, 1e30));
    x = clamp(x, -2.0, 2.0);
    d = 1.0;
    ${[4, 5, 6, 7].map(step).join(' ')}
    s += log(clamp(abs(d), 1e-30, 1e30));
    x = clamp(x, -2.0, 2.0);
  }
  if (x < 0.0 || x > 1.0) return OUTSIDE;
  return s / float(u_bars * 8);
}

// coverage of a line of width w (rendered px) at distance dpx (rendered px) from its centre
float lineCov(float dpx, float w) {
  return clamp(max(w, 1.0) * 0.5 + 0.5 - dpx, 0.0, 1.0) * min(w, 1.0);
}

vec3 shade(float lam, float fw) {
  // outside the domain (r > 4): a flat field close to the grain of the chaos beside it
  if (lam >= OUTSIDE) return mix(u_bg, u_ink, 0.025);
  if (lam >= EDGE) return mix(u_bg, u_ink, min(0.10, 0.06 * max(lam, 0.0)));
  lam -= EDGE;
  float depth = clamp(-lam / 1.5, 0.0, 1.0);
  vec3 col = mix(u_bg, ramp(pp(u_hue + 0.6 * depth)), u_fill);
  // topographic contours every 0.25 of λ, rippling outwards on beats; faded where they crowd
  float c = lam / 0.25 + 0.6 * u_pulse;
  float dpx = abs(fract(c + 0.5) - 0.5) * 0.25 / fw;
  float spacing = 0.25 / fw;
  float wl = 1.0 / u_aa;
  col = mix(col, u_ink, u_lineA * lineCov(dpx, wl) * smoothstep(2.5, 6.0, spacing));
  // the edge of order (λ = 0), drawn on the ordered side: crisp ink
  float d0 = -lam / min(fw, 0.6);
  float w0 = u_edge / u_aa;
  col = mix(col, u_ink, 0.9 * clamp(max(w0, 1.0) + 0.5 - d0, 0.0, 1.0) * min(w0, 1.0));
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
  float lams[4];
  float mean = 0.0;
  for (int i = 0; i < 4; i++) {
    lams[i] = 0.0;
    if (i >= u_taps) break;
    vec2 q = (frag + tapOffset(i, u_taps) - u_origin) * u_px;
    vec2 ab = u_center + vec2(u_rot.x * q.x - u_rot.y * q.y, u_rot.y * q.x + u_rot.x * q.y);
    float l = lyap(ab);
    lams[i] = l;
    mean += l >= OUTSIDE ? 0.7 : l;
  }
  mean /= float(u_taps);
  // λ change per rendered px (contour anti-aliasing); floor keeps flat fields from dividing by ~0
  float fw = max(fwidth(mean), 1e-4);
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (i >= u_taps) break;
    acc += shade(lams[i], fw);
  }
  // ±½ LSB dither (interleaved gradient noise): smooth λ fields at deep zoom would otherwise band in 8 bits
  float n = fract(52.9829189 * fract(dot(frag, vec2(0.06711056, 0.00583715)))) - 0.5;
  o = vec4(acc / float(u_taps) + n / 255.0, 1.0);
}
`;

const UNIFORMS = [
  'u_res', 'u_origin', 'u_center', 'u_px', 'u_rot', 'u_w', 'u_x0', 'u_warm', 'u_bars', 'u_taps', 'u_aa',
  'u_hue', 'u_pulse', 'u_fill', 'u_lineA', 'u_edge', ...PALETTE_UNIFORMS,
] as const;
type U = (typeof UNIFORMS)[number];

// ─── renderer ─────────────────────────────────────────────────────────────────

class LyapunovRenderer implements FractalRenderer {
  private readonly gl: WebGL2RenderingContext;
  private readonly prog: QuadProgram<U>;
  private song: LyapSong | null = null;
  private analysis: Analysis | null = null;
  private hue = 0;
  /** Live weights (eased in music time) and scratch buffers. */
  private readonly w = new Float32Array(SLOTS);
  private readonly target = new Float32Array(SLOTS);
  private readonly scratch = new Float32Array(SLOTS);
  private readonly upload = new Float32Array(SLOTS);
  private lastTime: number | null = null;
  private targetKey = '';
  private disposed = false;

  constructor(target: GLTarget) {
    this.gl = target.gl;
    this.prog = createQuadProgram(target.gl, FRAG, UNIFORMS, 'lyapunov');
  }

  setSong(song: SongContext): void {
    const continuing = song.live && this.song !== null;
    this.analysis = song.analysis;
    this.song = lyapSong(song.analysis, song.profile.onset);
    this.hue = song.signature.hue;
    this.targetKey = '';
    // live sound: a new snapshot of the same stream, so the rhythm keeps easing from where it is
    if (continuing) return;
    this.w.set(this.song.pattern);
    this.lastTime = null;
  }

  /** Advance the rhythm weights for this draw (music time, so frame-rate independent). */
  private stepRhythm(s: LyapSong, t: number | null, still: boolean, clock: number | null = t): void {
    if (t == null || clock == null) {
      this.w.set(s.pattern);
      this.lastTime = null;
      return;
    }
    const key = `${Math.floor(t / s.slotSec)}`;
    if (key !== this.targetKey) {
      rhythmTarget(s, t, this.target, this.scratch);
      this.targetKey = key;
    }
    const dt = this.lastTime == null ? -1 : clock - this.lastTime;
    this.lastTime = clock;
    if (still || dt < 0 || dt > 0.25) {
      // a still frame, the first live frame or a seek: jump straight to the target
      this.w.set(this.target);
      return;
    }
    if (dt === 0) return; // paused: keep the picture
    const k = 1 - Math.exp(-W_EASE * dt);
    for (let j = 0; j < SLOTS; j++) this.w[j] += (this.target[j] - this.w[j]) * k;
  }

  draw(p: DrawParams): void {
    if (this.disposed) return;
    const gl = this.gl;
    if (gl.isContextLost()) return;
    const fs = p.fs;
    if (!this.song || this.analysis !== fs.analysis) {
      this.analysis = fs.analysis;
      this.song = lyapSong(fs.analysis, fs.profile.onset);
      this.w.set(this.song.pattern);
      this.lastTime = null;
      this.targetKey = '';
    }
    const s = this.song;
    // live sound: time is the snapshot's "now" (constant between snapshots), so the easing runs on
    // the seconds of sound heard (which, unlike fs.phase, also advance under reduced motion)
    this.stepRhythm(s, fs.time, p.still, fs.live ? fs.live.heardSec : fs.time);

    const pr = fs.profile;
    const portrait = fs.time == null;
    const za = portrait ? 0 : clampZ((fs.amp - pr.meanAmp) / pr.ampSpread);
    const zf = portrait ? 0 : clampZ((fs.freq - pr.meanFreq) / pr.freqSpread);
    const zt = portrait ? 0 : clampZ((fs.tex - pr.meanTex) / pr.texSpread);
    const pulse = portrait ? 0 : fs.pulse;
    const ta = Math.tanh(za);

    // window: brightness along the diagonal, texture across it (kept inside [2, 4]² at zoom 1)
    const offA0 = 0.05 * zf + 0.04 * zt, offB0 = 0.05 * zf - 0.04 * zt;
    const zoom = Math.max(1e-6, p.view.zoom);
    const offA = offA0 / zoom, offB = offB0 / zoom;
    const half = Math.max(1, p.frame.half);
    const scale = s.scale * (1 - 0.06 * ta);
    const rc = Math.cos(s.rot), rs = Math.sin(s.rot);

    const W = Math.max(1, Math.round(p.width)), H = Math.max(1, Math.round(p.height));
    beginFrame(gl, W, H);
    const prog = this.prog;
    const u = prog.u;
    prog.use();
    setPaletteUniforms(gl, u, p.palette);
    gl.uniform2f(u.u_res, W, H);
    // GL fragment y runs upwards: the frame centre (y from the top) is at H − cy
    gl.uniform2f(u.u_origin, p.frame.cx, H - p.frame.cy);
    // world y grows downwards, B upwards (like Julia's imaginary axis)
    // pan in screen directions: the view offset is rotated with the window
    const vx = p.view.x * s.scale, vy = -p.view.y * s.scale;
    gl.uniform2f(u.u_center, s.cA + rc * vx - rs * vy + offA, s.cB + rs * vx + rc * vy + offB);
    gl.uniform1f(u.u_px, scale / (half * zoom));
    gl.uniform2f(u.u_rot, rc, rs);
    for (let j = 0; j < SLOTS; j++) this.upload[j] = shapeW(this.w[j]);
    gl.uniform1fv(u.u_w, this.upload);
    gl.uniform1f(u.u_x0, 0.5 + 0.02 * pulse);
    const full = p.quality === 'full';
    const lite = p.lite && !full;
    gl.uniform1i(u.u_warm, lite ? 4 : 6);
    gl.uniform1i(u.u_bars, full ? 20 : lite ? 8 : 12);
    const big = W * H > 6e6;
    gl.uniform1i(u.u_taps, full ? (big ? 2 : 4) : lite || big ? 1 : 2);
    gl.uniform1f(u.u_aa, Math.max(1, p.pxScale || 1));
    gl.uniform1f(u.u_hue, this.hue + p.hue);
    gl.uniform1f(u.u_pulse, pulse);
    // a beat lifts the ordered fill and flashes the order / chaos edge (flat, no glow)
    gl.uniform1f(u.u_fill, clamp(0.85 + 0.15 * ta + 0.12 * pulse, 0.6, 1));
    gl.uniform1f(u.u_edge, 1.4 + 1.6 * pulse);
    gl.uniform1f(u.u_lineA, 0.32 + 0.12 * Math.tanh(zt));
    prog.draw();
    gl.useProgram(null);
  }

  liveConstant(): null {
    return null;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.prog.dispose();
  }
}

export const LYAPUNOV_STYLE: StyleImpl<GLTarget> = {
  maxZoom: LYAP_MAX_ZOOM,
  adaptive: true,
  minDraftScale: 0.5,
  settleDelayMs: 140,
  create(target) {
    try {
      return new LyapunovRenderer(target);
    } catch (err) {
      console.error('[lyapunov] renderer could not be created', err);
      return null;
    }
  },
};
