/**
 * Sculpture: a quaternion Julia set, the song's own c lifted into 4D (q ← q² + c), ray-marched
 * with Hart's distance estimator in WebGL2. Interaction 'orbit'.
 * Renderer contract: ./registry.ts (§6 for the orbit camera input).
 *
 * The object. A quaternion Julia set with c = a + b·u (u a unit imaginary) is the complex Julia set
 * K(a + |b|i) turned about u, so its silhouette is decided by where the complex c sits. The song's θ
 * (the same angle the 2D view uses) picks a point on SHAPE_PATH, a curve around the Mandelbrot set's
 * upper edge from round gourds through the rabbit and 2/5 bulbs to chains of beads, so songs get
 * clearly different solids. That complex c is tilted out of the i axis by ψ (complexity) at the
 * azimuth φ (tempo) and lifted into quaternions:
 *     c = (c_r, c_i·cos ψ, c_i·sin ψ·sin φ, c_i·sin ψ·cos φ),   q = (x, −z, y, w₀)  for the world point
 * World y is up, so the horizontal plane y = 0 lies in the quaternion plane spanned by 1 and i. The
 * tilt breaks the mirror symmetry in y and leans the solid's axis of revolution per song. (An
 * optional equator hairline, u_eqa, is kept in the shader but switched off: it stepped like a crack.)
 *
 * Look: a flat background, a half-Lambert palette tone with soft
 * DE ambient occlusion, the ramp phase from the orbit trap, a 1 px ink outline from near-miss rays
 * (silhouettes and occlusion contours, like a pen drawing). No specular, glow or fog. On Paper
 * (light background, dark ramp) the tone is inverted so shadows read dark.
 *
 * Live mapping (z = (value − mean) / per-song spread, clamped to ±2; see qjuliaC / qjuliaCamera):
 *   brightness  θ = sig.θ + JULIA_THETA_SWING·z_f        (moves c along the shape path)
 *   loudness    w₀ += 0.12·(1 − tanh(0.9·z_a))²          (the slice moves through 4D: loud = full and
 *               r = 1 + 0.05·tanh(0.9·z_a)                massive, quiet = slender; r scales c)
 *   texture     ψ = 0.4 + 0.6·(fdN − 0.5) + 0.45·tanh(z_t) (tilts c out of the slice)
 *   beat        r += 0.004·pulse, camera dolly −3 %·pulse, tone +0.07·pulse
 *   phase       yaw += 0.06 rad per playing second (stops when paused / under reduced motion)
 *   energy      w₀ += 0.12·(energy − 0.5)                (per song)
 *   tempo       φ = 2π·(tempo − 0.5)                      (per song)
 * The camera orbits the portrait solid's body centre at a distance scaled per song (fit, from the
 * body's radius; stray fragments ignored) so every portrait fills the frame alike.
 *
 * Quality. Every frame uses the same iteration count (12), so the solid never changes shape between
 * a draft and the settled frame; drafts trade samples, steps and resolution only.
 *   draft   1 tap, 112 steps (80 when lite or on a touch device), at the host's adaptive scale
 *   full    progressive: 4 jittered single-tap passes (2 on phones / huge canvases) accumulated
 *           in an RGBA8 FBO and blitted, so settling never stalls one long frame
 *   still   thumbnails / snapshots: one call, 2×2 rotated-grid taps (2 taps for big canvases)
 */
import type { Analysis, SongStats } from '../core/types.ts';
import { complexityOf } from '../core/derive.ts';
import type { DrawParams, FractalRenderer, GLTarget, SongContext, StyleImpl } from './registry.ts';
import { beginFrame, createQuadProgram, GLSL_PALETTE, PALETTE_UNIFORMS, setPaletteUniforms, type QuadProgram } from './glquad.ts';
import { JULIA_THETA_SWING, juliaSignature, type JuliaSignature } from './julia.ts';
import { profileOf } from './frameState.ts';
import type { ViewState } from './view.ts';

// ─── song constants and the live constant c ───────────────────────────────────

/** Per-song inputs of the Sculpture (all pure functions of the analysis; cached). */
export interface QJuliaSong {
  /** Base angle on the cardioid (radians): the same θ as the 2D Julia (it picks the place on the path). */
  theta: number;
  /** Palette phase offset (the song's Julia hue, so the song keeps its colour across styles). */
  hue: number;
  /** Out-of-slice tilt of c from the song's complexity (radians). */
  tilt: number;
  /** Azimuth of the tilt around the i axis from the song's tempo (radians): leans the solid. */
  phi: number;
  /** The 3D slice's fourth coordinate from the song's energy (loudness adds to it live). */
  w0: number;
  meanAmp: number; ampSpread: number;
  meanFreq: number; freqSpread: number;
  meanTex: number; texSpread: number;
  /** Camera fit: the portrait solid's radius divided by the reference radius (≈ 1). */
  fit: number;
  /** Centre of the portrait solid's body (world): the camera orbits it. */
  center: [number, number, number];
}

export interface QJuliaConstant {
  /** The 4D constant (1, i, j, k). */
  c: [number, number, number, number];
  /** The complex constant before the tilt (a point on the shape path near the Mandelbrot set's edge). */
  c2: [number, number];
  /** Radius factor applied to the path point (loudness, beat). */
  r: number;
  /** Tilt out of the slice (radians). */
  psi: number;
  /** The slice's fourth coordinate. */
  w0: number;
}

/**
 * The shape path. A quaternion Julia set with c = a + b·u (u a unit imaginary) is the complex
 * Julia set K(a + |b|i) turned about u, so its silhouette is decided by where the complex c sits.
 * Points just inside the main cardioid (what the 2D view's θ alone gives) are all near-round discs,
 * which made every song the same ribbed gourd. Instead the song's θ is spread along this path
 * around the Mandelbrot set's upper edge, through regions whose sets look clearly different in 3D:
 * round gourds (right), the 1/4 bulb, the rabbit (1/3 bulb, twisted lobes with holes), the 2/5 bulb
 * (shells with a tail) and the basilica side (spindles of beads). Catmull-Rom through the points, so
 * the live brightness swing moves c smoothly between neighbours.
 */
const SHAPE_PATH: readonly (readonly [number, number])[] = [
  [0.31, 0.2], [0.28, 0.53], [0.0, 0.68], [-0.12, 0.745], [-0.2, 0.8],
  [-0.5, 0.56], [-0.62, 0.42], [-0.75, 0.12], [-1.0, 0.05],
];
/** The 2D Julia's θ range (turns) that maps onto the whole path (julia.ts: τ·(0.12 + 0.32·u)). */
const PATH_T0 = 0.12;
const PATH_T1 = 0.44;

function pathPoint(theta: number): [number, number] {
  const t = Math.max(0, Math.min(1, (theta / (2 * Math.PI) - PATH_T0) / (PATH_T1 - PATH_T0)));
  const L = SHAPE_PATH;
  const u = t * (L.length - 1);
  const i = Math.min(L.length - 2, Math.floor(u));
  const f = u - i;
  const P = (j: number) => L[Math.max(0, Math.min(L.length - 1, j))];
  const cr = (k: 0 | 1) => {
    const p0 = P(i - 1)[k], p1 = P(i)[k], p2 = P(i + 1)[k], p3 = P(i + 2)[k];
    return 0.5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (3 * p1 - p0 - 3 * p2 + p3) * f * f * f);
  };
  return [cr(0), cr(1)];
}

const R_SWING = 0.05;
const R_BEAT = 0.004;
/** Tilt ψ = TILT_BASE + TILT_SONG·(fdN − 0.5) + TILT_SWING·tanh(z_t). */
const TILT_BASE = 0.4;
const TILT_SONG = 0.6;
const TILT_SWING = 0.45;
/** Per-song slice offset from energy (spec): w₀ += W0_ENERGY·(energy − 0.5). */
const W0_ENERGY = 0.12;
/**
 * Loudness moves the 3D slice through the 4th dimension: w₀ += W0_LOUD·g², g = 1 − tanh(0.9·z_a)
 * (0 when loud, 1 for the portrait, 2 when quiet). Loud passages cut the solid through its middle
 * (full and massive), quiet ones off-centre (slender; thin necks and lobes fall away). The portrait
 * slice stays near the middle, where the song's shape reads best and chains of beads stay joined.
 */
const W0_LOUD = 0.12;
const MAX_ITER = 12;
const BAILOUT = 256;
/** Radius of the portrait solid that the camera's home distance frames well. */
const FIT_REF = 1.35;

const clampZ = (z: number) => Math.max(-2, Math.min(2, z));
const norm = (v: number, lo: number, hi: number) => Math.max(0, Math.min(1, (v - lo) / (hi - lo)));

const songCache = new WeakMap<object, QJuliaSong>();

/**
 * The Sculpture's per-song constants. Accepts the full Analysis (exact spreads, FD from the
 * features) or SongStats (cards / panels without features: same θ, tilt and slice).
 */
export function qjuliaSong(src: Analysis | SongStats): QJuliaSong {
  const hit = songCache.get(src);
  if (hit) return hit;
  const isAnalysis = 'stats' in src && 'features' in src;
  const stats: SongStats = isAnalysis ? (src as Analysis).stats : (src as SongStats);
  const sig: JuliaSignature = juliaSignature(src);
  const fdRaw = isAnalysis ? complexityOf(src as Analysis) : stats.complexity;
  const fdN = norm(Number.isFinite(fdRaw) ? fdRaw : 1.5, 1.3, 1.75);
  const e = Math.max(0, Math.min(1, Number.isFinite(stats.energy) ? stats.energy : 0.5));
  const tempo = norm(stats.bpm || 0, 70, 160);
  const prof = isAnalysis ? profileOf(src as Analysis) : null;
  const base = {
    theta: sig.theta,
    hue: sig.hue,
    tilt: TILT_BASE + TILT_SONG * (fdN - 0.5),
    phi: 2 * Math.PI * (tempo - 0.5),
    w0: W0_ENERGY * (e - 0.5),
    meanAmp: sig.meanAmp, ampSpread: sig.ampSpread,
    meanFreq: sig.meanFreq, freqSpread: sig.freqSpread,
    meanTex: prof ? prof.meanTex : 0.5, texSpread: prof ? prof.texSpread : 0.2,
  };
  const pc = constantOf(base, base.meanAmp, base.meanFreq, base.meanTex, 0);
  const body = solidBody(pc);
  const song: QJuliaSong = { ...base, fit: Math.max(0.75, Math.min(1.3, body.radius / FIT_REF)), center: body.center };
  songCache.set(src, song);
  return song;
}

function constantOf(
  s: Omit<QJuliaSong, 'fit' | 'center'>, amp: number, freq: number, tex: number, pulse: number,
): QJuliaConstant {
  const zf = clampZ((freq - s.meanFreq) / s.freqSpread);
  const za = clampZ((amp - s.meanAmp) / s.ampSpread);
  const zt = clampZ((tex - s.meanTex) / s.texSpread);
  const theta = s.theta + JULIA_THETA_SWING * zf;
  const r = 1 + R_SWING * Math.tanh(0.9 * za) + R_BEAT * Math.max(0, pulse);
  const [pr, pi] = pathPoint(theta);
  const cr = pr * r, ci = pi * r;
  const psi = s.tilt + TILT_SWING * Math.tanh(zt);
  const g = 1 - Math.tanh(0.9 * za);
  const w0 = s.w0 + W0_LOUD * g * g;
  // c = cr + ci·u, u = (cos ψ, sin ψ·sin φ, sin ψ·cos φ) in (i, j, k): leaning u out of the i axis
  // breaks the mirror symmetry in y and turns the solid's axis of revolution per song
  const sp = Math.sin(psi);
  return { c: [cr, ci * Math.cos(psi), ci * sp * Math.sin(s.phi), ci * sp * Math.cos(s.phi)], c2: [cr, ci], r, psi, w0 };
}

/**
 * The Sculpture's live constant for the song and the (smoothed) audio state. The portrait is
 * { amp: meanAmp, freq: meanFreq, tex: meanTex, pulse: 0 }. Use it for panels / readouts.
 */
export function qjuliaC(
  song: QJuliaSong,
  s: { amp: number; freq: number; tex: number; pulse: number },
): QJuliaConstant {
  return constantOf(song, s.amp, s.freq, s.tex, s.pulse);
}

/** Quaternion square + c on plain numbers (CPU twin of the shader's iteration). */
function escapes(x: number, y: number, z: number, w: number, c: readonly number[]): boolean {
  for (let i = 0; i < MAX_ITER; i++) {
    const nx = x * x - y * y - z * z - w * w + c[0];
    const k = 2 * x;
    y = k * y + c[1];
    z = k * z + c[2];
    w = k * w + c[3];
    x = nx;
    if (x * x + y * y + z * z + w * w > BAILOUT) return true;
  }
  return false;
}

/**
 * The main body of the solid drawn for `k` (the 12-iteration level set in the slice), sampled on a
 * 40³ voxel grid: the 26-connected pieces at least 12 % the size of the largest (beads of a chain
 * whose necks are thinner than a voxel still count). Returns the centre of their bounding box and
 * the farthest body point from it. A small detached piece (an off-axis slice through a bead, or a
 * set just outside the Mandelbrot set) therefore cannot inflate the fit and shrink the portrait,
 * holes in twisted sets cannot shrink it, and off-centre solids (chains) are framed centred. ~3 ms.
 */
function solidBody(k: QJuliaConstant): { radius: number; center: [number, number, number] } {
  const N = 40;
  const R = escapeRadius(k.c);
  const B = Math.min(2.4, Math.sqrt(Math.max(0.01, R * R - k.w0 * k.w0)));
  const h = (2 * B) / N;
  const at = (i: number) => -B + (i + 0.5) * h;
  const inside = new Uint8Array(N * N * N);
  for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const px = at(x), py = at(y), pz = at(z);
    if (px * px + py * py + pz * pz > B * B) continue;
    if (!escapes(px, -pz, py, k.w0, k.c)) inside[(z * N + y) * N + x] = 1;
  }
  // 26-connected components
  const label = new Int32Array(N * N * N);
  const stack = new Int32Array(N * N * N);
  const sizes: number[] = [0];
  for (let s0 = 0; s0 < inside.length; s0++) {
    if (!inside[s0] || label[s0]) continue;
    const id = sizes.length;
    let sp = 0, count = 0;
    stack[sp++] = s0;
    label[s0] = id;
    while (sp > 0) {
      const i = stack[--sp];
      count++;
      const x = i % N, y = ((i / N) | 0) % N, z = (i / (N * N)) | 0;
      for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy, nz = z + dz;
        if (nx < 0 || ny < 0 || nz < 0 || nx >= N || ny >= N || nz >= N) continue;
        const j = (nz * N + ny) * N + nx;
        if (inside[j] && !label[j]) { label[j] = id; stack[sp++] = j; }
      }
    }
    sizes.push(count);
  }
  const most = Math.max(0, ...sizes);
  if (most === 0) return { radius: 0.6, center: [0, 0, 0] };
  const isBody = (i: number) => label[i] > 0 && sizes[label[i]] >= 0.12 * most;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < label.length; i++) {
    if (!isBody(i)) continue;
    const p = [at(i % N), at(((i / N) | 0) % N), at((i / (N * N)) | 0)];
    for (let a = 0; a < 3; a++) { if (p[a] < lo[a]) lo[a] = p[a]; if (p[a] > hi[a]) hi[a] = p[a]; }
  }
  const center: [number, number, number] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  let r2 = 0;
  for (let i = 0; i < label.length; i++) {
    if (!isBody(i)) continue;
    const dx = at(i % N) - center[0], dy = at(((i / N) | 0) % N) - center[1], dz = at((i / (N * N)) | 0) - center[2];
    r2 = Math.max(r2, dx * dx + dy * dy + dz * dz);
  }
  return { radius: Math.max(0.6, Math.sqrt(r2) + 0.5 * h), center };
}

/** Every point of the (4D) set lies within this radius: |q| > R ⇒ escape. */
function escapeRadius(c: readonly number[]): number {
  const m = Math.hypot(c[0], c[1], c[2], c[3]);
  return (1 + Math.sqrt(1 + 4 * m)) / 2;
}

// ─── the orbit camera ─────────────────────────────────────────────────────────

export interface QJuliaCamera {
  yaw: number;
  pitch: number;
  distance: number;
  /** Camera position and orthonormal basis (world y up). */
  pos: [number, number, number];
  forward: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
}

export const QJULIA_HOME_YAW = 0.6;
export const QJULIA_HOME_PITCH = 0.35;
export const QJULIA_HOME_DISTANCE = 3.2;
/** Focal length in units of the frame's half short side (tan of the half field of view = 0.5). */
const FOCAL = 2;

/**
 * The camera for an orbit view state (registry §8): yaw = 0.6 + x·π + 0.06·phase,
 * pitch = clamp(0.35 − y·π/2, ±1.3), distance = clamp(3.2 / √zoom, 1.7, 6)·fit·(1 − 0.03·pulse).
 * The camera orbits `center` (the song's body centre). Thumbnails and the live view use the same
 * function, so HOME_VIEW frames them identically.
 */
export function qjuliaCamera(
  view: ViewState, phase: number, pulse: number, fit = 1, center: readonly number[] = [0, 0, 0],
): QJuliaCamera {
  const yaw = QJULIA_HOME_YAW + view.x * Math.PI + 0.06 * phase;
  const pitch = Math.max(-1.3, Math.min(1.3, QJULIA_HOME_PITCH - (view.y * Math.PI) / 2));
  const zoom = Math.max(1e-3, view.zoom);
  const distance = Math.max(1.7, Math.min(6, QJULIA_HOME_DISTANCE / Math.sqrt(zoom))) * fit * (1 - 0.03 * Math.max(0, pulse));
  const cp = Math.cos(pitch);
  const off = [distance * Math.sin(yaw) * cp, distance * Math.sin(pitch), distance * Math.cos(yaw) * cp];
  const pos: [number, number, number] = [center[0] + off[0], center[1] + off[1], center[2] + off[2]];
  const forward: [number, number, number] = [-off[0] / distance, -off[1] / distance, -off[2] / distance];
  // right = normalize(forward × worldUp)
  let rx = -forward[2], rz = forward[0];
  const rl = Math.hypot(rx, rz) || 1;
  rx /= rl; rz /= rl;
  const right: [number, number, number] = [rx, 0, rz];
  // up = right × forward
  const up: [number, number, number] = [
    right[1] * forward[2] - right[2] * forward[1],
    right[2] * forward[0] - right[0] * forward[2],
    right[0] * forward[1] - right[1] * forward[0],
  ];
  return { yaw, pitch, distance, pos, forward, right, up };
}

// ─── shader ───────────────────────────────────────────────────────────────────

const FRAG = `#version 300 es
precision highp float;
${GLSL_PALETTE}
uniform vec2  u_origin;   // frame centre, GL px (y up)
uniform float u_focal;    // backing px per unit of tan (FOCAL · frame.half)
uniform vec3  u_ro, u_fwd, u_right, u_up;
uniform vec3  u_light;    // key light direction (world, towards the light)
uniform vec4  u_c;
uniform float u_w0;
uniform float u_rb;       // bounding sphere radius
uniform float u_fit;      // the song's solid radius / reference (scene scale)
uniform int   u_steps;
uniform int   u_taps;
uniform vec2  u_jitter;   // single-tap sub-pixel offset (progressive passes)
uniform float u_olw;      // outline half width, backing px
uniform float u_eqw;      // equator half width, backing px
uniform float u_eqa;      // equator opacity (0: not drawn)
uniform float u_hue;
uniform float u_light01;  // 1 for light palettes (Paper)
uniform float u_pulse;
uniform float u_pxs;      // display px per backing px (≥ 1)
out vec4 o;

const int ITER = ${MAX_ITER};
const float BAIL = ${BAILOUT.toFixed(1)};

vec4 qsq(vec4 q) { return vec4(q.x * q.x - dot(q.yzw, q.yzw), 2.0 * q.x * q.yzw); }
// world (y up) → quaternion slice: real = x, i = −z (away from the camera at yaw 0), j = y, k = w0
vec4 toQ(vec3 p) { return vec4(p.x, -p.z, p.y, u_w0); }

// Hart's distance estimate with the scalar running derivative |dq|² ← 4|q|²|dq|²
float de(vec3 p) {
  vec4 z = toQ(p);
  float md2 = 1.0;
  float mz2 = dot(z, z);
  for (int i = 0; i < ITER; i++) {
    md2 *= 4.0 * mz2;
    z = qsq(z) + u_c;
    mz2 = dot(z, z);
    if (mz2 > BAIL) break;
  }
  mz2 = max(mz2, 1e-20);
  return 0.25 * sqrt(mz2 / md2) * log(mz2);
}

// the same iteration, returning the orbit trap min |q|² (colour only)
float trapOf(vec3 p) {
  vec4 z = toQ(p);
  float tr = dot(z, z);
  for (int i = 0; i < ITER; i++) {
    z = qsq(z) + u_c;
    float m = dot(z, z);
    tr = min(tr, m);
    if (m > BAIL) break;
  }
  return tr;
}

// IQ's tetrahedral gradient: 4 DE taps
vec3 normalAt(vec3 p, float h) {
  const vec2 k = vec2(1.0, -1.0);
  return normalize(k.xyy * de(p + k.xyy * h) + k.yyx * de(p + k.yyx * h) +
                   k.yxy * de(p + k.yxy * h) + k.xxx * de(p + k.xxx * h));
}

vec2 sphere(vec3 ro, vec3 rd, float r) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - r * r;
  float h = b * b - c;
  if (h < 0.0) return vec2(-1.0);
  h = sqrt(h);
  return vec2(-b - h, -b + h);
}

// pixel coverage of a line of half width hw at distance d (both backing px), box-filtered
float cover(float d, float hw) { return clamp(hw + 0.5 - d, 0.0, 1.0); }

vec3 shade(vec2 frag) {
  vec2 uv = frag - u_origin;
  vec3 rd = normalize(u_fwd * u_focal + uv.x * u_right + uv.y * u_up);
  vec2 tb = sphere(u_ro, rd, u_rb);
  if (tb.y < 0.0) return u_bg;
  float pa = 1.0 / u_focal;           // radians per backing px
  float t = max(tb.x, 0.0);
  float dip = 1e9;                    // closest near miss (px) at a local minimum of the distance
  float tdip = 0.0;                   // ... and its depth
  float prev = 1e9;
  float tprev = t;
  bool falling = false;
  bool hit = false;
  for (int i = 0; i < 256; i++) {
    if (i >= u_steps) break;
    float d = de(u_ro + rd * t);
    float px = d / (pa * t);          // distance in backing px at this depth
    if (px < 0.5) { hit = true; break; }
    if (falling && px > prev && prev < dip) { dip = prev; tdip = tprev; }
    falling = px < prev;
    prev = px;
    tprev = t;
    t += max(0.9 * d, 0.3 * pa * t);  // never stall on grazing rays
    if (t > tb.y) break;
  }
  if (!hit && t <= tb.y && prev < 2.0) hit = true;   // step budget ran out on the surface
  if (!hit && falling && prev < dip) dip = prev;
  // occlusion contours only where a real depth gap opens (not between neighbouring ridges)
  float gap = hit ? smoothstep(0.06, 0.22, (t - tdip) / u_fit) : 1.0;

  vec3 col = u_bg;
  if (hit) {
    vec3 p = u_ro + rd * t;
    float h = max(2.0 * pa * t / u_pxs, 2e-4);   // ~2 device px: calm normals, same in drafts
    vec3 n = normalAt(p, h);
    // soft ambient occlusion: how much the DE falls short of the offset along the normal
    float occ = 0.0;
    float sca = 1.0;
    for (int k = 1; k <= 3; k++) {
      float hh = 0.035 * u_fit * float(k * k);
      occ += (hh - de(p + n * hh)) * sca;
      sca *= 0.55;
    }
    float ao = clamp(1.0 - 3.2 * occ / u_fit, 0.0, 1.0);
    ao = 0.35 + 0.65 * ao;
    float dif = 0.5 + 0.5 * dot(n, u_light);   // half-Lambert
    dif *= dif;
    float tone = dif * ao;
    float tr = trapOf(p);
    vec3 surf = ramp(0.42 + 0.5 * pp(u_hue + 0.55 * sqrt(tr)));
    float amt = mix(0.22 + 0.62 * tone, 0.16 + 0.66 * (1.0 - tone), u_light01) + 0.07 * u_pulse;
    col = mix(u_bg, surf, clamp(amt, 0.0, 1.0));

    // the equator (y = 0), a quiet hairline in the live view only. Width from the surface's local
    // screen-space gradient of y, so the line keeps ~1 px at any slope.
    if (u_eqa > 0.0) {
    float f = t * pa;
    float ndr = dot(n, rd);
    ndr = ndr < 0.0 ? min(ndr, -0.2) : max(ndr, 0.2);
    float gr = f * (u_right.y - rd.y * dot(n, u_right) / ndr);
    float gu = f * (u_up.y - rd.y * dot(n, u_up) / ndr);
    float gy = max(sqrt(gr * gr + gu * gu), 1e-6);
    float eq = cover(abs(p.y) / gy, u_eqw * (1.0 + 0.6 * u_pulse));
    vec3 eqInk = mix(ramp(0.9), u_s3, 0.5);
    col = mix(col, eqInk, eq * u_eqa);
    }
  }
  // pen outline: silhouettes (misses) and occlusion contours (rays that grazed a nearer part)
  col = mix(col, u_ink, cover(dip, u_olw) * 0.88 * gap);
  return col;
}

vec2 tapOffset(int i, int n) {
  if (n == 1) return u_jitter;
  if (n == 2) return i == 0 ? vec2(-0.25, 0.25) : vec2(0.25, -0.25);
  if (i == 0) return vec2(-0.125, -0.375);
  if (i == 1) return vec2(0.375, -0.125);
  if (i == 2) return vec2(0.125, 0.375);
  return vec2(-0.375, 0.125);
}

void main() {
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (i >= u_taps) break;
    acc += shade(gl_FragCoord.xy + tapOffset(i, u_taps));
  }
  o = vec4(acc / float(u_taps), 1.0);
}
`;

const UNIFORMS = [
  'u_origin', 'u_focal', 'u_ro', 'u_fwd', 'u_right', 'u_up', 'u_light', 'u_c', 'u_w0', 'u_rb', 'u_fit',
  'u_steps', 'u_taps', 'u_jitter', 'u_olw', 'u_eqw', 'u_eqa', 'u_hue', 'u_light01', 'u_pulse', 'u_pxs', ...PALETTE_UNIFORMS,
] as const;
type Prog = QuadProgram<(typeof UNIFORMS)[number]>;

/** Rotated-grid sub-pixel offsets, used one per progressive pass. */
const JITTER: readonly [number, number][] = [[-0.125, -0.375], [0.375, -0.125], [0.125, 0.375], [-0.375, 0.125]];

const STEPS_FULL = 160;
const STEPS_DRAFT = 112;
const STEPS_LITE = 80;
const STEPS_THUMB = 128;

// ─── renderer ─────────────────────────────────────────────────────────────────

function isTouchDevice(): boolean {
  try {
    return typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
  } catch {
    return false;
  }
}

class QJuliaRenderer implements FractalRenderer {
  private readonly gl: WebGL2RenderingContext;
  private readonly prog: Prog;
  private readonly touch = isTouchDevice();
  private song: QJuliaSong | null = null;
  private lastC: [number, number] | null = null;
  private disposed = false;
  // progressive accumulation (live view only)
  private fbo: WebGLFramebuffer | null = null;
  private tex: WebGLTexture | null = null;
  private fboW = 0;
  private fboH = 0;
  private passKey = '';
  private pass = 0;

  constructor(target: GLTarget) {
    this.gl = target.gl;
    this.prog = createQuadProgram(this.gl, FRAG, UNIFORMS, 'sculpture');
  }

  setSong(song: SongContext): void {
    this.song = qjuliaSong(song.analysis);
    this.passKey = '';
  }

  liveConstant(): [number, number] | null {
    return this.lastC;
  }

  draw(p: DrawParams): boolean {
    const gl = this.gl;
    if (this.disposed || gl.isContextLost()) return false;
    const song = this.song ?? qjuliaSong(p.fs.analysis);
    this.song = song;
    const fs = p.fs;
    const k = qjuliaC(song, { amp: fs.amp, freq: fs.freq, tex: fs.tex, pulse: fs.pulse });
    this.lastC = k.c2;
    const cam = qjuliaCamera(p.view, fs.phase, fs.pulse, song.fit, song.center);
    const W = Math.max(1, Math.round(p.width)), H = Math.max(1, Math.round(p.height));
    const px = W * H;
    const pxScale = Math.max(1, p.pxScale);

    // budgets (iterations are fixed: the solid's shape never depends on quality)
    const lite = p.lite || (this.touch && p.quality === 'draft');
    let steps: number, taps: number, passes = 1;
    if (p.still) {
      steps = p.purpose === 'thumbnail' ? STEPS_THUMB : STEPS_FULL;
      taps = px > 2.5e6 ? 2 : p.purpose === 'thumbnail' && px > 6e5 ? 2 : 4;
    } else if (p.quality === 'full') {
      steps = STEPS_FULL;
      taps = 1;
      passes = this.touch || px > 4.5e6 ? 2 : 4;
    } else {
      steps = lite ? STEPS_LITE : STEPS_DRAFT;
      taps = 1;
    }

    beginFrame(gl, W, H);
    const pr = this.prog;
    const u = pr.u;
    pr.use();
    setPaletteUniforms(gl, u, p.palette);
    const f = p.frame;
    gl.uniform2f(u.u_origin, f.cx, H - f.cy);
    gl.uniform1f(u.u_focal, FOCAL * Math.max(1, f.half));
    gl.uniform3f(u.u_ro, cam.pos[0], cam.pos[1], cam.pos[2]);
    gl.uniform3f(u.u_fwd, cam.forward[0], cam.forward[1], cam.forward[2]);
    gl.uniform3f(u.u_right, cam.right[0], cam.right[1], cam.right[2]);
    gl.uniform3f(u.u_up, cam.up[0], cam.up[1], cam.up[2]);
    // key light fixed to the camera: upper left, a little in front
    const L = [-0.45, 0.75, 0.5];
    const lw = [
      L[0] * cam.right[0] + L[1] * cam.up[0] - L[2] * cam.forward[0],
      L[0] * cam.right[1] + L[1] * cam.up[1] - L[2] * cam.forward[1],
      L[0] * cam.right[2] + L[1] * cam.up[2] - L[2] * cam.forward[2],
    ];
    const ll = Math.hypot(lw[0], lw[1], lw[2]) || 1;
    gl.uniform3f(u.u_light, lw[0] / ll, lw[1] / ll, lw[2] / ll);
    gl.uniform4f(u.u_c, k.c[0], k.c[1], k.c[2], k.c[3]);
    gl.uniform1f(u.u_w0, k.w0);
    const R = escapeRadius(k.c);
    gl.uniform1f(u.u_rb, Math.sqrt(Math.max(0.01, R * R - k.w0 * k.w0)) + 0.01);
    gl.uniform1f(u.u_fit, song.fit);
    gl.uniform1i(u.u_steps, steps);
    gl.uniform1i(u.u_taps, taps);
    // line weights in device px (a little heavier on dense screens), never thinner than ~1 backing
    // px (reduced-resolution drafts)
    const weight = Math.max(1, 0.7 * p.dpr * pxScale);
    const dev = (w: number) => Math.max(0.45, (0.5 * w * weight) / pxScale);
    gl.uniform1f(u.u_olw, dev(1.1));
    gl.uniform1f(u.u_eqw, dev(1.0));
    // equator hairline off: on the ray-marched surface it steps and reads as a render crack
    gl.uniform1f(u.u_eqa, 0);
    gl.uniform1f(u.u_hue, song.hue + p.hue);
    gl.uniform1f(u.u_light01, p.palette.light ? 1 : 0);
    gl.uniform1f(u.u_pulse, Math.max(0, Math.min(1, fs.pulse)));
    gl.uniform1f(u.u_pxs, pxScale);

    if (passes === 1) {
      this.passKey = '';
      gl.uniform2f(u.u_jitter, 0, 0);
      pr.draw();
      return false;
    }

    // progressive full quality: accumulate one jittered tap per call in an FBO, show the running mean
    const key = [W, H, f.cx, f.cy, f.half, cam.pos.join(), k.c.join(), k.w0, song.hue + p.hue, p.palette.id,
      p.palette.bg.join(), fs.pulse, p.dpr, pxScale].join('|');
    if (key !== this.passKey) { this.passKey = key; this.pass = 0; }
    if (!this.ensureFbo(W, H)) {
      // no FBO: fall back to one supersampled frame
      gl.uniform1i(u.u_taps, 4);
      gl.uniform2f(u.u_jitter, 0, 0);
      pr.draw();
      this.passKey = '';
      return false;
    }
    const j = JITTER[(this.pass * (4 / passes)) % 4];
    gl.uniform2f(u.u_jitter, j[0], j[1]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.viewport(0, 0, W, H);
    if (this.pass > 0) {
      gl.enable(gl.BLEND);
      gl.blendColor(0, 0, 0, 1 / (this.pass + 1));
      gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA);
    }
    pr.draw();
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.fbo);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.pass++;
    if (this.pass >= passes) {
      this.passKey = ''; // finished: a later full draw starts over
      return false;
    }
    return true;
  }

  private ensureFbo(w: number, h: number): boolean {
    const gl = this.gl;
    if (this.fbo && this.fboW === w && this.fboH === h) return true;
    if (!this.tex) this.tex = gl.createTexture();
    if (!this.fbo) this.fbo = gl.createFramebuffer();
    if (!this.tex || !this.fbo) return false;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!ok) { this.freeFbo(); return false; }
    this.fboW = w;
    this.fboH = h;
    this.pass = 0;
    this.passKey = '';
    return true;
  }

  private freeFbo() {
    const gl = this.gl;
    if (!gl.isContextLost()) {
      if (this.fbo) gl.deleteFramebuffer(this.fbo);
      if (this.tex) gl.deleteTexture(this.tex);
    }
    this.fbo = null;
    this.tex = null;
    this.fboW = this.fboH = 0;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.freeFbo();
    this.prog.dispose();
  }
}

export const QJULIA_STYLE: StyleImpl<GLTarget> = {
  maxZoom: 3,
  minZoom: 0.5,
  adaptive: true,
  minDraftScale: 0.4,
  settleDelayMs: 140,
  create(target) {
    try {
      return new QJuliaRenderer(target);
    } catch (err) {
      console.error('[qjulia] renderer could not be created', err);
      return null;
    }
  },
};
