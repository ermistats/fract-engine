/**
 * WebGL2 Julia renderer. One instance per canvas; usable on-screen or on a shared
 * canvas. Call dispose() when done: it releases the GL context.
 *
 *   const r = JuliaRenderer.create(canvas);       // null when WebGL2 is unavailable
 *   r.render(params, widthPx, heightPx, quality);  // quality: 'draft' (2 jittered taps) | 'full' (2×2 supersampled)
 *
 * Draft and full frames share one colouring (tone, contour bands, filaments, interior texture), so
 * pressing Play never switches the picture's style: drafts only trade samples and resolution.
 * `pxScale` tells the shader how many final device px one rendered px covers, so filaments and
 * contour lines keep their on-screen weight when a draft is rendered at reduced resolution.
 *
 * Colour model (flat): the palette background, a tone hugging the set, contour lines of the distance
 * estimate and crisp filaments in the ramp's strongest stop; a faint orbit-trap texture inside.
 */
import type { Analysis, SongStats } from '../core/types.ts';
import { complexityOf } from '../core/derive.ts';
import { cFromMultiplier } from '../dynamics/rotation.ts';
import type { Palette } from '../core/palettes.ts';
import type { ViewFrame, ViewState } from './view.ts';
import { profileOf } from './frameState.ts';

// ─── song signature ───────────────────────────────────────────────────────────

export interface JuliaSignature {
  /** Base angle on the main cardioid boundary (radians). */
  theta: number;
  /** Base radius factor (1 = exactly on the boundary). */
  r: number;
  /** Palette phase offset for this song. */
  hue: number;
  /** The song's mean loudness / brightness (0..1): the live modulation swings around these. */
  meanAmp: number;
  meanFreq: number;
  /** Per-song dynamic range (see SongProfile): the modulation is measured in these units. */
  ampSpread: number;
  freqSpread: number;
  /**
   * How r places c. 'scaled' (default): c = r·(w/2 − w²/4) with |w| = 1, a uniform enlargement of the
   * cardioid. 'multiplier': |w| = r, so r·e^{iθ} is the multiplier of the α fixed point
   * (dynamics/rotation.ts); used when θ and r were solved for, not styled.
   */
  param?: 'scaled' | 'multiplier';
}

const TAU = Math.PI * 2;

/** Map a value into 0..1 over [lo, hi]. */
const norm = (v: number, lo: number, hi: number) => Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
const clampZ = (z: number) => Math.max(-2, Math.min(2, z));

/** How far the music swings c: θ ± THETA_SWING per spread unit, r ± R_SWING (tanh). */
export const JULIA_THETA_SWING = 0.085;
export const JULIA_R_SWING = 0.03;

/**
 * Loudness gate on the brightness turn. `amp` is the song's own loudness scale (0 ≈ its quietest
 * sounding 5 %, silence ≤ 0.02), so the gate follows each song's dynamics, not absolute level.
 * Near silence the turn keeps JULIA_QUIET_FLOOR of its size (brightness is mostly noise there);
 * from JULIA_QUIET_HI up it is at full size.
 */
export const JULIA_QUIET_FLOOR = 0.15;
const JULIA_QUIET_LO = 0.05;
const JULIA_QUIET_HI = 0.45;

let calmQuiet = true;
const calmSubs = new Set<() => void>();
/** Whether quiet passages calm the brightness turn (default on). */
export function juliaCalmQuiet(): boolean { return calmQuiet; }
export function setJuliaCalmQuiet(on: boolean): void {
  if (on === calmQuiet) return;
  calmQuiet = on;
  for (const fn of calmSubs) fn();
}
export function subscribeJuliaCalmQuiet(fn: () => void): () => void {
  calmSubs.add(fn);
  return () => { calmSubs.delete(fn); };
}

/** How much of the brightness turn plays at loudness `amp` (JULIA_QUIET_FLOOR..1). */
export function juliaPresence(amp: number): number {
  const t = Math.max(0, Math.min(1, (amp - JULIA_QUIET_LO) / (JULIA_QUIET_HI - JULIA_QUIET_LO)));
  return JULIA_QUIET_FLOOR + (1 - JULIA_QUIET_FLOOR) * t * t * (3 - 2 * t);
}

const sigCache = new WeakMap<object, JuliaSignature>();

/**
 * The song's family of shapes. θ comes from timbre (log brightness), complexity (FD) and tempo,
 * so songs land on different stretches of the main cardioid: pinwheel spirals (θ/2π ≈ 0.12–0.25),
 * double spirals (≈ 0.25–0.33), rabbits (≈ 1/3) and snowflake bulbs (≈ 0.35–0.44).
 *
 * Accepts the full Analysis (exact: per-song dynamic range from the feature curves) or just the
 * SongStats (for cards / maps without features: same θ, r and hue; default dynamic range).
 * Pure and cached per object.
 */
export function juliaSignature(src: Analysis | SongStats): JuliaSignature {
  const hit = sigCache.get(src);
  if (hit) return hit;
  const isAnalysis = 'stats' in src && 'features' in src;
  const stats: SongStats = isAnalysis ? (src as Analysis).stats : (src as SongStats);
  const fdRaw = isAnalysis ? complexityOf(src as Analysis) : stats.complexity;
  const b = norm(Math.log2(Math.max(50, stats.brightness || 0)), Math.log2(BRIGHT_LO), Math.log2(BRIGHT_HI));
  const fd = norm(Number.isFinite(fdRaw) ? fdRaw : 1.5, 1.3, 1.75);
  const tempo = norm(stats.bpm || 0, 70, 160);
  const u = norm(0.3 * b + 0.45 * fd + 0.25 * tempo, 0.15, 0.85);
  const e = Math.max(0, Math.min(1, stats.energy || 0));
  const prof = isAnalysis ? profileOf(src as Analysis) : null;
  const sig: JuliaSignature = {
    theta: TAU * (0.12 + 0.32 * u),
    r: 1.03 + 0.012 * e,
    hue: (((0.35 * (stats.meanFreq || 0) + 0.2 * fd) % 1) + 1) % 1,
    meanAmp: prof ? prof.meanAmp : stats.meanAmp || 0,
    meanFreq: prof ? prof.meanFreq : stats.meanFreq || 0,
    ampSpread: prof ? prof.ampSpread : 0.2,
    freqSpread: prof ? prof.freqSpread : 0.2,
  };
  sigCache.set(src, sig);
  return sig;
}

/** Brightness range (Hz, log-mapped) that spreads songs across θ (magnitude-weighted centroid). */
const BRIGHT_LO = 600;
const BRIGHT_HI = 4200;

/**
 * Live constant c for the signature and the current audio state (smoothed by FrameState in the
 * renderer). Brightness turns c along the cardioid, by less in quiet passages (juliaPresence), so
 * near-silence holds the song's resting shape; loudness pushes c in / out of the set, a beat
 * nudges it outwards. `meanAmp` / `meanFreq` are accepted for backward compatibility; the
 * signature's own means and spreads are used.
 */
export function juliaC(
  sig: JuliaSignature,
  s: { amp: number; freq: number; meanAmp?: number; meanFreq?: number; pulse: number },
): [number, number] {
  const zf = clampZ((s.freq - sig.meanFreq) / sig.freqSpread);
  const za = clampZ((s.amp - sig.meanAmp) / sig.ampSpread);
  const theta = sig.theta + JULIA_THETA_SWING * zf * (calmQuiet ? juliaPresence(s.amp) : 1);
  const r = sig.r + JULIA_R_SWING * Math.tanh(0.9 * za) + 0.006 * s.pulse;
  if (sig.param === 'multiplier') return cFromMultiplier(theta / TAU, r);
  const wr = Math.cos(theta), wi = Math.sin(theta);
  // c = (w/2 − w²/4)·r
  const w2r = wr * wr - wi * wi, w2i = 2 * wr * wi;
  return [(wr / 2 - w2r / 4) * r, (wi / 2 - w2i / 4) * r];
}

/**
 * The exact c the renderer targets at feature frame `frameIndex` (raw frame values, no easing,
 * no beat pulse). Clamped to the song. Use for the MandelbrotLocator's live dot / readouts.
 */
export function juliaCAt(analysis: Analysis, frameIndex: number): { re: number; im: number } {
  const { amp, freq } = analysis.features;
  const n = amp.length;
  const sig = juliaSignature(analysis);
  if (!n) {
    const [re, im] = juliaC(sig, { amp: sig.meanAmp, freq: sig.meanFreq, pulse: 0 });
    return { re, im };
  }
  const i = Math.max(0, Math.min(n - 1, Math.floor(frameIndex)));
  const [re, im] = juliaC(sig, { amp: amp[i], freq: freq[i], pulse: 0 });
  return { re, im };
}

/** c for the song's "portrait" (its means): what a still picture shows. */
export function juliaCPortrait(src: Analysis | SongStats): { re: number; im: number } {
  const sig = juliaSignature(src);
  const [re, im] = juliaC(sig, { amp: sig.meanAmp, freq: sig.meanFreq, pulse: 0 });
  return { re, im };
}

/**
 * The trajectory of c over the whole song: `samples` points as [re0, im0, re1, im1, …].
 * Point k covers frames [k·n/samples, (k+1)·n/samples) and uses their mean loudness and
 * brightness, so the path is the song's c trajectory without frame-level jitter (juliaCAt for
 * a frame lies on or very near it). Cached per (analysis, samples).
 */
export function juliaCPath(analysis: Analysis, samples = 400): Float32Array {
  samples = Math.max(2, Math.round(samples));
  let byN = pathCache.get(analysis);
  if (!byN) { byN = new Map(); pathCache.set(analysis, byN); }
  const key = samples * 2 + (calmQuiet ? 1 : 0);
  const hit = byN.get(key);
  if (hit) return hit;
  const { amp, freq } = analysis.features;
  const n = amp.length;
  const sig = juliaSignature(analysis);
  const out = new Float32Array(samples * 2);
  for (let k = 0; k < samples; k++) {
    let a = sig.meanAmp, f = sig.meanFreq;
    if (n) {
      const i0 = Math.min(n - 1, Math.floor((k * n) / samples));
      const i1 = Math.max(i0 + 1, Math.min(n, Math.floor(((k + 1) * n) / samples)));
      let sa = 0, sf = 0;
      for (let i = i0; i < i1; i++) { sa += amp[i]; sf += freq[i]; }
      a = sa / (i1 - i0);
      f = sf / (i1 - i0);
    }
    const [re, im] = juliaC(sig, { amp: a, freq: f, pulse: 0 });
    out[k * 2] = re;
    out[k * 2 + 1] = im;
  }
  byN.set(key, out);
  return out;
}

const pathCache = new WeakMap<Analysis, Map<number, Float32Array>>();

// ─── render params ────────────────────────────────────────────────────────────

export interface JuliaParams {
  c: [number, number];
  view: ViewState;
  palette: Palette;
  /** Palette phase (ping-pongs). */
  hue: number;
  /** Beat pulse 0..1. */
  pulse: number;
  /** 0..1, widens the tone around the set (loudness). */
  glow: number;
  /** Texture 0..1, strengthens the contour lines. */
  detail: number;
  /** Drawing frame in device px (origin + unit); default: centred on the canvas. */
  frame?: ViewFrame;
  /** Low-cost mode for slow GPUs: fewer iterations and one sample per pixel (same colouring). */
  lite?: boolean;
  /** Final device px per rendered px (≥ 1; > 1 for reduced-resolution drafts). Default 1. */
  pxScale?: number;
}

/** Complex half-extent of the frame's shorter side at zoom 1. */
export const JULIA_SCALE = 1.55;
/**
 * The deepest zoom. Past the GPU's float32 precision (DEEP_PX in juliaDeep.ts: zoom ≈ 2600–11000
 * depending on the canvas, ≈ 5700 on a laptop) the view is computed on the CPU in float64.
 * Measured like the GPU hand-off: float64 breaks into 2×2 stair-steps at ≈ 2 representable values
 * per device px. Worst case (frame half-side 1500 device px, the set at |Re z| or |Im z| ∈ [1, 2),
 * 2.2e-16 apart) that is zoom ≈ 2.3e12; a 680 px half-side near |z| ≈ 1.2 breaks visibly at 8e12
 * and is clean at 2e12. 1e12 keeps ≥ 2.3× margin (≈ 4.7 values per px in the worst case); against
 * a double-double reference ≈ 2% of pixels differ there, as on the GPU at its old 6000 limit.
 */
export const JULIA_MAX_ZOOM = 1e12;
/** The old GPU-only limit (used when Web Workers are unavailable). */
export const JULIA_GPU_MAX_ZOOM = 6000;

/**
 * The complex point drawn at a world position of the shared view model (world y grows downwards,
 * the imaginary axis upwards; JULIA_SCALE = complex half-extent of the frame's shorter side).
 */
export function juliaWorldToComplex(wx: number, wy: number): { re: number; im: number } {
  return { re: wx * JULIA_SCALE, im: -wy * JULIA_SCALE };
}

export type RenderQuality = 'draft' | 'full';

export function iterationsFor(zoom: number, quality: RenderQuality): number {
  const base = 280 + 80 * Math.log2(Math.max(1, zoom));
  return Math.round(Math.min(2000, quality === 'full' ? base * 1.6 : base));
}

/**
 * Iteration budget for deep (CPU, float64) frames: the 'full' formula without the GPU's 2000 cap,
 * so it continues smoothly from the hand-off (≈ 2000) to ≈ 5600 at 1e12. Interior orbits stop
 * early (periodicity check), so the budget only costs where the picture needs it.
 */
export function deepIterationsFor(zoom: number): number {
  return Math.round(Math.max(2000, (280 + 80 * Math.log2(Math.max(1, zoom))) * 1.6));
}

// ─── shaders ──────────────────────────────────────────────────────────────────

const VERT = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

/*
 * Flat, print-like colouring: a solid background, a soft tone hugging the set, cartographic
 * contour lines of the distance to the set (AA'd analytically, they ripple outwards on beats)
 * and crisp filaments in the ramp's strongest stop. No glow, no vignette, no tone mapping.
 * Works for dark palettes and for Paper (light background, dark ramp) alike.
 */
const FRAG = `#version 300 es
precision highp float;
uniform vec2  u_res;
uniform vec2  u_origin;
uniform vec2  u_center;
uniform float u_px;
uniform vec2  u_rot;    // (cos, sin) of the view's clockwise screen rotation
uniform vec2  u_c;
uniform int   u_iter;
uniform int   u_taps;
uniform float u_aa;
uniform vec3  u_s0, u_s1, u_s2, u_s3;
uniform vec3  u_bg;
uniform float u_hue;
uniform float u_pulse;
uniform float u_glow;
uniform float u_detail;
uniform float u_iso;
out vec4 o;

float pp(float t) { float u = mod(t, 2.0); return u > 1.0 ? 2.0 - u : u; }
vec3 ramp(float t) {
  float u = clamp(t, 0.0, 1.0) * 3.0;
  float i = min(2.0, floor(u));
  float k = u - i;
  k = k * k * (3.0 - 2.0 * k);
  vec3 a = i < 0.5 ? u_s0 : (i < 1.5 ? u_s1 : u_s2);
  vec3 b = i < 0.5 ? u_s1 : (i < 1.5 ? u_s2 : u_s3);
  return mix(a, b, k);
}

vec3 shade(vec2 z) {
  vec2 dz = vec2(1.0, 0.0);
  float trap = 1e10;
  float m2 = dot(z, z);
  float n = 0.0;
  bool escaped = false;
  for (int i = 0; i < 4096; i++) {
    if (i >= u_iter) break;
    dz = 2.0 * vec2(z.x * dz.x - z.y * dz.y, z.x * dz.y + z.y * dz.x);
    z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + u_c;
    m2 = dot(z, z);
    trap = min(trap, m2);
    n += 1.0;
    if (m2 > 4096.0) { escaped = true; break; }
  }

  if (escaped) {
    float sn = max(1.0, n - log2(log2(m2)) + 4.0);
    float d = 0.5 * sqrt(m2 / max(dot(dz, dz), 1e-30)) * log(m2);
    float dpx = d / u_px * u_aa;                     // distance to the set in final device px
    float dv = d / (u_px * min(u_res.x, u_res.y));   // ... as a fraction of the view
    float k = mix(150.0, 85.0, u_glow) * (1.0 - 0.25 * u_pulse);
    float tone = exp(-dv * k);
    float wash = exp(-dv * 7.0);
    vec3 field = ramp(0.36 + 0.5 * pp(u_hue + 0.14 * log2(sn)));
    vec3 col = mix(u_bg, field, clamp(0.035 * wash + 0.4 * tone * tone, 0.0, 1.0));
    // contour lines of log2(distance): one per octave, ~1 device px wide
    float x = log2(max(dv, 1e-9)) * 1.25 + 0.6 * u_pulse;
    float w = 1.25 * u_aa / max(dpx * 0.6931, 1e-3); // AA width: one rendered px
    float line = 1.0 - smoothstep(0.0, w, abs(fract(x + 0.5) - 0.5));
    float iso = line * smoothstep(3.0, 14.0, dpx) * u_iso * (0.22 + 0.38 * u_detail) * (0.35 + 0.65 * wash);
    col = mix(col, ramp(0.78), iso);
    float edge = exp(-dpx * 0.8 / sqrt(u_aa));        // crisp filaments, ~1.5 device px
    vec3 ink = mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
    col = mix(col, ink, clamp(edge, 0.0, 1.0));
    return col;
  }

  // Not escaped within the budget. A huge derivative means the orbit is chaotic: the point sits on
  // (or a hair from) the Julia set, typically a slow escape the iteration budget cut short. Draw
  // it as filament instead of interior, which removes the isolated dark specks in the bands.
  float dz2 = dot(dz, dz);
  if (dz2 > 1e14 || isinf(dz2)) {
    return mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
  }
  // interior: the background with a faint, clamped orbit-trap texture
  float tr = sqrt(trap);
  float g = clamp(exp(-tr * 4.0), 0.0, 1.0);
  return mix(u_bg, ramp(0.3 + 0.35 * pp(u_hue + tr * 0.6)), 0.06 + 0.12 * g);
}
// sample offsets (px): 1 tap = centre; 2 taps = a diagonal pair; 4 taps = a rotated 2×2 grid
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
    // GL y (and so p.y) points up, like the imaginary axis: the image is in math orientation.
    // A clockwise turn of the drawing on screen = a counter-clockwise turn of the sample offset.
    p = vec2(u_rot.x * p.x - u_rot.y * p.y, u_rot.y * p.x + u_rot.x * p.y);
    vec2 z = u_center + p;
    acc += shade(z);
  }
  o = vec4(acc / float(u_taps), 1.0);
}
`;

// ─── renderer ─────────────────────────────────────────────────────────────────

const UNIFORMS = ['u_res', 'u_origin', 'u_center', 'u_px', 'u_rot', 'u_c', 'u_iter', 'u_taps', 'u_aa', 'u_s0', 'u_s1', 'u_s2', 'u_s3',
  'u_bg', 'u_hue', 'u_pulse', 'u_glow', 'u_detail', 'u_iso'] as const;
type Uniforms = Record<(typeof UNIFORMS)[number], WebGLUniformLocation | null>;

export class JuliaRenderer {
  readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  private gl: WebGL2RenderingContext;
  private prog!: WebGLProgram;
  private vao!: WebGLVertexArrayObject;
  private buf!: WebGLBuffer;
  private u!: Uniforms;
  private disposed = false;
  lost = false;
  private onLost = (e: Event) => { e.preventDefault(); this.lost = true; };
  private onRestored = () => { this.lost = false; this.init(); this.restoredCb?.(); };
  private restoredCb?: () => void;

  /**
   * Host-managed (the style registry's contract): the context belongs to the host, which may share
   * it with other renderers. The renderer then never listens to context events and never calls
   * WEBGL_lose_context; the host recreates it after a context restore.
   */
  private readonly hostManaged: boolean;

  private constructor(canvas: HTMLCanvasElement | OffscreenCanvas, gl: WebGL2RenderingContext, hostManaged: boolean) {
    this.canvas = canvas;
    this.gl = gl;
    this.hostManaged = hostManaged;
    this.init();
    if (!hostManaged) {
      canvas.addEventListener('webglcontextlost', this.onLost as EventListener);
      canvas.addEventListener('webglcontextrestored', this.onRestored as EventListener);
    }
  }

  /**
   * Create a renderer, or null when WebGL2 is unavailable. With `hostManaged`, the canvas'
   * existing webgl2 context is used as is (see the constructor note).
   */
  static create(
    canvas: HTMLCanvasElement | OffscreenCanvas,
    opts: { preserveDrawingBuffer?: boolean; onRestored?: () => void; hostManaged?: boolean } = {},
  ): JuliaRenderer | null {
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: opts.preserveDrawingBuffer ?? false,
      powerPreference: 'high-performance',
    }) as WebGL2RenderingContext | null;
    if (!gl) return null;
    const hostManaged = opts.hostManaged ?? false;
    try {
      const r = new JuliaRenderer(canvas, gl, hostManaged);
      r.restoredCb = opts.onRestored;
      return r;
    } catch (err) {
      console.error(err);
      if (!hostManaged) gl.getExtension('WEBGL_lose_context')?.loseContext();
      return null;
    }
  }

  private init() {
    const gl = this.gl;
    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(s);
        gl.deleteShader(s);
        throw new Error(`Julia shader compile failed: ${log}`);
      }
      return s;
    };
    const vs = compile(gl.VERTEX_SHADER, VERT);
    const fs = compile(gl.FRAGMENT_SHADER, FRAG);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.bindAttribLocation(prog, 0, 'a_pos');
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`Julia program link failed: ${gl.getProgramInfoLog(prog)}`);
    }
    this.prog = prog;

    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    this.buf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    const u = {} as Uniforms;
    for (const n of UNIFORMS) u[n] = gl.getUniformLocation(prog, n);
    this.u = u;
  }

  /**
   * Draw one frame into the canvas' drawing buffer at `width × height` device pixels
   * (the canvas is resized when needed).
   */
  render(p: JuliaParams, width: number, height: number, quality: RenderQuality = 'draft'): void {
    if (this.disposed || this.lost) return;
    const gl = this.gl;
    width = Math.max(1, Math.round(width));
    height = Math.max(1, Math.round(height));
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    gl.viewport(0, 0, width, height);
    gl.useProgram(this.prog);
    const u = this.u;
    const f = p.frame ?? { cx: width / 2, cy: height / 2, half: Math.min(width, height) / 2 };
    const px = JULIA_SCALE / (Math.max(1, f.half) * p.view.zoom);
    gl.uniform2f(u.u_res, width, height);
    // GL fragment y runs upwards: the frame centre (y from the top) becomes height − cy.
    gl.uniform2f(u.u_origin, f.cx, height - f.cy);
    // World y grows downwards (screen), the imaginary axis upwards: im = −worldY · SCALE. With the
    // unflipped fragment offset this keeps every pan / zoom anchor exact (the point under the
    // cursor stays put) and draws J(c) upright, matching the c plotted on the Mandelbrot locator.
    gl.uniform2f(u.u_center, p.view.x * JULIA_SCALE, -p.view.y * JULIA_SCALE);
    gl.uniform1f(u.u_px, px);
    const rot = p.view.rot ?? 0;
    gl.uniform2f(u.u_rot, Math.cos(rot), Math.sin(rot));
    gl.uniform2f(u.u_c, p.c[0], p.c[1]);
    const iter = iterationsFor(p.view.zoom, quality);
    gl.uniform1i(u.u_iter, p.lite ? Math.round(iter * 0.75) : iter);
    // 4 taps (rotated grid) for still frames, 2 jittered taps while animating, 1 in lite mode;
    // within a sample budget (very large canvases are already dense)
    const big = width * height > 6e6;
    gl.uniform1i(u.u_taps, quality === 'full' ? (big ? 2 : 4) : p.lite || big ? 1 : 2);
    gl.uniform1f(u.u_aa, Math.max(1, p.pxScale ?? 1));
    const st = p.palette.stops;
    gl.uniform3f(u.u_s0, st[0][0], st[0][1], st[0][2]);
    gl.uniform3f(u.u_s1, st[1][0], st[1][1], st[1][2]);
    gl.uniform3f(u.u_s2, st[2][0], st[2][1], st[2][2]);
    gl.uniform3f(u.u_s3, st[3][0], st[3][1], st[3][2]);
    gl.uniform3f(u.u_bg, p.palette.bg[0], p.palette.bg[1], p.palette.bg[2]);
    gl.uniform1f(u.u_hue, p.hue);
    gl.uniform1f(u.u_pulse, p.pulse);
    gl.uniform1f(u.u_glow, p.glow);
    gl.uniform1f(u.u_detail, p.detail);
    gl.uniform1f(u.u_iso, 1);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  /** Release the GPU program and the context itself (important: browsers cap live contexts). */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (!this.hostManaged) {
      this.canvas.removeEventListener('webglcontextlost', this.onLost as EventListener);
      this.canvas.removeEventListener('webglcontextrestored', this.onRestored as EventListener);
    }
    const gl = this.gl;
    if (!gl.isContextLost()) {
      gl.deleteBuffer(this.buf);
      gl.deleteVertexArray(this.vao);
      gl.deleteProgram(this.prog);
      if (!this.hostManaged) gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }
}
