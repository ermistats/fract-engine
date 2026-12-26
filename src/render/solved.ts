/**
 * Loop and Address on the GPU: the endless zoom and the dive to the track's own point, at any depth,
 * in float32, at the cost of a shallow view. WebGL2. Renderer contract: ./registry.ts.
 *
 * While |δ| < ε·|2Z_k| the perturbation step δ ← 2Zδ + δ² is linear to float32 accuracy, and since c
 * does not vary across the picture there is no other term. So if that holds for every pixel up to
 * step k₀, all of those steps are ONE multiplication,
 *
 *     δ_{k₀} = A·δ₀ ,   A = Π_{k<k₀} 2Z_k ,
 *
 * and |A|·|δ₀| ≈ ε whatever the depth: 1e-200 has been cancelled against 1e+194 on the CPU, in
 * logarithms, before the shader sees a number. The shader runs only the last stretch, from offsets of
 * about 1e-6 to escape, with the reference orbit in a float texture and rebasing onto the critical
 * orbit as in dynamics/perturb.ts. Distances come out in pixels directly, because the derivative is
 * taken from step k₀ and compared with the pixel size there.
 */
import { depthAt, loopCamera, type Isomorph } from '../isomorph.ts';
import type { C } from '../dynamics/complex.ts';
import type { FixC } from '../dynamics/fixed.ts';
import { referenceOrbit } from '../dynamics/perturb.ts';
import { beginFrame, createQuadProgram, GLSL_PALETTE, PALETTE_UNIFORMS, setPaletteUniforms, type QuadProgram } from './glquad.ts';
import type { DrawParams, FractalRenderer, GLTarget, SongContext, StyleImpl } from './registry.ts';

/** log₂ of the relative error allowed when δ² is dropped (float32 carries 24 bits). */
const EPS_LOG2 = -19;
const TEX_W = 2048;
/** Scale of the endless zoom's outer end: linearisation error far below a pixel. */
const LOOP_LOG2 = Math.log2(1e-10);

/** Prefix data of a reference orbit: how far a view of a given size may skip. */
export class SkipTable {
  /** log₂|A_k| and arg A_k, A_k = Π_{j<k} 2Z_j. */
  readonly log2A: Float64Array;
  readonly argA: Float64Array;
  /** log₂ of the largest |δ₀| for which steps 0 … k−1 are all linear (non-increasing in k). */
  private readonly limit: Float64Array;

  constructor(x: Float64Array, y: Float64Array) {
    const n = x.length;
    this.log2A = new Float64Array(n);
    this.argA = new Float64Array(n);
    this.limit = new Float64Array(n);
    this.limit[0] = Infinity;
    for (let k = 1; k < n; k++) {
      const m = Math.log2(2 * Math.hypot(x[k - 1], y[k - 1]));
      this.limit[k] = Math.min(this.limit[k - 1], EPS_LOG2 + m - this.log2A[k - 1]);
      this.log2A[k] = this.log2A[k - 1] + m;
      this.argA[k] = (this.argA[k - 1] + Math.atan2(y[k - 1], x[k - 1])) % (2 * Math.PI);
    }
  }

  /** The last step every offset up to 2^log2R reaches linearly. */
  skip(log2R: number): number {
    let lo = 0, hi = this.limit.length - 2; // leave one step to iterate
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (this.limit[m] > log2R) lo = m; else hi = m - 1; }
    return lo;
  }
}

const UNIFORMS = ['u_orbit', 'u_origin', 'u_unit', 'u_shift', 'u_rot', 'u_d', 'u_px', 'u_res', 'u_start', 'u_last', 'u_crit', 'u_critLast',
  'u_iter', 'u_taps', 'u_aa', 'u_hue', 'u_pulse', 'u_glow', 'u_detail', 'u_periodic', ...PALETTE_UNIFORMS] as const;
type U = (typeof UNIFORMS)[number];

const FRAG = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
${GLSL_PALETTE}
uniform sampler2D u_orbit;  // main reference from 0, critical orbit from u_crit
uniform vec2  u_origin;
uniform float u_unit;       // view units per rendered px
uniform vec2  u_shift;      // view centre, view units
uniform vec2  u_rot;
uniform vec2  u_d;          // offset at step u_start per view unit (complex)
uniform float u_px;         // |offset| per rendered px at step u_start
uniform float u_res;
uniform int   u_start, u_last, u_crit, u_critLast, u_iter, u_taps;
uniform float u_aa, u_hue, u_pulse, u_glow, u_detail;
uniform bool  u_periodic;
out vec4 o;

vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 ref(int i) { return texelFetch(u_orbit, ivec2(i & ${TEX_W - 1}, i >> 11), 0).xy; }

vec3 shade(vec2 d) {
  int base = 0, m = u_start, last = u_last;
  vec2 Z = ref(m), z = Z + d, dz = vec2(1.0, 0.0);
  float m2 = dot(z, z), trap = 1e10, n = 0.0;
  bool escaped = false, inside = false;
  for (int i = 0; i < 4096; i++) {
    if (i >= u_iter) break;
    dz = 2.0 * cmul(z, dz);
    d = cmul(2.0 * Z + d, d);
    m++;
    Z = ref(base + m);
    z = Z + d;
    m2 = dot(z, z);
    trap = min(trap, m2);
    n += 1.0;
    if (m2 > 4096.0) { escaped = true; break; }
    if (dot(dz, dz) < 1e-20) { inside = true; break; }
    if (m2 < dot(d, d) || m >= last) { d = z; base = u_crit; m = 0; last = u_critLast; Z = vec2(0.0); }
  }
  float adz = length(dz);
  if (escaped) {
    float dpx = 0.5 * sqrt(m2) * log(m2) / max(adz * u_px, 1e-30) * u_aa;
    float dv = dpx / (u_res * u_aa);
    float tone = exp(-dv * mix(150.0, 85.0, u_glow) * (1.0 - 0.25 * u_pulse));
    float wash = exp(-dv * 7.0);
    float sn = max(1.0, float(u_start) + n - log2(log2(m2)) + 4.0);
    float field = u_periodic ? 0.5 : pp(u_hue + 0.14 * log2(sn));
    vec3 col = mix(u_bg, ramp(0.36 + 0.5 * field), clamp(0.035 * wash + 0.4 * tone * tone, 0.0, 1.0));
    float x = log2(max(dv, 1e-9)) * 1.25 + 0.6 * u_pulse;
    float line = 1.0 - smoothstep(0.0, 1.25 * u_aa / max(dpx * 0.6931, 1e-3), abs(fract(x + 0.5) - 0.5));
    col = mix(col, ramp(0.78), line * smoothstep(3.0, 14.0, dpx) * (0.22 + 0.38 * u_detail) * (0.35 + 0.65 * wash));
    vec3 ink = mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
    return mix(col, ink, clamp(exp(-dpx * 0.8 / sqrt(u_aa)), 0.0, 1.0));
  }
  // neighbouring pixels already far apart: chaotic, so on the set
  if (!inside && adz * u_px > 4.0) return mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
  float tr = sqrt(trap);
  return mix(u_bg, ramp(0.3 + 0.35 * pp(u_hue + tr * 0.6)), 0.06 + 0.12 * exp(-tr * 4.0));
}

vec2 tap(int i, int n) {
  if (n == 1) return vec2(0.0);
  if (n == 2) return i == 0 ? vec2(-0.25, 0.25) : vec2(0.25, -0.25);
  return i == 0 ? vec2(-0.125, -0.375) : i == 1 ? vec2(0.375, -0.125) : i == 2 ? vec2(0.125, 0.375) : vec2(-0.375, 0.125);
}

void main() {
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (i >= u_taps) break;
    vec2 p = cmul((gl_FragCoord.xy + tap(i, u_taps) - u_origin) * u_unit, u_rot) + u_shift;
    acc += shade(cmul(u_d, p));
  }
  o = vec4(acc / float(u_taps), 1.0);
}
`;

interface Source { c: C; center: FixC; steps: number }
interface Pose { log2Scale: number; rot: number }

/** What the last frame did, for readouts. */
export interface DeepFrame {
  log2Scale: number;
  /** Steps replaced by one multiplication. */
  skipped: number;
  /** log₂ of the offset left when the shader takes over. */
  log2Offset: number;
}

class SolvedRenderer implements FractalRenderer {
  last: DeepFrame | null = null;
  private readonly prog: QuadProgram<U>;
  private readonly kind: 'loop' | 'address';
  private tex: WebGLTexture | null = null;
  private table: SkipTable | null = null;
  private iso: Isomorph | null = null;
  private steps = 0;
  private critSteps = 0;

  constructor(prog: QuadProgram<U>, kind: 'loop' | 'address') {
    this.prog = prog;
    this.kind = kind;
  }

  setSong(song: SongContext): void {
    const iso = song.solved?.iso ?? null;
    if (iso === this.iso) return;
    this.iso = iso;
    this.table = null;
    const src: Source | null = !iso ? null
      : this.kind === 'address' ? { c: iso.lock.c, center: iso.address, steps: iso.contour.length + 600 }
      : iso.loopCenter ? { c: iso.lock.c, center: iso.loopCenter, steps: 900 } : null;
    if (src) this.upload(src);
  }

  private upload({ c, center, steps }: Source): void {
    const main = referenceOrbit(center, c, steps);
    const crit = referenceOrbit({ re: 0n, im: 0n, bits: 128 }, c, 1400);
    this.table = new SkipTable(main.x, main.y);
    this.steps = main.steps;
    this.critSteps = crit.steps;
    const n = main.x.length + crit.x.length;
    const h = Math.ceil(n / TEX_W);
    const data = new Float32Array(TEX_W * h * 2);
    main.x.forEach((v, i) => { data[2 * i] = v; data[2 * i + 1] = main.y[i]; });
    crit.x.forEach((v, i) => { const o = 2 * (main.x.length + i); data[o] = v; data[o + 1] = crit.y[i]; });
    const gl = this.prog.gl;
    this.tex ??= gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, TEX_W, h, 0, gl.RG, gl.FLOAT, data);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
      [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]] as const) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private pose(iso: Isomorph, t: number | null): Pose {
    if (this.kind === 'address') return { log2Scale: -depthAt(iso, t ?? 0), rot: 0 };
    const cam = loopCamera(iso.loop!, iso.word.length, (t ?? 0) / (8 * iso.bar.slotSec), 1);
    return { log2Scale: LOOP_LOG2 + Math.log2(cam.scale), rot: cam.rot };
  }

  draw(p: DrawParams): void {
    const { gl, u } = this.prog;
    beginFrame(gl, p.width, p.height);
    if (!this.iso || !this.table || !this.tex) {
      gl.clearColor(p.palette.bg[0], p.palette.bg[1], p.palette.bg[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      this.last = null;
      return;
    }
    const { log2Scale, rot } = this.pose(this.iso, p.fs.time);
    const f = p.frame, v = p.view;
    const unit = 1 / (Math.max(1, f.half) * v.zoom);
    // the farthest corner decides how many steps are linear for all
    const reach = Math.hypot(Math.max(f.cx, p.width - f.cx), Math.max(f.cy, p.height - f.cy)) * unit + Math.hypot(v.x, v.y);
    const k0 = this.table.skip(log2Scale + Math.log2(reach));
    const mag = 2 ** (this.table.log2A[k0] + log2Scale), a = this.table.argA[k0] + rot;
    this.last = { log2Scale: log2Scale - Math.log2(v.zoom), skipped: k0, log2Offset: Math.log2(mag * reach) };

    this.prog.use();
    setPaletteUniforms(gl, u, p.palette);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(u.u_orbit, 0);
    gl.uniform2f(u.u_origin, f.cx, p.height - f.cy);
    gl.uniform1f(u.u_unit, unit);
    gl.uniform2f(u.u_shift, v.x, -v.y);
    gl.uniform2f(u.u_rot, Math.cos(v.rot ?? 0), Math.sin(v.rot ?? 0));
    gl.uniform2f(u.u_d, mag * Math.cos(a), mag * Math.sin(a));
    gl.uniform1f(u.u_px, mag * unit);
    gl.uniform1f(u.u_res, Math.min(p.width, p.height));
    gl.uniform1i(u.u_start, k0);
    gl.uniform1i(u.u_last, this.steps);
    gl.uniform1i(u.u_crit, this.steps + 1);
    gl.uniform1i(u.u_critLast, this.critSteps);
    const full = p.quality === 'full';
    gl.uniform1i(u.u_iter, full ? 1300 : p.lite ? 350 : 600);
    gl.uniform1i(u.u_taps, full ? 4 : p.lite ? 1 : 2);
    gl.uniform1f(u.u_aa, Math.max(1, p.pxScale));
    gl.uniform1f(u.u_hue, 0.2 + p.hue);
    gl.uniform1f(u.u_pulse, p.fs.pulse);
    gl.uniform1f(u.u_glow, p.fs.amp);
    gl.uniform1f(u.u_detail, p.fs.tex);
    gl.uniform1i(u.u_periodic, this.kind === 'loop' ? 1 : 0);
    this.prog.draw();
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  liveConstant(): [number, number] | null { return this.iso ? this.iso.lock.c : null; }
  deepFrame(): DeepFrame | null { return this.last; }

  dispose(): void {
    const { gl } = this.prog;
    if (this.tex && !gl.isContextLost()) gl.deleteTexture(this.tex);
    this.tex = null;
    this.prog.dispose();
  }
}

const style = (kind: 'loop' | 'address'): StyleImpl<GLTarget> => ({
  maxZoom: 200,
  minZoom: 0.25,
  rotatable: true,
  adaptive: true,
  settleDelayMs: 120,
  create: t => new SolvedRenderer(createQuadProgram(t.gl, FRAG, UNIFORMS, kind), kind),
});

export const LOOP_STYLE = style('loop');
export const ADDRESS_STYLE = style('address');
