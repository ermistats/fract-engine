/**
 * The deep Julia shader: perturbation around a reference orbit in a float texture, in float32, for
 * views of any depth. The caller has already collapsed every linear step into the factor `d`
 * (dynamics/deepView.ts, SkipTable in solved.ts), so the shader starts from offsets near 1e-6
 * whatever the zoom. When a pixel passes closer to 0 than its own offset, or the reference ends, it
 * continues on the critical orbit (dynamics/perturb.ts). The colour model is julia.ts's.
 */
import { beginFrame, createQuadProgram, GLSL_PALETTE, PALETTE_UNIFORMS, setPaletteUniforms, type QuadProgram } from './glquad.ts';
import type { C } from '../dynamics/complex.ts';
import type { DrawParams } from './registry.ts';

const TEX_W = 2048;
/** Longest critical orbit used. */
const CRITICAL_STEPS = 1400;

const UNIFORMS = ['u_orbit', 'u_origin', 'u_unit', 'u_shift', 'u_rot', 'u_d', 'u_px', 'u_res', 'u_start', 'u_last', 'u_crit', 'u_critLast',
  'u_steps', 'u_trap', 'u_iter', 'u_taps', 'u_aa', 'u_hue', 'u_pulse', 'u_glow', 'u_detail', 'u_periodic', ...PALETTE_UNIFORMS] as const;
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
uniform float u_steps;      // steps taken before u_start
uniform float u_trap;       // min |Z|² over them
uniform float u_aa, u_hue, u_pulse, u_glow, u_detail;
uniform bool  u_periodic;
out vec4 o;

vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 ref(int i) { return texelFetch(u_orbit, ivec2(i & ${TEX_W - 1}, i >> 11), 0).xy; }

vec3 shade(vec2 d) {
  int base = 0, m = u_start, last = u_last;
  vec2 Z = ref(m), z = Z + d, dz = vec2(1.0, 0.0);
  float m2 = dot(z, z), trap = u_trap, n = 0.0;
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
    float sn = max(1.0, u_steps + n - log2(log2(m2)) + 4.0);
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

export interface DeepShot {
  /** Offset at the first iterated step per view unit (complex); a view unit is the half-extent at zoom 1. */
  dr: number;
  di: number;
  /** First step to iterate, as an index into the uploaded orbit. */
  start: number;
  /** Steps already taken before it, and min |Z|² over them. */
  steps: number;
  trap: number;
  hue: number;
  /** Colours depend on distance only (self-similar zooms). */
  periodic?: boolean;
}

export class DeepProgram {
  private readonly prog: QuadProgram<U>;
  private tex: WebGLTexture | null = null;
  private data = new Float32Array(0);
  private rows = 0;
  private last = 0;
  private crit = 0;
  private critLast = 0;

  constructor(gl: WebGL2RenderingContext, name: string) {
    this.prog = createQuadProgram(gl, FRAG, UNIFORMS, name);
  }

  get gl(): WebGL2RenderingContext { return this.prog.gl; }

  /** Upload a reference orbit (its first `length` entries) and the critical orbit of c. */
  upload(x: Float64Array, y: Float64Array, length: number, c: C): void {
    const { gl } = this;
    const rows = Math.ceil((length + CRITICAL_STEPS + 1) / TEX_W);
    if (this.data.length < rows * TEX_W * 2) this.data = new Float32Array(rows * TEX_W * 2);
    const d = this.data;
    for (let i = 0; i < length; i++) { d[2 * i] = x[i]; d[2 * i + 1] = y[i]; }
    let a = 0, b = 0, n = 0;
    for (let o = 2 * length; n <= CRITICAL_STEPS; n++, o += 2) {
      d[o] = a;
      d[o + 1] = b;
      if (a * a + b * b > 65536) break;
      const t = a * a - b * b + c[0];
      b = 2 * a * b + c[1];
      a = t;
    }
    this.last = length - 1;
    this.crit = length;
    this.critLast = Math.min(n, CRITICAL_STEPS);
    if (!this.tex) {
      this.tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]] as const) gl.texParameteri(gl.TEXTURE_2D, k, v);
    }
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    if (rows === this.rows) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEX_W, rows, gl.RG, gl.FLOAT, d);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, TEX_W, rows, 0, gl.RG, gl.FLOAT, d.subarray(0, rows * TEX_W * 2));
    this.rows = rows;
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Iterations a frame of this quality runs: the reference has to be at least this long. */
  static iterations(p: DrawParams): number { return p.quality === 'full' ? 1300 : p.lite ? 350 : 600; }

  /** Farthest point of the picture from the view centre, in view units. */
  static reach(p: DrawParams): number {
    const f = p.frame, v = p.view;
    return Math.hypot(Math.max(f.cx, p.width - f.cx), Math.max(f.cy, p.height - f.cy)) / (Math.max(1, f.half) * v.zoom) + Math.hypot(v.x, v.y);
  }

  draw(p: DrawParams, s: DeepShot): void {
    const { gl, u } = this.prog, f = p.frame, v = p.view;
    beginFrame(gl, p.width, p.height);
    this.prog.use();
    setPaletteUniforms(gl, u, p.palette);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    const unit = 1 / (Math.max(1, f.half) * v.zoom), full = p.quality === 'full';
    gl.uniform1i(u.u_orbit, 0);
    gl.uniform2f(u.u_origin, f.cx, p.height - f.cy);
    gl.uniform1f(u.u_unit, unit);
    gl.uniform2f(u.u_shift, v.x, -v.y);
    gl.uniform2f(u.u_rot, Math.cos(v.rot ?? 0), Math.sin(v.rot ?? 0));
    gl.uniform2f(u.u_d, s.dr, s.di);
    gl.uniform1f(u.u_px, Math.hypot(s.dr, s.di) * unit);
    gl.uniform1f(u.u_res, Math.min(p.width, p.height));
    gl.uniform1i(u.u_start, s.start);
    gl.uniform1i(u.u_last, this.last);
    gl.uniform1i(u.u_crit, this.crit);
    gl.uniform1i(u.u_critLast, this.critLast);
    gl.uniform1f(u.u_steps, s.steps);
    gl.uniform1f(u.u_trap, Math.min(1e10, s.trap));
    gl.uniform1i(u.u_iter, DeepProgram.iterations(p));
    gl.uniform1i(u.u_taps, full ? 4 : p.lite ? 1 : 2);
    gl.uniform1f(u.u_aa, Math.max(1, p.pxScale));
    gl.uniform1f(u.u_hue, s.hue);
    gl.uniform1f(u.u_pulse, p.fs.pulse);
    gl.uniform1f(u.u_glow, p.fs.amp);
    gl.uniform1f(u.u_detail, p.fs.tex);
    gl.uniform1i(u.u_periodic, s.periodic ? 1 : 0);
    this.prog.draw();
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Just the background, when there is nothing to draw. */
  clear(p: DrawParams): void {
    beginFrame(this.gl, p.width, p.height);
    this.gl.clearColor(p.palette.bg[0], p.palette.bg[1], p.palette.bg[2], 1);
    this.gl.clear(this.gl.COLOR_BUFFER_BIT);
  }

  dispose(): void {
    if (this.tex && !this.gl.isContextLost()) this.gl.deleteTexture(this.tex);
    this.tex = null;
    this.prog.dispose();
  }
}
