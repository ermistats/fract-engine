/** shaders/deep.frag with its reference orbit in a float texture. */
import FRAG from '../shaders/deep.frag?raw';
import { beginFrame, createQuadProgram, PALETTE_UNIFORMS, setPaletteUniforms, type QuadProgram } from './glquad.ts';
import type { C } from '../engine.ts';
import type { DrawParams } from './registry.ts';

/** Texels per row, as in the shader. */
const TEX_W = 2048;
/** Longest critical orbit used. */
const CRITICAL_STEPS = 1400;

const UNIFORMS = ['u_orbit', 'u_origin', 'u_unit', 'u_shift', 'u_rot', 'u_d', 'u_px', 'u_res', 'u_start', 'u_last', 'u_crit', 'u_critLast',
  'u_steps', 'u_trap', 'u_iter', 'u_taps', 'u_aa', 'u_hue', 'u_pulse', 'u_glow', 'u_detail', 'u_periodic', ...PALETTE_UNIFORMS] as const;
type U = (typeof UNIFORMS)[number];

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

  /** Upload a reference orbit (re, im, re, im, …) and the critical orbit of c. */
  upload(orbit: Float64Array, c: C): void {
    const { gl } = this, length = orbit.length / 2;
    const rows = Math.ceil((length + CRITICAL_STEPS + 1) / TEX_W);
    if (this.data.length < rows * TEX_W * 2) this.data = new Float32Array(rows * TEX_W * 2);
    const d = this.data;
    d.set(orbit);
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
    gl.uniform1f(u.u_pulse, p.now.pulse);
    gl.uniform1f(u.u_glow, p.now.amp);
    gl.uniform1f(u.u_detail, p.now.tex);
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
