/** J(z² + c) near the surface: shaders/julia.frag. Deeper views: deepProgram.ts. */
import FRAG from '../shaders/julia.frag?raw';
import { beginFrame, createQuadProgram, PALETTE_UNIFORMS, setPaletteUniforms, type QuadProgram } from './glquad.ts';
import type { DrawParams } from './registry.ts';

/** Complex half-extent of the frame's shorter side at zoom 1. */
export const JULIA_SCALE = 1.55;
/** Where plain float32 iteration still resolves every pixel. */
export const JULIA_MAX_ZOOM = 2000;

const UNIFORMS = ['u_res', 'u_origin', 'u_center', 'u_px', 'u_rot', 'u_c', 'u_iter', 'u_taps', 'u_aa', 'u_hue', 'u_pulse', 'u_glow', 'u_detail', ...PALETTE_UNIFORMS] as const;

export class JuliaProgram {
  private readonly prog: QuadProgram<(typeof UNIFORMS)[number]>;
  constructor(gl: WebGL2RenderingContext) { this.prog = createQuadProgram(gl, FRAG, UNIFORMS, 'julia'); }

  draw(p: DrawParams): void {
    const { gl, u } = this.prog, { frame: f, view: v, width: w, height: h } = p, { now } = p, full = p.quality === 'full';
    beginFrame(gl, w, h);
    this.prog.use();
    setPaletteUniforms(gl, u, p.palette);
    gl.uniform2f(u.u_res, w, h);
    // GL's y runs upwards, like the imaginary axis; the view's runs downwards
    gl.uniform2f(u.u_origin, f.cx, h - f.cy);
    gl.uniform2f(u.u_center, v.x * JULIA_SCALE, -v.y * JULIA_SCALE);
    gl.uniform1f(u.u_px, JULIA_SCALE / (Math.max(1, f.half) * v.zoom));
    gl.uniform2f(u.u_rot, Math.cos(v.rot ?? 0), Math.sin(v.rot ?? 0));
    gl.uniform2f(u.u_c, ...now.c);
    const iter = Math.min(2000, (280 + 80 * Math.log2(Math.max(1, v.zoom))) * (full ? 1.6 : 1));
    gl.uniform1i(u.u_iter, Math.round(p.lite ? iter * 0.75 : iter));
    // within a sample budget: very large canvases are dense already
    const big = w * h > 6e6;
    gl.uniform1i(u.u_taps, full ? (big ? 2 : 4) : p.lite || big ? 1 : 2);
    gl.uniform1f(u.u_aa, Math.max(1, p.pxScale));
    gl.uniform1f(u.u_hue, now.hue + p.hue);
    gl.uniform1f(u.u_pulse, now.pulse);
    gl.uniform1f(u.u_glow, now.amp);
    gl.uniform1f(u.u_detail, now.tex);
    this.prog.draw();
  }

  dispose(): void { this.prog.dispose(); }
}
