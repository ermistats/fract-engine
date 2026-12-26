/**
 * Shared WebGL2 scaffolding for full-screen fragment-shader styles (Newton, Lyapunov, Sculpture,
 * and anything else that draws one big triangle): compile + link, the one-triangle VAO, uniform
 * locations, the palette uniforms and a GLSL ramp that matches the Julia shader and
 * Palette.rgb(t) exactly. Renderers never own the context (see src/render/registry.ts): nothing
 * here calls WEBGL_lose_context, and dispose() is safe after a context loss.
 *
 *   const prog = createQuadProgram(gl, FRAG, ['u_res', 'u_origin', 'u_px', ...PALETTE_UNIFORMS] as const, 'newton');
 *   // per draw:
 *   beginFrame(gl, p.width, p.height);
 *   prog.use();
 *   setPaletteUniforms(gl, prog.u, p.palette);
 *   gl.uniform2f(prog.u.u_res, p.width, p.height);
 *   prog.draw();
 *   // dispose():
 *   prog.dispose();
 *
 * In the fragment shader, `#include`-style: prepend GLSL_PALETTE after the precision line:
 *
 *   const FRAG = `#version 300 es
 *   precision highp float;
 *   ${GLSL_PALETTE}
 *   uniform vec2 u_res;
 *   out vec4 o;
 *   void main() { o = vec4(ramp(pp(gl_FragCoord.x / u_res.x + u_hue)), 1.0); }`;
 */
import type { Palette } from '../core/palettes.ts';

/** Vertex shader for the one-triangle quad (attribute 0 = a_pos in clip space). */
export const QUAD_VERT = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

/** Palette uniforms set by setPaletteUniforms(). */
export const PALETTE_UNIFORMS = ['u_s0', 'u_s1', 'u_s2', 'u_s3', 'u_bg', 'u_ink'] as const;
export type PaletteUniform = (typeof PALETTE_UNIFORMS)[number];

/**
 * GLSL: the palette uniforms plus `pp(t)` (ping-pong into 0..1) and `ramp(t)` (the 4-stop ramp with
 * smoothstep blending, clamped to 0..1). `ramp(pp(t))` equals Palette.rgb(t) in JS.
 */
export const GLSL_PALETTE = `
uniform vec3 u_s0, u_s1, u_s2, u_s3;
uniform vec3 u_bg;
uniform vec3 u_ink;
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
`;

export interface QuadProgram<U extends string> {
  readonly gl: WebGL2RenderingContext;
  readonly program: WebGLProgram;
  /** Uniform locations by name (null when the compiler optimised a uniform away: gl.uniform* ignores null). */
  readonly u: Record<U, WebGLUniformLocation | null>;
  /** gl.useProgram(program). */
  use(): void;
  /** Bind the quad VAO and draw the full-screen triangle (call use() and set uniforms first). */
  draw(): void;
  /** Delete the program, VAO and buffer (no-op after a context loss). Idempotent. */
  dispose(): void;
}

function compile(gl: WebGL2RenderingContext, type: number, src: string, name: string): WebGLShader {
  const s = gl.createShader(type);
  if (!s) throw new Error(`${name}: could not create a shader`);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`${name} shader compile failed: ${log}`);
  }
  return s;
}

/**
 * Compile `frag` (with QUAD_VERT, or `vert` if given) into a program with a full-screen triangle.
 * Throws with the compiler log on failure: let it propagate from your factory's try/catch and
 * return null there, so the host shows a fallback instead of a blank canvas.
 */
export function createQuadProgram<U extends string>(
  gl: WebGL2RenderingContext,
  frag: string,
  uniforms: readonly U[],
  name = 'fractal',
  vert = QUAD_VERT,
): QuadProgram<U> {
  const vs = compile(gl, gl.VERTEX_SHADER, vert, name);
  let fs: WebGLShader;
  try {
    fs = compile(gl, gl.FRAGMENT_SHADER, frag, name);
  } catch (err) {
    gl.deleteShader(vs);
    throw err;
  }
  const program = gl.createProgram();
  if (!program) throw new Error(`${name}: could not create a program`);
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.bindAttribLocation(program, 0, 'a_pos');
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`${name} program link failed: ${log}`);
  }

  const vao = gl.createVertexArray();
  const buf = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  const u = {} as Record<U, WebGLUniformLocation | null>;
  for (const n of uniforms) u[n] = gl.getUniformLocation(program, n);

  let disposed = false;
  return {
    gl,
    program,
    u,
    use: () => gl.useProgram(program),
    draw: () => {
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    },
    dispose: () => {
      if (disposed) return;
      disposed = true;
      if (gl.isContextLost()) return;
      gl.deleteBuffer(buf);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
    },
  };
}

/**
 * Reset the state a shared context may carry over from another renderer and set the viewport:
 * default framebuffer, no blending / depth / scissor, viewport = the whole backing store.
 * Call at the start of every draw.
 */
export function beginFrame(gl: WebGL2RenderingContext, width: number, height: number): void {
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.SCISSOR_TEST);
  gl.viewport(0, 0, Math.max(1, Math.round(width)), Math.max(1, Math.round(height)));
}

/** Upload the palette's ramp stops, background and ink (the program must be in use). */
export function setPaletteUniforms(
  gl: WebGL2RenderingContext,
  u: Partial<Record<PaletteUniform, WebGLUniformLocation | null>>,
  palette: Palette,
): void {
  const st = palette.stops;
  if (u.u_s0) gl.uniform3f(u.u_s0, st[0][0], st[0][1], st[0][2]);
  if (u.u_s1) gl.uniform3f(u.u_s1, st[1][0], st[1][1], st[1][2]);
  if (u.u_s2) gl.uniform3f(u.u_s2, st[2][0], st[2][1], st[2][2]);
  if (u.u_s3) gl.uniform3f(u.u_s3, st[3][0], st[3][1], st[3][2]);
  if (u.u_bg) gl.uniform3f(u.u_bg, palette.bg[0], palette.bg[1], palette.bg[2]);
  if (u.u_ink) gl.uniform3f(u.u_ink, palette.ink[0], palette.ink[1], palette.ink[2]);
}
