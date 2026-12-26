/**
 * Full-screen fragment shaders: compile and link, one big triangle, uniform locations and the palette.
 * The context belongs to the host (./stage.ts); dispose() is safe after it was lost.
 */
import type { Palette } from '../palettes.ts';
import PALETTE from '../shaders/palette.glsl?raw';

const QUAD_VERT = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

/** Set by setPaletteUniforms(). */
export const PALETTE_UNIFORMS = ['u_s0', 'u_s1', 'u_s2', 'u_s3', 'u_bg'] as const;
type PaletteUniform = (typeof PALETTE_UNIFORMS)[number];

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

/** `frag` may say `#include palette`. Throws the compiler's log. */
export function createQuadProgram<U extends string>(
  gl: WebGL2RenderingContext,
  frag: string,
  uniforms: readonly U[],
  name: string,
): QuadProgram<U> {
  const vs = compile(gl, gl.VERTEX_SHADER, QUAD_VERT, name);
  let fs: WebGLShader;
  try {
    fs = compile(gl, gl.FRAGMENT_SHADER, frag.replace('#include palette', PALETTE), name);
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

/** Call at the start of every draw. */
export function beginFrame(gl: WebGL2RenderingContext, width: number, height: number): void {
  gl.viewport(0, 0, Math.max(1, Math.round(width)), Math.max(1, Math.round(height)));
}

/** The program must be in use. */
export function setPaletteUniforms(
  gl: WebGL2RenderingContext,
  u: Partial<Record<PaletteUniform, WebGLUniformLocation | null>>,
  palette: Palette,
): void {
  palette.stops.forEach((s, i) => gl.uniform3f(u[PALETTE_UNIFORMS[i]] ?? null, ...s));
  gl.uniform3f(u.u_bg ?? null, ...palette.bg);
}
