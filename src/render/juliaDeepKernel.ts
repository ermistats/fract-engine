/**
 * Float64 Julia kernel for deep zoom (runs in the deep-zoom Web Workers, see juliaDeep.worker.ts).
 *
 * A line-by-line port of the GLSL `shade()` in julia.ts, so a deep frame matches the GPU image at
 * the hand-off zoom: same iteration (z → z² + c with the derivative), the same bail-out (|z|² > 4096),
 * smooth count, distance estimate, palette ramp, tone, contour lines, filaments, the "huge derivative
 * = on the set" rule and the orbit-trap interior. Two additions that only matter deep down:
 *  - the "on the set" derivative threshold scales with the pixel size (at the hand-off it equals the
 *    GPU's 1e14), so deep filaments stay filaments instead of turning into interior specks;
 *  - periodicity checking (Brent): an orbit that returns within 1e-9 of a saved point while its
 *    derivative contracts has fallen into an attracting cycle, so it is interior and stops early.
 *    The contraction test keeps orbits shadowing a REPELLING cycle (common right at the boundary,
 *    where deep zooms live) from being mistaken for interior.
 *
 * Pure and dependency-free: no DOM, no imports, so it bundles into the worker and runs in Node.
 */

/** One band of rows of a deep image. Image coordinates are device-like px, rows top-down. */
export interface DeepTask {
  /** Owner-defined job id (echoed back). */
  job: number;
  /** Image size in px. */
  w: number;
  h: number;
  /** Rows [y0, y1) to compute. */
  y0: number;
  y1: number;
  /** Frame centre in image px (top-down y): the complex centre is drawn here. */
  cx: number;
  cy: number;
  /** Complex units per image px. */
  px: number;
  /** cos / sin of the view's clockwise screen rotation. */
  cos: number;
  sin: number;
  /** Complex centre of the view. */
  re: number;
  im: number;
  /** Julia constant. */
  cRe: number;
  cIm: number;
  iter: number;
  /** Final device px per image px (≥ 1 for reduced-resolution images): keeps line weights. */
  aa: number;
  /** Samples per px: 1 (centre), 2 (diagonal pair) or 4 (rotated grid), as the shader's taps. */
  taps: number;
  /** Ramp stops s0..s3 (12 floats, sRGB 0..1) and the background (3 floats). */
  stops: number[];
  bg: number[];
  hue: number;
  pulse: number;
  glow: number;
  detail: number;
}

const TAP_X = [[0], [-0.25, 0.25], [-0.125, 0.375, 0.125, -0.375]];
// tap offsets in GL (y-up) px, as tapOffset() in the shader
const TAP_Y = [[0], [0.25, -0.25], [-0.375, -0.125, 0.375, 0.125]];

const LN2 = Math.LN2;

/** Render rows [y0, y1) of the task into RGBA bytes (alpha 255). */
export function renderBand(t: DeepTask, out?: Uint8Array): Uint8Array {
  const { w, y0, y1, cx, cy, px, cos, sin, re, im, cRe, cIm, iter, aa, stops: st, bg, hue, pulse, glow, detail } = t;
  const rows = Math.max(0, y1 - y0);
  const buf = out && out.length >= rows * w * 4 ? out : new Uint8Array(rows * w * 4);
  const taps = t.taps >= 4 ? 4 : t.taps >= 2 ? 2 : 1;
  const tx = TAP_X[taps === 4 ? 2 : taps - 1], ty = TAP_Y[taps === 4 ? 2 : taps - 1];

  // per-image constants (as the shader's uniforms / per-fragment invariants)
  const minRes = Math.min(t.w, t.h);
  const pxDev = px / aa; // complex units per final device px
  const kTone = (150 + (85 - 150) * glow) * (1 - 0.25 * pulse);
  const isoGain = (0.22 + 0.38 * detail);
  const edgeK = 0.8 / Math.sqrt(aa);
  const r78 = [0, 0, 0], r80 = [0, 0, 0], ink = [0, 0, 0], col = [0, 0, 0], tmp = [0, 0, 0];
  ramp(st, 0.78, r78);
  ramp(st, 0.8, r80);
  const inkT = 0.25 + 0.35 * pulse;
  for (let i = 0; i < 3; i++) ink[i] = r80[i] + (st[9 + i] - r80[i]) * inkT;
  // "on the set" derivative threshold: the GPU's 1e14 at the hand-off, growing as px shrinks
  const dzThr = Math.max(1e14, 1 / (pxDev * pxDev));
  const bgR = bg[0], bgG = bg[1], bgB = bg[2];

  let o = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = 0; x < w; x++) {
      let ar = 0, ag = 0, ab = 0;
      for (let s = 0; s < taps; s++) {
        // offset from the frame centre in px, math orientation (y up), then the view rotation
        const ox = (x + 0.5 + tx[s] - cx) * px;
        const oy = (cy - (y + 0.5) + ty[s]) * px;
        let zx = re + (cos * ox - sin * oy);
        let zy = im + (sin * ox + cos * oy);

        // ── iterate (shade() loop) ──
        let dx = 1, dy = 0;
        let trap = 1e10;
        let m2 = zx * zx + zy * zy;
        let n = 0;
        let escaped = false, interior = false;
        // Brent periodicity check: saved point / |dz|² at a power-of-two schedule
        let sx = zx, sy = zy, sdd = 1, save = 1;
        for (let i = 0; i < iter; i++) {
          const ndx = 2 * (zx * dx - zy * dy);
          dy = 2 * (zx * dy + zy * dx);
          dx = ndx;
          const nzx = zx * zx - zy * zy + cRe;
          zy = 2 * zx * zy + cIm;
          zx = nzx;
          m2 = zx * zx + zy * zy;
          if (m2 < trap) trap = m2;
          n++;
          if (m2 > 4096) { escaped = true; break; }
          const ex = zx - sx, ey = zy - sy;
          if (ex * ex + ey * ey < 1e-18) {
            // back near a saved point: an attracting cycle only if the derivative contracted
            if (dx * dx + dy * dy < sdd) { interior = true; break; }
          }
          if (n === save) { sx = zx; sy = zy; sdd = dx * dx + dy * dy; save *= 2; }
        }

        // ── colour (shade() tail) ──
        if (escaped) {
          const dz2 = dx * dx + dy * dy;
          const l2 = Math.log2(m2);
          const sn = Math.max(1, n - Math.log2(l2) + 4);
          let d = 0.5 * Math.sqrt(m2 / Math.max(dz2, 1e-30)) * Math.log(m2);
          if (!(d === d) || d === Infinity) d = 0; // overflowed derivative: on the set
          const dpx = d / px * aa;
          const dv = d / (px * minRes);
          const tone = Math.exp(-dv * kTone);
          const wash = Math.exp(-dv * 7);
          ramp(st, 0.36 + 0.5 * pp(hue + 0.14 * Math.log2(sn)), tmp);
          const f = clamp01(0.035 * wash + 0.4 * tone * tone);
          col[0] = bgR + (tmp[0] - bgR) * f;
          col[1] = bgG + (tmp[1] - bgG) * f;
          col[2] = bgB + (tmp[2] - bgB) * f;
          const xl = Math.log2(Math.max(dv, 1e-9)) * 1.25 + 0.6 * pulse;
          const wl = 1.25 * aa / Math.max(dpx * LN2, 1e-3);
          const fr = xl + 0.5 - Math.floor(xl + 0.5);
          const line = 1 - smoothstep(0, wl, Math.abs(fr - 0.5));
          const iso = line * smoothstep(3, 14, dpx) * isoGain * (0.35 + 0.65 * wash);
          col[0] += (r78[0] - col[0]) * iso;
          col[1] += (r78[1] - col[1]) * iso;
          col[2] += (r78[2] - col[2]) * iso;
          const edge = clamp01(Math.exp(-dpx * edgeK));
          ar += col[0] + (ink[0] - col[0]) * edge;
          ag += col[1] + (ink[1] - col[1]) * edge;
          ab += col[2] + (ink[2] - col[2]) * edge;
          continue;
        }
        const dz2 = dx * dx + dy * dy;
        if (!interior && !(dz2 <= dzThr)) {
          // chaotic orbit cut short by the budget: on (or a hair from) the set → filament
          ar += ink[0]; ag += ink[1]; ab += ink[2];
          continue;
        }
        // interior: the background with a faint orbit-trap texture
        const tr = Math.sqrt(trap);
        const g = clamp01(Math.exp(-tr * 4));
        ramp(st, 0.3 + 0.35 * pp(hue + tr * 0.6), tmp);
        const k = 0.06 + 0.12 * g;
        ar += bgR + (tmp[0] - bgR) * k;
        ag += bgG + (tmp[1] - bgG) * k;
        ab += bgB + (tmp[2] - bgB) * k;
      }
      buf[o] = toByte(ar / taps);
      buf[o + 1] = toByte(ag / taps);
      buf[o + 2] = toByte(ab / taps);
      buf[o + 3] = 255;
      o += 4;
    }
  }
  return buf;
}

function toByte(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 255 : Math.round(v * 255);
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

/** GLSL pp(): ping-pong of t over [0, 2). */
function pp(t: number): number {
  const u = t - 2 * Math.floor(t / 2);
  return u > 1 ? 2 - u : u;
}

/** GLSL ramp(): 4 stops, smoothstep between them, t clamped to 0..1. */
function ramp(st: number[], t: number, out: number[]): void {
  const u = clamp01(t) * 3;
  const i = Math.min(2, Math.floor(u));
  let k = u - i;
  k = k * k * (3 - 2 * k);
  const a = i * 3, b = a + 3;
  out[0] = st[a] + (st[b] - st[a]) * k;
  out[1] = st[a + 1] + (st[b + 1] - st[a + 1]) * k;
  out[2] = st[a + 2] + (st[b + 2] - st[a + 2]) * k;
}
