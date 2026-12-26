/**
 * Deep zoom by perturbation, for a fixed c.
 *
 * One orbit Z₀, Z₁, … of the view's centre is computed in arbitrary precision and rounded to
 * float64. A pixel z₀ = Z₀ + δ₀ is followed through its offset alone:
 *
 *     z = Z + δ ,   δ ← 2Zδ + δ²                       (exact; no large terms cancel)
 *
 * so float64 δ suffices down to its exponent limit instead of its 53-bit mantissa. Differences from
 * the usual Mandelbrot form, where c varies across the picture:
 *
 *  - No δc term. A block of l steps is therefore purely linear, δ ← A·δ with A = Π 2Zₖ, valid while
 *    |δ| < R. Blocks of 2ʲ steps merge as A = A₂A₁, R = min(R₁, R₂ / |A₁|): one complex number and
 *    one radius each. The same A also advances the derivative dz.
 *
 *  - Rebasing needs a second orbit. When the pixel passes closer to the critical point than its own
 *    offset (|Z + δ| < |δ|), 2Zδ and δ² nearly cancel and precision is lost. The cure is to restart
 *    from a reference that begins at 0. With c fixed that is the critical orbit C₀ = 0, C₁ = c, …:
 *    set δ = z, reference = C, index 0. (For the Mandelbrot set the main reference already starts
 *    at 0, so there it is just an index reset.)
 */
import type { C } from './complex.ts';
import { sqrAdd, toFixed, toNumber, type FixC } from './fixed.ts';

/** |z|² at which an orbit counts as escaped. */
export const BAILOUT = 65536;
/** δ and dz stay inside float64's exponent range down to this pixel size. */
export const MIN_SCALE = 1e-285;
/** Relative error allowed when a step drops δ². */
const EPS = 2 ** -46;

export interface OrbitSample {
  /** Steps taken. */
  n: number;
  escaped: boolean;
  /** Orbit fell into an attracting cycle. */
  interior: boolean;
  /** |z|² at the end. */
  m2: number;
  /** log|dz/dz₀|. */
  logdz: number;
  /** Distance estimate |z|·log|z| / |dz| (0 unless escaped). */
  de: number;
  /** min |z|² along the orbit. */
  trap: number;
}

export interface Level { ar: Float64Array; ai: Float64Array; r: Float64Array }

/** A reference orbit (indices 0 … steps) with its linear blocks: levels[j] holds blocks of 2ʲ steps. */
export interface Ref { x: Float64Array; y: Float64Array; steps: number; levels: Level[] }

export class DeepJulia {
  readonly c: C;
  readonly maxIter: number;
  /** Steps of the centre orbit before it escapes (or maxIter). */
  readonly length: number;
  /** Blocks skipped / single steps taken since construction. */
  skipped = 0;
  stepped = 0;
  rebased = 0;
  /** Use the linear blocks. They cost more than they save on short orbits (shallow views). */
  accelerate: boolean;

  private readonly main: Ref;
  private readonly crit: Ref;
  readonly out: OrbitSample = { n: 0, escaped: false, interior: false, m2: 0, logdz: 0, de: 0, trap: 0 };

  constructor(c: C, center: FixC, maxIter: number) {
    this.c = c;
    this.maxIter = maxIter;
    this.main = referenceOrbit(center, c, maxIter);
    this.length = this.main.steps;
    // the critical orbit starts at 0 and stays O(1) until it escapes: a fixed 128 bits is ample
    this.crit = referenceOrbit({ re: 0n, im: 0n, bits: 128 }, c, maxIter);
    this.accelerate = Math.max(this.length, this.crit.steps) > 128;
  }

  /** Follow the pixel at centre + (dx, dy). The result is written to (and returned as) this.out. */
  sample(dx: number, dy: number): OrbitSample {
    const { maxIter, crit, out } = this;
    let { x: Rr, y: Ri, steps: last, levels } = this.main;
    let m = 0, n = 0;
    let ddr = 1, ddi = 0;
    let zr = Rr[0] + dx, zi = Ri[0] + dy;
    let m2 = zr * zr + zi * zi;
    let trap = m2;
    let escaped = false, interior = false;
    let skipped = 0, stepped = 0;

    while (n < maxIter) {
      // the longest linear block that starts here and still covers this offset
      if (this.accelerate && m < last) {
        const ad = Math.hypot(dx, dy);
        let j = m === 0 ? levels.length - 1 : Math.min(levels.length - 1, 31 - Math.clz32(m & -m));
        while (j >= 0) {
          const L = levels[j], k = m >> j;
          if (k < L.r.length && ad < L.r[k] && n + (1 << j) <= maxIter) break;
          j--;
        }
        if (j >= 0) {
          const L = levels[j], k = m >> j;
          const ar = L.ar[k], ai = L.ai[k];
          let t = ar * dx - ai * dy;
          dy = ar * dy + ai * dx;
          dx = t;
          t = ar * ddr - ai * ddi;
          ddi = ar * ddi + ai * ddr;
          ddr = t;
          m += 1 << j;
          n += 1 << j;
          skipped++;
          zr = Rr[m] + dx;
          zi = Ri[m] + dy;
          m2 = zr * zr + zi * zi;
          if (m2 < trap) trap = m2;
          if (m2 > BAILOUT) { escaped = true; break; }
          continue;
        }
      }
      // one exact step
      const tr = 2 * Rr[m] + dx, ti = 2 * Ri[m] + dy;
      const ndx = tr * dx - ti * dy;
      dy = tr * dy + ti * dx;
      dx = ndx;
      const nd = 2 * (zr * ddr - zi * ddi);
      ddi = 2 * (zr * ddi + zi * ddr);
      ddr = nd;
      m++;
      n++;
      stepped++;
      zr = Rr[m] + dx;
      zi = Ri[m] + dy;
      m2 = zr * zr + zi * zi;
      if (m2 < trap) trap = m2;
      if (m2 > BAILOUT) { escaped = true; break; }
      const d2 = ddr * ddr + ddi * ddi;
      if (d2 < 1e-60) { interior = true; break; }
      if (m2 < dx * dx + dy * dy || m === last) {
        dx = zr;
        dy = zi;
        ({ x: Rr, y: Ri, steps: last, levels } = crit);
        m = 0;
        this.rebased++;
      }
    }
    this.skipped += skipped;
    this.stepped += stepped;
    const ad = Math.hypot(ddr, ddi);
    out.n = n;
    out.escaped = escaped;
    out.interior = interior || (!escaped && ad < 1);
    out.m2 = m2;
    out.logdz = Math.log(ad);
    out.de = escaped ? (0.5 * Math.sqrt(m2) * Math.log(m2)) / ad : 0;
    out.trap = trap;
    return out;
  }
}

/** Orbit of z₀ under z² + c, rounded to float64: indices 0 … n, ending at escape or maxIter. */
export function referenceOrbit(z0: FixC, c: C, maxIter: number): Ref {
  const cr = toFixed(c[0], z0.bits), ci = toFixed(c[1], z0.bits);
  const xs: number[] = [], ys: number[] = [];
  let z = z0;
  for (let i = 0; i <= maxIter; i++) {
    const x = toNumber(z.re, z.bits), y = toNumber(z.im, z.bits);
    xs.push(x);
    ys.push(y);
    if (x * x + y * y > BAILOUT) break;
    z = sqrAdd(z, cr, ci);
  }
  const x = Float64Array.from(xs), y = Float64Array.from(ys);
  return { x, y, steps: x.length - 1, levels: linearBlocks(x, y) };
}

function linearBlocks(x: Float64Array, y: Float64Array): Level[] {
  const n = x.length - 1;
  const levels: Level[] = [];
  let ar = new Float64Array(n), ai = new Float64Array(n), r = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    ar[k] = 2 * x[k];
    ai[k] = 2 * y[k];
    r[k] = EPS * Math.hypot(ar[k], ai[k]);
  }
  levels.push({ ar, ai, r });
  for (let m = n >> 1; m >= 1; m >>= 1) {
    const p = levels[levels.length - 1];
    ar = new Float64Array(m); ai = new Float64Array(m); r = new Float64Array(m);
    for (let k = 0; k < m; k++) {
      const i = 2 * k, j = i + 1;
      ar[k] = p.ar[i] * p.ar[j] - p.ai[i] * p.ai[j];
      ai[k] = p.ar[i] * p.ai[j] + p.ai[i] * p.ar[j];
      const a1 = Math.hypot(p.ar[i], p.ai[i]);
      const ok = a1 > 0 && Number.isFinite(ar[k]) && Number.isFinite(ai[k]);
      r[k] = ok ? Math.min(p.r[i], p.r[j] / a1) : 0;
    }
    levels.push({ ar, ai, r });
  }
  return levels;
}

/** The same pixel without perturbation: every step in full precision. Slow; the ground truth. */
export function sampleExact(c: C, z0: FixC, maxIter: number, bailout = BAILOUT): { n: number; escaped: boolean; m2: number; de: number } {
  const cr = toFixed(c[0], z0.bits), ci = toFixed(c[1], z0.bits);
  let z = z0;
  let dr = 1, di = 0, m2 = 0;
  for (let n = 0; n <= maxIter; n++) {
    const x = toNumber(z.re, z.bits), y = toNumber(z.im, z.bits);
    m2 = x * x + y * y;
    if (n > 0 && m2 > bailout) return { n, escaped: true, m2, de: (0.5 * Math.sqrt(m2) * Math.log(m2)) / Math.hypot(dr, di) };
    if (n === maxIter) break;
    const t = 2 * (x * dr - y * di);
    di = 2 * (x * di + y * dr);
    dr = t;
    z = sqrAdd(z, cr, ci);
  }
  return { n: maxIter, escaped: false, m2, de: 0 };
}
