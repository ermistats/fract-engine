/**
 * Symbolic dynamics on J(z² + c). The two inverse branches of f are g₀ = +√(z − c), g₁ = −√(z − c)
 * (principal root), so every point has an itinerary: bit k says which half-plane fᵏ(z) lies in.
 *
 *   encode   b₀b₁…b_{N−1}  →  z = g_{b₀} ∘ g_{b₁} ∘ … ∘ g_{b_{N−1}} (β)
 *   decode   z  →  bₖ = [fᵏ(z) not principal]
 *
 * Decoding undoes encoding exactly, bit by bit, provided the arithmetic carries enough precision:
 * iterating forward loses log₂|2zₖ| bits per step, so N symbols need about log₂|(f^N)'(z)| bits.
 * A repeated word b₀…b_{p−1} pins down a repelling point of period p.
 */
import { abs, csqrt, isPrincipal, mul, step, type C } from './complex.ts';
import { sqrAdd, sqrtC, toFixed, toNumber, type FixC } from './fixed.ts';

export type Bits = readonly number[];

/** The fixed point β of larger multiplier: on J for every c, and where the pull-back starts. */
export function beta(c: C): [number, number] {
  const [sr, si] = csqrt(1 - 4 * c[0], -4 * c[1]);
  const a: C = [(1 + sr) / 2, si / 2], b: C = [(1 - sr) / 2, -si / 2];
  return abs(a) >= abs(b) ? [a[0], a[1]] : [b[0], b[1]];
}

/**
 * The orbit z₀ … z_N of the encoded point in float64, obtained by pulling back (which contracts
 * errors) rather than iterating forward (which amplifies them).
 */
export function encodedOrbit(bits: Bits, c: C): { zr: Float64Array; zi: Float64Array } {
  const n = bits.length;
  const zr = new Float64Array(n + 1), zi = new Float64Array(n + 1);
  [zr[n], zi[n]] = beta(c);
  for (let k = n - 1; k >= 0; k--) {
    const [a, b] = csqrt(zr[k + 1] - c[0], zi[k + 1] - c[1]);
    zr[k] = bits[k] ? -a : a;
    zi[k] = bits[k] ? -b : b;
  }
  return { zr, zi };
}

/** log₂|(fᵏ)'(z₀)| for k = 0 … N along the encoded orbit. */
export function depthProfile(bits: Bits, c: C): Float64Array {
  const { zr, zi } = encodedOrbit(bits, c);
  const out = new Float64Array(bits.length + 1);
  for (let k = 0; k < bits.length; k++) out[k + 1] = out[k] + Math.log2(2 * Math.hypot(zr[k], zi[k]));
  return out;
}

/** Fraction bits needed to decode every symbol again. */
export function precisionFor(bits: Bits, c: C, guard = 64): number {
  let m = 0;
  for (const v of depthProfile(bits, c)) m = Math.max(m, v);
  return Math.ceil(m) + guard;
}

/** The encoded point to `precision` fraction bits. */
export function encode(bits: Bits, c: C, precision = precisionFor(bits, c)): FixC {
  const cr = toFixed(c[0], precision), ci = toFixed(c[1], precision);
  const [bx, by] = beta(c);
  let z: FixC = { re: toFixed(bx, precision), im: toFixed(by, precision), bits: precision };
  for (let k = bits.length - 1; k >= 0; k--) {
    const r = sqrtC(z.re - cr, z.im - ci, precision);
    z = bits[k] ? { re: -r.re, im: -r.im, bits: precision } : r;
  }
  return z;
}

/** Read up to `n` symbols back by iterating forward; stops when the orbit leaves J for good. */
export function decode(z: FixC, c: C, n: number): number[] {
  const cr = toFixed(c[0], z.bits), ci = toFixed(c[1], z.bits);
  const out: number[] = [];
  const far = 1n << BigInt(z.bits + 3);
  for (let k = 0; k < n; k++) {
    if (z.re > far || z.re < -far || z.im > far || z.im < -far) break;
    out.push(z.re > 0n || (z.re === 0n && z.im >= 0n) ? 0 : 1);
    z = sqrAdd(z, cr, ci);
  }
  return out;
}

export interface PeriodicPoint {
  z: [number, number];
  period: number;
  /** Λ = (f^p)'(z), complex: J is asymptotically invariant under z* + δ → z* + Λδ. */
  multiplier: [number, number];
  /** |f^p(z) − z| after polishing. */
  residual: number;
  word: number[];
}

/** Shortest word whose repetition gives `word` (0101 → 01). */
export function primitiveWord(word: Bits): number[] {
  const n = word.length;
  for (let p = 1; p < n; p++) if (n % p === 0 && word.every((b, i) => b === word[i % p])) return word.slice(0, p);
  return word.slice();
}

/**
 * The repelling periodic point with itinerary word^∞: iterate the pull-back until it settles, then
 * polish with Newton on f^p(z) − z. The half-plane partition is not Markov, so the pull-back of a
 * word may cross the branch cut and settle on a cycle that takes m > 1 readings of the word to
 * close; the point returned then has period m·|word|. Null when nothing closes within 16 readings.
 */
export function periodicPoint(word: Bits, c: C): PeriodicPoint | null {
  let w = primitiveWord(word);
  const pull = (z: C): [number, number] => {
    let x: [number, number] = [z[0], z[1]];
    for (let k = w.length - 1; k >= 0; k--) {
      const [a, b] = csqrt(x[0] - c[0], x[1] - c[1]);
      x = w[k] ? [-a, -b] : [a, b];
    }
    return x;
  };
  let z = beta(c);
  for (let i = 0; i < 2000; i++) z = pull(z);
  let m = 0;
  for (let y = z; m < 16;) {
    y = pull(y);
    m++;
    if (Math.hypot(y[0] - z[0], y[1] - z[1]) < 1e-12) break;
    if (m === 16) return null;
  }
  const base = w;
  w = Array.from({ length: m * base.length }, (_, i) => base[i % base.length]);
  const p = w.length;
  let L: [number, number] = [1, 0];
  let res = Infinity;
  for (let it = 0; it < 8; it++) {
    let y: [number, number] = [z[0], z[1]];
    L = [1, 0];
    for (let k = 0; k < p; k++) { L = mul(L, [2 * y[0], 2 * y[1]]); y = step(y, c); }
    const e: C = [y[0] - z[0], y[1] - z[1]];
    res = abs(e);
    if (res < 1e-15 * abs(L)) break;
    const d: C = [L[0] - 1, L[1]], m = d[0] * d[0] + d[1] * d[1];
    z = [z[0] - (e[0] * d[0] + e[1] * d[1]) / m, z[1] - (e[1] * d[0] - e[0] * d[1]) / m];
  }
  if (!(res < 1e-9) || !(abs(L) > 1)) return null;
  // the polished point must still spell the word
  let y: [number, number] = [z[0], z[1]];
  for (let k = 0; k < p; k++) {
    if ((isPrincipal(y[0], y[1]) ? 0 : 1) !== w[k] && Math.abs(y[0]) > 1e-9) return null;
    y = step(y, c);
  }
  return { z, period: p, multiplier: L, residual: res, word: w };
}

/**
 * The periodic point to `precision` fraction bits: pull its float64 value back along its own word.
 * Every reading divides the error by |Λ|.
 */
export function refinePeriodic(p: PeriodicPoint, c: C, precision: number): FixC {
  const cr = toFixed(c[0], precision), ci = toFixed(c[1], precision);
  let z: FixC = { re: toFixed(p.z[0], precision), im: toFixed(p.z[1], precision), bits: precision };
  for (let n = Math.ceil(precision / Math.log2(abs(p.multiplier))); n > 0; n--) {
    for (let k = p.word.length - 1; k >= 0; k--) {
      const r = sqrtC(z.re - cr, z.im - ci, precision);
      z = p.word[k] ? { re: -r.re, im: -r.im, bits: precision } : r;
    }
  }
  return z;
}

/** Float64 value of a fixed-point complex. */
export const approx = (z: FixC): [number, number] => [toNumber(z.re, z.bits), toNumber(z.im, z.bits)];
