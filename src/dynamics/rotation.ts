/**
 * Rotation numbers. The α fixed point of f(z) = z² + c is z = w/2 with multiplier f'(α) = w when
 *
 *     c(w) = w/2 − w²/4 ,   w = r·e^{2πi·ρ}
 *
 * so |w| = 1 is the main cardioid's boundary and ρ is the angle f turns by near α. At a rational
 * ρ = p/q the q/p-limb is attached: just outside, the critical orbit is caught by a cycle of period
 * q whose points turn by p/q around α, and q spiral arms meet there. Frequency ratios of two
 * coupled oscillators lock onto rationals in the same way, which is why a musical interval has a
 * natural place on this curve (audio/harmony.ts).
 */
import { TAU, arg, csqrt, step, type C } from './complex.ts';

/** c on (r = 1), inside (r < 1) or outside (r > 1) the main cardioid at rotation number `turns`. */
export function cFromMultiplier(turns: number, r = 1): [number, number] {
  const wr = r * Math.cos(TAU * turns), wi = r * Math.sin(TAU * turns);
  return [wr / 2 - (wr * wr - wi * wi) / 4, wi / 2 - (wr * wi) / 2];
}

/** The inverse of cFromMultiplier: w = 1 − √(1 − 4c), as turns in (−½, ½] and modulus. */
export function multiplierOf(c: C): { turns: number; r: number } {
  const [a, b] = csqrt(1 - 4 * c[0], -4 * c[1]);
  return { turns: Math.atan2(-b, 1 - a) / TAU, r: Math.hypot(1 - a, b) };
}

export interface Rational {
  p: number;
  q: number;
  /** Path from 1/1 in the Stern–Brocot tree, e.g. "RL" for 3/2. */
  path: string;
}

/**
 * The simplest rational in [lo, hi] (0 < lo ≤ hi): the first node of the Stern–Brocot tree that
 * lands in the interval, so no fraction with a smaller numerator or denominator does.
 */
export function simplestRational(lo: number, hi: number): Rational {
  if (!(lo > 0) || !(hi >= lo) || !Number.isFinite(hi)) throw new RangeError('simplestRational needs 0 < lo <= hi');
  let a = 0, b = 1, c = 1, d = 0;
  let path = '';
  for (;;) {
    const p = a + c, q = b + d;
    const v = p / q;
    if (v < lo) { a = p; b = q; path += 'R'; }
    else if (v > hi) { c = p; d = q; path += 'L'; }
    else return { p, q, path };
    if (path.length > 4096) throw new RangeError('interval too narrow');
  }
}

/** The simplest frequency ratio within ±tol cents of `cents`. */
export function intervalRatio(cents: number, tol = 18): Rational {
  return simplestRational(2 ** ((cents - tol) / 1200), 2 ** ((cents + tol) / 1200));
}

export interface Cycle {
  period: number;
  points: [number, number][];
  /** |multiplier| of the cycle: < 1 attracting, 0 superattracting. */
  multiplier: number;
}

/** The attracting cycle the critical orbit settles on, or null (escaping, or not settled). */
export function attractingCycle(c: C, maxPeriod = 256, settle = 200_000): Cycle | null {
  let z: [number, number] = [0, 0];
  for (let i = 0; i < settle; i++) {
    z = step(z, c);
    if (z[0] * z[0] + z[1] * z[1] > 16) return null;
  }
  const z0 = z;
  const points: [number, number][] = [];
  let m = 1;
  for (let k = 1; k <= maxPeriod; k++) {
    points.push(z);
    m *= 2 * Math.hypot(z[0], z[1]);
    z = step(z, c);
    if (Math.hypot(z[0] - z0[0], z[1] - z0[1]) < 1e-9) return { period: k, points, multiplier: m };
  }
  return null;
}

/**
 * Combinatorial rotation number of a cycle about α, measured from the points themselves: sort them
 * by angle around α and see how many places f moves each one. Null when f does not rotate them.
 */
export function measuredRotation(c: C, turns: number, r: number): { p: number; q: number } | null {
  const cyc = attractingCycle(c);
  if (!cyc || cyc.period < 2) return null;
  const q = cyc.period;
  const ax = (r * Math.cos(TAU * turns)) / 2, ay = (r * Math.sin(TAU * turns)) / 2;
  const order = cyc.points
    .map((z, i) => ({ i, a: arg([z[0] - ax, z[1] - ay]) }))
    .sort((x, y) => x.a - y.a)
    .map(o => o.i);
  const place = new Array<number>(q);
  order.forEach((i, k) => { place[i] = k; });
  const shift = (place[1 % q] - place[0] + q) % q;
  for (let i = 0; i < q; i++) if ((place[(i + 1) % q] - place[i] + q) % q !== shift) return null;
  return { p: shift, q };
}
