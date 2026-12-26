/**
 * The bulb of the Mandelbrot set where α turns by p/q, in its own coordinate.
 *
 * Every c in the bulb attached to the main cardioid at w = e^{2πi·p/q} has one attracting cycle of
 * period q, and the multiplier λ of that cycle maps the bulb conformally onto the unit disc (Douady
 * and Hubbard). λ = 1 is the root, where the bulb touches the cardioid, λ = 0 the centre, λ = −1 the
 * far end. So c is not steered here but solved for:
 *
 *     f_c^q(z) = z ,   (f_c^q)'(z) = λ                                    two equations for (z, c)
 *
 * As long as |λ| < 1 no motion of λ, however large, leaves the bulb: J stays connected, keeps q arms
 * at α and moves holomorphically.
 *
 * Near the root Newton's method is no good: the cycle shrinks onto α like (1 − λ)^{1/q}, and α itself
 * solves the same equations with c on the cardioid's side. But c(λ) is analytic, on the closed disc
 * too. It is solved once on the circle |λ| = R, where the cycle is well spread, and the Taylor series
 * those values give (Cauchy's formula, a discrete Fourier transform) is used everywhere. That it sums
 * to e^{2πi·p/q}'s own c at λ = 1 is a check, not an input.
 */
import { cFromMultiplier } from './rotation.ts';
import { TAU, type C } from './complex.ts';

/**
 * Samples on the circle and its radius; Newton takes RADIAL steps to get there and SUB from one sample
 * to the next. The coefficients fall below 1e-16 by the 24th, and dividing by Rⁿ amplifies rounding,
 * so more samples would only add noise.
 */
const N = 32, R = 0.8, RADIAL = 16, SUB = 4;

type Solution = readonly [zr: number, zi: number, cr: number, ci: number];

/** Newton on (z, c) for the q-cycle of multiplier l, from a nearby solution. */
function solve(q: number, lr: number, li: number, from: Solution): Solution {
  let [zr, zi, cr, ci] = from;
  for (let it = 0; it < 30; it++) {
    // along the orbit: z, A = ∂z/∂z₀ (the multiplier so far), B = ∂z/∂c, and A's own derivatives E, G in z₀ and c
    let x = zr, y = zi, ar = 1, ai = 0, br = 0, bi = 0, er = 0, ei = 0, gr = 0, gi = 0;
    for (let k = 0; k < q; k++) {
      const er2 = 2 * (ar * ar - ai * ai + x * er - y * ei), ei2 = 2 * (2 * ar * ai + x * ei + y * er);
      const gr2 = 2 * (br * ar - bi * ai + x * gr - y * gi), gi2 = 2 * (br * ai + bi * ar + x * gi + y * gr);
      const br2 = 2 * (x * br - y * bi) + 1, bi2 = 2 * (x * bi + y * br);
      const ar2 = 2 * (x * ar - y * ai), ai2 = 2 * (x * ai + y * ar);
      const u = x * x - y * y + cr;
      y = 2 * x * y + ci;
      x = u;
      er = er2; ei = ei2; gr = gr2; gi = gi2; br = br2; bi = bi2; ar = ar2; ai = ai2;
    }
    // [A−1  B; E  G]·(dz, dc) = (z − z_q, λ − A)
    const f1r = zr - x, f1i = zi - y, f2r = lr - ar, f2i = li - ai, pr = ar - 1, pi = ai;
    const dr = pr * gr - pi * gi - (br * er - bi * ei), di = pr * gi + pi * gr - (br * ei + bi * er), d = dr * dr + di * di;
    const nzr = f1r * gr - f1i * gi - (br * f2r - bi * f2i), nzi = f1r * gi + f1i * gr - (br * f2i + bi * f2r);
    const ncr = pr * f2r - pi * f2i - (er * f1r - ei * f1i), nci = pr * f2i + pi * f2r - (er * f1i + ei * f1r);
    const sr = (nzr * dr + nzi * di) / d, si = (nzi * dr - nzr * di) / d, tr = (ncr * dr + nci * di) / d, ti = (nci * dr - ncr * di) / d;
    zr += sr; zi += si; cr += tr; ci += ti;
    if (Math.hypot(sr, si) < 1e-14 && Math.hypot(tr, ti) < 1e-15) break;
  }
  return [zr, zi, cr, ci];
}

/** The c at which 0 is periodic with period q, from a guess. */
function superattracting(q: number, [a, b]: C): [number, number] {
  for (let i = 0; i < 40; i++) {
    let x = 0, y = 0, dx = 0, dy = 0;
    for (let k = 0; k < q; k++) {
      const t = 2 * (x * dx - y * dy) + 1;
      dy = 2 * (x * dy + y * dx);
      dx = t;
      const u = x * x - y * y + a;
      y = 2 * x * y + b;
      x = u;
    }
    const m = dx * dx + dy * dy, sx = (x * dx + y * dy) / m, sy = (y * dx - x * dy) / m;
    a -= sx;
    b -= sy;
    if (Math.hypot(sx, sy) < 1e-15) break;
  }
  return [a, b];
}

export class Bulb {
  readonly p: number;
  readonly q: number;
  /** Where the bulb touches the main cardioid. */
  readonly root: C;
  /** Superattracting parameter, λ = 0. */
  readonly centre: C;
  /** Taylor coefficients of c(λ) − centre, from λ¹ up. */
  private readonly re = new Float64Array(N - 1);
  private readonly im = new Float64Array(N - 1);

  constructor(p: number, q: number) {
    this.p = p;
    this.q = q;
    this.root = cFromMultiplier(p / q);
    // the bulb is close to a disc of radius 1/q² in w: its middle is a good guess
    this.centre = superattracting(q, cFromMultiplier(p / q, 1 + 1 / (q * q)));
    let s: Solution = [0, 0, this.centre[0], this.centre[1]];
    for (let i = 1; i <= RADIAL; i++) s = solve(q, (R * i) / RADIAL, 0, s);
    const x = new Float64Array(N), y = new Float64Array(N);
    for (let k = 0; k < N; k++) {
      x[k] = s[2] - this.centre[0];
      y[k] = s[3] - this.centre[1];
      for (let i = 1; i <= SUB; i++) { const t = (TAU * (k + i / SUB)) / N; s = solve(q, R * Math.cos(t), R * Math.sin(t), s); }
    }
    for (let n = 1; n < N; n++) {
      let a = 0, b = 0;
      for (let k = 0; k < N; k++) {
        const t = (-TAU * ((n * k) % N)) / N, c = Math.cos(t), d = Math.sin(t);
        a += x[k] * c - y[k] * d;
        b += x[k] * d + y[k] * c;
      }
      this.re[n - 1] = a / (N * R ** n);
      this.im[n - 1] = b / (N * R ** n);
    }
  }

  /** The c whose attracting q-cycle has multiplier λ = x + iy, |λ| ≤ 1. */
  at(x: number, y = 0): [number, number] {
    if (!(x * x + y * y <= 1 + 1e-12)) throw new RangeError('a point of the bulb has |λ| ≤ 1');
    let a = 0, b = 0;
    for (let n = N - 2; n >= 0; n--) {
      a += this.re[n];
      b += this.im[n];
      const t = a * x - b * y;
      b = a * y + b * x;
      a = t;
    }
    return [this.centre[0] + a, this.centre[1] + b];
  }
}

// ─── dimension along a bulb ───────────────────────────────────────────────────

/** λ of the columns below. */
const COLUMNS = [0.8, 0.6, 0.4, 0.2, 0, -0.2, -0.4, -0.6, -0.8];
/**
 * dim J on the real axis of the bulbs the eleven interval classes belong to. It only depends on the
 * bulb, so it is computed once (measureDimension, good to about 0.015; `verify bulbs` recomputes some).
 */
const DIMENSION: Record<string, readonly number[]> = {
  '1/16': [1.5741, 1.6055, 1.6307, 1.6383, 1.6585, 1.6677, 1.6693, 1.6710, 1.6938],
  '1/9': [1.5198, 1.5405, 1.5482, 1.5624, 1.5858, 1.6075, 1.6276, 1.6496, 1.6767],
  '1/6': [1.4647, 1.4813, 1.5015, 1.5199, 1.5388, 1.5576, 1.5752, 1.5984, 1.6238],
  '1/5': [1.4356, 1.4552, 1.4747, 1.4922, 1.5067, 1.5251, 1.5418, 1.5639, 1.5884],
  '1/4': [1.4029, 1.4187, 1.4344, 1.4487, 1.4624, 1.4780, 1.4957, 1.5151, 1.5407],
  '2/7': [1.4949, 1.5228, 1.5370, 1.5551, 1.5716, 1.5888, 1.6075, 1.6298, 1.6543],
  '1/3': [1.3433, 1.3591, 1.3716, 1.3813, 1.3920, 1.4015, 1.4169, 1.4355, 1.4640],
  '3/8': [1.5082, 1.5400, 1.5594, 1.5784, 1.5912, 1.6083, 1.6280, 1.6482, 1.6764],
  '2/5': [1.4413, 1.4615, 1.4772, 1.4948, 1.5093, 1.5275, 1.5438, 1.5638, 1.5881],
  '4/9': [1.5211, 1.5548, 1.5778, 1.5969, 1.6170, 1.6291, 1.6438, 1.6627, 1.6885],
  '7/15': [1.5529, 1.6009, 1.6361, 1.6600, 1.6852, 1.6961, 1.7060, 1.7276, 1.7528],
};
/** Rest points keep this far from the root and the far end, so there is room to move. */
const REST = 0.6;

export interface Rest {
  /** λ on the real axis. */
  lambda: number;
  dim: number;
  /** The target lies outside what this bulb offers: the nearest rest point is returned. */
  clamped: boolean;
}

/** The point on the real axis of bulb p/q whose Julia set has dimension `target`, or the nearest. */
export function restPoint(p: number, q: number, target: number): Rest {
  const d = DIMENSION[`${p}/${q}`];
  if (!d) throw new RangeError(`no dimensions for the bulb ${p}/${q}`);
  const i0 = COLUMNS.indexOf(REST), i1 = COLUMNS.indexOf(-REST);
  if (target <= d[i0]) return { lambda: REST, dim: d[i0], clamped: target < d[i0] };
  if (target >= d[i1]) return { lambda: -REST, dim: d[i1], clamped: target > d[i1] };
  let i = i0;
  while (d[i + 1] < target) i++;
  const k = (target - d[i]) / (d[i + 1] - d[i]);
  return { lambda: COLUMNS[i] + k * (COLUMNS[i + 1] - COLUMNS[i]), dim: target, clamped: false };
}
