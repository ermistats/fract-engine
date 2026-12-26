/**
 * Hausdorff dimension of the Julia set of z² + c, and its inverse problem.
 *
 * For an expanding f, Bowen's formula says dim J is the s at which the pressure of −s·log|f'|
 * vanishes. Computing it from the n-fold preimage sums Σ|(fⁿ)'|⁻ˢ converges badly close to the
 * Mandelbrot boundary, because at a fixed n some branches have contracted enormously and others
 * (those passing near α) hardly at all. So the preimage tree is cut by SCALE instead of depth:
 *
 *     𝓛(T) = { first nodes y on their branch with |(fⁿ)'(y)| > T }
 *     F_T(s) = Σ_{y ∈ 𝓛(T)} |(fⁿ)'(y)|⁻ˢ
 *
 * 𝓛(T) is a cover of J by pieces of diameter ≈ 1/T. By bounded distortion F_T(s) stays within
 * constants for all T exactly when s = dim J. One walk of the tree yields 𝓛(T) for every octave of
 * T at once, and the estimate is the s at which the regression of log F_T(s) on log T is flat; using
 * all octaves averages out the residual oscillation that any two of them would alias. The sums keep
 * each branch's own overshoot past T, so lattice cases (c = 0: every derivative is 2ⁿ) come out
 * exact.
 *
 * It is robust and cheap, and off by up to a few hundredths. pressure.ts is the precise one.
 */
import { csqrt, type C } from './complex.ts';
import { encloseDimension } from './pressure.ts';
import { cFromMultiplier } from './rotation.ts';

export interface DimensionOptions {
  /** log₂ of the coarsest and finest cover scale. */
  t1?: number;
  t2?: number;
  /** Give up (NaN) past this many tree nodes: f is not expanding on J, or barely. */
  maxNodes?: number;
}

const MAX_DEPTH = 20_000;

/** log|(fⁿ)'| at the first passage of every inverse branch over 2^t, for t = t1 … t2. */
function covers(c: C, t1: number, t2: number, maxNodes: number): Float64Array[] | null {
  // base point: −β, a preimage of the repelling fixed point β whose tree never returns to itself
  const [sr, si] = csqrt(1 - 4 * c[0], -4 * c[1]);
  const plus = (1 + sr) ** 2 + si ** 2 >= (1 - sr) ** 2 + si ** 2;
  const bx = -(plus ? 1 + sr : 1 - sr) / 2, by = -(plus ? si : -si) / 2;

  const count = t2 - t1 + 1;
  const out: number[][] = Array.from({ length: count }, () => []);
  // depth-first over the preimage tree. Per node: re, im, log-derivative, depth, covers passed
  const F = 5;
  let stack = new Float64Array(F * 256);
  stack[0] = bx;
  stack[1] = by;
  let sp = F, nodes = 0;
  while (sp > 0) {
    sp -= F;
    if (++nodes > maxNodes) return null;
    const [ur, ui] = csqrt(stack[sp] - c[0], stack[sp + 1] - c[1]);
    const depth = stack[sp + 3] + 1;
    const m = Math.hypot(ur, ui);
    if (m === 0) return null; // the critical value is on J: not expanding
    const l = stack[sp + 2] + Math.log(2 * m);
    let k = stack[sp + 4];
    // ±√ have the same |derivative|: both children pass together (weight 2 cancels in the slope)
    while (k < count && l > (t1 + k) * Math.LN2) out[k++].push(l);
    if (k === count) continue;
    if (depth > MAX_DEPTH) return null;
    if (sp + 2 * F > stack.length) { const g = new Float64Array(stack.length * 2); g.set(stack); stack = g; }
    for (const s of [1, -1]) {
      stack[sp] = s * ur;
      stack[sp + 1] = s * ui;
      stack[sp + 2] = l;
      stack[sp + 3] = depth;
      stack[sp + 4] = k;
      sp += F;
    }
  }
  return out.map(x => Float64Array.from(x));
}

/** log F(s) and its derivative in s. */
function logF(L: Float64Array, s: number): [number, number] {
  let f = 0, g = 0;
  for (let i = 0; i < L.length; i++) { const e = Math.exp(-s * L[i]); f += e; g -= L[i] * e; }
  return [Math.log(f), g / f];
}

export interface DimensionResult {
  /** dim_H J(z² + c), NaN when the cover did not close within the node budget. */
  dim: number;
  /** Pieces in the finest cover. */
  pieces: number;
}

export function juliaDimension(c: C, opts: DimensionOptions = {}): DimensionResult {
  const t1 = opts.t1 ?? 6, t2 = opts.t2 ?? 13;
  const cov = covers(c, t1, t2, opts.maxNodes ?? 4_000_000);
  if (!cov) return { dim: NaN, pieces: 0 };
  // slope of log F_T(s) over the octaves, and its s-derivative: Newton, with bisection as a safeguard
  const mid = (cov.length - 1) / 2;
  let lo = 0, hi = 2.05, s = 1.2;
  for (let i = 0; i < 60; i++) {
    let f = 0, d = 0;
    cov.forEach((L, k) => { const [v, g] = logF(L, s); f += (k - mid) * v; d += (k - mid) * g; });
    if (f > 0) lo = s; else hi = s;
    let n = s - f / d;
    if (!(n > lo && n < hi)) n = (lo + hi) / 2;
    const done = Math.abs(n - s) < 1e-10;
    s = n;
    if (done) break;
  }
  return { dim: s, pieces: 2 * cov[cov.length - 1].length };
}

/** Ruelle's expansion for small |c|: 1 + |c|² / (4 ln 2) + O(|c|³). */
export const ruelle = (c: C): number => 1 + (c[0] * c[0] + c[1] * c[1]) / (4 * Math.LN2);

/** Whether the critical orbit stays bounded for `iter` steps, i.e. (numerically) J is connected. */
export function isConnected(c: C, iter = 20_000): boolean {
  let x = 0, y = 0;
  for (let i = 0; i < iter; i++) {
    const t = x * x - y * y + c[0];
    y = 2 * x * y + c[1];
    x = t;
    if (x * x + y * y > 4) return false;
  }
  return true;
}

export interface DimensionLock {
  /** |f'(α)|: the radius along the ray of rotation number `turns`. */
  r: number;
  c: [number, number];
  /** Dimension at c, measured there (not the target copied back). */
  dim: number;
  connected: boolean;
  /** No set on this ray has the target's dimension: the closest one found is returned. */
  clamped: boolean;
  /** The precise measurement did not settle; `dim` is from a cover and may be off by a few hundredths. */
  approximate: boolean;
}

/** Samples of r scanned along a ray. 1 itself is parabolic and left out. */
const R_GRID = Array.from({ length: 40 }, (_, i) => 1.012 * (1.9 / 1.012) ** (i / 39));
const LOCK_TOL = 1e-3;
const coarseOn = (turns: number, r: number) => juliaDimension(cFromMultiplier(turns, r), { t1: 5, t2: 10, maxNodes: 1_000_000 }).dim;

export interface RayProfile {
  turns: number;
  r: number[];
  /** Coarse estimate of dim J at each r (biased by up to a few hundredths). */
  dim: number[];
}

/** dim J along the ray ρ = turns, the function lockDimension inverts. */
export const scanRay = (turns: number): RayProfile => ({ turns, r: R_GRID, dim: R_GRID.map(r => coarseOn(turns, r)) });

/** The transfer operator (pressure.ts), good to about 0.001 at this spacing; NaN next to parabolic parameters. */
const precise = (c: C, guess: number): number =>
  encloseDimension(c, { spacing: 0.2, guess, tests: 0, maxPoints: 12_000, maxWork: 1e7 }).dim;

/** A cover of about 2^21 pieces: always an answer, off by up to a few hundredths. */
function byCover(c: C, expected: number): number {
  const t2 = Math.max(8, Math.min(40, Math.floor(21 / Math.max(0.5, expected))));
  return juliaDimension(c, { t1: Math.max(4, t2 - 7), t2, maxNodes: 12_000_000 }).dim;
}

export function measureDimension(c: C, expected: number): number {
  const dim = precise(c, expected);
  return Number.isFinite(dim) ? dim : byCover(c, expected);
}

/**
 * All parameters on the ray ρ = turns, r ∈ (1, 1.9], whose Julia set has Hausdorff dimension
 * `target`, in order of r. Going outwards the dimension climbs through the limb attached at ρ,
 * peaks near the edge of the Mandelbrot set and falls towards 0 as J scatters into dust, so there
 * is typically one solution on each side. If no set on the ray has the target's dimension, the closest one found is returned.
 *
 * Crossings are found with a coarse, cheap cover. From there a secant search runs on the precise
 * measurement; `dim` is that measurement at the r returned.
 */
export function lockDimension(turns: number, target: number, profile = scanRay(turns)): DimensionLock[] {
  const make = ({ r, dim, approximate }: Measured, clamped: boolean): DimensionLock => {
    const c = cFromMultiplier(turns, r);
    return { r, c, dim, connected: isConnected(c), clamped, approximate };
  };
  const d = profile.dim;
  type Measured = { r: number; dim: number; approximate: boolean };
  const out: DimensionLock[] = [], near: Measured[] = [];
  // the coarse curve runs a few hundredths low: near its peak, start from just below it
  const level = Math.min(target, Math.max(...d.filter(Number.isFinite)) - 0.02);
  for (let i = 1; i < R_GRID.length; i++) {
    if (!((d[i - 1] - level) * (d[i] - level) <= 0)) continue;
    const [a, b] = [R_GRID[i - 1], R_GRID[i]], reach = b - a;
    // where the operator failed to settle twice it will again: stay with the cover
    let failed = 0;
    const measure = (r: number): Measured => {
      const c = cFromMultiplier(turns, r), v = failed < 2 ? precise(c, target) : NaN;
      if (Number.isFinite(v)) return { r, dim: v, approximate: false };
      failed++;
      return { r, dim: byCover(c, target), approximate: true };
    };
    let at = measure(a + (reach * (level - d[i - 1])) / (d[i] - d[i - 1])), slope = (d[i] - d[i - 1]) / reach;
    let best = at;
    for (let k = 0; k < 5 && Math.abs(best.dim - target) > LOCK_TOL; k++) {
      // the first step takes its slope from the coarse curve; none is longer than a cell or leaves the neighbourhood
      const step = Math.max(-reach, Math.min(reach, (target - at.dim) / slope));
      const next = measure(Math.max(R_GRID[0], a - 2 * reach, Math.min(b + 2 * reach, at.r + step)));
      if (!Number.isFinite(next.dim) || next.r === at.r) break;
      const m = (next.dim - at.dim) / (next.r - at.r);
      if (Number.isFinite(m) && m * slope > 0) slope = m;
      at = next;
      if (Math.abs(at.dim - target) < Math.abs(best.dim - target)) best = at;
    }
    // further off than this it is no solution: the coarse curve crossed the target, the set does not
    if (Math.abs(best.dim - target) > 0.02) near.push(best);
    else if (!out.some(o => Math.abs(o.r - best.r) < 0.01)) out.push(make(best, false));
  }
  if (out.length) return out;
  let k = 0;
  for (let i = 1; i < d.length; i++) if (Math.abs(d[i] - target) < Math.abs(d[k] - target) || !Number.isFinite(d[k])) k = i;
  const c = cFromMultiplier(turns, R_GRID[k]), v = precise(c, target), settled = Number.isFinite(v);
  near.push({ r: R_GRID[k], dim: settled ? v : byCover(c, target), approximate: !settled });
  const off = (x: Measured) => (Number.isFinite(x.dim) ? Math.abs(x.dim - target) : Infinity);
  return [make(near.reduce((x, y) => (off(y) < off(x) ? y : x)), true)];
}
