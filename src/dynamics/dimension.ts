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
 * Accuracy, measured against published values and finer covers: docs/VALIDATION.md.
 */
import { csqrt, type C } from './complex.ts';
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
  /** Dimension at c, measured on the fine cover (not the target copied back). */
  dim: number;
  connected: boolean;
  /** The target lies above every dimension on this ray: the closest point is returned. */
  clamped: boolean;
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

/**
 * Fine measurement within a fixed budget: the cover has ≈ 2^(t2·dim) pieces, so t2 is chosen to
 * keep about 2^21 of them whatever the dimension.
 */
export function measureDimension(c: C, expected: number): number {
  const t2 = Math.max(8, Math.min(40, Math.floor(21 / Math.max(0.5, expected))));
  return juliaDimension(c, { t1: Math.max(4, t2 - 7), t2, maxNodes: 12_000_000 }).dim;
}

/**
 * All parameters on the ray ρ = turns, r ∈ (1, 1.9], whose Julia set has Hausdorff dimension
 * `target`, in order of r. Going outwards the dimension climbs through the limb attached at ρ,
 * peaks near the edge of the Mandelbrot set and falls towards 0 as J scatters into dust, so there
 * is typically one solution on each side. If the target is above the peak, the peak is returned.
 *
 * Crossings are bracketed and bisected with a coarse, cheap cover. Its error varies slowly with r, so
 * the result is corrected against the fine one: measure, shift the coarse target by the defect,
 * solve again.
 */
export function lockDimension(turns: number, target: number, profile = scanRay(turns)): DimensionLock[] {
  const coarse = (r: number) => coarseOn(turns, r);
  const fine = (r: number) => measureDimension(cFromMultiplier(turns, r), target);
  const make = (r: number, dim: number, clamped: boolean): DimensionLock => {
    const c = cFromMultiplier(turns, r);
    return { r, c, dim, connected: isConnected(c), clamped };
  };
  const d = profile.dim;
  /** Root of coarse(r) = goal nearest to r0, or null when there is no crossing within two cells. */
  const root = (goal: number, i0: number): number | null => {
    for (const i of [i0, i0 - 1, i0 + 1, i0 - 2, i0 + 2]) {
      if (i < 1 || i >= R_GRID.length || !((d[i - 1] - goal) * (d[i] - goal) <= 0)) continue;
      let a = R_GRID[i - 1], b = R_GRID[i];
      const up = d[i] > d[i - 1];
      for (let k = 0; k < 14; k++) { const m = (a + b) / 2; if ((coarse(m) > goal) === up) b = m; else a = m; }
      return (a + b) / 2;
    }
    return null;
  };

  const out: DimensionLock[] = [];
  for (let i = 1; i < R_GRID.length; i++) {
    if (!((d[i - 1] - target) * (d[i] - target) <= 0)) continue;
    let r = root(target, i), dim = r === null ? NaN : fine(r), goal = target;
    for (let k = 0; k < 3 && r !== null && Math.abs(dim - target) > LOCK_TOL; k++) {
      goal += target - dim;
      const next = root(goal, i);
      if (next === null) break;
      const v = fine(next);
      if (!(Math.abs(v - target) < Math.abs(dim - target))) break;
      r = next;
      dim = v;
    }
    if (r !== null && Number.isFinite(dim) && !out.some(o => Math.abs(o.r - r) < 0.02)) out.push(make(r, dim, false));
  }
  if (out.length) return out;
  let best = 0;
  for (let i = 1; i < d.length; i++) if (Math.abs(d[i] - target) < Math.abs(d[best] - target) || !Number.isFinite(d[best])) best = i;
  return [make(R_GRID[best], fine(R_GRID[best]), true)];
}
