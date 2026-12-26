/**
 * Hausdorff dimension of J(z² + c) from the transfer operator, with bounds.
 *
 *     (L_s φ)(x) = Σ_{y² + c = x} |2y|⁻ˢ φ(y)
 *
 * has a positive eigenfunction, and dim J is the s at which its eigenvalue is 1 (Bowen, Ruelle).
 *
 * **Solving.** log φ and its gradient are kept on a net of points of J. Between them log φ is linear,
 * so the error is second order in the spacing. φ is steep near the critical orbit, where preimages
 * nearly coincide, so the spacing is `spacing` times the distance to that orbit. L_s is applied to
 * value and gradient until the eigenvalue settles, and a secant search moves s.
 *
 * **Bounds.** For any positive φ bounded above and below, L_sᵐφ ≤ φ on J implies dim J ≤ s, and ≥
 * implies ≥ (iterate: the norms of L_sⁿ1 stay bounded, or stay away from 0). A little above the solution
 * the eigenvalue is below 1, and so is L_sᵐφ/φ everywhere once the gap beats the interpolation error.
 * `hi` is an s at which that was checked, with the φ solved for there, and `lo` likewise. The points
 * checked lie on J but not on the net. They are a finite sample in float64, not interval arithmetic: a
 * numerical enclosure, not a proof.
 */
import { csqrt, type C } from './complex.ts';

export interface Enclosure {
  dim: number;
  /** L_sᵐφ ≥ φ was found at lo and ≤ φ at hi, at every tested point. */
  lo: number;
  hi: number;
  /** Points of the net, and points tested. */
  points: number;
  tested: number;
}

export interface EnclosureOptions {
  /** Net spacing as a share of the distance to the critical orbit. Halving it divides the error by about 4. */
  spacing?: number;
  /** Look for the solution near here. */
  guess?: number;
  /** Points of J the bounds are tested at; 0 for the estimate alone. */
  tests?: number;
  /** Give up past this many points, or points × applications of L (about 10 ns each): f is hardly expanding. */
  maxPoints?: number;
  maxWork?: number;
}

/** Applications of L in the bounds. Each one averages the interpolation error over twice as many points. */
const DEPTH = 4;
const CRITICAL = 400;

/** One point of J per cell; cells halve in size as they approach the critical orbit. */
class Net {
  readonly x: number[] = [];
  readonly y: number[] = [];
  /** Points of J that fell into a cell already taken. */
  readonly spare: number[] = [];
  private readonly cells = new Map<number, number>();
  private readonly post: number[] = [];
  private readonly spacing: number;

  constructor(c: C, spacing: number, max: number) {
    this.spacing = spacing;
    // the critical orbit, up to where it escapes or keeps coming back to the same places
    for (let a = c[0], b = c[1], i = 0, old = 0; i < CRITICAL && old < 40 && a * a + b * b < 16; i++) {
      const seen = this.post.some((p, k) => k % 2 === 0 && Math.hypot(p - a, this.post[k + 1] - b) < 1e-4);
      if (seen) old++; else { this.post.push(a, b); old = 0; }
      const t = a * a - b * b + c[0];
      b = 2 * a * b + c[1];
      a = t;
    }
    const [sr, si] = csqrt(1 - 4 * c[0], -4 * c[1]);
    const s = (1 + sr) ** 2 + si ** 2 >= (1 - sr) ** 2 + si ** 2 ? 1 : -1;
    this.add((1 + s * sr) / 2, (s * si) / 2); // β, always on J
    // breadth first over preimages. A cell shows only its first point's preimages, which can leave gaps:
    // the spare points' own are offered too
    for (let k = 0, j = 0; (k < this.x.length || j < this.spare.length) && this.x.length <= max;) {
      const own = k < this.x.length;
      const [u, v] = own ? csqrt(this.x[k] - c[0], this.y[k] - c[1]) : csqrt(this.spare[j] - c[0], this.spare[j + 1] - c[1]);
      if (own) k++; else j += 2;
      for (const w of [1, -1]) if (!this.add(w * u, w * v) && own) this.spare.push(w * u, w * v);
    }
  }

  private level(x: number, y: number): number {
    const { post } = this;
    let d = 1;
    for (let i = 0; i < post.length; i += 2) d = Math.min(d, (post[i] - x) ** 2 + (post[i + 1] - y) ** 2);
    return Math.max(-30, Math.floor(Math.log2(this.spacing * Math.sqrt(d))));
  }
  private static key(l: number, i: number, j: number): number { return ((l + 31) * 4194304 + (i & 4194303)) * 4194304 + (j & 4194303); }
  private add(x: number, y: number): boolean {
    const h = 2 ** this.level(x, y), key = Net.key(Math.log2(h), Math.floor(x / h), Math.floor(y / h));
    if (this.cells.has(key)) return false;
    this.cells.set(key, this.x.length);
    this.x.push(x);
    this.y.push(y);
    return true;
  }
  /** Index of a nearest point (among the cells around, at the sizes that occur there). */
  near(x: number, y: number): number {
    const at = this.level(x, y);
    let best = Infinity, id = -1;
    for (let r = 0; r < 64; r++) {
      for (let l = at - 1; l <= at + 1; l++) {
        const h = 2 ** l, i0 = Math.floor(x / h), j0 = Math.floor(y / h);
        for (let i = i0 - r; i <= i0 + r; i++) {
          for (let j = j0 - r; j <= j0 + r; j += Math.abs(i - i0) === r ? 1 : 2 * r) {
            const k = this.cells.get(Net.key(l, i, j));
            if (k === undefined) continue;
            const d = (this.x[k] - x) ** 2 + (this.y[k] - y) ** 2;
            if (d < best) { best = d; id = k; }
          }
        }
      }
      if (id >= 0 && r > 0) break;
    }
    return id;
  }
}

/** exp, by its series where that is exact to 1e-14 (nearly always here). */
function exp(u: number): number {
  return u < 0.02 && u > -0.02 ? 1 + u * (1 + u * (1 / 2 + u * (1 / 6 + u * (1 / 24 + u * (1 / 120 + u / 720))))) : Math.exp(u);
}

/** φ on a net, with the complex gradient of log φ: φ(x) ≈ φ(xₖ) · exp Re(gradient · (x − xₖ)). */
class Eigenfunction {
  readonly net: Net;
  steps = 0;
  private readonly n: number;
  // per net point: ±√(x − c) as nearest net points and offsets, and log|2√(x − c)|
  private readonly to: Int32Array;
  private readonly off: Float64Array;
  private readonly root: Float64Array;
  /** |2√(x − c)|⁻ˢ for the s last used. */
  private readonly weight: Float64Array;
  private at = NaN;
  private v: Float64Array;
  private gx: Float64Array;
  private gy: Float64Array;
  private v2: Float64Array;
  private gx2: Float64Array;
  private gy2: Float64Array;

  constructor(c: C, spacing: number, max: number) {
    const net = this.net = new Net(c, spacing, max), n = this.n = net.x.length;
    this.to = new Int32Array(2 * n);
    this.off = new Float64Array(4 * n);
    this.root = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) {
      const [p, q] = csqrt(net.x[i] - c[0], net.y[i] - c[1]);
      this.root.set([p, q, Math.log(2 * Math.hypot(p, q))], 3 * i);
      for (const t of [0, 1]) {
        const a = t ? -p : p, b = t ? -q : q, k = net.near(a, b);
        this.to[2 * i + t] = k;
        this.off[4 * i + 2 * t] = a - net.x[k];
        this.off[4 * i + 2 * t + 1] = b - net.y[k];
      }
    }
    this.weight = new Float64Array(n);
    [this.v, this.gx, this.gy, this.v2, this.gx2, this.gy2] = Array.from({ length: 6 }, () => new Float64Array(n));
    this.v.fill(1);
  }

  /** φ ← L_s φ, normalised. Returns the log of the growth. */
  private apply(s: number): number {
    const { n, to, off, root, weight, v, gx, gy, v2, gx2, gy2 } = this;
    if (s !== this.at) for (let i = 0; i < n; i++) weight[i] = Math.exp(-s * root[3 * i + 2]);
    this.at = s;
    let before = 0, after = 0;
    for (let i = 0; i < n; i++) {
      const p = root[3 * i], q = root[3 * i + 1], m = 2 * (p * p + q * q);
      let sum = 0, ax = 0, ay = 0;
      for (let t = 0; t < 2; t++) {
        const k = to[2 * i + t], f = v[k] * exp(gx[k] * off[4 * i + 2 * t] - gy[k] * off[4 * i + 2 * t + 1]);
        // chain rule through y = ±√(x − c): dy/dx = 1/(2y)
        const w = t ? -f : f, r = (w * p) / m, j = (-w * q) / m;
        sum += f;
        ax += gx[k] * r - gy[k] * j;
        ay += gx[k] * j + gy[k] * r;
      }
      // and the weight |2y|⁻ˢ itself: d log = −s·dx/(2y²)
      const zr = p * p - q * q, zi = 2 * p * q, mm = 2 * (zr * zr + zi * zi);
      v2[i] = sum * weight[i];
      gx2[i] = ax / sum - (s * zr) / mm;
      gy2[i] = ay / sum + (s * zi) / mm;
      before += v[i];
      after += v2[i];
    }
    for (let i = 0; i < n; i++) v2[i] *= n / after;
    [this.v, this.gx, this.gy, this.v2, this.gx2, this.gy2] = [v2, gx2, gy2, v, gx, gy];
    this.steps++;
    return Math.log(after / before);
  }

  /**
   * log of the leading eigenvalue of L_s, as exactly as a secant step needs it. The iterates approach it
   * geometrically, slowly when f barely expands, so their limit is extrapolated (Aitken). `settle` waits
   * for φ itself instead.
   */
  pressure(s: number, maxSteps: number, settle = false): number {
    let a = this.apply(s), b = this.apply(s), last = b, quiet = 0;
    while (this.steps < maxSteps) {
      const c = this.apply(s), d = c - b, e = d - (b - a), limit = settle || Math.abs(e) < 1e-15 ? c : c - (d * d) / e;
      [a, b] = [b, c];
      quiet = Math.abs(limit - last) < Math.max(1e-12, 1e-3 * Math.abs(limit)) ? quiet + 1 : 0;
      last = limit;
      if (quiet === 8) return limit;
    }
    return NaN;
  }

  /** log φ at an offset from net point k. */
  near(k: number, dx: number, dy: number): number { return Math.log(this.v[k]) + this.gx[k] * dx - this.gy[k] * dy; }
}

/** Points x of J with their preimages m steps back, located on the net once and for all. */
class Probe {
  readonly n: number;
  // per point: x itself, then its 2ᵐ preimages, as net point and offset; and log|(fᵐ)'| at those
  private readonly at: Int32Array;
  private readonly off: Float64Array;
  private readonly log: Float64Array;

  constructor(c: C, phi: Eigenfunction, max: number) {
    const { net } = phi, { spare } = net, B = 1 << DEPTH;
    // the spare points lie all over J and never on the net
    const stride = Math.max(1, Math.round(spare.length / 2 / max)), n = this.n = Math.ceil(spare.length / 2 / stride);
    this.at = new Int32Array(n * (B + 1));
    this.off = new Float64Array(2 * n * (B + 1));
    this.log = new Float64Array(n * B);
    const x = new Float64Array(2 * B), y = new Float64Array(2 * B), w = new Float64Array(2 * B);
    const locate = (slot: number, a: number, b: number) => {
      const k = net.near(a, b);
      this.at[slot] = k;
      this.off[2 * slot] = a - net.x[k];
      this.off[2 * slot + 1] = b - net.y[k];
    };
    for (let i = 0; i < n; i++) {
      // a binary tree: the preimages of node k are 2k and 2k + 1
      x[1] = spare[2 * i * stride];
      y[1] = spare[2 * i * stride + 1];
      locate(i * (B + 1), x[1], y[1]);
      for (let k = 1; k < B; k++) {
        const [u, v] = csqrt(x[k] - c[0], y[k] - c[1]), e = w[k] + Math.log(2 * Math.hypot(u, v));
        for (const t of [0, 1]) { x[2 * k + t] = t ? -u : u; y[2 * k + t] = t ? -v : v; w[2 * k + t] = e; }
      }
      for (let k = 0; k < B; k++) { locate(i * (B + 1) + 1 + k, x[B + k], y[B + k]); this.log[i * B + k] = w[B + k]; }
    }
  }

  /** Smallest and largest log (L_sᵐφ / φ) over the points. */
  range(phi: Eigenfunction, s: number): [number, number] {
    const B = 1 << DEPTH;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < this.n; i++) {
      const o = i * (B + 1);
      let sum = 0;
      for (let k = 0; k < B; k++) sum += Math.exp(this.value(phi, o + 1 + k) - s * this.log[i * B + k]);
      const r = Math.log(sum) - this.value(phi, o);
      lo = Math.min(lo, r);
      hi = Math.max(hi, r);
    }
    return [lo, hi];
  }
  private value(phi: Eigenfunction, slot: number): number { return phi.near(this.at[slot], this.off[2 * slot], this.off[2 * slot + 1]); }
}

/** dim_H J(z² + c) with bounds, or NaN when f is not expanding enough to settle. */
export function encloseDimension(c: C, { spacing = 0.1, guess = 1.3, tests = 4000, maxPoints = 150_000, maxWork = 4e8 }: EnclosureOptions = {}): Enclosure {
  const phi = new Eigenfunction(c, spacing, maxPoints), { net } = phi;
  const none: Enclosure = { dim: NaN, lo: NaN, hi: NaN, points: net.x.length, tested: 0 };
  if (net.x.length > maxPoints) return none;
  const maxSteps = Math.max(100, maxWork / net.x.length);
  let s0 = guess, p0 = phi.pressure(s0, maxSteps), slope = 0.7;
  let s = s0 + Math.max(-0.3, Math.min(0.3, p0 / slope)), p = phi.pressure(s, maxSteps);
  for (let i = 0; i < 20 && Math.abs(p) > 1e-11 && s !== s0; i++) {
    // the pressure falls with s, by the Lyapunov exponent
    const m = (p0 - p) / (s - s0);
    if (m > 0.02) slope = m;
    [s0, p0] = [s, p];
    s = Math.max(0.01, Math.min(2.3, s + Math.max(-0.3, Math.min(0.3, p / slope))));
    p = phi.pressure(s, maxSteps);
  }
  if (!(Math.abs(p) < 1e-8)) return none;
  if (!tests) return { ...none, dim: s };

  phi.pressure(s, maxSteps, true);
  const probe = new Probe(c, phi, tests), [low, high] = probe.range(phi, s);
  /** Step away from s until the inequality holds at every point. */
  const bound = (sign: 1 | -1, excess: number): number => {
    let d = (1.05 * Math.max(0, excess)) / (DEPTH * slope) + 1e-9;
    for (let i = 0; i < 12; i++, d *= 1.5) {
      phi.steps = 0;
      if (!Number.isFinite(phi.pressure(s + sign * d, maxSteps, true))) break;
      const [a, b] = probe.range(phi, s + sign * d);
      if (sign > 0 ? b <= 0 : a >= 0) return s + sign * d;
    }
    return NaN;
  };
  return { dim: s, lo: bound(-1, -low), hi: bound(1, high), points: net.x.length, tested: probe.n };
}

/**
 * The same for real c < −2 by an unrelated method, for checking: the Fredholm determinant of L_s from
 * the periodic points of f (Jenkinson and Pollicott 2002). J is then a Cantor set on the real line, all
 * branches ±√(x − c) contract, and the error falls faster than exponentially with the period N.
 */
export function determinantDimension(c: number, N = 12): number {
  if (!(c < -2)) throw new RangeError('needs a real c < −2');
  // log|(fⁿ)'| and 1/|1 − 1/(fⁿ)'| at every point of period n
  const cycles = Array.from({ length: N }, (_, m) => {
    const n = m + 1;
    return Array.from({ length: 2 ** n }, (_, word) => {
      let x = 1;
      for (let i = 0; i < n * Math.ceil(80 / n); i++) x = ((word >> (i % n)) & 1 ? -1 : 1) * Math.sqrt(x - c);
      let d = 1;
      for (let i = 0; i < n; i++) { d *= 2 * x; x = x * x + c; }
      return [Math.log(Math.abs(d)), 1 / (1 - 1 / d)];
    });
  });
  const det = (s: number) => {
    const t = cycles.map(list => list.reduce((q, [l, k]) => q + Math.exp(-s * l) * k, 0)), d = [1];
    for (let n = 1; n <= N; n++) d.push(-t.slice(0, n).reduce((q, v, k) => q + v * d[n - 1 - k], 0) / n);
    return d.reduce((q, v) => q + v);
  };
  let a = 0, b = 1;
  for (let i = 0; i < 52; i++) { const m = (a + b) / 2; if (Math.sign(det(m)) === Math.sign(det(a))) a = m; else b = m; }
  return (a + b) / 2;
}
