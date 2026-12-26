/**
 * Multifractal detrended fluctuation analysis (MF-DFA; Kantelhardt et al., 2002).
 *
 *   Y(i)     = Σ_{k ≤ i} (x_k − x̄)
 *   F²(s, v) = variance of Y in segment v of length s around its least-squares line
 *   F_q(s)   = ( mean_v F²(s, v)^{q/2} )^{1/q}   ~  s^{h(q)}
 *
 * h(2) is the Hurst / DFA exponent (0.5 uncorrelated, → 1 long memory, > 1 non-stationary). A
 * process with one scaling law has constant h; a cascade, where loud and quiet spells scale
 * differently, has h falling with q. τ(q) = q·h(q) − 1 and its Legendre transform (α, f(α)) give the
 * singularity spectrum, whose width is the "how multifractal" number.
 */
export interface Multifractal {
  q: number[];
  /** Generalised Hurst exponents h(q). */
  h: number[];
  tau: number[];
  /** Hölder exponents and spectrum. */
  alpha: number[];
  f: number[];
  /** h(2). */
  hurst: number;
  /** max α − min α. */
  width: number;
  /** Worst R² among the log–log fits: below ≈ 0.98 the scaling is not a clean power law. */
  fit: number;
}

const DEFAULT_Q = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];

function lineFit(x: number[], y: number[]): { slope: number; r2: number } {
  const n = x.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++) { sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]; syy += y[i] * y[i]; }
  const a = n * sxy - sx * sy, b = n * sxx - sx * sx, c = n * syy - sy * sy;
  return { slope: a / b, r2: c > 0 ? (a * a) / (b * c) : 1 };
}

export function mfdfa(
  x: ArrayLike<number>,
  opts: { q?: number[]; minScale?: number; maxScale?: number; scales?: number } = {},
): Multifractal | null {
  const n = x.length;
  const qs = opts.q ?? DEFAULT_Q;
  const lo = opts.minScale ?? 16, hi = opts.maxScale ?? Math.floor(n / 6);
  const count = opts.scales ?? 20;
  if (hi < 4 * lo) return null;

  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  const Y = new Float64Array(n);
  let acc = 0;
  for (let i = 0; i < n; i++) { acc += x[i] - mean; Y[i] = acc; }

  const scales = [...new Set(Array.from({ length: count }, (_, i) => Math.round(lo * (hi / lo) ** (i / (count - 1)))))];
  const logS: number[] = [];
  const logF: number[][] = qs.map(() => []);
  for (const s of scales) {
    const segs = Math.floor(n / s);
    const vars: number[] = [];
    // from both ends, so the remainder of n / s is not thrown away
    for (const off of n % s ? [0, n - segs * s] : [0]) {
      for (let v = 0; v < segs; v++) {
        const a = off + v * s;
        let sy = 0, sxy = 0, syy = 0;
        for (let i = 0; i < s; i++) { const y = Y[a + i]; sy += y; sxy += i * y; syy += y * y; }
        const mx = (s - 1) / 2, my = sy / s;
        const sxx = (s * (s * s - 1)) / 12;
        const cov = sxy - s * mx * my;
        vars.push(Math.max((syy - s * my * my - (cov * cov) / sxx) / s, 1e-24));
      }
    }
    logS.push(Math.log(s));
    qs.forEach((q, k) => {
      let m = 0;
      for (const v of vars) m += q === 0 ? Math.log(v) : v ** (q / 2);
      m /= vars.length;
      logF[k].push(q === 0 ? m / 2 : Math.log(m) / q);
    });
  }

  const fits = logF.map(y => lineFit(logS, y));
  const h = fits.map(f => f.slope);
  const tau = qs.map((q, k) => q * h[k] - 1);
  const alpha = qs.map((_, k) => {
    const a = Math.max(0, k - 1), b = Math.min(qs.length - 1, k + 1);
    return (tau[b] - tau[a]) / (qs[b] - qs[a]);
  });
  const f = qs.map((q, k) => q * alpha[k] - tau[k]);
  const i2 = qs.indexOf(2);
  return {
    q: qs, h, tau, alpha, f,
    hurst: i2 >= 0 ? h[i2] : NaN,
    width: Math.max(...alpha) - Math.min(...alpha),
    fit: Math.min(...fits.map(x => x.r2)),
  };
}
