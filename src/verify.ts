/**
 * Self-checks: every claim the engine makes, against a closed form, a published value or a slower
 * exact computation. The test suite asserts them; `fract verify` prints them.
 */
import { analyzeHarmony } from './audio/harmony.ts';
import { mfdfa } from './audio/multifractal.ts';
import { INTERVAL_CLASSES } from './audio/progression.ts';
import { cascade, cascadeHurst, dyad, noise, rng } from './audio/synth.ts';
import { abs, csqrt, mul, type C } from './dynamics/complex.ts';
import { isConnected, juliaDimension, lockDimension, measureDimension, ruelle } from './dynamics/dimension.ts';
import { determinantDimension, encloseDimension, type Enclosure } from './dynamics/pressure.ts';
import { Bulb, restPoint } from './dynamics/component.ts';
import { DeepView } from './dynamics/deepView.ts';
import { dragon, foldTurn, partitionLog } from './dynamics/dragon.ts';
import { toFixed } from './dynamics/fixed.ts';
import { beta, decode, depthProfile, encode, periodicPoint, precisionFor, refinePeriodic } from './dynamics/itinerary.ts';
import { DeepJulia, sampleExact } from './dynamics/perturb.ts';
import { attractingCycle, cFromMultiplier, measuredRotation } from './dynamics/rotation.ts';
import { Tour } from './dynamics/tour.ts';

export interface Check {
  group: string;
  claim: string;
  expected: string;
  got: string;
  pass: boolean;
}

const near = (group: string, claim: string, want: number, got: number, tol: number, digits = 4): Check => ({
  group, claim, expected: `${want.toFixed(digits)} ± ${tol}`, got: got.toFixed(digits), pass: Math.abs(got - want) <= tol,
});
const exact = (group: string, claim: string, expected: string, got: string): Check => ({ group, claim, expected, got, pass: expected === got });

/**
 * Bowen's formula from preimage sums at a fixed depth: the s with Σ|(fⁿ)'|⁻ˢ = Σ|(fⁿ⁻¹)'|⁻ˢ. Useless
 * near the Mandelbrot set, but it converges exponentially far from it, and so checks the cover there.
 */
function preimageDimension(c: C, n: number): number {
  let pts: C[] = [beta(c)], L = [0], before = L;
  for (let k = 0; k < n; k++) {
    const np: C[] = [], nl: number[] = [];
    pts.forEach((z, i) => {
      const [a, b] = csqrt(z[0] - c[0], z[1] - c[1]);
      const l = L[i] + Math.log(2 * Math.hypot(a, b));
      np.push([a, b], [-a, -b]);
      nl.push(l, l);
    });
    before = L; pts = np; L = nl;
  }
  const sum = (x: number[], s: number) => x.reduce((t, l) => t + Math.exp(-s * l), 0);
  let lo = 0, hi = 2;
  for (let i = 0; i < 50; i++) { const s = (lo + hi) / 2; if (sum(L, s) > sum(before, s)) lo = s; else hi = s; }
  return (lo + hi) / 2;
}

/** Dimension of J from a second, unrelated method: boxes met by J, decided by the distance estimate. */
export function boxDimension(c: C, lo = 6, hi = 10): number {
  const e = new DeepJulia(c, { re: 0n, im: 0n, bits: 64 }, 4000);
  const x: number[] = [], y: number[] = [];
  const R = 1.7;
  for (let k = lo; k <= hi; k++) {
    const g = 2 ** k, s = (2 * R) / g;
    let n = 0;
    for (let j = 0; j < g / 2; j++) { // J = −J: half the plane
      for (let i = 0; i < g; i++) {
        const o = e.sample(-R + (i + 0.5) * s, -R + (j + 0.5) * s);
        // |z|·log|z|/|dz| lies between half and twice the true distance
        if (o.escaped ? o.de < s / 2 : !o.interior) n++;
      }
    }
    x.push(k * Math.LN2);
    y.push(Math.log(n));
  }
  const m = x.length, sx = x.reduce((a, b) => a + b), sy = y.reduce((a, b) => a + b);
  const sxy = x.reduce((a, v, i) => a + v * y[i], 0), sxx = x.reduce((a, v) => a + v * v, 0);
  return (m * sxy - sx * sy) / (m * sxx - sx * sx);
}

export const checks: Record<string, () => Check[]> = {
  dimension: () => {
    const g = 'Hausdorff dimension of J(c)';
    const at = (c: C, t2: number) => juliaDimension(c, { t1: t2 - 8, t2, maxNodes: 2e7 }).dim;
    const small: C = [0.05, 0.05];
    return [
      near(g, 'c = 0, a circle', 1, at([0, 0], 13), 1e-9, 9),
      near(g, 'c = −20, against the n-fold preimage sum (n = 14)', preimageDimension([-20, 0], 14), at([-20, 0], 22), 1e-4, 5),
      near(g, 'c = −2.5 + i, the same', preimageDimension([-2.5, 1], 16), at([-2.5, 1], 18), 1e-3, 5),
      near(g, 'c = 0.05 + 0.05i, Ruelle: 1 + |c|²/(4 ln 2)', ruelle(small), at(small, 17), 2e-4, 5),
      near(g, 'c = −1, basilica (McMullen 1998)', 1.2683, at([-1, 0], 15), 2e-3),
      near(g, 'c = −0.1226 + 0.7449i, rabbit (McMullen 1998)', 1.3934, at([-0.12256116687665, 0.74486176661974], 15), 4e-3),
      near(g, 'c = 1/4, parabolic (McMullen 1998)', 1.0812, at([0.25, 0], 16), 2e-3),
    ];
  },
  bounds: () => {
    const g = 'Dimension with bounds';
    const rabbit: C = [-0.12256116687665, 0.74486176661974];
    const inside = (name: string, value: number, e: Enclosure): Check => ({
      group: g, claim: `${name} lies between the bounds`, expected: value.toFixed(6), got: `[${e.lo.toFixed(6)}, ${e.hi.toFixed(6)}]`, pass: e.lo <= value && value <= e.hi,
    });
    const at = (c: C, spacing: number) => encloseDimension(c, { spacing });
    const five = determinantDimension(-5), basilica = at([-1, 0], 0.02), r = [0.2, 0.1, 0.05].map(h => at(rabbit, h));
    const order = (r[0].dim - r[1].dim) / (r[1].dim - r[2].dim), width = r.map(e => e.hi - e.lo);
    return [
      near(g, 'c = −5, determinant of periodic points: period 8 against 12', five, determinantDimension(-5, 8), 1e-11, 12),
      near(g, 'c = −5: transfer operator on a net, against the determinant', five, at([-5, 0], 0.025).dim, 1e-6, 7),
      inside('c = −3: the determinant’s value', determinantDimension(-3), at([-3, 0], 0.05)),
      near(g, 'c = −1, proved to lie in [1.268352, 1.268353] (Pollicott 2025)', 1.2683525, basilica.dim, 5e-6, 7),
      inside('c = −1: the proved value', 1.2683525, basilica),
      inside('rabbit (McMullen 1998): 1.3934', 1.3934, r[2]),
      { group: g, claim: 'rabbit: change of the estimate from spacing 0.2 → 0.1 over 0.1 → 0.05 (second order: 4)', expected: '2.5 to 6', got: order.toFixed(2), pass: order > 2.5 && order < 6 },
      { group: g, claim: 'rabbit: width of the bounds at 0.2, 0.1, 0.05', expected: 'falling, last < 0.006', got: width.map(w => w.toFixed(4)).join(', '), pass: width[0] > width[1] && width[1] > width[2] && width[2] < 0.006 },
    ];
  },
  lock: () => {
    const g = 'Inverse problem: c with a given dimension';
    return ([[1 / 3, 1.4], [1 / 5, 1.55], [2 / 7, 1.6]] as const).flatMap(([turns, target]) => {
      const l = lockDimension(turns, target);
      const c = l[l.length - 1].c;
      const e = encloseDimension(c, { guess: target });
      const name = `ρ = ${turns.toFixed(3)}, target ${target}`;
      return [
        near(g, `${name}: finer measurement of the solved set`, target, e.dim, 0.003),
        { group: g, claim: `${name}: target between the bounds`, expected: String(target), got: `[${e.lo.toFixed(4)}, ${e.hi.toFixed(4)}]`, pass: e.lo <= target && target <= e.hi },
        near(g, `${name}: box count, an unrelated method`, target, boxDimension(c), 0.06, 3),
      ];
    });
  },
  rotation: () => {
    const g = 'Rotation number of the critical cycle about α';
    return ([[1, 2], [2, 3], [3, 4], [4, 5], [3, 5], [5, 7]] as const).map(([p, q]) => {
      const m = measuredRotation(cFromMultiplier(p / q, 1.02), p / q, 1.02);
      return exact(g, `c just outside the cardioid at ${p}/${q}`, `${p}/${q}`, m ? `${m.p}/${m.q}` : 'none');
    });
  },
  harmony: () => {
    const g = 'Interval heard in two synthesised notes';
    return ([['fifth', 2 ** (7 / 12), '3/2'], ['fourth', 2 ** (5 / 12), '4/3'], ['major third', 2 ** (4 / 12), '5/4'],
      ['minor third', 2 ** (3 / 12), '6/5'], ['major sixth', 2 ** (9 / 12), '5/3'], ['tritone', 2 ** (6 / 12), '7/5']] as const)
      .map(([name, ratio, want]) => {
        const iv = analyzeHarmony(dyad(ratio, 4)).interval;
        return exact(g, `equal-tempered ${name}`, want, iv ? `${iv.p}/${iv.q}` : 'none');
      });
  },
  itinerary: () => {
    const g = 'Symbols written into a point of J and read back';
    const c = cFromMultiplier(2 / 3, 1.06);
    const r = rng(42);
    const word = Array.from({ length: 1000 }, () => (r() < 0.5 ? 0 : 1));
    const bits = precisionFor(word, c);
    const back = decode(encode(word, c, bits), c, word.length);
    const wrong = word.filter((b, i) => b !== back[i]).length;
    // the same point rounded to float64 can only hold about 53 / (bits per symbol)
    const f64 = decode(encode(word, c, 53), c, word.length);
    const good = word.findIndex((b, i) => b !== f64[i]);
    return [
      exact(g, `1000 symbols at ${bits} bits: errors`, '0', String(wrong)),
      { group: g, claim: 'control: at 53 bits decoding must fail early', expected: 'first error < 80', got: `first error at ${good}`, pass: good >= 0 && good < 80 },
    ];
  },
  deep: () => {
    const g = 'Perturbation against exact arithmetic';
    const c = cFromMultiplier(2 / 3, 1.02);
    const r = rng(9);
    const word = Array.from({ length: 1000 }, () => (r() < 0.5 ? 0 : 1));
    const depth = depthProfile(word, c);
    return [40, 330, 860].map(target => {
      const k = depth.findIndex(d => d >= target);
      const scale = 2 ** -depth[k] * 0.5;
      const prec = Math.ceil(depth[k]) + 140;
      const z = encode(word, c, prec);
      const e = new DeepJulia(c, z, 6000);
      let bad = 0, worst = 0, esc = 0;
      const N = 200;
      for (let i = 0; i < N; i++) {
        const a = i * 2.399963, rr = Math.sqrt(i / N) * scale;
        const x = rr * Math.cos(a), y = rr * Math.sin(a);
        const s = e.sample(x, y);
        const t = sampleExact(c, { re: z.re + toFixed(x, prec), im: z.im + toFixed(y, prec), bits: prec }, 6000);
        if (s.escaped !== t.escaped || (t.escaped && s.n !== t.n)) bad++;
        else if (t.escaped) { esc++; worst = Math.max(worst, Math.abs(s.de / t.de - 1)); }
      }
      return {
        group: g, claim: `zoom 1e${Math.round(depth[k] * Math.log10(2))}, ${N} pixels (${esc} escaping)`,
        expected: '0 wrong counts, distance error < 1e-6', got: `${bad} wrong, ${worst.toExponential(1)}`, pass: bad === 0 && worst < 1e-6,
      };
    });
  },
  bulbs: () => {
    const g = 'Following the harmony';
    const bulbs = INTERVAL_CLASSES.map(({ p, q }) => new Bulb(p, q));
    let error = 0, root = 0;
    for (const b of bulbs) {
      for (let i = 0; i < 12; i++) {
        const a = i * 2.399963, m = 0.93 * Math.sqrt((i + 0.5) / 12), cyc = attractingCycle(b.at(m * Math.cos(a), m * Math.sin(a)), 32, 20_000);
        error = Math.max(error, cyc?.period === b.q ? Math.abs(cyc.multiplier - m) : Infinity);
      }
      const e = b.at(1);
      root = Math.max(root, Math.hypot(e[0] - b.root[0], e[1] - b.root[1]));
    }
    /** Periods met along a path of c; '~' (a cycle too slow to settle, next to a bifurcation) is left out. */
    const periods = (path: C[]): string => {
      const seen: string[] = [];
      for (const c of path) {
        const y = attractingCycle(c, 64, 6000), s = y ? (y.multiplier > 0.98 ? '~' : String(y.period)) : isConnected(c, 20_000) ? '~' : 'escapes';
        if (s !== '~' && seen[seen.length - 1] !== s) seen.push(s);
      }
      return seen.join(' ');
    };
    const pairs = [[6, 3], [6, 4], [4, 1], [3, 8], [8, 0], [9, 6], [2, 7], [10, 5], [5, 6], [1, 9]];
    let clean = 0, straight = 0, big = 0;
    for (const [i, j] of pairs) {
      const [a, b] = [INTERVAL_CLASSES[i], INTERVAL_CLASSES[j]];
      const t = new Tour([{ start: 0, end: 10, p: a.p, q: a.q }, { start: 10, end: 20, p: b.p, q: b.q }], 1.45);
      // the music at full swing, all the time
      const at = (k: number) => t.at(8 + k / 40, -0.38 * Math.sin(k * 0.9), 0.84 * Math.sin(k * 1.7));
      if (periods(Array.from({ length: 161 }, (_, k) => at(k).c)) === `${a.q} 1 ${b.q}`) clean++;
      for (let k = 0; k < 40; k++) big = Math.max(big, Math.hypot(...(at(k).lambda ?? [0, 0])));
      const [x, y] = [t.at(0).c, t.at(20).c];
      const line = periods(Array.from({ length: 161 }, (_, k) => [x[0] + ((y[0] - x[0]) * k) / 160, x[1] + ((y[1] - x[1]) * k) / 160]));
      if (line.split(' ').length > 3 || line.includes('escapes')) straight++;
    }
    let dim = 0;
    for (const [k, target] of [[6, 1.4], [4, 1.47], [2, 1.55], [9, 1.62]]) {
      const { lambda } = restPoint(INTERVAL_CLASSES[k].p, INTERVAL_CLASSES[k].q, target);
      dim = Math.max(dim, Math.abs(measureDimension(bulbs[k].at(lambda), target) - target));
    }
    const below = (claim: string, x: number, max: number): Check => ({ group: g, claim, expected: `< ${max}`, got: x.toExponential(1), pass: x < max });
    return [
      below('c(λ) in 11 bulbs, |multiplier of the q-cycle| − |λ|, largest', error, 1e-8),
      below('the series at λ = 1 against the root e^{2πi·p/q}, largest', root, 1e-12),
      exact(g, 'changes of interval that cross two bifurcations and no more, of 10', '10', String(clean)),
      ((n: number): Check => ({ group: g, claim: 'control: a straight line crosses more, of 10', expected: '> 5', got: String(n), pass: n > 5 }))(straight),
      { group: g, claim: 'largest |λ| with the music at full swing', expected: '< 0.92', got: big.toFixed(3), pass: big < 0.92 },
      below('dim J at four rest points against the target, largest error', dim, 0.003),
    ];
  },
  view: () => {
    const g = 'A view that follows c, in float64';
    const at = (t: number, r: number) => cFromMultiplier(t, r);
    const dive = (c: C, log2: number) => {
      const v = new DeepView([0.1, 0.2], 1.5, c);
      const p = v.nearest()!;
      v.apply(p[0], p[1], 1);
      v.snap();
      while (-v.log2Scale < log2) v.apply(0, 0, 2 ** 6.1);
      return v;
    };
    /** Pixels whose escape count or final |z|² disagree with exact arithmetic, offset by `shift` views. */
    const wrong = (v: DeepView, shift = 0): number => {
      const z = v.coordinate(Math.ceil(-v.log2Scale * Math.log10(2)) + 30), s = v.scaleParts();
      const fix = (q: number) => { const b = z.bits + s.exp; return b >= 0 ? toFixed(q, b) : toFixed(q, 64) >> BigInt(64 - b); };
      let bad = 0;
      for (let i = 0; i < 40; i++) {
        const a = i * 2.399963, rr = Math.sqrt((i + 0.5) / 40), x = rr * Math.cos(a), y = rr * Math.sin(a);
        const o = v.sample(x, y), X = x + shift;
        const e = sampleExact(v.c, { re: z.re + fix(s.re * X - s.im * y), im: z.im + fix(s.re * y + s.im * X), bits: z.bits }, v.k + 1500, 4096);
        if (o.escaped !== e.escaped || (e.escaped && (o.n !== e.n || Math.abs(o.m2 / e.m2 - 1) > 1e-6))) bad++;
      }
      return bad;
    };
    /** Share of a 21 × 21 grid where the distance to J is the same within an octave. */
    const look = (v: DeepView) => Array.from({ length: 441 }, (_, i) => { const s = v.sample((i % 21) / 10 - 1, Math.floor(i / 21) / 10 - 1, 900); return s.escaped ? Math.log2(s.de) : NaN; });
    const same = (a: number[], b: number[]) => a.filter((x, i) => (Number.isNaN(x) ? Number.isNaN(b[i]) : Math.abs(x - b[i]) < 1)).length / a.length;

    const c0 = at(1 / 5, 1.17), c1 = at(1 / 5 - 0.003, 1.19);
    const v = dive(c0, 1200);
    const zoom = (x: DeepView) => `10^${(-x.log2Scale * Math.log10(2)).toFixed(0)}`;
    const out = [
      exact(g, `${zoom(v)}, 40 pixels against exact arithmetic: wrong`, '0', String(wrong(v))),
      ((n: number): Check => ({ group: g, claim: 'control: the same pixels 1/50 of a view aside', expected: '> 25 wrong', got: String(n), pass: n > 25 }))(wrong(v, 0.02)),
    ];
    const before = look(v), z0 = v.center;
    for (let i = 1; i <= 60; i++) v.move([c0[0] + ((c1[0] - c0[0]) * i) / 60, c0[1] + ((c1[1] - c0[1]) * i) / 60]);
    const kept = same(before, look(v)), stay = new DeepView(z0, 1, c1);
    stay.apply(0, 0, 2 ** 60);
    const lost = same(before, look(stay));
    out.push(
      { group: g, claim: `c moved by ${Math.hypot(c1[0] - c0[0], c1[1] - c0[1]).toFixed(3)}: picture kept`, expected: '> 70 %', got: `${(100 * kept).toFixed(0)} %`, pass: kept > 0.7 },
      { group: g, claim: 'control: the old coordinate at the new c', expected: '< 30 %', got: `${(100 * lost).toFixed(0)} %`, pass: lost < 0.3 },
      exact(g, `${zoom(v)} after the move: wrong`, '0', String(wrong(v))),
    );
    return out;
  },
  loop: () => {
    const g = 'A looped bar is a self-similar zoom';
    const c = cFromMultiplier(2 / 3, 1.06);
    return ['10010010', '11010010', '10100000', '10101010'].map(w => {
      const p = periodicPoint([...w].map(Number), c);
      if (!p) return exact(g, w, 'a periodic point', 'none');
      const e = new DeepJulia(c, refinePeriodic(p, c, 256), 4000);
      // z* + δ and z* + Λδ: same orbit p steps apart, distances in ratio |Λ|
      let bad = 0, worst = 0, n = 0;
      for (let i = 0; i < 400; i++) {
        const a = i * 2.399963, rr = 1e-24 * (0.2 + 0.8 * (i / 400));
        const d: C = [rr * Math.cos(a), rr * Math.sin(a)];
        const small = { ...e.sample(d[0], d[1]) };
        const D = mul(p.multiplier, d);
        const far = e.sample(D[0], D[1]);
        if (!small.escaped || !far.escaped) { if (small.escaped !== far.escaped) bad++; continue; }
        n++;
        if (small.n !== far.n + p.period) bad++;
        else worst = Math.max(worst, Math.abs(far.de / small.de / abs(p.multiplier) - 1));
      }
      return {
        group: g, claim: `${w}: period ${p.period}, |Λ| = ${abs(p.multiplier).toFixed(1)}`,
        expected: `counts shift by ${p.period}, distances by |Λ| (< 1e-4)`, got: `${bad} of ${n} differ, ${worst.toExponential(1)}`,
        pass: n > 50 && bad <= n * 0.01 && worst < 1e-4,
      };
    });
  },
  multifractal: () => {
    const g = 'MF-DFA against closed forms';
    const x = cascade(0.75, 16);
    const m = mfdfa(x, { maxScale: 4096 })!;
    const w = mfdfa(noise(2 ** 16, 5))!;
    return [
      ...[-3, 2, 4].map(q => near(g, `binomial cascade p = 0.75, h(${q})`, cascadeHurst(0.75, q), m.h[m.q.indexOf(q)], 0.08, 3)),
      near(g, 'white noise, h(2)', 0.5, w.hurst, 0.03, 3),
      { group: g, claim: 'white noise is not multifractal: spectrum width', expected: '< 0.15', got: w.width.toFixed(3), pass: w.width < 0.15 },
    ];
  },
  dragon: () => {
    const g = 'Time folded along the dragon';
    const n = 16, d = dragon(n), N = 2 ** n;
    const seen = new Set<number>();
    let far = 0;
    for (let k = 0; k < N; k++) {
      seen.add(d.u[k] * 65536 + d.v[k]);
      if (k && Math.max(Math.abs(d.u[k] - d.u[k - 1]), Math.abs(d.v[k] - d.v[k - 1])) > 1) far++;
    }
    // the second half is the first walked backwards: reversed order, opposite turns
    let sym = 0;
    for (let k = 1; k < N / 2; k++) if (foldTurn(N - k) !== -foldTurn(k)) sym++;
    // measure is carried cell for cell: the partition sums agree in both domains
    const mass = cascade(0.7, 12);
    const f = dragon(12);
    const plane = new Map<number, number>();
    for (let k = 0; k < mass.length; k++) plane.set(f.u[k] * 65536 + f.v[k], mass[k]);
    const back = Float64Array.from(mass, (_, k) => plane.get(f.u[k] * 65536 + f.v[k])!);
    const tau = partitionLog(back, 3, 0) / 12;
    return [
      exact(g, '65 536 slices: distinct cells', String(N), String(seen.size)),
      exact(g, 'consecutive slices that are not touching cells', '0', String(far)),
      exact(g, 'folds where the second half is not the first one reversed', '0', String(sym)),
      near(g, 'cascade p = 0.7 read back off the plane: τ(3)', Math.log2(0.7 ** 3 + 0.3 ** 3), tau, 1e-9, 6),
    ];
  },
};

export function verifyAll(): Check[] {
  return Object.values(checks).flatMap(f => f());
}
