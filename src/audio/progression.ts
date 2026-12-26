/**
 * Which interval the harmony dwells on, moment by moment.
 *
 * A few seconds of real music hold too few notes for the ±18 cents of the whole-track estimate
 * (harmony.ts): taken window by window it jumps between ratios like 24:23 and 17:11. So the windows
 * vote for one of eleven just intervals instead, one per semitone, and a two-term dynamic programme
 * (Viterbi) picks the sequence that explains the votes with the fewest changes:
 *
 *     max  Σ_t log(share_t(k_t) + ε) − κ · #{t : k_t ≠ k_{t−1}}
 */

export interface IntervalClass {
  /** Frequency ratio a : b. */
  a: number;
  b: number;
  /** Rotation number p/q = (a − b)/a in lowest terms. */
  p: number;
  q: number;
}

const gcd = (x: number, y: number): number => (y ? gcd(y, x % y) : x);

/** Class k is k + 1 semitones. Their rotation numbers increase from 1/16 to 7/15. */
export const INTERVAL_CLASSES: readonly IntervalClass[] = (
  [[16, 15], [9, 8], [6, 5], [5, 4], [4, 3], [7, 5], [3, 2], [8, 5], [5, 3], [9, 5], [15, 8]] as const
).map(([a, b]) => { const g = gcd(a - b, a); return { a, b, p: (a - b) / g, q: a / g }; });

/** Width of a class, cents: wide enough for vibrato and detuning, narrow enough to leave its neighbours alone. */
const SIGMA = 25;
const EPSILON = 0.03;
/** Cost of a change, nats. */
const KAPPA = 2;

/** Adds an interval of `cents` (0..1200) with weight w to the votes of a window. */
export function vote(votes: Float64Array, cents: number, w: number): void {
  const k = Math.round(cents / 100);
  // σ = 25: a neighbour a semitone away would get e⁻⁸
  if (k >= 1 && k <= 11) votes[k - 1] += w * Math.exp(-((cents - 100 * k) ** 2) / (2 * SIGMA * SIGMA));
}

export interface HarmonySegment {
  /** Seconds. */
  start: number;
  end: number;
  /** Index into INTERVAL_CLASSES. */
  cls: number;
  /** Mean share of the votes it won with. */
  share: number;
}

/** Decode votes per window of `windowSec` into segments. Empty when nothing was heard. */
export function decodeProgression(votes: readonly Float64Array[], windowSec: number, kappa = KAPPA): HarmonySegment[] {
  const K = INTERVAL_CLASSES.length;
  const shares = votes.map(v => { const s = v.reduce((a, b) => a + b, 0); return s > 0 ? v.map(x => x / s) : null; });
  if (!shares.some(Boolean)) return [];
  // a silent window says nothing: every class gets the same score
  const score = (t: number, k: number) => { const s = shares[t]; return s ? Math.log(s[k] + EPSILON) : 0; };
  let best = Float64Array.from({ length: K }, (_, k) => score(0, k));
  const from: Uint8Array[] = [];
  const top = (v: Float64Array) => { let i = 0; for (let k = 1; k < K; k++) if (v[k] > v[i]) i = k; return i; };
  for (let t = 1; t < votes.length; t++) {
    const lead = top(best), next = new Float64Array(K), back = new Uint8Array(K);
    for (let k = 0; k < K; k++) {
      const stay = best[k] >= best[lead] - kappa;
      back[k] = stay ? k : lead;
      next[k] = (stay ? best[k] : best[lead] - kappa) + score(t, k);
    }
    best = next;
    from.push(back);
  }
  const path = new Uint8Array(votes.length);
  path[votes.length - 1] = top(best);
  for (let t = votes.length - 1; t > 0; t--) path[t - 1] = from[t - 1][path[t]];

  const out: HarmonySegment[] = [];
  for (let t = 0; t < path.length;) {
    let e = t, sum = 0, n = 0;
    for (; e < path.length && path[e] === path[t]; e++) { const s = shares[e]; if (s) { sum += s[path[t]]; n++; } }
    out.push({ start: t * windowSec, end: e * windowSec, cls: path[t], share: n ? sum / n : 0 });
    t = e;
  }
  return out;
}
