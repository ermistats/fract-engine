/**
 * The interval a piece of music dwells on, as a just ratio.
 *
 *   PCM → 8192-point spectra → peaks → up to 4 voices per frame (greedy harmonic sieve)
 *       → every pair's interval folded into one octave → weighted histogram in cents
 *       → its strongest mode → simplest ratio within ±18 cents (Stern–Brocot)
 *
 * The sieve matters. Raw peak pairs of a single note already read as 3:2 and 4:3, the ratios
 * between its own overtones; removing each voice's harmonics before looking for the next one leaves
 * only intervals between notes. ±18 cents covers the gap between equal temperament and 5-limit just
 * intonation (a tempered major third is 13.7 cents sharp of 5:4, a minor third 15.6 flat of 6:5).
 */
import { ANALYSIS_SR, fft } from './analyzer.ts';
import { intervalRatio, type Rational } from '../dynamics/rotation.ts';
import { decodeProgression, INTERVAL_CLASSES, vote, type HarmonySegment } from './progression.ts';

const N = 8192;
const HOP = 4096;
const VOICES = 4;
const HARMONICS = 8;
/** Partials decay faster than this in the salience sum. */
const DECAY = 0.84;
const MATCH_CENTS = 35;
const F_LO = 55, F_HI = 1760;
export const TOLERANCE_CENTS = 18;

export interface Peak { f: number; a: number }
export interface Voice { hz: number; salience: number }

export interface Interval extends Rational {
  /** Modal interval, 0 < cents < 1200. */
  cents: number;
  /** Error of p/q against it, cents. */
  error: number;
  /** Share of all interval weight within ±40 cents of the mode. */
  strength: number;
}

export interface Harmony {
  /** Whole-track interval; null for unpitched or single-voice sound. */
  interval: Interval | null;
  /** Where the harmony dwells on what, over time; empty for unpitched or single-voice sound. */
  progression: HarmonySegment[];
  /** The votes behind it: per window of `windowSec`, the weight of each interval class. */
  votes: Float64Array[];
  windowSec: number;
  /** Histogram over 0..1200 cents (whole track, sums to 1). */
  histogram: Float64Array;
}

/** Spectral peaks of one frame, frequency and amplitude refined by a parabola through log magnitude. */
function peaksOf(mag: Float64Array, binHz: number): Peak[] {
  const lo = Math.max(2, Math.floor(F_LO / binHz)), hi = Math.min(mag.length - 2, Math.ceil((F_HI * 3) / binHz));
  let max = 0;
  for (let k = lo; k <= hi; k++) max = Math.max(max, mag[k]);
  const floor = max * 0.01;
  const out: Peak[] = [];
  if (max < 1e-4) return out;
  for (let k = lo; k <= hi; k++) {
    if (mag[k] < floor || mag[k] <= mag[k - 1] || mag[k] < mag[k + 1]) continue;
    const a = Math.log(mag[k - 1] + 1e-12), b = Math.log(mag[k]), c = Math.log(mag[k + 1] + 1e-12);
    const d = a - 2 * b + c;
    const x = d < 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / d)) : 0;
    out.push({ f: (k + x) * binHz, a: Math.exp(b - 0.25 * (a - c) * x) });
  }
  return out.sort((p, q) => q.a - p.a).slice(0, 48);
}

const cents = (r: number) => 1200 * Math.log2(r);

/** Greedy sieve: take the most salient fundamental, delete its harmonics, repeat. */
export function voicesOf(peaks: Peak[]): Voice[] {
  let left = peaks.slice();
  const out: Voice[] = [];
  let first = 0;
  for (let v = 0; v < VOICES && left.length; v++) {
    let best: Peak | null = null, bestS = 0;
    for (const p of left) {
      if (p.f < F_LO || p.f > F_HI) continue;
      let s = 0;
      for (let h = 1; h <= HARMONICS; h++) {
        let m = 0;
        for (const o of left) if (o.a > m && Math.abs(cents(o.f / (h * p.f))) < MATCH_CENTS) m = o.a;
        s += m * DECAY ** (h - 1);
      }
      if (s > bestS) { bestS = s; best = p; }
    }
    if (!best) break;
    if (v === 0) first = bestS;
    else if (bestS < 0.12 * first) break;
    const f0 = best.f;
    out.push({ hz: f0, salience: bestS });
    left = left.filter(o => {
      const h = Math.max(1, Math.round(o.f / f0));
      return Math.abs(cents(o.f / (h * f0))) >= MATCH_CENTS;
    });
  }
  return out;
}

function modeOf(hist: Float64Array): Interval | null {
  // circular Gaussian (σ = 10 cents); near-unisons and near-octaves carry no interval
  const S = 10, W = 30;
  const sm = new Float64Array(1200);
  let total = 0;
  for (let i = 0; i < 1200; i++) {
    total += hist[i];
    let v = 0;
    for (let k = -W; k <= W; k++) v += hist[(i + k + 1200) % 1200] * Math.exp((-k * k) / (2 * S * S));
    sm[i] = v;
  }
  if (!(total > 0)) return null;
  let best = 60;
  for (let i = 60; i <= 1140; i++) if (sm[i] > sm[best]) best = i;
  if (!(sm[best] > 0)) return null;
  // centre of mass around the mode: sub-cent resolution
  let w = 0, m = 0;
  for (let k = -40; k <= 40; k++) { const h = hist[(best + k + 1200) % 1200]; w += h; m += h * k; }
  const c = best + (w > 0 ? m / w : 0);
  const r = intervalRatio(c, TOLERANCE_CENTS);
  return { ...r, cents: c, error: cents(r.p / r.q) - c, strength: w / total };
}

/** Spectrum and voices of single 8192-point frames. The returned magnitudes are reused by the next call. */
export class SpectrumProbe {
  readonly binHz = ANALYSIS_SR / N;
  readonly mag = new Float64Array(N / 2);
  private readonly hann = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N));
  private readonly re = new Float64Array(N);
  private readonly im = new Float64Array(N);

  /** Measure the frame starting at sample `start` (zero outside the signal). */
  at(pcm: Float32Array, start: number): Voice[] {
    const { re, im, mag, hann } = this;
    for (let i = 0; i < N; i++) { re[i] = (pcm[start + i] ?? 0) * hann[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < N / 2; k++) mag[k] = (Math.hypot(re[k], im[k]) * 4) / N;
    return voicesOf(peaksOf(mag, this.binHz));
  }
  /** The frame centred on time t. */
  around(pcm: Float32Array, t: number): Voice[] { return this.at(pcm, Math.round(t * ANALYSIS_SR) - N / 2); }
}

/** Analyse mono PCM at ANALYSIS_SR. */
export function analyzeHarmony(pcm: Float32Array, windowSec = 2): Harmony {
  const probe = new SpectrumProbe();
  const frames = Math.max(0, Math.floor((pcm.length - N) / HOP) + 1);
  const per = Math.max(1, Math.round((windowSec * ANALYSIS_SR) / HOP));
  const all = new Float64Array(1200);
  const votes: Float64Array[] = [];
  let win = new Float64Array(INTERVAL_CLASSES.length);
  for (let f = 0; f < frames; f++) {
    const vs = probe.at(pcm, f * HOP);
    for (let i = 0; i < vs.length; i++) {
      for (let j = i + 1; j < vs.length; j++) {
        const hi = Math.max(vs[i].hz, vs[j].hz), lo = Math.min(vs[i].hz, vs[j].hz);
        const x = cents(hi / lo) % 1200, w = Math.sqrt(vs[i].salience * vs[j].salience);
        vote(win, x, w);
        all[Math.round(x) % 1200] += w;
      }
    }
    if ((f + 1) % per === 0 || f === frames - 1) { votes.push(win); win = new Float64Array(INTERVAL_CLASSES.length); }
  }
  const interval = modeOf(all);
  let sum = 0;
  for (const v of all) sum += v;
  const sec = (per * HOP) / ANALYSIS_SR;
  return { interval, progression: decodeProgression(votes, sec), votes, windowSec: sec, histogram: sum > 0 ? all.map(v => v / sum) : all };
}
