/**
 * Deterministic test signals, so every claim can be checked without shipping anyone's music.
 *
 *   dyad(ratio)   two sustained notes a given frequency ratio apart
 *   groove(...)   kick, hat, bass and a two-note chord on an 8-step bar
 *   noise(seed)   white noise;  cascade(p)  binomial multiplicative cascade
 */
import { ANALYSIS_SR } from './analyzer.ts';

/** xorshift32 in [0, 1). */
export function rng(seed: number): () => number {
  let s = seed | 0 || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return (s >>> 0) / 4294967296; };
}

/** A plucked-ish tone: 8 partials falling as 1/h^1.2. */
function addNote(out: Float32Array, t0: number, dur: number, hz: number, gain: number, decay: number): void {
  const a = Math.floor(t0 * ANALYSIS_SR), b = Math.min(out.length, Math.floor((t0 + dur) * ANALYSIS_SR));
  for (let h = 1; h <= 8 && h * hz < ANALYSIS_SR * 0.45; h++) {
    const g = gain / h ** 1.2, w = (2 * Math.PI * h * hz) / ANALYSIS_SR;
    for (let i = a; i < b; i++) {
      const t = (i - a) / ANALYSIS_SR;
      const env = Math.min(1, t / 0.01) * Math.exp(-t * decay * (0.6 + 0.4 * h)) * Math.min(1, (b - i) / 200);
      out[i] += g * env * Math.sin(w * (i - a));
    }
  }
}

export function dyad(ratio: number, seconds = 8, hz = 220): Float32Array {
  const out = new Float32Array(Math.round(seconds * ANALYSIS_SR));
  addNote(out, 0, seconds, hz, 0.25, 0.02);
  addNote(out, 0, seconds, hz * ratio, 0.22, 0.02);
  return out;
}

export interface GrooveOptions {
  bpm?: number;
  bars?: number;
  /** Eighth-note accents. */
  pattern?: string;
  /** Interval of the chord over the root. */
  ratio?: number;
  seed?: number;
}

export function groove({ bpm = 118, bars = 24, pattern = '10010110', ratio = 3 / 2, seed = 7 }: GrooveOptions = {}): Float32Array {
  const step = 30 / bpm;
  const out = new Float32Array(Math.round((bars * 8 * step + 0.5) * ANALYSIS_SR));
  const r = rng(seed);
  const roots = [110, 110, 130.81, 98];
  for (let bar = 0; bar < bars; bar++) {
    const root = roots[bar % 4];
    // form: quiet opening, full middle, breakdown, full ending
    const x = bar / bars;
    const level = x < 0.17 ? 0.25 : x < 0.55 ? 1 : x < 0.7 ? 0.35 : 1;
    addNote(out, bar * 8 * step, 8 * step, root * 2, 0.09 * level, 0.5);
    addNote(out, bar * 8 * step, 8 * step, root * 2 * ratio, 0.08 * level, 0.5);
    for (let k = 0; k < 8; k++) {
      const t = (bar * 8 + k) * step, a = Math.floor(t * ANALYSIS_SR);
      if (pattern[k % pattern.length] === '1') {
        for (let i = 0; i < 0.22 * ANALYSIS_SR && a + i < out.length; i++) { // kick: falling sine
          const u = i / ANALYSIS_SR;
          out[a + i] += 0.5 * level * Math.exp(-u * 18) * Math.sin(2 * Math.PI * (48 * u + 3.4 * (1 - Math.exp(-u * 32))));
        }
        addNote(out, t, step * 0.9, root, 0.16 * level, 5);
      }
      let prev = 0;
      for (let i = 0; i < 0.05 * ANALYSIS_SR && a + i < out.length; i++) { // hat: high-passed noise
        const n = 2 * r() - 1;
        out[a + i] += 0.07 * level * (k % 2 ? 1 : 0.5) * Math.exp((-i / ANALYSIS_SR) * 90) * (n - prev);
        prev = n;
      }
    }
  }
  return out;
}

export function noise(n: number, seed = 1): Float64Array {
  const r = rng(seed);
  return Float64Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()));
}

/**
 * Binomial cascade on 2^levels cells: each half gets a share p or 1 − p of its parent. Its exponents
 * are known in closed form, h(q) = 1/q − log₂(p^q + (1−p)^q)/q, which makes it the standard test for
 * multifractal estimators.
 */
export function cascade(p: number, levels: number): Float64Array {
  return Float64Array.from({ length: 2 ** levels }, (_, k) => {
    let ones = 0;
    for (let b = k; b; b &= b - 1) ones++;
    return p ** (levels - ones) * (1 - p) ** ones;
  });
}
export const cascadeHurst = (p: number, q: number): number => 1 / q - Math.log2(p ** q + (1 - p) ** q) / q;
