/**
 * Rhythm as symbols: the accent pattern of a bar, and the up / down contour of a whole track.
 */
import { FPS } from './analyzer.ts';
import type { Analysis } from '../core/types.ts';
import { profileOf } from '../render/frameState.ts';

/** Eighth notes per bar of 4/4. */
export const SLOTS = 8;
const CHUNK_BARS = 4;

/** Mean of a feature curve over one slot starting at `t0` seconds. */
export function slotMean(curve: Float32Array, t0: number, slotSec: number): number {
  const a = Math.max(0, Math.floor(t0 * FPS));
  const b = Math.min(curve.length, Math.max(a + 1, Math.floor((t0 + slotSec) * FPS)));
  if (a >= curve.length) return 0;
  let s = 0;
  for (let i = a; i < b; i++) s += curve[i];
  return s / (b - a);
}

export function contrastOf(m: ArrayLike<number>): { lo: number; hi: number; c: number } {
  let lo = Infinity, hi = -Infinity;
  for (let j = 0; j < m.length; j++) { lo = Math.min(lo, m[j]); hi = Math.max(hi, m[j]); }
  return { lo, hi, c: hi > 1e-6 ? (hi - lo) / hi : 0 };
}

/** The cyclic shift s maximising Σ ref[j]·(m[(j + s) mod 8] − mean m). */
export function bestShift(ref: ArrayLike<number>, m: ArrayLike<number>): number {
  let mean = 0;
  for (let j = 0; j < SLOTS; j++) mean += m[j];
  mean /= SLOTS;
  let best = 0, bestScore = -Infinity;
  for (let s = 0; s < SLOTS; s++) {
    let score = 0;
    for (let j = 0; j < SLOTS; j++) score += ref[j] * (m[(j + s) % SLOTS] - mean);
    if (score > bestScore + 1e-9) { bestScore = score; best = s; }
  }
  return best;
}

/** Fold the onset curve into the 8 slots of the bar starting at `t0` (averaged over `bars` bars). */
function foldBars(onset: Float32Array, t0: number, bars: number, slotSec: number, out: Float32Array): void {
  out.fill(0);
  for (let k = 0; k < bars * SLOTS; k++) out[k % SLOTS] += slotMean(onset, t0 + k * slotSec, slotSec);
  for (let j = 0; j < SLOTS; j++) out[j] /= bars;
}

export interface BarPattern {
  /** One eighth note, seconds. */
  slotSec: number;
  /** Mean accent per slot, min–max normalised to 0..1; null when the accents are too even to read. */
  weights: Float32Array | null;
  /** (max − min) / max of the folded accents. */
  contrast: number;
}

/** Bpm the analyser can be trusted with, else 120. */
export const usableBpm = (bpm: number): number => (Number.isFinite(bpm) && bpm >= 40 && bpm <= 260 ? bpm : 120);

/**
 * Fold an onset curve onto one bar of eighth notes. The track is taken in 4-bar chunks; each picks
 * the sub-slot grid offset with the most contrast and is rotated onto the running sum, so tempo
 * drift and the unknown downbeat do not smear the pattern.
 */
export function barPattern(onset: Float32Array, bpm: number): BarPattern {
  const slotSec = 30 / usableBpm(bpm);
  const dur = onset.length / FPS;
  const chunkSec = CHUNK_BARS * SLOTS * slotSec;

  // 4-bar chunks: best sub-slot grid offset per chunk, rotated onto the running sum
  const raw = new Float32Array(SLOTS);
  const ref = new Float32Array(SLOTS);
  const m = new Float32Array(SLOTS);
  const best = new Float32Array(SLOTS);
  let chunks = 0;
  for (let t0 = 0; t0 + chunkSec <= dur + 1e-6; t0 += chunkSec) {
    let bestC = -1;
    for (let q = 0; q < 4; q++) {
      foldBars(onset, t0 + (q * slotSec) / 4, CHUNK_BARS, slotSec, m);
      const c = contrastOf(m);
      if (c.hi < 0.02) continue; // a silent stretch
      if (c.c > bestC) { bestC = c.c; best.set(m); }
    }
    if (bestC < 0) continue;
    const s = chunks === 0 ? 0 : bestShift(ref, best);
    let mean = 0;
    for (let j = 0; j < SLOTS; j++) mean += best[j];
    mean /= SLOTS;
    for (let j = 0; j < SLOTS; j++) {
      const v = best[(j + s) % SLOTS];
      raw[j] += v;
      ref[j] += v - mean;
    }
    chunks++;
  }
  // too short for a chunk: fold whatever there is
  if (chunks === 0 && dur > 4 * slotSec) {
    const bars = Math.max(1, Math.floor(dur / (SLOTS * slotSec)));
    foldBars(onset, 0, bars, slotSec, raw);
    chunks = 1;
  }

  const c = contrastOf(raw);
  const contrast = chunks ? c.c : 0;
  if (contrast < 0.2) return { slotSec, weights: null, contrast };
  return { slotSec, weights: raw.map(v => (v - c.lo) / (c.hi - c.lo)), contrast };
}

/**
 * The bar as a binary word: 1 where a slot's accent is above the bar's mean. Rotated to its
 * lexicographically largest reading, because the downbeat is not known. Even bars read as 1010….
 */
export function barWord(p: BarPattern): number[] {
  if (!p.weights) return [1, 0, 1, 0, 1, 0, 1, 0];
  const mean = p.weights.reduce((a, b) => a + b, 0) / SLOTS;
  const w = Array.from(p.weights, v => (v > mean ? 1 : 0));
  let best = w;
  for (let s = 1; s < SLOTS; s++) {
    const r = [...w.slice(s), ...w.slice(0, s)];
    if (r.join('') > best.join('')) best = r;
  }
  return best;
}

/**
 * The track's contour, one bit per eighth note: 1 when the slot is brighter than the one before it
 * (a Parsons code of the spectral centroid instead of the melody, so it works on any sound).
 */
export function contourWord(analysis: Analysis, slotSec: number, maxBits = Infinity): number[] {
  const f = analysis.features.freq;
  const n = Math.min(maxBits, Math.floor(f.length / FPS / slotSec) - 1);
  const out: number[] = [];
  let prev = slotMean(f, 0, slotSec);
  for (let k = 1; k <= n; k++) {
    const v = slotMean(f, k * slotSec, slotSec);
    out.push(v > prev ? 1 : 0);
    prev = v;
  }
  return out;
}

export const onsetOf = (analysis: Analysis): Float32Array => profileOf(analysis).onset;
