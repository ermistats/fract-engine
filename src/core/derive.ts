/** Quantities derived from an Analysis. Pure. */
import { higuchiFD } from '../audio/analyzer.ts';
import type { Analysis } from './types.ts';

const cache = new WeakMap<Analysis, number>();
const KMAX = 20;

/**
 * Higuchi dimension of the loudness curve. A stored value pinned at the 1 / 2 clamp is recomputed
 * from the curve; curves shorter than 4·kmax frames have no usable regression and read as 1.5.
 */
export function complexityOf(analysis: Analysis): number {
  const stored = analysis.stats.complexity;
  if (Number.isFinite(stored) && stored > 1.001 && stored < 1.999) return stored;
  let v = cache.get(analysis);
  if (v === undefined) {
    const amp = analysis.features.amp;
    v = amp.length < 4 * KMAX ? 1.5 : higuchiFD(Float64Array.from(amp), KMAX);
    cache.set(analysis, v);
  }
  return v;
}
