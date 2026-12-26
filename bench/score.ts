/** Scores against annotations. No I/O here, so the tests can check it. */

export interface Note { onset_s: number; offset_s: number; midi: number }

/** MIREX tempo rules: within 4 % of the truth, or of its double, triple, half or third. */
export function tempoScore(estimate: number, truth: number): { exact: boolean; octave: boolean } {
  const near = (k: number) => Math.abs(estimate - truth * k) <= 0.04 * truth * k;
  return { exact: near(1), octave: [1, 2, 3, 1 / 2, 1 / 3].some(near) };
}

/** MIDI pitches sounding at time t. */
export const sounding = (notes: readonly Note[], t: number): number[] => notes.filter(n => n.onset_s <= t && t < n.offset_s).map(n => n.midi);

/** Voices that are annotated notes, one to one, within half a semitone. */
export function matched(voices: readonly number[], truth: readonly number[]): number {
  const left = [...truth];
  let n = 0;
  for (const v of voices) {
    let best = -1;
    left.forEach((t, i) => { if (Math.abs(t - v) <= 0.5 && (best < 0 || Math.abs(t - v) < Math.abs(left[best] - v))) best = i; });
    if (best >= 0) { left.splice(best, 1); n++; }
  }
  return n;
}

/** Semitone classes 1…11 between every pair of pitches, octaves folded; index 0 is a semitone. */
export function intervals(pitches: readonly number[], into = new Float64Array(11), weight = 1): Float64Array {
  for (let i = 0; i < pitches.length; i++) {
    for (let j = i + 1; j < pitches.length; j++) {
      const k = Math.round(Math.abs(pitches[i] - pitches[j])) % 12;
      if (k) into[k - 1] += weight;
    }
  }
  return into;
}

export const top = (v: ArrayLike<number>): number => { let b = 0; for (let i = 1; i < v.length; i++) if (v[i] > v[b]) b = i; return b; };

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] ** 2; bb += b[i] ** 2; }
  return aa && bb ? ab / Math.sqrt(aa * bb) : 0;
}
