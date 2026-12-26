/**
 * The isomorphism table: each musical quantity is sent to the dynamical quantity of the same kind,
 * and c, a point and a zoom are SOLVED for instead of being styled.
 *
 *   music                                 dynamics of z² + c
 *   ─────────────────────────────────     ─────────────────────────────────────────────────────
 *   dominant interval, a ratio a : b      rotation number (a − b)/a of the α fixed point: a arms
 *   its changes over the track            a path between those bulbs, through their roots
 *   fractal dimension of loudness         Hausdorff dimension of the Julia set
 *   accent pattern of a bar, looped       a periodic itinerary: its point, period and multiplier
 *   contour of the whole track            a full itinerary: one point per track, readable back
 *
 * The first two fix c; the last two then live on that Julia set.
 */
import { analyzePcm, ANALYSIS_SR, FPS, higuchiCurve, HOP, type HiguchiCurve } from './audio/analyzer.ts';
import { analyzeHarmony, type Harmony } from './audio/harmony.ts';
import { INTERVAL_CLASSES } from './audio/progression.ts';
import { mfdfa, type Multifractal } from './audio/multifractal.ts';
import { barPattern, barWord, contourWord, onsetOf, type BarPattern } from './audio/rhythm.ts';
import { complexityOf } from './core/derive.ts';
import type { Analysis } from './core/types.ts';
import { TAU, abs, arg } from './dynamics/complex.ts';
import { lockDimension, scanRay, type DimensionLock, type RayProfile } from './dynamics/dimension.ts';
import { depthProfile, encode, periodicPoint, precisionFor, refinePeriodic, type PeriodicPoint } from './dynamics/itinerary.ts';
import type { FixC } from './dynamics/fixed.ts';
import { encloseDimension, type Enclosure } from './dynamics/pressure.ts';
import { Tour } from './dynamics/tour.ts';
import { juliaSignature, type JuliaSignature } from './render/julia.ts';

/** log₂ of the deepest zoom an address may ask for (the deep engine works in float64 exponents). */
export const MAX_DEPTH_BITS = 920;

export interface Isomorph {
  analysis: Analysis;
  harmony: Harmony;
  /**
   * MF-DFA of the frame RMS over scales of 1 s and up, q = 1…5; null for clips too short to scale.
   * Descriptive only: nothing is solved from it. Music with a steady beat has a preferred scale, so
   * read h together with `fit`.
   */
  multifractal: Multifractal | null;
  /** Rotation number p/q of α. Without a pitched interval it is read off the spectrum's mean instead. */
  rotation: { p: number; q: number; turns: number; fromInterval: boolean };
  /** Every c on that ray with dim J = the track's dimension; `lock` is the one used. */
  locks: DimensionLock[];
  lock: DimensionLock;
  /** dim J at `lock` with bounds; NaN where they could not be had in time. */
  enclosure: Enclosure;
  /** dim J along the whole ray, and the regression behind the target. */
  profile: RayProfile;
  higuchi: HiguchiCurve;
  /** The dimension asked for. */
  target: number;
  bar: BarPattern;
  /** One bar as a binary word, and the repelling cycle it spells. */
  word: number[];
  loop: PeriodicPoint | null;
  /** The loop's point to 256 bits, the centre of its zoom. */
  loopCenter: FixC | null;
  contour: number[];
  /** The contour's point on J, to enough bits to read every symbol back. */
  address: FixC;
  /** log₂ zoom at which symbol k is in view. */
  depth: Float64Array;
}

function frameRms(pcm: Float32Array): Float64Array {
  return Float64Array.from({ length: Math.floor(pcm.length / HOP) }, (_, k) => {
    let s = 0;
    for (let i = k * HOP; i < (k + 1) * HOP; i++) s += pcm[i] * pcm[i];
    return Math.sqrt(s / HOP);
  });
}

export function isomorph(pcm: Float32Array): Isomorph {
  const analysis = analyzePcm(pcm, ANALYSIS_SR);
  const harmony = analyzeHarmony(pcm);
  const iv = harmony.interval;
  // The lower note completes b/a of a turn per cycle of the upper one. −b/a ≡ (a − b)/a (mod 1) is the
  // same rotation seen in a mirror (c → c̄) and lies in the upper half-plane, (0, 1/2).
  // Unpitched sound: 1/q with q = 3..9 from mean brightness.
  const rotation = iv
    ? { p: iv.p - iv.q, q: iv.p, turns: (iv.p - iv.q) / iv.p, fromInterval: true }
    : (q => ({ p: 1, q, turns: 1 / q, fromInterval: false }))(3 + Math.round(6 * analysis.stats.meanFreq));

  const target = complexityOf(analysis);
  const profile = scanRay(rotation.turns);
  const locks = lockDimension(rotation.turns, target, profile);
  // a connected set if there is one: its α point, arms and bays are all in view. Measured before estimated
  const lock = locks.find(l => l.connected && !l.approximate) ?? locks.find(l => !l.approximate) ?? locks.find(l => l.connected) ?? locks[0];
  const c = lock.c;
  const enclosure = encloseDimension(c, { guess: lock.dim, tests: 1500, maxPoints: 25_000, maxWork: 2e7 });
  if (Number.isFinite(enclosure.dim)) lock.dim = enclosure.dim;

  const bar = barPattern(onsetOf(analysis), analysis.stats.bpm);
  const word = barWord(bar);
  const loop = periodicPoint(word, c);

  let contour = contourWord(analysis, bar.slotSec);
  let depth = depthProfile(contour, c);
  // the prefix whose depth fits the engine; the suffix only refines the point beyond it
  let n = contour.length;
  while (n > 0 && depth[n] > MAX_DEPTH_BITS) n--;
  if (n < contour.length) { contour = contour.slice(0, n); depth = depthProfile(contour, c); }
  const address = encode(contour, c, precisionFor(contour, c, 128));

  return {
    analysis, harmony, multifractal: mfdfa(frameRms(pcm), { q: [1, 2, 3, 4, 5], minScale: Math.round(FPS) }),
    rotation, locks, lock, enclosure, profile, higuchi: higuchiCurve(analysis.features.amp), target, bar, word, loop, loopCenter: loop && refinePeriodic(loop, c, 256), contour, address, depth,
  };
}

/** log₂ zoom of the address at time t, eased between symbols. */
export function depthAt(iso: Isomorph, t: number): number {
  const { depth, bar } = iso;
  const x = Math.max(0, Math.min(depth.length - 1, t / bar.slotSec));
  const i = Math.min(depth.length - 1, Math.floor(x)), j = Math.min(depth.length - 1, i + 1);
  const k = x - i;
  return depth[i] + (depth[j] - depth[i]) * k * k * (3 - 2 * k);
}

/**
 * The solved c as a signature for the real-time renderers (Julia and Sculpture read it). With
 * `follow`, Julia moves between the bulbs of the intervals the track dwells on (dynamics/tour.ts)
 * instead of staying at the one of the whole track.
 */
export function isomorphSignature(iso: Isomorph, { follow = false } = {}): JuliaSignature {
  return { ...juliaSignature(iso.analysis), theta: TAU * iso.rotation.turns, r: iso.lock.r, param: 'multiplier', tour: follow ? tourOf(iso) : null };
}

/** The path of c through the track's progression; null when no interval was heard. */
export function tourOf(iso: Isomorph): Tour | null {
  const { progression } = iso.harmony;
  return progression.length ? new Tour(progression.map(s => ({ start: s.start, end: s.end, p: INTERVAL_CLASSES[s.cls].p, q: INTERVAL_CLASSES[s.cls].q })), iso.target) : null;
}

/**
 * The endless zoom of a looped bar. Near a repelling point z* of period p, J is asymptotically
 * invariant under δ → Λδ with Λ = (f^p)'(z*) (Koenigs), so a zoom by |Λ| turned back by arg Λ ends on
 * the picture it began with. One such zoom per reading of the word therefore never ends, and costs
 * no precision: the camera only ever travels between two fixed depths.
 */
export function loopCamera(loop: PeriodicPoint, wordLength: number, bars: number, scale0: number): { scale: number; rot: number } {
  const readings = loop.period / wordLength;
  const phase = ((bars / readings) % 1 + 1) % 1;
  const m = abs(loop.multiplier);
  return { scale: scale0 * m ** -phase, rot: -arg(loop.multiplier) * phase };
}
