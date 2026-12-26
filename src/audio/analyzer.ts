import type { Analysis, AudioFeatures, SongStats } from '../core/types.ts';

// ─── Resample via linear interpolation ───────────────────────────────────────
export function resample(samples: Float32Array, fromSr: number, toSr: number): Float64Array {
  if (fromSr === toSr) {
    const out = new Float64Array(samples.length);
    for (let i = 0; i < samples.length; i++) out[i] = samples[i];
    return out;
  }
  const ratio = fromSr / toSr;
  const outLen = Math.floor(samples.length / ratio);
  const out = new Float64Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, samples.length - 1);
    const frac = pos - lo;
    out[i] = samples[lo] * (1 - frac) + samples[hi] * frac;
  }
  return out;
}

// ─── In-place Cooley-Tukey radix-2 DIT FFT ───────────────────────────────────
export function fft(real: Float64Array, imag: Float64Array): void {
  const n = real.length;
  // bit-reversal permutation
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j ^= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
  }
  // FFT butterfly
  for (let len = 2; len <= n; len <<= 1) {
    const halfLen = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1.0;
      let curIm = 0.0;
      for (let k = 0; k < halfLen; k++) {
        const uRe = real[i + k];
        const uIm = imag[i + k];
        const vRe = real[i + k + halfLen] * curRe - imag[i + k + halfLen] * curIm;
        const vIm = real[i + k + halfLen] * curIm + imag[i + k + halfLen] * curRe;
        real[i + k] = uRe + vRe;
        imag[i + k] = uIm + vIm;
        real[i + k + halfLen] = uRe - vRe;
        imag[i + k + halfLen] = uIm - vIm;
        const newCurRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = newCurRe;
      }
    }
  }
}

// ─── Gaussian smoothing ───────────────────────────────────────────────────────
export function gaussianSmooth(arr: Float64Array, sigma: number): Float64Array {
  const radius = Math.ceil(3 * sigma);
  const kernelSize = 2 * radius + 1;
  const kernel = new Float64Array(kernelSize);
  let kernelSum = 0;
  for (let i = 0; i < kernelSize; i++) {
    const x = i - radius;
    kernel[i] = Math.exp(-(x * x) / (2 * sigma * sigma));
    kernelSum += kernel[i];
  }
  for (let i = 0; i < kernelSize; i++) kernel[i] /= kernelSum;

  const out = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    let val = 0;
    for (let k = 0; k < kernelSize; k++) {
      const idx = Math.max(0, Math.min(arr.length - 1, i + k - radius));
      val += arr[idx] * kernel[k];
    }
    out[i] = val;
  }
  return out;
}

// ─── Higuchi fractal dimension ────────────────────────────────────────────────
export interface HiguchiCurve {
  /** log(1/k) and log L(k) for k = 1 … kmax. */
  x: number[];
  y: number[];
  /** Slope: the dimension, clamped to 1..2. */
  dim: number;
  intercept: number;
  r2: number;
}

/**
 * Length of the curve read at stride k, L(k) = mean_m Σ|x(m+ik) − x(m+(i−1)k)|·(N−1) / (⌊(N−m)/k⌋·k²).
 * A fractal curve has L(k) ~ k^−D, so D is the slope of log L against log(1/k).
 */
export function higuchiCurve(signal: ArrayLike<number>, kmax = 20): HiguchiCurve {
  const N = signal.length;
  const x: number[] = [], y: number[] = [];
  for (let k = 1; k <= kmax; k++) {
    let sum = 0;
    for (let m = 1; m <= k; m++) {
      const steps = Math.floor((N - m) / k);
      if (steps <= 0) continue;
      let L = 0;
      for (let i = 1; i <= steps; i++) L += Math.abs(signal[m - 1 + i * k] - signal[m - 1 + (i - 1) * k]);
      sum += (L * (N - 1)) / (steps * k) / k;
    }
    if (sum > 0) { x.push(Math.log(1 / k)); y.push(Math.log(sum / k)); }
  }
  const n = x.length;
  if (n < 2) return { x, y, dim: 1.5, intercept: 0, r2: 0 };
  let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++) { sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]; syy += y[i] * y[i]; }
  const a = n * sxy - sx * sy, d = n * sxx - sx * sx, e = n * syy - sy * sy;
  const slope = a / d;
  return { x, y, dim: Math.max(1, Math.min(2, slope)), intercept: (sy - slope * sx) / n, r2: e > 0 ? (a * a) / (d * e) : 1 };
}

export const higuchiFD = (signal: ArrayLike<number>, kmax = 20): number => higuchiCurve(signal, kmax).dim;

// ─── Track analysis ───────────────────────────────────────────────────────────

/**
 * 5: tempo scored over four beats.
 * 4: robust per-song feature normalisation (silence-gated 5th–95th percentiles, loudness in dB,
 *    log-frequency, magnitude-weighted centroid/bandwidth) and a discriminative energy.
 * 3: Higuchi FD normalisation fix.
 */
export const ANALYSIS_VERSION = 5;
export const ANALYSIS_SR = 22050;
export const FRAME_SIZE = 2048;
export const HOP = 512;
/** Feature frames per second of audio. */
export const FPS = ANALYSIS_SR / HOP;

/** Frames quieter than this (dBFS), or this far below the song's loud reference, are "silence". */
const SILENCE_DB = -60;
const GATE_BELOW_REF_DB = 40;

export interface RawFrames {
  rms: Float64Array;
  centroid: Float64Array;
  bandwidth: Float64Array;
  flux: Float64Array;
}

/** One frame's raw measures (see RawFrames). */
export interface FrameMeasure {
  rms: number;
  centroid: number;
  bandwidth: number;
  flux: number;
}

/**
 * Measures one FRAME_SIZE frame at a time: RMS, magnitude-weighted spectral centroid / bandwidth and
 * log-compressed spectral flux (against the previous frame measured). Shared by the whole-song
 * analysis (spectralFrames) and the live analyser (audio/live.ts), so both measure the same way.
 */
export class SpectralMeter {
  private readonly hann = new Float64Array(FRAME_SIZE);
  private readonly real = new Float64Array(FRAME_SIZE);
  private readonly imag = new Float64Array(FRAME_SIZE);
  private readonly mag = new Float64Array(FRAME_SIZE >> 1);
  private readonly prevMag = new Float64Array(FRAME_SIZE >> 1);
  private readonly binHz: number;
  private readonly k0: number;

  constructor(sr: number = ANALYSIS_SR) {
    for (let i = 0; i < FRAME_SIZE; i++) this.hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (FRAME_SIZE - 1)));
    this.binHz = sr / FRAME_SIZE;
    // skip DC and sub-bass rumble (< ~40 Hz) so the centroid reflects audible timbre
    this.k0 = Math.max(1, Math.round(40 / this.binHz));
  }

  /** Forget the previous frame (the next flux is measured against silence). */
  reset(): void {
    this.prevMag.fill(0);
  }

  /** Measure the frame samples[start, start + FRAME_SIZE) (zero past the end) into `out`. */
  measure(samples: ArrayLike<number>, start: number, out: FrameMeasure): FrameMeasure {
    const { hann, real, imag, mag, prevMag, binHz, k0 } = this;
    const half = FRAME_SIZE >> 1;
    let sumSq = 0;
    for (let i = 0; i < FRAME_SIZE; i++) {
      const s = start + i < samples.length ? samples[start + i] : 0;
      sumSq += s * s;
      real[i] = s * hann[i];
      imag[i] = 0;
    }
    out.rms = Math.sqrt(sumSq / FRAME_SIZE);
    fft(real, imag);

    // magnitude-weighted centroid / bandwidth (power weighting collapses towards the bass line)
    let total = 0, weighted = 0, fl = 0;
    for (let k = 0; k < half; k++) {
      const m = Math.sqrt(real[k] * real[k] + imag[k] * imag[k]);
      mag[k] = m;
      if (k >= k0) {
        total += m;
        weighted += k * binHz * m;
      }
      // log-compressed flux: onsets in quiet passages count too
      const d = Math.log1p(m) - Math.log1p(prevMag[k]);
      if (d > 0) fl += d;
    }
    out.flux = fl;
    out.centroid = 0;
    out.bandwidth = 0;
    if (total > 0) {
      const sc = weighted / total;
      out.centroid = sc;
      let bw = 0;
      for (let k = k0; k < half; k++) bw += Math.abs(k * binHz - sc) * mag[k];
      out.bandwidth = bw / total;
    }
    prevMag.set(mag);
    return out;
  }
}

export function spectralFrames(samples: Float32Array, sr: number, signal?: AbortSignal): RawFrames {
  const numFrames = Math.max(1, Math.floor((samples.length - FRAME_SIZE) / HOP) + 1);
  const rms = new Float64Array(numFrames);
  const centroid = new Float64Array(numFrames);
  const bandwidth = new Float64Array(numFrames);
  const flux = new Float64Array(numFrames);
  const meter = new SpectralMeter(sr);
  const m: FrameMeasure = { rms: 0, centroid: 0, bandwidth: 0, flux: 0 };
  for (let f = 0; f < numFrames; f++) {
    if ((f & 1023) === 0 && signal?.aborted) throw abortError();
    meter.measure(samples, f * HOP, m);
    rms[f] = m.rms;
    centroid[f] = m.centroid;
    bandwidth[f] = m.bandwidth;
    flux[f] = m.flux;
  }
  return { rms, centroid, bandwidth, flux };
}

/** Onset envelope: spectral flux minus its local mean (half-wave rectified). */
function onsetEnvelope(flux: Float64Array): Float64Array {
  const n = flux.length;
  const win = 16;
  const onset = new Float64Array(n);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += flux[i];
    if (i >= win) acc -= flux[i - win];
    const mean = acc / Math.min(i + 1, win);
    onset[i] = Math.max(0, flux[i] - mean);
  }
  return onset;
}

/**
 * Tempo from the autocorrelation r of the onset envelope. A lag is scored with its multiples,
 *
 *     S(L) = ¼ Σ_{m=1..4} r(m·L) ,
 *
 * because a wrong lag such as three eighths can match one gap of a bar pattern as well as the beat
 * does, but only the beat keeps matching at 2, 3 and 4 beats. A log-normal prior around 115 BPM
 * (0.9 octaves wide) then settles octaves.
 */
function estimateBpm(onset: Float64Array): number {
  const n = onset.length;
  if (n < 200) return 0;
  const minLag = Math.floor((60 * FPS) / 190);
  const maxLag = Math.ceil((60 * FPS) / 65);
  const BEATS = 4;
  const r = new Float64Array(Math.min(n - 1, BEATS * (maxLag + 1) + 2));
  for (let lag = minLag - 1; lag < r.length; lag++) {
    let s = 0;
    for (let i = 0; i + lag < n; i++) s += onset[i] * onset[i + lag];
    r[lag] = s / (n - lag);
  }
  const at = (x: number) => {
    const i = Math.floor(x), k = x - i;
    return i + 1 < r.length ? r[i] * (1 - k) + r[i + 1] * k : NaN;
  };
  // quarter-frame steps: a rounded lag would drift off the beat by its fourth multiple
  const STEP = 0.25;
  const score = (lag: number) => {
    let s = 0, c = 0;
    for (let m = 1; m <= BEATS; m++) { const v = at(m * lag); if (Number.isFinite(v)) { s += v; c++; } }
    return c ? s / c : 0;
  };
  let best = minLag, bestScore = -Infinity;
  for (let lag = minLag; lag <= maxLag; lag += STEP) {
    const bpm = (60 * FPS) / lag;
    const w = Math.exp(-0.5 * (Math.log2(bpm / 115) / 0.9) ** 2);
    const v = score(lag) * w;
    if (v > bestScore) { bestScore = v; best = lag; }
  }
  // parabolic refinement
  const a = score(best - STEP), b = score(best), c = score(best + STEP);
  const d = a - 2 * b + c;
  const offset = d < 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / d)) : 0;
  return Math.round((60 * FPS) / (best + offset * STEP));
}

/**
 * Onsets per second: peaks of the onset envelope above an adaptive threshold (local median-ish
 * mean + a fraction of the song's 95th percentile), at least ~100 ms apart.
 */
function onsetRate(onset: Float64Array, gate: Uint8Array, duration: number): number {
  const n = onset.length;
  if (n < 10 || duration <= 0) return 0;
  const p95 = percentile(onset, 0.95, gate);
  if (p95 <= 0) return 0;
  const minGap = Math.round(0.1 * FPS);
  let count = 0, last = -minGap;
  const W = 22;
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += onset[i];
    if (i >= W) acc -= onset[i - W];
    const local = acc / Math.min(i + 1, W);
    const v = onset[i];
    if (!gate[i]) continue;
    if (v > local * 1.5 + 0.3 * p95 && v >= (onset[i - 1] ?? 0) && v >= (onset[i + 1] ?? 0) && i - last >= minGap) {
      count++;
      last = i;
    }
  }
  return count / duration;
}

/** q-quantile (0..1) of the values whose gate flag is set (all values when nothing is gated in). */
function percentile(arr: ArrayLike<number>, q: number, gate?: Uint8Array): number {
  const vals: number[] = [];
  for (let i = 0; i < arr.length; i++) if (!gate || gate[i]) vals.push(arr[i]);
  if (!vals.length) for (let i = 0; i < arr.length; i++) vals.push(arr[i]);
  if (!vals.length) return 0;
  const sorted = Float64Array.from(vals).sort();
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))))];
}

/** The gated lo / hi quantiles that robustNormalize maps to 0 and 1. */
function robustBounds(arr: Float64Array, gate: Uint8Array, lo = 0.05, hi = 0.95): [number, number] {
  return [percentile(arr, lo, gate), percentile(arr, hi, gate)];
}

/** Map into 0..1 between the gated 5th and 95th percentiles (clamped). Robust to silence and spikes. */
function robustNormalize(arr: Float64Array, [a, b]: [number, number]): Float64Array {
  const range = b - a;
  const out = new Float64Array(arr.length);
  if (!(range > 1e-9)) { out.fill(0.5); return out; }
  for (let i = 0; i < arr.length; i++) out[i] = Math.max(0, Math.min(1, (arr[i] - a) / range));
  return out;
}

/** Replace un-gated (silent) frames with the last gated value, so silence does not jerk timbre curves. */
function holdThroughSilence(arr: Float64Array, gate: Uint8Array): Float64Array {
  const out = Float64Array.from(arr);
  let first = -1;
  for (let i = 0; i < out.length; i++) if (gate[i]) { first = i; break; }
  if (first < 0) return out;
  let last = out[first];
  for (let i = 0; i < out.length; i++) {
    if (gate[i]) last = out[i];
    else out[i] = last;
  }
  return out;
}

function mean(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return a.length ? s / a.length : 0;
}

const toF32 = (a: Float64Array) => Float32Array.from(a);
const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);

function abortError(): Error {
  try {
    return new DOMException('Analysis cancelled.', 'AbortError');
  } catch {
    const e = new Error('Analysis cancelled.');
    e.name = 'AbortError';
    return e;
  }
}

/**
 * How analyseFrames mapped raw measures to 0..1 features: the silence threshold (dBFS) and the
 * lo / hi bounds of loudness (smoothed dB), brightness (log2 Hz centroid) and texture (log2 Hz
 * bandwidth). The live analyser maps new frames with the same numbers.
 */
export interface FeatureNorm {
  thr: number;
  amp: [number, number];
  freq: [number, number];
  tex: [number, number];
}

/** Intermediate whole-song measures behind `stats.energy` (exported for calibration / tests). */
export interface EnergyInputs {
  /** Gated mean loudness, dBFS (LUFS-like, unweighted). */
  loudnessDb: number;
  /** Onsets per second. */
  onsetRate: number;
  /** Mean log spectral flux of gated frames (how busy the spectrum is). */
  fluxMean: number;
  /** Loudness range p95 − p10 in dB (low = dense / compressed). */
  rangeDb: number;
  bpm: number;
}

/**
 * Energy 0..1 from loudness, rhythmic density, spectral activity and tempo. Loudness alone
 * saturates for every mastered track (all sit at −14..−8 dBFS), so the busy-ness terms carry
 * most of the discrimination between a lo-fi groove and a four-on-the-floor dance track.
 */
export function energyFrom(x: EnergyInputs): number {
  const loud = clamp01((x.loudnessDb + 24) / 16);          // −24 dBFS → 0, −8 → 1
  const busy = clamp01((x.fluxMean - 40) / 160);            // spectral activity
  const dens = clamp01((x.onsetRate - 1) / 4);              // 1/s → 0, 5/s → 1
  const tempo = clamp01((x.bpm - 60) / 100);
  const dense = clamp01((20 - x.rangeDb) / 14);             // 20 dB range → 0, 6 dB → 1
  const e = 0.25 * loud + 0.35 * busy + 0.1 * dens + 0.2 * tempo + 0.1 * dense;
  // gentle S-curve so the middle of the corpus spreads out
  return clamp01(0.5 + 1.3 * (e - 0.5));
}

/** Decode to mono at ANALYSIS_SR in the browser (OfflineAudioContext resamples while decoding). */
async function decodeMono(data: ArrayBuffer): Promise<Float32Array> {
  const ctx = new OfflineAudioContext(1, 1, ANALYSIS_SR);
  const decoded = await ctx.decodeAudioData(data);
  const len = decoded.length;
  const mono = new Float32Array(len);
  for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
    const d = decoded.getChannelData(ch);
    for (let i = 0; i < len; i++) mono[i] += d[i];
  }
  if (decoded.numberOfChannels > 1) for (let i = 0; i < len; i++) mono[i] /= decoded.numberOfChannels;
  return mono;
}

/** Decode + analyse a whole song. Runs in the browser. Pass a signal to cancel (rejects with AbortError). */
export async function analyzeSong(data: ArrayBuffer, opts: { signal?: AbortSignal } = {}): Promise<Analysis> {
  const { signal } = opts;
  if (signal?.aborted) throw abortError();
  const mono = await decodeMono(data);
  if (signal?.aborted) throw abortError();

  // yield once before the heavy part
  await new Promise(r => setTimeout(r, 0));
  if (signal?.aborted) throw abortError();

  return analyzePcm(mono, ANALYSIS_SR, { signal });
}

/**
 * Analyse decoded mono PCM. Pure and environment-free, so a browser (decodeAudioData) and Node
 * (audio/decode.ts) produce the same features. PCM at another rate is resampled to ANALYSIS_SR first.
 */
export function analyzePcm(mono: Float32Array, sampleRate: number = ANALYSIS_SR, opts: { signal?: AbortSignal } = {}): Analysis {
  if (opts.signal?.aborted) throw abortError();
  const pcm = sampleRate === ANALYSIS_SR ? mono : Float32Array.from(resample(mono, sampleRate, ANALYSIS_SR));
  const raw = spectralFrames(pcm, ANALYSIS_SR, opts.signal);
  return analyseFrames(raw, pcm.length / ANALYSIS_SR).analysis;
}

/** Features + stats from the raw frame measures (pure; split out so it can be calibrated). */
export function analyseFrames(raw: RawFrames, duration: number): { analysis: Analysis; energy: EnergyInputs; norm: FeatureNorm } {
  const n = raw.rms.length;

  // loudness per frame in dB, and the silence gate
  const db = new Float64Array(n);
  for (let i = 0; i < n; i++) db[i] = 20 * Math.log10(raw.rms[i] + 1e-9);
  const ref = percentile(db, 0.95);
  const thr = Math.max(SILENCE_DB, ref - GATE_BELOW_REF_DB);
  const gate = new Uint8Array(n);
  let gated = 0;
  for (let i = 0; i < n; i++) if (db[i] > thr) { gate[i] = 1; gated++; }
  if (gated < Math.min(n, 8)) gate.fill(1);

  // per-frame features, normalised per song between robust percentiles
  const ampDb = gaussianSmooth(db.map(v => Math.max(v, thr - 6)), 2);
  const ampB = robustBounds(ampDb, gate, 0.05, 0.97);
  const amp = robustNormalize(ampDb, ampB);
  const logC = new Float64Array(n);
  const logB = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    logC[i] = Math.log2(Math.max(40, raw.centroid[i]));
    logB[i] = Math.log2(Math.max(40, raw.bandwidth[i]));
  }
  const logCs = gaussianSmooth(holdThroughSilence(logC, gate), 2);
  const logBs = gaussianSmooth(holdThroughSilence(logB, gate), 2);
  const freqB = robustBounds(logCs, gate);
  const texB = robustBounds(logBs, gate);
  const freq = robustNormalize(logCs, freqB);
  const texture = robustNormalize(logBs, texB);
  // silence reads as silence
  for (let i = 0; i < n; i++) if (!gate[i]) amp[i] = Math.min(amp[i], 0.02);
  const fd = higuchiFD(amp);

  // whole-song stats
  let pSum = 0, wSum = 0, wCent = 0, fSum = 0;
  for (let i = 0; i < n; i++) {
    if (!gate[i]) continue;
    const r = raw.rms[i];
    pSum += r * r;
    wSum += r;
    wCent += r * raw.centroid[i];
    fSum += raw.flux[i];
  }
  const loudnessDb = 10 * Math.log10(pSum / Math.max(1, gated) + 1e-12);
  const onset = onsetEnvelope(raw.flux);
  const bpm = estimateBpm(onset);
  const energy: EnergyInputs = {
    loudnessDb,
    onsetRate: onsetRate(onset, gate, duration),
    fluxMean: fSum / Math.max(1, gated),
    rangeDb: percentile(db, 0.95, gate) - percentile(db, 0.1, gate),
    bpm,
  };

  const stats: SongStats = {
    duration,
    bpm,
    energy: energyFrom(energy),
    brightness: wSum > 0 ? wCent / wSum : 0,
    complexity: fd,
    meanAmp: mean(amp),
    meanFreq: mean(freq),
    meanTex: mean(texture),
  };

  const features: AudioFeatures = { amp: toF32(amp), freq: toF32(freq), texture: toF32(texture), fd };
  const norm: FeatureNorm = { thr, amp: ampB, freq: freqB, tex: texB };
  return { analysis: { version: ANALYSIS_VERSION, features, stats }, energy, norm };
}
