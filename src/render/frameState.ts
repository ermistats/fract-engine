/**
 * Per-view smoothed audio state. Eases amp / freq / tex towards the current frame's targets and
 * keeps a decaying beat pulse, all with real dt so the look does not depend on frame rate.
 *
 *   const fs = new FrameState(analysis);
 *   fs.update(dt, t);       // t = playback seconds, or null for the "portrait" (song means)
 *   fs.amp, fs.freq, fs.tex, fs.pulse, fs.phase, fs.settled
 */
import { FPS } from '../audio/analyzer.ts';
import type { Analysis } from '../core/types.ts';
import type { LiveFeed } from '../audio/live.ts';
import { prefersReducedMotion, REDUCED_PULSE } from '../core/motion.ts';

export interface SongProfile {
  meanAmp: number;
  meanFreq: number;
  meanTex: number;
  /** Normalised onset strength per frame (0..1), from positive loudness jumps. */
  onset: Float32Array;
  frames: number;
  /**
   * Per-song dynamic range of each feature: half the 10th–90th percentile spread (≥ 0.04).
   * Live modulation is expressed in these units, so quiet and loud, flat and dynamic songs
   * all move their fractal visibly: z = (value − mean) / spread.
   */
  ampSpread: number;
  freqSpread: number;
  texSpread: number;
}

const profiles = new WeakMap<Analysis, SongProfile>();

/** Cached per-analysis data shared by every view of the song. */
export function profileOf(analysis: Analysis): SongProfile {
  let p = profiles.get(analysis);
  if (p) return p;
  const { amp, freq, texture } = analysis.features;
  const n = amp.length;
  const raw = new Float32Array(n);
  const LAG = 3; // ~70 ms
  for (let i = LAG; i < n; i++) raw[i] = Math.max(0, amp[i] - amp[i - LAG]);
  // normalise by the 96th percentile so every song gets a comparable pulse
  const sorted = Float32Array.from(raw).sort();
  const ref = sorted[Math.floor(n * 0.96)] || 1e-3;
  const onset = new Float32Array(n);
  for (let i = 0; i < n; i++) onset[i] = Math.min(1, raw[i] / Math.max(ref, 1e-3));
  p = {
    meanAmp: mean(amp),
    meanFreq: mean(freq),
    meanTex: mean(texture),
    onset,
    frames: n,
    ampSpread: spreadOf(amp),
    freqSpread: spreadOf(freq),
    texSpread: spreadOf(texture),
  };
  profiles.set(analysis, p);
  return p;
}

/** Half the 10th–90th percentile range, floored so a flat curve never divides by ~0. */
function spreadOf(a: Float32Array): number {
  if (a.length < 10) return 0.25;
  const sorted = Float32Array.from(a).sort();
  const lo = sorted[Math.floor(a.length * 0.1)];
  const hi = sorted[Math.floor(a.length * 0.9)];
  return Math.max(0.04, (hi - lo) / 2);
}

function mean(a: Float32Array) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return a.length ? s / a.length : 0;
}

/** Linear interpolation of a feature curve at a fractional frame. */
function sample(arr: Float32Array, f: number): number {
  const n = arr.length;
  if (!n) return 0;
  if (f <= 0) return arr[0];
  if (f >= n - 1) return arr[n - 1];
  const i = Math.floor(f);
  const k = f - i;
  return arr[i] * (1 - k) + arr[i + 1] * k;
}

// Easing rates (1/s). Higher = snappier.
const K_AMP = 9;
const K_FREQ = 4;
const K_TEX = 3;
const PULSE_DECAY = 4.2;

export class FrameState {
  /** The song (for live sound: the latest snapshot, swapped by LiveFrameState.sync). */
  analysis: Analysis;
  profile: SongProfile;
  /** Live sound feed (LiveFrameState only): styles that draw history (the Walk) read it. */
  live: LiveFeed | null = null;
  amp: number;
  freq: number;
  tex: number;
  /** Beat pulse 0..1, jumps on loudness onsets and decays. */
  pulse = 0;
  /** Monotonic "music clock" in seconds that only advances while playing (sway, drift). */
  phase = 0;
  /** Current time used (seconds) or null for the portrait. */
  time: number | null = null;
  /** Fraction of the song elapsed (0..1); 1 for the portrait. */
  progress = 1;
  /** True when every value has reached its target. */
  settled = false;
  protected lastFrame = -1;

  constructor(analysis: Analysis) {
    this.analysis = analysis;
    this.profile = profileOf(analysis);
    this.amp = this.profile.meanAmp;
    this.freq = this.profile.meanFreq;
    this.tex = this.profile.meanTex;
  }

  /** Jump straight to the targets for `t` (no easing). Used for thumbnails, snapshots and first paint. */
  snap(t: number | null): void {
    const tg = this.targets(t);
    this.amp = tg.amp;
    this.freq = tg.freq;
    this.tex = tg.tex;
    this.pulse = 0;
    this.time = t;
    this.progress = this.progressAt(t);
    this.lastFrame = t == null ? -1 : Math.floor(t * FPS);
    this.settled = true;
  }

  /**
   * Advance by `dt` seconds towards time `t` (null → portrait). `playing` advances the music clock.
   * Returns true while anything is still moving (caller should keep drawing).
   */
  update(dt: number, t: number | null, playing: boolean): boolean {
    dt = Math.min(Math.max(dt, 0), 0.1);
    const tg = this.targets(t);
    const ea = 1 - Math.exp(-K_AMP * dt);
    const ef = 1 - Math.exp(-K_FREQ * dt);
    const et = 1 - Math.exp(-K_TEX * dt);
    this.amp += (tg.amp - this.amp) * ea;
    this.freq += (tg.freq - this.freq) * ef;
    this.tex += (tg.tex - this.tex) * et;

    // beat pulse: take the strongest onset among frames crossed since the last update
    this.pulse *= Math.exp(-PULSE_DECAY * dt);
    if (t != null && playing) {
      const fr = Math.floor(t * FPS);
      const from = this.lastFrame >= 0 && fr >= this.lastFrame && fr - this.lastFrame < 12 ? this.lastFrame + 1 : fr;
      let o = 0;
      const on = this.profile.onset;
      for (let i = Math.max(0, from); i <= fr && i < on.length; i++) o = Math.max(o, on[i]);
      // reduced motion: a gentle beat cue only, and no sway / drift
      const reduced = prefersReducedMotion();
      const hit = Math.max(0, (o - 0.35) / 0.65) * (reduced ? REDUCED_PULSE : 1);
      if (hit > this.pulse) this.pulse = hit;
      this.lastFrame = fr;
      if (!reduced) this.phase += dt;
    } else {
      this.lastFrame = t == null ? -1 : Math.floor(t * FPS);
    }
    this.time = t;
    this.progress = this.progressAt(t);

    const eps = 1e-4;
    this.settled =
      Math.abs(tg.amp - this.amp) < eps &&
      Math.abs(tg.freq - this.freq) < eps &&
      Math.abs(tg.tex - this.tex) < eps &&
      this.pulse < 1e-3;
    if (this.settled) {
      this.amp = tg.amp;
      this.freq = tg.freq;
      this.tex = tg.tex;
      this.pulse = 0;
    }
    return !this.settled || playing;
  }

  private targets(t: number | null) {
    if (t == null) return { amp: this.profile.meanAmp, freq: this.profile.meanFreq, tex: this.profile.meanTex };
    const f = t * FPS;
    const { amp, freq, texture } = this.analysis.features;
    return { amp: sample(amp, f), freq: sample(freq, f), tex: sample(texture, f) };
  }

  private progressAt(t: number | null) {
    if (t == null) return 1;
    const d = this.analysis.stats.duration || this.profile.frames / FPS;
    return d > 0 ? Math.max(0, Math.min(1, t / d)) : 0;
  }
}

/**
 * FrameState for live sound (src/audio/live.ts). The renderers see an ordinary playing song:
 *   analysis / profile  the latest snapshot (the last 60 s of sound); call sync() before drawing
 *   amp / freq / tex    ease towards the newest live frame (same rates as a song)
 *   pulse               from the live onsets crossed since the last update
 *   phase               advances while sound comes in (stops in silence and under reduced motion)
 *   time                the snapshot's end (its "now"); progress 1
 * so a style indexing its analysis by time reads the most recent sound.
 */
export class LiveFrameState extends FrameState {
  readonly feed: LiveFeed;
  private session: number;

  /** `fallback`: drawn until the feed has a snapshot (e.g. the last session's, while restarting). */
  constructor(feed: LiveFeed, fallback: Analysis) {
    super(feed.snapshot ?? fallback);
    this.feed = feed;
    this.live = feed;
    this.session = feed.session;
    this.snap(null);
  }

  /** Adopt the feed's newest snapshot. Returns true when it changed (the renderer needs setSong). */
  sync(): boolean {
    const snap = this.feed.snapshot;
    if (this.feed.session !== this.session) {
      this.session = this.feed.session;
      this.lastFrame = -1;
    }
    if (!snap || snap === this.analysis) return false;
    this.analysis = snap;
    this.profile = profileOf(snap);
    this.time = snap.stats.duration;
    return true;
  }

  snap(_t: number | null): void {
    const tg = this.liveTargets();
    this.amp = tg.amp;
    this.freq = tg.freq;
    this.tex = tg.tex;
    this.pulse = 0;
    this.time = this.analysis.stats.duration;
    this.progress = 1;
    this.lastFrame = this.feed.frames - 1;
    this.settled = true;
  }

  update(dt: number, _t: number | null, _playing: boolean): boolean {
    dt = Math.min(Math.max(dt, 0), 0.1);
    const playing = this.feed.sounding;
    const tg = this.liveTargets();
    this.amp += (tg.amp - this.amp) * (1 - Math.exp(-K_AMP * dt));
    this.freq += (tg.freq - this.freq) * (1 - Math.exp(-K_FREQ * dt));
    this.tex += (tg.tex - this.tex) * (1 - Math.exp(-K_TEX * dt));

    this.pulse *= Math.exp(-PULSE_DECAY * dt);
    const last = this.feed.frames - 1;
    const ring = this.feed.onset.length;
    if (last > this.lastFrame) {
      const from = Math.max(this.lastFrame + 1, last - 12, last - ring + 1, 0);
      let o = 0;
      for (let i = from; i <= last; i++) o = Math.max(o, this.feed.onset[i % ring]);
      const reduced = prefersReducedMotion();
      const hit = Math.max(0, (o - 0.35) / 0.65) * (reduced ? REDUCED_PULSE : 1);
      if (hit > this.pulse) this.pulse = hit;
      this.lastFrame = last;
    }
    if (playing && !prefersReducedMotion()) this.phase += dt;
    this.time = this.analysis.stats.duration;
    this.progress = 1;

    const eps = 1e-4;
    this.settled =
      Math.abs(tg.amp - this.amp) < eps &&
      Math.abs(tg.freq - this.freq) < eps &&
      Math.abs(tg.tex - this.tex) < eps &&
      this.pulse < 1e-3;
    if (this.settled) {
      this.amp = tg.amp;
      this.freq = tg.freq;
      this.tex = tg.tex;
      this.pulse = 0;
    }
    return !this.settled || playing;
  }

  /** The newest live frame's values (the snapshot's means before any frame arrives). */
  private liveTargets() {
    const f = this.feed.frames;
    if (!f) return { amp: this.profile.meanAmp, freq: this.profile.meanFreq, tex: this.profile.meanTex };
    const i = (f - 1) % this.feed.amp.length;
    return { amp: this.feed.amp[i], freq: this.feed.freq[i], tex: this.feed.tex[i] };
  }
}
