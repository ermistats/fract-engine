/**
 * Live sound: draw whatever is playing on the listener's computer.
 *
 *   await live.start('display');   // a browser tab shared with its sound (Chrome, Edge)
 *   await live.start('mic');       // the microphone (every browser; hears the speakers)
 *   live.stop();
 *   live.subscribe(() => …);       // status, sound on / off, new snapshot
 *
 * Nothing is recorded, stored or uploaded: the sound is measured in this tab, ~43 times a second,
 * and only the numbers reach the fractals. Nothing is played back either (no echo).
 *
 * Pipeline
 *   MediaStream → AudioWorklet (mono mix, band-limited resample to ANALYSIS_SR, 512-sample hops) →
 *   main thread:
 *   SpectralMeter on a sliding 2048-sample frame, the same measures as a whole track
 *   (src/audio/analyzer.ts).
 *
 * Two outputs, so every style works unchanged (see LiveFrameState in render/frameState.ts):
 *   - per frame (low latency): loudness / brightness / texture in 0..1 and a beat onset, mapped with
 *     the bounds of the latest snapshot (causal smoothing instead of the song's symmetric one);
 *   - a snapshot every 0.5 s: an ordinary Analysis of the last 60 s of sound (silence skipped, so
 *     pausing the music freezes the picture), whose whole-song stats (tempo, energy, complexity,
 *     brightness) are eased across snapshots so the shape glides instead of jumping.
 */
import {
  analyseFrames, ANALYSIS_SR, FPS, FRAME_SIZE, HOP, SpectralMeter,
  type FeatureNorm, type FrameMeasure,
} from './analyzer.ts';
import type { Analysis, SongStats } from '../core/types.ts';

export type LiveKind = 'display' | 'mic' | 'element';
export type LiveStatus = 'idle' | 'starting' | 'listening' | 'error';

/** The window each snapshot describes (seconds of sound, silence skipped). */
export const LIVE_WINDOW_SEC = 60;
/** Sound needed before the first snapshot (seconds). */
export const LIVE_WARMUP_SEC = 3;
const SNAPSHOT_MS = 500;
/** Live per-frame values kept (frames, ≈ 95 s). */
export const LIVE_RING = 4096;
/** "Sounding" stays true this long after the last frame above the silence threshold. */
const SOUND_HOLD_MS = 600;
const SILENCE_DB = -60;

/** What went wrong when start() rejects (error.name). */
export type LiveErrorCode = 'unsupported' | 'denied' | 'no-audio' | 'failed';

export class LiveError extends Error {
  readonly code: LiveErrorCode;
  constructor(code: LiveErrorCode, message: string) {
    super(message);
    this.code = code;
    this.name = 'LiveError';
  }
}

/** Read-only view of the live per-frame values (what LiveFrameState and the Walk read). */
export interface LiveFeed {
  /** Frames measured so far (silent ones included). Frame i lives at index i % LIVE_RING. */
  readonly frames: number;
  readonly amp: Float32Array;
  readonly freq: Float32Array;
  readonly tex: Float32Array;
  /** Beat onset 0..1 (positive loudness jumps, like profileOf's onset curve). */
  readonly onset: Float32Array;
  /** Whether frame i (mod LIVE_RING) was above the silence threshold. */
  readonly sound: Uint8Array;
  /** Seconds of sound heard this session (silence skipped): a music clock for live styles. */
  readonly heardSec: number;
  /** Sound is coming in right now. */
  readonly sounding: boolean;
  /** The latest snapshot (null until LIVE_WARMUP_SEC of sound). */
  readonly snapshot: Analysis | null;
  /** Increments on every start(), so consumers can reset their own state. */
  readonly session: number;
}

/**
 * The capture worklet: mono mix, then a band-limited resample to the analysis rate (a windowed-sinc
 * low-pass at 10 kHz, 96 taps, Blackman window, read from a 256-phase table), posted in HOP-sample
 * chunks. The low-pass matters: treble above the 11.025 kHz Nyquist of ANALYSIS_SR would otherwise
 * fold back and read as extra brightness (whole tracks are decoded through the browser's own resampler).
 */
const WORKLET = `
const N = 96, HALF = N / 2, PH = 256;
class LiveTap extends AudioWorkletProcessor {
  constructor(opts) {
    super();
    const target = opts.processorOptions.targetRate;
    this.step = sampleRate / target;
    const fc = Math.min(10000, 0.46 * target, 0.46 * sampleRate) / sampleRate;
    const t = new Float32Array((PH + 1) * N);
    for (let q = 0; q <= PH; q++) {
      const f = q / PH;
      let sum = 0;
      for (let k = 0; k < N; k++) {
        const x = k - HALF + 1 - f;
        const s = x === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * x) / (Math.PI * x);
        const u = (x + HALF) / N;
        const w = u <= 0 || u >= 1 ? 0 : 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
        t[q * N + k] = s * w;
        sum += s * w;
      }
      for (let k = 0; k < N; k++) t[q * N + k] /= sum;
    }
    this.table = t;
    this.x = new Float32Array(N + 128);
    this.pos = HALF;
    this.buf = new Float32Array(${HOP});
    this.n = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length) return true;
    const chs = input.length, len = input[0].length;
    if (this.x.length !== N + len) {
      const nx = new Float32Array(N + len);
      nx.set(this.x.subarray(0, N), 0);
      this.x = nx;
    }
    const x = this.x, t = this.table;
    for (let k = 0; k < len; k++) {
      let s = 0;
      for (let c = 0; c < chs; c++) s += input[c][k];
      x[N + k] = s / chs;
    }
    let p = this.pos;
    while (Math.floor(p) + HALF < x.length) {
      const i = Math.floor(p), f = (p - i) * PH, q = Math.floor(f), qf = f - q;
      const r0 = q * N, r1 = r0 + N, j0 = i - HALF + 1;
      let y = 0;
      for (let k = 0; k < N; k++) {
        const h = t[r0 + k] + (t[r1 + k] - t[r0 + k]) * qf;
        y += x[j0 + k] * h;
      }
      this.buf[this.n++] = y;
      if (this.n === this.buf.length) {
        this.port.postMessage(this.buf, [this.buf.buffer]);
        this.buf = new Float32Array(${HOP});
        this.n = 0;
      }
      p += this.step;
    }
    this.pos = p - len;
    x.copyWithin(0, len);
    return true;
  }
}
registerProcessor('live-tap', LiveTap);
`;

type Listener = () => void;

interface Smoothed {
  bpm: number;
  energy: number;
  brightness: number;
  complexity: number;
}

class LiveEngine implements LiveFeed {
  status: LiveStatus = 'idle';
  kind: LiveKind | null = null;
  /** What is being listened to, e.g. "Tab: YouTube" or "MacBook Pro Microphone". */
  label = '';
  error: LiveError | null = null;
  /** Why the last session ended on its own (e.g. sharing was stopped from the browser bar). */
  endedReason: string | null = null;

  frames = 0;
  readonly amp = new Float32Array(LIVE_RING);
  readonly freq = new Float32Array(LIVE_RING);
  readonly tex = new Float32Array(LIVE_RING);
  readonly onset = new Float32Array(LIVE_RING);
  readonly sound = new Uint8Array(LIVE_RING);
  snapshot: Analysis | null = null;
  session = 0;
  /** Seconds of sound heard this session (silence skipped). */
  heardSec = 0;

  private listeners = new Set<Listener>();
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private nodes: AudioNode[] = [];
  private snapTimer = 0;
  private startToken = 0;

  // frame measurement
  private meter = new SpectralMeter(ANALYSIS_SR);
  private frameBuf = new Float32Array(FRAME_SIZE);
  private m: FrameMeasure = { rms: 0, centroid: 0, bandwidth: 0, flux: 0 };

  // raw window of sounding frames (ring, oldest overwritten)
  private readonly W = Math.round(LIVE_WINDOW_SEC * FPS);
  private rawRms = new Float64Array(this.W);
  private rawC = new Float64Array(this.W);
  private rawB = new Float64Array(this.W);
  private rawF = new Float64Array(this.W);
  private rawN = 0; // sounding frames appended in total
  private rawAtSnap = -1;

  // causal per-frame mapping
  private norm: FeatureNorm | null = null;
  private onsetRef = 0.05;
  private emaDb = -60;
  private emaC = Math.log2(1500);
  private emaB = Math.log2(1500);
  private lastSoundAt = 0;
  /** Consecutive frames above SILENCE_DB but under the window's threshold (see onHop). */
  private quietRun = 0;
  /** `sounding` as last announced to subscribers. */
  private reported = false;

  // eased whole-song stats
  private smooth: Smoothed | null = null;
  private snaps = 0;

  get sounding(): boolean {
    return this.status === 'listening' && performance.now() - this.lastSoundAt < SOUND_HOLD_MS;
  }

  /** The latest live loudness (0..1), for meters. */
  get level(): number {
    return this.frames ? this.amp[(this.frames - 1) % LIVE_RING] : 0;
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit() {
    for (const fn of [...this.listeners]) {
      try { fn(); } catch (err) { console.error(err); }
    }
  }

  /** Which sources this browser can offer. */
  static support(): { display: boolean; mic: boolean } {
    const md = typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
    const audioOk = typeof window !== 'undefined' && 'AudioWorkletNode' in window;
    return {
      display: !!md && typeof md.getDisplayMedia === 'function' && audioOk && displayAudioLikely(),
      mic: !!md && typeof md.getUserMedia === 'function' && audioOk,
    };
  }

  /** Start listening (stops any current session). Rejects with a LiveError. */
  async start(kind: 'display' | 'mic'): Promise<void> {
    this.stop();
    const token = ++this.startToken;
    this.status = 'starting';
    this.kind = kind;
    this.error = null;
    this.endedReason = null;
    this.emit();
    try {
      const stream = kind === 'display' ? await openDisplay() : await openMic();
      if (token !== this.startToken) { stopStream(stream); return; }
      const track = stream.getAudioTracks()[0];
      this.label = kind === 'display' ? displayLabel(stream) : track?.label || 'Microphone';
      this.stream = stream;
      track.addEventListener('ended', () => {
        if (this.stream !== stream) return;
        this.stop();
        this.endedReason = kind === 'display' ? 'Sharing stopped.' : 'The microphone was disconnected.';
        this.emit();
      });
      await this.connect(ctx => ctx.createMediaStreamSource(stream), token);
    } catch (err) {
      if (token !== this.startToken) return;
      this.cleanup();
      this.status = 'error';
      this.error = toLiveError(err, kind);
      this.emit();
      throw this.error;
    }
  }

  /**
   * Listen to an <audio> element of this page. The element keeps playing to the speakers.
   */
  async startElement(el: HTMLMediaElement, label = 'Audio element'): Promise<void> {
    this.stop();
    const token = ++this.startToken;
    this.status = 'starting';
    this.kind = 'element';
    this.label = label;
    this.error = null;
    this.endedReason = null;
    this.emit();
    try {
      await this.connect(ctx => {
        const src = ctx.createMediaElementSource(el);
        src.connect(ctx.destination);
        return src;
      }, token);
    } catch (err) {
      if (token !== this.startToken) return;
      this.cleanup();
      this.status = 'error';
      this.error = toLiveError(err, 'mic');
      this.emit();
      throw this.error;
    }
  }

  stop(): void {
    this.startToken++;
    const was = this.status;
    this.cleanup();
    this.status = 'idle';
    if (was !== 'idle') this.emit();
  }

  private cleanup() {
    window.clearInterval(this.snapTimer);
    this.snapTimer = 0;
    for (const n of this.nodes) { try { n.disconnect(); } catch { /* already gone */ } }
    this.nodes = [];
    if (this.stream) stopStream(this.stream);
    this.stream = null;
    if (this.ctx) void this.ctx.close().catch(() => undefined);
    this.ctx = null;
  }

  private resetSession() {
    this.session++;
    this.frames = 0;
    this.amp.fill(0); this.freq.fill(0.5); this.tex.fill(0.5); this.onset.fill(0); this.sound.fill(0);
    this.snapshot = null;
    this.heardSec = 0;
    this.meter.reset();
    this.frameBuf.fill(0);
    this.rawN = 0;
    this.rawAtSnap = -1;
    this.norm = null;
    this.onsetRef = 0.05;
    this.emaDb = -60;
    this.emaC = this.emaB = Math.log2(1500);
    this.lastSoundAt = 0;
    this.quietRun = 0;
    this.reported = false;
    this.smooth = null;
    this.snaps = 0;
  }

  private async connect(makeSource: (ctx: AudioContext) => AudioNode, token: number) {
    const ctx = new AudioContext({ latencyHint: 'interactive' });
    this.ctx = ctx;
    const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
    try {
      await ctx.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    if (token !== this.startToken) return;
    if (ctx.state === 'suspended') await ctx.resume().catch(() => undefined);
    // stop() may have run while we waited (Cancel, leaving the page): it closed this context
    if (token !== this.startToken) return;

    const src = makeSource(ctx);
    const tap = new AudioWorkletNode(ctx, 'live-tap', {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      processorOptions: { targetRate: ANALYSIS_SR },
    });
    // keep the tap pulled by the graph without sending the captured sound to the speakers
    const mute = new GainNode(ctx, { gain: 0 });
    src.connect(tap).connect(mute).connect(ctx.destination);
    this.nodes = [src, tap, mute];
    tap.port.onmessage = (e: MessageEvent<Float32Array>) => this.onHop(e.data);

    this.resetSession();
    this.status = 'listening';
    this.snapTimer = window.setInterval(() => this.takeSnapshot(), SNAPSHOT_MS);
    this.emit();
  }

  /** One hop (HOP samples at ANALYSIS_SR) from the worklet. */
  private onHop(hop: Float32Array) {
    if (this.status !== 'listening') return;
    const buf = this.frameBuf;
    buf.copyWithin(0, HOP);
    buf.set(hop, FRAME_SIZE - HOP);
    const m = this.meter.measure(buf, 0, this.m);

    const db = 20 * Math.log10(m.rms + 1e-9);
    const thr = this.norm ? this.norm.thr : SILENCE_DB;
    // Above the window's own threshold counts as sound. So does a quieter level that persists
    // (≥ 3 s above SILENCE_DB): otherwise turning the source down after a loud stretch would never
    // enter the window, and the threshold computed from that window would never come down.
    if (db > SILENCE_DB && db <= thr) this.quietRun++;
    else this.quietRun = 0;
    const sounding = db > Math.max(SILENCE_DB, thr) || this.quietRun > 3 * FPS;
    const i = this.frames % LIVE_RING;

    // the window of sound behind the snapshots (silence skipped)
    if (sounding) {
      const w = this.rawN % this.W;
      this.rawRms[w] = m.rms; this.rawC[w] = m.centroid; this.rawB[w] = m.bandwidth; this.rawF[w] = m.flux;
      this.rawN++;
      this.heardSec = this.rawN / FPS;
      this.lastSoundAt = performance.now();
    }

    // causal versions of the song mapping: EMA in place of the symmetric Gaussian (σ = 2 frames)
    this.emaDb += 0.5 * (Math.max(db, thr - 6) - this.emaDb);
    if (sounding) {
      this.emaC += 0.35 * (Math.log2(Math.max(40, m.centroid)) - this.emaC);
      this.emaB += 0.35 * (Math.log2(Math.max(40, m.bandwidth)) - this.emaB);
    }
    const n = this.norm;
    let amp = n ? map01(this.emaDb, n.amp) : 0.5;
    if (!sounding) amp = Math.min(amp, 0.02);
    this.amp[i] = amp;
    this.freq[i] = n ? map01(this.emaC, n.freq) : 0.5;
    this.tex[i] = n ? map01(this.emaB, n.tex) : 0.5;
    this.sound[i] = sounding ? 1 : 0;
    const back = this.frames >= 3 ? this.amp[(this.frames - 3) % LIVE_RING] : amp;
    this.onset[i] = Math.min(1, Math.max(0, amp - back) / this.onsetRef);
    this.frames++;

    // sound (re)starting is announced at once (it wakes idle views); stopping, by the timer
    if (sounding && !this.reported) {
      this.reported = true;
      this.emit();
    }
  }

  /** Re-analyse the window of sound (only when new sound arrived). */
  private takeSnapshot() {
    if (this.status !== 'listening') return;
    // sound stopping (SOUND_HOLD_MS without a sounding frame) is noticed here
    if (this.reported && !this.sounding) {
      this.reported = false;
      this.emit();
    }
    if (this.rawN === this.rawAtSnap) return;
    if (this.rawN < LIVE_WARMUP_SEC * FPS) {
      // warm-up: let the page show progress towards the first drawing
      this.rawAtSnap = this.rawN;
      this.emit();
      return;
    }
    this.rawAtSnap = this.rawN;

    const n = Math.min(this.rawN, this.W);
    const start = this.rawN - n;
    const raw = {
      rms: new Float64Array(n), centroid: new Float64Array(n), bandwidth: new Float64Array(n), flux: new Float64Array(n),
    };
    for (let k = 0; k < n; k++) {
      const w = (start + k) % this.W;
      raw.rms[k] = this.rawRms[w]; raw.centroid[k] = this.rawC[w]; raw.bandwidth[k] = this.rawB[w]; raw.flux[k] = this.rawF[w];
    }
    const { analysis, norm } = analyseFrames(raw, n / FPS);
    this.norm = norm;
    this.onsetRef = onsetReference(analysis.features.amp);

    // ease the whole-song numbers across snapshots: a running mean at first, then ≈ 4 s
    const st = analysis.stats;
    const a = Math.max(0.12, 1 / (this.snaps + 1));
    this.snaps++;
    const prev = this.smooth;
    const ease = (p: number | undefined, v: number) => (p === undefined || !Number.isFinite(p) ? v : p + (v - p) * a);
    const bpmOk = st.bpm >= 40 && st.bpm <= 240;
    this.smooth = {
      // tempo eases in log space (an octave flip glides instead of jumping)
      bpm: bpmOk ? 2 ** ease(prev && prev.bpm > 0 ? Math.log2(prev.bpm) : undefined, Math.log2(st.bpm)) : prev?.bpm ?? 0,
      energy: ease(prev?.energy, st.energy),
      brightness: 2 ** ease(prev ? Math.log2(Math.max(50, prev.brightness)) : undefined, Math.log2(Math.max(50, st.brightness))),
      complexity: ease(prev?.complexity, st.complexity),
    };
    const stats: SongStats = { ...st, ...this.smooth };
    analysis.stats = stats;
    analysis.features.fd = stats.complexity;
    this.snapshot = analysis;
    this.emit();
  }
}

function map01(v: number, [a, b]: [number, number]): number {
  const r = b - a;
  if (!(r > 1e-9)) return 0.5;
  return Math.max(0, Math.min(1, (v - a) / r));
}

/** The 96th percentile of positive loudness jumps (lag 3): profileOf's onset normaliser. */
function onsetReference(amp: Float32Array): number {
  const n = amp.length;
  if (n < 10) return 0.05;
  const raw = new Float32Array(n);
  for (let i = 3; i < n; i++) raw[i] = Math.max(0, amp[i] - amp[i - 3]);
  raw.sort();
  return Math.max(raw[Math.floor(n * 0.96)] || 0, 1e-3);
}

// ─── capture ──────────────────────────────────────────────────────────────────

const RAW_AUDIO: MediaTrackConstraints = {
  echoCancellation: false,
  noiseSuppression: false,
  autoGainControl: false,
};

async function openDisplay(): Promise<MediaStream> {
  const md = navigator.mediaDevices;
  if (!md?.getDisplayMedia) throw new LiveError('unsupported', 'This browser cannot share sound from another tab.');
  // Tabs only: browsers will not hand over sound without a picture, so the picker opens on its tab
  // list with the whole-screen choice removed (Chrome / Edge), and "Also share tab audio" is on by
  // default. The video track is stopped as soon as the share starts (displayLabel).
  const opts = {
    video: { displaySurface: 'browser' },
    audio: { ...RAW_AUDIO, suppressLocalAudioPlayback: false },
    monitorTypeSurfaces: 'exclude',
    systemAudio: 'exclude',
    selfBrowserSurface: 'exclude',
    surfaceSwitching: 'include',
    preferCurrentTab: false,
  } as DisplayMediaStreamOptions;
  // keep the listener on this page (Chrome otherwise switches to the tab they picked)
  try {
    const Ctl = (window as unknown as { CaptureController?: new () => { setFocusBehavior?: (b: string) => void } }).CaptureController;
    if (Ctl) {
      const controller = new Ctl();
      controller.setFocusBehavior?.('no-focus-change');
      (opts as { controller?: unknown }).controller = controller;
    }
  } catch { /* older browsers: the default focus behaviour */ }
  const stream = await md.getDisplayMedia(opts);
  if (!stream.getAudioTracks().length) {
    stopStream(stream);
    throw new LiveError('no-audio', 'That share has no sound.');
  }
  return stream;
}

async function openMic(): Promise<MediaStream> {
  const md = navigator.mediaDevices;
  if (!md?.getUserMedia) throw new LiveError('unsupported', 'This browser cannot use a microphone here.');
  return md.getUserMedia({ audio: RAW_AUDIO, video: false });
}

function displayLabel(stream: MediaStream): string {
  const v = stream.getVideoTracks()[0];
  const surface = (v?.getSettings() as { displaySurface?: string } | undefined)?.displaySurface;
  // the video is not needed: stop it now (the audio keeps flowing, and the browser's
  // "sharing" bar stays up while it does)
  for (const t of stream.getVideoTracks()) t.stop();
  return surface === 'browser' ? 'A browser tab' : surface === 'window' ? 'A window' : surface === 'monitor' ? 'Your screen' : 'Shared sound';
}

function stopStream(stream: MediaStream) {
  for (const t of stream.getTracks()) t.stop();
}

function toLiveError(err: unknown, kind: 'display' | 'mic'): LiveError {
  if (err instanceof LiveError) return err;
  const name = (err as { name?: string })?.name;
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return new LiveError('denied', kind === 'display' ? 'Sharing was cancelled.' : 'Microphone access was not allowed.');
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') {
    return new LiveError('failed', kind === 'mic' ? 'No microphone was found.' : 'Nothing could be shared.');
  }
  if (name === 'NotSupportedError' || name === 'TypeError') {
    return new LiveError('unsupported', 'This browser cannot do that.');
  }
  console.error(err);
  return new LiveError('failed', 'Listening could not start.');
}

/**
 * Only Chromium browsers hand over sound with a screen share; Safari and Firefox share pictures
 * only. (A heuristic: the share would work but arrive silent.)
 */
function displayAudioLikely(): boolean {
  const ua = navigator.userAgent;
  const brands = (navigator as { userAgentData?: { brands?: { brand: string }[] } }).userAgentData?.brands;
  if (brands?.some(b => /Chromium|Google Chrome|Microsoft Edge/.test(b.brand))) return !/Mobi|Android/.test(ua);
  return /Chrome\/|Edg\//.test(ua) && !/Mobi|Android|Firefox|FxiOS|CriOS/.test(ua);
}

export const LiveSupport = LiveEngine.support;

/** The one live engine (one sound source at a time). */
export const live = new LiveEngine();
export type { LiveEngine };
