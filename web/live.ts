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
 *   MediaStream → AudioWorklet (mono mix, band-limited resample to SAMPLE_RATE, 512-sample hops) →
 *   Meter (crates/core/src/audio/live.rs), the same measures as a whole track.
 *
 * Two outputs, so every style works unchanged (see LiveFrameState in render/frameState.ts):
 *   - per frame (low latency): loudness / brightness / texture in 0..1 and a beat onset, mapped with
 *     the bounds of the latest snapshot (causal smoothing instead of the song's symmetric one);
 *   - a snapshot every 0.5 s: an ordinary Analysis of the last 60 s of sound (silence skipped, so
 *     pausing the music freezes the picture), whose whole-song stats (tempo, energy, complexity,
 *     brightness) are eased across snapshots so the shape glides instead of jumping.
 */
import { HOP, Meter, SAMPLE_RATE, type Stats } from './engine.ts';

export type LiveKind = 'display' | 'mic';
export type LiveStatus = 'idle' | 'starting' | 'listening' | 'error';

const SNAPSHOT_MS = 500;
/** Live per-frame values kept (frames, ≈ 95 s). */
export const LIVE_RING = 4096;
/** "Sounding" stays true this long after the last frame above the silence threshold. */
const SOUND_HOLD_MS = 600;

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

/** Read-only view of the live per-frame values (what LiveFrameState reads). */
export interface LiveFeed {
  /** Frames measured so far (silent ones included). Frame i lives at index i % LIVE_RING. */
  readonly frames: number;
  readonly amp: Float32Array;
  readonly freq: Float32Array;
  readonly tex: Float32Array;
  /** Beat onset 0..1 (positive loudness jumps, like profileOf's onset curve). */
  readonly onset: Float32Array;
  /** Seconds of sound heard this session (silence skipped): a music clock for live styles. */
  readonly heardSec: number;
  /** Sound is coming in right now. */
  readonly sounding: boolean;
  /** The latest snapshot (null for the first three seconds of sound). */
  readonly snapshot: Stats | null;
  /** Increments on every start(), so consumers can reset their own state. */
  readonly session: number;
}

/**
 * The capture worklet: mono mix, then a band-limited resample to the analysis rate (a windowed-sinc
 * low-pass at 10 kHz, 96 taps, Blackman window, read from a 256-phase table), posted in HOP-sample
 * chunks. The low-pass matters: treble above the 11.025 kHz Nyquist of SAMPLE_RATE would otherwise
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
  snapshot: Stats | null = null;
  session = 0;
  /** Seconds of sound heard this session (silence skipped). */
  heardSec = 0;

  private listeners = new Set<Listener>();
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private nodes: AudioNode[] = [];
  private snapTimer = 0;
  private startToken = 0;

  meter = new Meter();
  private lastSoundAt = 0;
  /** `sounding` as last announced to subscribers. */
  private reported = false;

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
    this.amp.fill(0); this.freq.fill(0.5); this.tex.fill(0.5); this.onset.fill(0);
    this.snapshot = null;
    this.heardSec = 0;
    const { calm } = this.meter;
    this.meter = new Meter();
    this.meter.calm = calm;
    this.lastSoundAt = 0;
    this.reported = false;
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
      processorOptions: { targetRate: SAMPLE_RATE },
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

  /** One hop (HOP samples at SAMPLE_RATE) from the worklet. */
  private onHop(hop: Float32Array) {
    if (this.status !== 'listening') return;
    const m = this.meter.hop(hop), i = this.frames % LIVE_RING;
    this.amp[i] = m.amp;
    this.freq[i] = m.freq;
    this.tex[i] = m.tex;
    this.onset[i] = m.onset;
    this.heardSec = m.heardSec;
    if (m.sounding) this.lastSoundAt = performance.now();
    this.frames++;

    // sound (re)starting is announced at once (it wakes idle views); stopping, by the timer
    if (m.sounding && !this.reported) {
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
    const snapshot = this.meter.snapshot();
    if (snapshot) this.snapshot = snapshot;
    // before the first one, the page shows how much sound is still needed
    if (snapshot || !this.snapshot) this.emit();
  }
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
