/**
 * The engine in the browser. The maths is Rust (crates/wasm, a plain WebAssembly module); this file
 * passes numbers in and gives names to what comes back.
 */
import url from '../target/wasm32-unknown-unknown/release/fract_wasm.wasm?url';

const { instance } = await WebAssembly.instantiateStreaming(fetch(url));
const rust = instance.exports as unknown as Record<string, (...a: number[]) => number> & { memory: WebAssembly.Memory };

// ─── across the border ────────────────────────────────────────────────────────

/** Results are copied out: the next call overwrites them, and a growing memory detaches every view. */
const out = (n: number) => new Float64Array(rust.memory.buffer, rust.out(), n).slice();
const singles = (n: number) => new Float32Array(rust.memory.buffer, rust.singles(), n).slice();
const text = (n: number) => new TextDecoder().decode(new Uint8Array(rust.memory.buffer, rust.text_out(), n));

function lend<T>(a: Float32Array | Float64Array | Uint8Array, use: (pointer: number, length: number) => T): T {
  const p = rust.alloc(a.byteLength);
  try {
    new Uint8Array(rust.memory.buffer).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p);
    return use(p, a.length);
  } finally { rust.release(p, a.byteLength); }
}

/** Something that lives on the Rust side, freed there once nobody here refers to it. */
const unused = new FinalizationRegistry<[free: string, pointer: number]>(([free, p]) => rust[free](p));
class Remote {
  protected readonly pointer: number;
  constructor(pointer: number, free: string) { this.pointer = pointer; unused.register(this, [free, pointer]); }
}

// ─── what a track is solved into ──────────────────────────────────────────────

export type C = [re: number, im: number];
export const TAU = 2 * Math.PI;
/** Everything is analysed at this rate, one frame of features per HOP. */
export const SAMPLE_RATE = 22050, HOP = 512, FPS = SAMPLE_RATE / HOP;

const STATS = ['duration', 'bpm', 'energy', 'brightness', 'complexity', 'meanAmp', 'meanFreq', 'meanTex'] as const;
/** Seconds; BPM; 0..1; Hz; fractal dimension of the loudness curve; means of the features. */
export type Stats = Record<(typeof STATS)[number], number>;
const stats = (v: ArrayLike<number>) => Object.fromEntries(STATS.map((k, i) => [k, v[i]])) as Stats;

/** Loudness, brightness and spread per frame, 0..1 over the track's own range. */
export interface Features { amp: Float32Array; freq: Float32Array; texture: Float32Array }
export interface Analysis { features: Features; stats: Stats }

export interface Segment { start: number; end: number; /** Index into INTERVAL_CLASSES. */ cls: number; share: number }
export interface Lock { r: number; c: C; dim: number; connected: boolean; clamped: boolean; approximate: boolean }
export interface Loop { z: C; period: number; multiplier: C; /** re, im, re, im, … */ orbit: Float64Array | null }

/** What each field means is documented on the Rust side: crates/core/src/isomorph.rs. */
export interface Isomorph {
  analysis: Analysis;
  harmony: {
    interval: { p: number; q: number; path: string; cents: number; error: number; strength: number } | null;
    progression: Segment[];
    votes: number[][];
    windowSec: number;
    histogram: number[];
  };
  multifractal: { hurst: number; fit: number } | null;
  rotation: { p: number; q: number; turns: number; fromInterval: boolean };
  locks: Lock[];
  lock: Lock;
  enclosure: { lo: number; hi: number };
  ray: { r: number[]; dim: number[] };
  higuchi: { x: number[]; y: number[]; dim: number; intercept: number; r2: number };
  target: number;
  bar: { slotSec: number; contrast: number; weights: number[] | null };
  word: number[];
  loop: Loop | null;
  contour: number[];
  /** Decimal digits, and the orbit in float64. */
  address: { bits: number; re: string; im: string; orbit: Float64Array };
  depth: number[];
}
/** With its loudness and brightness in 2^order equal slices. */
export interface SolvedTrack { iso: Isomorph; order: number; loud: Float32Array; bright: Float32Array }

/** Solves mono samples at SAMPLE_RATE. About a second for a five-minute track: call it from a worker. */
export function solve(pcm: Float32Array, order: number): SolvedTrack {
  const j = JSON.parse(text(lend(pcm, (p, n) => rust.solve(p, n, order))));
  const [amp, freq, texture, loud, bright] = [0, 1, 2, 3, 4].map(k => singles(rust.curve(k)));
  // what is not finite arrives as null
  const n = (x: number | null) => x ?? NaN;
  j.ray.dim = j.ray.dim.map(n);
  if (j.loop?.orbit) j.loop.orbit = Float64Array.from(j.loop.orbit);
  j.address.orbit = Float64Array.from(j.address.orbit);
  const iso: Isomorph = {
    ...j, analysis: { features: { amp, freq, texture }, stats: stats(j.stats) }, lock: j.locks[j.lock], enclosure: { lo: n(j.bounds[0]), hi: n(j.bounds[1]) },
  };
  return { iso, order, loud, bright };
}

// ─── parameters ───────────────────────────────────────────────────────────────

const pair = (n: number) => { const v = out(n); return [v[0], v[1]] as C; };
/** f′(α) = r·e^{2πi·turns} → c, and back. */
export const cFromMultiplier = (turns: number, r: number): C => pair(rust.c_from_multiplier(turns, r));
export const multiplierOf = (c: C) => { const [turns, r] = pair(rust.multiplier_of(...c)); return { turns, r }; };
/** The simplest just ratio near an interval. */
export const intervalRatio = (cents: number) => { const [p, q] = pair(rust.interval_ratio(cents)); return { p, q }; };
/** The repelling fixed point of address 000… */
export const beta = (c: C): C => pair(rust.beta(...c));

/** The cycle the critical orbit settles on. */
export function attractingCycle(c: C, maxPeriod: number, settle: number): { multiplier: number; points: C[] } | null {
  const v = out(rust.attracting_cycle(...c, maxPeriod, settle));
  return v.length ? { multiplier: v[0], points: Array.from({ length: (v.length - 1) / 2 }, (_, i) => [v[2 * i + 1], v[2 * i + 2]]) } : null;
}

/** Interval a:b and its rotation number p/q, one per semitone. */
export const INTERVAL_CLASSES = (v => Array.from({ length: v.length / 4 }, (_, i) => ({ a: v[4 * i], b: v[4 * i + 1], p: v[4 * i + 2], q: v[4 * i + 3] })))(out(rust.interval_classes()));

// ─── how the music moves c ────────────────────────────────────────────────────

/** Loudness, brightness, spread and beat, eased; seconds of music so far; the c they lead to. */
export interface Moment {
  /** Seconds, or null for the track's means. */
  time: number | null;
  amp: number;
  freq: number;
  tex: number;
  pulse: number;
  phase: number;
  c: C;
  /** Where in the palette the track starts. */
  hue: number;
}
/** What the pictures follow: a track or live sound. */
export interface Mover {
  now: Moment;
  /** True while anything moves. */
  update(dt: number, t: number | null, playing: boolean): boolean;
}
const moment = (time: number | null): [Moment, boolean] => {
  const [amp, freq, tex, pulse, phase, re, im, hue, moving] = out(9);
  return [{ time, amp, freq, tex, pulse, phase, c: [re, im], hue }, !!moving];
};
/** Whoever asks the system for less motion gets softer beats and no drift. */
const gentle = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };

export interface Stop { start: number; end: number; p: number; q: number; lambda: number; dim: number; c: C; clamped: boolean }
/** `solved`: c rests where the track was solved, or, with `follow`, where each of its intervals was. */
export interface MotionOptions { solved: boolean; follow: boolean; calm: boolean }

export class Motion extends Remote implements Mover {
  now: Moment;
  /** Where c rests in each segment of the harmony; empty when it does not follow them. */
  readonly stops: Stop[];
  private readonly calm: boolean;

  constructor(iso: Isomorph, { solved, follow, calm }: MotionOptions) {
    const { features: { amp, freq, texture }, stats } = iso.analysis, n = amp.length;
    const curves = new Float32Array(3 * n);
    [amp, freq, texture].forEach((x, i) => curves.set(x, i * n));
    const progression = solved && follow ? iso.harmony.progression : [];
    const stops = Float64Array.from(progression.flatMap(s => [s.start, s.end, INTERVAL_CLASSES[s.cls].p, INTERVAL_CLASSES[s.cls].q]));
    super(lend(curves, p => lend(Float64Array.from(STATS, k => stats[k]), at => lend(stops, (q, m) =>
      rust.mover_new(p, n, at, q, m / 4, iso.target, iso.rotation.turns, solved ? iso.lock.r : 0)))), 'mover_free');
    this.calm = calm;
    const v = out(rust.mover_stops(this.pointer));
    this.stops = v.length ? progression.map(({ start, end, cls }, i) => {
      const [lambda, dim, re, im, clamped] = v.subarray(5 * i), { p, q } = INTERVAL_CLASSES[cls];
      return { start, end, p, q, lambda, dim, c: [re, im], clamped: !!clamped };
    }) : [];
    this.now = this.snap(null);
  }
  /** Straight to a time, without easing. */
  snap(t: number | null): Moment {
    rust.mover_set(this.pointer, +this.calm, +gentle.matches);
    rust.mover_snap(this.pointer, t ?? NaN);
    return this.now = moment(t)[0];
  }
  update(dt: number, t: number | null, playing: boolean): boolean {
    rust.mover_set(this.pointer, +this.calm, +gentle.matches);
    rust.mover_update(this.pointer, dt, t ?? NaN, +playing);
    const [now, moving] = moment(t);
    this.now = now;
    return moving;
  }
  /** The way of c through the track: re, im, re, im, … */
  path(steps: number): Float64Array { return out(rust.mover_path(this.pointer, steps)); }
  /** The segment at a time, and whether c has arrived in its bulb. */
  stop(t: number): { stop: Stop; inside: boolean } | null {
    const v = out(rust.mover_stop(this.pointer, t));
    return v.length ? { stop: this.stops[v[0]], inside: !!v[1] } : null;
  }
}

// ─── views ────────────────────────────────────────────────────────────────────

/** How many steps of an orbit a view may skip (crates/core/src/skip.rs). */
export class SkipTable extends Remote {
  constructor(orbit: Float64Array, eps: number) { super(lend(orbit, (p, n) => rust.skip_new(p, n / 2, eps)), 'skip_free'); }
  skip(log2Reach: number): { steps: number; log2: number; arg: number } {
    const [steps, log2, arg] = out(rust.skip_at(this.pointer, log2Reach));
    return { steps, log2, arg };
  }
}

/** A view of J at any depth, stored as an orbit computed backwards (crates/core/src/deep_view.rs). */
export class DeepView extends Remote {
  center!: C;
  c!: C;
  /** Index of the symbol the view sits on, and whether its centre is a point of J. */
  k!: number;
  onSet!: boolean;
  log2Scale!: number;
  angle!: number;
  /** Octaves it can still be magnified by. */
  headroom!: number;

  constructor(center: C, scale: number, c: C, word: readonly number[]) {
    super(lend(Uint8Array.from(word), (p, n) => rust.view_new(...center, scale, ...c, p, n)), 'view_free');
    this.read();
  }
  private read(): void {
    const v = out(rust.view_state(this.pointer));
    this.center = [v[0], v[1]];
    this.k = v[2];
    this.onSet = !!v[3];
    this.c = [v[4], v[5]];
    [this.log2Scale, this.angle, this.headroom] = v.subarray(6);
  }
  /** Moves the centre by (x, y) view units, then magnifies. */
  apply(x: number, y: number, zoom: number): void { rust.view_apply(this.pointer, x, y, zoom); this.read(); }
  /** Moves c. The view stays on its detail. */
  follow(c: C): void { rust.view_follow(this.pointer, ...c); this.read(); }
  /** Puts the centre on the point of J it is at. */
  snap(): void { rust.view_snap(this.pointer); this.read(); }
  /** The symbols its address goes on with, over and over. */
  setSymbols(word: readonly number[]): void { lend(Uint8Array.from(word), (p, n) => rust.view_symbols(this.pointer, p, n)); }
  /** Offset of the nearest point of J, view units. */
  nearest(reach = 1): C | null { const n = rust.view_nearest(this.pointer, reach); return n ? pair(n) : null; }
  /** Everything the shader needs: skipped steps, their linear map, min |Z|² over them, the orbit. */
  reference(reach: number, eps: number, iterations: number) {
    const v = out(rust.view_reference(this.pointer, reach, eps, iterations));
    return { start: v[0], d: [v[1], v[2]] as C, trap: v[3], orbit: v.subarray(4) };
  }
  /** Symbols from..to of the address, −1 where there are none. */
  address(from: number, to: number): Float64Array { return out(rust.view_address(this.pointer, from, to)); }
  /** The centre with that many decimals. */
  coordinate(digits: number): [string, string] { return text(rust.view_coordinate(this.pointer, digits)).split('\n') as [string, string]; }
  /** Drawn on the CPU, `shift` view units aside, to check the shader against. */
  picture(turn: number, shift: number, w: number, h: number, look: Look): Uint8Array {
    return pixels(rust.view_picture(this.pointer, turn, shift, w, h, look.hue, look.pulse, look.glow, look.detail));
  }
}

export interface Look { hue: number; pulse: number; glow: number; detail: number }
const pixels = (n: number) => new Uint8Array(rust.memory.buffer, rust.pixels(), n).slice();
/** Loop or address of the track solved last, on the CPU, `zoom` times closer than it should be. */
export const picture = (style: 'loop' | 'address', t: number, zoom: number, w: number, h: number, look: Look): Uint8Array =>
  pixels(rust.picture(style === 'loop' ? 0 : 1, t, zoom, w, h, look.hue, look.pulse, look.glow, look.detail));

/** The cells of the dragon curve, u, v, u, v, … and their bounding box. */
export function dragon(order: number): { min: C; max: C; cells: Float64Array } {
  const v = out(rust.dragon(order));
  return { min: [v[0], v[1]], max: [v[2], v[3]], cells: v.subarray(4) };
}

// ─── sound ────────────────────────────────────────────────────────────────────

const VOICE_FRAME = 8192;
/** The voices sounding at time t, and the spectrum they were found in (`binHz` per value). */
export function voicesAt(pcm: Float32Array, t: number): { voices: { hz: number; salience: number }[]; spectrum: Float32Array; binHz: number } {
  const start = Math.round(t * SAMPLE_RATE) - VOICE_FRAME / 2, frame = new Float32Array(VOICE_FRAME);
  const part = pcm.subarray(Math.max(0, start), Math.max(0, start + VOICE_FRAME));
  frame.set(part, Math.max(0, -start));
  const v = out(lend(frame, (p, n) => rust.voices(p, n)));
  return { voices: Array.from({ length: v.length / 2 }, (_, i) => ({ hz: v[2 * i], salience: v[2 * i + 1] })), spectrum: singles(VOICE_FRAME / 2), binHz: SAMPLE_RATE / VOICE_FRAME };
}

/** Sound that keeps coming (crates/core/src/audio/live.rs). */
export class Meter extends Remote implements Mover {
  now!: Moment;
  calm = true;
  constructor() { super(rust.live_new(), 'live_free'); }
  /** The next HOP samples. */
  hop(samples: Float32Array): { amp: number; freq: number; tex: number; onset: number; sounding: boolean; heardSec: number } {
    lend(samples, (p, n) => rust.live_hop(this.pointer, p, n));
    const [amp, freq, tex, onset, sounding, heardSec] = out(6);
    return { amp, freq, tex, onset, sounding: !!sounding, heardSec };
  }
  /** Stats of the last minute; null when there is nothing new. */
  snapshot(): Stats | null { return rust.live_snapshot(this.pointer) ? stats(out(STATS.length)) : null; }
  update(dt: number, _t: number | null, playing: boolean): boolean {
    if (!rust.live_update(this.pointer, dt, +playing, +this.calm, +gentle.matches)) return false;
    const [now, moving] = moment(0);
    this.now = now;
    return moving;
  }
}

/** A drum loop with two notes `ratio` apart, for tests. */
export const groove = (ratio: number, bpm: number, bars: number): Float32Array => singles(rust.groove(ratio, bpm, bars));
