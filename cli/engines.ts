/** The four engines of the terminal app: what each one draws at a given moment of the track. */
import { FPS } from '../src/audio/analyzer.ts';
import { getPalette, type Palette } from '../src/core/palettes.ts';
import { iterationsForScale, lookOf, rasterDragon, rasterJulia, slicesOf, type JuliaJob } from '../src/cpu.ts';
import type { FixC } from '../src/dynamics/fixed.ts';
import { DeepJulia } from '../src/dynamics/perturb.ts';
import { isomorphSignature, loopCamera, type Isomorph } from '../src/isomorph.ts';
import { FrameState } from '../src/render/frameState.ts';
import { juliaC } from '../src/render/julia.ts';

export const ENGINES = ['julia', 'loop', 'address', 'dragon'] as const;
export type EngineName = (typeof ENGINES)[number];
export const isEngine = (s: string): s is EngineName => (ENGINES as readonly string[]).includes(s);

const ZERO: FixC = { re: 0n, im: 0n, bits: 64 };
/** Where the endless zoom starts: deep enough that linearisation error is far below a pixel. */
const LOOP_SCALE = 1e-10;

export class Player {
  readonly iso: Isomorph;
  readonly pcm: Float32Array;
  readonly palette: Palette;
  readonly fs: FrameState;
  private deep: DeepJulia | null = null;
  private loopEngine: DeepJulia | null = null;
  private slices = new Map<number, ReturnType<typeof slicesOf>>();

  constructor(iso: Isomorph, pcm: Float32Array, palette = 'tide') {
    this.iso = iso;
    this.pcm = pcm;
    this.palette = getPalette(palette);
    this.fs = new FrameState(iso.analysis);
    this.fs.snap(null);
  }

  get duration(): number { return this.iso.analysis.stats.duration; }

  /** log₂ zoom of the address at time t, eased between symbols. */
  depthAt(t: number): number {
    const { depth, bar } = this.iso;
    const x = Math.max(0, Math.min(depth.length - 1, t / bar.slotSec));
    const i = Math.min(depth.length - 1, Math.floor(x)), j = Math.min(depth.length - 1, i + 1);
    return depth[i] + (depth[j] - depth[i]) * (x - i);
  }

  /** The job behind a Julia-type picture (null for the dragon). t = null: the portrait. */
  job(engine: EngineName, t: number | null, width: number, height: number, taps: number, plain = false): JuliaJob | null {
    const { iso, fs } = this;
    const look = lookOf(this.palette, { pulse: t === null ? 0 : fs.pulse, glow: fs.amp, detail: fs.tex, plain });
    const base = { width, height, taps, look };
    if (engine === 'julia') {
      const c = t === null ? iso.lock.c : juliaC(isomorphSignature(iso), { amp: fs.amp, freq: fs.freq, pulse: fs.pulse });
      return { ...base, c, center: ZERO, camera: { scale: 1.5 }, maxIter: 600 };
    }
    if (engine === 'loop') {
      if (!iso.loop || !iso.loopCenter) return null;
      const camera = loopCamera(iso.loop, iso.word.length, (t ?? 0) / (8 * iso.bar.slotSec), LOOP_SCALE);
      return { ...base, look: { ...look, periodic: true }, c: iso.lock.c, center: iso.loopCenter, camera, maxIter: 3000 };
    }
    if (engine === 'address') {
      const scale = 2 ** -this.depthAt(t ?? this.duration);
      return { ...base, c: iso.lock.c, center: iso.address, camera: { scale }, maxIter: iterationsForScale(scale) };
    }
    return null;
  }

  /** One frame, on this thread. */
  frame(engine: EngineName, t: number | null, width: number, height: number, taps = 1, plain = false): Uint8Array {
    if (engine === 'dragon') return this.dragon(t, width, height);
    const j = this.job(engine, t, width, height, taps, plain);
    if (!j) return this.dragon(t, width, height);
    // the centre and c are fixed for these two, so one reference orbit serves the whole track
    if (engine === 'address') this.deep ??= new DeepJulia(j.c, j.center, iterationsForScale(2 ** -this.depthAt(this.duration)));
    if (engine === 'loop') this.loopEngine ??= new DeepJulia(j.c, j.center, j.maxIter);
    const shared = engine === 'address' ? this.deep : engine === 'loop' ? this.loopEngine : null;
    return rasterJulia(j, 0, height, shared ?? new DeepJulia(j.c, j.center, j.maxIter));
  }

  dragon(t: number | null, width: number, height: number): Uint8Array {
    // about one cell per pixel of the figure's area
    const order = Math.max(8, Math.min(18, Math.round(Math.log2(width * height * 0.28))));
    let s = this.slices.get(order);
    if (!s) { s = slicesOf(this.pcm, this.iso.analysis.features.freq, order); this.slices.set(order, s); }
    return rasterDragon({
      order, ...s, look: lookOf(this.palette), width, height, ...(t !== null && { played: Math.min(1, t / this.duration) }),
    });
  }

  /** Advance the eased audio state to time t. */
  tick(dt: number, t: number, playing: boolean): void {
    this.fs.update(dt, t, playing);
  }

  get frames(): number { return Math.floor(this.duration * FPS); }
}
