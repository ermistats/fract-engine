/**
 * Loop and Address: the endless zoom and the dive to the track's own point, at any depth and at the cost
 * of a shallow view. Almost all steps are taken at once (SkipTable); the shader runs the last stretch,
 * from offsets of about 1e-6 to escape.
 */
import { SkipTable, TAU, type Isomorph, type SolvedTrack } from '../engine.ts';
import { DeepProgram } from './deepProgram.ts';
import type { DrawParams, FractalRenderer, GLTarget, StyleImpl } from './registry.ts';

/** Relative error allowed when δ² is dropped: float32 carries 24 bits. */
export const EPS = 2 ** -19;
/** Scale of the endless zoom's outer end: linearisation error far below a pixel. */
const LOOP_LOG2 = Math.log2(1e-10);

/** log₂ zoom of the address at time t, eased between symbols. */
export function depthAt({ depth, bar }: Isomorph, t: number): number {
  const last = depth.length - 1, x = Math.max(0, Math.min(last, t / bar.slotSec));
  const i = Math.floor(x), k = x - i;
  return depth[i] + (depth[Math.min(last, i + 1)] - depth[i]) * k * k * (3 - 2 * k);
}

/** One reading of the bar zooms by |Λ| and turns back by arg Λ, which ends on the picture it began with. */
function loopPose({ loop, word, bar }: Isomorph, t: number): Pose {
  const readings = loop!.period / word.length, phase = (((t / (8 * bar.slotSec) / readings) % 1) + 1) % 1, [re, im] = loop!.multiplier;
  return { log2Scale: LOOP_LOG2 - phase * Math.log2(Math.hypot(re, im)), rot: -Math.atan2(im, re) * phase };
}

interface Pose { log2Scale: number; rot: number }

/** What the last frame did, for readouts. */
export interface DeepFrame {
  log2Scale: number;
  /** Steps replaced by one multiplication. */
  skipped: number;
  /** log₂ of the offset left when the shader takes over. */
  log2Offset: number;
}

class SolvedRenderer implements FractalRenderer {
  private frame: DeepFrame | null = null;
  private readonly prog: DeepProgram;
  private readonly kind: 'loop' | 'address';
  private table: SkipTable | null = null;
  private iso: Isomorph | null = null;

  constructor(prog: DeepProgram, kind: 'loop' | 'address') {
    this.prog = prog;
    this.kind = kind;
  }

  setTrack(track: SolvedTrack | null): void {
    const iso = track?.iso ?? null;
    if (iso === this.iso) return;
    this.iso = iso;
    this.table = null;
    const orbit = this.kind === 'address' ? iso?.address.orbit : iso?.loop?.orbit;
    if (!iso || !orbit) return;
    this.table = new SkipTable(orbit, EPS);
    this.prog.upload(orbit, iso.lock.c);
  }

  draw(p: DrawParams): void {
    const { iso, table } = this;
    if (!iso || !table) { this.frame = null; this.prog.clear(p); return; }
    const t = p.now.time ?? 0, { log2Scale, rot } = this.kind === 'loop' ? loopPose(iso, t) : { log2Scale: -depthAt(iso, t), rot: 0 };
    const reach = DeepProgram.reach(p);
    const { steps: k0, log2, arg } = table.skip(log2Scale + Math.log2(reach));
    const mag = 2 ** (log2 + log2Scale), a = (arg + rot) % TAU;
    this.frame = { log2Scale: log2Scale - Math.log2(p.view.zoom), skipped: k0, log2Offset: Math.log2(mag * reach) };
    this.prog.draw(p, {
      dr: mag * Math.cos(a), di: mag * Math.sin(a), start: k0, steps: k0, trap: 1e10, hue: 0.2 + p.hue, periodic: this.kind === 'loop',
    });
  }

  deepFrame(): DeepFrame | null { return this.frame; }
  dispose(): void { this.prog.dispose(); }
}

const style = (kind: 'loop' | 'address'): StyleImpl<GLTarget> => ({
  maxZoom: 200,
  minZoom: 0.25,
  rotatable: true,
  adaptive: true,
  settleDelayMs: 120,
  create: t => new SolvedRenderer(new DeepProgram(t.gl, kind), kind),
});

export const LOOP_STYLE = style('loop');
export const ADDRESS_STYLE = style('address');
