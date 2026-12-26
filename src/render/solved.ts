/**
 * Loop and Address on the GPU: the endless zoom and the dive to the track's own point, at any depth,
 * in float32, at the cost of a shallow view. WebGL2. Renderer contract: ./registry.ts.
 *
 * While |δ| < ε·|2Z_k| the perturbation step δ ← 2Zδ + δ² is linear to float32 accuracy, and since c
 * does not vary across the picture there is no other term. So if that holds for every pixel up to
 * step k₀, all of those steps are ONE multiplication,
 *
 *     δ_{k₀} = A·δ₀ ,   A = Π_{k<k₀} 2Z_k ,
 *
 * and |A|·|δ₀| ≈ ε whatever the depth: 1e-200 has been cancelled against 1e+194 on the CPU, in
 * logarithms, before the shader sees a number. The shader runs only the last stretch, from offsets of
 * about 1e-6 to escape, with the reference orbit in a float texture and rebasing onto the critical
 * orbit as in dynamics/perturb.ts. Distances come out in pixels directly, because the derivative is
 * taken from step k₀ and compared with the pixel size there.
 */
import { depthAt, loopCamera, type Isomorph } from '../isomorph.ts';
import { referenceOrbit } from '../dynamics/perturb.ts';
import { DeepProgram } from './deepProgram.ts';
import type { DrawParams, FractalRenderer, GLTarget, SongContext, StyleImpl } from './registry.ts';

/** log₂ of the relative error allowed when δ² is dropped (float32 carries 24 bits). */
const EPS_LOG2 = -19;
/** Scale of the endless zoom's outer end: linearisation error far below a pixel. */
const LOOP_LOG2 = Math.log2(1e-10);

/** Prefix data of a reference orbit: how far a view of a given size may skip. */
export class SkipTable {
  /** log₂|A_k| and arg A_k, A_k = Π_{j<k} 2Z_j. */
  readonly log2A: Float64Array;
  readonly argA: Float64Array;
  /** log₂ of the largest |δ₀| for which steps 0 … k−1 are all linear (non-increasing in k). */
  private readonly limit: Float64Array;

  constructor(x: Float64Array, y: Float64Array) {
    const n = x.length;
    this.log2A = new Float64Array(n);
    this.argA = new Float64Array(n);
    this.limit = new Float64Array(n);
    this.limit[0] = Infinity;
    for (let k = 1; k < n; k++) {
      const m = Math.log2(2 * Math.hypot(x[k - 1], y[k - 1]));
      this.limit[k] = Math.min(this.limit[k - 1], EPS_LOG2 + m - this.log2A[k - 1]);
      this.log2A[k] = this.log2A[k - 1] + m;
      this.argA[k] = (this.argA[k - 1] + Math.atan2(y[k - 1], x[k - 1])) % (2 * Math.PI);
    }
  }

  /** The last step every offset up to 2^log2R reaches linearly. */
  skip(log2R: number): number {
    let lo = 0, hi = this.limit.length - 2; // leave one step to iterate
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (this.limit[m] > log2R) lo = m; else hi = m - 1; }
    return lo;
  }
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

  setSong(song: SongContext): void {
    const iso = song.solved?.iso ?? null;
    if (iso === this.iso) return;
    this.iso = iso;
    this.table = null;
    const center = iso && (this.kind === 'address' ? iso.address : iso.loopCenter);
    if (!iso || !center) return;
    const ref = referenceOrbit(center, iso.lock.c, this.kind === 'address' ? iso.contour.length + 600 : 900);
    this.table = new SkipTable(ref.x, ref.y);
    this.prog.upload(ref.x, ref.y, ref.x.length, iso.lock.c);
  }

  private pose(iso: Isomorph, t: number | null): Pose {
    if (this.kind === 'address') return { log2Scale: -depthAt(iso, t ?? 0), rot: 0 };
    const cam = loopCamera(iso.loop!, iso.word.length, (t ?? 0) / (8 * iso.bar.slotSec), 1);
    return { log2Scale: LOOP_LOG2 + Math.log2(cam.scale), rot: cam.rot };
  }

  draw(p: DrawParams): void {
    const { iso, table } = this;
    if (!iso || !table) { this.frame = null; this.prog.clear(p); return; }
    const { log2Scale, rot } = this.pose(iso, p.fs.time);
    const reach = DeepProgram.reach(p);
    const k0 = table.skip(log2Scale + Math.log2(reach));
    const mag = 2 ** (table.log2A[k0] + log2Scale), a = table.argA[k0] + rot;
    this.frame = { log2Scale: log2Scale - Math.log2(p.view.zoom), skipped: k0, log2Offset: Math.log2(mag * reach) };
    this.prog.draw(p, {
      dr: mag * Math.cos(a), di: mag * Math.sin(a), start: k0, steps: k0, trap: 1e10, hue: 0.2 + p.hue, periodic: this.kind === 'loop',
    });
  }

  liveConstant(): [number, number] | null { return this.iso ? this.iso.lock.c : null; }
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
