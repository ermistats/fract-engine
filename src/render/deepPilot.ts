/**
 * Flying a DeepView with an ordinary ViewController.
 *
 * Past ENTER the controller stops describing the whole picture. Each frame, whatever panning and
 * zooming it has accumulated is folded into the DeepView and the controller is re-charted to
 * {0, 0, 1}, so gestures, easing and anchors work in numbers near 1 at any depth. Coming back up, the
 * two are merged again; if following c has turned the view, it eases back upright.
 *
 * dive() is the other way in: aim at the nearest point of J, settle on it exactly (DeepView.snap) and
 * fall, faster the longer it is held. The symbols the path continues with come from the track.
 */
import type { C } from '../dynamics/complex.ts';
import { DeepView, MAX_REACH } from '../dynamics/deepView.ts';
import { JULIA_SCALE } from './julia.ts';
import type { ViewController } from './view.ts';

const ENTER = 8;
const LEAVE = 6;
/** Octaves a second when a dive starts, how fast that grows, and at most (≈ 1000× a second). */
const RATE0 = 1.6, RATE_GAIN = 1.8, RATE_MAX = 10;
/** A tap still zooms this many octaves. */
const TAP = 1;

export class DeepPilot {
  deep: DeepView | null = null;
  private readonly view: ViewController;
  private symbols: () => number = () => (Math.random() < 0.5 ? 0 : 1);
  private dir: 1 | -1 | 0 = 0;
  private held = false;
  private time = 0;
  private gained = 0;
  /** The dive has a point of J to settle on. */
  private found = false;
  /** Offset of the point aimed at from the view centre, world units; null once there. */
  private aim: { x: number; y: number } | null = null;

  constructor(view: ViewController) { this.view = view; }

  /** Continue dives with these symbols, over and over (a track's contour). */
  setSymbols(word: readonly number[]): void {
    let i = 0;
    if (word.length) this.symbols = () => word[i++ % word.length];
    if (this.deep) this.deep.nextSymbol = this.symbols;
  }

  /** Magnification of the view against the home view, log₂. */
  get log2Zoom(): number {
    return Math.log2(this.view.state.zoom) + (this.deep ? Math.log2(JULIA_SCALE) - this.deep.log2Scale : 0);
  }

  get flying(): boolean { return this.dir !== 0; }

  /** Start zooming in (1) or out (−1); keeps going, faster and faster, until release(). */
  press(dir: 1 | -1, c: C | null): void {
    this.dir = dir;
    this.held = true;
    this.time = this.gained = 0;
    this.aim = null;
    if (dir < 0 || !c) return;
    if (!this.deep) this.enter(c);
    this.fold();
    if (this.deep!.onSet) return;
    // what is in the picture first; from an empty one, the nearest thing outside it
    const p = this.deep!.nearest() ?? this.deep!.nearest(6) ?? this.deep!.nearest(MAX_REACH);
    if (p) this.aim = { x: p[0], y: -p[1] };
    this.found = p !== null;
  }
  release(): void { this.held = false; }

  /** Forget the depth (another style or track). The controller is left as it is. */
  drop(): void {
    this.deep = null;
    this.dir = 0;
    this.aim = null;
  }

  /** Once a frame, after view.step() and before drawing. True while it is moving by itself. */
  step(dt: number, c: C | null): boolean {
    const flying = this.fly(dt);
    if (!c) return flying;
    if (!this.deep && this.view.state.zoom >= ENTER) this.enter(c);
    if (this.deep) {
      this.fold();
      if (this.aim === null && this.dir > 0 && this.found) this.deep.snap();
      if (this.dir <= 0 && this.log2Zoom < Math.log2(LEAVE)) this.leave();
    }
    return flying;
  }

  private fly(dt: number): boolean {
    if (!this.dir) return false;
    this.time += dt;
    if (this.dir < 0 && this.log2Zoom <= 0) { this.dir = 0; return false; }
    let dx = 0, dy = 0;
    if (this.aim) {
      const k = Math.hypot(this.aim.x, this.aim.y) < 0.004 ? 1 : 1 - Math.exp(-11 * dt);
      dx = this.aim.x * k;
      dy = this.aim.y * k;
      this.aim = k === 1 ? null : { x: this.aim.x - dx, y: this.aim.y - dy };
    }
    const rate = Math.min(RATE_MAX, RATE0 + RATE_GAIN * this.time);
    let step = rate * dt;
    if (this.dir < 0) step = Math.min(step, Math.max(0, this.log2Zoom));
    const zoom = 2 ** (this.dir * step);
    if (this.dir < 0 && !this.deep) {
      // near the surface, drift home so that zoom 1 is the home view
      const { x, y, zoom: z } = this.view.state, k = z > 1.0001 ? (z * zoom - 1) / (z - 1) - 1 : -1;
      dx = x * k;
      dy = y * k;
    }
    this.view.nudge(dx, dy, zoom);
    if (this.aim) this.aim = { x: this.aim.x * zoom, y: this.aim.y * zoom };
    this.gained += step;
    if (!this.held && this.gained >= TAP && !this.aim) this.dir = 0;
    return true;
  }

  private enter(c: C): void {
    const s = this.view.state;
    this.deep = new DeepView([s.x * JULIA_SCALE, -s.y * JULIA_SCALE], JULIA_SCALE / s.zoom, c, this.symbols);
    this.view.rechart(s.x, s.y, s.zoom);
    this.limits();
  }

  /** Hand the controller's motion to the deep view. */
  private fold(): void {
    const { x, y, zoom } = this.view.state;
    if (x === 0 && y === 0 && zoom === 1) return;
    this.deep!.apply(x, -y, zoom);
    this.view.rechart(x, y, zoom);
    this.limits();
  }

  private limits(): void {
    const v = this.view;
    v.panLimit = Infinity;
    v.minZoom = 2 ** Math.max(-60, -this.log2Zoom - 1);
    v.maxZoom = 2 ** Math.min(60, this.deep!.headroom);
  }

  /** Back to plain coordinates. */
  private leave(): void {
    const d = this.deep!, [re, im] = d.center, zoom = JULIA_SCALE / 2 ** d.log2Scale, turn = Math.atan2(Math.sin(d.angle), Math.cos(d.angle));
    this.deep = null;
    // undo the chart: p = centre + R(turn)·q / zoom, in y-down world units
    this.view.rechart(0, 0, 1 / zoom, turn);
    this.view.rechart(-re / JULIA_SCALE, im / JULIA_SCALE, 1);
    this.reset();
  }

  /** Limits of the plain view. */
  reset(): void {
    this.view.panLimit = 3;
    this.view.minZoom = 0.5;
    this.view.maxZoom = 1e6;
  }
}
