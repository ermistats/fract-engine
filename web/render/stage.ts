/**
 * One element, one canvas, one render loop.
 *
 *   const stage = new Stage(element, { style: 'julia', palette: getPalette('tide') });
 *   stage.setTrack(solved, options);          // or stage.setLive(live) for a LiveEngine
 *   stage.clock = () => ({ time: audio.currentTime, playing: !audio.paused });
 *   stage.wake();                             // after play / pause / seek
 *   stage.dispose();
 *
 * It draws only when something changes. Adaptive styles draw drafts while anything moves: a slow GPU
 * first loses samples, then resolution, and one full-quality frame follows when the picture has been
 * still for settleDelayMs. It owns the context and rebuilds the renderer after a context loss.
 */
import { Motion, type C, type Moment, type MotionOptions, type Mover, type SolvedTrack } from '../engine.ts';
import type { LiveEngine } from '../live.ts';
import type { Palette } from '../palettes.ts';
import { DeepPilot } from './deepPilot.ts';
import {
  createRenderer, createTarget, releaseTarget, styleDef,
  type FractalRenderer, type FractalType, type RenderQuality, type RenderTarget, type StyleDef,
} from './registry.ts';
import type { DeepFrame } from './solved.ts';
import { frameFor, ViewController } from './view.ts';

/** Least resolution of a draft. */
const MIN_DRAFT = 0.5;

export interface StageOptions {
  style: FractalType;
  palette: Palette;
  /** Drag, wheel and pinch move the view. Default true. */
  interactive?: boolean;
  onFrame?: (s: StageSignal) => void;
  onError?: (message: string) => void;
}

/** What was drawn last. */
export interface StageSignal extends Moment {
  /** How deep it was, for the styles that zoom by themselves and for deep views. */
  deep: DeepFrame | null;
}

export class Stage {
  readonly view: ViewController;
  /** The view past what `view` can describe (Julia only). */
  readonly pilot: DeepPilot;
  /** Playback position. `time: null` shows the portrait. */
  clock: () => { time: number | null; playing: boolean } = () => ({ time: null, playing: false });

  private readonly host: HTMLElement;
  private readonly opts: StageOptions;
  private def: StyleDef;
  private canvas!: HTMLCanvasElement;
  private target: RenderTarget | null = null;
  private renderer: FractalRenderer | null = null;
  /** The track's, kept while live sound plays. */
  motion: Motion | null = null;
  private track: SolvedTrack | null = null;
  private live: LiveEngine | null = null;
  private offs: (() => void)[] = [];
  private offLive: (() => void) | null = null;

  private w = 1;
  private h = 1;
  private raf = 0;
  private last = 0;
  private lastChange = 0;
  private needsFull = true;
  private scale = 1;
  private lite = false;
  private avgDt = 1 / 60;
  /** Frames to wait before the next quality change, so its effect is in avgDt. */
  private hold = 0;
  /** Frame time at full quality when quality last started to drop. */
  private bestDt = 0;
  /** Frame time the environment imposes, seconds. */
  private pace = 0;
  private lost = false;
  private disposed = false;

  constructor(host: HTMLElement, opts: StageOptions) {
    this.host = host;
    this.opts = opts;
    this.def = styleDef(opts.style);
    this.view = new ViewController(this.def);
    this.view.bind(host);
    this.pilot = new DeepPilot(this.view);
    if (this.def.deep) this.pilot.reset();
    const ro = new ResizeObserver(([e]) => {
      this.w = Math.max(1, e.contentRect.width);
      this.h = Math.max(1, e.contentRect.height);
      this.wake();
    });
    ro.observe(host);
    this.offs.push(() => ro.disconnect());
    if (opts.interactive ?? true) this.offs.push(this.view.attach(host, () => this.wake()));
    const r = host.getBoundingClientRect();
    this.w = Math.max(1, r.width);
    this.h = Math.max(1, r.height);
    this.mount();
  }

  get style(): FractalType { return this.def.key; }
  get palette(): Palette { return this.opts.palette; }

  /** Draw a track. */
  setTrack(track: SolvedTrack, options: MotionOptions): void {
    this.setLive(null);
    this.track = track;
    this.pilot.setSymbols(track.iso.contour);
    this.motion = new Motion(track.iso, options);
    this.motion.snap(this.clock().time);
    this.renderer?.setTrack(track);
    this.wake();
  }

  /** Follow live sound; the last track's portrait stays until the first snapshot. Null goes back to it. */
  setLive(engine: LiveEngine | null): void {
    this.offLive?.();
    this.offLive = null;
    this.live = engine;
    if (!engine) return;
    this.motion?.snap(null);
    this.renderer?.setTrack(null);
    this.wake();
    this.offLive = engine.subscribe(() => this.schedule());
  }
  /** What moves the picture now. */
  private get mover(): Mover | null { return this.live?.snapshot ? this.live.meter : this.motion; }
  private get c(): C | null { return this.mover?.now?.c ?? null; }

  setStyle(style: FractalType): void {
    if (style === this.def.key) return;
    this.unmount();
    this.home();
    this.def = styleDef(style);
    this.view.panLimit = 3;
    this.view.configure(this.def);
    if (this.def.deep) this.pilot.reset();
    this.mount();
    this.wake();
  }

  setPalette(p: Palette): void {
    this.opts.palette = p;
    this.wake();
  }

  /** Back to the home view at once, from any depth. */
  home(): void {
    this.pilot.drop();
    if (this.def.deep) this.pilot.reset();
    this.view.set({ x: 0, y: 0, zoom: 1, rot: 0 });
  }

  /**
   * Zoom about the centre: 1 in, −1 out. Julia keeps going until zoomEnd(), aiming for the nearest
   * point of the set on the way in; the others take one step.
   */
  zoomStart(dir: 1 | -1): void {
    if (this.def.deep) this.pilot.press(dir, this.c);
    else this.view.zoomAt(1.6 ** dir, 0, 0, true);
    this.wake();
  }
  zoomEnd(): void { this.pilot.release(); this.wake(); }

  /** Something the picture depends on changed: draw again. */
  wake(): void {
    this.lastChange = performance.now();
    this.needsFull = true;
    this.schedule();
  }

  /** One finished full-quality frame as a data URL. */
  snapshot(type = 'image/png'): string {
    this.draw('full');
    return this.canvas.toDataURL(type);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.offLive?.();
    for (const off of this.offs) off();
    this.unmount();
  }

  // ─── canvas and renderer ────────────────────────────────────────────────────

  private mount(): void {
    // a canvas whose WebGL context was released cannot be reused: one canvas per style
    this.canvas = document.createElement('canvas');
    this.canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block';
    this.host.prepend(this.canvas);
    this.target = createTarget(this.canvas, this.def.tech);
    this.canvas.addEventListener('webglcontextlost', this.onLost);
    this.canvas.addEventListener('webglcontextrestored', this.onRestored);
    this.renderer = this.target && createRenderer(this.def, this.target);
    this.renderer?.setTrack(this.live ? null : this.track);
    if (!this.renderer) this.opts.onError?.(`${this.def.label} needs ${this.def.tech === 'webgl2' ? 'WebGL2' : 'a 2D canvas'}.`);
  }

  private unmount(): void {
    this.renderer?.dispose();
    this.renderer = null;
    if (this.target) releaseTarget(this.target);
    this.target = null;
    this.canvas.removeEventListener('webglcontextlost', this.onLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onRestored);
    this.canvas.remove();
  }

  private onLost = (e: Event) => { e.preventDefault(); this.lost = true; };
  private onRestored = () => {
    this.renderer?.dispose();
    this.renderer = this.target && createRenderer(this.def, this.target);
    this.renderer?.setTrack(this.live ? null : this.track);
    this.lost = false;
    this.wake();
  };

  // ─── loop ───────────────────────────────────────────────────────────────────

  private schedule(): void {
    if (!this.raf && !this.disposed) this.raf = requestAnimationFrame(this.frame);
  }

  private frame = (now: number) => {
    this.raf = 0;
    const { mover } = this;
    if (!mover || this.disposed) return;
    const dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 1 / 60;
    this.last = now;
    const { time, playing } = this.live ? { time: null, playing: this.live.sounding } : this.clock();
    const easing = mover.update(dt, time, playing);
    let viewMoving = this.view.step(dt) || this.view.interacting;
    if (this.def.deep && this.pilot.step(dt, this.c)) viewMoving = true;
    if (viewMoving) this.lastChange = now;

    if (easing || viewMoving) {
      this.adapt(dt);
      this.draw('draft');
      this.needsFull = true;
      this.schedule();
    } else if (this.needsFull) {
      this.needsFull = now - this.lastChange < (this.def.settleDelayMs ?? 0);
      this.draw(this.needsFull ? 'draft' : 'full');
      if (this.needsFull) this.schedule();
    }
  };

  /**
   * Trade quality for speed while frames are late: first samples, then resolution, one step at a
   * time. If the cheapest draft is no faster than the best one, the pace is not ours (a 30 Hz
   * display, power saving, a busy machine): remember it, go back to full quality and only react to
   * frames that are late by that measure.
   */
  private adapt(dt: number): void {
    this.avgDt = this.avgDt * 0.85 + dt * 0.15;
    if (!this.def.adaptive || --this.hold > 0) return;
    const late = Math.max(0.024, this.pace * 1.25), early = Math.max(0.0175, this.pace * 1.08);
    if (this.avgDt > late) {
      if (!this.lite && this.scale === 1) this.bestDt = this.avgDt;
      if (!this.lite) this.lite = true;
      else if (this.scale > MIN_DRAFT) this.scale = Math.max(MIN_DRAFT, this.scale * 0.8);
      else if (this.avgDt > this.bestDt * 0.85) { this.pace = this.avgDt; this.lite = false; this.scale = 1; }
      else return;
      this.hold = 14;
    } else if (this.avgDt < early && (this.scale < 1 || this.lite)) {
      if (this.scale < 1) this.scale = Math.min(1, this.scale * 1.12); else this.lite = false;
      this.hold = 30;
    }
  }

  private draw(quality: RenderQuality): void {
    const { renderer: r, canvas, w, h } = this, now = this.mover?.now;
    if (!r || !now || this.lost) return;
    const full = quality === 'full';
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    // quantised, so the backing store is not reallocated on every step
    const res = this.def.adaptive && !full ? Math.round(dpr * this.scale * 20) / 20 : dpr;
    const W = Math.max(1, Math.round(w * res)), H = Math.max(1, Math.round(h * res));
    if (canvas.width !== W) canvas.width = W;
    if (canvas.height !== H) canvas.height = H;
    const used = W / w;
    try {
      r.draw({
        now, palette: this.opts.palette, view: this.view.state, width: W, height: H, frame: frameFor(W, H),
        dpr: used, pxScale: dpr / used, hue: now.phase * 0.004, quality, lite: !full && this.lite, deep: this.pilot.deep,
      });
    } catch (err) {
      console.error(`[${this.def.key}] draw failed`, err);
      this.opts.onError?.(`${this.def.label} stopped drawing.`);
      this.renderer = null;
      return;
    }
    this.opts.onFrame?.({ ...now, deep: r.deepFrame?.() ?? null });
  }
}
