/**
 * Stage: the reference host for the real-time renderers. One element, one canvas, one render loop.
 *
 *   const stage = new Stage(element, { style: 'julia', palette: getPalette('tide') });
 *   stage.setTrack(analysis);                 // or stage.setLive(live) for a LiveEngine
 *   stage.clock = () => ({ time: audio.currentTime, playing: !audio.paused });
 *   stage.wake();                             // after play / pause / seek
 *   stage.dispose();
 *
 * It draws only when something changes. Adaptive styles draw drafts while anything moves: a slow GPU
 * first loses samples, then resolution (never under minDraftScale), and one full-quality frame
 * follows when the picture has been still for settleDelayMs. Progressive renderers get frames for as
 * long as they ask. It owns the context and rebuilds the renderer after a context loss.
 */
import type { LiveEngine } from '../audio/live.ts';
import type { Palette } from '../core/palettes.ts';
import type { Analysis, FractalType } from '../core/types.ts';
import { DeepPilot } from './deepPilot.ts';
import { FrameState, LiveFrameState } from './frameState.ts';
import type { JuliaSignature } from './julia.ts';
import type { DeepFrame } from './solved.ts';
import { subscribeJuliaCalmQuiet } from './julia.ts';
import {
  createRenderer, createTarget, releaseTarget, songContext, styleDef,
  type FractalRenderer, type RenderQuality, type RenderTarget, type SolvedTrack, type StyleDef,
} from './registry.ts';
import { frameFor, NO_INSETS, ViewController } from './view.ts';

export interface StageOptions {
  style: FractalType;
  palette: Palette;
  /** Drag, wheel and pinch move the view. Default true. */
  interactive?: boolean;
  onFrame?: (s: StageSignal) => void;
  onError?: (message: string) => void;
}

export interface StageSignal {
  amp: number;
  freq: number;
  tex: number;
  pulse: number;
  time: number | null;
  /** Julia's constant, when the style has one. */
  c: [number, number] | null;
  /** Set by the styles that zoom by themselves. */
  deep: DeepFrame | null;
}

export class Stage {
  readonly view: ViewController;
  /** The view past what `view` can describe (Julia only). */
  readonly pilot: DeepPilot;
  /** Julia's constant as last drawn. */
  private c: [number, number] | null = null;
  /** Playback position. `time: null` shows the portrait. */
  clock: () => { time: number | null; playing: boolean } = () => ({ time: null, playing: false });

  private readonly host: HTMLElement;
  private readonly opts: StageOptions;
  private def: StyleDef;
  private canvas!: HTMLCanvasElement;
  private target: RenderTarget | null = null;
  private renderer: FractalRenderer | null = null;
  private fs: FrameState | null = null;
  private analysis: Analysis | null = null;
  private signature: JuliaSignature | null = null;
  private solved: SolvedTrack | null = null;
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
    this.view = new ViewController({ maxZoom: this.def.maxZoom, minZoom: this.def.minZoom, interaction: this.def.interaction });
    this.view.bind(host);
    this.pilot = new DeepPilot(this.view);
    if (this.def.deep) this.pilot.reset();
    this.view.rotatable = this.def.rotatable;
    const ro = new ResizeObserver(([e]) => {
      this.w = Math.max(1, e.contentRect.width);
      this.h = Math.max(1, e.contentRect.height);
      this.wake();
    });
    ro.observe(host);
    this.offs.push(() => ro.disconnect(), subscribeJuliaCalmQuiet(() => this.wake()));
    if (opts.interactive ?? true) this.offs.push(this.view.attach(host, () => this.wake()));
    const r = host.getBoundingClientRect();
    this.w = Math.max(1, r.width);
    this.h = Math.max(1, r.height);
    this.mount();
  }

  get style(): FractalType { return this.def.key; }
  get palette(): Palette { return this.opts.palette; }

  /**
   * Draw a finished track. `solved` is what Loop, Address and Dragon draw; `signature` replaces the
   * styled θ and r of Julia and Sculpture (see isomorphSignature).
   */
  setTrack(analysis: Analysis, { signature = null, solved = null }: { signature?: JuliaSignature | null; solved?: SolvedTrack | null } = {}): void {
    this.setLive(null);
    this.analysis = analysis;
    this.signature = signature;
    this.solved = solved;
    if (solved) this.pilot.setSymbols(solved.iso.contour);
    this.fs = new FrameState(analysis);
    this.fs.snap(this.clock().time);
    this.feed(false);
    this.wake();
  }

  /** Follow live sound; `fallback` is drawn until the first snapshot. Null goes back to the track. */
  setLive(engine: LiveEngine | null, fallback?: Analysis): void {
    this.offLive?.();
    this.offLive = null;
    this.live = engine;
    if (!engine) return;
    const start = () => {
      const a = engine.snapshot ?? fallback;
      if (!a || this.fs instanceof LiveFrameState) return;
      this.analysis = a;
      this.signature = null;
      this.solved = null;
      this.fs = new LiveFrameState(engine, a);
      this.feed(true);
    };
    this.fs = null;
    start();
    this.offLive = engine.subscribe(() => { start(); this.schedule(); });
  }

  setStyle(style: FractalType): void {
    if (style === this.def.key) return;
    this.unmount();
    this.home();
    this.def = styleDef(style);
    const { minZoom, maxZoom, interaction, rotatable, deep } = this.def;
    this.view.panLimit = 3;
    this.view.configure({ minZoom, maxZoom, interaction, rotatable });
    if (deep) this.pilot.reset();
    this.mount();
    this.feed(!!this.live);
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
    this.draw('full', true);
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
    this.target = createTarget(this.canvas, this.def.tech, { shared: false });
    this.canvas.addEventListener('webglcontextlost', this.onLost);
    this.canvas.addEventListener('webglcontextrestored', this.onRestored);
    this.renderer = this.target && createRenderer(this.def, this.target);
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
    this.lost = false;
    this.feed(!!this.live);
    this.wake();
  };

  /** Hand the current analysis to the renderer. */
  private feed(live: boolean): void {
    if (!this.analysis || !this.renderer) return;
    const ctx = songContext(this.analysis);
    this.renderer.setSong({ ...ctx, signature: this.signature ?? ctx.signature, live, solved: this.solved });
  }

  // ─── loop ───────────────────────────────────────────────────────────────────

  private schedule(): void {
    if (!this.raf && !this.disposed) this.raf = requestAnimationFrame(this.frame);
  }

  private frame = (now: number) => {
    this.raf = 0;
    const fs = this.fs;
    if (!fs || this.disposed) return;
    const dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 1 / 60;
    this.last = now;
    if (fs instanceof LiveFrameState && fs.sync()) {
      this.analysis = fs.analysis;
      this.feed(true);
      this.needsFull = true;
    }
    const { time, playing } = this.clock();
    const easing = fs.update(dt, time, playing);
    let viewMoving = this.view.step(dt) || this.view.interacting;
    if (this.def.deep && this.pilot.step(dt, this.c)) viewMoving = true;
    if (viewMoving) this.lastChange = now;

    if (easing || viewMoving) {
      this.adapt(dt);
      this.draw('draft');
      this.needsFull = true;
      this.schedule();
    } else if (this.needsFull) {
      if (now - this.lastChange < this.def.settleDelayMs) this.draw('draft');
      else this.needsFull = this.draw('full');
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
      else if (this.scale > this.def.minDraftScale) this.scale = Math.max(this.def.minDraftScale, this.scale * 0.8);
      else if (this.avgDt > this.bestDt * 0.85) { this.pace = this.avgDt; this.lite = false; this.scale = 1; }
      else return;
      this.hold = 14;
    } else if (this.avgDt < early && (this.scale < 1 || this.lite)) {
      if (this.scale < 1) this.scale = Math.min(1, this.scale * 1.12); else this.lite = false;
      this.hold = 30;
    }
  }

  /** Returns true when the renderer wants another frame. */
  private draw(quality: RenderQuality, still = false): boolean {
    const { renderer: r, fs, canvas, w, h } = this;
    if (!r || !fs || this.lost) return false;
    const full = quality === 'full';
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    // quantised, so the backing store is not reallocated on every step
    const res = this.def.adaptive && !full ? Math.round(dpr * this.scale * 20) / 20 : dpr;
    const W = Math.max(1, Math.round(w * res)), H = Math.max(1, Math.round(h * res));
    if (canvas.width !== W) canvas.width = W;
    if (canvas.height !== H) canvas.height = H;
    const used = W / w;
    let more: boolean | void;
    try {
      more = r.draw({
        fs, palette: this.opts.palette, view: this.view.state, width: W, height: H, frame: frameFor(W, H, NO_INSETS, used),
        dpr: used, pxScale: dpr / used, hue: fs.phase * 0.004, quality, lite: !full && this.lite, still, purpose: 'view', deep: this.pilot.deep,
      });
    } catch (err) {
      console.error(`[${this.def.key}] draw failed`, err);
      this.opts.onError?.(`${this.def.label} stopped drawing.`);
      this.renderer = null;
      return false;
    }
    this.c = r.liveConstant?.() ?? null;
    this.opts.onFrame?.({ amp: fs.amp, freq: fs.freq, tex: fs.tex, pulse: fs.pulse, time: fs.time, c: this.c, deep: r.deepFrame?.() ?? null });
    return more === true;
  }
}
