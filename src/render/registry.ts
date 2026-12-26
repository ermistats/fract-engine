/**
 * Style registry: the ten real-time renderers and the contract between a renderer and its host.
 * `Stage` (./stage.ts) is the reference host. Adding a style = one file exporting a StyleImpl, one
 * entry in STYLE_LIST, and the key in FractalType (core/types.ts).
 *
 * 1. CONSTRUCTION. create(target) receives a canvas whose context already exists:
 *      { tech: 'webgl2',   canvas, gl,  shared }   alpha / antialias / depth / stencil off
 *      { tech: 'canvas2d', canvas, ctx, shared }   alpha off
 *    and returns a FractalRenderer, or null if it cannot work here. The HOST OWNS THE CONTEXT: a
 *    renderer never loses it, never listens to its events, and assumes nothing about GL state on
 *    entry (another renderer may have drawn in between when `shared`). It leaves the default
 *    framebuffer bound with blending, depth and scissor off (glquad.beginFrame helps).
 *
 * 2. PER-TRACK SETUP. setSong({ analysis, signature, profile }) runs before the first draw and on
 *    every track change; one instance may draw many tracks. Synchronous, tens of ms at most.
 *
 * 3. DRAW. draw(p) paints one complete frame of p.width × p.height backing px. World origin is at
 *    (frame.cx, frame.cy) and one world unit is frame.half px at zoom 1. p.pxScale ≥ 1 is display px
 *    per backing px (reduced-resolution drafts), so line widths are multiplied by it.
 *      p.fs       smoothed audio state. fs.time === null is the PORTRAIT (the track's means). Use
 *                 amp / freq / tex as z = (value − mean) / spread, fs.pulse for beats, fs.phase for
 *                 slow motion (it only advances while playing).
 *      p.quality  'draft' while anything moves, 'full' for the still frame; p.lite asks for less;
 *                 p.still means this one call must leave a finished image.
 *    Returning true requests another frame although nothing changed (progressive refinement); it
 *    must eventually return false. Same inputs, same picture.
 *
 * 4. SIZE. There is no resize callback: size-dependent buffers are re-allocated lazily in draw().
 *
 * 5. DISPOSE. dispose() is idempotent and safe after a context loss. After a restore the host calls
 *    dispose(), create() and setSong() again.
 *
 * 6. ORBIT (interaction 'orbit', 3D). view.x is yaw input (right-drag decreases it, unbounded),
 *    view.y pitch input in ±ORBIT_PITCH_LIMIT, view.zoom the dolly. HOME_VIEW is the 3/4 view.
 */
import type { Analysis, FractalType } from '../core/types.ts';
import type { Palette } from '../core/palettes.ts';
import { profileOf, type FrameState, type SongProfile } from './frameState.ts';
import {
  JULIA_GPU_MAX_ZOOM, JULIA_MAX_ZOOM, JuliaRenderer, deepIterationsFor, juliaC, juliaSignature,
  type JuliaParams, type JuliaSignature, type RenderQuality,
} from './julia.ts';
import { JuliaDeep } from './juliaDeep.ts';
import { deepSupported } from './juliaDeepPool.ts';
import { TreeRenderer } from './tree.ts';
import { WalkRenderer } from './walk.ts';
import type { ViewFrame, ViewInteraction, ViewState } from './view.ts';
import { FLAME_STYLE } from './flame.ts';
import { NEWTON_STYLE } from './newton.ts';
import { LYAPUNOV_STYLE } from './lyapunov.ts';
import { QJULIA_STYLE } from './qjulia.ts';
import { ADDRESS_STYLE, LOOP_STYLE, type DeepFrame } from './solved.ts';
import { DRAGON_STYLE } from './dragonStyle.ts';
import type { Isomorph } from '../isomorph.ts';

export type { RenderQuality } from './julia.ts';
export type StyleTech = 'webgl2' | 'canvas2d';
export type StyleInteraction = ViewInteraction;
export type StyleDimension = '2d' | '3d';
export type RenderPurpose = 'view' | 'preview' | 'thumbnail';

// ─── targets ──────────────────────────────────────────────────────────────────

export interface GLTarget {
  tech: 'webgl2';
  canvas: HTMLCanvasElement;
  gl: WebGL2RenderingContext;
  /** Other styles' renderers draw on this context too (thumbnails, previews). */
  shared: boolean;
}

export interface Canvas2DTarget {
  tech: 'canvas2d';
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  shared: boolean;
}

export type RenderTarget = GLTarget | Canvas2DTarget;
type TargetOf<T extends StyleTech> = T extends 'webgl2' ? GLTarget : Canvas2DTarget;

// ─── the renderer contract ────────────────────────────────────────────────────

/** A solved track and its loudness / brightness in 2^order equal slices (slicesOf in cpu.ts). */
export interface SolvedTrack {
  iso: Isomorph;
  order: number;
  loud: Float32Array;
  bright: Float32Array;
}

/** Per-song inputs, given to setSong(). All fields are cached per Analysis (cheap to rebuild). */
export interface SongContext {
  analysis: Analysis;
  /** θ, r, hue, means and spreads: the song's Julia signature (also usable by other styles). */
  signature: JuliaSignature;
  /** Means, per-song spreads and the onset curve (see frameState.ts). */
  profile: SongProfile;
  /**
   * Live sound: this analysis is the newest snapshot of a continuing stream (a new one arrives
   * every 0.5 s, see audio/live.ts), not a new song. Keep eased state (don't snap or reset).
   */
  live?: boolean;
  /** Present for whole tracks that were solved. Styles marked `solved` draw nothing without it. */
  solved?: SolvedTrack | null;
}

export interface DrawParams {
  /** Smoothed audio state. fs.time === null → the portrait (song means). */
  fs: FrameState;
  palette: Palette;
  /** Pan / zoom view, or the orbit camera input for 'orbit' styles (see §8). */
  view: ViewState;
  /** Backing store size in px (already applied to the canvas). */
  width: number;
  height: number;
  /** Drawing frame in backing px (insets applied). */
  frame: ViewFrame;
  /** Backing px per CSS px for this draw (lower than devicePixelRatio for adaptive drafts). */
  dpr: number;
  /** Display device px per backing px (≥ 1; > 1 for reduced-resolution drafts). */
  pxScale: number;
  /** Palette drift (phase); add your own per-song offset. */
  hue: number;
  quality: RenderQuality;
  /** Slow GPU: cut cost (fewer iterations / steps, one sample per pixel). */
  lite: boolean;
  /** This call must leave a finished image (thumbnail / snapshot): no progressive refinement. */
  still: boolean;
  purpose: RenderPurpose;
}

export interface FractalRenderer {
  /** Called before the first draw and on every song change (instances are reused across songs). */
  setSong(song: SongContext): void;
  /** Paint one frame. Return true to be called again although nothing changed (refinement). */
  draw(p: DrawParams): boolean | void;
  /** The constant drawn last (Julia's c), for live readouts. */
  liveConstant?(): [number, number] | null;
  /** Depth of the last frame, for the styles that zoom by themselves. */
  deepFrame?(): DeepFrame | null;
  /** Free GL objects / buffers. Idempotent; safe after a context loss; never loses the context. */
  dispose(): void;
}

/** What a style's own file exports (runtime behaviour), see the header. */
export interface StyleImpl<T extends RenderTarget = RenderTarget> {
  create(target: T): FractalRenderer | null;
  maxZoom: number;
  minZoom?: number;
  /** Draws `view.rot`. Default false. */
  rotatable?: boolean;
  adaptive?: boolean;
  minDraftScale?: number;
  settleDelayMs?: number;
}

export interface StyleMeta {
  key: FractalType;
  label: string;
  noun: string;
  plural: string;
  blurb: string;
  dimension: StyleDimension;
  tech: StyleTech;
  interaction: StyleInteraction;
  /** Needs a solved whole track: cannot draw live sound. */
  solved?: boolean;
}

export interface StyleDef extends StyleMeta {
  create(target: RenderTarget): FractalRenderer | null;
  maxZoom: number;
  minZoom: number;
  rotatable: boolean;
  adaptive: boolean;
  minDraftScale: number;
  settleDelayMs: number;
}

function define<T extends StyleTech>(meta: StyleMeta & { tech: T }, impl: StyleImpl<TargetOf<T>>): StyleDef {
  return {
    ...meta,
    create(target) {
      if (target.tech !== meta.tech) throw new Error(`${meta.key} needs a ${meta.tech} target, got ${target.tech}`);
      return impl.create(target as TargetOf<T>);
    },
    maxZoom: impl.maxZoom,
    minZoom: impl.minZoom ?? 0.5,
    rotatable: impl.rotatable ?? false,
    adaptive: impl.adaptive ?? false,
    minDraftScale: impl.minDraftScale ?? 0.5,
    settleDelayMs: impl.settleDelayMs ?? 0,
  };
}

// ─── adapters for Julia, Tree and Walk ────────────────────────────────────────

/**
 * Julia: the GPU shader, plus deep zoom past float32 precision (render/juliaDeep.ts: float64 on a
 * pool of Web Workers, composited on this canvas). Deep mode only ever starts for the interactive
 * view (purpose 'view'): shared-canvas uses draw HOME_VIEW and never create workers.
 */
const JULIA_STYLE: StyleImpl<GLTarget> = {
  maxZoom: deepSupported() ? JULIA_MAX_ZOOM : JULIA_GPU_MAX_ZOOM,
  rotatable: true,
  adaptive: true,
  minDraftScale: 0.5,
  settleDelayMs: 140,
  create(target) {
    const r = JuliaRenderer.create(target.canvas, { hostManaged: true });
    if (!r) return null;
    let sig: JuliaSignature | null = null;
    let c: [number, number] | null = null;
    let deep: JuliaDeep | null = null;
    let deepBroken = false;
    return {
      setSong(song) { sig = song.signature; },
      draw(p) {
        const fs = p.fs;
        const s = sig ?? juliaSignature(fs.analysis);
        c = juliaC(s, { amp: fs.amp, freq: fs.freq, pulse: fs.pulse });
        const params: JuliaParams = {
          c, view: p.view, palette: p.palette, hue: s.hue + p.hue, pulse: fs.pulse, glow: fs.amp, detail: fs.tex,
          frame: p.frame, lite: p.lite, pxScale: p.pxScale,
        };
        if (p.purpose === 'view' && !deepBroken && p.view.zoom > 100 && deepSupported()) {
          if (!deep) {
            try { deep = new JuliaDeep(target.gl); } catch (err) { console.error(err); deepBroken = true; }
          }
          if (deep && deep.wants(p.view, p.frame, p.pxScale)) {
            return deep.draw({
              ...params, view: p.view, width: p.width, height: p.height, frame: p.frame, pxScale: p.pxScale,
              deviceDpr: p.dpr * p.pxScale, still: p.still,
              iter: deepIterationsFor(p.view.zoom),
              // the GPU image under unfinished areas near the hand-off: a cheap draft
              underlay: () => r.render({ ...params, lite: true }, p.width, p.height, 'draft'),
            });
          }
          if (deep?.failed) deepBroken = true;
        }
        deep?.idle();
        r.render(params, p.width, p.height, p.quality);
      },
      liveConstant: () => c,
      dispose: () => {
        deep?.dispose();
        deep = null;
        r.dispose();
      },
    };
  },
};

function canvas2dAdapter(make: () => TreeRenderer | WalkRenderer): StyleImpl<Canvas2DTarget>['create'] {
  return target => {
    const r = make();
    return {
      setSong() { /* both cache per Analysis */ },
      draw(p) {
        r.draw(target.ctx, {
          fs: p.fs, palette: p.palette, view: p.view, width: p.width, height: p.height, dpr: p.dpr, hue: p.hue, frame: p.frame,
        });
      },
      dispose() { /* nothing to free */ },
    };
  };
}

const TREE_STYLE: StyleImpl<Canvas2DTarget> = { maxZoom: 60, create: canvas2dAdapter(() => new TreeRenderer()) };
const WALK_STYLE: StyleImpl<Canvas2DTarget> = { maxZoom: 200, create: canvas2dAdapter(() => new WalkRenderer()) };

// ─── the registry ─────────────────────────────────────────────────────────────

/** Every style, in picker order (classics first). */
export const STYLE_LIST: readonly StyleDef[] = [
  define({
    key: 'julia', label: 'Julia', noun: 'Julia set', plural: 'Julia sets',
    blurb: 'The song’s own Julia set, z → z² + c', dimension: '2d', tech: 'webgl2', interaction: 'pan-zoom', 
  }, JULIA_STYLE),
  define({
    key: 'loop', label: 'Loop', noun: 'Endless zoom', plural: 'Endless zooms', solved: true,
    blurb: 'One bar of rhythm as a zoom that never ends', dimension: '2d', tech: 'webgl2', interaction: 'pan-zoom',
  }, LOOP_STYLE),
  define({
    key: 'address', label: 'Address', noun: 'Deep zoom', plural: 'Deep zooms', solved: true,
    blurb: 'A dive to the one point that spells the track', dimension: '2d', tech: 'webgl2', interaction: 'pan-zoom',
  }, ADDRESS_STYLE),
  define({
    key: 'dragon', label: 'Dragon', noun: 'Dragon curve', plural: 'Dragon curves', solved: true,
    blurb: 'The whole track folded into the plane', dimension: '2d', tech: 'canvas2d', interaction: 'pan-zoom',
  }, DRAGON_STYLE),
  define({
    key: 'tree', label: 'Tree', noun: 'Fractal tree', plural: 'Fractal trees',
    blurb: 'A branching tree grown from the song', dimension: '2d', tech: 'canvas2d', interaction: 'pan-zoom', 
  }, TREE_STYLE),
  define({
    key: 'walk', label: 'Walk', noun: 'Music walk', plural: 'Music walks',
    blurb: 'The whole song as one walked line', dimension: '2d', tech: 'canvas2d', interaction: 'pan-zoom', 
  }, WALK_STYLE),
  define({
    key: 'flame', label: 'Flame', noun: 'Fractal flame', plural: 'Fractal flames',
    blurb: 'A long exposure of a chaos game, soft density', dimension: '2d', tech: 'canvas2d', interaction: 'pan-zoom',
  }, FLAME_STYLE),
  define({
    key: 'newton', label: 'Newton', noun: 'Newton fractal', plural: 'Newton fractals',
    blurb: 'Newton’s method, one root per section of the song', dimension: '2d', tech: 'webgl2', interaction: 'pan-zoom',
  }, NEWTON_STYLE),
  define({
    key: 'lyapunov', label: 'Lyapunov', noun: 'Lyapunov fractal', plural: 'Lyapunov fractals',
    blurb: 'Order and chaos from one bar of the rhythm', dimension: '2d', tech: 'webgl2', interaction: 'pan-zoom',
  }, LYAPUNOV_STYLE),
  define({
    key: 'qjulia', label: 'Sculpture', noun: 'Julia sculpture', plural: 'Julia sculptures',
    blurb: 'A 3D slice of the song’s own 4D Julia set; drag to turn', dimension: '3d', tech: 'webgl2', interaction: 'orbit',
  }, QJULIA_STYLE),
];

export const STYLE_DEFS = Object.fromEntries(STYLE_LIST.map(d => [d.key, d])) as Record<FractalType, StyleDef>;
export const STYLE_KEYS: readonly FractalType[] = STYLE_LIST.map(d => d.key);

export function isFractalType(v: unknown): v is FractalType {
  return typeof v === 'string' && Object.prototype.hasOwnProperty.call(STYLE_DEFS, v);
}

export function styleDef(key: FractalType): StyleDef {
  return STYLE_DEFS[key] ?? STYLE_DEFS.julia;
}

/** The per-song inputs for setSong() (cached per Analysis by the helpers it calls). */
export function songContext(analysis: Analysis): SongContext {
  return { analysis, signature: juliaSignature(analysis), profile: profileOf(analysis) };
}

// ─── host helpers ─────────────────────────────────────────────────────────────

/** Attributes of every webgl2 context the hosts create. */
export function glAttributes(preserveDrawingBuffer: boolean): WebGLContextAttributes {
  return {
    antialias: false,
    alpha: false,
    depth: false,
    stencil: false,
    premultipliedAlpha: false,
    preserveDrawingBuffer,
    powerPreference: 'high-performance',
  };
}

/** Create the context a style needs on `canvas`, or null when the browser cannot. */
export function createTarget(
  canvas: HTMLCanvasElement,
  tech: StyleTech,
  opts: { shared: boolean; preserveDrawingBuffer?: boolean },
): RenderTarget | null {
  if (tech === 'webgl2') {
    const gl = canvas.getContext('webgl2', glAttributes(opts.preserveDrawingBuffer ?? false)) as WebGL2RenderingContext | null;
    return gl ? { tech, canvas, gl, shared: opts.shared } : null;
  }
  const ctx = canvas.getContext('2d', { alpha: false });
  return ctx ? { tech, canvas, ctx, shared: opts.shared } : null;
}

/** Release a target's context (browsers cap the number of live webgl contexts). */
export function releaseTarget(target: RenderTarget): void {
  if (target.tech === 'webgl2') {
    if (!target.gl.isContextLost()) target.gl.getExtension('WEBGL_lose_context')?.loseContext();
  } else {
    target.canvas.width = target.canvas.height = 1;
  }
}

/** Run create() safely: a throwing factory counts as "cannot draw here". */
export function createRenderer(def: StyleDef, target: RenderTarget): FractalRenderer | null {
  try {
    return def.create(target);
  } catch (err) {
    console.error(`[${def.key}] renderer could not be created`, err);
    return null;
  }
}
