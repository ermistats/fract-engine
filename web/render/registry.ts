/**
 * The four renderers, and the contract with their host (./stage.ts).
 *
 * - create() gets a canvas with its context. The host owns the context: a renderer never loses it and
 *   does not listen to its events. After a loss the host disposes, creates and calls setTrack() again.
 * - setTrack() runs before the first draw and on every track, with null for live sound.
 * - draw() paints a whole frame. The world's origin is at (frame.cx, frame.cy) and one world unit is
 *   frame.half pixels at zoom 1. Same inputs, same picture.
 */
import type { DeepView, Moment, SolvedTrack } from '../engine.ts';
import type { Palette } from '../palettes.ts';
import { DeepProgram } from './deepProgram.ts';
import { DRAGON_STYLE } from './dragonStyle.ts';
import { JULIA_MAX_ZOOM, JuliaProgram } from './julia.ts';
import { ADDRESS_STYLE, EPS, LOOP_STYLE, type DeepFrame } from './solved.ts';
import type { ViewFrame, ViewState } from './view.ts';

export type FractalType = 'julia' | 'loop' | 'address' | 'dragon';
export type RenderQuality = 'draft' | 'full';

export interface GLTarget { tech: 'webgl2'; canvas: HTMLCanvasElement; gl: WebGL2RenderingContext }
export interface Canvas2DTarget { tech: 'canvas2d'; canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D }
export type RenderTarget = GLTarget | Canvas2DTarget;

export interface DrawParams {
  now: Moment;
  palette: Palette;
  view: ViewState;
  /** Backing store, px. */
  width: number;
  height: number;
  frame: ViewFrame;
  /** Backing px per CSS px, and display px per backing px (over 1 in reduced drafts). */
  dpr: number;
  pxScale: number;
  /** Slow drift of the palette. */
  hue: number;
  /** 'draft' while anything moves. `lite` asks for even less. */
  quality: RenderQuality;
  lite: boolean;
  /** Set when the view is deeper than `view` can say: `view` is then relative to it. */
  deep: DeepView | null;
}

export interface FractalRenderer {
  /** Styles marked `solved` draw nothing without one. */
  setTrack(track: SolvedTrack | null): void;
  draw(p: DrawParams): void;
  /** How deep the last frame was. */
  deepFrame?(): DeepFrame | null;
  /** Idempotent. */
  dispose(): void;
}

export interface StyleImpl<T extends RenderTarget = RenderTarget> {
  create(target: T): FractalRenderer;
  maxZoom: number;
  minZoom?: number;
  /** Draws `view.rot`. */
  rotatable?: boolean;
  /** Draws DrawParams.deep, so the host may zoom without limit. */
  deep?: boolean;
  /** Worth drawing at a lower resolution while it moves. */
  adaptive?: boolean;
  /** Stillness before the full-quality frame, ms. */
  settleDelayMs?: number;
}

export interface StyleDef extends StyleImpl {
  key: FractalType;
  label: string;
  blurb: string;
  tech: RenderTarget['tech'];
  /** Needs a whole track: cannot draw live sound. */
  solved: boolean;
}

/** Plain float32 near the surface, perturbation once the host hands over a DeepView. */
const JULIA_STYLE: StyleImpl<GLTarget> = {
  maxZoom: JULIA_MAX_ZOOM,
  deep: true,
  rotatable: true,
  adaptive: true,
  settleDelayMs: 140,
  create({ gl }) {
    const plain = new JuliaProgram(gl);
    let program: DeepProgram | null = null;
    let frame: DeepFrame | null = null;
    return {
      setTrack() { /* c and the sound are all it needs */ },
      draw(p) {
        const { deep, now } = p;
        frame = null;
        if (!deep) { plain.draw(p); return; }
        // the view follows c before it is drawn, so it stays on its detail
        deep.follow(now.c);
        program ??= new DeepProgram(gl, 'julia deep');
        const reach = DeepProgram.reach(p), { orbit, d: [dr, di], start, trap } = deep.reference(reach, EPS, DeepProgram.iterations(p));
        program.upload(orbit, now.c);
        program.draw(p, { dr, di, start: 0, steps: start, trap, hue: now.hue + p.hue });
        frame = { log2Scale: deep.log2Scale - Math.log2(p.view.zoom), skipped: start, log2Offset: Math.log2(Math.hypot(dr, di) * reach) };
      },
      deepFrame: () => frame,
      dispose() { program?.dispose(); plain.dispose(); },
    };
  },
};

const define = <T extends RenderTarget>(key: FractalType, label: string, blurb: string, tech: T['tech'], impl: StyleImpl<T>): StyleDef =>
  ({ ...impl, create: t => impl.create(t as T), key, label, blurb, tech, solved: key !== 'julia' });

/** In the order of the menu. */
export const STYLE_LIST: readonly StyleDef[] = [
  define('julia', 'Julia', 'The song’s own Julia set, z → z² + c', 'webgl2', JULIA_STYLE),
  define('loop', 'Loop', 'One bar of rhythm as a zoom that never ends', 'webgl2', LOOP_STYLE),
  define('address', 'Address', 'A dive to the one point that spells the track', 'webgl2', ADDRESS_STYLE),
  define('dragon', 'Dragon', 'The whole track folded into the plane', 'canvas2d', DRAGON_STYLE),
];

export const isFractalType = (v: unknown): v is FractalType => STYLE_LIST.some(s => s.key === v);
export const styleDef = (key: FractalType): StyleDef => STYLE_LIST.find(s => s.key === key)!;

/** The context a style needs, or null when the browser has none. */
export function createTarget(canvas: HTMLCanvasElement, tech: RenderTarget['tech']): RenderTarget | null {
  if (tech === 'canvas2d') {
    const ctx = canvas.getContext('2d', { alpha: false });
    return ctx && { tech, canvas, ctx };
  }
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false, premultipliedAlpha: false, powerPreference: 'high-performance' });
  return gl && { tech, canvas, gl };
}

/** Browsers cap the number of live contexts: give this one back. */
export function releaseTarget(t: RenderTarget): void {
  if (t.tech === 'canvas2d') t.canvas.width = t.canvas.height = 1;
  else if (!t.gl.isContextLost()) t.gl.getExtension('WEBGL_lose_context')?.loseContext();
}

/** Null when it cannot draw here. */
export function createRenderer(def: StyleDef, target: RenderTarget): FractalRenderer | null {
  try { return def.create(target); } catch (err) { console.error(`[${def.key}]`, err); return null; }
}
