/**
 * Deep zoom for the Julia style: past the GPU's float32 precision the picture is computed on the
 * CPU in float64 by a pool of Web Workers (juliaDeepPool.ts / juliaDeepKernel.ts) and shown through
 * a small WebGL compositor on the same canvas (so snapshots and recordings keep working).
 *
 *   const deep = new JuliaDeep(gl);                   // created lazily by the Julia adapter
 *   if (deep.wants(params, width, height, pxScale)) deep.draw(input) else deep.idle();
 *
 * Layers (all transformed to the current view on the GPU with an affine map computed in float64,
 * so pans / zooms / turns are instant even while nothing new has been computed):
 *   front   the last finished full-resolution image (any view, possibly an older c / palette)
 *   coarse  a finished quarter-resolution image (fast; used while the view moves at depth)
 *   cur     the full-resolution image being computed for the current view (partial, row bands
 *           appear centre-out as the workers return them)
 *   back    hidden work buffer: coarse renders and music refreshes land here and are swapped in
 *           only when complete (so a moving c never shows half-old / half-new bands)
 * Underneath: the GPU image near the hand-off (where float32 is still nearly right), the palette
 * background deeper down. Never a blank canvas.
 *
 * Scheduling:
 *  - the view changed and is still moving → coarse renders back to back;
 *  - the view is still (or the palette changed) → a 'view' render: coarse pass, then full res.
 *    This is what the progress bar (deepProgress.ts) reports;
 *  - same view, the music moved c / hue / pulse → a 'music' refresh into `back`, the next one starts
 *    as soon as one finishes (no bar). Paused → one last refresh with the settled values, then idle.
 */
import type { Palette } from '../core/palettes.ts';
import { setDeepProgress } from './deepProgress.ts';
import type { DeepTask } from './juliaDeepKernel.ts';
import { deepPool, type DeepBandResult } from './juliaDeepPool.ts';
import type { ViewFrame, ViewState } from './view.ts';

/** Complex half-extent of the frame's shorter side at zoom 1 (= JULIA_SCALE, kept local: no cycle). */
const SCALE = 1.55;

/**
 * Hand-off, in complex units per final device px: deep (CPU) below this, GPU above. float32 has
 * 2⁻²³ ≈ 1.19e-7 per unit at |z| ∈ [1, 2). Measured in headless Chrome (SwiftShader, IEEE float32)
 * near the boundary at |z| ≈ 1.2: the GPU image is clean at ≈ 3 representable values per device px
 * and breaks into 2×2 stair-steps by ≈ 1.6. 4e-7 (≈ 3.4 per px) hands off just before that:
 * zoom ≈ 5700 for a frame half-side of 680 device px (a laptop at dpr 2), ≈ 2600 at 1500 px,
 * ≈ 11000 at 350 px (a small window at dpr 1, where the GPU stays clean for longer).
 */
export const DEEP_PX = 4e-7;
/** Leave deep mode only above this (hysteresis: no flicker right at the threshold). */
const DEEP_PX_EXIT = DEEP_PX * 1.25;
/** Down to DEEP_PX / UNDERLAY_RANGE the GPU image is still a fair underlay for unfinished areas. */
const UNDERLAY_RANGE = 4;
/** Largest deep image (device px); bigger canvases render at reduced resolution. */
const MAX_PIXELS = 4.2e6;
/** Coarse pass: image px per device px. */
const COARSE = 0.25;
/** Target px per worker band (≈ 5–20 ms each on a laptop core: cancellation stays snappy). */
const BAND_PX = 12_000;
/** Music refreshes render at half resolution once a full-res frame took longer than this. */
const SLOW_MS = 300;

export interface DeepLook {
  c: [number, number];
  palette: Palette;
  hue: number;
  pulse: number;
  glow: number;
  detail: number;
}

export interface DeepDrawInput extends DeepLook {
  view: ViewState;
  /** Canvas backing size and drawing frame (backing px), as given to the style's draw(). */
  width: number;
  height: number;
  frame: ViewFrame;
  /** Final device px per backing px. */
  pxScale: number;
  /** Device px per CSS px (supersample deep frames on low-density screens). */
  deviceDpr: number;
  /** Iteration budget for the current zoom. */
  iter: number;
  /** A snapshot: always draw (the drawing buffer is not preserved between frames). */
  still: boolean;
  /** Draws the GPU image as an underlay (cheap draft). */
  underlay: () => void;
}

interface Geom {
  /** image size (px) */
  w: number;
  h: number;
  /** frame centre (image px, top-down) */
  cx: number;
  cy: number;
  /** complex units per image px */
  px: number;
  rot: number;
  re: number;
  im: number;
  /** image px per device px */
  scale: number;
}

interface Layer {
  tex: WebGLTexture | null;
  tw: number;
  th: number;
  geom: Geom | null;
  /** view key / palette key / music key the image was rendered for */
  viewKey: string;
  palKey: string;
  musicKey: string;
  complete: boolean;
}

type JobKind = 'view' | 'coarse' | 'music';

interface Job {
  id: number;
  kind: JobKind;
  phase: 'coarse' | 'full';
  layer: Layer;
  /** geometry of the pass being computed */
  geom: Geom;
  coarseGeom: Geom | null;
  fullGeom: Geom | null;
  /** the full pass is at the view's full resolution (its time is what `lastMs` reports) */
  fullAtStart: boolean;
  viewKey: string;
  palKey: string;
  musicKey: string;
  total: number;
  done: number;
  t0: number;
  /** template for the band tasks */
  base: Omit<DeepTask, 'y0' | 'y1' | 'w' | 'h' | 'cx' | 'cy' | 'px' | 'aa' | 'job'>;
}

const VERT = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

// Up to three layers, front to back, each mapped by g = [[a, b], [−b, a]]·s + off (s = canvas px,
// top-down). Output is premultiplied (uncovered texels are 0, so linear filtering stays exact).
const FRAG = `#version 300 es
precision highp float;
uniform vec2 u_res;
uniform int u_n;
uniform sampler2D u_t0, u_t1, u_t2;
uniform vec4 u_m0, u_m1, u_m2;
uniform vec2 u_s0, u_s1, u_s2;
out vec4 o;
vec4 layer(sampler2D t, vec4 m, vec2 sz, vec2 s) {
  vec2 g = vec2(m.x * s.x + m.y * s.y + m.z, -m.y * s.x + m.x * s.y + m.w);
  if (g.x < 0.0 || g.y < 0.0 || g.x > sz.x || g.y > sz.y) return vec4(0.0);
  return texture(t, g / sz);
}
void main() {
  vec2 s = vec2(gl_FragCoord.x, u_res.y - gl_FragCoord.y);
  vec4 acc = vec4(0.0);
  if (u_n > 0) acc += (1.0 - acc.a) * layer(u_t0, u_m0, u_s0, s);
  if (u_n > 1) acc += (1.0 - acc.a) * layer(u_t1, u_m1, u_s1, s);
  if (u_n > 2) acc += (1.0 - acc.a) * layer(u_t2, u_m2, u_s2, s);
  o = acc;
}
`;

const U = ['u_res', 'u_n', 'u_t0', 'u_t1', 'u_t2', 'u_m0', 'u_m1', 'u_m2', 'u_s0', 'u_s1', 'u_s2'] as const;

let jobSeq = 0;

const emptyLayer = (): Layer => ({ tex: null, tw: 0, th: 0, geom: null, viewKey: '', palKey: '', musicKey: '', complete: false });

function paletteKey(p: Palette): string {
  return `${p.id}|${p.bg.join(',')}|${p.stops.map(s => s.join(',')).join(';')}`;
}

export class JuliaDeep {
  private gl: WebGL2RenderingContext;
  private prog: WebGLProgram | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private buf: WebGLBuffer | null = null;
  private u = {} as Record<(typeof U)[number], WebGLUniformLocation | null>;
  private front = emptyLayer();
  private coarse = emptyLayer();
  private cur = emptyLayer();
  private back = emptyLayer();
  private job: Job | null = null;
  private inbox: DeepBandResult[] = [];
  private lastViewKey = '';
  private lastMs = 0;
  /** Finished full-resolution (or music) deep frames, for the progress store. */
  private frames = 0;
  private disposed = false;
  /** Currently past the hand-off (with hysteresis). */
  private deep = false;
  /** The pool failed / is unavailable: stay on the GPU. */
  failed = false;

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.init();
  }

  private init() {
    const gl = this.gl;
    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(s);
        gl.deleteShader(s);
        throw new Error(`Julia deep shader compile failed: ${log}`);
      }
      return s;
    };
    const vs = compile(gl.VERTEX_SHADER, VERT);
    const fs = compile(gl.FRAGMENT_SHADER, FRAG);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.bindAttribLocation(prog, 0, 'a_pos');
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(`Julia deep link failed: ${gl.getProgramInfoLog(prog)}`);
    this.prog = prog;
    for (const n of U) this.u[n] = gl.getUniformLocation(prog, n);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  /**
   * Whether this view should be drawn deep: complex units per device px below the hand-off
   * (with hysteresis), workers available.
   */
  wants(view: ViewState, frame: ViewFrame, pxScale: number): boolean {
    if (this.failed || this.disposed) return false;
    const pxDev = SCALE / (Math.max(1, frame.half * pxScale) * view.zoom);
    this.deep = this.deep ? pxDev < DEEP_PX_EXIT : pxDev < DEEP_PX;
    return this.deep;
  }

  /** Not deep (any more): stop work, free the images, withdraw from the progress store. */
  idle(): void {
    this.deep = false;
    this.drawnKey = '';
    if (this.job) this.cancel();
    if (this.front.tex || this.coarse.tex || this.cur.tex || this.back.tex) this.freeLayers();
    this.inbox.length = 0;
    this.lastViewKey = '';
    setDeepProgress(this, null);
  }

  /** Draw one frame. Returns true while work is pending (the host should keep calling). */
  draw(p: DeepDrawInput): boolean {
    const gl = this.gl;
    if (this.disposed || gl.isContextLost()) return false;
    const pool = deepPool();
    if (!pool) { this.failed = true; p.underlay(); return false; }

    this.applyResults();

    // ── where the current view is, in device px ──
    const ps = p.pxScale;
    const Wd = Math.max(1, Math.round(p.width * ps)), Hd = Math.max(1, Math.round(p.height * ps));
    const fcx = p.frame.cx * ps, fcy = p.frame.cy * ps, fhalf = Math.max(1, p.frame.half * ps);
    const v = p.view;
    const rot = v.rot ?? 0;
    const pxDev = SCALE / (fhalf * v.zoom);
    const viewKey = `${Wd}x${Hd}|${fcx.toFixed(2)},${fcy.toFixed(2)},${fhalf.toFixed(2)}|${v.x},${v.y},${v.zoom},${rot}`;
    const palKey = paletteKey(p.palette);
    const musicKey = `${p.c[0]},${p.c[1]},${p.hue},${p.pulse},${p.glow},${p.detail}`;
    const moving = viewKey !== this.lastViewKey;
    this.lastViewKey = viewKey;
    const veryDeep = pxDev < DEEP_PX / UNDERLAY_RANGE;
    const fullScale = Math.min(1, Math.sqrt(MAX_PIXELS / (Wd * Hd)));
    const geomAt = (scale: number): Geom => ({
      w: Math.max(1, Math.round(Wd * scale)), h: Math.max(1, Math.round(Hd * scale)),
      cx: fcx * scale, cy: fcy * scale, px: pxDev / scale, rot,
      re: v.x * SCALE, im: -v.y * SCALE, scale,
    });
    const look = { p, palKey, musicKey, iter: p.iter };
    this.fullScaleNow = fullScale;
    this.lowDensity = p.deviceDpr < 1.5;

    // ── schedule ──
    const job = this.job;
    const shown = this.front;
    const viewDone = shown.complete && shown.viewKey === viewKey && shown.palKey === palKey;
    // a quick coarse render of exactly this view, and the view has come to rest: let it go on to full res
    if (job && job.kind === 'coarse' && !moving && job.viewKey === viewKey && job.palKey === palKey) job.kind = 'view';
    const jobForView = !!job && job.kind === 'view' && job.viewKey === viewKey && job.palKey === palKey;
    if (!viewDone && !jobForView) {
      if (moving) {
        if (veryDeep) {
          // on the move, deep down: quick coarse renders back to back, never a full one
          if (!job || job.kind !== 'coarse') {
            if (job) this.cancel();
            this.start('coarse', geomAt(fullScale * COARSE), null, look, viewKey);
          }
        } else if (job && job.kind !== 'view') {
          // near the hand-off the GPU underlay covers motion
          this.cancel();
        }
      } else {
        if (job) this.cancel();
        // near the hand-off the GPU underlay is a better preview than a coarse pass
        this.start('view', veryDeep ? geomAt(fullScale * COARSE) : null, geomAt(fullScale), look, viewKey);
      }
    } else if (viewDone && !job) {
      // same view: follow the music (and finish at full resolution once it holds still)
      const musicMoved = shown.musicKey !== musicKey;
      const lowRes = (shown.geom?.scale ?? 0) < fullScale - 1e-9;
      const holding = this.lastMusicKey === musicKey; // nothing moved since the last frame
      if (musicMoved) {
        const half = this.lastMs > SLOW_MS && !holding;
        this.start('music', null, geomAt(half ? fullScale * 0.5 : fullScale), look, viewKey);
      } else if (lowRes && holding) {
        this.start('music', null, geomAt(fullScale), look, viewKey);
      }
    }
    this.lastMusicKey = musicKey;

    // ── composite (only when the picture can have changed: an untouched canvas keeps its image) ──
    const drawKey = `${p.width}x${p.height}|${viewKey}|${palKey}|${this.version}|${this.usedUnderlay ? musicKey : ''}`;
    if (p.still || drawKey !== this.drawnKey) {
      this.usedUnderlay = this.composite(p, veryDeep, palKey);
      this.drawnKey = `${p.width}x${p.height}|${viewKey}|${palKey}|${this.version}|${this.usedUnderlay ? musicKey : ''}`;
    }

    // ── progress ──
    const j = this.job;
    const stale = !(this.front.complete && this.front.viewKey === viewKey && this.front.palKey === palKey);
    let progress = 0;
    if (j && j.kind !== 'music' && j.viewKey === viewKey) {
      const f = j.total ? j.done / j.total : 0;
      progress = !j.coarseGeom ? f : j.phase === 'coarse' ? 0.1 * f : 0.1 + 0.9 * f;
    }
    setDeepProgress(this, { deep: true, active: stale, progress, lastMs: this.lastMs, frames: this.frames });
    return !!this.job || this.inbox.length > 0;
  }

  private lastMusicKey = '';
  private fullScaleNow = 1;
  /** Bumped whenever a layer's pixels or role change (uploads, swaps, new / cancelled jobs). */
  private version = 0;
  private drawnKey = '';
  private usedUnderlay = false;
  private lowDensity = false;

  /**
   * Start a job (the caller cancels any previous one). With a `coarse` geometry the job first
   * renders that quarter-resolution pass (hidden, swapped in when complete); a 'view' job then goes
   * on to `full`, drawn as its bands arrive. 'music' jobs render `full` hidden and swap at the end.
   */
  private start(
    kind: JobKind, coarse: Geom | null, full: Geom | null,
    look: { p: DeepDrawInput; palKey: string; musicKey: string; iter: number }, viewKey: string,
  ) {
    const { p } = look;
    const st = p.palette.stops;
    const geom = (coarse ?? full)!;
    const job: Job = {
      id: ++jobSeq,
      kind,
      phase: coarse ? 'coarse' : 'full',
      layer: this.back,
      geom,
      coarseGeom: coarse,
      fullGeom: full,
      fullAtStart: false,
      viewKey,
      palKey: look.palKey,
      musicKey: look.musicKey,
      total: 0,
      done: 0,
      t0: performance.now(),
      base: {
        cos: Math.cos(geom.rot), sin: Math.sin(geom.rot), re: geom.re, im: geom.im,
        cRe: p.c[0], cIm: p.c[1], iter: look.iter, taps: 1,
        stops: [...st[0], ...st[1], ...st[2], ...st[3]], bg: [...p.palette.bg],
        hue: p.hue, pulse: p.pulse, glow: p.glow, detail: p.detail,
      },
    };
    job.fullAtStart = !!full && full.scale >= this.fullScaleNow - 1e-9;
    this.job = job;
    // a view job's full pass is drawn as it arrives (visible `cur`); everything else renders hidden
    this.submit(job, kind === 'view' && job.phase === 'full' ? this.cur : this.back);
  }

  /** Allocate the target layer and queue the job's bands, centre-out. */
  private submit(job: Job, layer: Layer) {
    const pool = deepPool();
    if (!pool) { this.failed = true; this.job = null; return; }
    const g = job.geom;
    this.alloc(layer, g.w, g.h);
    layer.geom = g;
    layer.complete = false;
    layer.viewKey = job.viewKey;
    layer.palKey = job.palKey;
    layer.musicKey = job.musicKey;
    job.layer = layer;
    if (layer === this.cur) this.version++;
    const rows = Math.max(1, Math.min(g.h, Math.round(BAND_PX / g.w)));
    const bands: Array<[number, number]> = [];
    for (let y = 0; y < g.h; y += rows) bands.push([y, Math.min(g.h, y + rows)]);
    bands.sort((a, b) => Math.abs((a[0] + a[1]) / 2 - g.cy) - Math.abs((b[0] + b[1]) / 2 - g.cy));
    job.total = bands.length;
    job.done = 0;
    const aa = 1 / g.scale;
    // 2 samples per px for finished full-res frames on low-density screens (the GPU takes 4)
    const taps = job.phase === 'full' && job.fullAtStart && this.lowDensity ? 2 : 1;
    for (const [y0, y1] of bands) {
      const task: DeepTask = { ...job.base, taps, job: job.id, w: g.w, h: g.h, y0, y1, cx: g.cx, cy: g.cy, px: g.px, aa };
      pool.submit(this, task, r => {
        if (!r) { this.failed = true; return; }
        if (this.job && r.job === this.job.id && !this.disposed) this.inbox.push(r);
      });
    }
  }

  /** Upload finished bands; advance / finish the job. */
  private applyResults() {
    const job = this.job;
    if (!job) { this.inbox.length = 0; return; }
    if (!this.inbox.length) return;
    const gl = this.gl;
    const layer = job.layer;
    gl.bindTexture(gl.TEXTURE_2D, layer.tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    for (const r of this.inbox) {
      if (r.job !== job.id) continue;
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, r.y0, r.w, r.y1 - r.y0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(r.buf));
      job.done++;
    }
    this.inbox.length = 0;
    gl.bindTexture(gl.TEXTURE_2D, null);
    if (layer === this.cur) this.version++; // hidden layers do not change the picture
    if (job.done < job.total) return;

    // a pass is complete
    layer.complete = true;
    if (job.phase === 'coarse') {
      this.swap('back', 'coarse');
      if (job.kind === 'view' && job.fullGeom) {
        // then the full-resolution pass, drawn as it arrives
        job.geom = job.fullGeom;
        job.phase = 'full';
        job.t0 = performance.now();
        this.submit(job, this.cur);
        return;
      }
      this.job = null;
      return;
    }
    if (job.fullAtStart) this.lastMs = performance.now() - job.t0;
    this.frames++;
    if (job.kind === 'view') {
      this.swap('cur', 'front');
      this.coarse.complete = false;
      this.coarse.geom = null;
    } else {
      this.swap('back', 'front');
    }
    this.job = null;
  }

  private swap(a: 'back' | 'cur', b: 'coarse' | 'front') {
    this.version++;
    const t = this[a];
    this[a] = this[b];
    this[b] = t;
  }

  private cancel() {
    this.version++;
    deepPool()?.cancel(this);
    if (this.job) {
      const l = this.job.layer;
      if (l === this.cur) { l.complete = false; l.geom = null; }
    }
    this.job = null;
    this.inbox.length = 0;
  }

  private alloc(layer: Layer, w: number, h: number) {
    const gl = this.gl;
    if (!layer.tex) {
      layer.tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, layer.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, layer.tex);
    }
    // (re)allocating also clears it: uncovered texels are transparent
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    layer.tw = w;
    layer.th = h;
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Affine map canvas px (top-down) → layer px: [a, b, offX, offY]. Computed in float64. */
  private mapping(g: Geom, cv: { cx: number; cy: number; px: number; rot: number; re: number; im: number }): [number, number, number, number] {
    const k = cv.px / g.px;
    const d = cv.rot - g.rot;
    const a = k * Math.cos(d), b = k * Math.sin(d);
    // q0 = R(−rot_I)·(C − C_I) / px_I
    const dr = cv.re - g.re, di = cv.im - g.im;
    const cr = Math.cos(g.rot), sr = Math.sin(g.rot);
    const q0x = (cr * dr + sr * di) / g.px;
    const q0y = (-sr * dr + cr * di) / g.px;
    return [a, b, g.cx + q0x - a * cv.cx - b * cv.cy, g.cy - q0y + b * cv.cx - a * cv.cy];
  }

  private covers(g: Geom, m: [number, number, number, number], w: number, h: number): boolean {
    const [a, b, ox, oy] = m;
    const tol = 1.5;
    for (const [sx, sy] of [[0, 0], [w, 0], [0, h], [w, h]]) {
      const gx = a * sx + b * sy + ox, gy = -b * sx + a * sy + oy;
      if (gx < -tol || gy < -tol || gx > g.w + tol || gy > g.h + tol) return false;
    }
    return true;
  }

  /** Draw the layers over the GPU underlay or the background. Returns whether the underlay was drawn. */
  private composite(p: DeepDrawInput, veryDeep: boolean, palKey: string): boolean {
    const gl = this.gl;
    const w = p.width, h = p.height;
    const v = p.view;
    const cv = {
      cx: p.frame.cx, cy: p.frame.cy, px: SCALE / (Math.max(1, p.frame.half) * v.zoom), rot: v.rot ?? 0,
      re: v.x * SCALE, im: -v.y * SCALE,
    };
    // layers front to back: the image being computed, then the sharper / better-matching of the
    // coarse and the last full image
    const cand: Layer[] = [];
    if (this.cur.geom && this.job?.layer === this.cur) cand.push(this.cur);
    const rest: Layer[] = [];
    if (this.coarse.complete && this.coarse.geom && veryDeep) rest.push(this.coarse);
    if (this.front.complete && this.front.geom) rest.push(this.front);
    rest.sort((x, y) => {
      const mx = x.palKey === palKey ? 0 : 1, my = y.palKey === palKey ? 0 : 1;
      if (mx !== my) return mx - my;
      return x.geom!.px - y.geom!.px;
    });
    cand.push(...rest);
    const layers = cand.slice(0, 3);
    const maps = layers.map(l => this.mapping(l.geom!, cv));
    const covered = layers.some((l, i) => l.complete && this.covers(l.geom!, maps[i], w, h));

    const underlay = !covered && !veryDeep;
    if (underlay) {
      p.underlay();
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, w, h);
      const bg = p.palette.bg;
      gl.clearColor(bg[0], bg[1], bg[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    if (!layers.length) return underlay;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.prog);
    const u = this.u;
    gl.uniform2f(u.u_res, w, h);
    gl.uniform1i(u.u_n, layers.length);
    const tu = [u.u_t0, u.u_t1, u.u_t2], mu = [u.u_m0, u.u_m1, u.u_m2], su = [u.u_s0, u.u_s1, u.u_s2];
    for (let i = 0; i < 3; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      const l = layers[i] ?? layers[0];
      gl.bindTexture(gl.TEXTURE_2D, l.tex);
      gl.uniform1i(tu[i], i);
      const m = maps[i] ?? maps[0];
      gl.uniform4f(mu[i], m[0], m[1], m[2], m[3]);
      gl.uniform2f(su[i], l.tw, l.th);
    }
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
    for (let i = 2; i >= 0; i--) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }
    gl.disable(gl.BLEND);
    return underlay;
  }

  private freeLayers() {
    const gl = this.gl;
    for (const l of [this.front, this.coarse, this.cur, this.back]) {
      if (l.tex && !gl.isContextLost()) gl.deleteTexture(l.tex);
    }
    this.front = emptyLayer();
    this.coarse = emptyLayer();
    this.cur = emptyLayer();
    this.back = emptyLayer();
  }

  dispose(): void {
    if (this.disposed) return;
    this.cancel();
    this.disposed = true;
    setDeepProgress(this, null);
    const gl = this.gl;
    if (!gl.isContextLost()) {
      this.freeLayers();
      if (this.prog) gl.deleteProgram(this.prog);
      if (this.vao) gl.deleteVertexArray(this.vao);
      if (this.buf) gl.deleteBuffer(this.buf);
    }
    this.prog = null;
  }
}
