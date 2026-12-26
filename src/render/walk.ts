/**
 * Music walk (Canvas2D), drawn flat like a plotter trace. Each feature frame is a step: loudness
 * sets the step size, brightness the heading. The full path is fitted to the view frame and drawn
 * as a faint ghost; the part already played is a solid line coloured along the song with the
 * palette ramp, the recent trail slightly heavier, and the head is a dot with a ring whose size
 * follows the loudness (and swells on beats).
 *
 * Live sound (fs.live) has no whole song to lay out, so the walk is integrated frame by frame
 * from the live feed instead (same step rule) and drawn as a trail of the last ~40 s of sound
 * that fades with age, the view gliding to keep it framed. Silence adds no steps.
 */
import { FPS } from '../audio/analyzer.ts';
import type { LiveFeed } from '../audio/live.ts';
import type { Palette } from '../core/palettes.ts';
import type { Analysis } from '../core/types.ts';
import type { FrameState } from './frameState.ts';
import type { Draw2DParams } from './tree.ts';
import { frameFor } from './view.ts';

export interface WalkPath {
  x: Float32Array;
  y: Float32Array;
  n: number;
}

const paths = new WeakMap<Analysis, WalkPath>();

/**
 * Walk geometry (fitted to [-0.9, 0.9]², y down). The heading is the song-standardised brightness
 * plus a slow accumulated turn, so the path curls and loops instead of drifting off in one direction.
 */
export function walkPath(analysis: Analysis): WalkPath {
  let p = paths.get(analysis);
  if (p) return p;
  const { amp, freq } = analysis.features;
  const n = amp.length;
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  // brightness standardised within the song, so every song uses the full range of headings
  let mf = 0;
  for (let i = 0; i < n; i++) mf += freq[i];
  mf /= Math.max(1, n);
  let vf = 0;
  for (let i = 0; i < n; i++) vf += (freq[i] - mf) ** 2;
  const sf = Math.sqrt(vf / Math.max(1, n)) || 1;
  let heading = 0;
  for (let i = 1; i < n; i++) {
    const z = Math.max(-3, Math.min(3, (freq[i] - mf) / sf));
    heading += z * 0.045;
    const angle = z * 1.35 + heading;
    const step = amp[i] * 2 + 0.1;
    x[i] = x[i - 1] + Math.cos(angle) * step;
    y[i] = y[i - 1] + Math.sin(angle) * step;
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    if (x[i] < minX) minX = x[i];
    if (x[i] > maxX) maxX = x[i];
    if (y[i] < minY) minY = y[i];
    if (y[i] > maxY) maxY = y[i];
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const span = Math.max(maxX - minX, maxY - minY, 1e-6);
  const k = 1.8 / span;
  for (let i = 0; i < n; i++) {
    x[i] = (x[i] - cx) * k;
    y[i] = (y[i] - cy) * k;
  }
  p = { x, y, n };
  paths.set(analysis, p);
  return p;
}

const CHUNKS = 120;

/** Live trail length (frames). */
const TRAIL = Math.round(40 * FPS);

/** The live walk: integrated from the live feed, kept as a ring of the last TRAIL steps. */
class LiveTrail {
  readonly x = new Float64Array(TRAIL);
  readonly y = new Float64Array(TRAIL);
  /** Steps taken in total (step k lives at k % TRAIL). */
  steps = 0;
  /** Next live frame to integrate. */
  next = 0;
  private px = 0;
  private py = 0;
  private heading = 0;
  // running brightness mean / variance (standardises the heading like the song's walk)
  private mf = 0.5;
  private vf = 0.04;
  private seen = 0;
  // eased framing (world units)
  cx = 0;
  cy = 0;
  span = 0;
  private last = 0;

  readonly feed: LiveFeed;
  readonly session: number;
  constructor(feed: LiveFeed, session: number) {
    this.feed = feed;
    this.session = session;
    this.next = feed.frames;
  }

  /** Integrate the frames that arrived since the last call. */
  advance(): void {
    const f = this.feed;
    const ring = f.amp.length;
    let i = Math.max(this.next, f.frames - ring);
    for (; i < f.frames; i++) {
      const k = i % ring;
      if (!f.sound[k]) continue;
      const fr = f.freq[k];
      this.seen++;
      const a = Math.max(1 / (20 * FPS), 1 / this.seen);
      const d = fr - this.mf;
      this.mf += a * d;
      this.vf += a * (d * d - this.vf);
      const sf = Math.sqrt(this.vf) || 1;
      const z = Math.max(-3, Math.min(3, (fr - this.mf) / Math.max(sf, 0.02)));
      this.heading += z * 0.045;
      const angle = z * 1.35 + this.heading;
      const step = f.amp[k] * 2 + 0.1;
      this.px += Math.cos(angle) * step;
      this.py += Math.sin(angle) * step;
      const s = this.steps % TRAIL;
      this.x[s] = this.px;
      this.y[s] = this.py;
      this.steps++;
    }
    this.next = f.frames;
  }

  /**
   * Ease the framing towards the trail's bounding box. The centre glides; the span grows at once
   * to whatever keeps every point in view around that centre, and shrinks slowly.
   */
  frame(): void {
    const n = Math.min(this.steps, TRAIL);
    if (!n) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let k = this.steps - n; k < this.steps; k++) {
      const s = k % TRAIL;
      const x = this.x[s], y = this.y[s];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    const span = Math.max(maxX - minX, maxY - minY, 8);
    const now = performance.now();
    const dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 1;
    this.last = now;
    if (!this.span) { this.cx = cx; this.cy = cy; this.span = span; return; }
    const kc = 1 - Math.exp(-1.6 * dt);
    this.cx += (cx - this.cx) * kc;
    this.cy += (cy - this.cy) * kc;
    this.span += (span - this.span) * (1 - Math.exp(-0.5 * dt));
    // never let the eased centre push part of the trail out of view
    const need = 2 * Math.max(maxX - this.cx, this.cx - minX, maxY - this.cy, this.cy - minY);
    if (need > this.span) this.span = need;
  }
}

export class WalkRenderer {
  private trail: LiveTrail | null = null;

  draw(ctx: CanvasRenderingContext2D, p: Draw2DParams): void {
    if (p.fs.live) { this.drawLive(ctx, p, p.fs.live); return; }
    this.trail = null;
    const { fs, palette, view, width: W, height: H, dpr, hue } = p;
    const frame = p.frame ?? frameFor(W, H);
    const path = walkPath(fs.analysis);
    const { x, y, n } = path;
    const s = frame.half * view.zoom;
    const ox = frame.cx - view.x * s;
    const oy = frame.cy - view.y * s;

    // background
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.fillStyle = palette.bgCss;
    ctx.fillRect(0, 0, W, H);
    if (n < 2) return;

    // how much of the path is revealed (fractional frame)
    const portrait = fs.time == null;
    const fEnd = portrait ? n - 1 : Math.max(0, Math.min(n - 1, fs.time! * FPS));
    const iEnd = Math.floor(fEnd);
    const [ir, ig, ib] = palette.ink;
    const inkA = (a: number) => `rgb(${(ir * 255) | 0} ${(ig * 255) | 0} ${(ib * 255) | 0} / ${a})`;

    // ghost of the full path
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(ox + x[0] * s, oy + y[0] * s);
    for (let i = 1; i < n; i++) ctx.lineTo(ox + x[i] * s, oy + y[i] * s);
    ctx.strokeStyle = inkA(portrait ? 0.07 : 0.12);
    ctx.lineWidth = 1 * dpr;
    ctx.stroke();

    // revealed part, chunked so colour follows the song along the ramp
    const per = Math.max(1, Math.ceil(n / CHUNKS));
    const baseW = (1.2 + 0.45 * Math.min(3, Math.sqrt(view.zoom))) * dpr;
    for (let c = 0; c * per < iEnd; c++) {
      const a = c * per;
      const b = Math.min(iEnd, a + per);
      const t = a / n;
      // the last ~6 s of trail is a little heavier while playing
      const hot = portrait ? 0 : Math.max(0, 1 - (fEnd - b) / (FPS * 6));
      ctx.beginPath();
      ctx.moveTo(ox + x[a] * s, oy + y[a] * s);
      for (let i = a + 1; i <= b; i++) ctx.lineTo(ox + x[i] * s, oy + y[i] * s);
      if (b === iEnd && b < n - 1) {
        const f = fEnd - iEnd;
        ctx.lineTo(ox + (x[b] + (x[b + 1] - x[b]) * f) * s, oy + (y[b] + (y[b + 1] - y[b]) * f) * s);
      }
      ctx.strokeStyle = palette.css(0.4 + 0.6 * t + hue, portrait ? 0.9 : 0.78 + 0.22 * hot);
      ctx.lineWidth = baseW * (1 + 0.7 * hot);
      ctx.stroke();
    }

    if (!portrait) {
      // head: solid dot + thin ring, sized by loudness, swelling on beats
      const i0 = Math.min(iEnd, n - 1), i1 = Math.min(i0 + 1, n - 1), f = fEnd - iEnd;
      const hx = ox + (x[i0] + (x[i1] - x[i0]) * f) * s;
      const hy = oy + (y[i0] + (y[i1] - y[i0]) * f) * s;
      const r = (2.5 + 4 * fs.amp) * dpr * (1 + 0.3 * fs.pulse);
      ctx.fillStyle = palette.css(1);
      ctx.beginPath();
      ctx.arc(hx, hy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = palette.css(1, 0.45 + 0.4 * fs.pulse);
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.arc(hx, hy, r * (2.2 + 1.2 * fs.pulse), 0, Math.PI * 2);
      ctx.stroke();
    } else {
      // portrait: an open circle at the start, a filled dot at the end
      const r = 3 * dpr;
      ctx.lineWidth = 1.25 * dpr;
      ctx.strokeStyle = inkA(0.7);
      ctx.beginPath();
      ctx.arc(ox + x[0] * s, oy + y[0] * s, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = palette.css(1);
      ctx.beginPath();
      ctx.arc(ox + x[n - 1] * s, oy + y[n - 1] * s, r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  private drawLive(ctx: CanvasRenderingContext2D, p: Draw2DParams, feed: LiveFeed): void {
    const { fs, palette, view, width: W, height: H, dpr, hue } = p;
    const frame = p.frame ?? frameFor(W, H);
    if (!this.trail || this.trail.feed !== feed || this.trail.session !== feed.session) this.trail = new LiveTrail(feed, feed.session);
    const tr = this.trail;
    tr.advance();
    tr.frame();

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.fillStyle = palette.bgCss;
    ctx.fillRect(0, 0, W, H);
    const n = Math.min(tr.steps, TRAIL);
    if (n < 2) return;

    // world → px: the eased bounding box fills [-0.9, 0.9]² like the song's walk
    const k = 1.8 / tr.span;
    const s = frame.half * view.zoom;
    const ox = frame.cx - view.x * s;
    const oy = frame.cy - view.y * s;
    const X = (i: number) => ox + (tr.x[i % TRAIL] - tr.cx) * k * s;
    const Y = (i: number) => oy + (tr.y[i % TRAIL] - tr.cy) * k * s;

    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    const first = tr.steps - n;
    const per = Math.max(1, Math.ceil(n / CHUNKS));
    const baseW = (1.2 + 0.45 * Math.min(3, Math.sqrt(view.zoom))) * dpr;
    for (let a = first; a < tr.steps - 1; a += per) {
      const b = Math.min(tr.steps - 1, a + per);
      const age = (tr.steps - 1 - b) / TRAIL; // 0 = newest, 1 = oldest
      const hot = Math.max(0, 1 - (tr.steps - 1 - b) / (FPS * 6));
      ctx.beginPath();
      ctx.moveTo(X(a), Y(a));
      for (let i = a + 1; i <= b; i++) ctx.lineTo(X(i), Y(i));
      ctx.strokeStyle = trailColour(palette, hue, age, hot);
      ctx.lineWidth = baseW * (1 + 0.7 * hot);
      ctx.stroke();
    }
    drawHead(ctx, palette, fs, X(tr.steps - 1), Y(tr.steps - 1), dpr);
  }
}

/** Newer steps are brighter and later on the ramp (the song's walk colours along its length). */
function trailColour(palette: Palette, hue: number, age: number, hot: number): string {
  return palette.css(1 - 0.6 * age + hue, Math.max(0.12, (1 - age) * (0.78 + 0.22 * hot)));
}

/** The playhead: a solid dot plus a thin ring, sized by loudness, swelling on beats. */
function drawHead(ctx: CanvasRenderingContext2D, palette: Palette, fs: FrameState, hx: number, hy: number, dpr: number): void {
  const r = (2.5 + 4 * fs.amp) * dpr * (1 + 0.3 * fs.pulse);
  ctx.fillStyle = palette.css(1);
  ctx.beginPath();
  ctx.arc(hx, hy, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = palette.css(1, 0.45 + 0.4 * fs.pulse);
  ctx.lineWidth = 1 * dpr;
  ctx.beginPath();
  ctx.arc(hx, hy, r * (2.2 + 1.2 * fs.pulse), 0, Math.PI * 2);
  ctx.stroke();
}
