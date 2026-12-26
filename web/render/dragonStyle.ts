/**
 * The dragon in real time (Canvas2D): one image pixel per cell, unplayed cells dim, and only the
 * cells the playhead has just crossed are repainted. Renderer contract: ./registry.ts.
 */
import { dragon, type SolvedTrack } from '../engine.ts';
import type { Palette } from '../palettes.ts';
import type { Canvas2DTarget, DrawParams, FractalRenderer, StyleImpl } from './registry.ts';

const DIM = 0.24;

class DragonRenderer implements FractalRenderer {
  private readonly ctx: CanvasRenderingContext2D;
  private track: SolvedTrack | null = null;
  private img: ImageData | null = null;
  private sheet: HTMLCanvasElement | null = null;
  /** Pixel offset of each slice in the image. */
  private at = new Int32Array(0);
  private palette: Palette | null = null;
  private painted = -1;

  constructor(ctx: CanvasRenderingContext2D) { this.ctx = ctx; }

  setTrack(track: SolvedTrack | null): void {
    if (track === this.track) return;
    this.track = track;
    this.palette = null;
    if (!this.track) return;
    const { min, max, cells } = dragon(this.track.order), w = max[0] - min[0] + 1, h = max[1] - min[1] + 1;
    this.at = Int32Array.from({ length: cells.length / 2 }, (_, k) => ((cells[2 * k + 1] - min[1]) * w + cells[2 * k] - min[0]) * 4);
    this.sheet = document.createElement('canvas');
    this.sheet.width = w;
    this.sheet.height = h;
    this.img = new ImageData(w, h);
  }

  /** Paint slices [a, b), lit or dim. */
  private paint(a: number, b: number, lit: boolean): void {
    const { loud, bright } = this.track!, { rgb, bg } = this.palette!, px = this.img!.data;
    for (let k = a; k < b; k++) {
      const m = (0.12 + 0.88 * loud[k] ** 1.4) * (lit ? 1 : DIM), o = this.at[k];
      const col = rgb(0.25 + 0.75 * bright[k]);
      for (let j = 0; j < 3; j++) px[o + j] = 255 * (bg[j] + (col[j] - bg[j]) * m);
      px[o + 3] = 255;
    }
  }

  draw(p: DrawParams): void {
    const { ctx, track, img, sheet } = this;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = p.palette.bgCss;
    ctx.fillRect(0, 0, p.width, p.height);
    if (!track || !img || !sheet) return;

    const n = track.loud.length;
    const head = p.now.time === null ? n : Math.floor(Math.max(0, Math.min(1, p.now.time / track.iso.analysis.stats.duration)) * n);
    if (this.palette !== p.palette) {
      this.palette = p.palette;
      this.paint(0, head, true);
      this.paint(head, n, false);
      this.painted = -1;
    } else if (head > this.painted) this.paint(this.painted, head, true);
    else if (head < this.painted) this.paint(head, this.painted, false);
    if (head !== this.painted) sheet.getContext('2d')!.putImageData(img, 0, 0);
    this.painted = head;

    // fit the figure to the frame, longer side along the longer side
    const turn = sheet.width >= sheet.height !== p.width >= p.height;
    const fw = turn ? sheet.height : sheet.width, fh = turn ? sheet.width : sheet.height;
    const fit = Math.min((p.width * 0.92) / fw, (p.height * 0.92) / fh);
    const k = fit * p.view.zoom, unit = p.frame.half * p.view.zoom;
    ctx.setTransform(k, 0, 0, k, p.frame.cx - p.view.x * unit, p.frame.cy - p.view.y * unit);
    if (turn) ctx.transform(0, 1, 1, 0, 0, 0);
    ctx.imageSmoothingEnabled = k < 2.5;
    ctx.drawImage(sheet, -sheet.width / 2, -sheet.height / 2);
    if (p.now.time !== null && head > 0 && head < n) {
      const o = this.at[head] / 4, x = (o % sheet.width) - sheet.width / 2 + 0.5, y = Math.floor(o / sheet.width) - sheet.height / 2 + 0.5;
      ctx.fillStyle = p.palette.inkCss;
      ctx.beginPath();
      ctx.arc(x, y, ((3 + 4 * p.now.pulse) * p.dpr) / k, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }

  dispose(): void { this.sheet = this.img = null; }
}

export const DRAGON_STYLE: StyleImpl<Canvas2DTarget> = { maxZoom: 60, create: t => new DragonRenderer(t.ctx) };
