/**
 * Fractal tree (Canvas2D), drawn flat: solid background, palette strokes by depth, flat blossom
 * dots at the tips. Segments are generated iteratively (preallocated stack) and batched per depth
 * level, so a frame costs one stroke per level instead of one per branch. Wind sway while playing,
 * brightness opens the crown, texture bends it asymmetrically, loudness stretches it, beats swell
 * the blossoms. Fitted to the view frame (insets) with the trunk capped to ~22% of the height.
 */
import { type Palette } from '../core/palettes.ts';
import { complexityOf } from '../core/derive.ts';
import type { FrameState } from './frameState.ts';
import { frameFor, type ViewFrame, type ViewState } from './view.ts';

export interface Draw2DParams {
  fs: FrameState;
  palette: Palette;
  view: ViewState;
  /** Canvas size in device pixels. */
  width: number;
  height: number;
  /** Device pixels per CSS pixel. */
  dpr: number;
  /** Palette phase offset. */
  hue: number;
  /** Drawing frame in device px (insets applied). Default: the whole canvas. */
  frame?: ViewFrame;
}

/** Depth from the Higuchi FD (1..2, see complexityOf): jagged songs grow deeper trees (9..13). */
export function treeDepth(fd: number): number {
  return Math.max(9, Math.min(13, Math.round(9 + ((fd - 1.3) / 0.4) * 4)));
}

/** Largest share of the fitted height the trunk may take. */
const TRUNK_MAX = 0.22;
const zc = (z: number) => Math.max(-2, Math.min(2, z));

// deterministic per-branch noise (stable between frames → no flicker)
function hash(n: number): number {
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
  n ^= n >>> 16;
  return (n >>> 0) / 4294967295;
}

export class TreeRenderer {
  private levels: Float32Array[] = [];
  private counts: number[] = [];
  private tips = new Float32Array(0);
  private tipCount = 0;
  private stack = new Float64Array(0);
  /** Eased fit scale so the tree never pops when the music stretches it. */
  private fit = 0;
  private fitFor: unknown = null;

  draw(ctx: CanvasRenderingContext2D, p: Draw2DParams): void {
    const { fs, palette, view, width: W, height: H, dpr, hue } = p;
    const frame = p.frame ?? frameFor(W, H);
    const depth = treeDepth(complexityOf(fs.analysis));
    const amp = fs.amp, pulse = fs.pulse;

    // ── geometry (tree units: trunk base at origin, growing towards -y) ──
    // per-song character (timbre, energy) + live modulation in per-song spread units
    const prof = fs.profile;
    const st = fs.analysis.stats;
    const zf = zc((fs.freq - prof.meanFreq) / prof.freqSpread);
    const za = zc((amp - prof.meanAmp) / prof.ampSpread);
    const zt = zc((fs.tex - prof.meanTex) / prof.texSpread);
    const bright = Math.max(0, Math.min(1, (Math.log2(Math.max(200, st.brightness)) - 9.5) / 2.5));
    const tempo = Math.max(0, Math.min(1, (st.bpm - 60) / 100));
    const fdN = Math.max(0, Math.min(1, (complexityOf(fs.analysis) - 1.3) / 0.45));
    const tex = Math.max(0, Math.min(1, fs.tex));
    // per song: bright songs open wide, energetic ones reach further, complex ones lean
    const spread = 0.27 + 0.4 * bright + 0.1 * tempo + 0.075 * zf;
    const ratio = 0.655 + 0.07 * Math.max(0, Math.min(1, st.energy)) + 0.022 * za;
    const asym = 0.16 * zt + (fdN - 0.5) * 0.22;
    const sway = fs.phase;
    const windAmt = 0.03 + 0.045 * amp;
    this.ensureBuffers(depth);
    for (let i = 0; i <= depth; i++) this.counts[i] = 0;
    this.tipCount = 0;

    let minX = 0, maxX = 0, minY = 0;
    // explicit stack: x, y, angle, length, level, seed (preallocated, no per-frame garbage)
    const S = this.stack;
    let sp = 0;
    S[sp++] = 0; S[sp++] = 0; S[sp++] = 0; S[sp++] = 1; S[sp++] = 0; S[sp++] = 1;
    while (sp > 0) {
      const seed = S[--sp], level = S[--sp], len = S[--sp], ang = S[--sp], y = S[--sp], x = S[--sp];
      const ex = x + Math.sin(ang) * len;
      const ey = y - Math.cos(ang) * len;
      const buf = this.levels[level];
      const c = this.counts[level];
      buf[c * 4] = x; buf[c * 4 + 1] = y; buf[c * 4 + 2] = ex; buf[c * 4 + 3] = ey;
      this.counts[level] = c + 1;
      if (ex < minX) minX = ex; else if (ex > maxX) maxX = ex;
      if (ey < minY) minY = ey;
      if (level === depth) {
        this.tips[this.tipCount * 2] = ex;
        this.tips[this.tipCount * 2 + 1] = ey;
        this.tipCount++;
        continue;
      }
      const h1 = hash(seed * 2654435761);
      const h2 = hash(seed * 40503 + 17);
      const k = (level + 1) / depth;
      const wind = Math.sin(sway * 1.4 + level * 0.6 + h1 * 0.8) * windAmt * k;
      const jitter = (h1 - 0.5) * (0.12 + 0.45 * tex) * k;
      const nl = len * ratio * (1 + (h2 - 0.5) * 0.18 * (0.4 + tex));
      const a = spread * (1 + asym);
      const b = spread * (1 - asym);
      S[sp++] = ex; S[sp++] = ey; S[sp++] = ang - a + jitter + wind; S[sp++] = nl; S[sp++] = level + 1; S[sp++] = seed * 2;
      S[sp++] = ex; S[sp++] = ey; S[sp++] = ang + b + jitter * 0.6 + wind; S[sp++] = nl * (1 - 0.06 * tex); S[sp++] = level + 1; S[sp++] = seed * 2 + 1;
    }

    // ── cap the trunk: shorten it (shift the crown down) so the canopy is not squashed ──
    const crownH = -minY - 1;
    const trunk = Math.min(1, (TRUNK_MAX / (1 - TRUNK_MAX)) * Math.max(crownH, 0.5));
    const dy = 1 - trunk;
    if (dy > 1e-6) {
      this.levels[0][3] += dy;
      for (let level = 1; level <= depth; level++) {
        const buf = this.levels[level];
        const n = this.counts[level] * 4;
        for (let i = 1; i < n; i += 2) buf[i] += dy;
      }
      for (let i = 1; i < this.tipCount * 2; i += 2) this.tips[i] += dy;
      minY += dy;
    }

    // ── fit into the frame (world units: [-1, 1] = shorter side of the inset rectangle) ──
    const treeH = -minY;
    const treeW = Math.max(maxX, -minX) * 2;
    const target = Math.min(1.8 / treeH, 1.86 / Math.max(treeW, 1e-3));
    if (this.fitFor !== fs.analysis || this.fit === 0) { this.fit = target; this.fitFor = fs.analysis; }
    else this.fit += (target - this.fit) * 0.06;
    const fit = this.fit;
    // trunk base sits near the bottom of the frame: world y = 0.92
    const half = frame.half;
    const s = half * view.zoom * fit;          // device px per tree unit
    const ox = frame.cx + (0 - view.x) * half * view.zoom;
    const oy = frame.cy + (0.92 - view.y) * half * view.zoom;

    // ── background ──
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.fillStyle = palette.bgCss;
    ctx.fillRect(0, 0, W, H);

    // ── branches, trunk first: flat strokes, ramp by depth ──
    ctx.setTransform(s, 0, 0, s, ox, oy);
    ctx.lineCap = 'round';
    const minW = (0.7 * dpr) / s;
    for (let level = 0; level <= depth; level++) {
      const n = this.counts[level];
      if (!n) continue;
      const buf = this.levels[level];
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        ctx.moveTo(buf[i * 4], buf[i * 4 + 1]);
        ctx.lineTo(buf[i * 4 + 2], buf[i * 4 + 3]);
      }
      const k = level / depth;
      ctx.strokeStyle = palette.css(0.42 + 0.5 * k + hue, level < 3 ? 1 : 0.96 - 0.3 * k);
      ctx.lineWidth = Math.max(minW, 0.05 * Math.pow(0.72, level));
      ctx.stroke();
    }

    // ── blossoms: flat dots at the tips, swelling a little on beats ──
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const zr = Math.min(2.5, Math.sqrt(view.zoom));
    const r = (0.9 + 1.3 * amp) * dpr * zr * (1 + 0.35 * pulse);
    const stride = this.tipCount > 4096 ? 2 : 1;
    ctx.globalAlpha = Math.min(0.55, 0.3 + 0.25 * pulse);
    ctx.fillStyle = palette.css(0.86);
    ctx.beginPath();
    for (let i = 0; i < this.tipCount; i += stride) {
      const x = ox + this.tips[i * 2] * s;
      const y = oy + this.tips[i * 2 + 1] * s;
      if (x < -r || y < -r || x > W + r || y > H + r) continue;
      if (r < 1.25) ctx.rect(x - r, y - r, r * 2, r * 2);
      else { ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, Math.PI * 2); }
    }
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  private ensureBuffers(depth: number) {
    if (this.levels.length === depth + 1) return;
    this.levels = [];
    this.counts = [];
    for (let i = 0; i <= depth; i++) {
      this.levels.push(new Float32Array(4 * (1 << i)));
      this.counts.push(0);
    }
    this.tips = new Float32Array(2 * (1 << depth));
    this.stack = new Float64Array(6 * (2 * depth + 8));
  }
}
