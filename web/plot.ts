/** A canvas that knows its size, its density and whether anyone can see it. */
export const INK = {
  bg: '#0b0b0c', surface: '#1c1c1f', line: '#26262a', line2: '#3a3a40', text: '#f2f2ef', text2: '#b4b4b9', text3: '#8c8c93',
};
const FONT = '10px ui-monospace, "SF Mono", Menlo, Consolas, monospace';

const watched = new WeakMap<Element, Plot>();
const seen = new IntersectionObserver(es => { for (const e of es) { const p = watched.get(e.target); if (p) p.visible = e.isIntersecting; } }, { rootMargin: '80px' });

export class Plot {
  readonly el = document.createElement('canvas');
  readonly g: CanvasRenderingContext2D;
  w = 0;
  readonly h: number;
  dpr = 1;
  visible = false;
  /** Set when a static plot has to be redrawn. */
  dirty = true;

  constructor(parent: Element, height: number, label: string) {
    this.h = height;
    this.el.style.height = `${height}px`;
    this.el.setAttribute('role', 'img');
    this.el.setAttribute('aria-label', label);
    this.g = this.el.getContext('2d')!;
    parent.append(this.el);
    new ResizeObserver(([e]) => { this.w = Math.round(e.contentRect.width); this.dirty = true; }).observe(this.el);
    watched.set(this.el, this);
    seen.observe(this.el);
  }

  /** Clear and scale to CSS pixels. False when there is nothing to draw on. */
  begin(): boolean {
    if (!this.visible || this.w < 8) return false;
    this.dirty = false;
    this.dpr = Math.min(3, window.devicePixelRatio || 1);
    const W = Math.round(this.w * this.dpr), H = Math.round(this.h * this.dpr);
    if (this.el.width !== W || this.el.height !== H) { this.el.width = W; this.el.height = H; }
    this.g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.g.clearRect(0, 0, this.w, this.h);
    this.g.font = FONT;
    this.g.lineWidth = 1;
    this.g.lineJoin = 'round';
    return true;
  }

  line(x0: number, y0: number, x1: number, y1: number, color = INK.line, dash: number[] = []): void {
    const { g } = this;
    g.strokeStyle = color;
    g.setLineDash(dash);
    g.beginPath();
    g.moveTo(x0, y0);
    g.lineTo(x1, y1);
    g.stroke();
    g.setLineDash([]);
  }

  /** A polyline through (x(i), y(i)), i < n; NaN lifts the pen. */
  path(n: number, x: (i: number) => number, y: (i: number) => number, color: string, width = 1.25): void {
    const { g } = this;
    g.strokeStyle = color;
    g.lineWidth = width;
    g.beginPath();
    let up = true;
    for (let i = 0; i < n; i++) {
      const a = x(i), b = y(i);
      if (!Number.isFinite(a) || !Number.isFinite(b)) { up = true; continue; }
      if (up) g.moveTo(a, b); else g.lineTo(a, b);
      up = false;
    }
    g.stroke();
    g.lineWidth = 1;
  }

  dot(x: number, y: number, r: number, color: string, ring = false): void {
    const { g } = this;
    g.beginPath();
    g.arc(x, y, r, 0, 2 * Math.PI);
    if (ring) { g.strokeStyle = color; g.stroke(); } else { g.fillStyle = color; g.fill(); }
  }

  text(s: string, x: number, y: number, color = INK.text3, align: CanvasTextAlign = 'left'): void {
    const { g } = this;
    g.fillStyle = color;
    g.textAlign = align;
    g.fillText(s, x, y);
  }
}

const NOTES = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B'];
export function noteName(hz: number): string {
  const m = Math.round(69 + 12 * Math.log2(hz / 440));
  return `${NOTES[((m % 12) + 12) % 12]}${Math.floor(m / 12) - 1}`;
}
export const mmss = (s: number): string => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
export const complex = (re: number, im: number, d = 5): string => `${re < 0 ? '−' : ''}${Math.abs(re).toFixed(d)} ${im < 0 ? '−' : '+'} ${Math.abs(im).toFixed(d)}i`;
