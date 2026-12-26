/**
 * A view of J(z² + c) at any depth, in float64, that stays on its detail while c moves.
 *
 * A deep view is a shallow view plus a history. Let Z₀ be the view's centre and Z_k = f^k(Z₀). Around
 * Z₀ the map f^K is close to linear, so the picture there is a conformal copy of the picture around
 * the ordinary point Z_K. The state is therefore
 *
 *     Z₀ … Z_K        the orbit of the centre, every entry O(1)
 *     σ = s·A_K       the size and angle of one view unit as seen at step K,  A_K = Π_{k<K} 2Z_k
 *
 * with K chosen so that |σ| is between 1/128 and 1/16. The scale itself, s = σ/A_K, may be 1e-5000:
 * it is never formed, only its logarithm.
 *
 * WHY FLOAT64 IS ENOUGH. Iterating forward doubles errors; pulling back halves them. So the orbit is
 * always computed backwards from its far end,
 *
 *     Z_k = ±√(Z_{k+1} − c) ,
 *
 * and every Z_k is good to the last bit whatever K is. Arbitrary precision is needed to WRITE DOWN
 * the centre (coordinate()), never to look at it.
 *
 * WHY IT CAN FOLLOW c. The sign of each root is chosen by continuity: the one nearer to the previous
 * Z_k. As c moves, Z₀(c) is then the holomorphic motion of the centre: the same symbolic address,
 * carried along with the set. σ is held fixed, not s. |A_K| is a product of K factors that all change
 * a little, so at constant s a deep picture would swell or shrink by thousands while c breathes; at
 * constant σ it is the zoom NUMBER that breathes and the picture that stays.
 */
import { csqrt, type C } from './complex.ts';
import { sqrtC, toFixed, type FixC } from './fixed.ts';
import { beta } from './itinerary.ts';

/** |σ| is kept in [LO, HI] by moving K. */
const LO = 2 ** -7, HI = 2 ** -4;
/** Orbit kept beyond K, in symbols: fixes the centre to 2^−LOOK of the view when c moves. */
const LOOK = 64;
/** Symbols added at a time when the centre rides on J. */
const CHUNK = 160;
/** A step this contracting passes the critical point: K does not advance over it. */
const CRITICAL = 2 ** -10;
/** Symbols kept at most (about 1e30000). */
export const MAX_SYMBOLS = 100_000;
/** How many views away the nearest structure may be before zooming further is refused, log₂. */
const EMPTY = 3;
/** Largest offset sample() accepts, view units. */
export const MAX_REACH = 24;

export interface DeepSample {
  n: number;
  escaped: boolean;
  interior: boolean;
  m2: number;
  /** Distance estimate in view units (0 unless escaped). */
  de: number;
  trap: number;
  /** |dz| at the end, per view unit of offset. */
  spread: number;
}

export interface Reference {
  /** Orbit from step `start`, `length` entries (the last is only landed on). */
  x: Float64Array;
  y: Float64Array;
  length: number;
  /** First step that has to be iterated; everything before it is the linear map u ↦ d·u. */
  start: number;
  dr: number;
  di: number;
  /** min |Z|² over the skipped steps. */
  trap: number;
}

export class DeepView {
  c: [number, number];
  /** Index of the symbol the view sits on, and of the last orbit entry. */
  k = 0;
  n = 0;
  /** The centre is a point of J with a prescribed continuation (see snap), not a free point. */
  onSet = false;
  /** Source of the symbols to continue with when riding on J. */
  nextSymbol: () => number;
  private sr: number;
  private si = 0;
  private x = new Float64Array(512);
  private y = new Float64Array(512);
  private bx = new Float64Array(512);
  private by = new Float64Array(512);
  private log2A = 0;
  private argA = 0;

  /** View centred on z whose half-extent is `scale`. */
  constructor(z: C, scale: number, c: C, nextSymbol?: () => number) {
    this.c = [c[0], c[1]];
    this.x[0] = z[0];
    this.y[0] = z[1];
    this.sr = scale;
    let s = 0x9e3779b9;
    this.nextSymbol = nextSymbol ?? (() => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return s & 1; });
    this.lookAhead();
    this.settle();
  }

  // ─── what the view is ───────────────────────────────────────────────────────

  get center(): [number, number] { return [this.x[0], this.y[0]]; }
  /** log₂ of the half-extent. */
  get log2Scale(): number { return Math.log2(Math.hypot(this.sr, this.si)) - this.log2A; }
  /** Angle of the view against the axes, radians: what following the detail has turned it by. */
  get angle(): number { return Math.atan2(this.si, this.sr) - this.argA; }
  /** Symbol i of the centre's address: which half-plane its i-th iterate lies in. */
  symbol(i: number): number { return this.x[i] > 0 || (this.x[i] === 0 && this.y[i] >= 0) ? 0 : 1; }

  /** How much further it makes sense to zoom, log₂: 0 when nothing of J is near the view. */
  get headroom(): number {
    if (this.k >= MAX_SYMBOLS) return 0;
    if (this.onSet) return Infinity;
    let g = Math.log2(Math.hypot(this.sr, this.si)), best = g;
    for (let j = this.k; j < this.n; j++) { g += Math.log2(2 * Math.hypot(this.x[j], this.y[j])); best = Math.max(best, g); }
    return Math.max(0, best + EMPTY);
  }

  // ─── moving it ──────────────────────────────────────────────────────────────

  /** Recentre on view offset (ux, uy), Im up, then magnify by `zoom`. */
  apply(ux: number, uy: number, zoom: number): void {
    if (ux || uy) {
      const s = this.start(Math.hypot(ux, uy), 2 ** -46);
      let dx = s.dr * ux - s.di * uy, dy = s.dr * uy + s.di * ux;
      for (let j = s.start; j < this.k; j++) {
        const zx = this.x[j], zy = this.y[j];
        // A_K changes by Π (Z + δ)/Z, and σ = s·A_K with it
        const nx = zx + dx, ny = zy + dy, m = zx * zx + zy * zy;
        const qx = (nx * zx + ny * zy) / m, qy = (ny * zx - nx * zy) / m;
        const t = this.sr * qx - this.si * qy;
        this.si = this.sr * qy + this.si * qx;
        this.sr = t;
        this.x[j] = nx;
        this.y[j] = ny;
        const ex = (2 * zx + dx) * dx - (2 * zy + dy) * dy;
        dy = (2 * zx + dx) * dy + (2 * zy + dy) * dx;
        dx = ex;
      }
      this.x[this.k] += dx;
      this.y[this.k] += dy;
      this.onSet = false;
      this.lookAhead();
    }
    this.sr /= zoom;
    this.si /= zoom;
    this.settle();
  }

  /** Follow the same address to another c. */
  move(c: C, depth = 0): void {
    if (c[0] === this.c[0] && c[1] === this.c[1]) return;
    if (this.pull(c) || depth >= 8) { this.c = [c[0], c[1]]; this.measure(); return; }
    // a root was nearly undecided: take the way there in two halves
    this.move([(this.c[0] + c[0]) / 2, (this.c[1] + c[1]) / 2], depth + 1);
    this.move(c, depth + 1);
  }

  /**
   * Put the centre on J itself, by giving it a continuation: the point near Z_m (m = the last iterate
   * still close to J) whose next symbols come from nextSymbol. Moves the centre by about its distance
   * to J. From then on there is structure at every depth.
   */
  snap(): void {
    if (this.onSet) return;
    const [bx, by] = beta(this.c), R = 1.1 * Math.hypot(bx, by);
    let m = this.k;
    while (m < this.n && Math.hypot(this.x[m + 1], this.y[m + 1]) < R) m++;
    let best: [Float64Array, Float64Array] | null = null, dist = Infinity;
    const rest = Array.from({ length: CHUNK - 4 }, () => this.nextSymbol());
    for (let w = 0; w < 16; w++) {
      const ch = this.chain([w & 1, (w >> 1) & 1, (w >> 2) & 1, w >> 3, ...rest]);
      const d = Math.hypot(ch[0][0] - this.x[m], ch[1][0] - this.y[m]);
      if (d < dist) { dist = d; best = ch; }
    }
    this.onSet = true;
    this.splice(m, best!);
    this.settle();
  }

  /** The point of J nearest to the centre in view units (Im up), searched within `reach` ≤ MAX_REACH, or null. */
  nearest(reach = 0.9): [number, number] | null {
    let at: [number, number] | null = null, cx = 0, cy = 0, r = reach;
    for (let pass = 0; pass < 3; pass++) {
      const G = pass ? 10 : 22, h = r / G;
      let best = Infinity, found: [number, number] | null = null;
      for (let j = -G; j <= G; j++) {
        for (let i = -G; i <= G; i++) {
          const x = cx + i * h, y = cy + j * h, d = Math.hypot(x, y);
          if (d >= best || d > reach) continue;
          const s = this.sample(x, y, 400);
          if (s.escaped ? s.de < h : !s.interior && s.spread * h > 1) { best = d; found = [x, y]; }
        }
      }
      if (!found) return at;
      [cx, cy] = at = found;
      r = 2 * h;
    }
    return at;
  }

  // ─── drawing it ─────────────────────────────────────────────────────────────

  /**
   * The orbit from the first step that is not linear for offsets up to R (relative error eps), then
   * on for `iter` steps.
   */
  reference(R: number, eps: number, iter: number): Reference {
    const s = this.start(R, eps);
    const N = iter + 1;
    const x = new Float64Array(N), y = new Float64Array(N);
    let len = 0;
    for (let j = s.start; j <= this.n && len < N; j++) { x[len] = this.x[j]; y[len] = this.y[j]; len++; }
    // beyond the kept orbit: it ends on the fixed point β when riding on J, else it is iterated
    while (len < N) {
      const a = x[len - 1], b = y[len - 1];
      if (a * a + b * b > 65536) break;
      x[len] = this.onSet ? a : a * a - b * b + this.c[0];
      y[len] = this.onSet ? b : 2 * a * b + this.c[1];
      len++;
    }
    let trap = 1e10;
    for (let j = Math.max(1, s.start - 4000); j < s.start; j++) trap = Math.min(trap, this.x[j] ** 2 + this.y[j] ** 2);
    return { x, y, length: len, start: s.start, dr: s.dr, di: s.di, trap };
  }

  /** Cached for sample(): valid until the view changes. */
  private ref: Reference | null = null;
  private readonly out: DeepSample = { n: 0, escaped: false, interior: false, m2: 0, de: 0, trap: 0, spread: 0 };

  /** One pixel at view offset (ux, uy), in float64. The result object is reused. */
  sample(ux: number, uy: number, iter = 1500): DeepSample {
    if (!this.ref || this.ref.length < 2 || this.refIter < iter) { this.ref = this.reference(MAX_REACH, 2 ** -46, iter); this.refIter = iter; }
    const { x, y, length, start, dr, di } = this.ref, [cr, ci] = this.c, o = this.out;
    let dx = dr * ux - di * uy, dy = dr * uy + di * ux;
    const unit = Math.hypot(dr, di);
    let m = 0, n = 0, main = true, Zx = x[0], Zy = y[0], hx = 0, hy = 0;
    let zx = Zx + dx, zy = Zy + dy, m2 = zx * zx + zy * zy, trap = this.ref.trap;
    let ex = 1, ey = 0;
    o.escaped = o.interior = false;
    while (n < iter) {
      const tx = 2 * (zx * ex - zy * ey);
      ey = 2 * (zx * ey + zy * ex);
      ex = tx;
      const ax = 2 * Zx + dx, ay = 2 * Zy + dy, nx = ax * dx - ay * dy;
      dy = ax * dy + ay * dx;
      dx = nx;
      n++;
      if (main) { m++; Zx = x[m]; Zy = y[m]; }
      else { const t = hx * hx - hy * hy + cr; hy = 2 * hx * hy + ci; hx = t; Zx = hx; Zy = hy; }
      zx = Zx + dx;
      zy = Zy + dy;
      m2 = zx * zx + zy * zy;
      if (m2 < trap) trap = m2;
      if (m2 > 4096) { o.escaped = true; break; }
      if (ex * ex + ey * ey < 1e-24) { o.interior = true; break; }
      if (m2 < dx * dx + dy * dy || (main && m >= length - 1) || Zx * Zx + Zy * Zy > 1e8) {
        // continue on the critical orbit, which starts at 0 (perturb.ts)
        dx = zx; dy = zy; main = false; hx = hy = Zx = Zy = 0;
      }
    }
    const a = Math.hypot(ex, ey) * unit;
    o.n = start + n;
    o.m2 = m2;
    o.trap = trap;
    o.spread = a;
    o.de = o.escaped ? (0.5 * Math.sqrt(m2) * Math.log(m2)) / a : 0;
    return o;
  }
  private refIter = 0;

  /** The centre to `digits` decimal places. Pulled back like everything else, but on BigInt. */
  coordinate(digits: number): FixC {
    const bits = Math.ceil(digits * Math.log2(10)) + 64;
    // symbols beyond the requested precision cannot change it
    let m = 0, a = 0;
    while (m < this.n && a < bits) { a += Math.log2(2 * Math.hypot(this.x[m], this.y[m])); m++; }
    const cr = toFixed(this.c[0], bits), ci = toFixed(this.c[1], bits);
    let z: FixC = { re: toFixed(this.x[m], bits), im: toFixed(this.y[m], bits), bits };
    for (let j = m - 1; j >= 0; j--) {
      const r = sqrtC(z.re - cr, z.im - ci, bits);
      // the root on the side of Z_j: compare along its larger component
      const same = Math.abs(this.x[j]) > Math.abs(this.y[j]) ? r.re > 0n === this.x[j] > 0 : r.im > 0n === this.y[j] > 0;
      z = same ? r : { re: -r.re, im: -r.im, bits };
    }
    return z;
  }

  /** s = σ/A_K as mantissa · 2^exponent (complex mantissa). */
  scaleParts(): { re: number; im: number; exp: number } {
    let re = 1, im = 0, exp = 0;
    for (let j = 0; j < this.k; j++) {
      const t = 2 * (re * this.x[j] - im * this.y[j]);
      im = 2 * (re * this.y[j] + im * this.x[j]);
      re = t;
      const e = Math.floor(Math.log2(Math.hypot(re, im)));
      re /= 2 ** e;
      im /= 2 ** e;
      exp += e;
    }
    const m = re * re + im * im;
    return { re: (this.sr * re + this.si * im) / m, im: (this.si * re - this.sr * im) / m, exp: -exp };
  }

  // ─── internals ──────────────────────────────────────────────────────────────

  private room(n: number): void {
    if (n < this.x.length) return;
    const size = Math.max(n + 1, 2 * this.x.length);
    const grow = (a: Float64Array) => { const b = new Float64Array(size); b.set(a); return b; };
    this.x = grow(this.x); this.y = grow(this.y); this.bx = grow(this.bx); this.by = grow(this.by);
  }

  /** log₂|A_K| and arg A_K. */
  private measure(): void {
    let l = 0, a = 0;
    for (let j = 0; j < this.k; j++) { l += Math.log2(2 * Math.hypot(this.x[j], this.y[j])); a += Math.atan2(this.y[j], this.x[j]); }
    this.log2A = l;
    this.argA = a;
    this.ref = null;
  }

  /**
   * Recompute the orbit backwards for parameter c, each root nearest to the old one. False (and no
   * change) when some root was close to undecided.
   */
  private pull(c: C): boolean {
    const { x, y, bx, by, n } = this;
    let zx = x[n], zy = y[n];
    if (this.onSet) [zx, zy] = beta(c); // the end of the chain rides on β(c)
    bx[n] = zx;
    by[n] = zy;
    for (let j = n - 1; j >= 0; j--) {
      const [a, b] = csqrt(zx - c[0], zy - c[1]);
      const dot = a * x[j] + b * y[j];
      if (Math.abs(dot) < 0.35 * Math.hypot(a, b) * Math.hypot(x[j], y[j]) && j < this.k + 8) return false;
      zx = dot < 0 ? -a : a;
      zy = dot < 0 ? -b : b;
      bx[j] = zx;
      by[j] = zy;
    }
    this.x = bx; this.y = by; this.bx = x; this.by = y;
    return true;
  }

  /** Free centre: iterate on past K, and end the orbit where it has expanded the most. */
  private lookAhead(): void {
    this.room(this.k + LOOK);
    let g = 0, best = 0;
    this.n = this.k;
    for (let j = this.k; j < this.k + LOOK; j++) {
      const a = this.x[j], b = this.y[j];
      if (a * a + b * b > 1e6) break;
      g += Math.log2(2 * Math.hypot(a, b) + 1e-300);
      this.x[j + 1] = a * a - b * b + this.c[0];
      this.y[j + 1] = 2 * a * b + this.c[1];
      if (g > best) { best = g; this.n = j + 1; }
    }
  }

  /** The points spelled by `word`, ending on β. */
  private chain(word: number[]): [Float64Array, Float64Array] {
    const x = new Float64Array(word.length + 1), y = new Float64Array(word.length + 1);
    let [a, b] = beta(this.c);
    x[word.length] = a;
    y[word.length] = b;
    for (let j = word.length - 1; j >= 0; j--) {
      [a, b] = csqrt(a - this.c[0], b - this.c[1]);
      if (word[j]) { a = -a; b = -b; }
      x[j] = a;
      y[j] = b;
    }
    return [x, y];
  }

  /** Replace the orbit from index m on, and bring the earlier part into line. */
  private splice(m: number, [x, y]: [Float64Array, Float64Array]): void {
    this.room(m + x.length);
    this.x.set(x, m);
    this.y.set(y, m);
    this.n = m + x.length - 1;
    for (let j = m - 1; j >= 0; j--) {
      let [a, b] = csqrt(this.x[j + 1] - this.c[0], this.y[j + 1] - this.c[1]);
      if (a * this.x[j] + b * this.y[j] < 0) { a = -a; b = -b; }
      if (a === this.x[j] && b === this.y[j]) break; // nothing changes further down
      this.x[j] = a;
      this.y[j] = b;
    }
  }

  /** Move K until |σ| is in range, extending the orbit as needed. */
  private settle(): void {
    for (;;) {
      const s = Math.hypot(this.sr, this.si);
      if (s < LO && this.k < MAX_SYMBOLS) {
        if (this.onSet && this.n - this.k < LOOK) this.splice(this.n, this.chain(Array.from({ length: CHUNK }, () => this.nextSymbol())));
        else if (!this.onSet && this.k >= this.n) { this.lookAhead(); if (this.k >= this.n) break; }
        const a = 2 * this.x[this.k], b = 2 * this.y[this.k];
        if (Math.hypot(a, b) < CRITICAL) break;
        const t = this.sr * a - this.si * b;
        this.si = this.sr * b + this.si * a;
        this.sr = t;
        this.k++;
      } else if (s > HI && this.k > 0) {
        this.k--;
        const a = 2 * this.x[this.k], b = 2 * this.y[this.k], m = a * a + b * b;
        const t = (this.sr * a + this.si * b) / m;
        this.si = (this.si * a - this.sr * b) / m;
        this.sr = t;
      } else break;
    }
    if (!this.onSet) this.lookAhead();
    this.measure();
  }

  /** First non-linear step for offsets up to R, and the linear map d = σ / Π_{j ≥ start} 2Z_j into it. */
  private start(R: number, eps: number): { start: number; dr: number; di: number } {
    const s = Math.hypot(this.sr, this.si) * R;
    let br = 1, bi = 0, at = this.k, dr = this.sr, di = this.si;
    for (let j = this.k - 1; j >= 0; j--) {
      const a = 2 * this.x[j], b = 2 * this.y[j];
      const t = br * a - bi * b;
      bi = br * b + bi * a;
      br = t;
      const B = Math.hypot(br, bi), off = s / B;
      if (off > eps * Math.hypot(a, b)) {
        at = j;
        dr = (this.sr * br + this.si * bi) / (B * B);
        di = (this.si * br - this.sr * bi) / (B * B);
      }
      if (off < 2 ** -90) break;
    }
    return { start: at, dr, di };
  }
}
