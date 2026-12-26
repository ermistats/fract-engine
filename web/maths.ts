/** The right-hand panel: what the engine measured, what it solved, and what it is doing right now. */
import {
  attractingCycle, beta, cFromMultiplier, FPS, INTERVAL_CLASSES, intervalRatio, multiplierOf, TAU, voicesAt, type Analysis, type C, type DeepView, type Isomorph, type Motion,
} from './engine.ts';
import type { LiveFeed } from './live.ts';
import type { Palette } from './palettes.ts';
import type { FractalType } from './render/registry.ts';
import { depthAt } from './render/solved.ts';
import type { StageSignal } from './render/stage.ts';
import { BULB, DEEP_VIEW, EQUATIONS } from './formulas.ts';
import { complex, INK, mmss, noteName, Plot } from './plot.ts';

export interface PanelTrack { iso: Isomorph; pcm: Float32Array }
export interface PanelFrame {
  /** Seconds, or null before playback. */
  t: number | null;
  /** Redraw everything that moves. */
  active: boolean;
  signal: StageSignal | null;
  feed: LiveFeed | null;
  /** Where the view is, when it is deeper than plain coordinates. */
  deep: DeepView | null;
}

const LOG2_10 = Math.log2(10);
const f = (v: number, d = 3) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
const zoomText = (log2: number) => { const e = log2 / LOG2_10; return e < 4 ? `${(10 ** e).toFixed(e < 1 ? 2 : 0)}×` : `10^${e.toFixed(1)}`; };
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', text = ''): HTMLElementTagNameMap[K] => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
};

/** A definition list that only touches the DOM where a value changed. */
class Rows {
  private readonly dl = el('dl');
  private keys = '';
  private cells: HTMLElement[] = [];
  constructor(parent: Element) { parent.append(this.dl); }
  set(rows: [string, string][]): void {
    const keys = rows.map(r => r[0]).join('|');
    if (keys !== this.keys) {
      this.keys = keys;
      this.dl.replaceChildren(...rows.flatMap(([k]) => [el('dt', '', k), el('dd')]));
      this.cells = [...this.dl.querySelectorAll('dd')];
    }
    rows.forEach(([, v], i) => { if (this.cells[i].textContent !== v) this.cells[i].textContent = v; });
  }
}

interface Section { box: HTMLDetailsElement; body: HTMLElement; need: HTMLElement | null }

/** Inked Mandelbrot set: silhouette, outline and escape-time contours. */
function mandelbrot(cx: number, cy: number, scale: number, w: number, h: number, iter: number): HTMLCanvasElement {
  const n = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ci = cy + (h / 2 - y - 0.5) * scale;
    for (let x = 0; x < w; x++) {
      const cr = cx + (x + 0.5 - w / 2) * scale;
      const q = (cr - 0.25) ** 2 + ci * ci;
      if (q * (q + cr - 0.25) <= 0.25 * ci * ci || (cr + 1) ** 2 + ci * ci <= 0.0625) { n[y * w + x] = -1; continue; }
      let zr = 0, zi = 0, i = 0, m = 0;
      for (; i < iter; i++) {
        const t = zr * zr - zi * zi + cr;
        zi = 2 * zr * zi + ci;
        zr = t;
        m = zr * zr + zi * zi;
        if (m > 256) break;
      }
      n[y * w + x] = i >= iter ? -1 : i + 1 - Math.log2(Math.log2(m) / 2);
    }
  }
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d')!, img = g.createImageData(w, h);
  const level = (v: number) => (v < 0 ? 1e9 : v < 3 ? -1 : Math.floor(Math.log2(v) * 2.5));
  for (let i = 0; i < n.length; i++) {
    const x = i % w, y = (i - x) / w;
    const inside = n[i] < 0;
    const near = [x > 0 ? n[i - 1] : n[i], x < w - 1 ? n[i + 1] : n[i], y > 0 ? n[i - w] : n[i], y < h - 1 ? n[i + w] : n[i]];
    const v = inside ? (near.some(k => k >= 0) ? 140 : 30)
      : [near[1], near[3]].some(k => k >= 0 && level(k) !== level(n[i])) ? 38 : 0;
    if (v) img.data.set([v, v, v + 3, 255], i * 4);
  }
  g.putImageData(img, 0, 0);
  return c;
}

export class MathsPanel {
  private track: PanelTrack | null = null;
  private analysis: Analysis | null = null;
  private motion: Motion | null = null;
  private solved = true;
  private style: FractalType = 'julia';
  private accent: string = INK.text;
  private palette: Palette | null = null;
  private lastProbe = 0;

  private readonly secs: Section[] = [];
  private readonly eq: HTMLElement;
  private readonly why: HTMLElement;
  private readonly mapRows: Rows;
  private readonly here: Section;
  private readonly path40: Plot;
  private readonly hereRows: Rows;
  private readonly where: HTMLElement;
  private whereAt = 0;
  private whereKey = '';
  private readonly lanes: Plot;
  private readonly sigRows: Rows;
  private readonly spec: Plot;
  private readonly specRows: Rows;
  private readonly hist: Plot;
  private readonly harmRows: Rows;
  private readonly dwell: Plot;
  private readonly dwellRows: Rows;
  private readonly plane: Plot;
  private readonly loupe: Plot;
  private readonly planeRows: Rows;
  private readonly orbit: Plot;
  private readonly orbitRows: Rows;
  private readonly dimPlot: Plot;
  private readonly higPlot: Plot;
  private readonly dimRows: Rows;
  private readonly bits: HTMLElement[];
  private readonly tape: Plot;
  private readonly dive: Plot;
  private readonly digits: [HTMLElement, HTMLElement][];
  private readonly symRows: Rows;
  private readonly dial: Plot;
  private readonly trackRows: Rows;

  private planeImg: HTMLCanvasElement | null = null;
  private loupeImg: HTMLCanvasElement | null = null;
  private loupeWin = { cx: 0, cy: 0, half: 1 };
  private path: Float64Array = new Float64Array(0);
  private lit = -1;

  constructor(root: HTMLElement) {
    const sec = (title: string, why: string, needsTrack: boolean): HTMLElement => {
      const box = el('details', 'sec');
      box.open = true;
      const head = el('summary');
      head.append(el('h2', '', title));
      const need = needsTrack ? el('p', 'need', 'Needs a whole track. Open a file to see this.') : null;
      const body = el('div', 'body');
      if (why) body.append(el('p', 'why', why));
      box.append(head, ...(need ? [need] : []), body);
      if (need) { need.style.padding = '0 16px 14px'; need.hidden = true; }
      root.append(box);
      this.secs.push({ box, body, need });
      return body;
    };

    let b = sec('Equation', '', false);
    this.eq = el('div', 'eq');
    this.why = el('p', 'why');
    b.append(this.eq);
    this.mapRows = new Rows(b);
    b.append(this.why);

    b = sec('Where you are', 'The view as an address: one half-plane per step, the bar marks the symbol it sits on. The orbit is computed backwards, so no step loses precision, and σ is held while c moves, so the detail stays put.', false);
    this.here = this.secs[this.secs.length - 1];
    this.here.box.hidden = true;
    b.insertAdjacentHTML('afterbegin', `<div class="eq">${DEEP_VIEW.join('')}</div>`);
    this.path40 = new Plot(b, 44, 'Symbols of the view’s address around the current one');
    this.hereRows = new Rows(b);
    this.where = el('p', 'digits');
    b.append(this.where);

    b = sec('Signal', '', false);
    this.lanes = new Plot(b, 126, 'Loudness, brightness and spread over the last eight seconds');
    this.sigRows = new Rows(b);

    b = sec('Spectrum and voices', 'An 8192-point spectrum around this moment. Each voice is a fundamental found by removing the previous voice’s overtones.', true);
    this.spec = new Plot(b, 120, 'Spectrum with the voices found in it');
    this.specRows = new Rows(b);

    b = sec('Harmony → rotation number', 'Weight of every interval between voices over the whole track, folded into one octave.', true);
    this.hist = new Plot(b, 116, 'Histogram of intervals in cents');
    this.harmRows = new Rows(b);

    b = sec('Harmony over time', 'Votes for each interval every two seconds, and the sequence that explains them with the fewest changes. Each interval a:b is the bulb (a − b)/a of the Mandelbrot set. c is placed in it by the multiplier λ of its cycle, so the music cannot push it out, and it changes bulbs through their two roots.', true);
    b.insertAdjacentHTML('beforeend', `<div class="eq">${BULB.join('')}</div>`);
    this.dwell = new Plot(b, 11 * 11 + 16, 'Interval votes over the track and the decoded sequence');
    this.dwellRows = new Rows(b);

    b = sec('Parameter plane', 'Where c lives. Circles are the solved points, the path is c over the whole track. Dotted: every c with the whole track’s rotation number.', false);
    this.plane = new Plot(b, 226, 'The Mandelbrot set with the ray and the current c');
    this.loupe = new Plot(b, 226, 'Magnified: the path of c, the solutions and the current c');
    this.planeRows = new Rows(b);

    b = sec('Critical orbit', 'The orbit of 0 under z² + c decides the shape: if it stays bounded the set is connected, and the cycle it settles on turns around α.', false);
    this.orbit = new Plot(b, 230, 'The orbit of zero for the current c');
    this.orbitRows = new Rows(b);

    b = sec('Dimension', 'Left: dimension of J along the ray, solved for the track’s value. Right: the regression that value comes from.', true);
    const pair = el('div', 'pair');
    b.append(pair);
    const l = el('div'), r = el('div');
    pair.append(l, r);
    this.dimPlot = new Plot(l, 140, 'Hausdorff dimension against the multiplier r');
    this.higPlot = new Plot(r, 140, 'Higuchi regression: curve length against stride');
    this.dimRows = new Rows(b);

    b = sec('Symbols', 'The bar’s accents, then one bit per eighth note of the track: up when it is brighter than the last. The digits are the point those bits spell; they light up as the zoom needs them.', true);
    const bar = el('div', 'bits');
    this.bits = Array.from({ length: 8 }, () => el('span'));
    bar.append(...this.bits);
    b.append(bar);
    this.tape = new Plot(b, 44, 'The contour bits around the playhead');
    this.dive = new Plot(b, 84, 'Zoom depth over the track');
    this.digits = [0, 1].map(() => {
      const p = el('p', 'digits'), on = el('b'), off = el('span');
      p.append(on, off);
      b.append(p);
      return [on, off] as [HTMLElement, HTMLElement];
    });
    this.symRows = new Rows(b);

    b = sec('Whole track', '', true);
    const d = el('div', 'dial');
    b.append(d);
    const left = el('div'), right = el('div');
    d.append(left, right);
    this.dial = new Plot(left, 148, 'The track around a dial: length is loudness, colour is brightness');
    this.trackRows = new Rows(right);
  }

  setPalette(p: Palette, accent: string): void { this.palette = p; this.accent = accent; this.stale(); }

  setStyle(s: FractalType): void {
    this.style = s;
    this.eq.innerHTML = EQUATIONS[s].eq.join('');
    this.why.textContent = EQUATIONS[s].why;
  }

  /** A new track or none (live sound), and what moves its c. */
  setTrack(track: PanelTrack | null, motion: Motion | null, solved: boolean): void {
    const same = track === this.track;
    this.track = track;
    this.solved = solved;
    this.analysis = track?.iso.analysis ?? null;
    this.motion = motion;
    for (const s of this.secs) if (s.need) { s.need.hidden = !!track; s.body.hidden = !track; }
    if (!same && track) {
      this.lit = -1;
      this.bits.forEach((e, i) => { e.textContent = String(track.iso.word[i]); e.className = track.iso.word[i] ? 'one' : ''; });
    }
    // changes of bulb take seconds: more steps when there are any
    this.path = motion?.path(motion.stops.length ? 2400 : 400) ?? new Float64Array(0);
    this.loupeImg = null;
    this.stale();
  }

  private stale(): void {
    for (const p of [this.path40, this.lanes, this.spec, this.hist, this.dwell, this.plane, this.loupe, this.orbit, this.dimPlot, this.higPlot, this.tape, this.dive, this.dial]) p.dirty = true;
  }

  /** The c on display. */
  private cNow(fr: PanelFrame): C | null {
    if (this.track && (this.style === 'loop' || this.style === 'address')) return this.track.iso.lock.c;
    return fr.signal?.c ?? null;
  }

  frame(fr: PanelFrame): void {
    const on = (p: Plot) => fr.active || p.dirty;
    const c = this.cNow(fr);
    this.mapRows.set(this.styleRows(fr, c));
    this.drawHere(fr);
    if (on(this.lanes)) this.drawLanes(fr);
    if (c && on(this.plane)) this.drawPlane(c);
    if (c && on(this.loupe)) this.drawLoupe(c, fr.t);
    if (c && on(this.orbit)) this.drawOrbit(c);
    const tr = this.track;
    if (!tr) return;
    if (on(this.spec)) this.drawSpectrum(fr);
    if (this.hist.dirty) this.drawHistogram();
    if (on(this.dwell)) this.drawDwell(fr.t);
    if (c && on(this.dimPlot)) this.drawDimension(c);
    if (this.higPlot.dirty) this.drawHiguchi();
    if (on(this.tape)) this.drawTape(fr.t);
    if (on(this.dive)) this.drawDive(fr.t);
    if (on(this.dial)) this.drawDial(fr.t);
  }

  // ─── equation ───────────────────────────────────────────────────────────────

  private styleRows(fr: PanelFrame, c: C | null): [string, string][] {
    const iso = this.track?.iso, g = fr.signal;
    const deep = g?.deep;
    switch (this.style) {
      case 'julia': {
        if (!c) return [['c', 'listening…']];
        const w = multiplierOf(c), at = this.motion?.stop(fr.t ?? 0);
        if (at) {
          const { stop, inside } = at;
          return [
            ['c', complex(c[0], c[1])],
            ['bulb', inside ? `${stop.p}/${stop.q}, ${stop.q} arms` : `changing to ${stop.p}/${stop.q}`],
            ['λ at rest', f(stop.lambda, 4)],
            ['dim J at rest / track', `${f(stop.dim, 4)}${stop.clamped ? ' (nearest)' : ''} / ${f(iso!.target, 4)}`],
          ];
        }
        return [
          ['c', complex(c[0], c[1])],
          ['r = |f′(α)|', f(w.r, 5)],
          ['ρ', `${f(w.turns, 5)}${iso && this.solved ? ` around ${iso.rotation.p}/${iso.rotation.q}` : ''}`],
          ...(iso && this.solved ? [['dim J at rest / track', `${f(iso.lock.dim, 4)} / ${f(iso.target, 4)}`] as [string, string]] : []),
        ];
      }
      case 'loop': {
        const L = iso?.loop;
        if (!iso || !L) return [['loop', iso ? 'this bar spells no short cycle' : 'needs a track']];
        const bars = (fr.t ?? 0) / (8 * iso.bar.slotSec), per = L.period / iso.word.length;
        return [
          ['word', `${iso.word.join('')} (period ${L.period})`],
          ['z*', complex(L.z[0], L.z[1])],
          ['Λ', complex(L.multiplier[0], L.multiplier[1], 2)],
          ['|Λ|, zoom per loop', `${f(Math.hypot(...L.multiplier), 2)}×`],
          ['arg Λ', `${f(Math.atan2(L.multiplier[1], L.multiplier[0]) / TAU, 4)} turns`],
          ['through the loop', `${Math.floor(((bars / per) % 1) * 100)} %`],
          ...(deep ? [['steps skipped', String(deep.skipped)] as [string, string]] : []),
        ];
      }
      case 'address': {
        if (!iso) return [['address', 'needs a track']];
        const k = Math.min(iso.contour.length, Math.floor((fr.t ?? 0) / iso.bar.slotSec));
        return [
          ['symbol', `${k} of ${iso.contour.length}`],
          ['zoom', deep ? zoomText(-deep.log2Scale) : '…'],
          ['at the end', zoomText(iso.depth[iso.depth.length - 1])],
          ...(deep ? [
            ['steps done as one product', String(deep.skipped)],
            ['offset left for the GPU', `10^${f(deep.log2Offset / LOG2_10, 1)}`],
          ] as [string, string][] : []),
          ['precision of z*', `${iso.address.bits} bits`],
        ];
      }
      case 'dragon': {
        if (!iso) return [['dragon', 'needs a track']];
        const n = 65536, k = Math.floor(((fr.t ?? 0) / iso.analysis.stats.duration) * n);
        return [['order', '16'], ['cells', n.toLocaleString('en')], ['slice', `${k.toLocaleString('en')}, ${((iso.analysis.stats.duration / n) * 1000).toFixed(2)} ms each`]];
      }
    }
  }

  /** The deep view: its address, its scale and its coordinate. */
  private drawHere(fr: PanelFrame): void {
    const d = fr.deep, p = this.path40;
    if (this.here.box.hidden !== !d) { this.here.box.hidden = !d; p.dirty = true; }
    if (!d) return;
    const zoom = Math.log2(1.55) - d.log2Scale, turns = d.angle / TAU;
    this.hereRows.set([
      ['zoom', zoomText(zoom)],
      ['symbol K', d.k.toLocaleString('en')],
      ['turned by following c', `${f(turns - Math.round(turns), 3)} turns`],
      ['centre', d.onSet ? 'on J, spelled by the track' : d.headroom > 0 ? 'free' : 'nothing of J nearby'],
    ]);
    // the coordinate costs big-number square roots: a few times a second, in full only at rest
    const now = performance.now(), need = Math.max(8, Math.ceil(zoom / LOG2_10) + 4), full = !fr.active && need <= 1200;
    const digits = full ? need : Math.min(need, 160), key = `${full}|${d.k}|${d.c[0]}|${d.center[0]}`;
    if (key !== this.whereKey && now - this.whereAt > (full ? 120 : 330)) {
      this.whereKey = key;
      this.whereAt = now;
      const [re, im] = d.coordinate(digits).map(s => (s.length > 190 ? `${s.slice(0, 80)} … ${s.slice(-100)}` : s));
      this.where.textContent = `${re}  ${im} i${digits < need ? `  (first ${digits} of ${need.toLocaleString('en')} digits)` : `  (${need.toLocaleString('en')} digits)`}`;
    }
    if (!(fr.active || p.dirty) || !p.begin()) return;
    const w = 9, mid = p.w / 2;
    const from = d.k - Math.ceil(mid / w);
    d.address(from, d.k + Math.ceil(mid / w)).forEach((symbol, j) => {
      if (symbol < 0) return;
      const i = from + j;
      p.g.fillStyle = i < d.k ? this.accent : INK.line2;
      p.g.fillRect(mid + (i - d.k) * w + 1, symbol ? 4 : 23, w - 2, 17);
    });
    p.line(mid, 0, mid, p.h, INK.text);
  }

  // ─── plots ──────────────────────────────────────────────────────────────────

  private drawLanes(fr: PanelFrame): void {
    const p = this.lanes, W = 8, n = Math.round(W * FPS);
    const feed = fr.feed, a = this.analysis?.features;
    const now = feed ? feed.frames - 1 : Math.floor((fr.t ?? 0) * FPS);
    const series: [string, ArrayLike<number> | null][] = feed
      ? [['loudness', feed.amp], ['brightness', feed.freq], ['spread', feed.tex]]
      : [['loudness', a?.amp ?? null], ['brightness', a?.freq ?? null], ['spread', a?.texture ?? null]];
    const get = (s: ArrayLike<number>, i: number) => (feed ? (i < 0 || i <= feed.frames - s.length ? NaN : s[i % s.length]) : i < 0 ? NaN : s[i] ?? NaN);
    const st = feed?.snapshot ?? this.analysis?.stats;
    if (st) {
      const t = fr.t ?? 0, bars = t / ((60 / (st.bpm >= 40 && st.bpm <= 260 ? st.bpm : 120)) * 4);
      this.sigRows.set([
        ['tempo', `${Math.round(st.bpm)} BPM`],
        feed ? ['heard', `${feed.heardSec.toFixed(0)} s`] : ['bar.beat', `${Math.floor(bars) + 1}.${Math.floor((bars % 1) * 4) + 1}`],
        ['beat pulse', f(fr.signal?.pulse ?? 0, 2)],
      ]);
    }
    if (!p.begin()) return;
    const x0 = 74, x1 = p.w - 40, H = 34;
    for (let s = 1; s < W; s++) p.line(x0 + ((x1 - x0) * s) / W, 0, x0 + ((x1 - x0) * s) / W, 3 * 42 - 8, INK.line);
    series.forEach(([name, s], k) => {
      const y = k * 42;
      p.text(name, 0, y + H - 2, INK.text2);
      p.line(x0, y + H + 0.5, x1, y + H + 0.5, INK.line2);
      if (!s) return;
      p.path(n, i => x0 + ((x1 - x0) * i) / (n - 1), i => y + H - get(s, now - n + 1 + i) * (H - 4), k ? INK.text2 : this.accent);
      const v = get(s, now);
      p.text(Number.isFinite(v) ? v.toFixed(2) : '–', p.w, y + H - 2, INK.text, 'right');
    });
  }

  private drawSpectrum(fr: PanelFrame): void {
    const p = this.spec, tr = this.track!;
    const now = performance.now();
    if (!p.dirty && now - this.lastProbe < 50) return;
    if (!p.begin()) return;
    this.lastProbe = now;
    const t = fr.t ?? tr.iso.analysis.stats.duration / 2;
    const { voices, spectrum, binHz } = voicesAt(tr.pcm, t);
    const lo = Math.log2(50), hi = Math.log2(6000), H = p.h - 26;
    const X = (hz: number) => ((Math.log2(hz) - lo) / (hi - lo)) * p.w;
    const Y = (db: number) => 12 + H * Math.min(1, Math.max(0, -db / 80));
    for (const hz of [100, 200, 500, 1000, 2000, 5000]) { p.line(X(hz), 12, X(hz), 12 + H); p.text(hz < 1000 ? `${hz}` : `${hz / 1000}k`, X(hz), p.h - 2, INK.text3, 'center'); }
    // loudest bin per pixel column
    const col = new Float32Array(Math.ceil(p.w)).fill(-120);
    for (let k = 4; k < spectrum.length; k++) {
      const x = X(k * binHz);
      if (x >= 0 && x < p.w) col[Math.floor(x)] = Math.max(col[Math.floor(x)], 20 * Math.log10(spectrum[k] + 1e-9));
    }
    for (let x = 1; x < col.length; x++) if (col[x] === -120) col[x] = col[x - 1];
    p.path(col.length, x => x + 0.5, x => Y(col[x]), INK.text2, 1);
    // strongest first; a name that would sit on another is left out
    const named: number[] = [];
    voices.forEach((v, i) => {
      const x = Math.min(p.w - 12, Math.max(12, X(v.hz)));
      p.line(X(v.hz), 12, X(v.hz), 12 + H, this.accent, i ? [3, 3] : []);
      if (named.some(n => Math.abs(n - x) < 26)) return;
      named.push(x);
      p.text(noteName(v.hz), x, 9, INK.text, 'center');
    });
    const [a, b] = [...voices].sort((x, y) => y.salience - x.salience);
    let iv = '–';
    if (a && b) {
      const c = Math.abs(1200 * Math.log2(a.hz / b.hz)) % 1200;
      if (c > 40 && c < 1160) { const r = intervalRatio(c); iv = `${c.toFixed(0)} cents ≈ ${r.p}/${r.q}`; } else iv = 'unison or octave';
    }
    this.specRows.set([['voices', voices.map(v => `${v.hz.toFixed(1)} Hz`).join('  ') || 'none'], ['strongest pair', iv]]);
  }

  private drawHistogram(): void {
    const p = this.hist, { harmony, rotation } = this.track!.iso, iv = harmony.interval;
    // the ratios tried, simplest first: the path walked down the Stern–Brocot tree
    let walk = '';
    if (iv) {
      let a = 0, b = 1, c = 1, d = 0;
      const nodes = ['1/1'];
      for (const s of iv.path) { if (s === 'R') { a += c; b += d; } else { c += a; d += b; } nodes.push(`${a + c}/${b + d}`); }
      walk = nodes.length > 7 ? [...nodes.slice(0, 3), '…', ...nodes.slice(-2)].join(' → ') : nodes.join(' → ');
    }
    this.harmRows.set([
      ['mode', iv ? `${iv.cents.toFixed(1)} cents, ${(iv.strength * 100).toFixed(0)} % of the weight` : 'no interval heard'],
      ['simplest ratio', iv ? `${iv.p}/${iv.q}, off by ${f(iv.error, 1)} cents` : '–'],
      ['Stern–Brocot path', walk || '–'],
      ['rotation number', `${rotation.p}/${rotation.q}${rotation.fromInterval ? '' : ' (from brightness)'}: ${rotation.q} arms`],
    ]);
    if (!p.begin()) return;
    const H = p.h - 30, sm = new Float64Array(1200);
    let max = 0;
    for (let i = 0; i < 1200; i++) {
      let v = 0;
      for (let k = -18; k <= 18; k++) v += harmony.histogram[(i + k + 1200) % 1200] * Math.exp((-k * k) / 72);
      sm[i] = v;
      if (i > 30 && i < 1170) max = Math.max(max, v);
    }
    const X = (c: number) => (c / 1200) * p.w;
    for (const [a, b] of [[9, 8], [6, 5], [5, 4], [4, 3], [7, 5], [3, 2], [8, 5], [5, 3], [9, 5], [15, 8]]) {
      const x = X(1200 * Math.log2(a / b)), hit = iv?.p === a && iv?.q === b;
      p.line(x, 14, x, 14 + H, hit ? this.accent : INK.line2);
      p.text(`${a}/${b}`, x, a === 7 || a === 15 || (a === 5 && b === 4) ? 9 : p.h - 4, hit ? INK.text : INK.text3, 'center');
    }
    p.path(1200, X, i => 14 + H - Math.min(1, sm[i] / (max || 1)) * (H - 2), INK.text, 1.25);
    p.line(0, 14 + H + 0.5, p.w, 14 + H + 0.5, INK.line2);
  }

  private drawDwell(t: number | null): void {
    const p = this.dwell, { harmony, analysis } = this.track!.iso, { votes, windowSec, progression } = harmony;
    const now = progression.find(s => (t ?? 0) < s.end) ?? progression[progression.length - 1];
    const k = now && INTERVAL_CLASSES[now.cls];
    this.dwellRows.set([
      ['now', now ? `${k.a}:${k.b}, ${(now.share * 100).toFixed(0)} % of the votes` : 'no interval heard'],
      ['until', now ? `${mmss(now.end)}, segment ${progression.indexOf(now) + 1} of ${progression.length}` : '–'],
    ]);
    if (!p.begin()) return;
    const x0 = 34, W = p.w - x0, h = 11, X = (s: number) => x0 + (s / analysis.stats.duration) * W, Y = (c: number) => (10 - c) * h;
    p.g.fillStyle = INK.text;
    votes.forEach((v, i) => {
      const sum = v.reduce((a, b) => a + b, 0);
      if (!(sum > 0)) return;
      v.forEach((x, c) => { p.g.globalAlpha = Math.min(0.5, (0.9 * x) / sum); p.g.fillRect(X(i * windowSec), Y(c), Math.max(1, (windowSec / analysis.stats.duration) * W), h - 1); });
    });
    p.g.globalAlpha = 1;
    INTERVAL_CLASSES.forEach((c, i) => p.text(`${c.a}:${c.b}`, x0 - 5, Y(i) + h - 2, now?.cls === i ? INK.text : INK.text3, 'right'));
    let last: number | null = null;
    for (const s of progression) {
      const y = Y(s.cls) + h / 2 - 0.5, a = X(s.start), b = Math.min(p.w, X(s.end));
      if (last !== null) p.line(a, last, a, y, this.accent);
      p.g.lineWidth = 2;
      p.line(a, y, b, y, this.accent);
      p.g.lineWidth = 1;
      last = y;
    }
    p.line(X(t ?? 0), 0, X(t ?? 0), 11 * h, INK.text);
    p.text('0:00', x0, p.h - 3);
    p.text(mmss(analysis.stats.duration), p.w, p.h - 3, INK.text3, 'right');
  }

  /** The ray, its solutions and c on either view of the parameter plane. */
  private overlay(p: Plot, X: (re: number) => number, Y: (im: number) => number, c: C): void {
    const iso = this.track?.iso;
    if (iso && this.solved) {
      const pts = Array.from({ length: 90 }, (_, i) => cFromMultiplier(iso.rotation.turns, (i / 89) * 1.9));
      p.g.setLineDash([2, 3]);
      p.path(pts.length, i => X(pts[i][0]), i => Y(pts[i][1]), INK.text3, 1);
      p.g.setLineDash([]);
      if (this.motion?.stops.length) for (const { c: [re, im] } of this.motion.stops) p.dot(X(re), Y(im), 3.5, INK.text, true);
      else for (const l of iso.locks) p.dot(X(l.c[0]), Y(l.c[1]), l === iso.lock ? 5 : 3.5, l === iso.lock ? INK.text : INK.text3, true);
    }
    p.dot(X(c[0]), Y(c[1]), 3, this.accent);
  }

  private drawPlane(c: C): void {
    const p = this.plane;
    const w = multiplierOf(c);
    this.planeRows.set([['c', complex(c[0], c[1], 6)], ['w = f′(α)', `${f(w.r, 4)} at ${f(w.turns, 4)} turns`]]);
    if (!p.begin()) return;
    const cx = -0.62, cy = 0.33, s = 2.95 / p.w;
    const W = Math.round(p.w * p.dpr), H = Math.round(p.h * p.dpr);
    if (this.planeImg?.width !== W || this.planeImg.height !== H) this.planeImg = mandelbrot(cx, cy, 2.95 / W, W, H, 200);
    p.g.drawImage(this.planeImg, 0, 0, p.w, p.h);
    const X = (re: number) => p.w / 2 + (re - cx) / s, Y = (im: number) => p.h / 2 - (im - cy) / s;
    p.line(X(0), 0, X(0), p.h, INK.line2);
    p.line(0, Y(0), p.w, Y(0), INK.line2);
    p.text('Re c', p.w, Y(0) - 4, INK.text3, 'right');
    p.text('Im c', X(0) + 4, 10);
    const b = this.window(), h = Math.max(4, b.half / s);
    p.g.strokeStyle = INK.text2;
    p.g.strokeRect(X(b.cx) - (h * p.w) / this.loupe.h, Y(b.cy) - h, (2 * h * p.w) / this.loupe.h, 2 * h);
    this.overlay(p, X, Y, c);
  }

  /** Loupe window: the path of c and the chosen solution, padded. `half` is half its height. */
  private window() {
    const iso = this.track?.iso;
    const pts = [...this.path];
    if (iso && this.solved && !this.motion?.stops.length) pts.push(...iso.lock.c);
    if (!pts.length) return { cx: -0.2, cy: 0.6, half: 0.45 };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < pts.length; i += 2) { x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]); y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]); }
    const k = this.loupe.w ? this.loupe.h / this.loupe.w : 0.6;
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, half: Math.max(0.01, ((y1 - y0) / 2) * 1.35, ((x1 - x0) / 2) * 1.35 * k) };
  }

  private drawLoupe(c: C, t: number | null): void {
    const p = this.loupe;
    if (!p.begin()) return;
    const W = Math.round(p.w * p.dpr), H = Math.round(p.h * p.dpr), win = this.window();
    if (!this.loupeImg || this.loupeImg.width !== W || win.half !== this.loupeWin.half || win.cx !== this.loupeWin.cx) {
      this.loupeWin = win;
      this.loupeImg = mandelbrot(win.cx, win.cy, (2 * win.half) / H, W, H, 700);
    }
    p.g.drawImage(this.loupeImg, 0, 0, p.w, p.h);
    const s = (2 * win.half) / p.h;
    const X = (re: number) => p.w / 2 + (re - win.cx) / s, Y = (im: number) => p.h / 2 - (im - win.cy) / s;
    const n = this.path.length / 2, now = t === null || !this.analysis ? n : Math.floor((t / this.analysis.stats.duration) * n);
    p.g.globalAlpha = 0.4;
    p.path(n, i => X(this.path[2 * i]), i => Y(this.path[2 * i + 1]), INK.text3, 1);
    p.g.globalAlpha = 1;
    p.path(now, i => X(this.path[2 * i]), i => Y(this.path[2 * i + 1]), this.accent, 1);
    this.overlay(p, X, Y, c);
    p.g.strokeStyle = INK.line2;
    p.g.strokeRect(0.5, 0.5, p.w - 1, p.h - 1);
    // scale bar: a round length near a quarter of the width
    const e = 10 ** Math.floor(Math.log10((p.w * s) / 4));
    p.line(10, p.h - 10, 10 + e / s, p.h - 10, INK.text2);
    p.text(String(+e.toPrecision(1)), 14 + e / s, p.h - 7, INK.text2);
  }

  private drawOrbit(c: C): void {
    const p = this.orbit;
    const cyc = attractingCycle(c, 64, 3000);
    const N = 600, x = new Float64Array(N), y = new Float64Array(N);
    let n = 0, green = 0;
    for (let a = 0, b = 0; n < N; n++) {
      x[n] = a;
      y[n] = b;
      const t = a * a - b * b + c[0];
      b = 2 * a * b + c[1];
      a = t;
      if (a * a + b * b > 1e6) { green = Math.log(Math.hypot(a, b)) / 2 ** (n + 1); n++; break; }
    }
    const w = multiplierOf(c);
    const al: C = [(w.r * Math.cos(TAU * w.turns)) / 2, (w.r * Math.sin(TAU * w.turns)) / 2], be = beta(c);
    this.orbitRows.set([
      ['orbit of 0', cyc ? `settles on a ${cyc.points.length}-cycle` : green ? `escapes after ${n} steps` : 'bounded, slow to settle'],
      green && !cyc ? ['Green’s function G(c)', green.toExponential(2)] : ['cycle multiplier', cyc ? f(cyc.multiplier, 4) : '–'],
      ['J is', green && !cyc ? 'dust (a Cantor set)' : 'connected'],
      ['α', complex(al[0], al[1], 4)],
      ['β', complex(be[0], be[1], 4)],
    ]);
    if (!p.begin()) return;
    const s = 2.7 / p.h, X = (v: number) => p.w / 2 + v / s, Y = (v: number) => p.h / 2 - v / s;
    p.line(0, Y(0), p.w, Y(0));
    p.line(X(0), 0, X(0), p.h);
    p.g.globalAlpha = 0.45;
    p.path(Math.min(n, 60), i => X(x[i]), i => Y(y[i]), INK.text3, 1);
    p.g.globalAlpha = 1;
    p.g.fillStyle = INK.text2;
    for (let i = 0; i < n; i++) p.g.fillRect(X(x[i]) - 0.75, Y(y[i]) - 0.75, 1.5, 1.5);
    if (cyc && cyc.points.length > 1) {
      const z = cyc.points;
      p.g.setLineDash([3, 3]);
      p.path(z.length + 1, i => X(z[i % z.length][0]), i => Y(z[i % z.length][1]), this.accent, 1);
      p.g.setLineDash([]);
      for (const q of z) p.dot(X(q[0]), Y(q[1]), 3.5, this.accent);
    }
    for (const [name, z] of [['0', [0, 0]], ['α', al], ['β', be]] as [string, C][]) {
      p.dot(X(z[0]), Y(z[1]), 3, INK.text, name !== '0');
      p.text(name, X(z[0]) + 6, Y(z[1]) - 5, INK.text);
    }
  }

  private drawDimension(c: C): void {
    const p = this.dimPlot, { iso } = this.track!;
    this.dimRows.set([
      ['track, Higuchi', `${f(iso.target, 4)} (R² ${f(iso.higuchi.r2, 4)})`],
      ['solved set, Hausdorff', `${f(iso.lock.dim, 4)}${iso.lock.clamped ? ', the most this ray allows' : ''}`],
      ...(Number.isFinite(iso.enclosure.lo + iso.enclosure.hi) ? [['between', `${f(iso.enclosure.lo, 4)} and ${f(iso.enclosure.hi, 4)}`] as [string, string]] : []),
      ['solutions r', iso.locks.map(l => `${l.r.toFixed(4)} ${l.connected ? 'connected' : 'dust'}`).join(', ')],
    ]);
    if (!p.begin()) return;
    const x0 = 22, x1 = p.w - 2, y0 = 8, y1 = p.h - 18;
    const X = (r: number) => x0 + ((r - 1) / 0.9) * (x1 - x0), Y = (d: number) => y1 - ((d - 0.6) / 1.4) * (y1 - y0);
    for (const d of [1, 1.5, 2]) { p.line(x0, Y(d), x1, Y(d)); p.text(d.toFixed(1), x0 - 4, Y(d) + 3, INK.text3, 'right'); }
    for (const r of [1, 1.3, 1.6, 1.9]) p.text(r.toFixed(1), X(r), p.h - 4, INK.text3, r === 1 ? 'left' : r === 1.9 ? 'right' : 'center');
    p.line(x0, Y(iso.target), x1, Y(iso.target), this.accent, [3, 3]);
    p.g.save();
    p.g.beginPath();
    p.g.rect(x0, y0 - 4, x1 - x0, y1 - y0 + 8);
    p.g.clip();
    p.path(iso.ray.r.length, i => X(iso.ray.r[i]), i => Y(iso.ray.dim[i]), INK.text);
    p.g.restore();
    for (const l of iso.locks) p.dot(X(l.r), Y(l.dim), l === iso.lock ? 4 : 3, l === iso.lock ? INK.text : INK.text3, true);
    if (this.solved && !this.motion?.stops.length) { const r = Math.max(1, Math.min(1.9, multiplierOf(c).r)); p.line(X(r), y0, X(r), y1, this.accent); }
  }

  private drawHiguchi(): void {
    const p = this.higPlot, { higuchi: h } = this.track!.iso;
    if (!p.begin() || h.x.length < 2) return;
    const x0 = 4, x1 = p.w - 4, y0 = 14, y1 = p.h - 18;
    const xa = h.x[h.x.length - 1], ya = Math.min(...h.y), yb = Math.max(...h.y);
    const X = (v: number) => x0 + ((v - xa) / -xa) * (x1 - x0), Y = (v: number) => y1 - ((v - ya) / (yb - ya || 1)) * (y1 - y0);
    p.line(x0, y1 + 4, x1, y1 + 4, INK.line2);
    p.path(2, i => X(i ? 0 : xa), i => Y(h.intercept + h.dim * (i ? 0 : xa)), this.accent);
    h.x.forEach((v, i) => p.dot(X(v), Y(h.y[i]), 2, INK.text));
    p.text(`slope ${h.dim.toFixed(3)}`, x0, 9, INK.text2);
    p.text('stride 20', x0, p.h - 3);
    p.text('1', x1, p.h - 3, INK.text3, 'right');
  }

  private drawTape(t: number | null): void {
    const p = this.tape, { iso } = this.track!;
    const pos = (t ?? 0) / iso.bar.slotSec, k = Math.floor(pos);
    const bar = t === null ? -1 : k % 8;
    this.bits.forEach((e, i) => e.classList.toggle('now', i === bar));
    const depth = depthAt(iso, t ?? 0), n = iso.contour.length;
    const lit = t === null ? 0 : Math.ceil(depth / LOG2_10);
    if (lit !== this.lit) {
      this.lit = lit;
      [iso.address.re, iso.address.im].forEach((s, i) => {
        const cut = Math.min(s.length, s.indexOf('.') + 1 + lit);
        this.digits[i][0].textContent = s.slice(0, cut);
        this.digits[i][1].textContent = s.slice(cut) + (i ? ' i' : '');
      });
    }
    const L = iso.loop;
    this.symRows.set([
      ['bar', L ? `${iso.word.join('')}, cycle of period ${L.period}` : `${iso.word.join('')}, no short cycle`],
      ['track', `${n} bits, now ${Math.min(k, n)}`],
      ['bits per symbol', f(iso.depth[n] / Math.max(1, n), 3)],
      ['stored in', `${iso.address.bits} bits = ${Math.floor(iso.address.bits / LOG2_10)} digits`],
    ]);
    if (!p.begin()) return;
    const w = 9, mid = p.w / 2;
    for (let i = Math.floor(pos - mid / w) - 1; i <= pos + mid / w + 1; i++) {
      if (i < 0 || i >= n) continue;
      const x = mid + (i - pos) * w, up = iso.contour[i];
      p.g.fillStyle = i < pos ? this.accent : INK.line2;
      p.g.fillRect(x + 1, up ? 4 : 23, w - 2, 17);
    }
    p.line(mid, 0, mid, p.h, INK.text);
  }

  private drawDive(t: number | null): void {
    const p = this.dive, { iso } = this.track!;
    if (!p.begin()) return;
    const d = iso.depth, n = d.length, max = d[n - 1] || 1, dur = iso.analysis.stats.duration;
    const y0 = 12, y1 = p.h - 14, X = (s: number) => (s / dur) * p.w, Y = (v: number) => y1 - (v / max) * (y1 - y0);
    p.line(0, y1, p.w, y1, INK.line2);
    p.path(n, i => X(i * iso.bar.slotSec), i => Y(d[i]), INK.text2);
    p.text(`10^${(max / LOG2_10).toFixed(0)}`, p.w, 9, INK.text2, 'right');
    p.text('zoom', 0, 9);
    p.text('0:00', 0, p.h - 2);
    p.text(mmss(dur), p.w, p.h - 2, INK.text3, 'right');
    if (t !== null) { p.line(X(t), y0, X(t), y1, this.accent); p.dot(X(t), Y(depthAt(iso, t)), 3, this.accent); }
  }

  private drawDial(t: number | null): void {
    const p = this.dial, { iso } = this.track!, st = iso.analysis.stats, mf = iso.multifractal;
    this.trackRows.set([
      ['length', mmss(st.duration)], ['tempo', `${st.bpm} BPM`], ['energy', `${(st.energy * 100).toFixed(0)} %`],
      ['centroid', `${st.brightness.toFixed(0)} Hz`], ['dimension', f(iso.target, 4)],
      ['Hurst h(2)', mf ? f(mf.hurst, 3) : '–'], ['its fit R²', mf ? f(mf.fit, 3) : '–'],
    ]);
    if (!p.begin()) return;
    const { amp, freq } = iso.analysis.features, B = 144, R = Math.min(p.w, p.h) / 2 - 2, cx = p.w / 2, cy = p.h / 2;
    const at = t === null ? 1 : t / st.duration;
    p.g.lineWidth = 1.6;
    for (let k = 0; k < B; k++) {
      const i0 = Math.floor((k * amp.length) / B), i1 = Math.max(i0 + 1, Math.floor(((k + 1) * amp.length) / B));
      let a = 0, b = 0;
      for (let i = i0; i < i1; i++) { a += amp[i]; b += freq[i]; }
      a /= i1 - i0;
      b /= i1 - i0;
      const th = (k / B) * TAU - TAU / 4, r0 = R * 0.4, r1 = r0 + R * 0.6 * a;
      p.g.globalAlpha = k / B <= at ? 1 : 0.3;
      p.g.strokeStyle = this.palette?.light ? INK.text2 : this.palette?.css(0.4 + 0.6 * b) ?? INK.text2;
      p.g.beginPath();
      p.g.moveTo(cx + r0 * Math.cos(th), cy + r0 * Math.sin(th));
      p.g.lineTo(cx + r1 * Math.cos(th), cy + r1 * Math.sin(th));
      p.g.stroke();
    }
    p.g.globalAlpha = 1;
    p.g.lineWidth = 1;
    if (t !== null) { const th = at * TAU - TAU / 4; p.line(cx + R * 0.32 * Math.cos(th), cy + R * 0.32 * Math.sin(th), cx + R * Math.cos(th), cy + R * Math.sin(th), INK.text); }
    p.text(String(st.bpm), cx, cy + 1, INK.text, 'center');
    p.text('BPM', cx, cy + 12, INK.text3, 'center');
  }
}
