/**
 * c over a track whose harmony changes.
 *
 * Each interval has its bulb (component.ts). Within a segment c rests in that bulb and the music moves
 * λ around the rest point. Between segments it takes the only way that crosses finitely many
 * bifurcations: back to the root, along the inside of the main cardioid, and in through the next
 * root. That is exactly two, where p arms' worth of points merge at α and where q new ones leave it.
 * A straight line between the same two points leaves the Mandelbrot set or cuts through infinitely
 * many smaller bulbs.
 */
import { TAU } from './complex.ts';
import { Bulb, restPoint, type Rest } from './component.ts';
import { cFromMultiplier } from './rotation.ts';

export interface Stop { start: number; end: number; p: number; q: number }

/** Longest transition, seconds, and the largest share of the shorter neighbour it may take. */
const TRANSITION = 3, SHARE = 0.5;
/** |λ| never exceeds this, whatever the music asks for. */
const EDGE = 0.92;
/** |w| half way along the cardioid. */
const DIP = 0.93;
/** Part of a transition spent inside each bulb; the rest is on the cardioid's side. */
const LEG = 0.32;

const smooth = (x: number) => x * x * (3 - 2 * x);

export interface Place {
  /** Index of the segment it belongs to; during a transition, of the nearer one. */
  stop: number;
  c: [number, number];
  /** λ while c is inside a bulb, null on the way along the cardioid. */
  lambda: [number, number] | null;
}

export class Tour {
  readonly stops: readonly (Stop & Rest)[];
  private readonly bulbs = new Map<string, Bulb>();

  constructor(stops: readonly Stop[], dimension: number) {
    if (!stops.length) throw new RangeError('a tour needs a stop');
    this.stops = stops.map(s => ({ ...s, ...restPoint(s.p, s.q, dimension) }));
    for (const { p, q } of stops) if (!this.bulbs.has(`${p}/${q}`)) this.bulbs.set(`${p}/${q}`, new Bulb(p, q));
  }

  private inBulb(stop: number, x: number, y: number): Place {
    const s = this.stops[stop], m = Math.hypot(x, y);
    // compress instead of cutting off: |λ| = 0.6 stays, ∞ goes to EDGE
    const lin = 0.6, k = m > lin ? (lin + (EDGE - lin) * Math.tanh((m - lin) / (EDGE - lin))) / m : 1;
    const lambda: [number, number] = [x * k, y * k];
    return { stop, c: this.bulbs.get(`${s.p}/${s.q}`)!.at(...lambda), lambda };
  }
  /** From the rest point (k = 0) to the root (k = 1), the music fading out on the way. */
  private leg(stop: number, k: number, dx: number, dy: number): Place {
    const s = this.stops[stop], [x, y] = this.inBulb(stop, s.lambda + dx, dy).lambda!;
    const lambda: [number, number] = [x + (1 - x) * k, y * (1 - k)];
    return { stop, c: this.bulbs.get(`${s.p}/${s.q}`)!.at(...lambda), lambda };
  }

  /** c at time t, with the music's displacement (dx, dy) of λ. dx < 0 points away from the root. */
  at(t: number, dx = 0, dy = 0): Place {
    const { stops } = this;
    let i = 0;
    while (i < stops.length - 1 && t >= stops[i].end) i++;
    // the change nearest to t
    const j = i + 1 < stops.length && (i === 0 || stops[i].end - t < t - stops[i].start) ? i : i - 1;
    if (j < 0) return this.inBulb(i, stops[i].lambda + dx, dy);
    const a = stops[j], b = stops[j + 1];
    const T = Math.min(TRANSITION, SHARE * Math.min(a.end - a.start, b.end - b.start));
    const u = (t - a.end) / T + 0.5;
    if (u <= 0 || u >= 1) return this.inBulb(i, stops[i].lambda + dx, dy);
    if (u < LEG) return this.leg(j, smooth(u / LEG), dx, dy);
    if (u > 1 - LEG) return this.leg(j + 1, smooth((1 - u) / LEG), dx, dy);
    const v = smooth((u - LEG) / (1 - 2 * LEG));
    const turns = a.p / a.q + (b.p / b.q - a.p / a.q) * v;
    return { stop: u < 0.5 ? j : j + 1, c: cFromMultiplier(turns, 1 - (1 - DIP) * Math.sin((TAU / 2) * v)), lambda: null };
  }
}
