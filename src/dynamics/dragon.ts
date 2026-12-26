/**
 * Time folded into the plane along the Heighway dragon.
 *
 * Edge k of the order-n dragon turns left or right by the regular paper-folding sequence, and the
 * curve never uses the same edge twice. Each unit edge owns one cell of the (rotated) lattice of edge
 * midpoints, so k ↦ cell(k) is a bijection between 2ⁿ slices of time and 2ⁿ equal areas:
 *
 *  - neighbouring slices are neighbouring cells, so nothing is cut;
 *  - a dyadic span of 2ᵐ slices is itself a dragon of order m, so each half of the track fills a
 *    copy of the figure at 1/√2 scale turned by 45°, and repeated sections print congruent patches;
 *  - it carries measure to measure: cell mass = slice mass, and every dyadic span maps to a region
 *    of proportional area, so the partition sums Σμ^q and hence τ(q) and f(α) are the same for the
 *    picture as for the music.
 */
export interface Dragon {
  order: number;
  /** Cell coordinates of slice k. */
  u: Int32Array;
  v: Int32Array;
  /** Bounding box, inclusive. */
  minU: number; maxU: number; minV: number; maxV: number;
}

const DX = [1, 0, -1, 0], DY = [0, 1, 0, -1];

/** Turn after edge k ≥ 1 of the paper-folding sequence: +1 left, −1 right. */
export const foldTurn = (k: number): 1 | -1 => (((k & -k) << 1) & k ? -1 : 1);

export function dragon(order: number): Dragon {
  if (!(order >= 0 && order <= 24)) throw new RangeError('order 0..24');
  const n = 2 ** order;
  const u = new Int32Array(n), v = new Int32Array(n);
  let x = 0, y = 0, d = 0;
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let k = 0; k < n; k++) {
    if (k) d = (d + (foldTurn(k) === 1 ? 1 : 3)) & 3;
    const nx = x + DX[d], ny = y + DY[d];
    // twice the edge midpoint: one coordinate odd, one even, so sum and difference are odd
    const sx = x + nx, sy = y + ny;
    const a = (sx + sy - 1) / 2, b = (sx - sy - 1) / 2;
    u[k] = a;
    v[k] = b;
    if (a < minU) minU = a; if (a > maxU) maxU = a;
    if (b < minV) minV = b; if (b > maxV) maxV = b;
    x = nx;
    y = ny;
  }
  return { order, u, v, minU, maxU, minV, maxV };
}

/** Slice index per cell (−1 where the figure is empty), row-major over the bounding box. */
export function dragonIndex(d: Dragon): { w: number; h: number; index: Int32Array } {
  const w = d.maxU - d.minU + 1, h = d.maxV - d.minV + 1;
  const index = new Int32Array(w * h).fill(-1);
  for (let k = 0; k < d.u.length; k++) index[(d.v[k] - d.minV) * w + (d.u[k] - d.minU)] = k;
  return { w, h, index };
}

/** log₂ Σ μ^q over dyadic blocks of 2^level cells: slope against level is −τ(q)-like in both domains. */
export function partitionLog(mass: ArrayLike<number>, q: number, level: number): number {
  const b = 2 ** level;
  let s = 0;
  for (let i = 0; i < mass.length; i += b) {
    let m = 0;
    for (let k = i; k < i + b; k++) m += mass[k];
    if (m > 0) s += m ** q;
  }
  return Math.log2(s);
}
