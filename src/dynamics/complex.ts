/** Float64 complex helpers. Points are [re, im] pairs. */
export type C = readonly [number, number];

export const TAU = 2 * Math.PI;

export const mul = (a: C, b: C): [number, number] => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
export const abs = (a: C): number => Math.hypot(a[0], a[1]);
export const arg = (a: C): number => Math.atan2(a[1], a[0]);

/**
 * Principal square root: Re > 0, or Re = 0 and Im ≥ 0. No cancellation: the larger component is
 * computed first and the other follows from 2·re·im = b.
 */
export function csqrt(a: number, b: number): [number, number] {
  const m = Math.hypot(a, b);
  if (m === 0) return [0, 0];
  const r = Math.sqrt((m + Math.abs(a)) / 2);
  const s = Math.abs(b) / (2 * r);
  if (a >= 0) return [r, b < 0 ? -s : s];
  return b < 0 ? [s, s === 0 ? r : -r] : [s, r];
}

/** Whether z is the principal one of ±z (the half-plane csqrt maps onto). */
export const isPrincipal = (re: number, im: number): boolean => re > 0 || (re === 0 && im >= 0);

/** One step of f(z) = z² + c. */
export const step = (z: C, c: C): [number, number] => [z[0] * z[0] - z[1] * z[1] + c[0], 2 * z[0] * z[1] + c[1]];
