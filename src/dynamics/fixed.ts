/**
 * Arbitrary-precision fixed point on BigInt: a value v stands for v / 2^bits. Only what the deep
 * engine needs: exact conversion from float64, squaring, square roots and decimal output.
 */
export interface FixC {
  re: bigint;
  im: bigint;
  bits: number;
}

/** Exact: every float64 is m·2^e with |m| < 2^53. Bits below 2^−bits are truncated. */
export function toFixed(x: number, bits: number): bigint {
  if (x === 0) return 0n;
  if (!Number.isFinite(x)) throw new RangeError('not finite');
  const e = Math.max(-1074, Math.floor(Math.log2(Math.abs(x))) - 53);
  // x / 2^e is an integer below 2^54; scale in two steps so 2^e never under- or overflows
  const h = Math.trunc(e / 2);
  const m = BigInt((x / 2 ** h) / 2 ** (e - h));
  const s = e + bits;
  return s >= 0 ? m << BigInt(s) : m / (1n << BigInt(-s));
}

const bitLength = (n: bigint): number => (n < 0n ? -n : n).toString(16).length * 4;

/** Nearest-ish float64 (top 60 bits kept), valid down to the subnormal range. */
export function toNumber(v: bigint, bits: number): number {
  if (v === 0n) return 0;
  const drop = Math.max(0, bitLength(v) - 60);
  const e = drop - bits;
  const h = Math.trunc(e / 2);
  return Number(v >> BigInt(drop)) * 2 ** h * 2 ** (e - h);
}

/** Floor of the square root (Newton from above). */
export function isqrt(n: bigint): bigint {
  if (n < 0n) throw new RangeError('negative');
  if (n < 2n) return n;
  let x = 1n << BigInt((bitLength(n) + 1) >> 1);
  for (;;) {
    const y = (x + n / x) >> 1n;
    if (y >= x) return x;
    x = y;
  }
}

/** z² + c. */
export function sqrAdd(z: FixC, cr: bigint, ci: bigint): FixC {
  const b = BigInt(z.bits);
  return {
    re: ((z.re * z.re - z.im * z.im) >> b) + cr,
    im: ((z.re * z.im) >> (b - 1n)) + ci,
    bits: z.bits,
  };
}

/** Principal square root, same half-plane convention as csqrt(). */
export function sqrtC(re: bigint, im: bigint, bits: number): FixC {
  const b = BigInt(bits);
  const m = isqrt(re * re + im * im);
  if (m === 0n) return { re: 0n, im: 0n, bits };
  const r = isqrt((m + (re < 0n ? -re : re)) << (b - 1n));
  const s = ((im < 0n ? -im : im) << (b - 1n)) / r;
  if (re >= 0n) return { re: r, im: im < 0n ? -s : s, bits };
  return im < 0n ? { re: s, im: s === 0n ? r : -r, bits } : { re: s, im: r, bits };
}

/** Decimal string with `digits` fractional digits (truncated). */
export function toDecimal(v: bigint, bits: number, digits: number): string {
  const neg = v < 0n;
  const a = neg ? -v : v;
  const b = BigInt(bits);
  const int = a >> b;
  const frac = ((a - (int << b)) * 10n ** BigInt(digits)) >> b;
  return `${neg ? '-' : ''}${int}.${frac.toString().padStart(digits, '0')}`;
}
