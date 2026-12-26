import assert from 'node:assert/strict';
import { test } from 'node:test';
import { csqrt } from '../src/dynamics/complex.ts';
import { isqrt, sqrtC, toDecimal, toFixed, toNumber } from '../src/dynamics/fixed.ts';
import { intervalRatio, simplestRational } from '../src/dynamics/rotation.ts';

test('float64 survives the trip through fixed point, down to 1e-290', () => {
  for (const x of [0, 1, -1, 0.1, -1 / 3, Math.PI, 2 ** -52, 1.7e-40, -3.3e-200, 6.1e-290]) {
    assert.equal(toNumber(toFixed(x, 1100), 1100), x);
  }
  assert.throws(() => toFixed(NaN, 64), RangeError);
});

test('integer square root is the floor', () => {
  for (const n of [0n, 1n, 2n, 3n, 4n, 99n, 100n, 10n ** 40n, 10n ** 40n - 1n, (1n << 301n) + 12345n]) {
    const r = isqrt(n);
    assert.ok(r * r <= n && (r + 1n) * (r + 1n) > n, String(n));
  }
});

test('both complex square roots agree, on the same branch, in all quadrants and on the axes', () => {
  const P = 200;
  for (const [a, b] of [[3, 4], [-3, 4], [-3, -4], [3, -4], [2, 0], [-2, 0], [0, 2], [0, -2], [1e-9, -1e-9]]) {
    const [x, y] = csqrt(a, b);
    const z = sqrtC(toFixed(a, P), toFixed(b, P), P);
    assert.ok(Math.abs(toNumber(z.re, P) - x) < 1e-15 && Math.abs(toNumber(z.im, P) - y) < 1e-15, `sqrt(${a} + ${b}i)`);
    assert.ok(x > 0 || (x === 0 && y >= 0), 'principal');
    assert.ok(Math.abs(x * x - y * y - a) < 1e-14 && Math.abs(2 * x * y - b) < 1e-14);
  }
});

test('decimal output', () => {
  assert.equal(toDecimal(toFixed(-1.25, 80), 80, 4), '-1.2500');
  assert.equal(toDecimal(1n << 79n, 80, 3), '0.500');
});

test('Stern–Brocot finds the fraction with the smallest denominator (against exhaustive search)', () => {
  for (let i = 0; i < 400; i++) {
    const lo = 0.05 + ((i * 0.6180339887) % 1) * 4, hi = lo * (1 + 0.0005 + 0.02 * ((i * 0.414) % 1));
    const { p, q } = simplestRational(lo, hi);
    assert.ok(p / q >= lo && p / q <= hi);
    for (let d = 1; d < q; d++) assert.ok(Math.ceil(lo * d) / d > hi, `${Math.ceil(lo * d)}/${d} is simpler than ${p}/${q}`);
  }
  assert.throws(() => simplestRational(2, 1), RangeError);
});

test('every equal-tempered interval maps to its usual just ratio', () => {
  const want = ['16/15', '9/8', '6/5', '5/4', '4/3', '7/5', '3/2', '8/5', '5/3', '9/5', '15/8'];
  assert.deepEqual(want.map((_, i) => { const r = intervalRatio(100 * (i + 1)); return `${r.p}/${r.q}`; }), want);
});
