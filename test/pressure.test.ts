import assert from 'node:assert/strict';
import { test } from 'node:test';
import { measureDimension } from '../src/dynamics/dimension.ts';
import { determinantDimension, encloseDimension } from '../src/dynamics/pressure.ts';
import { cFromMultiplier } from '../src/dynamics/rotation.ts';

test('a circle has dimension 1: inside the bounds of a coarse net, and to 3e-5 on a fine one', () => {
  const e = encloseDimension([0, 0], { spacing: 0.3 });
  assert.ok(e.lo <= 1 && 1 <= e.hi && e.hi - e.lo < 0.02, JSON.stringify(e));
  assert.ok(Math.abs(encloseDimension([0, 0], { spacing: 0.02 }).dim - 1) < 3e-5);
});

test('the guess does not change the answer', () => {
  const c = cFromMultiplier(1 / 4, 1.0675), [a, b] = [1.0, 1.7].map(guess => encloseDimension(c, { guess, tests: 0 }).dim);
  assert.ok(Math.abs(a - b) < 1e-8, `${a} against ${b}`);
});

test('a mirror image has the same dimension', () => {
  const [x, y] = cFromMultiplier(1 / 5, 1.1634), [a, b] = [[x, y], [x, -y]].map(c => encloseDimension(c as [number, number], { tests: 0 }).dim);
  assert.ok(Math.abs(a - b) < 5e-4, `${a} against ${b}`);
});

test('bounds of a coarser net contain the finer estimate', () => {
  for (const [t, r] of [[1 / 3, 1.1232], [1 / 3, 1.3559], [1 / 5, 1.0362]]) {
    const c = cFromMultiplier(t, r), e = encloseDimension(c, { spacing: 0.15 }), fine = encloseDimension(c, { spacing: 0.05, tests: 0 }).dim;
    assert.ok(e.lo < fine && fine < e.hi, `${fine} in [${e.lo}, ${e.hi}]`);
  }
});

test('next to a parabolic parameter it gives up instead of guessing, and the cover takes over', () => {
  const c = cFromMultiplier(1 / 16, 1.004), e = encloseDimension(c, { spacing: 0.2, maxWork: 1e6 });
  assert.ok(Number.isNaN(e.dim) && Number.isNaN(e.lo));
  assert.ok(measureDimension(c, 1.6) > 1.5);
});

test('determinant: settled by period 8, and only for real c < −2', () => {
  for (const c of [-3, -5]) assert.ok(Math.abs(determinantDimension(c, 8) - determinantDimension(c, 11)) < 1e-10);
  assert.throws(() => determinantDimension(-1));
});
