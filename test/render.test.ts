import assert from 'node:assert/strict';
import { test } from 'node:test';
import { higuchiCurve } from '../src/audio/analyzer.ts';
import { noise, rng } from '../src/audio/synth.ts';
import { depthProfile, encode, precisionFor } from '../src/dynamics/itinerary.ts';
import { referenceOrbit } from '../src/dynamics/perturb.ts';
import { cFromMultiplier, multiplierOf } from '../src/dynamics/rotation.ts';
import { SkipTable, STYLE_LIST } from '../src/render/index.ts';
import { EQUATIONS } from '../web/formulas.ts';

test('the skipped steps equal the steps taken one by one', () => {
  const c = cFromMultiplier(1 / 3, 1.06), r = rng(11);
  const word = Array.from({ length: 600 }, () => (r() < 0.5 ? 0 : 1));
  const { x, y } = referenceOrbit(encode(word, c, precisionFor(word, c, 128)), c, 1200);
  const table = new SkipTable(x, y), depth = depthProfile(word, c);
  for (const k of [0, 40, 250, 560]) {
    const log2R = -depth[k] - 1, k0 = table.skip(log2R);
    for (let i = 0; i < 12; i++) {
      const a = i * 2.4, m = 2 ** log2R;
      let dx = m * Math.cos(a), dy = m * Math.sin(a);
      for (let n = 0; n < k0; n++) {
        const tx = 2 * x[n] + dx, ty = 2 * y[n] + dy, t = tx * dx - ty * dy;
        dy = tx * dy + ty * dx;
        dx = t;
      }
      const M = 2 ** (table.log2A[k0] + log2R), b = table.argA[k0] + a;
      assert.ok(Math.hypot(dx - M * Math.cos(b), dy - M * Math.sin(b)) < 1e-4 * M, `symbol ${k}, ${k0} steps`);
      if (k >= 40) { assert.ok(M > 1e-9 && M < 1e-3, `offset ${M} left for float32`); assert.ok(k0 > 0.5 * k); }
    }
  }
});

test('a wider view never skips more steps', () => {
  const c = cFromMultiplier(1 / 4, 1.1);
  const { x, y } = referenceOrbit(encode([1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0], c, 256), c, 400);
  const t = new SkipTable(x, y);
  let last = Infinity;
  for (let r = -160; r <= 2; r++) { const k = t.skip(r); assert.ok(k <= last && k >= 0); last = k; }
  assert.equal(last, 0);
});

test('the multiplier is read back from c', () => {
  for (const [turns, r] of [[1 / 3, 1.13], [0.1, 0.4], [0.47, 1.02], [-0.2, 1.1]]) {
    const w = multiplierOf(cFromMultiplier(turns, r));
    assert.ok(Math.abs(w.turns - turns) < 1e-12 && Math.abs(w.r - r) < 1e-12);
  }
});

test('Higuchi: white noise has dimension 2, its running sum 1.5, a line 1', () => {
  const w = noise(20000, 4);
  let s = 0;
  const walk = w.map(v => (s += v));
  assert.ok(Math.abs(higuchiCurve(w).dim - 2) < 0.02);
  assert.ok(Math.abs(higuchiCurve(walk).dim - 1.5) < 0.04, String(higuchiCurve(walk).dim));
  const line = higuchiCurve(Float64Array.from({ length: 5000 }, (_, i) => i));
  assert.ok(Math.abs(line.dim - 1) < 0.01 && line.r2 > 0.999);
});

test('every style has its equation, in balanced MathML', () => {
  for (const { key } of STYLE_LIST) {
    const { eq, why } = EQUATIONS[key];
    assert.ok(eq.length && why.length > 20, key);
    for (const m of eq) {
      const open: string[] = [];
      for (const [, end, tag] of m.matchAll(/<(\/?)([a-z]+)[^>]*>/g)) {
        if (!end) open.push(tag); else assert.equal(open.pop(), tag, `${key}: ${m}`);
      }
      assert.deepEqual(open, [], key);
    }
  }
});
