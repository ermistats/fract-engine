import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DeepView } from '../src/dynamics/deepView.ts';
import { toNumber } from '../src/dynamics/fixed.ts';
import { cFromMultiplier } from '../src/dynamics/rotation.ts';
import { DeepPilot } from '../src/render/deepPilot.ts';
import { ViewController } from '../src/render/view.ts';

const c0 = cFromMultiplier(1 / 3, 1.13);
const dive = (log2: number) => {
  const v = new DeepView([0.1, 0.2], 1.5, c0), p = v.nearest()!;
  v.apply(p[0], p[1], 1);
  v.snap();
  while (-v.log2Scale < log2) v.apply(0, 0, 40);
  return v;
};

test('going down 3000 octaves and back up returns to the same place, size and angle', () => {
  const v = new DeepView([0.3, -0.4], 1, c0), p = v.nearest()!;
  v.apply(p[0], p[1], 1);
  v.snap();
  const [x, y] = v.center;
  for (let i = 0; i < 400; i++) v.apply(0, 0, 2 ** 7.5);
  assert.ok(Math.abs(v.log2Scale + 3000) < 1e-6 && v.k > 2500);
  for (let i = 0; i < 400; i++) v.apply(0, 0, 2 ** -7.5);
  assert.equal(v.k, 0);
  assert.ok(Math.hypot(v.center[0] - x, v.center[1] - y) < 1e-14);
  assert.ok(Math.abs(v.log2Scale) < 1e-6 && Math.abs(v.angle) < 1e-6);
});

test('panning at depth moves the picture by what was asked', () => {
  const v = dive(500), de = (x: number, y: number) => v.sample(x, y).de;
  const at = [[0.4, 0.1], [-0.2, 0.5], [0.05, -0.33], [0.6, -0.5]].map(([x, y]) => [x, y, de(x, y)]);
  v.apply(0.25, -0.125, 2);
  for (const [x, y, d] of at) {
    const s = v.sample((x - 0.25) * 2, (y + 0.125) * 2);
    if (d > 0) assert.ok(Math.abs(s.de / 2 / d - 1) < 1e-6, `${s.de / 2} against ${d}`);
  }
});

test('following c is undone by following it back', () => {
  const v = dive(800), [x, y] = v.center, s = v.log2Scale;
  const path = Array.from({ length: 200 }, (_, i) => cFromMultiplier(1 / 3 + 0.003 * Math.sin(i / 9), 1.13 + 0.01 * Math.sin(i / 14)));
  for (const c of path) v.move(c);
  assert.ok(Math.hypot(v.center[0] - x, v.center[1] - y) > 1e-6, 'the centre has to move');
  v.move(c0);
  assert.ok(Math.hypot(v.center[0] - x, v.center[1] - y) < 1e-12 && Math.abs(v.log2Scale - s) < 1e-9);
});

test('the printed coordinate starts with the float64 one and is as long as asked', () => {
  const v = dive(700), z = v.coordinate(220);
  assert.ok(z.bits > 730);
  assert.ok(Math.abs(toNumber(z.re, z.bits) - v.center[0]) < 1e-15 && Math.abs(toNumber(z.im, z.bits) - v.center[1]) < 1e-15);
});

test('an empty view offers no further zoom; one on the set always does', () => {
  // 0 lies inside: at 1e-6 there is nothing but interior
  assert.equal(new DeepView([0.02, 0.01], 1e-6, c0).headroom, 0);
  assert.equal(dive(60).headroom, Infinity);
});

test('the pilot: hold in, follow c, hold out, and end on the home view', () => {
  const view = new ViewController(), pilot = new DeepPilot(view);
  view.rotatable = true;
  pilot.reset();
  pilot.setSymbols([1, 0, 0, 1, 0, 1, 1]);
  const c = (i: number) => cFromMultiplier(1 / 3 + 0.002 * Math.sin(i / 11), 1.13 + 0.008 * Math.sin(i / 17));
  const run = (frames: number, i0: number) => {
    for (let i = 0; i < frames; i++) { view.step(1 / 60); pilot.step(1 / 60, c(i0 + i)); pilot.deep?.move(c(i0 + i)); }
  };
  pilot.press(1, c(0));
  run(900, 0);
  pilot.release();
  run(5, 900);
  assert.ok(!pilot.flying && pilot.log2Zoom > 100, String(pilot.log2Zoom));
  assert.deepEqual([view.state.x, view.state.y, view.state.zoom], [0, 0, 1], 'the controller stays near home');
  assert.ok(pilot.deep!.onSet && pilot.deep!.nearest(0.05), 'J is still in the middle');
  pilot.press(-1, c(905));
  run(1800, 905);
  pilot.release();
  run(120, 2705);
  assert.equal(pilot.deep, null);
  const s = view.state;
  assert.ok(Math.abs(s.zoom - 1) < 1e-3 && Math.hypot(s.x, s.y) < 1e-3 && Math.abs(s.rot ?? 0) < 1e-3, JSON.stringify(s));
});

test('entering and leaving a deep view changes no coordinate', () => {
  const view = new ViewController();
  view.rotatable = true;
  view.maxZoom = 1e6;
  view.set({ x: 0.31, y: -0.27, zoom: 40, rot: 0.4 });
  const pilot = new DeepPilot(view);
  pilot.step(0, c0);
  assert.ok(pilot.deep && Math.abs(pilot.log2Zoom - Math.log2(40)) < 1e-9);
  view.nudge(0, 0, 1 / 10);
  pilot.step(0, c0);
  assert.equal(pilot.deep, null);
  const s = view.state;
  assert.ok(Math.abs(s.x - 0.31) < 1e-12 && Math.abs(s.y + 0.27) < 1e-12 && Math.abs(s.zoom - 4) < 1e-9 && Math.abs(s.rot! - 0.4) < 1e-9, JSON.stringify(s));
});
