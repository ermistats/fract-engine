import assert from 'node:assert/strict';
import { test } from 'node:test';
import { groove } from '../src/audio/synth.ts';
import { decode } from '../src/dynamics/itinerary.ts';
import { isomorph, isomorphSignature } from '../src/isomorph.ts';
import { juliaC } from '../src/render/julia.ts';

const pcm = groove({ bars: 16 });
const iso = isomorph(pcm);

test('a groove over a fifth: rotation 1/3, matching dimension', () => {
  assert.deepEqual([iso.rotation.p, iso.rotation.q], [1, 3]);
  assert.ok(iso.lock.clamped || Math.abs(iso.lock.dim - iso.target) < 5e-3, `${iso.lock.dim} for ${iso.target}`);
});

test('the address spells the contour', () => {
  assert.ok(iso.contour.length > 100);
  assert.deepEqual(decode(iso.address, iso.lock.c, iso.contour.length), iso.contour);
});

test('the same input gives the same result', () => {
  const again = isomorph(pcm);
  assert.deepEqual(again.lock, iso.lock);
  assert.equal(again.address.re, iso.address.re);
});

test('at the track’s means the real-time mapping returns the solved c', () => {
  const s = isomorphSignature(iso);
  const [re, im] = juliaC(s, { amp: s.meanAmp, freq: s.meanFreq, pulse: 0 });
  assert.ok(Math.hypot(re - iso.lock.c[0], im - iso.lock.c[1]) < 1e-12);
});
