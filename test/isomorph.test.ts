import assert from 'node:assert/strict';
import { test } from 'node:test';
import { renderParallel } from '../cli/parallel.ts';
import { Player } from '../cli/engines.ts';
import { groove } from '../src/audio/synth.ts';
import { rasterJulia } from '../src/cpu.ts';
import { decode } from '../src/dynamics/itinerary.ts';
import { isomorph, isomorphSignature, loopCamera } from '../src/isomorph.ts';
import { juliaC } from '../src/render/julia.ts';

const pcm = groove({ bars: 16 });
const iso = isomorph(pcm);
const player = new Player(iso, pcm);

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

test('the endless zoom closes: the first and last frame of a loop are the same picture', () => {
  const loop = iso.loop!;
  const bars = loop.period / iso.word.length;
  const job = player.job('loop', null, 120, 90, 1)!;
  const last = loopCamera(loop, iso.word.length, bars * (1 - 1e-12), job.camera.scale);
  const a = rasterJulia(job), b = rasterJulia({ ...job, camera: last });
  let diff = 0;
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > 2) diff++;
  assert.ok(diff / a.length < 0.002, `${diff} of ${a.length} bytes differ`);
  // control: half way through it is a different picture
  const mid = rasterJulia({ ...job, camera: loopCamera(loop, iso.word.length, bars / 2, job.camera.scale) });
  let far = 0;
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - mid[i]) > 2) far++;
  assert.ok(far / a.length > 0.1);
});

test('worker threads draw the bytes one thread draws, for every Julia engine', async () => {
  for (const e of ['julia', 'loop', 'address'] as const) {
    const job = player.job(e, 5, 90, 70, 2)!;
    assert.ok(Buffer.from(await renderParallel(job)).equals(Buffer.from(rasterJulia(job))), e);
  }
});

test('the dragon draws at every size, with and without a playhead', () => {
  for (const [w, h] of [[16, 16], [40, 200], [300, 120]]) {
    for (const t of [null, 0, 7, player.duration]) {
      const p = player.dragon(t, w, h);
      assert.equal(p.length, w * h * 3);
      assert.ok(new Set(p).size > 4);
    }
  }
});
