import assert from 'node:assert/strict';
import { test } from 'node:test';
import { analyzeHarmony } from '../src/audio/harmony.ts';
import { decodeProgression, INTERVAL_CLASSES, vote } from '../src/audio/progression.ts';
import { dyad, rng } from '../src/audio/synth.ts';
import { restPoint } from '../src/dynamics/component.ts';
import { Tour } from '../src/dynamics/tour.ts';

const names = (s: { cls: number }[]) => s.map(x => `${INTERVAL_CLASSES[x.cls].a}:${INTERVAL_CLASSES[x.cls].b}`).join(' ');

test('one class per semitone, rotation numbers increasing', () => {
  INTERVAL_CLASSES.forEach((c, k) => {
    assert.ok(Math.abs(1200 * Math.log2(c.a / c.b) - 100 * (k + 1)) < 18, `${c.a}:${c.b}`);
    assert.equal(c.p / c.q, (c.a - c.b) / c.a);
    if (k) assert.ok(c.p / c.q > INTERVAL_CLASSES[k - 1].p / INTERVAL_CLASSES[k - 1].q);
  });
});

test('a fifth, a major third, a fourth: found in order, each change within two seconds', () => {
  const parts = [dyad(3 / 2, 16), dyad(5 / 4, 12), dyad(4 / 3, 14)];
  const pcm = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { pcm.set(p, at); at += p.length; }
  const { progression: s } = analyzeHarmony(pcm);
  assert.equal(names(s), '3:2 5:4 4:3');
  assert.ok(Math.abs(s[0].end - 16) < 2.1 && Math.abs(s[1].end - 28) < 2.1, s.map(x => x.end).join());
});

test('noisy votes: single windows are outvoted, a real change is kept', () => {
  const r = rng(5), truth = [...Array(20).fill(6), ...Array(20).fill(3)];
  const votes = truth.map(k => {
    const v = new Float64Array(11);
    for (let i = 0; i < 40; i++) vote(v, 100 * (1 + (r() < 0.13 ? k : Math.floor(r() * 11))) + 20 * (r() - 0.5), 1);
    return v;
  });
  const raw = votes.map(v => v.indexOf(Math.max(...v)));
  assert.ok(raw.filter((k, i) => k !== truth[i]).length > 3, 'the votes alone have to be wrong now and then');
  assert.equal(names(decodeProgression(votes, 2)), '3:2 5:4');
});

test('silence keeps the last interval; no pitch at all gives nothing', () => {
  const fifth = new Float64Array(11);
  fifth[6] = 1;
  const s = decodeProgression([fifth, new Float64Array(11), new Float64Array(11), fifth], 2);
  assert.equal(s.length, 1);
  assert.equal(s[0].end, 8);
  assert.deepEqual(decodeProgression([new Float64Array(11)], 2), []);
  assert.deepEqual(analyzeHarmony(new Float32Array(22050 * 5)).progression, []);
});

test('rest points: the target where the bulb reaches it, the nearest point where not', () => {
  assert.equal(restPoint(1, 3, 1.4).clamped, false);
  assert.deepEqual(restPoint(1, 3, 1.7), { lambda: -0.6, dim: 1.4384, clamped: true });
  assert.deepEqual(restPoint(1, 16, 1.3), { lambda: 0.6, dim: 1.5595, clamped: true });
  assert.throws(() => restPoint(1, 7, 1.5));
});

test('the dimension rises from the root outwards in every bulb', () => {
  for (const { p, q } of INTERVAL_CLASSES) {
    const at = Array.from({ length: 30 }, (_, i) => restPoint(p, q, 1.3 + i * 0.015));
    at.forEach((r, i) => { if (i) assert.ok(r.lambda <= at[i - 1].lambda && r.dim >= at[i - 1].dim, `${p}/${q}`); });
  }
});

test('c is continuous in time, also for very short segments', () => {
  const at = [0, 14, 17, 19, 40], pq = [[1, 3], [1, 16], [7, 15], [1, 4]];
  const tour = new Tour(pq.map(([p, q], i) => ({ start: at[i], end: at[i + 1], p, q })), 1.45);
  /** Largest jump of c between samples dt apart: halves with dt unless there is a gap. */
  const jump = (dt: number) => {
    let last = tour.at(0).c, most = 0;
    for (let i = 1; i * dt <= 40; i++) { const { c } = tour.at(i * dt); most = Math.max(most, Math.hypot(c[0] - last[0], c[1] - last[1])); last = c; }
    return most;
  };
  const a = jump(1 / 256), b = jump(1 / 1024);
  assert.ok(b < a / 3.5, `${a} against ${b}`);
});
