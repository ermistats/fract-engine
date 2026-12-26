import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cosine, intervals, matched, sounding, tempoScore, top } from '../bench/score.ts';

test('tempo: 4 % either way, and the usual multiples', () => {
  assert.deepEqual(tempoScore(124, 120), { exact: true, octave: true });
  assert.deepEqual(tempoScore(126, 120), { exact: false, octave: false });
  for (const k of [2, 3, 1 / 2, 1 / 3]) assert.deepEqual(tempoScore(120 * k, 120), { exact: false, octave: true });
  assert.equal(tempoScore(180, 120).octave, false);
});

test('voices are matched one to one, the closest first', () => {
  assert.equal(matched([60, 60.1], [60]), 1);
  assert.equal(matched([60.4, 64, 71], [60, 64.3, 67]), 2);
  assert.equal(matched([], [60]), 0);
});

test('intervals: a major triad over two octaves holds 5:4, 6:5 and 3:2, no octave', () => {
  const v = intervals([48, 64, 67, 60]);
  assert.deepEqual([...v], [0, 0, 1, 2, 0, 0, 2, 0, 0, 0, 0]);
  assert.equal(top([0, 3, 2]), 1);
  assert.ok(Math.abs(cosine(v, v) - 1) < 1e-12 && cosine(v, new Float64Array(11)) === 0);
});

test('a note sounds from its onset up to its offset', () => {
  const notes = [{ onset_s: 1, offset_s: 2, midi: 60 }, { onset_s: 1.5, offset_s: 3, midi: 64 }];
  assert.deepEqual([0.9, 1, 1.7, 2, 3].map(t => sounding(notes, t).length), [0, 1, 2, 1, 0]);
});
