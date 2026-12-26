import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { inflateSync } from 'node:zlib';
import { encodePng } from '../cli/png.ts';
import { encodeWav } from '../src/audio/decode.ts';
import { groove } from '../src/audio/synth.ts';

const run = (...args: string[]) => spawnSync(process.execPath, [new URL('../cli/main.ts', import.meta.url).pathname.replaceAll('%20', ' '), ...args], { encoding: 'utf8' });

test('PNG: pixels come back after undoing the filter', () => {
  const w = 5, h = 4, px = Uint8Array.from({ length: w * h * 3 }, (_, i) => (i * 37) & 255);
  const png = encodePng(px, w, h);
  const at = png.indexOf('IDAT');
  const raw = inflateSync(png.subarray(at + 4, at + 4 + png.readUInt32BE(at - 4)));
  const out = new Uint8Array(px.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w * 3; x++) {
    out[y * w * 3 + x] = raw[y * (w * 3 + 1) + 1 + x] + (raw[y * (w * 3 + 1)] === 2 ? out[(y - 1) * w * 3 + x] : 0);
  }
  assert.deepEqual(out, px);
});

test('a WAVE file end to end: JSON report and a picture', () => {
  const dir = mkdtempSync(join(tmpdir(), 'fract-test-'));
  try {
    const wav = join(dir, 'a b.wav'), png = join(dir, 'x.png');
    writeFileSync(wav, encodeWav(groove({ bars: 6 })));
    const a = run('analyze', wav, '--json');
    assert.equal(a.status, 0, a.stderr);
    const j = JSON.parse(a.stdout);
    assert.equal(j.rotation.q, 3);
    assert.match(j.contour, /^[01]+$/);
    const r = run('render', wav, '--engine', 'loop', '--size', '64x48', '--out', png);
    assert.equal(r.status, 0, r.stderr);
    assert.equal(readFileSync(png).readUInt32BE(16), 64);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('mistakes are explained in one line and exit 1', () => {
  for (const [args, msg] of [
    [['analyze', 'nope.wav'], /no such file/], [['analyze'], /needs a track/], [['dance', 'x'], /unknown command/],
    [['render', 'synth:3/2', '--engine', 'x'], /no engine/], [['render', 'synth:groove', '--at', '9999'], /--at must/],
    [['analyze', 'synth:9'], /not a ratio/], [['verify', 'x'], /no check group/], [['analyze', 'synth:3/2', '--palette', 'x'], /no palette/],
  ] as [string[], RegExp][]) {
    const r = run(...args);
    assert.equal(r.status, 1, args.join(' '));
    assert.match(r.stderr, msg);
    assert.doesNotMatch(r.stderr, /\n\s+at /, 'no stack trace');
  }
});
