import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ANALYSIS_SR, analyzePcm, fft, FRAME_SIZE, SpectralMeter } from '../src/audio/analyzer.ts';
import { encodeWav, parseWav, resampleSinc } from '../src/audio/decode.ts';
import { barPattern, barWord, contourWord, onsetOf } from '../src/audio/rhythm.ts';
import { groove, noise } from '../src/audio/synth.ts';

const sine = (hz: number, sr: number, n: number) => Float32Array.from({ length: n }, (_, i) => 0.5 * Math.sin((2 * Math.PI * hz * i) / sr));
const rms = (x: Float32Array) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length);

test('FFT: Parseval, and equal to the defining sum', () => {
  const n = 256, x = noise(n, 3);
  const re = Float64Array.from(x), im = new Float64Array(n);
  fft(re, im);
  const t = x.reduce((s, v) => s + v * v, 0);
  let f = 0;
  for (let k = 0; k < n; k++) f += re[k] ** 2 + im[k] ** 2;
  assert.ok(Math.abs(f / n / t - 1) < 1e-12);
  for (const k of [0, 1, 77, 128, 255]) {
    let a = 0, b = 0;
    for (let i = 0; i < n; i++) { a += x[i] * Math.cos((2 * Math.PI * k * i) / n); b -= x[i] * Math.sin((2 * Math.PI * k * i) / n); }
    assert.ok(Math.hypot(a - re[k], b - im[k]) < 1e-9);
  }
});

test('spectral measures of a pure tone', () => {
  const m = new SpectralMeter().measure(sine(1000, ANALYSIS_SR, FRAME_SIZE), 0, { rms: 0, centroid: 0, bandwidth: 0, flux: 0 });
  assert.ok(Math.abs(m.rms - 0.5 / Math.SQRT2) < 2e-3);
  assert.ok(Math.abs(m.centroid - 1000) < 15, `centroid ${m.centroid}`);
});

test('the resampler keeps the band and does not alias', () => {
  const from = 44100;
  const kept = resampleSinc(sine(3000, from, from), from, ANALYSIS_SR).subarray(500, 21000);
  const folded = resampleSinc(sine(15000, from, from), from, ANALYSIS_SR).subarray(500, 21000);
  assert.ok(Math.abs(20 * Math.log10(rms(kept) / (0.5 / Math.SQRT2))) < 0.05);
  assert.ok(20 * Math.log10(rms(folded) / (0.5 / Math.SQRT2)) < -70, `${20 * Math.log10(rms(folded))} dB`);
});

test('WAVE: 16-bit round trip; 24-bit, float and stereo; damaged files are refused', () => {
  const x = sine(440, ANALYSIS_SR, 2000);
  const y = parseWav(encodeWav(x));
  assert.equal(y.sampleRate, ANALYSIS_SR);
  assert.ok(x.every((v, i) => Math.abs(v - y.mono[i]) < 1 / 32000));
  const wav = (fmt: number, bits: number, ch: number, data: Buffer) => {
    const h = encodeWav(new Float32Array(0));
    h.writeUInt16LE(fmt, 20); h.writeUInt16LE(ch, 22); h.writeUInt16LE(bits, 34); h.writeUInt32LE(data.length, 40);
    return Buffer.concat([h, data]);
  };
  const s24 = Buffer.alloc(6); s24.writeIntLE(4194304, 0, 3); s24.writeIntLE(-8388608, 3, 3);
  assert.deepEqual([...parseWav(wav(1, 24, 1, s24)).mono], [0.5, -1]);
  const f32 = Buffer.alloc(8); f32.writeFloatLE(0.25, 0); f32.writeFloatLE(0.75, 4);
  assert.deepEqual([...parseWav(wav(3, 32, 2, f32)).mono], [0.5]);
  assert.throws(() => parseWav(Buffer.from('not audio at all')), /RIFF/);
  assert.throws(() => parseWav(encodeWav(x).subarray(0, 40)), /without audio data/);
  assert.throws(() => parseWav(wav(2, 4, 1, Buffer.alloc(8))), /unsupported/);
});

test('tempo of a known groove, and its accents back as a word', () => {
  for (const [bpm, pattern] of [[96, '10010100'], [118, '10010110'], [140, '10001010']] as const) {
    const a = analyzePcm(groove({ bpm, pattern, bars: 16 }));
    assert.ok(Math.abs(a.stats.bpm - bpm) <= 2, `${bpm} read as ${a.stats.bpm}`);
    const got = barWord(barPattern(onsetOf(a), a.stats.bpm)).join('');
    const turns = Array.from({ length: 8 }, (_, s) => pattern.slice(s) + pattern.slice(0, s));
    assert.ok(turns.includes(got), `${pattern} read as ${got}`);
  }
});

test('silence and very short clips give finite numbers', () => {
  for (const x of [new Float32Array(ANALYSIS_SR * 3), sine(300, ANALYSIS_SR, 900)]) {
    const a = analyzePcm(x);
    for (const [k, v] of Object.entries(a.stats)) assert.ok(Number.isFinite(v), k);
    assert.ok(contourWord(a, 0.25).every(b => b === 0 || b === 1));
  }
});
