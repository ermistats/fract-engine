/**
 * Audio files → mono Float32 PCM at ANALYSIS_SR, for Node. RIFF/WAVE (8/16/24/32-bit integer,
 * 32/64-bit float, EXTENSIBLE) is parsed here; anything else goes through ffmpeg if it is on PATH.
 */
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { ANALYSIS_SR } from './analyzer.ts';

export interface Pcm { mono: Float32Array; sampleRate: number }

export function parseWav(b: Buffer): Pcm {
  if (b.length < 12 || b.toString('latin1', 0, 4) !== 'RIFF' || b.toString('latin1', 8, 12) !== 'WAVE') {
    throw new Error('not a RIFF/WAVE file');
  }
  let fmt = 0, ch = 0, sr = 0, bits = 0;
  for (let p = 12; p + 8 <= b.length;) {
    const id = b.toString('latin1', p, p + 4);
    const size = b.readUInt32LE(p + 4);
    const at = p + 8;
    if (id === 'fmt ') {
      fmt = b.readUInt16LE(at);
      ch = b.readUInt16LE(at + 2);
      sr = b.readUInt32LE(at + 4);
      bits = b.readUInt16LE(at + 14);
      if (fmt === 0xfffe && size >= 40) fmt = b.readUInt16LE(at + 24); // EXTENSIBLE: sub-format GUID
    } else if (id === 'data') {
      if (!ch || !sr) throw new Error('WAVE data before its format');
      const bytes = bits >> 3;
      const end = Math.min(b.length, at + size); // streamed files write 0xFFFFFFFF here
      const n = Math.floor((end - at) / (bytes * ch));
      const read = reader(b, fmt, bits);
      const mono = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let c = 0; c < ch; c++) s += read(at + (i * ch + c) * bytes);
        mono[i] = s / ch;
      }
      return { mono, sampleRate: sr };
    }
    p = at + size + (size & 1);
  }
  throw new Error('WAVE file without audio data');
}

function reader(b: Buffer, fmt: number, bits: number): (at: number) => number {
  if (fmt === 3 && bits === 32) return at => b.readFloatLE(at);
  if (fmt === 3 && bits === 64) return at => b.readDoubleLE(at);
  if (fmt === 1 && bits === 8) return at => (b[at] - 128) / 128;
  if (fmt === 1 && bits === 16) return at => b.readInt16LE(at) / 32768;
  if (fmt === 1 && bits === 24) return at => b.readIntLE(at, 3) / 8388608;
  if (fmt === 1 && bits === 32) return at => b.readInt32LE(at) / 2147483648;
  throw new Error(`unsupported WAVE encoding (format ${fmt}, ${bits} bit)`);
}

/**
 * Band-limited resampling: windowed sinc (Blackman, 32 zero crossings a side), cut off at 0.46 of
 * the lower rate. Plain interpolation would fold treble back below ANALYSIS_SR / 2 and read as
 * brightness that is not there.
 */
export function resampleSinc(x: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return x;
  const fc = (0.46 * Math.min(from, to)) / from;
  const half = Math.ceil(16 / fc);
  const n = Math.floor((x.length * to) / from);
  const out = new Float32Array(n);
  const PH = 512;
  const width = 2 * half;
  const table = new Float32Array((PH + 1) * width);
  for (let q = 0; q <= PH; q++) {
    let sum = 0;
    for (let k = 0; k < width; k++) {
      const t = k - half + 1 - q / PH;
      const s = t === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * t) / (Math.PI * t);
      const u = (t + half) / width;
      const w = u <= 0 || u >= 1 ? 0 : 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
      table[q * width + k] = s * w;
      sum += s * w;
    }
    for (let k = 0; k < width; k++) table[q * width + k] /= sum;
  }
  for (let i = 0; i < n; i++) {
    const p = (i * from) / to, j = Math.floor(p);
    const row = Math.round((p - j) * PH) * width;
    let y = 0;
    for (let k = 0; k < width; k++) {
      const a = j - half + 1 + k;
      if (a >= 0 && a < x.length) y += x[a] * table[row + k];
    }
    out[i] = y;
  }
  return out;
}

export function decodeFile(path: string): Float32Array {
  if (/\.wave?$/i.test(path)) {
    const { mono, sampleRate } = parseWav(readFileSync(path));
    return resampleSinc(mono, sampleRate, ANALYSIS_SR);
  }
  const r = spawnSync('ffmpeg', ['-v', 'error', '-i', path, '-ac', '1', '-ar', String(ANALYSIS_SR), '-f', 'f32le', '-'], { maxBuffer: 2 ** 31 - 1 });
  if (r.error) throw new Error('ffmpeg is not on PATH: only .wav files can be read without it');
  if (r.status !== 0) throw new Error(`ffmpeg could not read the file: ${r.stderr.toString().trim()}`);
  const b = r.stdout;
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + (b.length & ~3)));
}

/** 16-bit mono WAVE. */
export function encodeWav(x: Float32Array, sampleRate = ANALYSIS_SR): Buffer {
  const b = Buffer.alloc(44 + x.length * 2);
  b.write('RIFF', 0, 'latin1'); b.writeUInt32LE(36 + x.length * 2, 4); b.write('WAVEfmt ', 8, 'latin1');
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(sampleRate, 24);
  b.writeUInt32LE(sampleRate * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34);
  b.write('data', 36, 'latin1'); b.writeUInt32LE(x.length * 2, 40);
  for (let i = 0; i < x.length; i++) b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, x[i])) * 32767), 44 + i * 2);
  return b;
}
