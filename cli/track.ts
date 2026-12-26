/** A track argument: a file, or synth:… for a generated one. */
import { existsSync } from 'node:fs';
import { basename } from 'node:path';
import { decodeFile } from '../src/audio/decode.ts';
import { dyad, groove } from '../src/audio/synth.ts';

export interface Track { name: string; path: string | null; pcm: Float32Array }

const ratioOf = (s: string): number => {
  const [a, b = '1'] = s.split('/');
  const v = Number(a) / Number(b);
  if (!(v > 1 && v < 4)) throw new Error(`"${s}" is not a ratio between 1 and 4, e.g. 3/2`);
  return v;
};

/** synth:3/2 (two notes) · synth:groove[:ratio[:pattern[:bpm]]] */
export function loadTrack(arg: string): Track {
  if (arg.startsWith('synth:')) {
    const [kind, ratio, pattern, bpm] = arg.slice(6).split(':');
    if (kind !== 'groove') return { name: arg, path: null, pcm: dyad(ratioOf(kind)) };
    if (pattern && !/^[01]{2,16}$/.test(pattern)) throw new Error(`"${pattern}" is not a pattern of 0s and 1s`);
    return {
      name: arg, path: null,
      pcm: groove({ ...(ratio && { ratio: ratioOf(ratio) }), ...(pattern && { pattern }), ...(Number(bpm) > 0 && { bpm: Number(bpm) }) }),
    };
  }
  if (!existsSync(arg)) throw new Error(`no such file: ${arg}`);
  return { name: basename(arg), path: arg, pcm: decodeFile(arg) };
}
