/** The terminal player: one picture, three lines of numbers, a handful of keys. */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { encodeWav } from '../src/audio/decode.ts';
import { juliaC } from '../src/render/julia.ts';
import { isomorphSignature } from '../src/isomorph.ts';
import { ENGINES, type EngineName, type Player } from './engines.ts';
import { blocks, meter } from './term.ts';
import type { Track } from './track.ts';

const has = (cmd: string) => spawnSync('which', [cmd]).status === 0;
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

/** Sound through ffplay or afplay, whichever is there. Pausing stops the process group. */
class Sound {
  private child: ChildProcess | null = null;
  private dir: string | null = null;
  private readonly path: string;
  private readonly cmd: string | null = has('ffplay') ? 'ffplay' : has('afplay') ? 'afplay' : null;

  constructor(track: Track) {
    if (track.path) { this.path = track.path; return; }
    this.dir = mkdtempSync(join(tmpdir(), 'fract-'));
    this.path = join(this.dir, 'track.wav');
    writeFileSync(this.path, encodeWav(track.pcm));
  }
  get seekable() { return this.cmd === 'ffplay'; }
  play(from: number) {
    this.stop();
    if (!this.cmd) return;
    const args = this.cmd === 'ffplay' ? ['-nodisp', '-autoexit', '-loglevel', 'quiet', '-ss', String(from), this.path] : [this.path];
    this.child = spawn(this.cmd, args, { stdio: 'ignore' });
  }
  pause(on: boolean) { this.child?.kill(on ? 'SIGSTOP' : 'SIGCONT'); }
  stop() { this.child?.kill('SIGCONT'); this.child?.kill(); this.child = null; }
  close() { this.stop(); if (this.dir) rmSync(this.dir, { recursive: true, force: true }); }
}

function status(p: Player, engine: EngineName, t: number, ms: number): string[] {
  const { iso, fs } = p;
  const st = iso.analysis.stats, r = iso.rotation;
  const bars = t / (8 * iso.bar.slotSec);
  const k = Math.min(iso.contour.length, Math.floor(t / iso.bar.slotSec));
  const [re, im] = engine === 'julia' ? juliaC(isomorphSignature(iso), fs) : iso.lock.c;
  const detail: Record<EngineName, string> = {
    julia: `c ${re.toFixed(5)} ${im < 0 ? '−' : '+'} ${Math.abs(im).toFixed(5)}i   rotation ${r.p}/${r.q}   dim J ${iso.lock.dim.toFixed(3)} ≈ track ${iso.target.toFixed(3)}`,
    loop: iso.loop
      ? `bar ${iso.word.join('')}   period ${iso.loop.period}   zoom ×${Math.hypot(...iso.loop.multiplier).toFixed(1)} per ${iso.loop.period / iso.word.length} bar(s), forever`
      : 'this bar spells no short cycle: showing the dragon',
    address: `symbol ${k}/${iso.contour.length} …${iso.contour.slice(Math.max(0, k - 24), k).join('')}   zoom 1e${(p.depthAt(t) * Math.log10(2)).toFixed(1)}`,
    dragon: `slice ${Math.floor((t / p.duration) * 100)}%   time folded onto the Heighway dragon`,
  };
  return [
    `${clock(t)} / ${clock(p.duration)}   bar ${Math.floor(bars) + 1}.${Math.floor((bars % 1) * 4) + 1}   ${st.bpm} BPM   ${ms.toFixed(0)} ms`,
    detail[engine],
    `loud ${meter(fs.amp)}  bright ${meter(fs.freq)}  spread ${meter(fs.tex)}  ${fs.pulse > 0.3 ? '●' : '○'}`,
  ];
}

export async function play(track: Track, player: Player, first: EngineName, opts: { mute: boolean; from: number; seconds?: number }): Promise<void> {
  const out = process.stdout;
  const sound = opts.mute ? null : new Sound(track);
  let engine = first, t = opts.from, paused = false, quit = false;
  let started = performance.now();
  const stopAt = opts.seconds ? opts.from + opts.seconds : player.duration;

  const close = () => {
    sound?.close();
    if (process.stdin.isTTY) process.stdin.setRawMode(false);
    process.stdin.pause();
    out.write('\x1b[0m\x1b[?25h\x1b[?1049l');
  };
  const seek = (to: number) => {
    if (sound && !sound.seekable) return;
    t = Math.max(0, Math.min(player.duration - 0.1, to));
    started = performance.now() - (t - opts.from) * 1000;
    sound?.play(t);
    if (paused) sound?.pause(true);
  };
  const onKey = (b: Buffer) => {
    const s = b.toString();
    if (s === 'q' || s === '\x03' || s === '\x1b') quit = true;
    else if (s >= '1' && s <= String(ENGINES.length)) engine = ENGINES[Number(s) - 1];
    else if (s === ' ') { paused = !paused; sound?.pause(paused); if (!paused) started = performance.now() - (t - opts.from) * 1000; }
    else if (s === '\x1b[C') seek(t + 10);
    else if (s === '\x1b[D') seek(t - 10);
  };
  if (process.stdin.isTTY) { process.stdin.setRawMode(true); process.stdin.resume(); process.stdin.on('data', onKey); }
  process.once('SIGTERM', () => { quit = true; });

  out.write('\x1b[?1049h\x1b[?25l\x1b[2J');
  try {
    sound?.play(t);
    let last = performance.now(), ms = 0;
    while (!quit && t < stopAt) {
      const now = performance.now();
      if (!paused) t = opts.from + (now - started) / 1000;
      player.tick((now - last) / 1000, t, !paused);
      last = now;
      const cols = Math.max(20, Math.min(out.columns ?? 100, 200));
      const rows = Math.max(8, (out.rows ?? 36) - 5);
      // two samples a pixel as long as the last frame left room for it
      const pic = player.frame(engine, t, cols, rows * 2, ms < 16 ? 2 : 1, true);
      ms = performance.now() - now;
      const tabs = ENGINES.map((e, i) => (e === engine ? `\x1b[7m ${i + 1} ${e} \x1b[0m` : ` ${i + 1} ${e} `)).join('');
      const lines = [...status(player, engine, t, ms), `${tabs}  space pause  ←→ seek  q quit`];
      out.write(`\x1b[H${blocks(pic, cols, rows * 2)}\n${lines.map(l => `${l}\x1b[K`).join('\n')}`);
      await new Promise(r => setTimeout(r, Math.max(1, 1000 / 24 - ms)));
    }
  } finally {
    close();
  }
}
