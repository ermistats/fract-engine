#!/usr/bin/env node
import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { INTERVAL_CLASSES } from '../src/audio/progression.ts';
import { PALETTES, isPaletteId } from '../src/core/palettes.ts';
import { toDecimal } from '../src/dynamics/fixed.ts';
import { isomorph, type Isomorph } from '../src/isomorph.ts';
import { ENGINES, isEngine, Player, type EngineName } from './engines.ts';
import { renderParallel } from './parallel.ts';
import { play } from './play.ts';
import { encodePng } from './png.ts';
import { blocks } from './term.ts';
import { loadTrack } from './track.ts';

const USAGE = `fract: music as dynamical systems

  fract play    <track> [--engine ${ENGINES.join('|')}] [--mute] [--from s]
  fract analyze <track> [--json]
  fract render  <track> [--engine …] [--at s] [--size 1200x900] [--out file.png]
  fract verify  [group …] [--markdown]

  <track>  an audio file (.wav, or anything ffmpeg reads), or a generated one:
           synth:3/2                       two notes a fifth apart
           synth:groove[:ratio[:bar[:bpm]]]  e.g. synth:groove:5/4:10010010:124

  --palette ${PALETTES.map(p => p.id).join('|')}
`;

const { values: opt, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    engine: { type: 'string', default: 'julia' }, palette: { type: 'string', default: 'tide' },
    size: { type: 'string', default: '1200x900' }, out: { type: 'string' }, at: { type: 'string' },
    from: { type: 'string', default: '0' }, seconds: { type: 'string' },
    mute: { type: 'boolean', default: false }, json: { type: 'boolean', default: false }, markdown: { type: 'boolean', default: false }, help: { type: 'boolean', short: 'h', default: false },
  },
});

const bounds = ({ enclosure: e }: Isomorph) => (Number.isFinite(e.lo + e.hi) ? ` in [${e.lo.toFixed(4)}, ${e.hi.toFixed(4)}]` : '');

function report(iso: Isomorph, name: string): string {
  const { analysis: a, harmony: { interval: iv }, multifractal: mf, rotation: r, lock, loop } = iso;
  const s = a.stats, c = lock.c;
  const L = loop && Math.hypot(...loop.multiplier);
  const deep = iso.depth[iso.depth.length - 1];
  const rows: [string, string][] = [
    ['track', `${name}, ${s.duration.toFixed(1)} s`],
    ['tempo, energy', `${s.bpm} BPM, ${(s.energy * 100).toFixed(0)} %`],
    ['centroid', `${s.brightness.toFixed(0)} Hz`],
    ['', ''],
    ['interval', iv ? `${iv.cents.toFixed(0)} cents ≈ ${iv.p}/${iv.q} (${iv.error >= 0 ? '+' : ''}${iv.error.toFixed(1)}), ${(iv.strength * 100).toFixed(0)} % of the harmony` : 'none heard'],
    ['  → rotation', `α turns by ${r.p}/${r.q}${r.fromInterval ? ` (Stern–Brocot ${iv!.path})` : ' (from brightness)'}: ${r.q} arms`],
    ...(iso.harmony.progression.length > 1 ? [['over time', iso.harmony.progression.map(g => `${INTERVAL_CLASSES[g.cls].a}:${INTERVAL_CLASSES[g.cls].b} ${Math.round(g.end - g.start)}s`).join(', ')] as [string, string]] : []),
    ['loudness curve', `fractal dimension ${iso.target.toFixed(4)}`],
    ['  → Julia set', `dim_H = ${lock.dim.toFixed(4)}${bounds(iso)} at |f′(α)| = ${lock.r.toFixed(4)}, ${lock.connected ? 'connected' : 'Cantor dust'}${lock.clamped ? ' (closest this ray allows)' : ''}${lock.approximate ? ' (approximate)' : ''}`],
    ['  → c', `${c[0].toFixed(12)} ${c[1] < 0 ? '−' : '+'} ${Math.abs(c[1]).toFixed(12)}i`],
    ['bar', `${iso.word.join('')} (contrast ${iso.bar.contrast.toFixed(2)})`],
    ['  → cycle', loop ? `period ${loop.period} at ${loop.z[0].toFixed(6)} ${loop.z[1] < 0 ? '−' : '+'} ${Math.abs(loop.z[1]).toFixed(6)}i, |Λ| = ${L!.toFixed(2)}` : 'no short cycle spells it'],
    ['contour', `${iso.contour.length} symbols ${iso.contour.slice(0, 32).join('')}…`],
    ['  → address', `${toDecimal(iso.address.re, iso.address.bits, 40)}…`],
    ['', `${toDecimal(iso.address.im, iso.address.bits, 40)}…i`],
    ['', `${iso.address.bits} bits, read back by zooming to 1e${(deep * Math.log10(2)).toFixed(0)}`],
    ['scaling', mf ? `h(2) = ${mf.hurst.toFixed(3)} above 1 s, log–log fit R² ≥ ${mf.fit.toFixed(3)}${mf.fit < 0.98 ? ': not a clean power law' : ''}` : 'track too short'],
  ];
  return rows.map(([k, v]) => (k || v ? `  ${k.padEnd(16)}${v}` : '')).join('\n');
}

async function main(): Promise<number> {
  const [cmd, arg, ...rest] = positionals;
  if (opt.help || !cmd) { process.stdout.write(USAGE); return cmd || opt.help ? 0 : 1; }

  if (cmd === 'verify') {
    const { checks } = await import('../src/verify.ts');
    const names = [arg, ...rest].filter(Boolean);
    for (const n of names) if (!checks[n]) throw new Error(`no check group "${n}" (${Object.keys(checks).join(', ')})`);
    if (opt.markdown) {
      console.log('| | Claim | Expected | Measured |\n|---|---|---|---|');
      for (const n of names.length ? names : Object.keys(checks)) {
        for (const c of checks[n]()) console.log(`| ${c.pass ? '✓' : '✗'} | ${c.group}: ${c.claim.replaceAll('|', '\\|')} | ${c.expected.replaceAll('|', '\\|')} | ${c.got} |`);
      }
      return 0;
    }
    let failed = 0, total = 0, group = '';
    for (const n of names.length ? names : Object.keys(checks)) {
      for (const c of checks[n]()) {
        if (c.group !== group) { group = c.group; console.log(`\n${group}`); }
        console.log(`  ${c.pass ? '✓' : '✗'} ${c.claim}\n      want ${c.expected}   got ${c.got}`);
        total++;
        if (!c.pass) failed++;
      }
    }
    console.log(`\n${total - failed} of ${total} passed`);
    return failed ? 1 : 0;
  }

  if (!['play', 'analyze', 'render'].includes(cmd)) throw new Error(`unknown command "${cmd}"\n\n${USAGE}`);
  if (!arg) throw new Error(`${cmd} needs a track\n\n${USAGE}`);
  if (!isEngine(opt.engine)) throw new Error(`no engine "${opt.engine}" (${ENGINES.join(', ')})`);
  if (!isPaletteId(opt.palette)) throw new Error(`no palette "${opt.palette}"`);
  const engine: EngineName = opt.engine;
  const track = loadTrack(arg);
  if (track.pcm.length < 22050) throw new Error('the track is shorter than a second');
  const iso = isomorph(track.pcm);

  if (cmd === 'analyze') {
    if (opt.json) {
      const { analysis, harmony, address, depth, profile: _p, higuchi: _h, ...x } = iso;
      const { histogram: _, ...h } = harmony;
      console.log(JSON.stringify({
        track: track.name, stats: analysis.stats, harmony: h, ...x, loopCenter: undefined, contour: x.contour.join(''), word: x.word.join(''),
        bar: { ...x.bar, weights: x.bar.weights && [...x.bar.weights] },
        address: { bits: address.bits, re: toDecimal(address.re, address.bits, 300), im: toDecimal(address.im, address.bits, 300) },
        depthLog2: depth[depth.length - 1],
      }, null, 2));
    } else console.log(report(iso, track.name));
    return 0;
  }

  const player = new Player(iso, track.pcm, opt.palette);
  if (cmd === 'play') {
    await play(track, player, engine, { mute: opt.mute, from: Number(opt.from) || 0, ...(opt.seconds && { seconds: Number(opt.seconds) }) });
    return 0;
  }

  const at = opt.at === undefined ? null : Number(opt.at);
  if (at !== null) {
    if (!(at >= 0 && at <= player.duration)) throw new Error(`--at must be within 0 and ${player.duration.toFixed(1)}`);
    player.fs.snap(at);
  }
  // without --out the picture goes to the terminal itself
  if (!opt.out) {
    const w = Math.min(process.stdout.columns ?? 100, 160), h = Math.round((w * 9) / 16) & ~1;
    console.log(blocks(player.frame(engine, at, w, h, 4, true), w, h));
    return 0;
  }
  const [, sw, sh] = /^(\d+)x(\d+)$/.exec(opt.size) ?? [];
  const w = Number(sw), h = Number(sh);
  if (!(w >= 16 && h >= 16 && w * h <= 1e8)) throw new Error(`bad --size "${opt.size}", expected e.g. 1200x900`);
  const t0 = performance.now();
  const job = player.job(engine, at, w, h, 4);
  const rgb = job ? await renderParallel(job) : player.dragon(at, w, h);
  writeFileSync(opt.out, encodePng(rgb, w, h));
  console.log(`${opt.out}  ${w}×${h}  ${engine}${job ? `  scale ${job.camera.scale.toExponential(2)}` : ''}  ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return 0;
}

main().then(code => { process.exitCode = code; }, err => {
  console.error(`fract: ${(err as Error).message}`);
  process.exitCode = 1;
});
