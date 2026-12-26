/**
 * npm run bench [-- --tracks 60] [--markdown]
 *
 * Tempo, voices and intervals against GuitarSet (Xi et al. 2018, CC BY 4.0): 360 excerpts of about 30 s
 * by six guitarists, half accompaniment and half solo, recorded to a click with every note annotated.
 * The clips are streamed from a public copy on Hugging Face, analysed in memory and dropped; a full run
 * reads about 0.9 GB. They are never written to disk and not part of this repository. Anonymous clients
 * get on the order of 100 requests in 5 minutes, so clips are read one at a time and the script waits
 * when it is told to: the default 60 take a few minutes, all 360 about half an hour.
 */
import { parseArgs } from 'node:util';
import { ANALYSIS_SR, analyzePcm } from '../src/audio/analyzer.ts';
import { parseWav, resampleSinc } from '../src/audio/decode.ts';
import { analyzeHarmony, SpectrumProbe } from '../src/audio/harmony.ts';
import { cosine, intervals, matched, sounding, tempoScore, top, type Note } from './score.ts';

const API = 'https://datasets-server.huggingface.co/rows?dataset=jhartquist%2Fguitarset&config=default&split=train';
/** Excerpts there are, and rows per request: the API scans at most 300 MB for one. */
const TOTAL = 360, BATCH = 4;
/** Between clips, and the length of the host's rate window, ms. */
const BREATH = 500, WINDOW = 300_000;
/** The harmony analyser's own frames: 8192 samples every 4096. */
const HOP = 4096;

interface Row { track_id: string; style: 'comp' | 'solo'; tempo_bpm: number; notes: Note[]; audio_mono_mic: { src: string }[] }
interface Result {
  style: string; tempo: number; bpm: number;
  hits: number; found: number; notes: number;
  /** Interval classes, 0 = semitone. −1: none reported. */
  interval: number; truth: Float64Array; heard: Float64Array;
}

const pause = (ms: number) => new Promise(ok => setTimeout(ok, ms));
async function get(url: string): Promise<Response> {
  for (let i = 0; ; i++) {
    const r = await fetch(url).catch(() => null);
    if (r?.ok) return r;
    if (i === 4) throw new Error(`${r?.status ?? 'no answer'} from ${new URL(url).host}`);
    // 429 says when to come back, in one header or the other; without either, after a whole window
    const reset = Number(r?.headers.get('retry-after') ?? /t=(\d+)/.exec(r?.headers.get('ratelimit') ?? '')?.[1] ?? NaN) * 1000;
    const wait = r?.status === 429 ? (Number.isFinite(reset) ? reset + 1000 : WINDOW) : 3000 * (i + 1);
    if (wait > 10_000) console.error(`the host asks to wait: going on in ${Math.round(wait / 1000)} s`);
    await pause(wait);
  }
}

async function score(row: Row): Promise<Result> {
  const wav = parseWav(Buffer.from(await (await get(row.audio_mono_mic[0].src)).arrayBuffer()));
  const pcm = resampleSinc(wav.mono, wav.sampleRate, ANALYSIS_SR);

  const { interval, histogram } = analyzeHarmony(pcm);
  const truth = new Float64Array(11), heard = new Float64Array(11), probe = new SpectrumProbe();
  let hits = 0, found = 0, notes = 0;
  for (let start = 0; start + 2 * HOP <= pcm.length; start += HOP) {
    const real = sounding(row.notes, (start + HOP) / ANALYSIS_SR);
    const voices = probe.at(pcm, start).map(v => 69 + 12 * Math.log2(v.hz / 440));
    intervals(real, truth);
    if (!real.length) continue;
    hits += matched(voices, real);
    found += voices.length;
    notes += real.length;
  }
  histogram.forEach((w, cents) => { const k = Math.round(cents / 100); if (k >= 1 && k <= 11) heard[k - 1] += w; });
  return {
    style: row.style, tempo: row.tempo_bpm, bpm: analyzePcm(pcm, ANALYSIS_SR).stats.bpm, hits, found, notes,
    interval: interval ? Math.round(interval.cents / 100) - 1 : -1, truth, heard,
  };
}

const { values: opt } = parseArgs({ options: { tracks: { type: 'string', default: '60' }, markdown: { type: 'boolean', default: false } } });
const count = Math.max(1, Math.min(TOTAL, Number(opt.tracks) || 60));
// whole batches of neighbouring rows, spread over the six players; a batch is half accompaniment, half solo
const batches = Math.ceil(count / BATCH), results: Result[] = [];
let failed = 0;
for (let b = 0; b < batches; b++) {
  const length = Math.min(BATCH, count - b * BATCH), offset = Math.floor((b * TOTAL) / batches);
  const { rows } = await (await get(`${API}&offset=${offset}&length=${length}`)).json() as { rows: { row: Row }[] };
  for (const { row } of rows) {
    try { results.push(await score(row)); } catch (e) { failed++; console.error(`${row.track_id}: ${(e as Error).message}`); }
    if (process.stderr.isTTY) process.stderr.write(`\r${results.length} of ${count}`);
    await pause(BREATH);
  }
}
if (process.stderr.isTTY) process.stderr.write('\r');
if (!results.length) process.exit(1);

const share = (list: Result[], ok: (r: Result) => boolean) => `${((100 * list.filter(ok).length) / list.length).toFixed(0)} %`;
const sum = (list: Result[], f: (r: Result) => number) => list.reduce((a, r) => a + f(r), 0);
const columns = [results, results.filter(r => r.style === 'comp'), results.filter(r => r.style === 'solo')];
/** The answer that is right most often without listening. */
const constant = (list: Result[], ok: (r: Result, guess: number) => boolean, guesses: number[]) =>
  share(list, r => ok(r, guesses.reduce((a, b) => (list.filter(x => ok(x, b)).length > list.filter(x => ok(x, a)).length ? b : a))));
// a solo line may never sound two notes at once: no interval to find
const chordal = (list: Result[]) => list.filter(r => r.truth.some(x => x > 0));
const rank = (r: Result) => (r.interval < 0 ? 99 : [...r.truth].filter(x => x > r.truth[r.interval]).length + (r.truth[r.interval] > 0 ? 0 : 99));

const table: [string, (list: Result[]) => string][] = [
  ['Excerpts', l => String(l.length)],
  ['**Tempo** within 4 %', l => share(l, r => tempoScore(r.bpm, r.tempo).exact)],
  ['or a double, triple, half or third of it', l => share(l, r => tempoScore(r.bpm, r.tempo).octave)],
  ['always the same tempo, the luckiest one', l => constant(l, (r, g) => tempoScore(g, r.tempo).exact, Array.from({ length: 200 }, (_, i) => 50 + i))],
  ['**Voices** that are real notes (precision)', l => `${((100 * sum(l, r => r.hits)) / sum(l, r => r.found)).toFixed(0)} %`],
  ['real notes that are found (recall)', l => `${((100 * sum(l, r => r.hits)) / sum(l, r => r.notes)).toFixed(0)} %`],
  ['**Interval** of the excerpt is the commonest one played', l => share(chordal(l), r => rank(r) === 0)],
  ['is among the three commonest', l => share(chordal(l), r => rank(r) < 3)],
  ['always the same interval, the luckiest one', l => constant(chordal(l), (r, g) => top(r.truth) === g, Array.from({ length: 11 }, (_, i) => i))],
  ['Interval histogram, cosine to the notes’ own', l => (sum(chordal(l), r => cosine(r.heard, r.truth)) / chordal(l).length).toFixed(2)],
];
const rows = table.map(([name, f]) => [name, ...columns.map(l => (l.length ? f(l) : '–'))]);
const head = ['', 'All', 'Accompaniment', 'Solo'];
if (opt.markdown) {
  console.log(`| ${head.join(' | ')} |\n|${head.map(() => '---').join('|')}|`);
  for (const r of rows) console.log(`| ${r.join(' | ')} |`);
} else for (const r of [head, ...rows]) console.log(r.map((x, i) => (i ? x.padStart(15) : x.replaceAll('**', '').padEnd(56))).join(''));
if (failed) console.log(`\n${failed} of ${count} tracks could not be read`);
