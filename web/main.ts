/** Bare harness for the real-time renderers: a file (or the microphone) in, one canvas out. */
import { ANALYSIS_SR } from '../src/audio/analyzer.ts';
import { live } from '../src/audio/live.ts';
import { groove } from '../src/audio/synth.ts';
import { getPalette, PALETTES } from '../src/core/palettes.ts';
import { isomorph, isomorphSignature, type Isomorph } from '../src/isomorph.ts';
import { isFractalType, Stage, STYLE_LIST } from '../src/render/index.ts';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const audio = $<HTMLAudioElement>('audio'), out = $<HTMLOutputElement>('out');
const style = $<HTMLSelectElement>('style'), palette = $<HTMLSelectElement>('palette');
const solve = $<HTMLInputElement>('solve');
style.append(...STYLE_LIST.map(s => new Option(s.label, s.key)));
palette.append(...PALETTES.map(p => new Option(p.name, p.id, p.id === 'tide', p.id === 'tide')));

let iso: Isomorph | null = null;
const stage = new Stage($('stage'), {
  style: 'julia', palette: getPalette('tide'),
  onFrame: s => { out.value = s.c ? `c = ${s.c[0].toFixed(5)} ${s.c[1] < 0 ? '−' : '+'} ${Math.abs(s.c[1]).toFixed(5)}i` : ''; },
  onError: m => { out.value = m; },
});
stage.clock = () => ({ time: audio.currentTime > 0 || !audio.paused ? audio.currentTime : null, playing: !audio.paused });

const show = () => { if (iso) stage.setTrack(iso.analysis, solve.checked ? isomorphSignature(iso) : null); };
const load = (pcm: Float32Array) => { live.stop(); iso = isomorph(pcm); show(); };

$<HTMLInputElement>('file').onchange = async e => {
  const file = (e.target as HTMLInputElement).files?.[0];
  if (!file) return;
  out.value = 'analysing…';
  const buf = await new OfflineAudioContext(1, 1, ANALYSIS_SR).decodeAudioData(await file.arrayBuffer());
  const mono = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) buf.getChannelData(c).forEach((v, i) => { mono[i] += v / buf.numberOfChannels; });
  audio.src = URL.createObjectURL(file);
  load(mono);
};
$('mic').onclick = async () => {
  audio.pause();
  try { await live.start('mic'); stage.setLive(live, iso?.analysis); } catch (err) { out.value = (err as Error).message; }
};
style.onchange = () => { if (isFractalType(style.value)) stage.setStyle(style.value); };
palette.onchange = () => stage.setPalette(getPalette(palette.value));
solve.onchange = show;
for (const ev of ['play', 'pause', 'seeked']) audio.addEventListener(ev, () => stage.wake());

load(groove());
