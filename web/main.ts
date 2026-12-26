/** The test page: a track in, one of ten fractals out, and the maths beside it. */
import { ANALYSIS_SR } from '../src/audio/analyzer.ts';
import { live, LiveSupport } from '../src/audio/live.ts';
import { getPalette, PALETTES, type Palette } from '../src/core/palettes.ts';
import { isomorphSignature } from '../src/isomorph.ts';
import { setJuliaCalmQuiet } from '../src/render/julia.ts';
import { isFractalType, Stage, STYLE_LIST, styleDef, type SolvedTrack, type StageSignal } from '../src/render/index.ts';
import type { FractalType } from '../src/core/types.ts';
import { MathsPanel } from './maths.ts';
import { INK, mmss, Plot } from './plot.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const audio = $<HTMLAudioElement>('audio'), seek = $<HTMLInputElement>('seek'), play = $<HTMLButtonElement>('play');
const solve = $<HTMLInputElement>('solve'), follow = $<HTMLInputElement>('follow'), calm = $<HTMLInputElement>('calm'), status = $('status');

interface Track { name: string; pcm: Float32Array; solved: SolvedTrack }
let track: Track | null = null;
let style: FractalType = 'julia';
let signal: StageSignal | null = null;
/** Until when moving plots keep redrawing after the last change. */
let awake = 0;
const wake = (ms = 900) => { awake = Math.max(awake, performance.now() + ms); };

const accentOf = (p: Palette): string => (p.light ? '#e8e6df' : p.css(0.72));
const stage = new Stage($('stage'), {
  style, palette: getPalette('tide'),
  onFrame: s => { signal = s; },
  onError: m => say(m, true),
});
const time = () => (audio.currentTime > 0 || !audio.paused ? audio.currentTime : null);
stage.clock = () => ({ time: time(), playing: !audio.paused });
const maths = new MathsPanel($('right'));
const wave = replaceWave();

function replaceWave(): Plot {
  const p = new Plot(document.createElement('div'), 56, 'Loudness over the track');
  p.el.setAttribute('aria-hidden', 'true');
  $('wave').replaceWith(p.el);
  return p;
}
function say(text: string, bad = false): void {
  status.textContent = text;
  status.classList.toggle('bad', bad);
}

// ─── track ────────────────────────────────────────────────────────────────────

let solver: Worker | null = null;
function analyse(pcm: Float32Array): Promise<SolvedTrack> {
  solver?.terminate(); // a newer track replaces the one being solved
  const w = solver = new Worker(new URL('./solve.worker.ts', import.meta.url), { type: 'module' });
  return new Promise((ok, no) => {
    w.onmessage = e => { w.terminate(); if (e.data.error) no(new Error(e.data.error)); else ok(e.data); };
    w.onerror = e => { w.terminate(); no(new Error(e.message || 'the solver stopped')); };
    w.postMessage(pcm);
  });
}

let ticket = 0;
async function load(name: string, bytes: () => Promise<ArrayBuffer>, url: () => string): Promise<void> {
  const mine = ++ticket;
  stopLive();
  audio.pause();
  say('Reading the file…');
  try {
    const pcm = await decode(await bytes());
    if (mine !== ticket) return;
    if (pcm.length < ANALYSIS_SR) throw new Error('That is shorter than a second.');
    say('Solving…');
    const solved = await analyse(pcm);
    if (mine !== ticket) return;
    if (audio.src.startsWith('blob:')) URL.revokeObjectURL(audio.src);
    audio.src = url();
    track = { name, pcm, solved };
    paint(randomPalette());
    sync();
    stage.home();
    say('');
    show();
  } catch (err) {
    if (mine === ticket) say(err instanceof DOMException ? 'This browser cannot read that file.' : (err as Error).message, true);
  }
}

async function decode(file: ArrayBuffer): Promise<Float32Array> {
  const buf = await new OfflineAudioContext(1, 1, ANALYSIS_SR).decodeAudioData(file);
  const mono = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) buf.getChannelData(c).forEach((v, i) => { mono[i] += v / buf.numberOfChannels; });
  return mono;
}
const plain = (file: string) => file.replace(/\.[^.]+$/, '');

/** Hand the current track to the stage and the panel. */
function show(): void {
  if (!track) return;
  const signature = solve.checked ? isomorphSignature(track.solved.iso, { follow: follow.checked }) : null;
  stage.setTrack(track.solved.iso.analysis, { signature, solved: track.solved });
  maths.setTrack({ iso: track.solved.iso, pcm: track.pcm }, signature, solve.checked);
  wave.dirty = true;
  wake();
}

const songs = $<HTMLSelectElement>('songs');
const song = (file: string) => {
  const url = `/songs/${encodeURIComponent(file)}`;
  return load(plain(file), async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error('That song is no longer in songs/.');
    return r.arrayBuffer();
  }, () => url);
};
const open = (file: File) => { songs.value = ''; return load(plain(file.name), () => file.arrayBuffer(), () => URL.createObjectURL(file)); };
/** The files in songs/, when the dev server is there to list them. The first one is opened. */
async function listSongs(): Promise<void> {
  const files: string[] = await fetch('/songs/').then(r => r.json()).catch(() => []);
  songs.hidden = !files.length;
  if (!files.length) { say('Open an audio file, or drop one here.'); return; }
  const none = new Option('Choose a song…', '');
  none.hidden = true;
  songs.replaceChildren(none, ...files.map(f => new Option(plain(f), f)));
  songs.value = files[0];
  await song(files[0]);
}
songs.onchange = () => { if (songs.value) void song(songs.value); };
$<HTMLInputElement>('file').onchange = e => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) void open(f); };
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer?.files[0]; if (f) void open(f); });

// ─── live sound ───────────────────────────────────────────────────────────────

const support = LiveSupport();
$<HTMLButtonElement>('tab').disabled = !support.display;
$<HTMLButtonElement>('mic').disabled = !support.mic;
const listening = () => live.status === 'listening';
async function listen(kind: 'mic' | 'display'): Promise<void> {
  if (listening()) stopLive();
  audio.pause();
  ticket++;
  try {
    say(kind === 'mic' ? 'Asking for the microphone…' : 'Pick a tab and leave its audio on…');
    await live.start(kind);
    if (styleDef(style).solved) pick('julia');
    stage.setLive(live, track?.solved.iso.analysis);
    maths.setTrack(null, null, false);
  } catch (err) {
    say((err as Error).message, true);
    return;
  }
  sync();
}
function stopLive(): void {
  if (live.status !== 'idle') live.stop();
  sync();
}
/** Controls that depend on whether a track or a live source is playing. */
function sync(): void {
  const on = listening();
  $('stop').hidden = !on;
  $('transport').hidden = on || !track;
  for (const o of solvedMenu.options) if (isFractalType(o.value)) o.disabled = on && !!styleDef(o.value).solved;
  const isJulia = style === 'julia' || style === 'qjulia';
  solve.disabled = on || !isJulia;
  follow.disabled = on || style !== 'julia' || !solve.checked || !track?.solved.iso.harmony.progression.length;
  calm.disabled = style !== 'julia';
  // the menu already shows the name of a song picked there
  $('name').textContent = on ? live.label : songs.value ? '' : track?.name ?? '';
  if (on) say(live.snapshot ? (live.sounding ? 'Listening' : 'No sound coming in') : `Listening: ${Math.min(3, live.heardSec).toFixed(1)} of 3 s before the first picture`);
}
const more = $<HTMLButtonElement>('more'), menu = $('menu');
function openMenu(on: boolean): void {
  menu.hidden = !on;
  more.setAttribute('aria-expanded', String(on));
  if (on) menu.querySelector<HTMLButtonElement>('button:not(:disabled)')?.focus({ focusVisible: false } as FocusOptions);
}
more.onclick = () => openMenu(menu.hidden);
document.addEventListener('pointerdown', e => { if (!menu.hidden && !(e.target as Element).closest('.foot')) openMenu(false); });
menu.addEventListener('click', () => openMenu(false));
menu.parentElement!.addEventListener('keydown', e => { if (e.key === 'Escape' && !menu.hidden) { openMenu(false); more.focus(); e.stopPropagation(); } });
$('mic').onclick = () => void listen('mic');
$('tab').onclick = () => void listen('display');
$('stop').onclick = () => { stopLive(); show(); say(''); };
live.subscribe(() => {
  if (listening()) sync();
  else if (live.endedReason) { const why = live.endedReason; live.endedReason = null; sync(); show(); say(why); }
});

// ─── playback ─────────────────────────────────────────────────────────────────

const toggle = () => { if (!track || listening()) return; if (audio.paused) void audio.play().catch(() => say('The browser blocked playback. Press Play again.', true)); else audio.pause(); };
play.onclick = toggle;
seek.oninput = () => { if (track) audio.currentTime = Number(seek.value) * track.solved.iso.analysis.stats.duration; };
for (const ev of ['play', 'pause', 'seeked', 'ended', 'emptied']) {
  audio.addEventListener(ev, () => { play.textContent = audio.paused ? 'Play' : 'Pause'; stage.wake(); wave.dirty = true; wake(); });
}

function drawWave(): void {
  if (!track || !wave.begin()) return;
  const { loud, bright } = track.solved, n = Math.floor(wave.w / 3), at = (time() ?? 0) / track.solved.iso.analysis.stats.duration;
  const pal = stage.palette;
  for (let k = 0; k < n; k++) {
    const a = Math.floor((k * loud.length) / n), b = Math.floor(((k + 1) * loud.length) / n);
    let l = 0, c = 0;
    for (let i = a; i < b; i++) { l += loud[i]; c += bright[i]; }
    const h = Math.max(1, (l / (b - a)) * wave.h);
    wave.g.globalAlpha = k / n <= at ? 1 : 0.4;
    wave.g.fillStyle = pal.light ? INK.text2 : pal.css(0.45 + (0.55 * c) / (b - a));
    wave.g.fillRect(k * 3, (wave.h - h) / 2, 2, h);
  }
  wave.g.globalAlpha = 1;
  wave.line(at * wave.w, 0, at * wave.w, wave.h, INK.text);
}

// ─── fractal, palette, parameters ─────────────────────────────────────────────

const SOLVED: FractalType[] = ['julia', 'loop', 'address', 'dragon', 'qjulia'];
const ORDER = [...SOLVED, ...STYLE_LIST.map(s => s.key).filter(k => !SOLVED.includes(k))];
const solvedMenu = $<HTMLSelectElement>('solvedStyles'), drivenMenu = $<HTMLSelectElement>('drivenStyles');
for (const [menu, keys] of [[solvedMenu, SOLVED], [drivenMenu, ORDER.slice(SOLVED.length)]] as const) {
  const none = new Option('Choose…', '');
  none.hidden = true;
  menu.append(none, ...keys.map(k => new Option(styleDef(k).label, k)));
  let byPointer = false;
  menu.onpointerdown = () => { byPointer = true; };
  menu.onchange = () => {
    if (isFractalType(menu.value)) pick(menu.value);
    // after a click the space bar should play again, not reopen the menu
    if (byPointer) menu.blur();
    byPointer = false;
  };
}
function pick(key: FractalType): void {
  if (listening() && styleDef(key).solved) return;
  // there is no reset button: another fractal (setStyle) or another track starts from the home view
  style = key;
  // one fractal at a time: the other menu goes back to "Choose…"
  for (const [menu, mine] of [[solvedMenu, SOLVED.includes(key)], [drivenMenu, !SOLVED.includes(key)]] as const) {
    menu.value = mine ? key : '';
    menu.classList.toggle('on', mine);
  }
  $('blurb').textContent = `${styleDef(key).blurb}.`;
  const { rotatable } = styleDef(key);
  $('turnL').hidden = $('turnR').hidden = !rotatable;
  stage.setStyle(key);
  maths.setStyle(key);
  sync();
  wake();
}

/** Any palette but the one on screen. Paper is left out: a light picture in a dark page. */
function randomPalette(): Palette {
  const pool = PALETTES.filter(p => !p.light && p.id !== stage.palette.id);
  return pool[Math.floor(Math.random() * pool.length)];
}
function paint(p: Palette): void {
  document.documentElement.style.setProperty('--accent', accentOf(p));
  stage.setPalette(p);
  maths.setPalette(p, accentOf(p));
  wave.dirty = true;
  wake();
}
solve.onchange = follow.onchange = () => { sync(); show(); };
calm.onchange = () => { setJuliaCalmQuiet(calm.checked); show(); };

// ─── view, panels, keys ───────────────────────────────────────────────────────

const view = (f: () => void) => () => { f(); stage.wake(); };
// hold to keep going: Julia dives towards the set, faster the longer it is held
for (const [id, dir] of [['zoomIn', 1], ['zoomOut', -1]] as const) {
  const b = $(id);
  b.onpointerdown = e => { if (e.button === 0) { b.setPointerCapture(e.pointerId); stage.zoomStart(dir); } };
  b.onpointerup = b.onpointercancel = () => stage.zoomEnd();
  // keyboard and assistive clicks have no pointer: one step
  b.onclick = e => { if (e.detail === 0) { stage.zoomStart(dir); stage.zoomEnd(); } };
}
$('turnL').onclick = view(() => stage.view.rotateBy(-Math.PI / 12));
$('turnR').onclick = view(() => stage.view.rotateBy(Math.PI / 12));
$('save').onclick = () => {
  const a = document.createElement('a');
  a.href = stage.snapshot();
  a.download = `${(track?.name ?? 'fractal').replace(/[^\w-]+/g, '-')}-${style}.png`;
  a.click();
};
const full = () => { if (document.fullscreenElement) void document.exitFullscreen(); else void document.querySelector('main')!.requestFullscreen().catch(() => undefined); };

function side(which: 'left' | 'right'): void {
  const hidden = document.body.classList.toggle(`no-${which}`);
  const b = $(which === 'left' ? 'toggleL' : 'toggleR');
  b.setAttribute('aria-expanded', String(!hidden));
  b.textContent = (which === 'left') === hidden ? '›' : '‹';
}
$('toggleL').onclick = () => side('left');
$('toggleR').onclick = () => side('right');

addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const el = e.target as HTMLElement, type = (el as HTMLInputElement).type;
  if (el instanceof HTMLSelectElement || (type === 'range' && e.key.startsWith('Arrow'))) return;
  // these use the space bar themselves
  if (e.key === ' ' && (el instanceof HTMLButtonElement || type === 'checkbox' || el.tagName === 'SUMMARY')) return;
  if (e.key === ' ') toggle();
  else if (/^[0-9]$/.test(e.key)) { const k = ORDER[(Number(e.key) + 9) % 10]; if (k) pick(k); }
  else if (e.key === 'ArrowLeft') audio.currentTime = Math.max(0, audio.currentTime - 5);
  else if (e.key === 'ArrowRight') audio.currentTime = Math.min(audio.duration || 0, audio.currentTime + 5);
  else if (e.key === '[') side('left');
  else if (e.key === ']') side('right');
  else if (e.key === 'f' || e.key === 'F') full();
  else return;
  e.preventDefault();
});

// ─── loop ─────────────────────────────────────────────────────────────────────

function tick(now: number): void {
  requestAnimationFrame(tick);
  const on = listening(), moving = !audio.paused || on || now < awake || stage.pilot.flying || stage.view.busy;
  if (track && !on) {
    const d = track.solved.iso.analysis.stats.duration, t = time() ?? 0;
    const text = `${mmss(t)} / ${mmss(d)}`;
    if ($('clock').textContent !== text) $('clock').textContent = text;
    if (document.activeElement !== seek || !audio.paused) seek.value = String(t / d);
    seek.setAttribute('aria-valuetext', text);
    if (wave.dirty || !audio.paused) drawWave();
  }
  if (track || on) maths.frame({ t: on ? null : time(), active: moving, signal, feed: on ? live : null, deep: stage.pilot.deep });
}

paint(randomPalette());
pick('julia');
requestAnimationFrame(tick);
void listSongs();
