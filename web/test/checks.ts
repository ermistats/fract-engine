/**
 * What the page draws, checked in a browser (./run.ts opens it).
 *
 * The deep shaders are compared pixel by pixel with the engine's own CPU pictures, always with a control:
 * the same comparison against a slightly wrong picture, which has to fail.
 */
import { groove, picture, solve, type Look } from '../engine.ts';
import { getPalette } from '../palettes.ts';
import { JULIA_SCALE } from '../render/julia.ts';
import { STYLE_LIST } from '../render/registry.ts';
import { depthAt } from '../render/solved.ts';
import { Stage, type StageSignal } from '../render/stage.ts';

export interface Check { name: string; got: string; want: string; pass: boolean }

const W = 240, H = 180;
/** A pixel differs when a channel is off by more than this, of 255. */
const TOLERANCE = 12;
/** Share of pixels that may differ. The set's edge is chaotic: float32 and float64 part ways there. */
const DIFFER = 0.0025;
/** Share that has to differ in a control. */
const CONTROL = 0.08;

interface Shot { rgba: Uint8ClampedArray; w: number; h: number }

const sleep = (ms: number) => new Promise(ok => setTimeout(ok, ms));
const pct = (x: number) => `${(100 * x).toFixed(2)} %`;

function differing(a: ArrayLike<number>, b: ArrayLike<number>, n: number, strideB = 4): number {
  let k = 0;
  for (let i = 0; i < n; i++) {
    let m = 0;
    for (let j = 0; j < 3; j++) m = Math.max(m, Math.abs(a[i * 4 + j] - b[i * strideB + j]));
    if (m > TOLERANCE) k++;
  }
  return k / n;
}

export async function run(): Promise<Check[]> {
  const out: Check[] = [];
  const same = (name: string, share: number) => out.push({ name, got: pct(share), want: `< ${pct(DIFFER)}`, pass: share < DIFFER });
  const apart = (name: string, share: number) => out.push({ name: `  control: ${name}`, got: pct(share), want: `> ${pct(CONTROL)}`, pass: share > CONTROL });

  const solved = solve(groove(3 / 2, 120, 92), 10), { iso } = solved;

  const host = document.createElement('div');
  host.style.cssText = `position:fixed;left:0;top:0;width:${W}px;height:${H}px`;
  document.body.append(host);
  let time: number | null = null, signal!: StageSignal, failure = '';
  const stage = new Stage(host, { style: 'julia', palette: getPalette('tide'), interactive: false, onFrame: s => { signal = s; }, onError: m => { failure = m; } });
  stage.clock = () => ({ time, playing: false });

  const grab = async (): Promise<Shot> => {
    const im = new Image();
    im.src = stage.snapshot();
    await im.decode();
    const c = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }), g = c.getContext('2d')!;
    g.drawImage(im, 0, 0);
    return { rgba: g.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
  };
  const at = async (t: number | null) => { time = t; stage.setTrack(solved, { solved: true, follow: false, calm: true }); await sleep(60); };

  // ── every style ──
  for (const def of STYLE_LIST) {
    failure = '';
    stage.setStyle(def.key);
    await at(12);
    const a = await grab();
    const gl = def.tech === 'webgl2' ? host.querySelector('canvas')!.getContext('webgl2') : null;
    const error = failure || (gl?.getError() ? 'GL error' : '');
    // painted: not the commonest colour, which is the background
    const count = new Map<number, number>();
    for (let i = 0; i < a.rgba.length; i += 4) { const k = (a.rgba[i] << 16) | (a.rgba[i + 1] << 8) | a.rgba[i + 2]; count.set(k, (count.get(k) ?? 0) + 1); }
    const painted = 1 - Math.max(...count.values()) / (a.w * a.h);
    out.push({ name: `${def.key} draws`, got: error || `${pct(painted)} painted`, want: '> 1.00 %', pass: !error && painted > 0.01 });
    await at(31.3);
    const moved = differing(a.rgba, (await grab()).rgba, a.w * a.h);
    out.push({ name: `${def.key} follows the track`, got: pct(moved), want: '> 0.50 %', pass: moved > 0.005 });
  }

  // ── loop and address against the CPU ──
  for (const [style, t] of [['address', 0], ['address', 20], ['address', 90], ['address', 182], ['loop', 1.3]] as const) {
    stage.setStyle(style);
    await at(t);
    const g = await grab(), look: Look = { hue: 0.2, pulse: 0, glow: signal.amp, detail: signal.tex };
    const name = `${style} at 10^${style === 'loop' ? 10 : (depthAt(iso, t) * Math.log10(2)).toFixed(0)}`;
    same(`${name}, GPU against CPU`, differing(g.rgba, picture(style, t, 1, g.w, g.h, look), g.w * g.h, 3));
    apart(`${name}, zoomed by 1.2`, differing(g.rgba, picture(style, t, 1.2, g.w, g.h, look), g.w * g.h, 3));
  }

  // ── Julia: handing over between the plain and the deep shader ──
  stage.setStyle('julia');
  await at(null);
  stage.view.set({ x: 0.36, y: -0.3, zoom: 7.9, rot: 0.3 });
  stage.wake();
  await sleep(300);
  const plain = await grab(), { c } = signal;
  const n = plain.w * plain.h;
  stage.pilot.enter(c);
  same('julia, plain against deep shader', differing(plain.rgba, (await grab()).rgba, n));
  stage.view.nudge(0.05 * JULIA_SCALE, 0, 1);
  apart('moved by 5 % of a view', differing(plain.rgba, (await grab()).rgba, n));
  stage.view.nudge(-0.05 * JULIA_SCALE, 0, 1);
  stage.pilot.leave();
  same('julia, back on the plain shader', differing(plain.rgba, (await grab()).rgba, n));

  // ── Julia at depth against float64 ──
  stage.home();
  stage.pilot.enter(c);
  const deep = stage.pilot.deep!, near = deep.nearest()!;
  deep.apply(near[0], near[1], 1);
  deep.snap();
  const look: Look = { hue: signal.hue, pulse: 0, glow: signal.amp, detail: signal.tex };
  for (const octaves of [40, 400, 1500]) {
    while (stage.pilot.log2Zoom < octaves) deep.apply(0, 0, 2 ** 6);
    const g = await grab(), name = `julia at 10^${(stage.pilot.log2Zoom * Math.log10(2)).toFixed(0)}`, turn = stage.view.state.rot ?? 0;
    same(`${name}, GPU against CPU`, differing(g.rgba, deep.picture(turn, 0, g.w, g.h, look), g.w * g.h, 3));
    apart(`${name}, moved by 5 % of a view`, differing(g.rgba, deep.picture(turn, 0.05, g.w, g.h, look), g.w * g.h, 3));
  }
  stage.dispose();
  return out;
}
