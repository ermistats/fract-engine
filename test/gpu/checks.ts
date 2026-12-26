/**
 * What the shaders draw, checked in a browser (test/gpu/run.ts opens it).
 *
 * Wherever a CPU version of the same picture exists the two are compared pixel by pixel, always with
 * a control: the same comparison against a slightly wrong picture, which has to fail. The styles
 * without one are only checked for compiling, GL errors, and drawing something that changes with the
 * music.
 */
import { groove } from '../../src/audio/synth.ts';
import { getPalette } from '../../src/core/palettes.ts';
import { lookOf, rasterJulia, shade, slicesOf } from '../../src/cpu.ts';
import type { DeepView } from '../../src/dynamics/deepView.ts';
import { depthAt, isomorph, isomorphSignature, loopCamera } from '../../src/isomorph.ts';
import { Stage, STYLE_LIST, type StageSignal } from '../../src/render/index.ts';
import { JULIA_SCALE } from '../../src/render/julia.ts';

export interface GpuCheck { name: string; got: string; want: string; pass: boolean }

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

function differing(a: ArrayLike<number>, b: ArrayLike<number>, n: number, strideA = 4, strideB = 4): number {
  let k = 0;
  for (let i = 0; i < n; i++) {
    let m = 0;
    for (let j = 0; j < 3; j++) m = Math.max(m, Math.abs(a[i * strideA + j] - b[i * strideB + j]));
    if (m > TOLERANCE) k++;
  }
  return k / n;
}

export async function run(): Promise<GpuCheck[]> {
  const out: GpuCheck[] = [];
  const same = (name: string, share: number) => out.push({ name, got: pct(share), want: `< ${pct(DIFFER)}`, pass: share < DIFFER });
  const apart = (name: string, share: number) => out.push({ name: `  control: ${name}`, got: pct(share), want: `> ${pct(CONTROL)}`, pass: share > CONTROL });

  const pcm = groove({ bars: 92, bpm: 120 });
  const iso = isomorph(pcm);
  const palette = getPalette('tide');
  const signature = isomorphSignature(iso);
  const solved = { iso, order: 10, ...slicesOf(pcm, iso.analysis.features.freq, 10) };

  const host = document.createElement('div');
  host.style.cssText = `position:fixed;left:0;top:0;width:${W}px;height:${H}px`;
  document.body.append(host);
  let time: number | null = null, signal!: StageSignal, failure = '';
  const stage = new Stage(host, { style: 'julia', palette, interactive: false, onFrame: s => { signal = s; }, onError: m => { failure = m; } });
  stage.clock = () => ({ time, playing: false });

  const grab = async (): Promise<Shot> => {
    const im = new Image();
    im.src = stage.snapshot();
    await im.decode();
    const c = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }), g = c.getContext('2d')!;
    g.drawImage(im, 0, 0);
    return { rgba: g.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
  };
  const at = async (t: number | null) => { time = t; stage.setTrack(iso.analysis, { signature, solved }); await sleep(60); };

  // ── every style ──
  for (const def of STYLE_LIST) {
    failure = '';
    stage.setStyle(def.key);
    await at(12);
    // progressive styles need a few frames
    await sleep(def.adaptive ? 0 : 500);
    const a = await grab();
    const gl = def.tech === 'webgl2' ? host.querySelector('canvas')!.getContext('webgl2') : null;
    const error = failure || (gl?.getError() ? 'GL error' : '');
    // painted: not the commonest colour, which is the background of the line drawings
    const count = new Map<number, number>();
    for (let i = 0; i < a.rgba.length; i += 4) { const k = (a.rgba[i] << 16) | (a.rgba[i + 1] << 8) | a.rgba[i + 2]; count.set(k, (count.get(k) ?? 0) + 1); }
    const painted = 1 - Math.max(...count.values()) / (a.w * a.h);
    out.push({ name: `${def.key} draws`, got: error || `${pct(painted)} painted`, want: '> 1.00 %', pass: !error && painted > 0.01 });
    await at(31.3);
    await sleep(def.adaptive ? 0 : 500);
    const b = await grab(), moved = differing(a.rgba, b.rgba, a.w * a.h);
    out.push({ name: `${def.key} follows the track`, got: pct(moved), want: '> 0.50 %', pass: moved > 0.005 });
  }

  // ── loop and address against the CPU engine ──
  for (const [style, t] of [['address', 0], ['address', 20], ['address', 90], ['address', 182], ['loop', 1.3]] as const) {
    stage.setStyle(style);
    await at(t);
    const g = await grab();
    const camera = style === 'address' ? { scale: 2 ** -depthAt(iso, t) } : loopCamera(iso.loop!, iso.word.length, t / (8 * iso.bar.slotSec), 1e-10);
    const job = {
      c: iso.lock.c, center: style === 'address' ? iso.address : iso.loopCenter!, camera, width: g.w, height: g.h, taps: 4 as const, maxIter: 6000,
      look: lookOf(palette, { hue: 0.2, pulse: 0, glow: signal.amp, detail: signal.tex, periodic: style === 'loop' }),
    };
    const name = `${style} at 10^${(-Math.log10(camera.scale)).toFixed(0)}`;
    same(`${name}, GPU against CPU`, differing(g.rgba, rasterJulia(job), g.w * g.h, 4, 3));
    apart(`${name}, zoomed by 1.2`, differing(g.rgba, rasterJulia({ ...job, camera: { ...camera, scale: camera.scale / 1.2 } }), g.w * g.h, 4, 3));
  }

  // ── Julia: handing over between the plain and the deep shader ──
  stage.setStyle('julia');
  await at(null);
  stage.view.set({ x: 0.36, y: -0.3, zoom: 7.9, rot: 0.3 });
  stage.wake();
  await sleep(300);
  const plain = await grab(), c = signal.c!;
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
  stage.pilot.setSymbols(iso.contour);
  stage.pilot.enter(c);
  const deep = stage.pilot.deep!, near = deep.nearest()!;
  deep.apply(near[0], near[1], 1);
  deep.snap();
  const look = lookOf(palette, { hue: signature.hue, pulse: 0, glow: signal.amp, detail: signal.tex });
  for (const octaves of [40, 400, 1500]) {
    while (stage.pilot.log2Zoom < octaves) deep.apply(0, 0, 2 ** 6);
    const g = await grab(), name = `julia at 10^${(stage.pilot.log2Zoom * Math.log10(2)).toFixed(0)}`;
    same(`${name}, GPU against CPU`, differing(g.rgba, rasterView(deep, g, stage.view.state.rot ?? 0, look, 0), g.w * g.h, 4, 3));
    apart(`${name}, moved by 5 % of a view`, differing(g.rgba, rasterView(deep, g, stage.view.state.rot ?? 0, look, 0.05), g.w * g.h, 4, 3));
  }
  stage.dispose();
  return out;
}

/** The deep Julia picture from DeepView.sample, with the shader's four taps. */
function rasterView(d: DeepView, { w, h }: Shot, rot: number, look: ReturnType<typeof lookOf>, shift: number): Uint8Array {
  const out = new Uint8Array(w * h * 3), px = 2 / Math.min(w, h), cr = Math.cos(rot), sr = Math.sin(rot);
  const col = [0, 0, 0], tmp = [0, 0, 0];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const sum = [0, 0, 0];
    for (const [tx, ty] of [[-0.125, 0.375], [0.375, 0.125], [0.125, -0.375], [-0.375, -0.125]]) {
      const X = (x + 0.5 + tx - w / 2) * px, Y = (h / 2 - (y + 0.5 + ty)) * px;
      const o = d.sample(cr * X - sr * Y + shift, sr * X + cr * Y, 1300);
      shade({ n: o.n, escaped: o.escaped, interior: o.interior || o.spread * px <= 4, m2: o.m2, logdz: 1e9, de: o.de, trap: o.trap }, px, Math.min(w, h), look, col, tmp);
      for (let j = 0; j < 3; j++) sum[j] += col[j];
    }
    for (let j = 0; j < 3; j++) out[(y * w + x) * 3 + j] = (sum[j] / 4) * 255;
  }
  return out;
}
