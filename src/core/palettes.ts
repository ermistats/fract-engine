/**
 * Palettes: a background, an ink and a 4-stop ramp. The same four stops feed the GLSL ramp(), the
 * CPU kernels and the 2D renderers, so every renderer agrees on a colour.
 */

/** sRGB, 0..1. */
export type Vec3 = readonly [number, number, number];

interface PaletteDef {
  id: string;
  name: string;
  bg: Vec3;
  /** Line colour on that background. */
  ink: Vec3;
  /** From near the background to the brightest mark. */
  stops: readonly [Vec3, Vec3, Vec3, Vec3];
  /** Light background, dark marks. */
  light?: boolean;
}

export interface Palette extends PaletteDef {
  light: boolean;
  /** Ramp colour at t; t ping-pongs outside 0..1, so slow drift never jumps. */
  rgb(t: number): [number, number, number];
  css(t: number, alpha?: number): string;
  bgCss: string;
  inkCss: string;
}

const hex = (h: string): Vec3 => {
  const n = parseInt(h.replace('#', ''), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};

const DEFS: PaletteDef[] = [
  {
    id: 'ink', name: 'Ink',
    bg: hex('#0b0b0c'), ink: hex('#e8e6df'),
    stops: [hex('#1d1d20'), hex('#55555c'), hex('#b4b4b9'), hex('#f4f2ec')],
  },
  {
    id: 'paper', name: 'Paper', light: true,
    bg: hex('#eeece5'), ink: hex('#141416'),
    stops: [hex('#cfccc2'), hex('#8a877e'), hex('#3c3b38'), hex('#0e0e10')],
  },
  {
    id: 'vermilion', name: 'Vermilion',
    bg: hex('#0c0b0b'), ink: hex('#f2e9df'),
    stops: [hex('#2a1411'), hex('#8c2a1b'), hex('#e8553b'), hex('#f6e3d3')],
  },
  {
    id: 'cobalt', name: 'Cobalt',
    bg: hex('#0a0b0e'), ink: hex('#e4e9f7'),
    stops: [hex('#121a33'), hex('#23409a'), hex('#5d86ff'), hex('#e6ecff')],
  },
  {
    id: 'tide', name: 'Tide',
    bg: hex('#0a0c0c'), ink: hex('#e7efe9'),
    stops: [hex('#0f2a2b'), hex('#16736f'), hex('#4fc1b4'), hex('#f2c35a')],
  },
  {
    id: 'moss', name: 'Moss',
    bg: hex('#0b0c0b'), ink: hex('#e8eee3'),
    stops: [hex('#14231a'), hex('#2f6644'), hex('#7cc492'), hex('#edf3e6')],
  },
  {
    id: 'riso', name: 'Riso',
    bg: hex('#0b0b0e'), ink: hex('#f3ede6'),
    stops: [hex('#171b3a'), hex('#3354c4'), hex('#ff6b5c'), hex('#f7ece2')],
  },
];

const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);

/** Ping-pong t into 0..1 (… 0→1→0→1 …), so continuous drift never jumps. */
export function pingPong(t: number): number {
  let u = t % 2;
  if (u < 0) u += 2;
  return u > 1 ? 2 - u : u;
}

function rampAt(stops: PaletteDef['stops'], t: number): [number, number, number] {
  const u = pingPong(t) * 3;
  const i = Math.min(2, Math.floor(u));
  let k = u - i;
  k = k * k * (3 - 2 * k); // smoothstep: no visible kinks at the stops
  const a = stops[i], b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
}

function toCss([r, g, b]: readonly [number, number, number], alpha = 1): string {
  const R = Math.round(clamp01(r) * 255), G = Math.round(clamp01(g) * 255), B = Math.round(clamp01(b) * 255);
  return alpha >= 1 ? `rgb(${R} ${G} ${B})` : `rgb(${R} ${G} ${B} / ${+Math.max(0, alpha).toFixed(3)})`;
}

export const PALETTES: readonly Palette[] = DEFS.map(def => {
  const rgb = (t: number) => rampAt(def.stops, t);
  return { ...def, light: !!def.light, rgb, css: (t, alpha = 1) => toCss(rgb(t), alpha), bgCss: toCss(def.bg), inkCss: toCss(def.ink) };
});

const byId = new Map(PALETTES.map(p => [p.id, p]));
export const isPaletteId = (id: string): boolean => byId.has(id);
export const getPalette = (id: string): Palette => byId.get(id) ?? PALETTES[0];

/** FNV-1a 32-bit. Stable across sessions and browsers. */
export function hashString(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}
