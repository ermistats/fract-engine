/** Pictures in a terminal: two pixels per character cell (▀, upper half = foreground). */
const truecolor = /truecolor|24bit/i.test(process.env.COLORTERM ?? '') || /iTerm|WezTerm|ghostty|vscode/i.test(process.env.TERM_PROGRAM ?? '');

/** Nearest colour of the xterm 6×6×6 cube or grey ramp, for terminals without 24-bit colour. */
function c256(r: number, g: number, b: number): number {
  const q = (v: number) => (v < 48 ? 0 : v < 115 ? 1 : Math.min(5, Math.floor((v - 35) / 40)));
  const L = [0, 95, 135, 175, 215, 255];
  const R = q(r), G = q(g), B = q(b);
  const grey = Math.max(0, Math.min(23, Math.round(((r + g + b) / 3 - 8) / 10)));
  const d = (x: number, y: number, z: number) => (x - r) ** 2 + (y - g) ** 2 + (z - b) ** 2;
  return d(8 + 10 * grey, 8 + 10 * grey, 8 + 10 * grey) < d(L[R], L[G], L[B]) ? 232 + grey : 16 + 36 * R + 6 * G + B;
}

export function blocks(rgb: Uint8Array, width: number, height: number, full = truecolor): string {
  const lines: string[] = [];
  for (let y = 0; y + 1 < height; y += 2) {
    let s = '', last = '';
    for (let x = 0; x < width; x++) {
      const a = (y * width + x) * 3, b = a + width * 3;
      const sgr = full
        ? `38;2;${rgb[a]};${rgb[a + 1]};${rgb[a + 2]};48;2;${rgb[b]};${rgb[b + 1]};${rgb[b + 2]}`
        : `38;5;${c256(rgb[a], rgb[a + 1], rgb[a + 2])};48;5;${c256(rgb[b], rgb[b + 1], rgb[b + 2])}`;
      if (sgr !== last) { s += `\x1b[${sgr}m`; last = sgr; }
      s += '▀';
    }
    lines.push(`${s}\x1b[0m`);
  }
  return lines.join('\n');
}

export const meter = (v: number, w = 12): string => {
  const n = Math.round(Math.max(0, Math.min(1, v)) * w);
  return '█'.repeat(n) + '░'.repeat(w - n);
};
