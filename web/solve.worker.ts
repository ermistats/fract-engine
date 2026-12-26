/** Solves a track off the main thread. In: PCM. Out: the isomorphism and the dragon's slices. */
import { slicesOf } from '../src/cpu.ts';
import { isomorph } from '../src/isomorph.ts';

const ORDER = 16;
self.onmessage = (e: MessageEvent<Float32Array>) => {
  try {
    const iso = isomorph(e.data);
    self.postMessage({ iso, order: ORDER, ...slicesOf(e.data, iso.analysis.features.freq, ORDER) });
  } catch (err) {
    self.postMessage({ error: (err as Error).message });
  }
};
