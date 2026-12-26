/**
 * Deep-zoom worker: renders bands of a float64 Julia image (see juliaDeepKernel.ts) and transfers
 * the RGBA bytes back. Stateless: one message in = one band out, so the pool can cancel a job by
 * simply not sending its remaining bands.
 *
 *   in:  DeepTask
 *   out: { job, y0, y1, w, buf: ArrayBuffer (RGBA, rows y0..y1), ms }
 */
import { renderBand, type DeepTask } from './juliaDeepKernel.ts';

interface WorkerScope {
  onmessage: ((e: MessageEvent<DeepTask>) => void) | null;
  postMessage(msg: unknown, transfer: Transferable[]): void;
}
const scope = self as unknown as WorkerScope;

scope.onmessage = e => {
  const t = e.data;
  const t0 = performance.now();
  const out = renderBand(t);
  scope.postMessage({ job: t.job, y0: t.y0, y1: t.y1, w: t.w, buf: out.buffer, ms: performance.now() - t0 }, [out.buffer]);
};
