/** One big Julia picture on all cores but one. */
import { availableParallelism } from 'node:os';
import { Worker } from 'node:worker_threads';
import type { JuliaJob } from '../src/cpu.ts';

const BAND = 16;

export function renderParallel(job: JuliaJob, onProgress?: (fraction: number) => void): Promise<Uint8Array> {
  const out = new Uint8Array(job.width * job.height * 3);
  const workers = Math.max(1, Math.min(availableParallelism() - 1, Math.ceil(job.height / BAND)));
  let next = 0, done = 0;
  return new Promise((resolve, reject) => {
    const pool: Worker[] = [];
    const stop = () => { for (const w of pool) void w.terminate(); };
    for (let i = 0; i < workers; i++) {
      const w = new Worker(new URL('./worker.ts', import.meta.url), { workerData: job });
      const feed = () => {
        if (next >= job.height) return;
        w.postMessage([next, Math.min(job.height, next + BAND)]);
        next += BAND;
      };
      w.on('message', ({ y0, rows }: { y0: number; rows: Uint8Array }) => {
        out.set(rows, y0 * job.width * 3);
        done += rows.length / 3 / job.width;
        onProgress?.(done / job.height);
        if (done >= job.height) { stop(); resolve(out); } else feed();
      });
      w.on('error', e => { stop(); reject(e); });
      pool.push(w);
      feed();
    }
  });
}
