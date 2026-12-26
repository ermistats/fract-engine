/** Renders bands of a Julia job. The reference orbit is rebuilt per worker: it costs milliseconds. */
import { parentPort, workerData } from 'node:worker_threads';
import { rasterJulia, type JuliaJob } from '../src/cpu.ts';
import { DeepJulia } from '../src/dynamics/perturb.ts';

const job = workerData as JuliaJob;
const engine = new DeepJulia(job.c, job.center, job.maxIter);
parentPort!.on('message', ([y0, y1]: [number, number]) => {
  const rows = rasterJulia(job, y0, y1, engine);
  parentPort!.postMessage({ y0, rows }, [rows.buffer as ArrayBuffer]);
});
