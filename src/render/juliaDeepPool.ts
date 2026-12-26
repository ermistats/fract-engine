/**
 * The shared pool of deep-zoom workers (one per page, created lazily on the first deep frame:
 * a page that never zooms deep never starts a worker). navigator.hardwareConcurrency − 1 workers,
 * at most 8. Workers are terminated after a while without work.
 *
 *   const pool = deepPool();                 // null when Web Workers are unavailable
 *   pool.submit(owner, task, result => …);   // queued FIFO; one band per worker at a time
 *   pool.cancel(owner);                      // drop the owner's queued bands (in-flight ones still
 *                                            // report back: check the job id)
 */
import type { DeepTask } from './juliaDeepKernel.ts';

export interface DeepBandResult {
  job: number;
  y0: number;
  y1: number;
  w: number;
  buf: ArrayBuffer;
  ms: number;
}

interface Pending {
  owner: object;
  task: DeepTask;
  done: (r: DeepBandResult | null) => void;
}

interface Slot {
  worker: Worker;
  busy: Pending | null;
}

const IDLE_MS = 30_000;

class DeepPool {
  private slots: Slot[] = [];
  private queue: Pending[] = [];
  private idleTimer = 0;
  broken = false;
  readonly size: number;

  constructor() {
    const hc = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
    this.size = Math.max(1, Math.min(8, hc - 1));
  }

  private spawn(): Slot | null {
    try {
      const worker = new Worker(new URL('./juliaDeep.worker.ts', import.meta.url), { type: 'module', name: 'julia-deep' });
      const slot: Slot = { worker, busy: null };
      worker.onmessage = (e: MessageEvent<DeepBandResult>) => {
        const p = slot.busy;
        slot.busy = null;
        p?.done(e.data);
        this.pump();
      };
      worker.onerror = e => {
        console.error('[julia deep] worker failed', e.message || e);
        this.fail();
      };
      return slot;
    } catch (err) {
      console.error('[julia deep] workers unavailable', err);
      this.broken = true;
      return null;
    }
  }

  /** A worker failed: stop everything and report every pending band as lost (null). */
  private fail() {
    this.broken = true;
    const lost = [...this.queue, ...this.slots.map(s => s.busy).filter((p): p is Pending => !!p)];
    this.queue = [];
    for (const s of this.slots) s.worker.terminate();
    this.slots = [];
    for (const p of lost) p.done(null);
  }

  submit(owner: object, task: DeepTask, done: (r: DeepBandResult | null) => void): void {
    if (this.broken) { done(null); return; }
    this.queue.push({ owner, task, done });
    this.pump();
  }

  /** Drop the owner's queued (not yet started) bands. */
  cancel(owner: object): void {
    if (!this.queue.length) return;
    this.queue = this.queue.filter(p => p.owner !== owner);
  }

  /** Bands queued or running for `owner`. */
  pending(owner: object): number {
    let n = 0;
    for (const p of this.queue) if (p.owner === owner) n++;
    for (const s of this.slots) if (s.busy?.owner === owner) n++;
    return n;
  }

  private pump() {
    window.clearTimeout(this.idleTimer);
    while (this.queue.length) {
      let slot = this.slots.find(s => !s.busy);
      if (!slot && this.slots.length < this.size) {
        const s = this.spawn();
        if (!s) { this.fail(); return; }
        this.slots.push(s);
        slot = s;
      }
      if (!slot) break;
      const p = this.queue.shift()!;
      slot.busy = p;
      slot.worker.postMessage(p.task);
    }
    if (!this.queue.length && this.slots.every(s => !s.busy)) {
      this.idleTimer = window.setTimeout(() => this.shutdown(), IDLE_MS);
    }
  }

  private shutdown() {
    if (this.queue.length || this.slots.some(s => s.busy)) return;
    for (const s of this.slots) s.worker.terminate();
    this.slots = [];
  }
}

let pool: DeepPool | null = null;

/** Whether this browser can run the deep renderer at all. */
export function deepSupported(): boolean {
  return typeof Worker !== 'undefined' && typeof window !== 'undefined';
}

/** The page's worker pool (created on first use), or null when workers are unavailable. */
export function deepPool(): DeepPool | null {
  if (!deepSupported()) return null;
  if (!pool) pool = new DeepPool();
  return pool.broken ? null : pool;
}

export type { DeepPool };
