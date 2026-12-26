/**
 * Deep-zoom progress: a small store written by the float64 Julia renderer (juliaDeep.ts).
 *
 *   const off = subscribeDeepProgress(() => show(getDeepProgress()));
 *
 *  - deep      some view is past float32 precision and drawn by the CPU workers
 *  - active    a deep render for a view change is computing (music refreshes never set it)
 *  - progress  0..1 of that render (the coarse pass is the first 10 %)
 *  - since     performance.now() when `active` turned true (0 when inactive)
 *  - lastMs    duration of the last finished full-resolution deep render
 *  - frames    deep frames finished so far
 *
 * Several views may report: deep / active if any is, progress = the slowest active one.
 */

export interface DeepProgress {
  deep: boolean;
  active: boolean;
  progress: number;
  since: number;
  lastMs: number;
  frames: number;
}

export const IDLE_DEEP_PROGRESS: Readonly<DeepProgress> = { deep: false, active: false, progress: 0, since: 0, lastMs: 0, frames: 0 };

const entries = new Map<object, DeepProgress>();
const listeners = new Set<() => void>();
let snapshot: DeepProgress = { ...IDLE_DEEP_PROGRESS };

function recompute() {
  let deep = false, active = false, progress = 1, since = 0, lastMs = 0, frames = 0;
  for (const e of entries.values()) {
    if (e.deep) deep = true;
    frames += e.frames;
    if (e.lastMs) lastMs = Math.max(lastMs, e.lastMs);
    if (e.active) {
      active = true;
      progress = Math.min(progress, e.progress);
      since = since ? Math.min(since, e.since) : e.since;
    }
  }
  if (!active) progress = 0;
  // whole percent steps: subscribers re-render at most ~100 times per render
  progress = Math.round(progress * 100) / 100;
  const s = snapshot;
  if (s.deep === deep && s.active === active && s.progress === progress && s.since === since && s.lastMs === lastMs && s.frames === frames) return;
  snapshot = { deep, active, progress, since, lastMs, frames };
  for (const l of listeners) l();
}

/** Report (or with null, withdraw) one view's state. Cheap: unchanged snapshots notify nobody. */
export function setDeepProgress(owner: object, state: Omit<DeepProgress, 'since'> | null): void {
  if (!state) {
    if (entries.delete(owner)) recompute();
    return;
  }
  const prev = entries.get(owner);
  const since = state.active ? (prev?.active ? prev.since : performance.now()) : 0;
  entries.set(owner, { ...state, since });
  recompute();
}

export function subscribeDeepProgress(cb: () => void): () => void {
  listeners.add(cb);
  return () => { listeners.delete(cb); };
}

export function getDeepProgress(): DeepProgress {
  return snapshot;
}
