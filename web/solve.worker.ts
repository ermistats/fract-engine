/** Solves a track off the main thread. In: mono samples. Out: a SolvedTrack. */
self.onmessage = async (e: MessageEvent<Float32Array>) => {
  try {
    // imported here: a message that came before the engine had loaded would be lost
    const { solve } = await import('./engine.ts');
    self.postMessage(solve(e.data, 16));
  } catch (err) {
    self.postMessage({ error: (err as Error).message });
  }
};
