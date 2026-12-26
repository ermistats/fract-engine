/** Per-frame audio features, each normalised to [0, 1]. One frame = HOP samples at ANALYSIS_SR. */
export interface AudioFeatures {
  /** Loudness: RMS in dB between the track's gated 5th and 97th percentiles. */
  amp: Float32Array;
  /** Brightness: log2 spectral centroid between the gated 5th and 95th percentiles. */
  freq: Float32Array;
  /** Spread: log2 spectral bandwidth between the gated 5th and 95th percentiles. */
  texture: Float32Array;
  /** Higuchi fractal dimension of the loudness curve, 1..2. */
  fd: number;
}

/** Whole-track scalars. */
export interface SongStats {
  /** Seconds. */
  duration: number;
  bpm: number;
  /** 0..1: loudness, spectral activity, onset density, tempo and density of dynamics. */
  energy: number;
  /** Hz: loudness-weighted mean of the magnitude-weighted spectral centroid. */
  brightness: number;
  /** Same number as features.fd. */
  complexity: number;
  meanAmp: number;
  meanFreq: number;
  meanTex: number;
}

export interface Analysis {
  version: number;
  features: AudioFeatures;
  stats: SongStats;
}

/** Keys of the WebGL2 / Canvas2D renderers (src/render/registry.ts). */
export type FractalType = 'julia' | 'loop' | 'address' | 'dragon' | 'tree' | 'walk' | 'flame' | 'newton' | 'lyapunov' | 'qjulia';
