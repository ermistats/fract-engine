//! Rhythm as symbols: the accent pattern of a bar, and the up / down contour of a track.
use super::FPS;

/// Eighth notes per bar of 4/4.
pub const SLOTS: usize = 8;
const CHUNK_BARS: usize = 4;
type Bar = [f64; SLOTS];

/// Mean of a feature curve over one slot starting at t0 seconds.
pub fn slot_mean(curve: &[f32], t0: f64, slot: f64) -> f64 {
    let a = (t0 * FPS).floor().max(0.0) as usize;
    let b = curve.len().min((a + 1).max(((t0 + slot) * FPS).floor() as usize));
    if a >= curve.len() { 0.0 } else { curve[a..b].iter().map(|&v| f64::from(v)).sum::<f64>() / (b - a) as f64 }
}

fn extent(m: &Bar) -> (f64, f64, f64) {
    let (lo, hi) = m.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
    (lo, hi, if hi > 1e-6 { (hi - lo) / hi } else { 0.0 })
}

/// The cyclic shift s with the largest Σ ref[j]·(m[(j + s) mod 8] − mean m).
fn best_shift(reference: &Bar, m: &Bar) -> usize {
    let mean = m.iter().sum::<f64>() / SLOTS as f64;
    let (mut best, mut top) = (0, f64::NEG_INFINITY);
    for s in 0..SLOTS {
        let score = (0..SLOTS).map(|j| reference[j] * (m[(j + s) % SLOTS] - mean)).sum();
        if score > top + 1e-9 {
            (best, top) = (s, score);
        }
    }
    best
}

fn fold(onset: &[f32], t0: f64, bars: usize, slot: f64) -> Bar {
    let mut out = [0.0; SLOTS];
    for k in 0..bars * SLOTS {
        out[k % SLOTS] += slot_mean(onset, t0 + k as f64 * slot, slot);
    }
    // single precision, like the curves
    out.map(|v| f64::from((v / bars as f64) as f32))
}

#[derive(Clone, Debug)]
pub struct BarPattern {
    /// One eighth note, seconds.
    pub slot: f64,
    /// Accent per slot, 0..1; None when they are too even to read.
    pub weights: Option<Bar>,
    /// (max − min) / max of the folded accents.
    pub contrast: f64,
}

/// Bpm the analyser can be trusted with, else 120.
pub fn usable_bpm(bpm: f64) -> f64 {
    if (40.0..=260.0).contains(&bpm) { bpm } else { 120.0 }
}

/// Fold the onsets onto one bar. Each chunk of four bars picks the grid offset with the most contrast and
/// is rotated onto the running sum, so drift and the unknown downbeat do not smear the pattern.
pub fn bar_pattern(onset: &[f32], bpm: f64) -> BarPattern {
    let slot = 30.0 / usable_bpm(bpm);
    let duration = onset.len() as f64 / FPS;
    let chunk = (CHUNK_BARS * SLOTS) as f64 * slot;
    let (mut raw, mut reference, mut chunks) = ([0.0; SLOTS], [0.0; SLOTS], 0);
    let mut t0 = 0.0;
    while t0 + chunk <= duration + 1e-6 {
        let best = (0..4)
            .map(|q| fold(onset, t0 + f64::from(q) * slot / 4.0, CHUNK_BARS, slot))
            .filter(|m| extent(m).1 >= 0.02)
            .fold(None, |best: Option<Bar>, m| if best.is_none_or(|b| extent(&m).2 > extent(&b).2) { Some(m) } else { best });
        t0 += chunk;
        let Some(best) = best else { continue }; // a silent stretch
        let s = if chunks == 0 { 0 } else { best_shift(&reference, &best) };
        let mean = best.iter().sum::<f64>() / SLOTS as f64;
        for j in 0..SLOTS {
            let v = best[(j + s) % SLOTS];
            raw[j] += v;
            reference[j] += v - mean;
        }
        chunks += 1;
    }
    // too short for a chunk: fold whatever there is
    if chunks == 0 && duration > 4.0 * slot {
        raw = fold(onset, 0.0, ((duration / (SLOTS as f64 * slot)) as usize).max(1), slot);
        chunks = 1;
    }
    let (lo, hi, c) = extent(&raw);
    let contrast = if chunks > 0 { c } else { 0.0 };
    BarPattern { slot, weights: (contrast >= 0.2).then(|| raw.map(|v| (v - lo) / (hi - lo))), contrast }
}

/// The bar as bits, 1 above its mean, rotated to the largest reading because the downbeat is unknown.
pub fn bar_word(p: &BarPattern) -> Vec<u8> {
    let Some(w) = p.weights else { return vec![1, 0, 1, 0, 1, 0, 1, 0] };
    let mean = w.iter().sum::<f64>() / SLOTS as f64;
    let bits = w.map(|v| u8::from(v > mean));
    (0..SLOTS)
        .map(|s| {
            let mut r = bits;
            r.rotate_left(s);
            r
        })
        .max()
        .unwrap_or(bits)
        .to_vec()
}

/// One bit per eighth note: 1 when the slot is brighter than the one before it.
pub fn contour_word(freq: &[f32], slot: f64) -> Vec<u8> {
    let n = (freq.len() as f64 / FPS / slot).floor() as usize;
    let mean: Vec<f64> = (0..n).map(|k| slot_mean(freq, k as f64 * slot, slot)).collect();
    mean.windows(2).map(|w| u8::from(w[1] > w[0])).collect()
}
