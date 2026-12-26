//! Loudness, brightness and spread per frame, tempo, energy, and the fractal dimension of the loudness.
use super::fft::Spectrum;
use super::{FPS, FRAME, HOP, SAMPLE_RATE};
use crate::complex::TAU;
use crate::parallel;

/// Per-frame features, each normalised to 0..1 between robust percentiles of the track.
#[derive(Clone, Debug, Default)]
pub struct Features {
    pub amp: Vec<f32>,
    pub freq: Vec<f32>,
    pub texture: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub duration: f64,
    pub bpm: f64,
    pub energy: f64,
    /// Hz: loudness-weighted mean spectral centroid.
    pub brightness: f64,
    /// Higuchi dimension of the loudness curve.
    pub complexity: f64,
    pub mean_amp: f64,
    pub mean_freq: f64,
    pub mean_tex: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub features: Features,
    pub stats: Stats,
}

/// Frames quieter than this (dBFS), or this far below the track's loud reference, are silence.
const SILENCE_DB: f64 = -60.0;
const GATE_BELOW_REF_DB: f64 = 40.0;

/// Raw measures of one frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub rms: f64,
    pub centroid: f64,
    pub bandwidth: f64,
    /// Log-compressed spectral flux against the previous frame.
    pub flux: f64,
}

pub struct Meter {
    spectrum: Spectrum,
}
impl Default for Meter {
    fn default() -> Self {
        let window = (0..FRAME).map(|i| 0.5 * (1.0 - (TAU * i as f64 / (FRAME - 1) as f64).cos())).collect();
        Meter { spectrum: Spectrum::new(window) }
    }
}
impl Meter {
    /// The frame at `start`; `before` is the previous frame's log spectrum and becomes this one's.
    pub fn measure(&self, pcm: &[f32], start: usize, before: &mut Vec<f64>, mag: &mut Vec<f64>) -> Frame {
        self.spectrum.magnitudes(pcm, start as isize, mag);
        before.resize(mag.len(), 0.0);
        let energy: f64 = pcm[start.min(pcm.len())..(start + FRAME).min(pcm.len())].iter().map(|&s| f64::from(s).powi(2)).sum();
        let bin = SAMPLE_RATE / FRAME as f64;
        // below 40 Hz is rumble, not timbre
        let k0 = (40.0 / bin).round().max(1.0) as usize;
        let (mut total, mut weighted, mut flux) = (0.0, 0.0, 0.0);
        for (k, (m, last)) in mag.iter().zip(before.iter_mut()).enumerate() {
            if k >= k0 {
                total += m;
                weighted += k as f64 * bin * m;
            }
            // log-compressed: onsets in quiet passages count too
            let l = m.ln_1p();
            flux += (l - *last).max(0.0);
            *last = l;
        }
        let mut f = Frame { rms: (energy / FRAME as f64).sqrt(), flux, ..Frame::default() };
        if total > 0.0 {
            f.centroid = weighted / total;
            f.bandwidth = mag.iter().enumerate().skip(k0).map(|(k, m)| (k as f64 * bin - f.centroid).abs() * m).sum::<f64>() / total;
        }
        f
    }
}

pub fn frames(pcm: &[f32]) -> Vec<Frame> {
    let n = pcm.len().saturating_sub(FRAME) / HOP + 1;
    const RUN: usize = 256;
    let meter = Meter::default();
    parallel::map(n.div_ceil(RUN), |r| {
        let (mut before, mut mag) = (Vec::new(), Vec::new());
        // a run starts one frame early, for the flux of its first
        if r > 0 {
            meter.measure(pcm, (r * RUN - 1) * HOP, &mut before, &mut mag);
        }
        (r * RUN..n.min((r + 1) * RUN)).map(|f| meter.measure(pcm, f * HOP, &mut before, &mut mag)).collect::<Vec<_>>()
    })
    .concat()
}

fn smooth(x: &[f64], sigma: f64) -> Vec<f64> {
    let radius = (3.0 * sigma).ceil() as isize;
    let kernel: Vec<f64> = (-radius..=radius).map(|x| (-((x * x) as f64) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f64 = kernel.iter().sum();
    let last = x.len() as isize - 1;
    (0..=last).map(|i| kernel.iter().zip(-radius..).map(|(k, d)| x[(i + d).clamp(0, last) as usize] * k / sum).sum()).collect()
}

/// log L(k) against log 1/k, and the regression through it.
#[derive(Clone, Debug)]
pub struct Higuchi {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Slope, clamped to 1..2.
    pub dim: f64,
    pub intercept: f64,
    pub r2: f64,
}

/// Length of the curve read at stride k. A fractal curve has L(k) ~ k⁻ᴰ.
pub fn higuchi<T: Copy + Into<f64>>(signal: &[T]) -> Higuchi {
    const K: usize = 20;
    let n = signal.len();
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for k in 1..=K {
        let mut sum = 0.0;
        for m in 1..=k {
            let steps = n.saturating_sub(m) / k;
            if steps == 0 {
                continue;
            }
            let at = |i: usize| signal[m - 1 + i * k].into();
            let l: f64 = (1..=steps).map(|i| (at(i) - at(i - 1)).abs()).sum();
            sum += l * (n - 1) as f64 / (steps * k) as f64 / k as f64;
        }
        if sum > 0.0 {
            x.push((1.0 / k as f64).ln());
            y.push((sum / k as f64).ln());
        }
    }
    if x.len() < 2 {
        return Higuchi { x, y, dim: 1.5, intercept: 0.0, r2: 0.0 };
    }
    let l = line(&x, &y);
    Higuchi { x, y, dim: l.slope.clamp(1.0, 2.0), intercept: l.intercept, r2: l.r2 }
}

pub(crate) struct Line {
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
}
pub(crate) fn line(x: &[f64], y: &[f64]) -> Line {
    let n = x.len() as f64;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let (sx, sy) = (x.iter().sum::<f64>(), y.iter().sum::<f64>());
    let (a, d, e) = (n * dot(x, y) - sx * sy, n * dot(x, x) - sx * sx, n * dot(y, y) - sy * sy);
    Line { slope: a / d, intercept: (sy - a / d * sx) / n, r2: if e > 0.0 { a * a / (d * e) } else { 1.0 } }
}

/// q-quantile of the gated values, of all when none are.
fn percentile(x: &[f64], q: f64, gate: Option<&[bool]>) -> f64 {
    let mut v: Vec<f64> = x.iter().enumerate().filter(|(i, _)| gate.is_none_or(|g| g[*i])).map(|(_, v)| *v).collect();
    if v.is_empty() {
        v = x.to_vec();
    }
    if v.is_empty() {
        return 0.0;
    }
    let k = ((q * (v.len() - 1) as f64) as usize).min(v.len() - 1);
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

/// v into 0..1 between two bounds.
pub fn between(v: f64, [a, b]: [f64; 2]) -> f64 {
    if b - a > 1e-9 { ((v - a) / (b - a)).clamp(0.0, 1.0) } else { 0.5 }
}

/// How raw measures were mapped to features: the silence threshold (dBFS) and the bounds of loudness (dB),
/// brightness and spread (log₂ Hz). Live sound maps new frames with the same numbers.
#[derive(Clone, Copy, Debug)]
pub struct Norm {
    pub threshold: f64,
    pub amp: [f64; 2],
    pub freq: [f64; 2],
    pub tex: [f64; 2],
}

/// Silent frames keep the last sounding value, so silence does not jerk the timbre curves.
fn hold(x: &mut [f64], gate: &[bool]) {
    let Some(first) = gate.iter().position(|g| *g) else { return };
    let mut last = x[first];
    for (v, g) in x.iter_mut().zip(gate) {
        if *g { last = *v } else { *v = last }
    }
}

/// Mean of the last `win` values, itself included.
fn running_mean(x: &[f64], win: usize) -> Vec<f64> {
    let mut acc = 0.0;
    (0..x.len())
        .map(|i| {
            acc += x[i];
            if i >= win {
                acc -= x[i - win];
            }
            acc / (i + 1).min(win) as f64
        })
        .collect()
}

/// Tempo from the autocorrelation r of the onsets. A lag scores the mean of r at its first four
/// multiples: a wrong lag can match one gap of a pattern, only the beat keeps matching. A log-normal
/// prior around 115 BPM settles octaves.
fn tempo(onset: &[f64]) -> f64 {
    let n = onset.len();
    if n < 200 {
        return 0.0;
    }
    const BEATS: usize = 4;
    const STEP: f64 = 0.25;
    let (min, max) = ((60.0 * FPS / 190.0).floor() as usize, (60.0 * FPS / 65.0).ceil() as usize);
    let len = (n - 1).min(BEATS * (max + 1) + 2);
    let r = parallel::map(len, |lag| {
        if lag + 1 < min { 0.0 } else { onset.iter().zip(&onset[lag..]).map(|(a, b)| a * b).sum::<f64>() / (n - lag) as f64 }
    });
    let at = |x: f64| {
        let i = x.floor() as usize;
        let k = x - i as f64;
        (i + 1 < len).then(|| r[i] * (1.0 - k) + r[i + 1] * k)
    };
    let score = |lag: f64| {
        let v: Vec<f64> = (1..=BEATS).filter_map(|m| at(m as f64 * lag)).collect();
        if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
    };
    let (mut best, mut top) = (min as f64, f64::NEG_INFINITY);
    // quarter-frame steps: a rounded lag would drift off the beat by its fourth multiple
    for i in 0..=((max - min) as f64 / STEP) as usize {
        let lag = min as f64 + i as f64 * STEP;
        let v = score(lag) * (-0.5 * ((60.0 * FPS / lag / 115.0).log2() / 0.9).powi(2)).exp();
        if v > top {
            (top, best) = (v, lag);
        }
    }
    let (a, b, c) = (score(best - STEP), score(best), score(best + STEP));
    let d = a - 2.0 * b + c;
    let offset = if d < 0.0 { (0.5 * (a - c) / d).clamp(-0.5, 0.5) } else { 0.0 };
    (60.0 * FPS / (best + offset * STEP)).round()
}

/// Peaks of the onset curve above a local threshold, per second, at least 100 ms apart.
fn onset_rate(onset: &[f64], gate: &[bool], duration: f64) -> f64 {
    let n = onset.len();
    let p95 = percentile(onset, 0.95, Some(gate));
    if n < 10 || duration <= 0.0 || p95 <= 0.0 {
        return 0.0;
    }
    let gap = (0.1 * FPS).round() as isize;
    let local = running_mean(onset, 22);
    let (mut count, mut last) = (0, -gap);
    for i in 0..n {
        let v = onset[i];
        let peak = v >= if i > 0 { onset[i - 1] } else { 0.0 } && v >= onset.get(i + 1).copied().unwrap_or(0.0);
        if gate[i] && peak && v > local[i] * 1.5 + 0.3 * p95 && i as isize - last >= gap {
            count += 1;
            last = i as isize;
        }
    }
    f64::from(count) / duration
}

pub fn analyze(pcm: &[f32]) -> Analysis {
    analyze_frames(&frames(pcm), pcm.len() as f64 / SAMPLE_RATE).0
}

pub fn analyze_frames(raw: &[Frame], duration: f64) -> (Analysis, Norm) {
    let n = raw.len();
    let db: Vec<f64> = raw.iter().map(|f| 20.0 * (f.rms + 1e-9).log10()).collect();
    let thr = SILENCE_DB.max(percentile(&db, 0.95, None) - GATE_BELOW_REF_DB);
    let mut gate: Vec<bool> = db.iter().map(|v| *v > thr).collect();
    let gated = gate.iter().filter(|g| **g).count();
    if gated < n.min(8) {
        gate.fill(true);
    }

    let floor: Vec<f64> = db.iter().map(|v| v.max(thr - 6.0)).collect();
    let normalize = |x: Vec<f64>, hi: f64| {
        let b = [percentile(&x, 0.05, Some(&gate)), percentile(&x, hi, Some(&gate))];
        (x.into_iter().map(|v| between(v, b)).collect::<Vec<f64>>(), b)
    };
    let (mut amp, amp_bounds) = normalize(smooth(&floor, 2.0), 0.97);
    let timbre = |f: fn(&Frame) -> f64| {
        let mut v: Vec<f64> = raw.iter().map(|x| f(x).max(40.0).log2()).collect();
        hold(&mut v, &gate);
        normalize(smooth(&v, 2.0), 0.95)
    };
    let ((freq, freq_bounds), (texture, tex_bounds)) = (timbre(|f| f.centroid), timbre(|f| f.bandwidth));
    for (a, g) in amp.iter_mut().zip(&gate) {
        if !g {
            *a = a.min(0.02);
        }
    }

    let sounding = || raw.iter().zip(&gate).filter(|(_, g)| **g).map(|(f, _)| f);
    let count = gated.max(1) as f64;
    let loudness = 10.0 * (sounding().map(|f| f.rms * f.rms).sum::<f64>() / count + 1e-12).log10();
    let weight: f64 = sounding().map(|f| f.rms).sum();
    let centroid: f64 = sounding().map(|f| f.rms * f.centroid).sum();
    let flux: Vec<f64> = raw.iter().map(|f| f.flux).collect();
    // flux above its own recent mean
    let onset: Vec<f64> = flux.iter().zip(running_mean(&flux, 16)).map(|(f, m)| (f - m).max(0.0)).collect();
    let bpm = tempo(&onset);

    // loudness alone saturates on mastered music: how busy it is carries most of the difference
    let unit = |x: f64| x.clamp(0.0, 1.0);
    let range = percentile(&db, 0.95, Some(&gate)) - percentile(&db, 0.1, Some(&gate));
    let e = 0.25 * unit((loudness + 24.0) / 16.0)
        + 0.35 * unit((sounding().map(|f| f.flux).sum::<f64>() / count - 40.0) / 160.0)
        + 0.1 * unit((onset_rate(&onset, &gate, duration) - 1.0) / 4.0)
        + 0.2 * unit((bpm - 60.0) / 100.0)
        + 0.1 * unit((20.0 - range) / 14.0);

    let mean = |v: &[f64]| v.iter().sum::<f64>() / n.max(1) as f64;
    let stats = Stats {
        duration,
        bpm,
        energy: unit(0.5 + 1.3 * (e - 0.5)),
        brightness: if weight > 0.0 { centroid / weight } else { 0.0 },
        complexity: higuchi(&amp).dim,
        mean_amp: mean(&amp),
        mean_freq: mean(&freq),
        mean_tex: mean(&texture),
    };
    let f32s = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect();
    let norm = Norm { threshold: thr, amp: amp_bounds, freq: freq_bounds, tex: tex_bounds };
    (Analysis { features: Features { amp: f32s(amp), freq: f32s(freq), texture: f32s(texture) }, stats }, norm)
}

impl Analysis {
    /// Dimension of the loudness curve; curves too short for a regression read as 1.5.
    pub fn complexity(&self) -> f64 {
        let d = self.stats.complexity;
        if d > 1.001 && d < 1.999 {
            d
        } else if self.features.amp.len() < 80 {
            1.5
        } else {
            higuchi(&self.features.amp).dim
        }
    }
    /// Onset strength per frame, 0..1: loudness jumps over 70 ms, scaled by their 96th percentile.
    pub fn onsets(&self) -> Vec<f32> {
        let (raw, top) = self.jumps();
        raw.into_iter().map(|x| (f64::from(x) / top).min(1.0) as f32).collect()
    }
    /// The loudness jumps, and what counts as a strong one.
    pub(crate) fn jumps(&self) -> (Vec<f32>, f64) {
        const LAG: usize = 3;
        let a = &self.features.amp;
        let raw: Vec<f32> = (0..a.len()).map(|i| if i < LAG { 0.0 } else { (f64::from(a[i]) - f64::from(a[i - LAG])).max(0.0) as f32 }).collect();
        let mut sorted = raw.clone();
        sorted.sort_unstable_by(f32::total_cmp);
        let top = sorted.get((a.len() as f64 * 0.96) as usize).copied().filter(|x| *x > 0.0).map_or(1e-3, |x| f64::from(x).max(1e-3));
        (raw, top)
    }
}
