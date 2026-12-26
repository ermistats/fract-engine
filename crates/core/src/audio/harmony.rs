//! The interval a piece of music dwells on, as a just ratio: spectra → peaks → up to four voices a frame
//! by a harmonic sieve → every pair's interval, folded into an octave → the strongest mode → the simplest
//! ratio within ±18 cents. Without the sieve a single note already reads as 3:2 and 4:3, the ratios
//! between its own overtones.
use super::SAMPLE_RATE;
use super::fft::Spectrum;
use super::progression::{CLASSES, Segment, Votes, decode, vote};
use crate::complex::TAU;
use crate::parallel;
use crate::rotation::{Rational, interval_ratio};

const FRAME: usize = 8192;
const HOP: usize = 4096;
const VOICES: usize = 4;
const HARMONICS: usize = 8;
/// Partials count less than this in the salience sum, each against the one below.
const DECAY: f64 = 0.84;
const MATCH_CENTS: f64 = 35.0;
const LOW: f64 = 55.0;
const HIGH: f64 = 1760.0;
pub const TOLERANCE_CENTS: f64 = 18.0;
/// Length of a voting window, seconds.
const WINDOW: f64 = 2.0;

#[derive(Clone, Copy, Debug)]
struct Peak {
    f: f64,
    a: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Voice {
    pub hz: f64,
    pub salience: f64,
}

#[derive(Clone, Debug)]
pub struct Interval {
    pub ratio: Rational,
    pub cents: f64,
    /// Error of the ratio against it, cents.
    pub error: f64,
    /// Share of all interval weight within ±40 cents.
    pub strength: f64,
}

#[derive(Clone, Debug)]
pub struct Harmony {
    /// None for unpitched or single-voice sound.
    pub interval: Option<Interval>,
    pub progression: Vec<Segment>,
    pub votes: Vec<Votes>,
    /// Seconds per entry of `votes`.
    pub window: f64,
    /// Over 0..1200 cents, summing to 1.
    pub histogram: Vec<f64>,
}

fn cents(ratio: f64) -> f64 {
    1200.0 * ratio.log2()
}

/// Peaks with frequency and amplitude refined by a parabola through the log magnitude.
fn peaks(mag: &[f64]) -> Vec<Peak> {
    let bin = SAMPLE_RATE / FRAME as f64;
    let lo = ((LOW / bin).floor() as usize).max(2);
    let hi = (mag.len() - 2).min((HIGH * 3.0 / bin).ceil() as usize);
    let max = mag[lo..=hi].iter().copied().fold(0.0, f64::max);
    if max < 1e-4 {
        return Vec::new();
    }
    let mut out: Vec<Peak> = (lo..=hi)
        .filter(|&k| mag[k] >= max * 0.01 && mag[k] > mag[k - 1] && mag[k] >= mag[k + 1])
        .map(|k| {
            let (a, b, c) = ((mag[k - 1] + 1e-12).ln(), mag[k].ln(), (mag[k + 1] + 1e-12).ln());
            let d = a - 2.0 * b + c;
            let x = if d < 0.0 { (0.5 * (a - c) / d).clamp(-0.5, 0.5) } else { 0.0 };
            Peak { f: (k as f64 + x) * bin, a: (b - 0.25 * (a - c) * x).exp() }
        })
        .collect();
    out.sort_by(|p, q| q.a.total_cmp(&p.a));
    out.truncate(48);
    out
}

/// Greedy sieve: take the most salient fundamental, delete its harmonics, repeat.
fn sieve(mut left: Vec<Peak>) -> Vec<Voice> {
    let mut out: Vec<Voice> = Vec::new();
    for _ in 0..VOICES {
        let mut best = Voice { hz: 0.0, salience: 0.0 };
        for p in left.iter().filter(|p| (LOW..=HIGH).contains(&p.f)) {
            let salience = (1..=HARMONICS)
                .map(|h| {
                    let f = h as f64 * p.f;
                    left.iter().filter(|o| cents(o.f / f).abs() < MATCH_CENTS).map(|o| o.a).fold(0.0, f64::max) * DECAY.powi(h as i32 - 1)
                })
                .sum();
            if salience > best.salience {
                best = Voice { hz: p.f, salience };
            }
        }
        if best.salience == 0.0 || out.first().is_some_and(|v| best.salience < 0.12 * v.salience) {
            break;
        }
        left.retain(|o| cents(o.f / ((o.f / best.hz).round().max(1.0) * best.hz)).abs() >= MATCH_CENTS);
        out.push(best);
    }
    out
}

/// Voices of single frames of 8192 samples.
pub struct Probe {
    spectrum: Spectrum,
}
impl Default for Probe {
    fn default() -> Self {
        Probe { spectrum: Spectrum::new((0..FRAME).map(|i| 0.5 - 0.5 * (TAU * i as f64 / FRAME as f64).cos()).collect()) }
    }
}
impl Probe {
    /// The frame starting at a sample, which may lie before the signal. `mag` gets its spectrum.
    pub fn at(&self, pcm: &[f32], start: isize, mag: &mut Vec<f64>) -> Vec<Voice> {
        self.spectrum.magnitudes(pcm, start, mag);
        for m in mag.iter_mut() {
            *m *= 4.0 / FRAME as f64;
        }
        sieve(peaks(mag))
    }
    /// The frame centred on time t.
    pub fn around(&self, pcm: &[f32], t: f64, mag: &mut Vec<f64>) -> Vec<Voice> {
        self.at(pcm, (t * SAMPLE_RATE).round() as isize - FRAME as isize / 2, mag)
    }
}

/// Strongest mode of a circular histogram; near-unisons and near-octaves carry no interval.
fn mode(hist: &[f64]) -> Option<Interval> {
    let total: f64 = hist.iter().sum();
    let around = |i: usize, w: i32| (-w..=w).map(move |k| (f64::from(k), hist[(i as i32 + k).rem_euclid(1200) as usize]));
    let smooth = |i: usize| around(i, 30).map(|(k, h)| h * (-k * k / 200.0).exp()).sum::<f64>();
    let (mut best, mut top) = (60, smooth(60));
    for i in 61..=1140 {
        let v = smooth(i);
        if v > top {
            (best, top) = (i, v);
        }
    }
    if !(total > 0.0 && top > 0.0) {
        return None;
    }
    // centre of mass around the mode: finer than a cent
    let (w, m) = around(best, 40).fold((0.0, 0.0), |(w, m), (k, h)| (w + h, m + h * k));
    let c = best as f64 + if w > 0.0 { m / w } else { 0.0 };
    let ratio = interval_ratio(c, TOLERANCE_CENTS);
    Some(Interval { error: cents(ratio.p as f64 / ratio.q as f64) - c, ratio, cents: c, strength: w / total })
}

pub fn analyze(pcm: &[f32]) -> Harmony {
    let probe = Probe::default();
    let frames = if pcm.len() < FRAME { 0 } else { (pcm.len() - FRAME) / HOP + 1 };
    let per = ((WINDOW * SAMPLE_RATE / HOP as f64).round() as usize).max(1);
    let windows = parallel::map(frames.div_ceil(per), |w| {
        let (mut votes, mut hist, mut mag) = ([0.0; CLASSES], vec![0.0; 1200], Vec::new());
        for f in w * per..frames.min((w + 1) * per) {
            let v = probe.at(pcm, (f * HOP) as isize, &mut mag);
            for i in 0..v.len() {
                for j in i + 1..v.len() {
                    let x = cents(v[i].hz.max(v[j].hz) / v[i].hz.min(v[j].hz)) % 1200.0;
                    let weight = (v[i].salience * v[j].salience).sqrt();
                    vote(&mut votes, x, weight);
                    hist[x.round() as usize % 1200] += weight;
                }
            }
        }
        (votes, hist)
    });
    let mut histogram = vec![0.0; 1200];
    for (_, h) in &windows {
        for (a, b) in histogram.iter_mut().zip(h) {
            *a += b;
        }
    }
    let interval = mode(&histogram);
    let sum: f64 = histogram.iter().sum();
    if sum > 0.0 {
        for v in &mut histogram {
            *v /= sum;
        }
    }
    let votes: Vec<Votes> = windows.into_iter().map(|w| w.0).collect();
    let window = (per * HOP) as f64 / SAMPLE_RATE;
    Harmony { interval, progression: decode(&votes, window), votes, window, histogram }
}
