//! Deterministic test signals, so every claim can be checked without anyone's music.
use super::SAMPLE_RATE;
use crate::complex::TAU;

/// xorshift32 in [0, 1).
pub struct Rng(u32);
impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng(if seed == 0 { 1 } else { seed })
    }
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        f64::from(self.0) / 4_294_967_296.0
    }
}

fn add(out: &mut f32, x: f64) {
    *out = (f64::from(*out) + x) as f32;
}

struct Note {
    start: f64,
    length: f64,
    hz: f64,
    gain: f64,
    decay: f64,
}
/// A plucked tone: 8 partials falling as 1/h^1.2.
fn note(out: &mut [f32], n: &Note) {
    let a = (n.start * SAMPLE_RATE) as usize;
    let b = out.len().min(((n.start + n.length) * SAMPLE_RATE) as usize);
    for h in (1..=8).map(f64::from).take_while(|h| h * n.hz < SAMPLE_RATE * 0.45) {
        let (g, w) = (n.gain / h.powf(1.2), TAU * h * n.hz / SAMPLE_RATE);
        for i in a..b {
            let k = (i - a) as f64;
            let t = k / SAMPLE_RATE;
            let env = (t / 0.01).min(1.0) * (-t * n.decay * (0.6 + 0.4 * h)).exp() * ((b - i) as f64 / 200.0).min(1.0);
            add(&mut out[i], g * env * (w * k).sin());
        }
    }
}

/// Two sustained notes a frequency ratio apart.
pub fn dyad(ratio: f64, seconds: f64) -> Vec<f32> {
    let mut out = vec![0.0; (seconds * SAMPLE_RATE).round() as usize];
    for (hz, gain) in [(220.0, 0.25), (220.0 * ratio, 0.22)] {
        note(&mut out, &Note { start: 0.0, length: seconds, hz, gain, decay: 0.02 });
    }
    out
}

/// Kick, hat, bass and a two-note chord on a bar of eight steps.
#[derive(Clone, Copy, Debug)]
pub struct Groove<'a> {
    pub bpm: f64,
    pub bars: usize,
    pub pattern: &'a str,
    pub ratio: f64,
    pub seed: u32,
}
impl Default for Groove<'_> {
    fn default() -> Self {
        Groove { bpm: 118.0, bars: 24, pattern: "10010110", ratio: 1.5, seed: 7 }
    }
}
pub fn groove(g: &Groove) -> Vec<f32> {
    let step = 30.0 / g.bpm;
    let mut out = vec![0.0f32; (((g.bars * 8) as f64 * step + 0.5) * SAMPLE_RATE).round() as usize];
    let mut r = Rng::new(g.seed);
    let pattern = g.pattern.as_bytes();
    for bar in 0..g.bars {
        let root = [110.0, 110.0, 130.81, 98.0][bar % 4];
        // form: quiet opening, full middle, breakdown, full ending
        let x = bar as f64 / g.bars as f64;
        let level = if x < 0.17 { 0.25 } else if x < 0.55 { 1.0 } else if x < 0.7 { 0.35 } else { 1.0 };
        for (hz, gain) in [(root * 2.0, 0.09), (root * 2.0 * g.ratio, 0.08)] {
            note(&mut out, &Note { start: (bar * 8) as f64 * step, length: 8.0 * step, hz, gain: gain * level, decay: 0.5 });
        }
        for k in 0..8 {
            let t = (bar * 8 + k) as f64 * step;
            let a = (t * SAMPLE_RATE) as usize;
            if pattern[k % pattern.len()] == b'1' {
                // a falling sine
                for i in 0..((0.22 * SAMPLE_RATE).ceil() as usize).min(out.len() - a) {
                    let u = i as f64 / SAMPLE_RATE;
                    add(&mut out[a + i], 0.5 * level * (-u * 18.0).exp() * (TAU * (48.0 * u + 3.4 * (1.0 - (-u * 32.0).exp()))).sin());
                }
                note(&mut out, &Note { start: t, length: step * 0.9, hz: root, gain: 0.16 * level, decay: 5.0 });
            }
            // high-passed noise
            let mut last = 0.0;
            for i in 0..((0.05 * SAMPLE_RATE).ceil() as usize).min(out.len() - a) {
                let n = 2.0 * r.next() - 1.0;
                add(&mut out[a + i], 0.07 * level * if k % 2 == 1 { 1.0 } else { 0.5 } * (-(i as f64) / SAMPLE_RATE * 90.0).exp() * (n - last));
                last = n;
            }
        }
    }
    out
}

/// White Gaussian noise.
pub fn noise(n: usize, seed: u32) -> Vec<f64> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| { let u = r.next(); (-2.0 * (1.0 - u).ln()).sqrt() * (TAU * r.next()).cos() }).collect()
}

/// Binomial cascade: each half gets a share p or 1 − p of its parent.
pub fn cascade(p: f64, levels: u32) -> Vec<f64> {
    (0..1u32 << levels).map(|k| p.powi((levels - k.count_ones()) as i32) * (1.0 - p).powi(k.count_ones() as i32)).collect()
}
/// Its h(q) in closed form.
pub fn cascade_hurst(p: f64, q: f64) -> f64 {
    1.0 / q - (p.powf(q) + (1.0 - p).powf(q)).log2() / q
}
