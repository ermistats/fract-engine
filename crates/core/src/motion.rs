//! From the features at a moment to c: eased loudness and brightness, and a beat that decays.
use crate::audio::FPS;
use crate::audio::analyzer::Analysis;
use crate::complex::C;
use crate::isomorph::Isomorph;
use crate::rotation::c_from_multiplier;
use crate::tour::Tour;

/// Easing rates, 1/s.
const K_AMP: f64 = 9.0;
const K_FREQ: f64 = 4.0;
const K_TEX: f64 = 3.0;
const PULSE_DECAY: f64 = 4.2;

/// The features' means and half their 10th–90th percentile ranges: motion is measured in these units, so
/// flat and dynamic tracks both move.
struct Range {
    mean: f64,
    spread: f64,
}
impl Range {
    fn new(x: &[f32]) -> Self {
        let mean = x.iter().map(|v| f64::from(*v)).sum::<f64>() / x.len().max(1) as f64;
        let mut s = x.to_vec();
        s.sort_unstable_by(f32::total_cmp);
        let at = |q: f64| f64::from(s[(x.len() as f64 * q) as usize]);
        Range { mean, spread: if x.len() < 10 { 0.25 } else { ((at(0.9) - at(0.1)) / 2.0).max(0.04) } }
    }
    fn z(&self, v: f64) -> f64 {
        ((v - self.mean) / self.spread).clamp(-2.0, 2.0)
    }
}

pub struct Motion {
    amp_range: Range,
    freq_range: Range,
    onset: Vec<f32>,
    pub amp: f64,
    pub freq: f64,
    pub tex: f64,
    /// 1 on a beat, then decaying.
    pub pulse: f64,
    last: Option<usize>,
}

fn sample(x: &[f32], t: f64) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let f = (t * FPS).clamp(0.0, (x.len() - 1) as f64);
    let (i, k) = (f.floor() as usize, f.fract());
    f64::from(x[i]) * (1.0 - k) + f64::from(x[(i + 1).min(x.len() - 1)]) * k
}

impl Motion {
    pub fn new(a: &Analysis) -> Self {
        let (amp_range, freq_range) = (Range::new(&a.features.amp), Range::new(&a.features.freq));
        Motion { amp: amp_range.mean, freq: freq_range.mean, tex: a.stats.mean_tex, pulse: 0.0, last: None, onset: a.onsets(), amp_range, freq_range }
    }
    /// Straight to time t, without easing.
    pub fn snap(&mut self, a: &Analysis, t: f64) {
        (self.amp, self.freq, self.tex) = (sample(&a.features.amp, t), sample(&a.features.freq, t), sample(&a.features.texture, t));
        self.pulse = 0.0;
        self.last = Some((t * FPS) as usize);
    }
    pub fn update(&mut self, a: &Analysis, dt: f64, t: f64, playing: bool) {
        let dt = dt.clamp(0.0, 0.1);
        let ease = |v: &mut f64, to: f64, k: f64| *v += (to - *v) * (1.0 - (-k * dt).exp());
        ease(&mut self.amp, sample(&a.features.amp, t), K_AMP);
        ease(&mut self.freq, sample(&a.features.freq, t), K_FREQ);
        ease(&mut self.tex, sample(&a.features.texture, t), K_TEX);
        self.pulse *= (-PULSE_DECAY * dt).exp();
        let frame = (t * FPS) as usize;
        if playing {
            // the strongest onset among the frames crossed since the last update
            let from = self.last.filter(|l| frame >= *l && frame - l < 12).map_or(frame, |l| l + 1);
            let top = (from..=frame).filter_map(|i| self.onset.get(i)).fold(0.0, |m: f64, v| m.max(f64::from(*v)));
            self.pulse = self.pulse.max((top - 0.35) / 0.65);
        }
        self.last = Some(frame);
    }
    /// How much of the brightness turn plays: near silence brightness is mostly noise.
    fn presence(&self) -> f64 {
        let t = ((self.amp - 0.05) / 0.4).clamp(0.0, 1.0);
        0.15 + 0.85 * t * t * (3.0 - 2.0 * t)
    }
    /// c now. With a tour it moves within the current interval's bulb, without one around the lock.
    pub fn c(&self, iso: &Isomorph, tour: Option<&Tour>, t: f64) -> C {
        let (loud, bright) = ((0.9 * self.amp_range.z(self.amp)).tanh(), self.freq_range.z(self.freq) * self.presence());
        match tour {
            Some(tour) => tour.at(t, [-0.3 * loud - 0.08 * self.pulse, 0.42 * bright]).c,
            None => c_from_multiplier(iso.rotation.turns() + 0.085 * bright / crate::complex::TAU, iso.lock.r + 0.03 * loud + 0.006 * self.pulse),
        }
    }
}
