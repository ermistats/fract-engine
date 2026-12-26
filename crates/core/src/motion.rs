//! From the sound of a moment to c: eased loudness and brightness, a beat that decays, and where they push c
//! from its place of rest.
use crate::audio::FPS;
use crate::audio::analyzer::{Analysis, Stats};
use crate::audio::live::Moment;
use crate::complex::{C, TAU};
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

/// Where c is when nothing pushes it.
pub enum Rest {
    /// Solved for the whole track: f′(α) = r·e^{2πi·turns}.
    Lock { turns: f64, r: f64 },
    /// Solved for each interval the track dwells on.
    Tour(Tour),
    /// Not solved: brightness, complexity and tempo choose a place on the cardioid, enlarged r times.
    Styled { turns: f64, r: f64 },
}
/// v into 0..1 from lo to hi.
fn norm(v: f64, lo: f64, hi: f64) -> f64 {
    ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
}
impl Rest {
    pub fn of(iso: &Isomorph) -> Self {
        iso.tour().map_or(Rest::Lock { turns: iso.rotation.turns(), r: iso.lock.r }, Rest::Tour)
    }
    pub fn tour(&self) -> Option<&Tour> {
        if let Rest::Tour(t) = self { Some(t) } else { None }
    }
    /// Tracks land on different stretches: pinwheels (0.12–0.25 turns), rabbits (1/3), snowflakes (to 0.44).
    pub fn styled(s: &Stats) -> Self {
        let bright = norm(s.brightness.max(50.0).log2(), 600f64.log2(), 4200f64.log2());
        let u = norm(0.3 * bright + 0.45 * norm(s.complexity, 1.3, 1.75) + 0.25 * norm(s.bpm, 70.0, 160.0), 0.15, 0.85);
        Rest::Styled { turns: 0.12 + 0.32 * u, r: 1.03 + 0.012 * s.energy.clamp(0.0, 1.0) }
    }
    /// c at time t. Brightness (−2..2) turns it, loudness (−1..1) and a beat (0..1) move it in or out.
    pub fn pushed(&self, t: f64, bright: f64, loud: f64, beat: f64) -> C {
        let place = |turns: f64, r: f64| (turns + 0.085 * bright / TAU, r + 0.03 * loud + 0.006 * beat);
        match self {
            // in a bulb, c is given by λ, |λ| < 1
            Rest::Tour(tour) => tour.at(t, [-0.3 * loud - 0.08 * beat, 0.42 * bright]).c,
            Rest::Lock { turns, r } => {
                let (turns, r) = place(*turns, *r);
                c_from_multiplier(turns, r)
            }
            Rest::Styled { turns, r } => {
                let (turns, r) = place(*turns, *r);
                c_from_multiplier(turns, 1.0).map(|x| x * r)
            }
        }
    }
}
/// Where in the palette a track starts.
pub fn hue(s: &Stats) -> f64 {
    (0.35 * s.mean_freq + 0.2 * norm(s.complexity, 1.3, 1.75)).rem_euclid(1.0)
}

pub struct Motion {
    amp_range: Range,
    freq_range: Range,
    mean_tex: f64,
    onset: Vec<f32>,
    pub amp: f64,
    pub freq: f64,
    pub tex: f64,
    /// 1 on a beat, then decaying.
    pub pulse: f64,
    /// Seconds of music so far.
    pub phase: f64,
    /// Turn less in quiet passages.
    pub calm: bool,
    /// Softer beats and no drift, for whoever asks for less motion.
    pub gentle: bool,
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
        let mut m = Motion {
            amp_range: Range::new(&[]), freq_range: Range::new(&[]), mean_tex: 0.0, onset: Vec::new(), amp: 0.0, freq: 0.0, tex: 0.0, pulse: 0.0, phase: 0.0, calm: true, gentle: false, last: None,
        };
        m.retune(a);
        m.snap(a, None);
        m
    }
    /// Go on with another analysis of the same sound.
    pub fn retune(&mut self, a: &Analysis) {
        (self.amp_range, self.freq_range) = (Range::new(&a.features.amp), Range::new(&a.features.freq));
        (self.mean_tex, self.onset) = (a.stats.mean_tex, a.onsets());
    }
    /// Loudness, brightness and spread at a time; without one, the track's means.
    fn at(&self, a: &Analysis, t: Option<f64>) -> [f64; 3] {
        let f = &a.features;
        t.map_or([self.amp_range.mean, self.freq_range.mean, self.mean_tex], |t| [sample(&f.amp, t), sample(&f.freq, t), sample(&f.texture, t)])
    }
    /// Straight there, without easing.
    pub fn snap(&mut self, a: &Analysis, t: Option<f64>) {
        [self.amp, self.freq, self.tex] = self.at(a, t);
        self.pulse = 0.0;
        self.last = t.map(|t| (t * FPS) as usize);
    }
    /// Returns whether anything still moves.
    pub fn update(&mut self, a: &Analysis, dt: f64, t: Option<f64>, playing: bool) -> bool {
        let frame = t.map(|t| (t * FPS) as usize);
        let beat = frame.filter(|_| playing).map_or(0.0, |frame| {
            // the strongest onset among the frames crossed since the last update
            let from = self.last.filter(|l| frame >= *l && frame - l < 12).map_or(frame, |l| l + 1);
            (from..=frame).filter_map(|i| self.onset.get(i)).fold(0.0, |m: f64, v| m.max(f64::from(*v)))
        });
        self.last = frame;
        self.ease(dt, self.at(a, t), beat, playing && t.is_some())
    }
    /// The same for live sound. `beat` is the strongest onset since the last update.
    pub fn follow(&mut self, dt: f64, m: &Moment, beat: f64, playing: bool) -> bool {
        self.ease(dt, [m.amp, m.freq, m.tex], beat, playing)
    }
    fn ease(&mut self, dt: f64, to: [f64; 3], beat: f64, playing: bool) -> bool {
        let dt = dt.clamp(0.0, 0.1);
        let mut moving = playing;
        for ((v, to), k) in [&mut self.amp, &mut self.freq, &mut self.tex].into_iter().zip(to).zip([K_AMP, K_FREQ, K_TEX]) {
            *v += (to - *v) * (1.0 - (-k * dt).exp());
            if (to - *v).abs() < 1e-4 {
                *v = to;
            } else {
                moving = true;
            }
        }
        self.pulse = (self.pulse * (-PULSE_DECAY * dt).exp()).max((beat - 0.35) / 0.65 * if self.gentle { 0.25 } else { 1.0 });
        if self.pulse < 1e-3 {
            self.pulse = 0.0;
        } else {
            moving = true;
        }
        if playing && !self.gentle {
            self.phase += dt;
        }
        moving
    }
    /// c for a loudness and a brightness.
    fn place(&self, rest: &Rest, t: f64, amp: f64, freq: f64, beat: f64) -> C {
        // near silence brightness is mostly noise
        let k = norm(amp, 0.05, 0.45);
        let presence = if self.calm { 0.15 + 0.85 * k * k * (3.0 - 2.0 * k) } else { 1.0 };
        rest.pushed(t, self.freq_range.z(freq) * presence, (0.9 * self.amp_range.z(amp)).tanh(), beat)
    }
    /// c now.
    pub fn c(&self, rest: &Rest, t: f64) -> C {
        self.place(rest, t, self.amp, self.freq, self.pulse)
    }
    /// The way c takes through the track, in n steps of mean loudness and brightness.
    pub fn path(&self, a: &Analysis, rest: &Rest, n: usize) -> Vec<C> {
        let f = &a.features;
        let len = f.amp.len();
        let mean = |x: &[f32]| x.iter().map(|v| f64::from(*v)).sum::<f64>() / x.len() as f64;
        let n = n.min(len);
        (0..n)
            .map(|k| {
                let (i, j) = (k * len / n, (k + 1) * len / n);
                self.place(rest, (i + j) as f64 / 2.0 / FPS, mean(&f.amp[i..j]), mean(&f.freq[i..j]), 0.0)
            })
            .collect()
    }
}
