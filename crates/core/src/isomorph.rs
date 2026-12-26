//! Each musical quantity is sent to the dynamical quantity of the same kind, and c, a point and a zoom
//! are solved for:
//!
//! | music | dynamics of z² + c |
//! |---|---|
//! | dominant interval a : b | rotation number (a − b)/a of the α fixed point |
//! | its changes over the track | a path between those bulbs, through their roots |
//! | fractal dimension of loudness | Hausdorff dimension of the Julia set |
//! | accents of a bar, looped | a repelling cycle: its point, period and multiplier |
//! | contour of the track | one point of J, readable back |
use crate::audio::analyzer::{self, Analysis, Higuchi, higuchi};
use crate::audio::harmony::{self, Harmony};
use crate::audio::multifractal::{Multifractal, mfdfa};
use crate::audio::progression::INTERVAL_CLASSES;
use crate::audio::rhythm::{BarPattern, bar_pattern, bar_word, contour_word};
use crate::audio::{FPS, HOP};
use crate::complex::{TAU, abs};
use crate::dimension::{Lock, RayProfile, lock_dimension, scan_ray};
use crate::fixed::FixC;
use crate::itinerary::{PeriodicPoint, depth_profile, encode, periodic_point, precision_for, refine_periodic};
use crate::pressure::{Enclosure, Options, enclose_dimension};
use crate::tour::{Stop, Tour};

/// log₂ of the deepest zoom an address may ask for: the deep engine works in f64 exponents.
pub const MAX_DEPTH_BITS: f64 = 920.0;

#[derive(Clone, Copy, Debug)]
pub struct Rotation {
    pub p: u64,
    pub q: u64,
    /// False when it was read off the mean brightness for lack of a pitched interval.
    pub from_interval: bool,
}
impl Rotation {
    pub fn turns(&self) -> f64 {
        self.p as f64 / self.q as f64
    }
}

pub struct Isomorph {
    pub analysis: Analysis,
    pub harmony: Harmony,
    /// Of the frame loudness over a second and up; descriptive only.
    pub multifractal: Option<Multifractal>,
    pub rotation: Rotation,
    /// Every c found on that ray; `lock` is the one used.
    pub locks: Vec<Lock>,
    pub lock: Lock,
    pub enclosure: Enclosure,
    pub ray: RayProfile,
    pub higuchi: Higuchi,
    /// The dimension asked for.
    pub target: f64,
    pub bar: BarPattern,
    pub word: Vec<u8>,
    pub cycle: Option<PeriodicPoint>,
    /// The cycle's point to 256 bits.
    pub cycle_centre: Option<FixC>,
    pub contour: Vec<u8>,
    /// The contour's point on J, to enough bits to read every symbol back.
    pub address: FixC,
    /// log₂ zoom at which symbol k is in view.
    pub depth: Vec<f64>,
}

pub fn isomorph(pcm: &[f32]) -> Isomorph {
    let analysis = analyzer::analyze(pcm);
    let harmony = harmony::analyze(pcm);
    // The lower note completes b/a of a turn per cycle of the upper one. −b/a ≡ (a − b)/a is the same
    // rotation in a mirror and lies in (0, 1/2).
    let rotation = match &harmony.interval {
        Some(i) => Rotation { p: i.ratio.p - i.ratio.q, q: i.ratio.p, from_interval: true },
        None => Rotation { p: 1, q: 3 + (6.0 * analysis.stats.mean_freq).round() as u64, from_interval: false },
    };
    let target = analysis.complexity();
    let ray = scan_ray(rotation.turns());
    let locks = lock_dimension(target, &ray);
    // a connected set if there is one: its arms and bays are all in view. Measured before estimated
    let pick = |f: fn(&Lock) -> bool| locks.iter().find(|l| f(l)).copied();
    let mut lock = pick(|l| l.connected && !l.approximate).or_else(|| pick(|l| !l.approximate)).or_else(|| pick(|l| l.connected)).unwrap_or(locks[0]);
    let c = lock.c;
    let enclosure = enclose_dimension(c, &Options { guess: lock.dim, tests: 1500, max_points: 25_000, max_work: 2e7, ..Options::default() });
    if enclosure.dim.is_finite() {
        lock.dim = enclosure.dim;
    }

    let bar = bar_pattern(&analysis.onsets(), analysis.stats.bpm);
    let word = bar_word(&bar);
    let cycle = periodic_point(&word, c);
    let mut contour = contour_word(&analysis.features.freq, bar.slot);
    let mut depth = depth_profile(&contour, c);
    // the prefix whose depth fits the engine; the rest would only refine the point beyond it
    let n = (0..depth.len()).rev().find(|&n| n == 0 || depth[n] <= MAX_DEPTH_BITS).unwrap_or(0);
    if n < contour.len() {
        contour.truncate(n);
        depth = depth_profile(&contour, c);
    }
    let rms: Vec<f64> = pcm.chunks_exact(HOP).map(|x| (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / HOP as f64).sqrt()).collect();
    Isomorph {
        address: encode(&contour, c, precision_for(&contour, c, 128)),
        multifractal: mfdfa(&rms, &[1.0, 2.0, 3.0, 4.0, 5.0], FPS.round() as usize, rms.len() / 6),
        higuchi: higuchi(&analysis.features.amp),
        cycle_centre: cycle.as_ref().map(|p| refine_periodic(p, c, 256)),
        analysis, harmony, rotation, locks, lock, enclosure, ray, target, bar, word, cycle, contour, depth,
    }
}

impl Isomorph {
    /// log₂ zoom of the address at time t, eased between symbols.
    pub fn depth_at(&self, t: f64) -> f64 {
        let last = self.depth.len() - 1;
        let x = (t / self.bar.slot).clamp(0.0, last as f64);
        let i = x.floor() as usize;
        let k = x - i as f64;
        self.depth[i] + (self.depth[(i + 1).min(last)] - self.depth[i]) * k * k * (3.0 - 2.0 * k)
    }
    /// The path of c through the progression; None when no interval was heard.
    pub fn tour(&self) -> Option<Tour> {
        let stops: Vec<Stop> = self
            .harmony
            .progression
            .iter()
            .map(|s| Stop { start: s.start, end: s.end, p: INTERVAL_CLASSES[s.class].p, q: INTERVAL_CLASSES[s.class].q })
            .collect();
        Tour::new(&stops, self.target)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub scale: f64,
    pub turn: f64,
}
/// The endless zoom of a looped bar. J is asymptotically invariant under δ → Λδ, so a zoom by |Λ| turned
/// back by arg Λ ends on the picture it began with.
pub fn loop_camera(p: &PeriodicPoint, word_length: usize, bars: f64, scale0: f64) -> Camera {
    let phase = (bars * word_length as f64 / p.period as f64).rem_euclid(1.0);
    Camera { scale: scale0 * abs(p.multiplier).powf(-phase), turn: (-p.multiplier[1].atan2(p.multiplier[0]) * phase) % TAU }
}
