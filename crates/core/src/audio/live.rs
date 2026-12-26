//! Sound that keeps coming. Every hop gives loudness, brightness, spread and beat at once, mapped with the
//! bounds of the last snapshot; a snapshot analyses the last minute of sound as if it were a track.
use super::analyzer::{Analysis, Frame, Meter, Norm, analyze_frames, between};
use super::{FPS, FRAME, HOP};
use std::collections::VecDeque;

/// Seconds of sound a snapshot describes, and needed before the first one.
pub const WINDOW: f64 = 60.0;
pub const WARM_UP: f64 = 3.0;
const SILENCE_DB: f64 = -60.0;

#[derive(Clone, Copy, Debug)]
pub struct Moment {
    pub amp: f64,
    pub freq: f64,
    pub tex: f64,
    /// Beat, 0..1.
    pub onset: f64,
    pub sounding: bool,
}

/// Whole-track numbers glide from snapshot to snapshot.
#[derive(Clone, Copy)]
struct Smoothed {
    log_bpm: Option<f64>,
    energy: f64,
    log_brightness: f64,
    complexity: f64,
}

pub struct Live {
    meter: Meter,
    buffer: Vec<f32>,
    before: Vec<f64>,
    spectrum: Vec<f64>,
    /// The sounding frames: silence is skipped, so pausing the music freezes the picture.
    window: VecDeque<Frame>,
    heard: usize,
    at_snapshot: usize,
    norm: Option<Norm>,
    onset_top: f64,
    // causal stand-ins for the symmetric smoothing of a whole track
    db: f64,
    centroid: f64,
    bandwidth: f64,
    last: [f64; 3],
    /// Frames above silence but under the window's threshold, in a row.
    quiet: usize,
    smooth: Option<Smoothed>,
    snapshots: u32,
}

impl Default for Live {
    fn default() -> Self {
        let hz = 1500f64.log2();
        Live {
            meter: Meter::default(), buffer: vec![0.0; FRAME], before: Vec::new(), spectrum: Vec::new(), window: VecDeque::new(), heard: 0, at_snapshot: 0,
            norm: None, onset_top: 0.05, db: SILENCE_DB, centroid: hz, bandwidth: hz, last: [f64::NAN; 3], quiet: 0, smooth: None, snapshots: 0,
        }
    }
}

impl Live {
    /// Seconds of sound heard so far.
    pub fn heard(&self) -> f64 {
        self.heard as f64 / FPS
    }

    /// The next HOP samples.
    pub fn hop(&mut self, samples: &[f32]) -> Moment {
        self.buffer.drain(..samples.len().min(FRAME));
        self.buffer.extend_from_slice(samples);
        self.buffer.resize(FRAME, 0.0);
        let f = self.meter.measure(&self.buffer, 0, &mut self.before, &mut self.spectrum);
        let db = 20.0 * (f.rms + 1e-9).log10();
        let threshold = self.norm.map_or(SILENCE_DB, |n| n.threshold);
        // a quieter level that persists is sound too: else turning the source down after a loud stretch
        // would never enter the window, and the threshold taken from it would never come down
        self.quiet = if db > SILENCE_DB && db <= threshold { self.quiet + 1 } else { 0 };
        let sounding = db > threshold.max(SILENCE_DB) || self.quiet as f64 > 3.0 * FPS;
        self.db += 0.5 * (db.max(threshold - 6.0) - self.db);
        if sounding {
            self.window.push_back(f);
            if self.window.len() > (WINDOW * FPS) as usize {
                self.window.pop_front();
            }
            self.heard += 1;
            self.centroid += 0.35 * (f.centroid.max(40.0).log2() - self.centroid);
            self.bandwidth += 0.35 * (f.bandwidth.max(40.0).log2() - self.bandwidth);
        }
        let at = |v: f64, b: fn(&Norm) -> [f64; 2]| self.norm.as_ref().map_or(0.5, |n| between(v, b(n)));
        let amp = at(self.db, |n| n.amp);
        let amp = if sounding { amp } else { amp.min(0.02) };
        let (freq, tex) = (at(self.centroid, |n| n.freq), at(self.bandwidth, |n| n.tex));
        let onset = if self.last[0].is_nan() { 0.0 } else { ((amp - self.last[0]).max(0.0) / self.onset_top).min(1.0) };
        self.last = [self.last[1], self.last[2], amp];
        Moment { amp, freq, tex, onset, sounding }
    }

    /// The last minute as a track; None while nothing new was heard, or not enough yet.
    pub fn snapshot(&mut self) -> Option<Analysis> {
        if self.heard == self.at_snapshot || self.heard() < WARM_UP {
            return None;
        }
        self.at_snapshot = self.heard;
        let frames = self.window.make_contiguous();
        let (mut a, norm) = analyze_frames(frames, frames.len() as f64 / FPS);
        self.norm = Some(norm);
        self.onset_top = a.jumps().1;
        // a running mean at first, then about four seconds
        self.snapshots += 1;
        let k = f64::max(0.12, 1.0 / f64::from(self.snapshots));
        let last = self.smooth;
        let ease = |p: Option<f64>, v: f64| p.map_or(v, |p| p + (v - p) * k);
        let s = &mut a.stats;
        let next = Smoothed {
            // in log space an octave flip glides instead of jumping
            log_bpm: if (40.0..=240.0).contains(&s.bpm) { Some(ease(last.and_then(|l| l.log_bpm), s.bpm.log2())) } else { last.and_then(|l| l.log_bpm) },
            energy: ease(last.map(|l| l.energy), s.energy),
            log_brightness: ease(last.map(|l| l.log_brightness), s.brightness.max(50.0).log2()),
            complexity: ease(last.map(|l| l.complexity), s.complexity),
        };
        self.smooth = Some(next);
        s.bpm = next.log_bpm.map_or(0.0, f64::exp2);
        (s.energy, s.brightness, s.complexity) = (next.energy, next.log_brightness.exp2(), next.complexity);
        Some(a)
    }
}

/// Samples a call to [`Live::hop`] takes.
pub const HOP_SAMPLES: usize = HOP;
