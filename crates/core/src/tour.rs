//! c over a track whose harmony changes. Within a segment c rests in its interval's bulb and the music
//! moves λ around. Between segments it goes back to the root, along the inside of the main cardioid and
//! in through the next root: exactly two bifurcations. A straight line would cross infinitely many.
use crate::complex::C;
use crate::component::{Bulb, Rest, rest_point};
use crate::rotation::c_from_multiplier;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub start: f64,
    pub end: f64,
    pub p: u32,
    pub q: u32,
}

/// Longest transition, seconds, and the largest share of the shorter neighbour it may take.
const TRANSITION: f64 = 3.0;
const SHARE: f64 = 0.5;
/// |λ| never exceeds this, whatever the music asks for.
const EDGE: f64 = 0.92;
/// |w| half way along the cardioid.
const DIP: f64 = 0.93;
/// Part of a transition spent inside each bulb.
const LEG: f64 = 0.32;

fn smooth(x: f64) -> f64 {
    x * x * (3.0 - 2.0 * x)
}

#[derive(Clone, Copy, Debug)]
pub struct Place {
    /// Index of the segment; during a transition, of the nearer one.
    pub stop: usize,
    pub c: C,
    /// None on the way along the cardioid.
    pub lambda: Option<C>,
}

pub struct Tour {
    pub stops: Vec<(Stop, Rest)>,
    bulbs: Vec<Bulb>,
    of: Vec<usize>,
}

impl Tour {
    /// None without stops, or with one that belongs to no interval class.
    pub fn new(stops: &[Stop], dimension: f64) -> Option<Self> {
        let stops = stops.iter().map(|s| Some((*s, rest_point(s.p, s.q, dimension)?))).collect::<Option<Vec<_>>>()?;
        if stops.is_empty() {
            return None;
        }
        let mut bulbs: Vec<Bulb> = Vec::new();
        let of = stops
            .iter()
            .map(|(s, _)| {
                bulbs.iter().position(|b| (b.p, b.q) == (s.p, s.q)).unwrap_or_else(|| {
                    bulbs.push(Bulb::new(s.p, s.q));
                    bulbs.len() - 1
                })
            })
            .collect();
        Some(Tour { stops, bulbs, of })
    }

    fn lambda(&self, stop: usize, d: C) -> C {
        let l = [self.stops[stop].1.lambda + d[0], d[1]];
        // compress instead of cutting off: |λ| = 0.6 stays, ∞ goes to EDGE
        let m = l[0].hypot(l[1]);
        let k = if m > 0.6 { (0.6 + (EDGE - 0.6) * ((m - 0.6) / (EDGE - 0.6)).tanh()) / m } else { 1.0 };
        [l[0] * k, l[1] * k]
    }
    /// From the rest point (k = 0) to the root (k = 1), the music fading out on the way.
    fn leg(&self, stop: usize, k: f64, d: C) -> Place {
        let l = self.lambda(stop, d);
        let l = [l[0] + (1.0 - l[0]) * k, l[1] * (1.0 - k)];
        Place { stop, c: self.bulbs[self.of[stop]].at(l), lambda: Some(l) }
    }

    /// c at time t, with the music's displacement d of λ; d[0] < 0 points away from the root.
    pub fn at(&self, t: f64, d: C) -> Place {
        let n = self.stops.len();
        let i = (0..n - 1).find(|&i| t < self.stops[i].0.end).unwrap_or(n - 1);
        // the change nearest to t
        let (start, end) = (self.stops[i].0.start, self.stops[i].0.end);
        let j = if i + 1 < n && (i == 0 || end - t < t - start) { Some(i) } else { i.checked_sub(1) };
        let Some(j) = j else { return self.leg(i, 0.0, d) };
        let (a, b) = (self.stops[j].0, self.stops[j + 1].0);
        let span = TRANSITION.min(SHARE * (a.end - a.start).min(b.end - b.start));
        let u = (t - a.end) / span + 0.5;
        if u <= 0.0 || u >= 1.0 {
            return self.leg(i, 0.0, d);
        }
        if u < LEG {
            return self.leg(j, smooth(u / LEG), d);
        }
        if u > 1.0 - LEG {
            return self.leg(j + 1, smooth((1.0 - u) / LEG), d);
        }
        let v = smooth((u - LEG) / (1.0 - 2.0 * LEG));
        let (ra, rb) = (f64::from(a.p) / f64::from(a.q), f64::from(b.p) / f64::from(b.q));
        let c = c_from_multiplier(ra + (rb - ra) * v, 1.0 - (1.0 - DIP) * (PI * v).sin());
        Place { stop: if u < 0.5 { j } else { j + 1 }, c, lambda: None }
    }
}
