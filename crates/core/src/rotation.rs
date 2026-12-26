//! Rotation numbers. The α fixed point of z² + c is w/2 with multiplier w when c = w/2 − w²/4. At
//! w = e^{2πi·p/q} the p/q bulb touches the main cardioid, and q arms meet at α there.
use crate::complex::{C, TAU, csqrt, step};

pub fn c_from_multiplier(turns: f64, r: f64) -> C {
    let (s, c) = (TAU * turns).sin_cos();
    let (wr, wi) = (r * c, r * s);
    [wr / 2.0 - (wr * wr - wi * wi) / 4.0, wi / 2.0 - (wr * wi) / 2.0]
}

/// The inverse: w = 1 − √(1 − 4c), as (turns in (−½, ½], modulus).
pub fn multiplier_of(c: C) -> (f64, f64) {
    let [a, b] = csqrt(1.0 - 4.0 * c[0], -4.0 * c[1]);
    ((-b).atan2(1.0 - a) / TAU, (1.0 - a).hypot(b))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rational {
    pub p: u64,
    pub q: u64,
    /// Path from 1/1 in the Stern–Brocot tree, "RL" for 3/2.
    pub path: String,
}

/// The simplest rational in [lo, hi], 0 < lo ≤ hi: the first node of the Stern–Brocot tree inside.
pub fn simplest_rational(lo: f64, hi: f64) -> Rational {
    assert!(lo > 0.0 && hi >= lo && hi.is_finite(), "needs 0 < lo <= hi");
    let (mut a, mut b, mut c, mut d) = (0u64, 1u64, 1u64, 0u64);
    let mut path = String::new();
    loop {
        let (p, q) = (a + c, b + d);
        let v = p as f64 / q as f64;
        if v < lo {
            (a, b) = (p, q);
            path.push('R');
        } else if v > hi {
            (c, d) = (p, q);
            path.push('L');
        } else {
            return Rational { p, q, path };
        }
        assert!(path.len() <= 4096, "interval too narrow");
    }
}

pub fn interval_ratio(cents: f64, tolerance: f64) -> Rational {
    simplest_rational(((cents - tolerance) / 1200.0).exp2(), ((cents + tolerance) / 1200.0).exp2())
}

#[derive(Clone, Debug)]
pub struct Cycle {
    pub period: usize,
    pub points: Vec<C>,
    /// |multiplier|: below 1 for an attracting cycle.
    pub multiplier: f64,
}

/// The cycle the critical orbit settles on; None if it escapes or has not settled.
pub fn attracting_cycle(c: C, max_period: usize, settle: usize) -> Option<Cycle> {
    let mut z = [0.0, 0.0];
    for _ in 0..settle {
        z = step(z, c);
        if z[0] * z[0] + z[1] * z[1] > 16.0 {
            return None;
        }
    }
    let z0 = z;
    let mut points = Vec::new();
    let mut m = 1.0;
    for period in 1..=max_period {
        points.push(z);
        m *= 2.0 * z[0].hypot(z[1]);
        z = step(z, c);
        if (z[0] - z0[0]).hypot(z[1] - z0[1]) < 1e-9 {
            return Some(Cycle { period, points, multiplier: m });
        }
    }
    None
}

/// Rotation number of the cycle about α measured from its points: sort them by angle and see how many
/// places the map moves each. None when it does not rotate them.
pub fn measured_rotation(c: C, turns: f64, r: f64) -> Option<(usize, usize)> {
    let cycle = attracting_cycle(c, 256, 200_000).filter(|c| c.period > 1)?;
    let q = cycle.period;
    let (s, k) = (TAU * turns).sin_cos();
    let alpha = [r * k / 2.0, r * s / 2.0];
    let angle = |i: usize| (cycle.points[i][1] - alpha[1]).atan2(cycle.points[i][0] - alpha[0]);
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &b| angle(a).total_cmp(&angle(b)));
    let mut place = vec![0; q];
    for (k, i) in order.into_iter().enumerate() {
        place[i] = k;
    }
    let shift = |i: usize| (place[(i + 1) % q] + q - place[i]) % q;
    (0..q).all(|i| shift(i) == shift(0)).then(|| (shift(0), q))
}
