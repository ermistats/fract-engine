//! The bulb of the Mandelbrot set where α turns by p/q, in its own coordinate.
//!
//! Every c in it has one attracting cycle of period q, whose multiplier λ maps the bulb conformally onto
//! the unit disc (Douady and Hubbard): f^q(z) = z, (f^q)′(z) = λ. While |λ| < 1 no motion leaves the bulb.
//! Newton's method degenerates at the root λ = 1, but c(λ) is analytic on the closed disc, so it is
//! solved on |λ| = R and continued as its Taylor series. That it hits the root is a check, not an input.
use crate::complex::{C, TAU};
use crate::rotation::c_from_multiplier;

/// Samples on the circle, its radius, Newton steps to get there and between samples. The coefficients
/// fall below 1e-16 by the 24th and dividing by Rⁿ amplifies rounding: more would only add noise.
const N: usize = 32;
const R: f64 = 0.8;
const RADIAL: usize = 16;
const SUB: usize = 4;

/// Newton on (z, c) for the q-cycle of multiplier l, from a nearby solution.
fn solve(q: u32, l: C, (mut z, mut c): (C, C)) -> (C, C) {
    use crate::complex::mul;
    let twice = |a: C| [2.0 * a[0], 2.0 * a[1]];
    let add = |a: C, b: C| [a[0] + b[0], a[1] + b[1]];
    let sub = |a: C, b: C| [a[0] - b[0], a[1] - b[1]];
    let div = |a: C, b: C| {
        let m = b[0] * b[0] + b[1] * b[1];
        [(a[0] * b[0] + a[1] * b[1]) / m, (a[1] * b[0] - a[0] * b[1]) / m]
    };
    for _ in 0..30 {
        // along the orbit: x, A = ∂x/∂z, B = ∂x/∂c, and A's own derivatives E in z and G in c
        let (mut x, mut a, mut b, mut e, mut g) = (z, [1.0, 0.0], [0.0; 2], [0.0; 2], [0.0; 2]);
        for _ in 0..q {
            (e, g, b, a, x) = (
                twice(add(mul(a, a), mul(x, e))),
                twice(add(mul(b, a), mul(x, g))),
                add(twice(mul(x, b)), [1.0, 0.0]),
                twice(mul(x, a)),
                add(mul(x, x), c),
            );
        }
        // [A−1 B; E G]·(dz, dc) = (z − x, λ − A)
        let (f1, f2, p) = (sub(z, x), sub(l, a), sub(a, [1.0, 0.0]));
        let d = sub(mul(p, g), mul(b, e));
        let dz = div(sub(mul(f1, g), mul(b, f2)), d);
        let dc = div(sub(mul(p, f2), mul(e, f1)), d);
        z = add(z, dz);
        c = add(c, dc);
        if dz[0].hypot(dz[1]) < 1e-14 && dc[0].hypot(dc[1]) < 1e-15 {
            break;
        }
    }
    (z, c)
}

/// The c at which 0 has period q, from a guess.
fn superattracting(q: u32, mut c: C) -> C {
    for _ in 0..40 {
        let (mut z, mut d) = ([0.0, 0.0], [0.0, 0.0]);
        for _ in 0..q {
            d = [2.0 * (z[0] * d[0] - z[1] * d[1]) + 1.0, 2.0 * (z[0] * d[1] + z[1] * d[0])];
            z = crate::complex::step(z, c);
        }
        let m = d[0] * d[0] + d[1] * d[1];
        let s = [(z[0] * d[0] + z[1] * d[1]) / m, (z[1] * d[0] - z[0] * d[1]) / m];
        c = [c[0] - s[0], c[1] - s[1]];
        if s[0].hypot(s[1]) < 1e-15 {
            break;
        }
    }
    c
}

#[derive(Clone, Debug)]
pub struct Bulb {
    pub p: u32,
    pub q: u32,
    /// Where the bulb touches the main cardioid.
    pub root: C,
    /// Superattracting parameter, λ = 0.
    pub centre: C,
    /// Taylor coefficients of c(λ) − centre, from λ¹ up.
    series: [C; N - 1],
}

impl Bulb {
    pub fn new(p: u32, q: u32) -> Self {
        let turns = f64::from(p) / f64::from(q);
        // the bulb is close to a disc of radius 1/q² in w: its middle is a good guess
        let centre = superattracting(q, c_from_multiplier(turns, 1.0 + 1.0 / f64::from(q * q)));
        let mut s = ([0.0, 0.0], centre);
        for i in 1..=RADIAL {
            s = solve(q, [R * i as f64 / RADIAL as f64, 0.0], s);
        }
        let mut x = [[0.0; 2]; N];
        for (k, x) in x.iter_mut().enumerate() {
            *x = [s.1[0] - centre[0], s.1[1] - centre[1]];
            for i in 1..=SUB {
                let (b, a) = (TAU * (k as f64 + i as f64 / SUB as f64) / N as f64).sin_cos();
                s = solve(q, [R * a, R * b], s);
            }
        }
        let series = std::array::from_fn(|i| {
            let n = i + 1;
            let sum = x.iter().enumerate().fold([0.0, 0.0], |a, (k, x)| {
                let (d, c) = (-TAU * ((n * k) % N) as f64 / N as f64).sin_cos();
                [a[0] + x[0] * c - x[1] * d, a[1] + x[0] * d + x[1] * c]
            });
            let m = N as f64 * R.powi(n as i32);
            [sum[0] / m, sum[1] / m]
        });
        Bulb { p, q, root: c_from_multiplier(turns, 1.0), centre, series }
    }

    /// The c whose attracting q-cycle has multiplier λ, |λ| ≤ 1.
    pub fn at(&self, l: C) -> C {
        debug_assert!(l[0] * l[0] + l[1] * l[1] <= 1.0 + 1e-12, "a point of the bulb has |λ| ≤ 1");
        let s = self.series.iter().rev().fold([0.0, 0.0], |s, a| crate::complex::mul([s[0] + a[0], s[1] + a[1]], l));
        [self.centre[0] + s[0], self.centre[1] + s[1]]
    }
}

/// λ of the columns below. Rest points stay within them, so there is room to move on both sides.
const COLUMNS: [f64; 7] = [0.6, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6];
/// dim J on the real axis of the bulbs of the eleven interval classes, computed once from the eigenvalue
/// of the transfer operator, to about 0.001. The very first entry is extrapolated.
const DIMENSION: [(u32, u32, [f64; 7]); 11] = [
    (1, 16, [1.5595, 1.5838, 1.6074, 1.6303, 1.6508, 1.6716, 1.6938]),
    (1, 9, [1.5282, 1.5525, 1.5721, 1.5914, 1.6105, 1.6307, 1.6525]),
    (1, 6, [1.4826, 1.5031, 1.5225, 1.5401, 1.5579, 1.5764, 1.5974]),
    (1, 5, [1.4571, 1.4796, 1.4930, 1.5093, 1.5257, 1.5434, 1.5640]),
    (1, 4, [1.4216, 1.4357, 1.4498, 1.4640, 1.4790, 1.4953, 1.5150]),
    (2, 7, [1.5088, 1.5309, 1.5517, 1.5704, 1.5893, 1.6091, 1.6306]),
    (1, 3, [1.3611, 1.3720, 1.3826, 1.3934, 1.4053, 1.4196, 1.4384]),
    (3, 8, [1.5299, 1.5532, 1.5715, 1.5911, 1.6098, 1.6299, 1.6521]),
    (2, 5, [1.4595, 1.4789, 1.4960, 1.5128, 1.5292, 1.5473, 1.5678]),
    (4, 9, [1.5358, 1.5619, 1.5843, 1.6031, 1.6236, 1.6440, 1.6656]),
    (7, 15, [1.5890, 1.6088, 1.6337, 1.6520, 1.6728, 1.6934, 1.7171]),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rest {
    /// λ on the real axis.
    pub lambda: f64,
    pub dim: f64,
    /// The target lies outside what this bulb offers.
    pub clamped: bool,
}

/// The point on the real axis of bulb p/q with dim J = target, or the nearest. None for other bulbs.
pub fn rest_point(p: u32, q: u32, target: f64) -> Option<Rest> {
    let d = &DIMENSION.iter().find(|x| (x.0, x.1) == (p, q))?.2;
    let last = d.len() - 1;
    if target <= d[0] {
        return Some(Rest { lambda: COLUMNS[0], dim: d[0], clamped: target < d[0] });
    }
    if target >= d[last] {
        return Some(Rest { lambda: COLUMNS[last], dim: d[last], clamped: target > d[last] });
    }
    let i = (0..last).find(|&i| d[i + 1] >= target)?;
    let k = (target - d[i]) / (d[i + 1] - d[i]);
    Some(Rest { lambda: COLUMNS[i] + k * (COLUMNS[i + 1] - COLUMNS[i]), dim: target, clamped: false })
}
