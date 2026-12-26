//! dim J by a scale-cut cover, and the inverse problem: c on a ray with a given dimension.
//!
//! For expanding f, dim J is the s at which Σ|(fⁿ)′(y)|⁻ˢ over preimages neither grows nor shrinks. The
//! tree is cut by scale, |(fⁿ)′| > T, not by depth, because near α branches hardly contract. Robust and
//! cheap, off by up to a few hundredths; `pressure` is the precise one.
use crate::complex::{C, csqrt};
use crate::itinerary::beta;
use crate::pressure::{Options, enclose_dimension};
use crate::rotation::c_from_multiplier;
use std::f64::consts::LN_2;

const MAX_DEPTH: u32 = 20_000;

/// log|(fⁿ)′| at the first passage of every inverse branch over 2ᵗ, for t = t1 … t2.
fn covers(c: C, t1: i32, t2: i32, max_nodes: usize) -> Option<Vec<Vec<f64>>> {
    let count = (t2 - t1 + 1) as usize;
    let mut out = vec![Vec::new(); count];
    let b = beta(c);
    // depth first from −β, whose tree never returns to itself: point, log-derivative, depth, covers passed
    let mut stack: Vec<(C, f64, u32, usize)> = vec![([-b[0], -b[1]], 0.0, 0, 0)];
    let mut nodes = 0;
    while let Some((z, l, depth, mut k)) = stack.pop() {
        nodes += 1;
        if nodes > max_nodes {
            return None;
        }
        let [u, v] = csqrt(z[0] - c[0], z[1] - c[1]);
        let m = u.hypot(v);
        if m == 0.0 {
            return None;
        }
        let l = l + (2.0 * m).ln();
        // both children have the same |derivative|; the weight 2 cancels in the slope
        while k < count && l > f64::from(t1 + k as i32) * LN_2 {
            out[k].push(l);
            k += 1;
        }
        if k == count {
            continue;
        }
        if depth + 1 > MAX_DEPTH {
            return None;
        }
        stack.push(([u, v], l, depth + 1, k));
        stack.push(([-u, -v], l, depth + 1, k));
    }
    Some(out)
}

/// dim J(c) from covers at scales 2^t1 … 2^t2; NaN when they do not close within the budget.
pub fn cover_dimension(c: C, t1: i32, t2: i32, max_nodes: usize) -> f64 {
    let Some(cov) = covers(c, t1, t2, max_nodes) else { return f64::NAN };
    let mid = (cov.len() - 1) as f64 / 2.0;
    // the slope of log Σ against the octave, zero at s = dim: Newton, bisection as a safeguard
    let (mut lo, mut hi, mut s) = (0.0, 2.05, 1.2);
    for _ in 0..60 {
        let (mut f, mut d) = (0.0, 0.0);
        for (k, logs) in cov.iter().enumerate() {
            let (sum, der) = logs.iter().fold((0.0, 0.0), |(a, b), l| {
                let e = (-s * l).exp();
                (a + e, b - l * e)
            });
            f += (k as f64 - mid) * f64::ln(sum);
            d += (k as f64 - mid) * der / sum;
        }
        if f > 0.0 { lo = s } else { hi = s }
        let mut n = s - f / d;
        if !(n > lo && n < hi) {
            n = (lo + hi) / 2.0;
        }
        let done = (n - s).abs() < 1e-10;
        s = n;
        if done {
            break;
        }
    }
    s
}

/// Ruelle's expansion for small |c|.
pub fn ruelle(c: C) -> f64 {
    1.0 + (c[0] * c[0] + c[1] * c[1]) / (4.0 * LN_2)
}

/// Whether the critical orbit stays bounded, i.e. numerically J is connected.
pub fn is_connected(c: C, iter: usize) -> bool {
    let mut z = [0.0, 0.0];
    (0..iter).all(|_| {
        z = crate::complex::step(z, c);
        z[0] * z[0] + z[1] * z[1] <= 4.0
    })
}

#[derive(Clone, Copy, Debug)]
pub struct Lock {
    /// |f′(α)|, the radius along the ray.
    pub r: f64,
    pub c: C,
    /// Measured at c, not the target copied back.
    pub dim: f64,
    pub connected: bool,
    /// No set on this ray has the target's dimension: this is the closest one found.
    pub clamped: bool,
    /// The operator did not settle; `dim` comes from a cover.
    pub approximate: bool,
}

/// dim J along the ray ρ = turns, coarsely.
#[derive(Clone, Debug)]
pub struct RayProfile {
    pub turns: f64,
    pub r: Vec<f64>,
    pub dim: Vec<f64>,
}

const LOCK_TOL: f64 = 1e-3;

pub fn scan_ray(turns: f64) -> RayProfile {
    // r = 1 itself is parabolic and left out
    let r: Vec<f64> = (0..40).map(|i| 1.012 * f64::powf(1.9 / 1.012, f64::from(i) / 39.0)).collect();
    let dim = crate::parallel::map(r.len(), |i| cover_dimension(c_from_multiplier(turns, r[i]), 5, 10, 1_000_000));
    RayProfile { turns, r, dim }
}

/// Good to about 0.001; NaN next to parabolic parameters.
fn precise(c: C, guess: f64) -> f64 {
    enclose_dimension(c, &Options { spacing: 0.2, guess, tests: 0, max_points: 12_000, max_work: 1e7 }).dim
}
/// About 2^21 pieces: always an answer, off by up to a few hundredths.
fn by_cover(c: C, expected: f64) -> f64 {
    let t2 = (21.0 / expected.max(0.5)).floor().clamp(8.0, 40.0) as i32;
    cover_dimension(c, (t2 - 7).max(4), t2, 12_000_000)
}
pub fn measure_dimension(c: C, expected: f64) -> f64 {
    let dim = precise(c, expected);
    if dim.is_finite() { dim } else { by_cover(c, expected) }
}

#[derive(Clone, Copy)]
struct Measured {
    r: f64,
    dim: f64,
    approximate: bool,
}

/// All parameters on the ray with dim J = target, in order of r: outwards the dimension climbs through
/// the limb, peaks near the edge of the Mandelbrot set and falls to 0, so there is typically one
/// connected solution and one Cantor set. The coarse cover finds the crossings, a secant search on the
/// precise measurement does the rest.
pub fn lock_dimension(target: f64, profile: &RayProfile) -> Vec<Lock> {
    let (turns, grid, d) = (profile.turns, &profile.r, &profile.dim);
    let make = |m: Measured, clamped| {
        let c = c_from_multiplier(turns, m.r);
        Lock { r: m.r, c, dim: m.dim, connected: is_connected(c, 20_000), clamped, approximate: m.approximate }
    };
    let (mut out, mut near): (Vec<Lock>, Vec<Measured>) = Default::default();
    // the coarse curve runs a few hundredths low: near its peak, start from just below it
    let level = target.min(d.iter().copied().fold(f64::NEG_INFINITY, f64::max) - 0.02);
    let crossings: Vec<usize> = (1..grid.len()).filter(|&i| (d[i - 1] - level) * (d[i] - level) <= 0.0).collect();
    // each crossing is a search of its own
    let found = crate::parallel::map(crossings.len(), |k| {
        let i = crossings[k];
        let (a, b) = (grid[i - 1], grid[i]);
        let reach = b - a;
        // where the operator failed to settle twice it will again: stay with the cover
        let mut failed = 0;
        let mut measure = |r: f64| {
            let c = c_from_multiplier(turns, r);
            let v = if failed < 2 { precise(c, target) } else { f64::NAN };
            if v.is_finite() {
                return Measured { r, dim: v, approximate: false };
            }
            failed += 1;
            Measured { r, dim: by_cover(c, target), approximate: true }
        };
        let mut at = measure(a + reach * (level - d[i - 1]) / (d[i] - d[i - 1]));
        let mut slope = (d[i] - d[i - 1]) / reach;
        let mut best = at;
        for _ in 0..5 {
            if (best.dim - target).abs() <= LOCK_TOL {
                break;
            }
            let step = ((target - at.dim) / slope).clamp(-reach, reach);
            let next = measure((at.r + step).min(b + 2.0 * reach).max(a - 2.0 * reach).max(grid[0]));
            if !next.dim.is_finite() || next.r == at.r {
                break;
            }
            let m = (next.dim - at.dim) / (next.r - at.r);
            if m.is_finite() && m * slope > 0.0 {
                slope = m;
            }
            at = next;
            if (at.dim - target).abs() < (best.dim - target).abs() {
                best = at;
            }
        }
        best
    });
    for best in found {
        // further off than this it is no solution: the coarse curve crossed the target, the set does not
        if (best.dim - target).abs() > 0.02 {
            near.push(best);
        } else if !out.iter().any(|o| (o.r - best.r).abs() < 0.01) {
            out.push(make(best, false));
        }
    }
    if !out.is_empty() {
        return out;
    }
    let off = |x: f64| if x.is_finite() { (x - target).abs() } else { f64::INFINITY };
    let k = (0..d.len()).min_by(|&i, &j| off(d[i]).total_cmp(&off(d[j]))).unwrap_or(0);
    let c = c_from_multiplier(turns, grid[k]);
    let v = precise(c, target);
    near.push(Measured { r: grid[k], dim: if v.is_finite() { v } else { by_cover(c, target) }, approximate: !v.is_finite() });
    near.sort_by(|a, b| off(a.dim).total_cmp(&off(b.dim)));
    vec![make(near[0], true)]
}
