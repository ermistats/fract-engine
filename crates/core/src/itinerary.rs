//! Symbolic dynamics on J(z² + c): bit k of a point's itinerary says which half-plane fᵏ(z) lies in.
//! `encode` composes the inverse branches ±√(z − c), `decode` iterates forward. Forward loses
//! log₂|2zₖ| bits a step, so N symbols need about log₂|(fᴺ)′(z)| bits.
use crate::complex::{C, abs, csqrt, is_principal, mul, step};
use crate::fixed::FixC;
use num_bigint::{BigInt, Sign};

/// The fixed point of larger multiplier, on J for every c.
pub fn beta(c: C) -> C {
    let [sr, si] = csqrt(1.0 - 4.0 * c[0], -4.0 * c[1]);
    let (a, b) = ([(1.0 + sr) / 2.0, si / 2.0], [(1.0 - sr) / 2.0, -si / 2.0]);
    if abs(a) >= abs(b) { a } else { b }
}

/// Orbit z₀ … z_N of the encoded point, pulled back from its end, which halves errors.
pub fn encoded_orbit(bits: &[u8], c: C) -> Vec<C> {
    let mut z = vec![beta(c); bits.len() + 1];
    for k in (0..bits.len()).rev() {
        let [a, b] = csqrt(z[k + 1][0] - c[0], z[k + 1][1] - c[1]);
        z[k] = if bits[k] != 0 { [-a, -b] } else { [a, b] };
    }
    z
}

/// log₂|(fᵏ)′(z₀)| for k = 0 … N.
pub fn depth_profile(bits: &[u8], c: C) -> Vec<f64> {
    let mut depth = 0.0;
    let mut out = vec![0.0];
    for z in &encoded_orbit(bits, c)[..bits.len()] {
        depth += (2.0 * abs(*z)).log2();
        out.push(depth);
    }
    out
}

/// Fraction bits needed to decode every symbol again.
pub fn precision_for(bits: &[u8], c: C, guard: u32) -> u32 {
    depth_profile(bits, c).into_iter().fold(0.0, f64::max).ceil() as u32 + guard
}

pub fn encode(bits: &[u8], c: C, precision: u32) -> FixC {
    let cf = FixC::new(c, precision);
    bits.iter().rev().fold(FixC::new(beta(c), precision), |z, &b| z.pull(&cf, b != 0))
}

/// Up to n symbols, fewer if the orbit leaves J for good.
pub fn decode(z: &FixC, c: C, n: usize) -> Vec<u8> {
    let cf = FixC::new(c, z.bits);
    let far = BigInt::from(1) << (z.bits + 3);
    let mut z = z.clone();
    let mut out = Vec::new();
    for _ in 0..n {
        if z.re.magnitude() > far.magnitude() || z.im.magnitude() > far.magnitude() {
            break;
        }
        let principal = z.re.sign() == Sign::Plus || (z.re.sign() == Sign::NoSign && z.im.sign() != Sign::Minus);
        out.push(u8::from(!principal));
        z = z.sqr_add(&cf);
    }
    out
}

#[derive(Clone, Debug)]
pub struct PeriodicPoint {
    pub z: C,
    pub period: usize,
    /// (fᵖ)′(z): J is asymptotically invariant under z* + δ → z* + Λδ.
    pub multiplier: C,
    pub residual: f64,
    pub word: Vec<u8>,
}

/// Shortest word whose repetition gives `word`.
pub fn primitive_word(word: &[u8]) -> &[u8] {
    let n = word.len();
    (1..n).find(|&p| n % p == 0 && word.iter().enumerate().all(|(i, b)| *b == word[i % p])).map_or(word, |p| &word[..p])
}

/// The repelling point with itinerary word^∞: pull back until it settles, then Newton on fᵖ(z) − z. The
/// half-planes are no Markov partition, so it may take m readings of the word to close; the period is
/// then m times as long. None when nothing closes within 16.
pub fn periodic_point(word: &[u8], c: C) -> Option<PeriodicPoint> {
    let base = primitive_word(word);
    let pull = |z: C| {
        base.iter().rev().fold(z, |x, &b| {
            let [p, q] = csqrt(x[0] - c[0], x[1] - c[1]);
            if b != 0 { [-p, -q] } else { [p, q] }
        })
    };
    let mut z = (0..2000).fold(beta(c), |z, _| pull(z));
    let mut y = z;
    let m = (1..16).find(|_| {
        y = pull(y);
        (y[0] - z[0]).hypot(y[1] - z[1]) < 1e-12
    })?;
    let word = base.repeat(m);
    let period = word.len();
    let (mut multiplier, mut residual) = ([1.0, 0.0], f64::INFINITY);
    for _ in 0..8 {
        let mut y = z;
        multiplier = [1.0, 0.0];
        for _ in 0..period {
            multiplier = mul(multiplier, [2.0 * y[0], 2.0 * y[1]]);
            y = step(y, c);
        }
        let e = [y[0] - z[0], y[1] - z[1]];
        residual = abs(e);
        if residual < 1e-15 * abs(multiplier) {
            break;
        }
        let d = [multiplier[0] - 1.0, multiplier[1]];
        let m = d[0] * d[0] + d[1] * d[1];
        z = [z[0] - (e[0] * d[0] + e[1] * d[1]) / m, z[1] - (e[1] * d[0] - e[0] * d[1]) / m];
    }
    if !(residual < 1e-9 && abs(multiplier) > 1.0) {
        return None;
    }
    // the polished point must still spell the word
    let mut y = z;
    for &b in &word {
        if u8::from(!is_principal(y)) != b && y[0].abs() > 1e-9 {
            return None;
        }
        y = step(y, c);
    }
    Some(PeriodicPoint { z, period, multiplier, residual, word })
}

/// The same point to `precision` bits: every reading of the word divides the error by |Λ|.
pub fn refine_periodic(p: &PeriodicPoint, c: C, precision: u32) -> FixC {
    let cf = FixC::new(c, precision);
    let readings = (f64::from(precision) / abs(p.multiplier).log2()).ceil() as usize;
    (0..readings).fold(FixC::new(p.z, precision), |z, _| p.word.iter().rev().fold(z, |z, &b| z.pull(&cf, b != 0)))
}
