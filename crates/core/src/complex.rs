//! Complex numbers as `[re, im]`.

pub type C = [f64; 2];
pub use std::f64::consts::TAU;

pub fn mul(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}
pub fn abs(a: C) -> f64 {
    a[0].hypot(a[1])
}
/// Principal square root: Re > 0, or Re = 0 and Im ≥ 0. The larger component is computed first and the
/// other follows from 2·re·im = b, so nothing cancels.
pub fn csqrt(a: f64, b: f64) -> C {
    let q = a * a + b * b;
    let m = if q > 1e-280 && q < 1e280 { q.sqrt() } else { a.hypot(b) };
    if m == 0.0 {
        return [0.0, 0.0];
    }
    let r = ((m + a.abs()) / 2.0).sqrt();
    let s = b.abs() / (2.0 * r);
    match (a >= 0.0, b < 0.0) {
        (true, neg) => [r, if neg { -s } else { s }],
        (false, true) => [s, if s == 0.0 { r } else { -r }],
        (false, false) => [s, r],
    }
}
/// Whether z is the principal one of ±z.
pub fn is_principal(z: C) -> bool {
    z[0] > 0.0 || (z[0] == 0.0 && z[1] >= 0.0)
}
/// z² + c.
pub fn step(z: C, c: C) -> C {
    [z[0] * z[0] - z[1] * z[1] + c[0], 2.0 * z[0] * z[1] + c[1]]
}
