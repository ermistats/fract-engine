//! Arbitrary-precision fixed point: an integer v stands for v / 2^bits.
use crate::complex::C;
use num_bigint::{BigInt, BigUint, Sign};

#[derive(Clone, Debug)]
pub struct FixC {
    pub re: BigInt,
    pub im: BigInt,
    pub bits: u32,
}

/// Exact, except that bits below 2^−bits are truncated.
pub fn to_fixed(x: f64, bits: u32) -> BigInt {
    assert!(x.is_finite(), "not finite");
    let raw = x.to_bits();
    let e = ((raw >> 52) & 0x7ff) as i64;
    let frac = raw & ((1 << 52) - 1);
    let (m, e) = if e == 0 { (frac, -1074) } else { (frac | 1 << 52, e - 1075) };
    let s = e + i64::from(bits);
    let mag = if s >= 0 { BigUint::from(m) << s as u64 } else if s > -64 { BigUint::from(m >> -s) } else { BigUint::ZERO };
    BigInt::from_biguint(if x < 0.0 { Sign::Minus } else { Sign::Plus }, mag)
}

/// x · 2^e without passing through an over- or underflowing power.
fn ldexp(x: f64, e: i64) -> f64 {
    let e = e.clamp(-4000, 4000) as i32;
    let h = e / 2;
    let q = h / 2;
    x * 2f64.powi(q) * 2f64.powi(h - q) * 2f64.powi((e - h) / 2) * 2f64.powi(e - h - (e - h) / 2)
}

pub fn to_f64(v: &BigInt, bits: u32) -> f64 {
    let mag = v.magnitude();
    let drop = mag.bits().saturating_sub(64);
    let top = (mag >> drop).iter_u64_digits().next().unwrap_or(0);
    let x = ldexp(top as f64, drop as i64 - i64::from(bits));
    if v.sign() == Sign::Minus { -x } else { x }
}

impl FixC {
    pub fn zero(bits: u32) -> Self {
        FixC { re: BigInt::ZERO, im: BigInt::ZERO, bits }
    }
    pub fn new(z: C, bits: u32) -> Self {
        FixC { re: to_fixed(z[0], bits), im: to_fixed(z[1], bits), bits }
    }
    pub fn to_f64(&self) -> C {
        [to_f64(&self.re, self.bits), to_f64(&self.im, self.bits)]
    }
    /// z² + c.
    pub fn sqr_add(&self, c: &FixC) -> FixC {
        FixC {
            re: ((&self.re * &self.re - &self.im * &self.im) >> self.bits) + &c.re,
            im: ((&self.re * &self.im) >> (self.bits - 1)) + &c.im,
            bits: self.bits,
        }
    }
    /// ±√(z − c), the principal one unless `minus`.
    pub fn pull(&self, c: &FixC, minus: bool) -> FixC {
        let r = sqrt(&(&self.re - &c.re), &(&self.im - &c.im), self.bits);
        if minus { FixC { re: -r.re, im: -r.im, bits: r.bits } } else { r }
    }
}

/// Principal square root, the same half-plane as `csqrt`.
pub fn sqrt(re: &BigInt, im: &BigInt, bits: u32) -> FixC {
    let (a, b) = (re.magnitude(), im.magnitude());
    let m = (a * a + b * b).sqrt();
    if m == BigUint::ZERO {
        return FixC::zero(bits);
    }
    let r = ((m + a) << (bits - 1)).sqrt();
    let s = (b << (bits - 1)) / &r;
    let neg = im.sign() == Sign::Minus;
    let (r, s) = (BigInt::from(r), BigInt::from(s));
    let (re, im) = match (re.sign() != Sign::Minus, neg) {
        (true, neg) => (r, if neg { -s } else { s }),
        (false, true) => if s == BigInt::ZERO { (s, r) } else { (s, -r) },
        (false, false) => (s, r),
    };
    FixC { re, im, bits }
}

/// Decimal string with `digits` fractional digits, truncated.
pub fn to_decimal(v: &BigInt, bits: u32, digits: usize) -> String {
    let a = v.magnitude();
    let int = a >> bits;
    let frac = ((a - (&int << bits)) * BigUint::from(10u32).pow(digits as u32)) >> bits;
    format!("{}{int}.{:0>digits$}", if v.sign() == Sign::Minus { "-" } else { "" }, frac.to_string())
}
