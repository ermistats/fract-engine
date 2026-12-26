//! How much of a reference orbit a picture may skip.
//!
//! While |δ| < ε·|2Z_k| a perturbation step δ ← 2Zδ + δ² is linear to that accuracy, and since c does not
//! vary across the picture there is no other term. If it holds for every pixel up to step k₀, all of those
//! steps are one multiplication, δ_k₀ = A·δ₀ with A = Π 2Z_k, and |A|·|δ₀| ≈ ε at any depth: 1e−200 has met
//! 1e+194 here, in logarithms, before a shader sees a number.
use crate::complex::{C, TAU, abs};

/// The product A up to a step.
#[derive(Clone, Copy, Debug)]
pub struct Skipped {
    pub steps: usize,
    pub log2: f64,
    pub arg: f64,
}

pub struct SkipTable {
    products: Vec<(f64, f64)>,
    /// log₂ of the largest offset for which steps 0…k−1 are all linear; never increases with k.
    limits: Vec<f64>,
}

impl SkipTable {
    pub fn new(orbit: &[C], eps: f64) -> Self {
        let (mut products, mut limits) = (Vec::with_capacity(orbit.len()), Vec::with_capacity(orbit.len()));
        let (mut a, mut arg, mut limit) = (0.0, 0.0, f64::INFINITY);
        for z in orbit {
            products.push((a, arg));
            limits.push(limit);
            let m = (2.0 * abs(*z)).log2();
            limit = limit.min(eps.log2() + m - a);
            a += m;
            arg = (arg + z[1].atan2(z[0])) % TAU;
        }
        SkipTable { products, limits }
    }
    /// The last step that every offset up to 2^log2_r reaches linearly. One is always left to iterate.
    pub fn at(&self, log2_r: f64) -> Skipped {
        let linear = self.limits.partition_point(|l| *l > log2_r);
        let steps = linear.saturating_sub(1).min(self.limits.len().saturating_sub(2));
        let (log2, arg) = self.products[steps];
        Skipped { steps, log2, arg }
    }
}
