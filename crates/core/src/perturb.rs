//! Deep zoom by perturbation at a fixed c. A pixel is its offset δ from a reference orbit Z, which is
//! computed in arbitrary precision: δ ← 2Zδ + δ². While |δ| is small the δ² can go, and blocks of 2ʲ
//! steps are one multiplication. When a pixel comes closer to 0 than its own offset it restarts on the
//! critical orbit.
use crate::complex::C;
use crate::fixed::FixC;

/// |z|² at which an orbit has escaped.
pub const BAILOUT: f64 = 65536.0;
/// Offsets and derivatives stay inside f64's exponents down to this pixel size.
pub const MIN_SCALE: f64 = 1e-285;
/// Relative error allowed when a step drops δ².
const EPS: f64 = 1.0 / (1u64 << 46) as f64;

#[derive(Clone, Copy, Debug, Default)]
pub struct OrbitSample {
    pub n: u32,
    pub escaped: bool,
    /// Fell into an attracting cycle.
    pub interior: bool,
    /// |z|² at the end.
    pub m2: f64,
    /// log|dz/dz₀|.
    pub logdz: f64,
    /// Distance estimate |z| log|z| / |dz|, 0 unless escaped.
    pub de: f64,
    /// min |z|² along the orbit.
    pub trap: f64,
}

/// δ ← a·δ over 2ʲ steps, valid while |δ| < r.
#[derive(Clone, Copy, Debug)]
struct Block {
    a: C,
    r: f64,
}

/// A reference orbit with its linear blocks; levels[j] holds blocks of 2ʲ steps.
pub struct Reference {
    pub z: Vec<C>,
    levels: Vec<Vec<Block>>,
}

impl Reference {
    pub fn new(z0: &FixC, c: C, max_iter: u32) -> Self {
        let cf = FixC::new(c, z0.bits);
        let mut z = z0.clone();
        let mut orbit = Vec::new();
        for _ in 0..=max_iter {
            let p = z.to_f64();
            orbit.push(p);
            if p[0] * p[0] + p[1] * p[1] > BAILOUT {
                break;
            }
            z = z.sqr_add(&cf);
        }
        let n = orbit.len() - 1;
        let mut levels: Vec<Vec<Block>> = vec![
            orbit[..n]
                .iter()
                .map(|z| {
                    let a = [2.0 * z[0], 2.0 * z[1]];
                    Block { a, r: EPS * a[0].hypot(a[1]) }
                })
                .collect(),
        ];
        while levels[levels.len() - 1].len() > 1 {
            let next = levels[levels.len() - 1]
                .chunks_exact(2)
                .map(|p| {
                    let a = crate::complex::mul(p[0].a, p[1].a);
                    let a1 = p[0].a[0].hypot(p[0].a[1]);
                    let ok = a1 > 0.0 && a[0].is_finite() && a[1].is_finite();
                    Block { a, r: if ok { p[0].r.min(p[1].r / a1) } else { 0.0 } }
                })
                .collect();
            levels.push(next);
        }
        Reference { z: orbit, levels }
    }
    pub fn steps(&self) -> usize {
        self.z.len() - 1
    }
    /// The blocks as (a, r), level after level, and where each level starts: for other devices.
    pub fn flat_blocks(&self) -> (Vec<[f64; 3]>, Vec<i32>) {
        let mut first = vec![0];
        let mut out = Vec::new();
        for level in &self.levels {
            out.extend(level.iter().map(|b| [b.a[0], b.a[1], b.r]));
            first.push(out.len() as i32);
        }
        (out, first)
    }
}

pub struct DeepJulia {
    pub c: C,
    pub max_iter: u32,
    pub main: Reference,
    pub critical: Reference,
    /// Use the linear blocks: on short orbits they cost more than they save.
    pub accelerate: bool,
}

impl DeepJulia {
    pub fn new(c: C, centre: &FixC, max_iter: u32) -> Self {
        let main = Reference::new(centre, c, max_iter);
        // the critical orbit is O(1) until it escapes: 128 bits are ample
        let critical = Reference::new(&FixC::zero(128), c, max_iter);
        let accelerate = main.steps().max(critical.steps()) > 128;
        DeepJulia { c, max_iter, main, critical, accelerate }
    }
    /// Steps of the centre's orbit before it escapes.
    pub fn length(&self) -> usize {
        self.main.steps()
    }

    /// Follow the pixel at centre + (dx, dy).
    pub fn sample(&self, mut dx: f64, mut dy: f64) -> OrbitSample {
        let (mut on, mut m, mut n) = (&self.main, 0usize, 0u32);
        let (mut ddr, mut ddi) = (1.0f64, 0.0f64);
        let (mut zr, mut zi) = (on.z[0][0] + dx, on.z[0][1] + dy);
        let mut m2 = zr * zr + zi * zi;
        let mut trap = m2;
        let (mut escaped, mut interior) = (false, false);
        while n < self.max_iter {
            if self.accelerate && m < on.steps() {
                // the longest block that starts here and still covers this offset
                let ad = dx.hypot(dy);
                let top = on.levels.len() - 1;
                let first = if m == 0 { top } else { top.min(m.trailing_zeros() as usize) };
                let block = (0..=first).rev().find_map(|j| {
                    let b = on.levels[j].get(m >> j)?;
                    (ad < b.r && n + (1 << j) <= self.max_iter).then_some((j, b.a))
                });
                if let Some((j, a)) = block {
                    (dx, dy) = (a[0] * dx - a[1] * dy, a[0] * dy + a[1] * dx);
                    (ddr, ddi) = (a[0] * ddr - a[1] * ddi, a[0] * ddi + a[1] * ddr);
                    m += 1 << j;
                    n += 1 << j;
                    (zr, zi) = (on.z[m][0] + dx, on.z[m][1] + dy);
                    m2 = zr * zr + zi * zi;
                    trap = trap.min(m2);
                    if m2 > BAILOUT {
                        escaped = true;
                        break;
                    }
                    continue;
                }
            }
            let (tr, ti) = (2.0 * on.z[m][0] + dx, 2.0 * on.z[m][1] + dy);
            (dx, dy) = (tr * dx - ti * dy, tr * dy + ti * dx);
            (ddr, ddi) = (2.0 * (zr * ddr - zi * ddi), 2.0 * (zr * ddi + zi * ddr));
            m += 1;
            n += 1;
            (zr, zi) = (on.z[m][0] + dx, on.z[m][1] + dy);
            m2 = zr * zr + zi * zi;
            trap = trap.min(m2);
            if m2 > BAILOUT {
                escaped = true;
                break;
            }
            if ddr * ddr + ddi * ddi < 1e-60 {
                interior = true;
                break;
            }
            if m2 < dx * dx + dy * dy || m == on.steps() {
                (dx, dy, on, m) = (zr, zi, &self.critical, 0);
            }
        }
        let ad = ddr.hypot(ddi);
        OrbitSample {
            n,
            escaped,
            interior: interior || (!escaped && ad < 1.0),
            m2,
            logdz: ad.ln(),
            de: if escaped { 0.5 * m2.sqrt() * m2.ln() / ad } else { 0.0 },
            trap,
        }
    }
}

/// The same pixel with every step in full precision: slow, the ground truth.
pub fn sample_exact(c: C, z0: &FixC, max_iter: u32, bailout: f64) -> OrbitSample {
    let cf = FixC::new(c, z0.bits);
    let mut z = z0.clone();
    let (mut dr, mut di, mut m2) = (1.0f64, 0.0f64, 0.0);
    for n in 0..=max_iter {
        let [x, y] = z.to_f64();
        m2 = x * x + y * y;
        if n > 0 && m2 > bailout {
            let ad = dr.hypot(di);
            return OrbitSample { n, escaped: true, m2, logdz: ad.ln(), de: 0.5 * m2.sqrt() * m2.ln() / ad, ..Default::default() };
        }
        if n < max_iter {
            (dr, di) = (2.0 * (x * dr - y * di), 2.0 * (x * di + y * dr));
            z = z.sqr_add(&cf);
        }
    }
    OrbitSample { n: max_iter, m2, ..Default::default() }
}
