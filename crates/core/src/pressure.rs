//! Hausdorff dimension of J(z² + c) from the transfer operator, with bounds.
//!
//! ```text
//! (L_s φ)(x) = Σ_{y² + c = x} |2y|⁻ˢ φ(y)
//! ```
//!
//! has a positive eigenfunction, and dim J is the s at which its eigenvalue is 1 (Bowen, Ruelle).
//!
//! **Solving.** φ and the gradient of log φ are kept on a net of points of J; between them log φ is
//! linear, so the error is second order in the spacing. φ is steep near the critical orbit, where
//! preimages nearly coincide, so the spacing is a share of the distance to that orbit.
//!
//! **Bounds.** For any positive φ bounded above and below, L_sᵐφ ≤ φ on J implies dim J ≤ s, and ≥
//! implies ≥. `hi` is an s at which that was checked with the φ solved for there, and `lo` likewise, at
//! points of J off the net. A finite sample in f64: a numerical enclosure, not a proof.
use crate::complex::{C, csqrt};
use crate::itinerary::beta;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Clone, Copy, Debug)]
pub struct Enclosure {
    pub dim: f64,
    /// L_sᵐφ ≥ φ was found at lo and ≤ φ at hi, at every tested point.
    pub lo: f64,
    pub hi: f64,
    pub points: usize,
    pub tested: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Net spacing as a share of the distance to the critical orbit. Halving it divides the error by 4.
    pub spacing: f64,
    pub guess: f64,
    /// Points the bounds are tested at; 0 for the estimate alone.
    pub tests: usize,
    /// Give up past this many points, or points × applications of L: f is hardly expanding.
    pub max_points: usize,
    pub max_work: f64,
}
impl Default for Options {
    fn default() -> Self {
        Options { spacing: 0.1, guess: 1.3, tests: 4000, max_points: 150_000, max_work: 4e8 }
    }
}

/// Applications of L in the bounds; each averages the interpolation error over twice as many points.
const DEPTH: usize = 4;
const LEAVES: usize = 1 << DEPTH;
const CRITICAL: usize = 400;

/// Multiply-mix hash: the keys are small integers and the map is the solver's hot spot.
#[derive(Default)]
struct Mix(u64);
impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.write_u32(u32::from(*b));
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(x)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_i32(&mut self, x: i32) {
        self.write_u32(x as u32);
    }
}
type Cells = HashMap<(i32, i32, i32), u32, BuildHasherDefault<Mix>>;

/// One point of J per cell; cells halve in size as they approach the critical orbit.
struct Net {
    points: Vec<C>,
    /// Points of J that fell into a cell already taken.
    spare: Vec<C>,
    cells: Cells,
    post: Vec<C>,
    spacing: f64,
}

impl Net {
    fn new(c: C, spacing: f64, max: usize) -> Self {
        // the critical orbit, up to where it escapes or keeps coming back to the same places
        let mut post: Vec<C> = Vec::new();
        let (mut z, mut old) = (c, 0);
        for _ in 0..CRITICAL {
            if old >= 40 || z[0] * z[0] + z[1] * z[1] >= 16.0 {
                break;
            }
            if post.iter().any(|p| (p[0] - z[0]).hypot(p[1] - z[1]) < 1e-4) {
                old += 1;
            } else {
                post.push(z);
                old = 0;
            }
            z = crate::complex::step(z, c);
        }
        let mut net = Net { points: Vec::new(), spare: Vec::new(), cells: Cells::default(), post, spacing };
        net.add(beta(c));
        // breadth first over preimages. A cell shows only its first point's preimages, which can leave
        // gaps: the spare points' own are offered too
        let (mut k, mut j) = (0, 0);
        while (k < net.points.len() || j < net.spare.len()) && net.points.len() <= max {
            let own = k < net.points.len();
            let z = if own { net.points[k] } else { net.spare[j] };
            let [u, v] = csqrt(z[0] - c[0], z[1] - c[1]);
            if own { k += 1 } else { j += 1 }
            for y in [[u, v], [-u, -v]] {
                if !net.add(y) && own {
                    net.spare.push(y);
                }
            }
        }
        net
    }
    fn level(&self, z: C) -> i32 {
        let d = self.post.iter().fold(1.0f64, |d, p| d.min((p[0] - z[0]).powi(2) + (p[1] - z[1]).powi(2)));
        ((self.spacing * d.sqrt()).log2().floor() as i32).max(-30)
    }
    fn cell(level: i32, z: C) -> (i32, i32, i32) {
        let h = f64::from(level).exp2();
        (level, (z[0] / h).floor() as i32, (z[1] / h).floor() as i32)
    }
    fn add(&mut self, z: C) -> bool {
        let id = self.points.len() as u32;
        match self.cells.entry(Self::cell(self.level(z), z)) {
            Entry::Occupied(_) => false,
            Entry::Vacant(cell) => {
                cell.insert(id);
                self.points.push(z);
                true
            }
        }
    }
    /// A nearest net point, among the cells around z at the sizes that occur there.
    fn near(&self, z: C) -> Link {
        let at = self.level(z);
        let far = |k: usize| (self.points[k][0] - z[0]).powi(2) + (self.points[k][1] - z[1]).powi(2);
        let mut best: Option<(f64, usize)> = None;
        for r in 0..64i32 {
            for level in at - 1..=at + 1 {
                let (_, i0, j0) = Self::cell(level, z);
                for i in i0 - r..=i0 + r {
                    let edge = (i - i0).abs() == r;
                    for j in (j0 - r..=j0 + r).step_by(if edge { 1 } else { 2 * r as usize }) {
                        if let Some(&k) = self.cells.get(&(level, i, j)) {
                            let d = far(k as usize);
                            if best.is_none_or(|b| d < b.0) {
                                best = Some((d, k as usize));
                            }
                        }
                    }
                }
            }
            if best.is_some() && r > 0 {
                break;
            }
        }
        let k = best.map_or_else(|| (0..self.points.len()).min_by(|&a, &b| far(a).total_cmp(&far(b))).unwrap_or(0), |b| b.1);
        Link { to: k as u32, dx: z[0] - self.points[k][0], dy: z[1] - self.points[k][1] }
    }
}

/// A point as an offset from the net point next to it.
#[derive(Clone, Copy, Default)]
struct Link {
    to: u32,
    dx: f64,
    dy: f64,
}

/// φ at a net point and the complex gradient of log φ: φ(x) ≈ φ(xₖ) · exp Re(g · (x − xₖ)).
#[derive(Clone, Copy)]
struct Phi {
    v: f64,
    gx: f64,
    gy: f64,
}

/// √(x − c) at a net point, and log|2√(x − c)|.
#[derive(Clone, Copy)]
struct Root {
    p: f64,
    q: f64,
    log: f64,
}

/// exp, by its series where that is exact to 1e-14, nearly always here.
#[inline(always)]
fn exp(u: f64) -> f64 {
    if u.abs() < 0.02 {
        1.0 + u * (1.0 + u * (1.0 / 2.0 + u * (1.0 / 6.0 + u * (1.0 / 24.0 + u * (1.0 / 120.0 + u / 720.0)))))
    } else {
        u.exp()
    }
}

struct Eigenfunction {
    net: Net,
    steps: f64,
    links: Vec<[Link; 2]>,
    roots: Vec<Root>,
    /// |2√(x − c)|⁻ˢ for the s last used.
    weight: Vec<f64>,
    at: f64,
    phi: Vec<Phi>,
    next: Vec<Phi>,
}

impl Eigenfunction {
    fn new(c: C, net: Net) -> Self {
        let n = net.points.len();
        let roots: Vec<Root> = net
            .points
            .iter()
            .map(|z| {
                let [p, q] = csqrt(z[0] - c[0], z[1] - c[1]);
                Root { p, q, log: (2.0 * p.hypot(q)).ln() }
            })
            .collect();
        let links = roots.iter().map(|r| [net.near([r.p, r.q]), net.near([-r.p, -r.q])]).collect();
        let one = Phi { v: 1.0, gx: 0.0, gy: 0.0 };
        Eigenfunction { net, steps: 0.0, links, roots, weight: vec![0.0; n], at: f64::NAN, phi: vec![one; n], next: vec![one; n] }
    }

    /// φ ← L_s φ, normalised; the log of the growth.
    fn apply(&mut self, s: f64) -> f64 {
        if s != self.at {
            for (w, r) in self.weight.iter_mut().zip(&self.roots) {
                *w = (-s * r.log).exp();
            }
            self.at = s;
        }
        let (mut before, mut after) = (0.0, 0.0);
        let phi = &self.phi;
        for (i, out) in self.next.iter_mut().enumerate() {
            let Root { p, q, .. } = self.roots[i];
            let m = 1.0 / (2.0 * (p * p + q * q));
            let (mut sum, mut ax, mut ay) = (0.0, 0.0, 0.0);
            for (link, sign) in self.links[i].iter().zip([1.0, -1.0]) {
                let y = &phi[link.to as usize];
                let f = y.v * exp(y.gx * link.dx - y.gy * link.dy);
                // chain rule through y = ±√(x − c): dy/dx = 1/(2y)
                let (r, j) = (sign * f * p * m, -sign * f * q * m);
                sum += f;
                ax += y.gx * r - y.gy * j;
                ay += y.gx * j + y.gy * r;
            }
            // and the weight |2y|⁻ˢ itself: d log = −s·dx / (2y²)
            let (zr, zi) = (p * p - q * q, 2.0 * p * q);
            let mm = s / (2.0 * (zr * zr + zi * zi));
            *out = Phi { v: sum * self.weight[i], gx: ax / sum - zr * mm, gy: ay / sum + zi * mm };
            before += phi[i].v;
            after += out.v;
        }
        let scale = self.next.len() as f64 / after;
        for y in &mut self.next {
            y.v *= scale;
        }
        std::mem::swap(&mut self.phi, &mut self.next);
        self.steps += 1.0;
        (after / before).ln()
    }

    /// log of the leading eigenvalue. The iterates approach it geometrically, slowly where f barely
    /// expands, so their limit is extrapolated (Aitken). `settle` waits for φ itself instead.
    fn pressure(&mut self, s: f64, max_steps: f64, settle: bool) -> f64 {
        let mut a = self.apply(s);
        let mut b = self.apply(s);
        let (mut last, mut quiet) = (b, 0);
        while self.steps < max_steps {
            let c = self.apply(s);
            let d = c - b;
            let e = d - (b - a);
            let limit = if settle || e.abs() < 1e-15 { c } else { c - d * d / e };
            (a, b) = (b, c);
            quiet = if (limit - last).abs() < f64::max(1e-12, 1e-3 * limit.abs()) { quiet + 1 } else { 0 };
            last = limit;
            if quiet == 8 {
                return limit;
            }
        }
        f64::NAN
    }
    fn log_phi(&self, l: &Link) -> f64 {
        let y = &self.phi[l.to as usize];
        y.v.ln() + y.gx * l.dx - y.gy * l.dy
    }
}

/// A point of J with its preimages DEPTH steps back, and log|(fᵐ)′| at those.
struct Probe {
    here: Link,
    leaves: [(Link, f64); LEAVES],
}

fn probes(c: C, net: &Net, max: usize) -> Vec<Probe> {
    // the spare points lie all over J and never on the net
    let stride = ((net.spare.len() as f64 / max as f64).round() as usize).max(1);
    net.spare
        .iter()
        .step_by(stride)
        .map(|&x| {
            // a binary tree: the preimages of node k are 2k and 2k + 1
            let mut z = [([0.0; 2], 0.0); 2 * LEAVES];
            z[1].0 = x;
            for k in 1..LEAVES {
                let (y, log) = z[k];
                let [u, v] = csqrt(y[0] - c[0], y[1] - c[1]);
                let e = log + (2.0 * u.hypot(v)).ln();
                z[2 * k] = ([u, v], e);
                z[2 * k + 1] = ([-u, -v], e);
            }
            Probe { here: net.near(x), leaves: std::array::from_fn(|k| (net.near(z[LEAVES + k].0), z[LEAVES + k].1)) }
        })
        .collect()
}

/// Smallest and largest log (L_sᵐφ / φ) over the probes.
fn range(probes: &[Probe], phi: &Eigenfunction, s: f64) -> (f64, f64) {
    probes.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
        let sum: f64 = p.leaves.iter().map(|(l, log)| (phi.log_phi(l) - s * log).exp()).sum();
        let r = sum.ln() - phi.log_phi(&p.here);
        (lo.min(r), hi.max(r))
    })
}

/// dim_H J(z² + c) with bounds; NaN when f does not expand enough to settle.
pub fn enclose_dimension(c: C, o: &Options) -> Enclosure {
    let net = Net::new(c, o.spacing, o.max_points);
    let points = net.points.len();
    let none = Enclosure { dim: f64::NAN, lo: f64::NAN, hi: f64::NAN, points, tested: 0 };
    if points > o.max_points {
        return none;
    }
    let mut phi = Eigenfunction::new(c, net);
    let max_steps = f64::max(100.0, o.max_work / points as f64);
    let mut slope = 0.7;
    let mut s0 = o.guess;
    let mut p0 = phi.pressure(s0, max_steps, false);
    let mut s = s0 + (p0 / slope).clamp(-0.3, 0.3);
    let mut p = phi.pressure(s, max_steps, false);
    for _ in 0..20 {
        if !(p.abs() > 1e-11 && s != s0) {
            break;
        }
        // the pressure falls with s, by the Lyapunov exponent
        let m = (p0 - p) / (s - s0);
        if m > 0.02 {
            slope = m;
        }
        (s0, p0) = (s, p);
        s = (s + (p / slope).clamp(-0.3, 0.3)).clamp(0.01, 2.3);
        p = phi.pressure(s, max_steps, false);
    }
    if !(p.abs() < 1e-8) {
        return none;
    }
    if o.tests == 0 {
        return Enclosure { dim: s, ..none };
    }
    phi.pressure(s, max_steps, true);
    let probes = probes(c, &phi.net, o.tests);
    let (low, high) = range(&probes, &phi, s);
    // step away from s until the inequality holds at every point
    let mut bound = |sign: f64, excess: f64| {
        let mut d = 1.05 * excess.max(0.0) / (DEPTH as f64 * slope) + 1e-9;
        for _ in 0..12 {
            phi.steps = 0.0;
            if !phi.pressure(s + sign * d, max_steps, true).is_finite() {
                break;
            }
            let (a, b) = range(&probes, &phi, s + sign * d);
            if if sign > 0.0 { b <= 0.0 } else { a >= 0.0 } {
                return s + sign * d;
            }
            d *= 1.5;
        }
        f64::NAN
    };
    Enclosure { dim: s, lo: bound(-1.0, -low), hi: bound(1.0, high), points, tested: probes.len() }
}

/// The same for real c < −2 by an unrelated method: the Fredholm determinant of L_s from the periodic
/// points of f (Jenkinson and Pollicott 2002). The error falls faster than exponentially with the period.
pub fn determinant_dimension(c: f64, max_period: usize) -> f64 {
    assert!(c < -2.0, "needs a real c < −2");
    // log|(fⁿ)′| and 1/(1 − 1/(fⁿ)′) at every point of period n
    let cycles: Vec<Vec<(f64, f64)>> = (1..=max_period)
        .map(|n| {
            (0..1u32 << n)
                .map(|word| {
                    let x = (0..n * 80usize.div_ceil(n)).fold(1.0f64, |x, i| {
                        let y = (x - c).sqrt();
                        if word >> (i % n) & 1 == 1 { -y } else { y }
                    });
                    let (d, _) = (0..n).fold((1.0, x), |(d, x), _| (d * 2.0 * x, x * x + c));
                    (d.abs().ln(), 1.0 / (1.0 - 1.0 / d))
                })
                .collect()
        })
        .collect();
    let det = |s: f64| {
        let t: Vec<f64> = cycles.iter().map(|l| l.iter().map(|(log, k)| (-s * log).exp() * k).sum()).collect();
        let mut d = vec![1.0];
        for n in 1..=max_period {
            let q: f64 = (0..n).map(|k| t[k] * d[n - 1 - k]).sum();
            d.push(-q / n as f64);
        }
        d.iter().sum::<f64>()
    };
    let (mut a, mut b) = (0.0, 1.0);
    for _ in 0..52 {
        let m = (a + b) / 2.0;
        if (det(m) > 0.0) == (det(a) > 0.0) { a = m } else { b = m }
    }
    (a + b) / 2.0
}
