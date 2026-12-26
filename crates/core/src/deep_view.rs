//! A view of J(z² + c) at any depth, in f64, that stays on its detail while c moves.
//!
//! Around the centre Z₀ the map f^K is close to linear, so the picture is a conformal copy of the one
//! around the ordinary point Z_K. The state is the orbit Z₀ … Z_K and σ = s·A_K, A_K = Π 2Z_k, the size
//! and angle of a view unit as seen at step K, with K chosen so that |σ| is between 1/128 and 1/16. The
//! scale s itself may be 1e-5000: only its logarithm is ever formed.
//!
//! The orbit is computed backwards, Z_k = ±√(Z_{k+1} − c), which halves errors, so every Z_k is good to
//! the last bit whatever K is. When c moves each root is the one nearer to the old Z_k, so the centre
//! keeps its address, and σ is held, so the picture stays while the zoom number breathes.
use crate::complex::{C, abs, csqrt, mul};
use crate::fixed::FixC;
use crate::itinerary::beta;
use num_bigint::{BigInt, Sign};

const LO: f64 = 1.0 / 128.0;
const HI: f64 = 1.0 / 16.0;
/// Orbit kept beyond K: fixes the centre to 2^−LOOK of the view when c moves.
const LOOK: usize = 64;
/// Symbols added at a time when the centre rides on J.
const CHUNK: usize = 160;
/// A step this contracting passes the critical point: K does not advance over it.
const CRITICAL: f64 = 1.0 / 1024.0;
/// About 1e30000.
pub const MAX_SYMBOLS: usize = 100_000;
/// Views away the nearest structure may be before zooming further is refused, log₂.
const EMPTY: f64 = 3.0;
/// Largest offset a sampler accepts, view units.
pub const MAX_REACH: f64 = 24.0;
const EPS: f64 = 1.0 / (1u64 << 46) as f64;

/// The orbit from the first step that is not linear for the view.
pub struct Reference {
    pub z: Vec<C>,
    /// Steps already taken, all of them the linear map u ↦ d·u.
    pub start: usize,
    pub d: C,
    /// min |Z|² over them.
    pub trap: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ViewSample {
    pub n: usize,
    pub escaped: bool,
    pub interior: bool,
    pub m2: f64,
    /// Distance estimate in view units, 0 unless escaped.
    pub de: f64,
    pub trap: f64,
    /// |dz| at the end per view unit.
    pub spread: f64,
}

pub struct Sampler {
    reference: Reference,
    c: C,
    iter: usize,
}

/// Where the address a view follows on J gets its symbols from.
pub type Symbols = Box<dyn FnMut() -> u8 + Send + Sync>;

pub struct DeepView {
    c: C,
    k: usize,
    n: usize,
    on_set: bool,
    sigma: C,
    z: Vec<C>,
    log2_a: f64,
    arg_a: f64,
    symbols: Symbols,
}

fn log2_step(z: C) -> f64 {
    (2.0 * abs(z)).log2()
}
fn over(a: C, b: C) -> C {
    let m = b[0] * b[0] + b[1] * b[1];
    [(a[0] * b[0] + a[1] * b[1]) / m, (a[1] * b[0] - a[0] * b[1]) / m]
}
fn double(z: C) -> C {
    [2.0 * z[0], 2.0 * z[1]]
}

impl DeepView {
    /// Centred on z with half-extent `scale`. `symbols` spells the address the view follows on J.
    pub fn new(z: C, scale: f64, c: C, symbols: Option<Symbols>) -> Self {
        let mut s = 0x9e37_79b9u32;
        let symbols = symbols.unwrap_or_else(|| {
            Box::new(move || {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s & 1) as u8
            })
        });
        let mut v = DeepView { c, k: 0, n: 0, on_set: false, sigma: [scale, 0.0], z: vec![z], log2_a: 0.0, arg_a: 0.0, symbols };
        v.look_ahead();
        v.settle();
        v
    }
    pub fn c(&self) -> C {
        self.c
    }
    /// Continue with other symbols from here on.
    pub fn set_symbols(&mut self, symbols: Symbols) {
        self.symbols = symbols;
    }
    /// Index of the symbol the view sits on.
    pub fn symbol_index(&self) -> usize {
        self.k
    }
    /// The centre is a point of J with a prescribed continuation.
    pub fn on_set(&self) -> bool {
        self.on_set
    }
    pub fn centre(&self) -> C {
        self.z[0]
    }
    pub fn log2_scale(&self) -> f64 {
        abs(self.sigma).log2() - self.log2_a
    }
    /// Radians the view has been turned by following its detail.
    pub fn angle(&self) -> f64 {
        self.sigma[1].atan2(self.sigma[0]) - self.arg_a
    }
    /// Symbol i of the centre's address: which half-plane its i-th iterate lies in. None past the kept orbit.
    pub fn symbol(&self, i: usize) -> Option<u8> {
        self.z.get(i).filter(|_| i <= self.n).map(|z| u8::from(!crate::complex::is_principal(*z)))
    }
    /// How much further it makes sense to zoom, log₂: 0 when nothing of J is near.
    pub fn headroom(&self) -> f64 {
        if self.k >= MAX_SYMBOLS {
            return 0.0;
        }
        if self.on_set {
            return f64::INFINITY;
        }
        let mut g = abs(self.sigma).log2();
        let mut best = g;
        for z in &self.z[self.k..self.n] {
            g += log2_step(*z);
            best = best.max(g);
        }
        (best + EMPTY).max(0.0)
    }

    /// Recentre on view offset u, Im up, then magnify.
    pub fn apply(&mut self, u: C, zoom: f64) {
        if u != [0.0, 0.0] {
            let (start, d) = self.start(abs(u), EPS);
            let mut e = mul(d, u);
            for j in start..self.k {
                let z = self.z[j];
                let moved = [z[0] + e[0], z[1] + e[1]];
                // A_K changes by Π (Z + δ)/Z, and σ = s·A_K with it
                self.sigma = mul(self.sigma, over(moved, z));
                self.z[j] = moved;
                e = mul([2.0 * z[0] + e[0], 2.0 * z[1] + e[1]], e);
            }
            self.z[self.k] = [self.z[self.k][0] + e[0], self.z[self.k][1] + e[1]];
            self.on_set = false;
            self.look_ahead();
        }
        self.sigma = [self.sigma[0] / zoom, self.sigma[1] / zoom];
        self.settle();
    }

    /// Follow the same address to another c.
    pub fn follow(&mut self, c: C) {
        self.follow_from(c, 0);
    }
    fn follow_from(&mut self, c: C, depth: u32) {
        if c == self.c {
            return;
        }
        if self.pull(c) || depth >= 8 {
            self.c = c;
            self.measure();
            return;
        }
        // a root was nearly undecided: take the way there in two halves
        self.follow_from([(self.c[0] + c[0]) / 2.0, (self.c[1] + c[1]) / 2.0], depth + 1);
        self.follow_from(c, depth + 1);
    }

    /// Put the centre on J itself by giving it a continuation: from then on there is structure at every
    /// depth. Moves it by about its distance to J.
    pub fn snap(&mut self) {
        if self.on_set {
            return;
        }
        let r = 1.1 * abs(beta(self.c));
        let mut m = self.k;
        while m < self.n && abs(self.z[m + 1]) < r {
            m += 1;
        }
        let rest: Vec<u8> = (0..CHUNK - 4).map(|_| (self.symbols)()).collect();
        let here = self.z[m];
        let far = |chain: &Vec<C>| (chain[0][0] - here[0]).hypot(chain[0][1] - here[1]);
        let best = (0..16u8)
            .map(|w| {
                let mut word: Vec<u8> = (0..4).map(|b| w >> b & 1).collect();
                word.extend(&rest);
                self.chain(&word)
            })
            .min_by(|a, b| far(a).total_cmp(&far(b)))
            .expect("sixteen candidates");
        self.on_set = true;
        self.splice(m, &best);
        self.settle();
    }

    /// The point of J nearest to the centre in view units, Im up, within `reach` ≤ MAX_REACH.
    pub fn nearest(&self, reach: f64) -> Option<C> {
        let sampler = self.sampler(400);
        let (mut at, mut r): (Option<C>, f64) = (None, reach);
        for pass in 0..3 {
            let g = if pass == 0 { 22 } else { 10 };
            let h = r / f64::from(g);
            let [cx, cy] = at.unwrap_or([0.0, 0.0]);
            let mut best = (f64::INFINITY, None);
            for (j, i) in (-g..=g).flat_map(|j| (-g..=g).map(move |i| (j, i))) {
                let p = [cx + f64::from(i) * h, cy + f64::from(j) * h];
                let d = abs(p);
                if d >= best.0 || d > reach {
                    continue;
                }
                let s = sampler.sample(p);
                if if s.escaped { s.de < h } else { !s.interior && s.spread * h > 1.0 } {
                    best = (d, Some(p));
                }
            }
            if best.1.is_none() {
                return at;
            }
            at = best.1;
            r = 2.0 * h;
        }
        at
    }

    /// The orbit from the first step that is not linear for offsets up to r (relative error eps), then
    /// on for `iter` steps.
    pub fn reference(&self, r: f64, eps: f64, iter: usize) -> Reference {
        let (start, d) = self.start(r, eps);
        let mut z: Vec<C> = self.z[start..=self.n].iter().take(iter + 1).copied().collect();
        // beyond the kept orbit it rests on β when riding on J, else it is iterated
        while z.len() <= iter {
            let a = z[z.len() - 1];
            if a[0] * a[0] + a[1] * a[1] > 65536.0 {
                break;
            }
            z.push(if self.on_set { a } else { crate::complex::step(a, self.c) });
        }
        let trap = self.z[start.saturating_sub(4000).max(1).min(start)..start].iter().map(|z| z[0] * z[0] + z[1] * z[1]).fold(1e10, f64::min);
        Reference { z, start, d, trap }
    }
    pub fn sampler(&self, iter: usize) -> Sampler {
        Sampler { reference: self.reference(MAX_REACH, EPS, iter), c: self.c, iter }
    }

    /// The centre to `digits` decimal places.
    pub fn coordinate(&self, digits: usize) -> FixC {
        let bits = (digits as f64 * 10f64.log2()).ceil() as u32 + 64;
        // symbols beyond the requested precision cannot change it
        let (mut m, mut a) = (0, 0.0);
        while m < self.n && a < f64::from(bits) {
            a += log2_step(self.z[m]);
            m += 1;
        }
        let c = FixC::new(self.c, bits);
        (0..m).rev().fold(FixC::new(self.z[m], bits), |z, j| {
            let r = z.pull(&c, false);
            // the root on the side of Z_j: compare along its larger component
            let near = self.z[j];
            let same = if near[0].abs() > near[1].abs() { (r.re.sign() == Sign::Plus) == (near[0] > 0.0) } else { (r.im.sign() == Sign::Plus) == (near[1] > 0.0) };
            if same { r } else { FixC { re: -r.re, im: -r.im, bits } }
        })
    }
    /// s = σ/A_K as a complex mantissa and a power of two.
    pub fn scale_parts(&self) -> (C, i64) {
        let (mut a, mut exp) = ([1.0, 0.0], 0i64);
        for z in &self.z[..self.k] {
            a = mul(a, double(*z));
            let e = abs(a).log2().floor();
            a = [a[0] / e.exp2(), a[1] / e.exp2()];
            exp += e as i64;
        }
        (over(self.sigma, a), -exp)
    }
    /// The exact point at a view offset, for checking: the centre plus s·u.
    pub fn exact(&self, centre: &FixC, u: C) -> FixC {
        let (s, exp) = self.scale_parts();
        let d = mul(s, u);
        let fix = |x: f64| -> BigInt {
            let b = i64::from(centre.bits) + exp;
            if b >= 0 { crate::fixed::to_fixed(x, b as u32) } else { crate::fixed::to_fixed(x, 64) >> (64 - b) as u64 }
        };
        FixC { re: &centre.re + fix(d[0]), im: &centre.im + fix(d[1]), bits: centre.bits }
    }

    fn measure(&mut self) {
        (self.log2_a, self.arg_a) = self.z[..self.k].iter().fold((0.0, 0.0), |(l, a), z| (l + log2_step(*z), a + z[1].atan2(z[0])));
    }

    /// The orbit backwards for parameter c, each root nearest to the old one. False, and no change, when
    /// some root was close to undecided.
    fn pull(&mut self, c: C) -> bool {
        let n = self.n;
        let mut out = vec![[0.0; 2]; n + 1];
        // riding on J, the end of the chain rides on β(c)
        out[n] = if self.on_set { beta(c) } else { self.z[n] };
        for j in (0..n).rev() {
            let r = csqrt(out[j + 1][0] - c[0], out[j + 1][1] - c[1]);
            let old = self.z[j];
            let dot = r[0] * old[0] + r[1] * old[1];
            if dot.abs() < 0.35 * abs(r) * abs(old) && j < self.k + 8 {
                return false;
            }
            out[j] = if dot < 0.0 { [-r[0], -r[1]] } else { r };
        }
        self.z = out;
        true
    }

    /// Free centre: iterate on past K, and end the orbit where it has expanded the most.
    fn look_ahead(&mut self) {
        self.z.truncate(self.k + 1);
        let (mut g, mut best) = (0.0, 0.0);
        self.n = self.k;
        for j in self.k..self.k + LOOK {
            let a = self.z[j];
            if a[0] * a[0] + a[1] * a[1] > 1e6 {
                break;
            }
            g += (2.0 * abs(a) + 1e-300).log2();
            self.z.push(crate::complex::step(a, self.c));
            if g > best {
                best = g;
                self.n = j + 1;
            }
        }
    }
    /// The points spelled by `word`, ending on β.
    fn chain(&self, word: &[u8]) -> Vec<C> {
        crate::itinerary::encoded_orbit(word, self.c)
    }
    /// Replace the orbit from index m on, and bring the earlier part into line.
    fn splice(&mut self, m: usize, chain: &[C]) {
        self.z.truncate(m);
        self.z.extend_from_slice(chain);
        self.n = self.z.len() - 1;
        for j in (0..m).rev() {
            let r = csqrt(self.z[j + 1][0] - self.c[0], self.z[j + 1][1] - self.c[1]);
            let old = self.z[j];
            let r = if r[0] * old[0] + r[1] * old[1] < 0.0 { [-r[0], -r[1]] } else { r };
            if r == old {
                break; // nothing changes further down
            }
            self.z[j] = r;
        }
    }

    /// Move K until |σ| is in range, extending the orbit as needed.
    fn settle(&mut self) {
        loop {
            let s = abs(self.sigma);
            if s < LO && self.k < MAX_SYMBOLS {
                if self.on_set && self.n - self.k < LOOK {
                    let word: Vec<u8> = (0..CHUNK).map(|_| (self.symbols)()).collect();
                    let chain = self.chain(&word);
                    self.splice(self.n, &chain);
                } else if !self.on_set && self.k >= self.n {
                    self.look_ahead();
                    if self.k >= self.n {
                        break;
                    }
                }
                let a = double(self.z[self.k]);
                if abs(a) < CRITICAL {
                    break;
                }
                self.sigma = mul(self.sigma, a);
                self.k += 1;
            } else if s > HI && self.k > 0 {
                self.k -= 1;
                self.sigma = over(self.sigma, double(self.z[self.k]));
            } else {
                break;
            }
        }
        if !self.on_set {
            self.look_ahead();
        }
        self.measure();
    }

    /// First non-linear step for offsets up to r, and the linear map σ / Π_{j ≥ start} 2Z_j into it.
    fn start(&self, r: f64, eps: f64) -> (usize, C) {
        let s = abs(self.sigma) * r;
        let (mut b, mut at, mut d) = ([1.0, 0.0], self.k, self.sigma);
        for j in (0..self.k).rev() {
            let a = double(self.z[j]);
            b = mul(b, a);
            let off = s / abs(b);
            if off > eps * abs(a) {
                at = j;
                d = over(self.sigma, b);
            }
            if off < 2f64.powi(-90) {
                break;
            }
        }
        (at, d)
    }
}

impl Sampler {
    /// One pixel at view offset u.
    pub fn sample(&self, u: C) -> ViewSample {
        let Reference { z: orbit, start, d, trap } = &self.reference;
        let mut e = mul(*d, u);
        // on the main reference while m counts, then on the critical orbit h
        let (mut m, mut h): (Option<usize>, C) = (Some(0), [0.0, 0.0]);
        let mut at = orbit[0];
        let mut z = [at[0] + e[0], at[1] + e[1]];
        let mut o = ViewSample { m2: z[0] * z[0] + z[1] * z[1], trap: *trap, ..ViewSample::default() };
        o.trap = o.trap.min(o.m2);
        let mut dz = [1.0, 0.0];
        let mut n = 0;
        while n < self.iter && orbit.len() > 1 {
            dz = double(mul(z, dz));
            e = mul([2.0 * at[0] + e[0], 2.0 * at[1] + e[1]], e);
            n += 1;
            at = match &mut m {
                Some(m) => {
                    *m += 1;
                    orbit[*m]
                }
                None => {
                    h = crate::complex::step(h, self.c);
                    h
                }
            };
            z = [at[0] + e[0], at[1] + e[1]];
            o.m2 = z[0] * z[0] + z[1] * z[1];
            o.trap = o.trap.min(o.m2);
            if o.m2 > 4096.0 {
                o.escaped = true;
                break;
            }
            if dz[0] * dz[0] + dz[1] * dz[1] < 1e-24 {
                o.interior = true;
                break;
            }
            if o.m2 < e[0] * e[0] + e[1] * e[1] || m.is_some_and(|m| m >= orbit.len() - 1) || at[0] * at[0] + at[1] * at[1] > 1e8 {
                (e, m, h, at) = (z, None, [0.0, 0.0], [0.0, 0.0]);
            }
        }
        o.n = start + n;
        o.spread = abs(dz) * abs(*d);
        if o.escaped {
            o.de = 0.5 * o.m2.sqrt() * o.m2.ln() / o.spread;
        }
        o
    }
}
