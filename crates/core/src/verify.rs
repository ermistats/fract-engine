//! Every claim against a closed form, a published value or a slower exact computation, with controls
//! that must fail. The tests assert them; `fract verify` prints them.
use crate::audio::harmony;
use crate::audio::multifractal::mfdfa;
use crate::audio::progression::INTERVAL_CLASSES;
use crate::audio::synth::{Rng, cascade, cascade_hurst, dyad, noise};
use crate::complex::{C, abs, csqrt, mul};
use crate::component::{Bulb, rest_point};
use crate::deep_view::DeepView;
use crate::dimension::{cover_dimension, is_connected, lock_dimension, measure_dimension, ruelle, scan_ray};
use crate::dragon::{dragon, turns_left};
use crate::fixed::{FixC, to_fixed};
use crate::itinerary::{beta, decode, depth_profile, encode, periodic_point, precision_for, refine_periodic};
use crate::parallel;
use crate::perturb::{BAILOUT, DeepJulia, sample_exact};
use crate::pressure::{Enclosure, Options, determinant_dimension, enclose_dimension};
use crate::rotation::{attracting_cycle, c_from_multiplier, measured_rotation};
use crate::tour::{Stop, Tour};
use std::collections::{HashMap, HashSet};
use std::f64::consts::LN_2;

pub struct Check {
    pub group: &'static str,
    pub claim: String,
    pub expected: String,
    pub got: String,
    pub pass: bool,
}

/// The golden angle: points at i·GOLDEN and radius √i cover a disc evenly.
const GOLDEN: f64 = 2.399963;
const RABBIT: C = [-0.12256116687665, 0.74486176661974];
/// Proved to lie in [1.268352, 1.268353] (Pollicott 2025).
const BASILICA: f64 = 1.2683525;

struct Group(&'static str);
impl Group {
    fn check(&self, claim: impl Into<String>, expected: impl Into<String>, got: impl Into<String>, pass: bool) -> Check {
        Check { group: self.0, claim: claim.into(), expected: expected.into(), got: got.into(), pass }
    }
    fn near(&self, claim: impl Into<String>, want: f64, got: f64, tol: f64, digits: usize) -> Check {
        self.check(claim, format!("{want:.digits$} ± {tol}"), format!("{got:.digits$}"), (got - want).abs() <= tol)
    }
    fn exact(&self, claim: impl Into<String>, want: impl ToString, got: impl ToString) -> Check {
        let (want, got) = (want.to_string(), got.to_string());
        let pass = want == got;
        self.check(claim, want, got, pass)
    }
    fn below(&self, claim: impl Into<String>, x: f64, max: f64) -> Check {
        self.check(claim, format!("< {max:e}"), format!("{x:.1e}"), x < max)
    }
    fn inside(&self, claim: impl Into<String>, value: f64, e: &Enclosure) -> Check {
        self.check(claim, format!("{value:.6}"), format!("[{:.6}, {:.6}]", e.lo, e.hi), e.lo <= value && value <= e.hi)
    }
}

pub const GROUPS: [(&str, fn() -> Vec<Check>); 13] = [
    ("dimension", dimension),
    ("bounds", bounds),
    ("lock", lock),
    ("rotation", rotation),
    ("harmony", intervals),
    ("itinerary", itinerary),
    ("deep", deep),
    ("bulbs", bulbs),
    ("view", view),
    ("loop", looped),
    ("multifractal", multifractal),
    ("dragon", dragon_checks),
    ("raster", raster),
];

/// Σ|(fⁿ)′|⁻ˢ = Σ|(fⁿ⁻¹)′|⁻ˢ over preimages of a fixed depth: useless near the Mandelbrot set, but it
/// converges exponentially far from it.
fn preimage_dimension(c: C, n: usize) -> f64 {
    let mut level = vec![(beta(c), 0.0)];
    let mut before = Vec::new();
    for _ in 0..n {
        let next = level
            .iter()
            .flat_map(|(z, l)| {
                let [a, b] = csqrt(z[0] - c[0], z[1] - c[1]);
                let l = l + (2.0 * a.hypot(b)).ln();
                [([a, b], l), ([-a, -b], l)]
            })
            .collect();
        before = std::mem::replace(&mut level, next);
    }
    let sum = |x: &[(C, f64)], s: f64| x.iter().map(|(_, l)| (-s * l).exp()).sum::<f64>();
    let (mut lo, mut hi) = (0.0, 2.0);
    for _ in 0..50 {
        let s = (lo + hi) / 2.0;
        if sum(&level, s) > sum(&before, s) { lo = s } else { hi = s }
    }
    (lo + hi) / 2.0
}

/// Boxes met by J, decided by the distance estimate.
fn box_dimension(c: C) -> f64 {
    const R: f64 = 1.7;
    let e = DeepJulia::new(c, &FixC::zero(64), 4000);
    let (x, y): (Vec<f64>, Vec<f64>) = (6..=10)
        .map(|k| {
            let g = 1usize << k;
            let s = 2.0 * R / g as f64;
            // J = −J: half the plane. |z| log|z| / |dz| lies between half and twice the true distance
            let n: usize = parallel::map(g / 2, |j| {
                (0..g)
                    .filter(|&i| {
                        let o = e.sample(-R + (i as f64 + 0.5) * s, -R + (j as f64 + 0.5) * s);
                        if o.escaped { o.de < s / 2.0 } else { !o.interior }
                    })
                    .count()
            })
            .into_iter()
            .sum();
            (f64::from(k) * LN_2, (n as f64).ln())
        })
        .unzip();
    crate::audio::analyzer::line(&x, &y).slope
}

fn dimension() -> Vec<Check> {
    let g = Group("Hausdorff dimension from a cover");
    let at = |c: C, t2: i32| cover_dimension(c, t2 - 8, t2, 20_000_000);
    let small = [0.05, 0.05];
    vec![
        g.near("c = 0, a circle", 1.0, at([0.0, 0.0], 13), 1e-9, 9),
        g.near("c = −20, against the n-fold preimage sum (n = 14)", preimage_dimension([-20.0, 0.0], 14), at([-20.0, 0.0], 22), 1e-4, 5),
        g.near("c = −2.5 + i, the same", preimage_dimension([-2.5, 1.0], 16), at([-2.5, 1.0], 18), 1e-3, 5),
        g.near("c = 0.05 + 0.05i, Ruelle: 1 + |c|²/(4 ln 2)", ruelle(small), at(small, 17), 2e-4, 5),
        g.near("c = −1, basilica (McMullen 1998)", 1.2683, at([-1.0, 0.0], 15), 2e-3, 4),
        g.near("c = −0.1226 + 0.7449i, rabbit (McMullen 1998)", 1.3934, at(RABBIT, 15), 4e-3, 4),
        g.near("c = 1/4, parabolic (McMullen 1998)", 1.0812, at([0.25, 0.0], 16), 2e-3, 4),
    ]
}

fn bounds() -> Vec<Check> {
    let g = Group("Hausdorff dimension with bounds");
    let at = |c: C, spacing: f64| enclose_dimension(c, &Options { spacing, ..Options::default() });
    let five = determinant_dimension(-5.0, 12);
    let basilica = at([-1.0, 0.0], 0.02);
    let r = [0.2, 0.1, 0.05].map(|h| at(RABBIT, h));
    let order = (r[0].dim - r[1].dim) / (r[1].dim - r[2].dim);
    let width = r.map(|e| e.hi - e.lo);
    vec![
        g.near("c = −5, determinant of periodic points: period 8 against 12", five, determinant_dimension(-5.0, 8), 1e-11, 12),
        g.near("c = −5: transfer operator on a net, against the determinant", five, at([-5.0, 0.0], 0.025).dim, 1e-6, 7),
        g.inside("c = −3: the determinant’s value lies between the bounds", determinant_dimension(-3.0, 12), &at([-3.0, 0.0], 0.05)),
        g.near("c = −1, proved to lie in [1.268352, 1.268353] (Pollicott 2025)", BASILICA, basilica.dim, 5e-6, 7),
        g.inside("c = −1: the proved value lies between the bounds", BASILICA, &basilica),
        g.inside("rabbit (McMullen 1998): 1.3934 lies between the bounds", 1.3934, &r[2]),
        g.check("rabbit: change from spacing 0.2 → 0.1 over 0.1 → 0.05 (second order: 4)", "2.5 to 6", format!("{order:.2}"), order > 2.5 && order < 6.0),
        g.check(
            "rabbit: width of the bounds at 0.2, 0.1, 0.05",
            "falling, last < 0.006",
            width.map(|w| format!("{w:.4}")).join(", "),
            width[0] > width[1] && width[1] > width[2] && width[2] < 0.006,
        ),
    ]
}

fn lock() -> Vec<Check> {
    let g = Group("Inverse problem: c with a given dimension");
    [(1.0 / 3.0, 1.4), (0.2, 1.55), (2.0 / 7.0, 1.6)]
        .into_iter()
        .flat_map(|(turns, target)| {
            let locks = lock_dimension(target, &scan_ray(turns));
            let c = locks[locks.len() - 1].c;
            let e = enclose_dimension(c, &Options { guess: target, ..Options::default() });
            let name = format!("ρ = {turns:.3}, target {target}");
            vec![
                g.near(format!("{name}: finer measurement of the solved set"), target, e.dim, 0.003, 4),
                g.inside(format!("{name}: target between the bounds"), target, &e),
                g.near(format!("{name}: box count, an unrelated method"), target, box_dimension(c), 0.06, 3),
            ]
        })
        .collect()
}

fn rotation() -> Vec<Check> {
    let g = Group("Rotation number of the critical cycle about α");
    [(1, 2), (2, 3), (3, 4), (4, 5), (3, 5), (5, 7)]
        .into_iter()
        .map(|(p, q)| {
            let t = f64::from(p) / f64::from(q);
            let m = measured_rotation(c_from_multiplier(t, 1.02), t, 1.02);
            g.exact(format!("c just outside the cardioid at {p}/{q}"), format!("{p}/{q}"), m.map_or("none".into(), |(p, q)| format!("{p}/{q}")))
        })
        .collect()
}

fn intervals() -> Vec<Check> {
    let g = Group("Interval heard in two synthesised notes");
    [("fifth", 7, "3/2"), ("fourth", 5, "4/3"), ("major third", 4, "5/4"), ("minor third", 3, "6/5"), ("major sixth", 9, "5/3"), ("tritone", 6, "7/5")]
        .into_iter()
        .map(|(name, semitones, want)| {
            let i = harmony::analyze(&dyad((f64::from(semitones) / 12.0).exp2(), 4.0)).interval;
            g.exact(format!("equal-tempered {name}"), want, i.map_or("none".into(), |i| format!("{}/{}", i.ratio.p, i.ratio.q)))
        })
        .collect()
}

fn random_word(seed: u32, n: usize) -> Vec<u8> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| u8::from(r.next() >= 0.5)).collect()
}

fn itinerary() -> Vec<Check> {
    let g = Group("Symbols written into a point of J and read back");
    let c = c_from_multiplier(2.0 / 3.0, 1.06);
    let word = random_word(42, 1000);
    let bits = precision_for(&word, c, 64);
    let wrong = |bits: u32| {
        let back = decode(&encode(&word, c, bits), c, word.len());
        let bad: Vec<usize> = (0..word.len()).filter(|&i| back.get(i) != Some(&word[i])).collect();
        (bad.len(), bad.first().copied())
    };
    let first = wrong(53).1;
    vec![
        g.exact(format!("1000 symbols at {bits} bits: errors"), 0, wrong(bits).0),
        g.check("control: at 53 bits decoding must fail early", "first error < 80", format!("first error at {first:?}"), first.is_some_and(|i| i < 80)),
    ]
}

fn deep() -> Vec<Check> {
    let g = Group("Perturbation against exact arithmetic");
    let c = c_from_multiplier(2.0 / 3.0, 1.02);
    let word = random_word(9, 1000);
    let depth = depth_profile(&word, c);
    [40.0, 330.0, 860.0]
        .into_iter()
        .map(|target| {
            let d = depth.iter().copied().find(|d| *d >= target).unwrap_or(target);
            let bits = d.ceil() as u32 + 140;
            let z = encode(&word, c, bits);
            let e = DeepJulia::new(c, &z, 6000);
            const N: usize = 200;
            let pixels = parallel::map(N, |i| {
                let (s, k) = (i as f64 * GOLDEN).sin_cos();
                let r = (i as f64 / N as f64).sqrt() * (-d).exp2() * 0.5;
                let fast = e.sample(r * k, r * s);
                let at = FixC { re: &z.re + to_fixed(r * k, bits), im: &z.im + to_fixed(r * s, bits), bits };
                (fast, sample_exact(c, &at, 6000, BAILOUT))
            });
            let bad = pixels.iter().filter(|(a, b)| a.escaped != b.escaped || (b.escaped && a.n != b.n)).count();
            let worst = pixels.iter().filter(|(a, b)| b.escaped && a.n == b.n).map(|(a, b)| (a.de / b.de - 1.0).abs()).fold(0.0, f64::max);
            g.check(
                format!("zoom 1e{:.0}, {N} pixels ({} escaping)", d * 2f64.log10(), pixels.iter().filter(|p| p.1.escaped).count()),
                "0 wrong counts, distance error < 1e-6",
                format!("{bad} wrong, {worst:.1e}"),
                bad == 0 && worst < 1e-6,
            )
        })
        .collect()
}

/// Periods met along a path of c, leaving out cycles too slow to settle next to a bifurcation.
fn periods(path: impl Iterator<Item = C>) -> Vec<Option<usize>> {
    let path: Vec<C> = path.collect();
    let mut seen: Vec<Option<usize>> = parallel::map(path.len(), |i| match attracting_cycle(path[i], 64, 6000) {
        Some(y) => (y.multiplier <= 0.98).then_some(Some(y.period)),
        None => (!is_connected(path[i], 20_000)).then_some(None),
    })
    .into_iter()
    .flatten()
    .collect();
    seen.dedup();
    seen
}

fn bulbs() -> Vec<Check> {
    let g = Group("Following the harmony");
    let all: Vec<Bulb> = INTERVAL_CLASSES.iter().map(|c| Bulb::new(c.p, c.q)).collect();
    let error = all
        .iter()
        .flat_map(|b| {
            (0..12).map(move |i| {
                let m = 0.93 * ((f64::from(i) + 0.5) / 12.0).sqrt();
                let (s, k) = (f64::from(i) * GOLDEN).sin_cos();
                let cycle = attracting_cycle(b.at([m * k, m * s]), 32, 20_000).filter(|y| y.period == b.q as usize);
                cycle.map_or(f64::INFINITY, |y| (y.multiplier - m).abs())
            })
        })
        .fold(0.0, f64::max);
    let root = all
        .iter()
        .map(|b| {
            let e = b.at([1.0, 0.0]);
            (e[0] - b.root[0]).hypot(e[1] - b.root[1])
        })
        .fold(0.0, f64::max);
    let (mut clean, mut straight, mut largest) = (0, 0, 0.0f64);
    for (i, j) in [(6, 3), (6, 4), (4, 1), (3, 8), (8, 0), (9, 6), (2, 7), (10, 5), (5, 6), (1, 9)] {
        let (a, b) = (INTERVAL_CLASSES[i], INTERVAL_CLASSES[j]);
        let stops = [Stop { start: 0.0, end: 10.0, p: a.p, q: a.q }, Stop { start: 10.0, end: 20.0, p: b.p, q: b.q }];
        let t = Tour::new(&stops, 1.45).expect("interval classes have bulbs");
        // the music at full swing, all the time
        let at = |k: u32| {
            let k = f64::from(k);
            t.at(8.0 + k / 40.0, [-0.38 * (k * 0.9).sin(), 0.84 * (k * 1.7).sin()])
        };
        clean += usize::from(periods((0..=160).map(|k| at(k).c)) == [Some(a.q as usize), Some(1), Some(b.q as usize)]);
        largest = (0..40).filter_map(|k| at(k).lambda).map(abs).fold(largest, f64::max);
        let (x, y) = (t.at(0.0, [0.0; 2]).c, t.at(20.0, [0.0; 2]).c);
        let line = periods((0..=160).map(|k| {
            let k = f64::from(k) / 160.0;
            [x[0] + (y[0] - x[0]) * k, x[1] + (y[1] - x[1]) * k]
        }));
        straight += usize::from(line.len() > 3 || line.contains(&None));
    }
    let dim = [(6, 1.4), (4, 1.47), (2, 1.55), (9, 1.62)]
        .into_iter()
        .map(|(k, target)| {
            let rest = rest_point(all[k].p, all[k].q, target).expect("interval classes have bulbs");
            (measure_dimension(all[k].at([rest.lambda, 0.0]), target) - target).abs()
        })
        .fold(0.0, f64::max);
    vec![
        g.below("c(λ) in 11 bulbs, |multiplier of the q-cycle| − |λ|, largest", error, 1e-8),
        g.below("the series at λ = 1 against the root e^{2πi·p/q}, largest", root, 1e-12),
        g.exact("changes of interval that cross two bifurcations and no more, of 10", 10, clean),
        g.check("control: a straight line crosses more, of 10", "> 5", straight.to_string(), straight > 5),
        g.check("largest |λ| with the music at full swing", "< 0.92", format!("{largest:.3}"), largest < 0.92),
        g.below("dim J at four rest points against the target, largest error", dim, 0.003),
    ]
}

fn view() -> Vec<Check> {
    let g = Group("A view that follows c, in f64");
    let (c0, c1) = (c_from_multiplier(0.2, 1.17), c_from_multiplier(0.197, 1.19));
    let mut v = DeepView::new([0.1, 0.2], 1.5, c0, None);
    let p = v.nearest(0.9).expect("J is in view");
    v.apply(p, 1.0);
    v.snap();
    while -v.log2_scale() < 1200.0 {
        v.apply([0.0; 2], 6.1f64.exp2());
    }
    let zoom = |v: &DeepView| format!("10^{:.0}", -v.log2_scale() * 2f64.log10());
    // pixels whose count or final |z|² disagree with exact arithmetic, compared `shift` views aside
    let wrong = |v: &DeepView, shift: f64| {
        let centre = v.coordinate((-v.log2_scale() * 2f64.log10()).ceil() as usize + 30);
        let sampler = v.sampler(1500);
        parallel::map(40, |i| {
            let r = ((i as f64 + 0.5) / 40.0).sqrt();
            let (s, k) = (i as f64 * GOLDEN).sin_cos();
            let a = sampler.sample([r * k, r * s]);
            let b = sample_exact(v.c(), &v.exact(&centre, [r * k + shift, r * s]), v.symbol_index() as u32 + 1500, 4096.0);
            a.escaped != b.escaped || (b.escaped && (a.n != b.n as usize || (a.m2 / b.m2 - 1.0).abs() > 1e-6))
        })
        .into_iter()
        .filter(|w| *w)
        .count()
    };
    // log distance to J on a grid
    let look = |v: &DeepView| -> Vec<Option<f64>> {
        let sampler = v.sampler(900);
        parallel::map(441, |i| {
            let s = sampler.sample([(i % 21) as f64 / 10.0 - 1.0, (i / 21) as f64 / 10.0 - 1.0]);
            s.escaped.then(|| s.de.log2())
        })
    };
    let same = |a: &[Option<f64>], b: &[Option<f64>]| {
        let n = a.iter().zip(b).filter(|(a, b)| match (a, b) { (Some(a), Some(b)) => (a - b).abs() < 1.0, (None, None) => true, _ => false }).count();
        100.0 * n as f64 / a.len() as f64
    };
    let aside = wrong(&v, 0.02);
    let mut out = vec![
        g.exact(format!("{}, 40 pixels against exact arithmetic: wrong", zoom(&v)), 0, wrong(&v, 0.0)),
        g.check("control: the same pixels 1/50 of a view aside", "> 25 wrong", aside.to_string(), aside > 25),
    ];
    let (before, z0) = (look(&v), v.centre());
    for i in 1..=60 {
        let k = f64::from(i) / 60.0;
        v.follow([c0[0] + (c1[0] - c0[0]) * k, c0[1] + (c1[1] - c0[1]) * k]);
    }
    let mut stay = DeepView::new(z0, 1.0, c1, None);
    stay.apply([0.0; 2], 60f64.exp2());
    let (kept, lost) = (same(&before, &look(&v)), same(&before, &look(&stay)));
    out.extend([
        g.check(format!("c moved by {:.3}: picture kept", (c1[0] - c0[0]).hypot(c1[1] - c0[1])), "> 70 %", format!("{kept:.0} %"), kept > 70.0),
        g.check("control: the old coordinate at the new c", "< 30 %", format!("{lost:.0} %"), lost < 30.0),
        g.exact(format!("{} after the move: wrong", zoom(&v)), 0, wrong(&v, 0.0)),
    ]);
    out
}

fn looped() -> Vec<Check> {
    let g = Group("A looped bar is a self-similar zoom");
    let c = c_from_multiplier(2.0 / 3.0, 1.06);
    ["10010010", "11010010", "10100000", "10101010"]
        .into_iter()
        .map(|w| {
            let word: Vec<u8> = w.bytes().map(|b| b - b'0').collect();
            let Some(p) = periodic_point(&word, c) else { return g.exact(w, "a periodic point", "none") };
            let e = DeepJulia::new(c, &refine_periodic(&p, c, 256), 4000);
            // z* + δ and z* + Λδ: the same orbit p steps apart, distances in ratio |Λ|
            let (mut bad, mut n, mut worst) = (0, 0, 0.0f64);
            for i in 0..400 {
                let (s, k) = (f64::from(i) * GOLDEN).sin_cos();
                let r = 1e-24 * (0.2 + 0.8 * f64::from(i) / 400.0);
                let far = mul(p.multiplier, [r * k, r * s]);
                let (a, b) = (e.sample(r * k, r * s), e.sample(far[0], far[1]));
                if !(a.escaped && b.escaped) {
                    bad += usize::from(a.escaped != b.escaped);
                    continue;
                }
                n += 1;
                if a.n as usize == b.n as usize + p.period {
                    worst = worst.max((b.de / a.de / abs(p.multiplier) - 1.0).abs());
                } else {
                    bad += 1;
                }
            }
            g.check(
                format!("{w}: period {}, |Λ| = {:.1}", p.period, abs(p.multiplier)),
                format!("counts shift by {}, distances by |Λ| (< 1e-4)", p.period),
                format!("{bad} of {n} differ, {worst:.1e}"),
                n > 50 && bad * 100 <= n && worst < 1e-4,
            )
        })
        .collect()
}

fn multifractal() -> Vec<Check> {
    let g = Group("MF-DFA against closed forms");
    let q: Vec<f64> = (-5..=5).map(f64::from).collect();
    let m = mfdfa(&cascade(0.75, 16), &q, 16, 4096).expect("long enough");
    let w = mfdfa(&noise(1 << 16, 5), &q, 16, (1 << 16) / 6).expect("long enough");
    let width = w.alpha.iter().copied().fold(f64::NEG_INFINITY, f64::max) - w.alpha.iter().copied().fold(f64::INFINITY, f64::min);
    let mut out: Vec<Check> = [-3.0, 2.0, 4.0]
        .into_iter()
        .map(|x| g.near(format!("binomial cascade p = 0.75, h({x})"), cascade_hurst(0.75, x), m.h[(x + 5.0) as usize], 0.08, 3))
        .collect();
    out.push(g.near("white noise, h(2)", 0.5, w.hurst, 0.03, 3));
    out.push(g.check("control: white noise is not multifractal, spectrum width", "< 0.15", format!("{width:.3}"), width < 0.15));
    out
}

fn dragon_checks() -> Vec<Check> {
    let g = Group("Time folded along the dragon");
    let d = dragon(16);
    let n = d.cells.len() as u32;
    let distinct = d.cells.iter().collect::<HashSet<_>>().len();
    let apart = d.cells.windows(2).filter(|w| (w[0][0] - w[1][0]).abs().max((w[0][1] - w[1][1]).abs()) > 1).count();
    // the second half is the first walked backwards: reversed order, opposite turns
    let broken = (1..n / 2).filter(|&k| turns_left(n - k) == turns_left(k)).count();
    // measure is carried cell for cell, so partition sums agree in both domains
    let mass = cascade(0.7, 12);
    let f = dragon(12);
    let plane: HashMap<[i32; 2], f64> = f.cells.iter().copied().zip(mass.iter().copied()).collect();
    let tau = plane.values().map(|m| m.powi(3)).sum::<f64>().log2() / 12.0;
    vec![
        g.exact("65 536 slices: distinct cells", n, distinct),
        g.exact("consecutive slices that are not touching cells", 0, apart),
        g.exact("folds where the second half is not the first one reversed", 0, broken),
        g.near("cascade p = 0.7 read back off the plane: τ(3)", (0.7f64.powi(3) + 0.3f64.powi(3)).log2(), tau, 1e-9, 6),
    ]
}

/// One loop of the endless zoom ends on the picture it began with, and is another one half way.
fn raster() -> Vec<Check> {
    use crate::isomorph::loop_camera;
    use crate::raster::{JuliaJob, Look, PALETTES, julia};
    let g = Group("The endless zoom, as pictures");
    let c = c_from_multiplier(1.0 / 3.0, 1.1248);
    let p = periodic_point(&[1, 0, 0, 1, 0, 1, 1, 0], c).expect("this bar spells a cycle");
    let centre = refine_periodic(&p, c, 256);
    let engine = DeepJulia::new(c, &centre, 3000);
    let bars = p.period as f64 / 8.0;
    let at = |t: f64| {
        let cam = loop_camera(&p, 8, t * bars, 1e-10);
        let look = Look { periodic: true, ..Look::new(PALETTES[0]) };
        // the last instant before the camera jumps back
        julia(&JuliaJob { c, centre: centre.clone(), scale: cam.scale, turn: cam.turn, look, width: 160, height: 120, taps: 1, max_iter: 3000 }, &engine)
    };
    let differ = |a: &[u8], b: &[u8]| 100.0 * a.chunks(3).zip(b.chunks(3)).filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 12)).count() as f64 / (160.0 * 120.0);
    let (first, half, last) = (at(0.0), at(0.5), at(1.0 - 1e-9));
    let (closed, open) = (differ(&first, &last), differ(&first, &half));
    vec![
        g.check("pixels that differ between the first and last frame of a loop", "< 1 %", format!("{closed:.2} %"), closed < 1.0),
        g.check("control: half way through", "> 10 %", format!("{open:.0} %"), open > 10.0),
    ]
}
