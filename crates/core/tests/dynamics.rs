//! Every function against what the TypeScript engine answered (tests/golden/dynamics.txt).
use fract_core::complex::C;
use fract_core::component::{Bulb, rest_point};
use fract_core::dimension::{cover_dimension, lock_dimension, scan_ray};
use fract_core::dragon::dragon;
use fract_core::fixed::to_decimal;
use fract_core::itinerary::{decode, depth_profile, encode, periodic_point, precision_for, refine_periodic};
use fract_core::complex::mul;
use fract_core::perturb::{DeepJulia, Reference};
use fract_core::pressure::{Options, determinant_dimension, enclose_dimension};
use fract_core::rotation::{c_from_multiplier, interval_ratio, multiplier_of};
use fract_core::skip::SkipTable;
use fract_core::tour::{Stop, Tour};

struct Row(Vec<&'static str>);
impl Row {
    fn f(&self, i: usize) -> f64 {
        self.0[i].parse().unwrap()
    }
    fn c(&self, i: usize) -> C {
        [self.f(i), self.f(i + 1)]
    }
    fn word(&self, i: usize) -> Vec<u8> {
        self.0[i].bytes().map(|b| b - b'0').collect()
    }
}
fn rows(key: &str) -> Vec<Row> {
    let all: Vec<Row> = include_str!("golden/dynamics.txt")
        .lines()
        .filter_map(|l| {
            let mut w = l.split(' ');
            (w.next() == Some(key)).then(|| Row(w.collect()))
        })
        .collect();
    assert!(!all.is_empty(), "no rows for {key}");
    all
}
#[track_caller]
fn near(a: f64, b: f64, tol: f64) {
    assert!(a == b || (a - b).abs() <= tol * b.abs().max(1.0), "{a} against {b}");
}

#[test]
fn rotation_numbers() {
    for r in rows("multiplier") {
        let c = c_from_multiplier(r.f(0), r.f(1));
        near(c[0], r.f(2), 1e-15);
        near(c[1], r.f(3), 1e-15);
        let (turns, m) = multiplier_of(c);
        near(turns, r.f(4), 1e-14);
        near(m, r.f(5), 1e-14);
    }
    for r in rows("ratio") {
        let q = interval_ratio(r.f(0), 18.0);
        assert_eq!((q.p as f64, q.q as f64, q.path.as_str()), (r.f(1), r.f(2), r.0[3]));
    }
}

#[test]
fn address_to_the_last_digit() {
    for r in rows("address") {
        let (word, c) = (r.word(0), r.c(1));
        let bits = precision_for(&word, c, 64);
        assert_eq!(f64::from(bits), r.f(3));
        let z = encode(&word, c, bits);
        assert_eq!((to_decimal(&z.re, bits, 80).as_str(), to_decimal(&z.im, bits, 80).as_str()), (r.0[4], r.0[5]));
        assert_eq!(decode(&z, c, word.len()), word);
        near(*depth_profile(&word, c).last().unwrap(), r.f(6), 1e-12);
    }
}

#[test]
fn repelling_cycles() {
    for r in rows("cycle") {
        let c = r.c(1);
        let p = periodic_point(&r.word(0), c).unwrap();
        assert_eq!(p.period as f64, r.f(3));
        for i in 0..2 {
            near(p.z[i], r.f(4 + i), 1e-13);
            near(p.multiplier[i], r.f(6 + i), 1e-10);
        }
        let z = refine_periodic(&p, c, 256);
        assert_eq!((to_decimal(&z.re, 256, 60).as_str(), to_decimal(&z.im, 256, 60).as_str()), (r.0[8], r.0[9]));
    }
}

#[test]
fn deep_pixels() {
    let all = rows("pixel");
    let (word, c) = (all[0].word(0), all[0].c(1));
    let e = DeepJulia::new(c, &encode(&word, c, all[0].f(3) as u32), 3000);
    for r in all {
        let o = e.sample(r.f(4), r.f(5));
        assert_eq!((f64::from(o.n), o.escaped, o.interior), (r.f(6), r.f(7) == 1.0, r.f(8) == 1.0));
        near(o.m2, r.f(9), 1e-6);
        near(o.logdz, r.f(10), 1e-9);
        near(o.trap, r.f(11), 1e-9);
    }
}

#[test]
fn dragon_cells() {
    for r in rows("dragon") {
        let d = dragon(r.f(0) as u32);
        assert_eq!([d.min[0], d.max[0], d.min[1], d.max[1]].map(f64::from), [r.f(1), r.f(2), r.f(3), r.f(4)]);
        let h = d.cells.iter().fold(0i64, |h, c| (h * 31 + i64::from(c[0]) * 7 + i64::from(c[1])) % 1_000_003);
        assert_eq!(h as f64, r.f(5));
    }
}

#[test]
fn dimensions() {
    for r in rows("cover") {
        near(cover_dimension(r.c(0), 6, 13, 4_000_000), r.f(2), 1e-9);
    }
    for r in rows("determinant") {
        near(determinant_dimension(r.f(0), 12), r.f(1), 1e-12);
    }
    for r in rows("enclose") {
        let e = enclose_dimension(r.c(0), &Options { spacing: r.f(2), ..Options::default() });
        near(e.dim, r.f(3), 2e-5);
        near(e.lo, r.f(4), 1e-3);
        near(e.hi, r.f(5), 1e-3);
        near(e.points as f64, r.f(6), 0.01);
    }
}

#[test]
fn locks() {
    for ray in rows("lock").chunk_by(|a, b| (a.0[0], a.0[1]) == (b.0[0], b.0[1])) {
        let got = lock_dimension(ray[0].f(1), &scan_ray(ray[0].f(0)));
        assert_eq!(got.len(), ray.len());
        for (l, r) in got.iter().zip(ray) {
            near(l.r, r.f(2), 1e-4);
            near(l.dim, r.f(3), 1e-3);
            assert_eq!([l.connected, l.clamped, l.approximate], [4, 5, 6].map(|i| r.f(i) == 1.0));
        }
    }
}

#[test]
fn bulbs_and_the_way_between() {
    for r in rows("bulb") {
        let c = Bulb::new(r.f(0) as u32, r.f(1) as u32).at(r.c(2));
        near(c[0], r.f(4), 1e-13);
        near(c[1], r.f(5), 1e-13);
    }
    for r in rows("rest") {
        let x = rest_point(r.f(0) as u32, r.f(1) as u32, r.f(2)).unwrap();
        near(x.lambda, r.f(3), 1e-12);
        near(x.dim, r.f(4), 1e-12);
        assert_eq!(x.clamped, r.f(5) == 1.0);
    }
    let stop = |start, end, p, q| Stop { start, end, p, q };
    let t = Tour::new(&[stop(0.0, 20.0, 1, 3), stop(20.0, 23.0, 1, 16), stop(23.0, 50.0, 2, 5)], 1.45).unwrap();
    for r in rows("tour") {
        let x = t.at(r.f(0), r.c(1));
        assert_eq!(x.stop as f64, r.f(3));
        near(x.c[0], r.f(4), 1e-12);
        near(x.c[1], r.f(5), 1e-12);
    }
}

/// Skipping steps gives what taking them one by one does, and leaves offsets a shader can hold.
#[test]
fn skipped_steps() {
    let c = c_from_multiplier(1.0 / 3.0, 1.06);
    let mut s = 11u32;
    let word: Vec<u8> = (0..600).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s & 1) as u8 }).collect();
    let orbit = Reference::new(&encode(&word, c, precision_for(&word, c, 128)), c, 1200).z;
    let (table, depth) = (SkipTable::new(&orbit, 2f64.powi(-19)), depth_profile(&word, c));
    for k in [0, 40, 250, 560] {
        let r = -depth[k] - 1.0;
        let skipped = table.at(r);
        for i in 0..12 {
            let a = f64::from(i) * 2.4;
            let (mut d, size) = ([r.exp2() * a.cos(), r.exp2() * a.sin()], (skipped.log2 + r).exp2());
            for z in &orbit[..skipped.steps] {
                d = mul([2.0 * z[0] + d[0], 2.0 * z[1] + d[1]], d);
            }
            let b = skipped.arg + a;
            assert!((d[0] - size * b.cos()).hypot(d[1] - size * b.sin()) < 1e-4 * size, "symbol {k}, {} steps", skipped.steps);
            if k >= 40 {
                assert!(size > 1e-9 && size < 1e-3 && skipped.steps > k / 2, "offset {size}");
            }
        }
    }
    let steps: Vec<usize> = (-160..=2).map(|r| table.at(f64::from(r)).steps).collect();
    assert!(steps.is_sorted_by(|a, b| a >= b) && steps[162] == 0, "a wider view skips less");
}
