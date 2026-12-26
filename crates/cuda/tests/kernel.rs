//! The CUDA kernel's source, compiled for the CPU, against the Rust engine.
#![cfg(feature = "kernel-on-cpu")]
use fract_core::fixed::FixC;
use fract_core::itinerary::{depth_profile, encode, precision_for};
use fract_core::perturb::DeepJulia;
use fract_core::raster::{JuliaJob, Look, PALETTES, iterations_for_scale, julia};
use fract_core::rotation::c_from_multiplier;
use fract_cuda::{difference, kernel_on_cpu};

fn job(c: [f64; 2], centre: FixC, scale: f64, taps: usize) -> JuliaJob {
    let look = Look { pulse: 0.3, glow: 0.7, ..Look::new(PALETTES[0]) };
    JuliaJob { c, centre, scale, turn: 0.4, look, width: 200, height: 150, taps, max_iter: iterations_for_scale(scale) }
}
fn compare(j: &JuliaJob) -> f64 {
    let e = DeepJulia::new(j.c, &j.centre, j.max_iter);
    difference(&julia(j, &e), &kernel_on_cpu(j, &e))
}

#[test]
fn at_the_surface() {
    for (t, r) in [(1.0 / 3.0, 1.1248), (0.2, 1.1634), (0.4, 0.9)] {
        for taps in [1, 2, 4, 9] {
            let d = compare(&job(c_from_multiplier(t, r), FixC::zero(64), 1.5, taps));
            assert!(d < 0.003, "{t} {r} with {taps} samples: {:.2} % differ", 100.0 * d);
        }
    }
}

#[test]
fn at_depth() {
    let c = c_from_multiplier(1.0 / 3.0, 1.1248);
    let word: Vec<u8> = (0..900u32).map(|i| (i.wrapping_mul(2_654_435_769) >> 31) as u8).collect();
    let depth = depth_profile(&word, c);
    let centre = encode(&word, c, precision_for(&word, c, 128));
    for target in [30.0, 200.0, 700.0] {
        let d = depth.iter().copied().find(|d| *d > target).unwrap_or(target);
        let j = job(c, centre.clone(), (-d).exp2(), 1);
        let same = compare(&j);
        assert!(same < 0.003, "2^{d:.0}: {:.2} % differ", 100.0 * same);
        // control: the same comparison with a slightly different view has to fail
        let e = DeepJulia::new(c, &centre, j.max_iter);
        let other = JuliaJob { scale: j.scale * 1.1, centre: centre.clone(), ..j };
        assert!(difference(&julia(&other, &e), &kernel_on_cpu(&job(c, centre.clone(), (-d).exp2(), 1), &e)) > 0.05);
    }
}
