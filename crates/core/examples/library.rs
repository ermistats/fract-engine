//! The README's example: solve a track from its samples.
use fract_core::audio::synth::{Groove, groove};
use fract_core::{dimension, isomorph::isomorph, pressure};

fn main() {
    let pcm = groove(&Groove::default()); // mono f32 at 22 050 Hz
    let iso = isomorph(&pcm);
    println!("c = {:?}, dim J = {:.4}", iso.lock.c, iso.lock.dim);
    let e = pressure::enclose_dimension([-1.0, 0.0], &Default::default());
    println!("dim J(-1) = {:.4} in [{:.4}, {:.4}]", e.dim, e.lo, e.hi);
    for l in dimension::lock_dimension(1.4, &dimension::scan_ray(1.0 / 3.0)) {
        println!("dim 1.4 on the 1/3 ray: c = {:?}, connected: {}", l.c, l.connected);
    }
}
