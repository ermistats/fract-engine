//! Times the heavy steps: cargo run --release --example speed
use fract_core::dimension::{lock_dimension, scan_ray};
use fract_core::pressure::{Options, determinant_dimension, enclose_dimension};
use fract_core::rotation::c_from_multiplier;
use std::time::Instant;

fn time<T>(name: &str, f: impl Fn() -> T) {
    f();
    let t = Instant::now();
    for _ in 0..5 {
        std::hint::black_box(f());
    }
    println!("{name} {:.1}", t.elapsed().as_secs_f64() * 200.0);
}

fn main() {
    let o = |spacing| Options { spacing, ..Options::default() };
    time("scan", || scan_ray(1.0 / 3.0));
    time("lock", || lock_dimension(1.6, &scan_ray(2.0 / 7.0)));
    time("rabbit", || enclose_dimension([-0.12256116687665, 0.74486176661974], &o(0.05)));
    time("fifth", || enclose_dimension(c_from_multiplier(0.2, 1.1634), &o(0.05)));
    time("determinant", || determinant_dimension(-5.0, 12));
}
