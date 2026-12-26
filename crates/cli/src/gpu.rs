//! `fract gpu`: the same pictures on the card and on the CPU, compared and timed.
use crate::player::{Engine, Player, Size};
use fract_core::audio::synth::{Groove, groove};
use fract_core::isomorph::isomorph;
use fract_core::perturb::DeepJulia;
use fract_core::raster::{self, JuliaJob, PALETTES};
use fract_cuda::{Gpu, difference};
use std::time::Instant;

/// Share of pixels that may differ: the edge of the set is chaotic.
const LIMIT: f64 = 0.003;

pub fn check() -> Result<bool, String> {
    let gpu = Gpu::open()?;
    println!("{}, {:.0} GB\n", gpu.name, gpu.memory as f64 / 1e9);
    println!("  {:<26}{:>10}{:>10}{:>9}{:>11}{:>10}", "1920×1080, 4 samples", "CPU ms", "GPU ms", "faster", "differ", "control");
    let pcm = groove(&Groove::default());
    let mut p = Player::new(isomorph(&pcm), pcm, PALETTES[0]);
    let size = Size { width: 1920, height: 1080, taps: 4, plain: false };
    let mut good = true;
    for (engine, t, name) in [
        (Engine::Julia, 20.0, "julia"),
        (Engine::Loop, 3.1, "loop, 1e10×"),
        (Engine::Address, 12.0, "address, a quarter down"),
        (Engine::Address, 47.0, "address, at the end"),
    ] {
        p.snap(t);
        let Some(job) = p.job(engine, Some(t), size) else { continue };
        let e = DeepJulia::new(job.c, &job.centre, job.max_iter);
        // the first run finds the batch size
        gpu.julia(&job, &e)?;
        let t0 = Instant::now();
        let fast = gpu.julia(&job, &e)?;
        let on_gpu = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let slow = raster::julia(&job, &e);
        let on_cpu = t0.elapsed().as_secs_f64() * 1e3;
        // the same comparison against a view 2 % larger has to fail
        let aside = gpu.julia(&JuliaJob { scale: job.scale * 1.02, centre: job.centre.clone(), ..job }, &e)?;
        let (same, control) = (difference(&fast, &slow), difference(&aside, &slow));
        let pass = same < LIMIT && control > 10.0 * LIMIT;
        good &= pass;
        println!("{} {name:<26}{on_cpu:>10.0}{on_gpu:>10.1}{:>8.1}×{:>9.3} %{:>8.1} %", if pass { '✓' } else { '✗' }, on_cpu / on_gpu, 100.0 * same, 100.0 * control);
    }
    println!("\n{}", if good { "the card draws what the CPU draws" } else { "the card and the CPU disagree" });
    Ok(good)
}
