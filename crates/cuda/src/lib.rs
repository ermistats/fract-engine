//! Julia sets at any depth on an NVIDIA GPU.
//!
//! The arbitrary-precision part, the reference orbit, stays on the CPU. The card gets it in f64 and follows
//! every pixel through it (`kernels/julia.cu`). Nothing from CUDA is needed to build or to start: the
//! driver's library is opened when a card is asked for, and [`Gpu::open`] says why when there is none.
//! The kernel travels as PTX, which the driver compiles for the card it finds.
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, DeviceRepr, DriverError, LaunchConfig, PushKernelArg};
use fract_core::perturb::{DeepJulia, Reference};
use fract_core::raster::{JuliaJob, taps};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

#[cfg(has_ptx)]
const KERNEL: Option<&str> = Some(include_str!("../kernels/julia.ptx"));
#[cfg(not(has_ptx))]
const KERNEL: Option<&str> = None;

/// Mirrors Params in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Params {
    px: f64,
    cos_turn: f64,
    sin_turn: f64,
    width: i32,
    height: i32,
    taps: i32,
    max_iter: i32,
    main_steps: i32,
    main_levels: i32,
    crit_steps: i32,
    crit_levels: i32,
    accelerate: i32,
    periodic: i32,
    plain: i32,
    reserved: i32,
    hue: f32,
    pulse: f32,
    glow: f32,
    detail: f32,
    bg: [f32; 3],
    stops: [f32; 12],
}
// what the compiled kernel says it takes: .param .align 8 .b8 julia_param_0[152]
const _: () = assert!(size_of::<Params>() == 152 && align_of::<Params>() == 8);
// SAFETY: plain numbers without padding inside, laid out as in C.
unsafe impl DeviceRepr for Params {}

/// A reference orbit as the kernel reads it.
struct Flat {
    z: Vec<f64>,
    blocks: Vec<f64>,
    first: Vec<i32>,
}
impl Flat {
    fn new(r: &Reference) -> Self {
        let (blocks, first) = r.flat_blocks();
        Flat { z: r.z.concat(), blocks: blocks.concat(), first }
    }
    fn levels(&self) -> i32 {
        self.first.len() as i32 - 1
    }
}

struct Scene {
    params: Params,
    main: Flat,
    crit: Flat,
}
impl Scene {
    fn new(j: &JuliaJob, engine: &DeepJulia) -> Self {
        let (main, crit) = (Flat::new(&engine.main), Flat::new(&engine.critical));
        let l = &j.look;
        let single = |c: [f64; 3]| c.map(|v| v as f32);
        let mut stops = [0.0; 12];
        for (out, stop) in stops.chunks_exact_mut(3).zip(l.palette.stops) {
            out.copy_from_slice(&single(stop));
        }
        let params = Params {
            px: 2.0 * j.scale / j.width.min(j.height) as f64,
            cos_turn: j.turn.cos(),
            sin_turn: j.turn.sin(),
            width: j.width as i32,
            height: j.height as i32,
            taps: taps(j.taps).len() as i32,
            max_iter: j.max_iter.min(engine.max_iter) as i32,
            main_steps: engine.main.steps() as i32,
            main_levels: main.levels(),
            crit_steps: engine.critical.steps() as i32,
            crit_levels: crit.levels(),
            accelerate: i32::from(engine.accelerate),
            periodic: i32::from(l.periodic),
            plain: i32::from(l.plain),
            reserved: 0,
            hue: l.hue as f32,
            pulse: l.pulse as f32,
            glow: l.glow as f32,
            detail: l.detail as f32,
            bg: single(l.palette.bg),
            stops,
        };
        Scene { params, main, crit }
    }
}

/// Seconds one launch should take. Windows resets a card that does not answer for two.
const LAUNCH: f64 = 0.1;

pub struct Gpu {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    pub name: String,
    /// Bytes.
    pub memory: usize,
    /// Pixels a launch: found while running, so slow cards and deep views get smaller ones.
    batch: AtomicUsize,
}

fn text(e: DriverError) -> String {
    format!("CUDA: {e:?}")
}

impl Gpu {
    /// The first card, or why there is none.
    pub fn open() -> Result<Self, String> {
        let ptx = KERNEL.ok_or("built without the CUDA kernel")?;
        // SAFETY: only tries to open the driver's library
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err("no NVIDIA driver".into());
        }
        let context = CudaContext::new(0).map_err(text)?;
        let kernel = context.load_module(ptx.into()).and_then(|m| m.load_function("julia")).map_err(text)?;
        Ok(Gpu {
            name: context.name().map_err(text)?,
            memory: context.total_mem().map_err(text)?,
            stream: context.default_stream(),
            kernel,
            batch: AtomicUsize::new(1 << 17),
        })
    }

    /// The same picture as `raster::julia`.
    pub fn julia(&self, job: &JuliaJob, engine: &DeepJulia) -> Result<Vec<u8>, String> {
        self.draw(&Scene::new(job, engine)).map_err(text)
    }

    fn draw(&self, s: &Scene) -> Result<Vec<u8>, DriverError> {
        let up = |f: &Flat| Ok::<_, DriverError>((self.stream.clone_htod(&f.z)?, self.stream.clone_htod(&f.blocks)?, self.stream.clone_htod(&f.first)?));
        let (main, crit) = (up(&s.main)?, up(&s.crit)?);
        let (width, height) = (s.params.width as usize, s.params.height as usize);
        let mut out = Vec::with_capacity(width * height * 3);
        let mut row = 0;
        while row < height {
            let batch = self.batch.load(Relaxed);
            let rows = (batch / width).clamp(1, height - row);
            let count = rows * width;
            let mut part = self.stream.alloc_zeros::<u8>(count * 3)?;
            let (first, n) = (row as i32, count as i32);
            let started = Instant::now();
            let mut launch = self.stream.launch_builder(&self.kernel);
            launch.arg(&s.params).arg(&first).arg(&n);
            launch.arg(&main.0).arg(&main.1).arg(&main.2);
            launch.arg(&crit.0).arg(&crit.1).arg(&crit.2);
            launch.arg(&mut part);
            // SAFETY: the arguments are the kernel's, in its order, and it writes 3·count bytes of `part`
            unsafe { launch.launch(LaunchConfig::for_num_elems(count as u32)) }?;
            self.stream.synchronize()?;
            // towards LAUNCH seconds, at most fourfold at a time
            let change = (LAUNCH / started.elapsed().as_secs_f64().max(1e-6)).clamp(0.25, 4.0);
            self.batch.store((count as f64 * change).clamp(4096.0, (1 << 26) as f64) as usize, Relaxed);
            out.extend(self.stream.clone_dtoh(&part)?);
            row += rows;
        }
        Ok(out)
    }
}

/// The kernel's own source on the CPU, on one thread: tests its logic where there is no card.
#[cfg(feature = "kernel-on-cpu")]
pub fn kernel_on_cpu(job: &JuliaJob, engine: &DeepJulia) -> Vec<u8> {
    unsafe extern "C" {
        fn julia_on_cpu(
            p: Params, row: i32, count: i32, main_z: *const f64, main_blocks: *const f64, main_first: *const i32,
            crit_z: *const f64, crit_blocks: *const f64, crit_first: *const i32, out: *mut u8,
        );
    }
    let s = Scene::new(job, engine);
    let mut out = vec![0; job.width * job.height * 3];
    // SAFETY: the buffers hold what the kernel reads, and out three bytes for each of width·height pixels
    unsafe {
        julia_on_cpu(
            s.params, 0, (job.width * job.height) as i32, s.main.z.as_ptr(), s.main.blocks.as_ptr(), s.main.first.as_ptr(),
            s.crit.z.as_ptr(), s.crit.blocks.as_ptr(), s.crit.first.as_ptr(), out.as_mut_ptr(),
        );
    }
    out
}

/// Share of pixels with a channel more than two levels apart. The two round their colours differently
/// (f32 against f64), and at the edge of the set neighbouring orbits part ways.
pub fn difference(a: &[u8], b: &[u8]) -> f64 {
    let n = a.chunks_exact(3).zip(b.chunks_exact(3)).filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 2)).count();
    n as f64 / (a.len() / 3) as f64
}
