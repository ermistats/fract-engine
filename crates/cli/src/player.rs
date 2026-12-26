//! What each engine draws at a given moment of the track.
use fract_core::audio::analyzer::Stats;
use fract_core::fixed::FixC;
use fract_core::isomorph::{Isomorph, loop_camera};
use fract_core::motion::Motion;
use fract_core::perturb::DeepJulia;
use fract_core::raster::{self, Figure, JuliaJob, Look, Palette, Slices, iterations_for_scale};
use fract_core::tour::Tour;
#[cfg(feature = "cuda")]
pub use fract_cuda::Gpu;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Engine {
    Julia,
    Loop,
    Address,
    Dragon,
}
impl Engine {
    pub const ALL: [(Engine, &'static str); 4] = [(Engine::Julia, "julia"), (Engine::Loop, "loop"), (Engine::Address, "address"), (Engine::Dragon, "dragon")];
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|e| e.1 == s).map(|e| e.0)
    }
}

/// Where the endless zoom starts: deep enough that linearisation error is far below a pixel.
const LOOP_SCALE: f64 = 1e-10;

#[derive(Clone, Copy)]
pub struct Size {
    pub width: usize,
    pub height: usize,
    pub taps: usize,
    /// For terminal cells: no fine lines.
    pub plain: bool,
}

/// Built without CUDA there is never a card.
#[cfg(not(feature = "cuda"))]
pub enum Gpu {}
#[cfg(not(feature = "cuda"))]
impl Gpu {
    pub fn open() -> Result<Self, String> {
        Err("built without CUDA".into())
    }
    pub fn julia(&self, _: &JuliaJob, _: &DeepJulia) -> Result<Vec<u8>, String> {
        match *self {}
    }
}

pub struct Player {
    /// Draws the Julia pictures when there is one.
    pub gpu: Option<Gpu>,
    pub iso: Isomorph,
    pub motion: Motion,
    pub tour: Option<Tour>,
    pcm: Vec<f32>,
    palette: Palette,
    /// The centre and c are fixed for loop and address: one reference orbit serves the whole track.
    deep: HashMap<Engine, DeepJulia>,
    dragons: HashMap<u32, (Figure, Slices)>,
}

impl Player {
    pub fn new(iso: Isomorph, pcm: Vec<f32>, palette: Palette) -> Self {
        Player { gpu: None, motion: Motion::new(&iso.analysis), tour: iso.tour(), iso, pcm, palette, deep: HashMap::new(), dragons: HashMap::new() }
    }
    pub fn stats(&self) -> Stats {
        self.iso.analysis.stats
    }
    pub fn snap(&mut self, t: f64) {
        self.motion.snap(&self.iso.analysis, t);
    }
    pub fn tick(&mut self, dt: f64, t: f64, playing: bool) {
        self.motion.update(&self.iso.analysis, dt, t, playing);
    }

    /// The Julia picture of a moment, None for the dragon. Without a time: the portrait of the track.
    pub fn job(&self, engine: Engine, t: Option<f64>, size: Size) -> Option<JuliaJob> {
        let iso = &self.iso;
        let m = &self.motion;
        let look = Look { pulse: t.map_or(0.0, |_| m.pulse), glow: m.amp, detail: m.tex, plain: size.plain, ..Look::new(self.palette) };
        let base = |c, centre, scale, max_iter| JuliaJob { c, centre, scale, turn: 0.0, look, width: size.width, height: size.height, taps: size.taps, max_iter };
        match engine {
            Engine::Julia => Some(base(t.map_or(iso.lock.c, |t| m.c(iso, self.tour.as_ref(), t)), FixC::zero(64), 1.5, 600)),
            Engine::Loop => {
                let cam = loop_camera(iso.cycle.as_ref()?, iso.word.len(), t.unwrap_or(0.0) / (8.0 * iso.bar.slot), LOOP_SCALE);
                let job = base(iso.lock.c, iso.cycle_centre.clone()?, cam.scale, 3000);
                Some(JuliaJob { turn: cam.turn, look: Look { periodic: true, ..look }, ..job })
            }
            Engine::Address => {
                let scale = (-iso.depth_at(t.unwrap_or(self.stats().duration))).exp2();
                Some(base(iso.lock.c, iso.address.clone(), scale, iterations_for_scale(scale)))
            }
            Engine::Dragon => None,
        }
    }

    pub fn frame(&mut self, engine: Engine, t: Option<f64>, size: Size) -> Vec<u8> {
        let Some(job) = self.job(engine, t, size) else { return self.dragon(t, size) };
        if engine == Engine::Julia {
            return self.draw(&job, &DeepJulia::new(job.c, &job.centre, job.max_iter));
        }
        let deepest = self.iso.depth_at(self.stats().duration);
        let e = self.deep.remove(&engine).unwrap_or_else(|| {
            let iter = if engine == Engine::Address { iterations_for_scale((-deepest).exp2()) } else { job.max_iter };
            DeepJulia::new(job.c, &job.centre, iter)
        });
        let picture = self.draw(&job, &e);
        self.deep.insert(engine, e);
        picture
    }
    /// On the card if there is one. A card that fails is given up, not the picture.
    fn draw(&mut self, job: &JuliaJob, engine: &DeepJulia) -> Vec<u8> {
        match self.gpu.as_ref().map(|g| g.julia(job, engine)) {
            Some(Ok(picture)) => return picture,
            Some(Err(e)) => {
                eprintln!("going on without the GPU: {e}");
                self.gpu = None;
            }
            None => {}
        }
        raster::julia(job, engine)
    }

    pub fn dragon(&mut self, t: Option<f64>, size: Size) -> Vec<u8> {
        // about one cell per pixel of the figure's area
        let order = ((size.width * size.height) as f64 * 0.28).log2().round().clamp(8.0, 18.0) as u32;
        let duration = self.stats().duration;
        let (figure, slices) = self.dragons.entry(order).or_insert_with(|| (Figure::new(order), Slices::new(&self.pcm, &self.iso.analysis.features.freq, order)));
        raster::dragon_picture(figure, slices, &Look::new(self.palette), size.width, size.height, t.map(|t| (t / duration).min(1.0)))
    }
}
