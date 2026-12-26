//! PCM to numbers. Everything works on mono samples at [`SAMPLE_RATE`].
pub mod analyzer;
pub mod fft;
pub mod harmony;
pub mod live;
pub mod multifractal;
pub mod progression;
pub mod resample;
pub mod rhythm;
pub mod synth;

pub const SAMPLE_RATE: f64 = 22050.0;
pub const FRAME: usize = 2048;
pub const HOP: usize = 512;
/// Feature frames per second.
pub const FPS: f64 = SAMPLE_RATE / HOP as f64;
