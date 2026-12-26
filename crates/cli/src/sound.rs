//! Playback through the system's default output. Its position is the clock the pictures follow.
use crate::track::Sound;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

#[derive(Default)]
struct State {
    /// Position in source frames, as f64 bits.
    at: AtomicU64,
    paused: AtomicBool,
}

pub struct Output {
    state: Arc<State>,
    rate: f64,
    #[cfg(feature = "sound")]
    _stream: cpal::Stream,
}

impl Output {
    #[cfg(feature = "sound")]
    pub fn new(sound: Sound) -> Result<Self, String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        let device = cpal::default_host().default_output_device().ok_or("no sound output")?;
        let config = device.default_output_config().map_err(|e| e.to_string())?;
        let state = Arc::new(State::default());
        let (shared, rate) = (state.clone(), sound.rate);
        let (channels, step) = (config.channels() as usize, rate / f64::from(config.sample_rate().0));
        let frames = sound.samples.len() / sound.channels;
        // the source channel for each output channel: mono goes everywhere
        let sample = move |frame: usize, c: usize| sound.samples.get(frame * sound.channels + c.min(sound.channels - 1)).copied().unwrap_or(0.0);
        let fill = move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
            let mut at = f64::from_bits(shared.at.load(Relaxed));
            let paused = shared.paused.load(Relaxed);
            for frame in out.chunks_mut(channels) {
                let (i, k) = (at as usize, at.fract() as f32);
                for (c, s) in frame.iter_mut().enumerate() {
                    *s = if paused || i + 1 >= frames { 0.0 } else { sample(i, c) * (1.0 - k) + sample(i + 1, c) * k };
                }
                if !paused {
                    at += step;
                }
            }
            shared.at.store(at.to_bits(), Relaxed);
        };
        let stream = device.build_output_stream(&config.into(), fill, |e| eprintln!("sound: {e}"), None).map_err(|e| e.to_string())?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(Output { state, rate, _stream: stream })
    }
    #[cfg(not(feature = "sound"))]
    pub fn new(_: Sound) -> Result<Self, String> {
        Err("built without sound".into())
    }

    pub fn time(&self) -> f64 {
        f64::from_bits(self.state.at.load(Relaxed)) / self.rate
    }
    pub fn seek(&self, t: f64) {
        self.state.at.store((t * self.rate).to_bits(), Relaxed);
    }
    pub fn pause(&self, on: bool) {
        self.state.paused.store(on, Relaxed);
    }
}
