//! A track argument: an audio file, or synth:… for a generated one.
use fract_core::audio::SAMPLE_RATE;
use fract_core::audio::resample::resample;
use fract_core::audio::synth::{Groove, dyad, groove};
use std::fs::File;
use std::io::ErrorKind;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub struct Sound {
    /// Interleaved.
    pub samples: Vec<f32>,
    pub channels: usize,
    pub rate: f64,
}
pub struct Track {
    pub name: String,
    /// None for generated ones.
    pub path: Option<String>,
    pub sound: Sound,
    /// Mono at the analysis rate.
    pub pcm: Vec<f32>,
}

fn ratio(s: &str) -> Result<f64, String> {
    let (a, b) = s.split_once('/').unwrap_or((s, "1"));
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(a), Ok(b)) if a / b > 1.0 && a / b < 4.0 => Ok(a / b),
        _ => Err(format!("\"{s}\" is not a ratio between 1 and 4, e.g. 3/2")),
    }
}

/// synth:3/2 is two notes, synth:groove[:ratio[:pattern[:bpm]]] a beat.
fn synth(spec: &str) -> Result<Vec<f32>, String> {
    let mut parts = spec.split(':');
    let kind = parts.next().unwrap_or("");
    if kind != "groove" {
        return Ok(dyad(ratio(kind)?, 8.0));
    }
    let mut g = Groove::default();
    if let Some(r) = parts.next().filter(|s| !s.is_empty()) {
        g.ratio = ratio(r)?;
    }
    if let Some(p) = parts.next().filter(|s| !s.is_empty()) {
        if !(2..=16).contains(&p.len()) || !p.bytes().all(|b| b == b'0' || b == b'1') {
            return Err(format!("\"{p}\" is not a pattern of 0s and 1s"));
        }
        g.pattern = p;
    }
    if let Some(b) = parts.next() {
        g.bpm = b.parse().ok().filter(|b| (30.0..=300.0).contains(b)).ok_or(format!("\"{b}\" is not a tempo"))?;
    }
    Ok(groove(&g))
}

fn decode(path: &Path) -> Result<Sound, Error> {
    let mut hint = Hint::new();
    if let Some(e) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(e);
    }
    let stream = MediaSourceStream::new(Box::new(File::open(path)?), Default::default());
    let options = FormatOptions { enable_gapless: true, ..Default::default() };
    let mut format = symphonia::default::get_probe().format(&hint, stream, &options, &MetadataOptions::default())?.format;
    let track = format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL).ok_or(Error::Unsupported("no audio in it"))?;
    let id = track.id;
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut sound = Sound { samples: Vec::new(), channels: 0, rate: 0.0 };
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(Error::ResetRequired) => break,
            Err(Error::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        };
        if packet.track_id() != id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio) => {
                let spec = *audio.spec();
                let mut b = SampleBuffer::<f32>::new(audio.capacity() as u64, spec);
                b.copy_interleaved_ref(audio);
                (sound.channels, sound.rate) = (spec.channels.count(), f64::from(spec.rate));
                sound.samples.extend_from_slice(b.samples());
            }
            // a damaged packet is a click, not the end
            Err(Error::DecodeError(_)) => {}
            Err(e) => return Err(e),
        }
    }
    if sound.samples.is_empty() { Err(Error::Unsupported("no audio in it")) } else { Ok(sound) }
}

pub fn load(arg: &str) -> Result<Track, String> {
    let track = if let Some(spec) = arg.strip_prefix("synth:") {
        let pcm = synth(spec)?;
        Track { name: arg.into(), path: None, sound: Sound { samples: pcm.clone(), channels: 1, rate: SAMPLE_RATE }, pcm }
    } else {
        let path = Path::new(arg);
        if !path.is_file() {
            return Err(format!("no such file: {arg}"));
        }
        let sound = decode(path).map_err(|e| format!("cannot read {arg}: {e}"))?;
        let n = sound.channels as f32;
        let mono: Vec<f32> = sound.samples.chunks_exact(sound.channels).map(|f| f.iter().sum::<f32>() / n).collect();
        let pcm = resample(&mono, sound.rate, SAMPLE_RATE);
        Track { name: path.file_name().unwrap_or_default().to_string_lossy().into(), path: Some(arg.into()), sound, pcm }
    };
    if track.pcm.len() < SAMPLE_RATE as usize { Err("the track is shorter than a second".into()) } else { Ok(track) }
}
