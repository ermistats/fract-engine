//! A track as a film, frame by frame. Through ffmpeg into a video with its sound, or as numbered PNGs.
use crate::player::{Engine, Player, Size};
use std::io::{ErrorKind, Write};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

pub struct Film<'a> {
    pub engine: Engine,
    pub size: Size,
    pub fps: f64,
    pub from: f64,
    pub seconds: f64,
    /// The file to take the sound from.
    pub sound: Option<&'a str>,
    /// A video file, or a folder for the frames.
    pub out: &'a str,
}

enum Sink {
    Video(Child),
    Frames,
}

impl Film<'_> {
    fn encoder(&self) -> Result<Child, String> {
        let Size { width, height, .. } = self.size;
        if width % 2 != 0 || height % 2 != 0 {
            return Err("a video needs an even width and height".into());
        }
        let mut c = Command::new("ffmpeg");
        c.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{width}x{height}"), "-r", &self.fps.to_string(), "-i", "-"]);
        if let Some(path) = self.sound {
            c.args(["-ss", &self.from.to_string(), "-i", path, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "256k", "-shortest"]);
        }
        c.args(["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.out]);
        c.stdin(Stdio::piped()).spawn().map_err(|e| match e.kind() {
            ErrorKind::NotFound => "ffmpeg is not installed: give --out a folder name to get the frames as PNGs".into(),
            _ => format!("ffmpeg: {e}"),
        })
    }

    pub fn write(&self, player: &mut Player) -> Result<(), String> {
        let video = [".mp4", ".mkv", ".mov"].iter().any(|e| self.out.to_lowercase().ends_with(e));
        let mut sink = if video {
            Sink::Video(self.encoder()?)
        } else {
            std::fs::create_dir_all(self.out).map_err(|e| format!("cannot create {}: {e}", self.out))?;
            Sink::Frames
        };
        let frames = (self.seconds * self.fps).round() as usize;
        player.snap(self.from);
        let start = Instant::now();
        for i in 0..frames {
            let t = self.from + i as f64 / self.fps;
            player.tick(1.0 / self.fps, t, true);
            let picture = player.frame(self.engine, Some(t), self.size);
            match &mut sink {
                Sink::Video(ffmpeg) => {
                    let pipe = ffmpeg.stdin.as_mut().ok_or("ffmpeg closed its input")?;
                    pipe.write_all(&picture).map_err(|e| format!("ffmpeg stopped: {e}"))?;
                }
                Sink::Frames => crate::write_png(&format!("{}/{i:06}.png", self.out), &picture, self.size.width, self.size.height)?,
            }
            let rate = (i + 1) as f64 / start.elapsed().as_secs_f64();
            eprint!("\r{} of {frames} frames, {rate:.1} a second, {:.0} s left   ", i + 1, (frames - i - 1) as f64 / rate);
        }
        eprintln!();
        if let Sink::Video(mut ffmpeg) = sink {
            drop(ffmpeg.stdin.take());
            if !ffmpeg.wait().map_err(|e| e.to_string())?.success() {
                return Err("ffmpeg failed".into());
            }
        }
        println!("{}  {frames} frames in {:.1} s on the {}", self.out, start.elapsed().as_secs_f64(), if player.gpu.is_some() { "GPU" } else { "CPU" });
        Ok(())
    }
}
