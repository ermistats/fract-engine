mod play;
mod player;
mod report;
mod sound;
mod terminal;
mod track;

use fract_core::isomorph::isomorph;
use fract_core::raster::PALETTES;
use fract_core::verify::GROUPS;
use player::{Engine, Player, Size};
use std::collections::HashMap;
use std::process::ExitCode;
use std::time::Instant;

fn usage() -> String {
    let names = |v: Vec<&str>| v.join("|");
    format!(
        "fract: music as dynamical systems

  fract play    <track> [--engine {}] [--mute] [--from s] [--seconds s]
  fract analyze <track> [--json]
  fract render  <track> [--engine …] [--at s] [--size 1200x900] [--samples 4] [--out file.png]
  fract verify  [group …] [--markdown]

  <track>  an audio file (mp3, m4a, flac, ogg, wav, aiff), or a generated one:
           synth:3/2                         two notes a fifth apart
           synth:groove[:ratio[:bar[:bpm]]]  e.g. synth:groove:5/4:10010010:124

  --palette {}
",
        names(Engine::ALL.map(|e| e.1).to_vec()),
        names(PALETTES.map(|p| p.id).to_vec()),
    )
}

const FLAGS: [&str; 4] = ["mute", "json", "markdown", "help"];
const VALUES: [&str; 8] = ["engine", "palette", "at", "size", "samples", "out", "from", "seconds"];

struct Args {
    words: Vec<String>,
    options: HashMap<String, String>,
}
impl Args {
    fn parse(mut it: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut a = Args { words: Vec::new(), options: HashMap::new() };
        while let Some(w) = it.next() {
            let Some(name) = w.strip_prefix("--").or(if w == "-h" { Some("help") } else { None }) else {
                a.words.push(w);
                continue;
            };
            let (name, inline) = name.split_once('=').map_or((name, None), |(n, v)| (n, Some(v.to_string())));
            let value = if FLAGS.contains(&name) {
                String::new()
            } else if VALUES.contains(&name) {
                inline.or_else(|| it.next()).ok_or(format!("--{name} needs a value"))?
            } else {
                return Err(format!("unknown option --{name}"));
            };
            a.options.insert(name.into(), value);
        }
        Ok(a)
    }
    fn has(&self, name: &str) -> bool {
        self.options.contains_key(name)
    }
    fn text<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        self.options.get(name).map_or(default, String::as_str)
    }
    fn number(&self, name: &str) -> Result<Option<f64>, String> {
        self.options.get(name).map(|v| v.parse().map_err(|_| format!("--{name} \"{v}\" is not a number"))).transpose()
    }
}

fn verify(names: &[String], markdown: bool) -> Result<bool, String> {
    if let Some(n) = names.iter().find(|n| !GROUPS.iter().any(|g| g.0 == n.as_str())) {
        return Err(format!("no check group \"{n}\" ({})", GROUPS.map(|g| g.0).join(", ")));
    }
    if markdown {
        println!("| | Claim | Expected | Measured |\n|---|---|---|---|");
    }
    let (mut total, mut failed) = (0, 0);
    for (_, run) in GROUPS.iter().filter(|g| names.is_empty() || names.iter().any(|n| n == g.0)) {
        for (i, c) in run().iter().enumerate() {
            let mark = if c.pass { '✓' } else { '✗' };
            if markdown {
                println!("| {mark} | {}: {} | {} | {} |", c.group, c.claim.replace('|', "\\|"), c.expected.replace('|', "\\|"), c.got);
            } else {
                if i == 0 {
                    println!("\n{}", c.group);
                }
                println!("  {mark} {}\n      want {}   got {}", c.claim, c.expected, c.got);
            }
            total += 1;
            failed += usize::from(!c.pass);
        }
    }
    if !markdown {
        println!("\n{} of {total} passed", total - failed);
    }
    Ok(failed == 0)
}

fn write_png(path: &str, rgb: &[u8], width: usize, height: usize) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("cannot write {path}: {e}"))?;
    let mut png = png::Encoder::new(std::io::BufWriter::new(file), width as u32, height as u32);
    png.set_color(png::ColorType::Rgb);
    png.set_depth(png::BitDepth::Eight);
    png.set_filter(png::FilterType::Up);
    png.write_header().and_then(|mut w| w.write_image_data(rgb)).map_err(|e| format!("cannot write {path}: {e}"))
}

fn run() -> Result<bool, String> {
    let args = Args::parse(std::env::args().skip(1))?;
    let Some(command) = args.words.first().filter(|_| !args.has("help")) else {
        print!("{}", usage());
        return Ok(true);
    };
    if command == "verify" {
        return verify(&args.words[1..], args.has("markdown"));
    }
    if !["play", "analyze", "render"].contains(&command.as_str()) {
        return Err(format!("unknown command \"{command}\"\n\n{}", usage()));
    }
    let engine = args.text("engine", "julia");
    let engine = Engine::parse(engine).ok_or(format!("no engine \"{engine}\""))?;
    let palette = args.text("palette", "tide");
    let palette = *PALETTES.iter().find(|p| p.id == palette).ok_or(format!("no palette \"{palette}\""))?;
    let track = track::load(args.words.get(1).ok_or(format!("{command} needs a track\n\n{}", usage()))?)?;
    let iso = isomorph(&track.pcm);
    if command == "analyze" {
        println!("{}", if args.has("json") { report::json(&iso, &track.name) } else { report::report(&iso, &track.name) });
        return Ok(true);
    }

    let mut player = Player::new(iso, track.pcm, palette);
    let duration = player.stats().duration;
    if command == "play" {
        let from = args.number("from")?.unwrap_or(0.0).clamp(0.0, duration - 0.1);
        let sound = if args.has("mute") { None } else { sound::Output::new(track.sound).map_err(|e| eprintln!("playing without sound: {e}")).ok() };
        play::play(&mut player, engine, sound, from, args.number("seconds")?).map_err(|e| e.to_string())?;
        return Ok(true);
    }

    let at = args.number("at")?;
    if let Some(t) = at {
        if !(0.0..=duration).contains(&t) {
            return Err(format!("--at must be within 0 and {duration:.1}"));
        }
        player.snap(t);
    }
    let taps = args.number("samples")?.map_or(4, |n| n as usize);
    // without --out the picture goes to the terminal itself
    let Some(out) = args.options.get("out") else {
        let width = crossterm::terminal::size().map_or(100, |s| s.0 as usize).clamp(20, 160);
        let picture = player.frame(engine, at, Size { width, height: width * 9 / 32 * 2, taps, plain: true });
        println!("{}", terminal::blocks(&picture, width, terminal::truecolor()));
        return Ok(true);
    };
    let size = args.text("size", "1200x900");
    let (width, height) = size
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
        .filter(|&(w, h): &(usize, usize)| w >= 16 && h >= 16 && w * h <= 1_000_000_000)
        .ok_or(format!("bad --size \"{size}\", expected e.g. 1200x900"))?;
    let t0 = Instant::now();
    let picture = player.frame(engine, at, Size { width, height, taps, plain: false });
    let seconds = t0.elapsed().as_secs_f64();
    write_png(out, &picture, width, height)?;
    println!("{out}  {width}×{height}  {seconds:.2} s");
    Ok(true)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("fract: {e}");
            ExitCode::FAILURE
        }
    }
}
