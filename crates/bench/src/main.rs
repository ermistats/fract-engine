//! cargo run --release -p fract-bench -- [excerpts] [--markdown]
//!
//! GuitarSet (Xi et al. 2018, CC BY 4.0): 360 excerpts of about 30 s by six guitarists, half accompaniment
//! and half solo, recorded to a click with every note annotated. The clips are streamed from a public copy
//! on Hugging Face, analysed in memory and dropped: never written to disk, not part of this repository.
//! Anonymous clients get on the order of 100 requests in 5 minutes, so clips are read one at a time and the
//! program waits when it is told to. Downloads go through the system's curl.
mod score;

use fract_core::audio::progression::CLASSES;
use fract_core::audio::resample::resample;
use fract_core::audio::{SAMPLE_RATE, analyzer, harmony};
use score::{Note, cosine, intervals, matched, rank, sounding, tempo};
use serde_json::Value;
use std::process::{Command, ExitCode};
use std::thread::sleep;
use std::time::Duration;

const API: &str = "https://datasets-server.huggingface.co/rows?dataset=jhartquist%2Fguitarset&config=default&split=train";
/// Excerpts there are, and rows per request: the API scans at most 300 MB for one.
const TOTAL: usize = 360;
const BATCH: usize = 4;
const BREATH: Duration = Duration::from_millis(500);
/// The host's rate window, s.
const WINDOW: u64 = 300;
/// The harmony analyser's frames: 8192 samples every 4096.
const HOP: usize = 4096;

struct Scores {
    solo: bool,
    tempo: f64,
    bpm: f64,
    hits: usize,
    found: usize,
    notes: usize,
    /// Interval class reported for the excerpt.
    interval: Option<usize>,
    truth: [f64; CLASSES],
    heard: [f64; CLASSES],
}

/// Status, headers in lower case, body.
fn request(url: &str) -> Result<(u16, String, Vec<u8>), String> {
    let r = Command::new("curl").args(["-sSL", "-i", "--max-time", "120", url]).output().map_err(|e| format!("curl: {e}"))?;
    if !r.status.success() {
        return Err(String::from_utf8_lossy(&r.stderr).trim().to_string());
    }
    // one block of headers per redirect, then the body
    let (mut head, mut body) = (String::new(), &r.stdout[..]);
    while body.starts_with(b"HTTP/") {
        let end = body.windows(4).position(|w| w == b"\r\n\r\n").ok_or("cut off")?;
        head = String::from_utf8_lossy(&body[..end]).to_lowercase();
        body = &body[end + 4..];
    }
    let status = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or("no status")?;
    Ok((status, head, body.to_vec()))
}

/// Seconds to wait after a 429: one header or the other says it; without either, a whole window.
fn patience(head: &str) -> u64 {
    let header = |name: &str| head.lines().find_map(|l| l.strip_prefix(name)).map(str::trim);
    let reset = header("ratelimit:").and_then(|v| v.split("t=").nth(1)).map(|v| v.chars().take_while(char::is_ascii_digit).collect::<String>());
    header("retry-after:").map(str::to_string).or(reset).and_then(|v| v.parse::<u64>().ok()).map_or(WINDOW, |s| s + 1)
}

fn get(url: &str) -> Result<Vec<u8>, String> {
    let mut last = String::new();
    for i in 1..=5 {
        let wait = match request(url) {
            Ok((200, _, body)) => return Ok(body),
            Ok((status, head, _)) => {
                last = format!("status {status}");
                if status == 429 { patience(&head) } else { 3 * i }
            }
            Err(e) => {
                last = e;
                3 * i
            }
        };
        if wait > 10 {
            eprintln!("the host asks to wait: going on in {wait} s");
        }
        sleep(Duration::from_secs(wait));
    }
    Err(last)
}

fn wav(bytes: &[u8]) -> Result<Vec<f32>, hound::Error> {
    let mut r = hound::WavReader::new(bytes)?;
    let s = r.spec();
    let samples: Vec<f32> = match s.sample_format {
        hound::SampleFormat::Float => r.samples().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => r.samples::<i32>().map(|x| x.map(|x| (f64::from(x) / f64::from(s.bits_per_sample - 1).exp2()) as f32)).collect::<Result<_, _>>()?,
    };
    let mono: Vec<f32> = samples.chunks_exact(s.channels.into()).map(|c| c.iter().sum::<f32>() / c.len() as f32).collect();
    Ok(resample(&mono, f64::from(s.sample_rate), SAMPLE_RATE))
}

fn listen(row: &Value) -> Result<Scores, String> {
    let number = |v: &Value, k: &str| v[k].as_f64().ok_or(format!("no {k}"));
    let notes: Vec<Note> =
        row["notes"].as_array().ok_or("no notes")?.iter().map(|n| Ok(Note { onset: number(n, "onset_s")?, offset: number(n, "offset_s")?, midi: number(n, "midi")? })).collect::<Result<_, String>>()?;
    let pcm = wav(&get(row["audio_mono_mic"][0]["src"].as_str().ok_or("no audio")?)?).map_err(|e| e.to_string())?;

    let whole = harmony::analyze(&pcm);
    let mut s = Scores {
        solo: row["style"] == "solo", tempo: number(row, "tempo_bpm")?, bpm: analyzer::analyze(&pcm).stats.bpm, hits: 0, found: 0, notes: 0,
        interval: whole.interval.map(|i| (i.cents / 100.0).round() as usize - 1), truth: [0.0; CLASSES], heard: [0.0; CLASSES],
    };
    for (cents, w) in whole.histogram.iter().enumerate() {
        let k = (cents as f64 / 100.0).round() as usize;
        if (1..=CLASSES).contains(&k) {
            s.heard[k - 1] += w;
        }
    }
    let (probe, mut spectrum) = (harmony::Probe::default(), Vec::new());
    for start in (0..(pcm.len() + 1).saturating_sub(2 * HOP)).step_by(HOP) {
        let real = sounding(&notes, (start + HOP) as f64 / SAMPLE_RATE);
        intervals(&real, &mut s.truth);
        if real.is_empty() {
            continue;
        }
        let voices: Vec<f64> = probe.at(&pcm, start as isize, &mut spectrum).iter().map(|v| 69.0 + 12.0 * (v.hz / 440.0).log2()).collect();
        s.hits += matched(&voices, &real);
        s.found += voices.len();
        s.notes += real.len();
    }
    Ok(s)
}

type List<'a> = [&'a Scores];
fn percent(part: usize, whole: usize) -> String {
    if whole == 0 { "–".into() } else { format!("{:.0} %", 100.0 * part as f64 / whole as f64) }
}
fn share(l: &List, ok: impl Fn(&Scores) -> bool) -> String {
    percent(l.iter().filter(|s| ok(s)).count(), l.len())
}
/// The one answer that would be right most often without listening.
fn constant(l: &List, answers: impl Iterator<Item = usize>, ok: impl Fn(&Scores, usize) -> bool) -> String {
    percent(answers.map(|a| l.iter().filter(|s| ok(s, a)).count()).max().unwrap_or(0), l.len())
}
fn total(l: &List, f: impl Fn(&Scores) -> usize) -> usize {
    l.iter().map(|s| f(s)).sum()
}

fn column(l: &List) -> [String; 10] {
    // a solo line may never sound two notes at once: no interval to find
    let chords: Vec<&Scores> = l.iter().copied().filter(|s| s.truth.iter().any(|x| *x > 0.0)).collect();
    let within = |n: usize| share(&chords, |s| s.interval.and_then(|i| rank(i, &s.truth)).is_some_and(|r| r < n));
    [
        l.len().to_string(),
        share(l, |s| tempo(s.bpm, s.tempo).0),
        share(l, |s| tempo(s.bpm, s.tempo).1),
        constant(l, 50..250, |s, a| tempo(a as f64, s.tempo).0),
        percent(total(l, |s| s.hits), total(l, |s| s.found)),
        percent(total(l, |s| s.hits), total(l, |s| s.notes)),
        within(1),
        within(3),
        constant(&chords, 0..CLASSES, |s, a| rank(a, &s.truth) == Some(0)),
        if chords.is_empty() { "–".into() } else { format!("{:.2}", chords.iter().map(|s| cosine(&s.heard, &s.truth)).sum::<f64>() / chords.len() as f64) },
    ]
}
const ROWS: [&str; 10] = [
    "Excerpts",
    "**Tempo** within 4 %",
    "or a double, triple, half or third of it",
    "always the same tempo, the luckiest one",
    "**Voices** that are real notes (precision)",
    "real notes that are found (recall)",
    "**Interval** of the excerpt is the commonest one played",
    "is among the three commonest",
    "always the same interval, the luckiest one",
    "Interval histogram, cosine to the notes’ own",
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let count = args.iter().find_map(|a| a.parse().ok()).unwrap_or(60).clamp(1, TOTAL);
    // whole batches of neighbouring rows, spread over the six players: each is half accompaniment, half solo
    let batches = count.div_ceil(BATCH);
    let (mut scores, mut failed) = (Vec::new(), 0);
    for b in 0..batches {
        let url = format!("{API}&offset={}&length={}", b * TOTAL / batches, BATCH.min(count - b * BATCH));
        let page = get(&url).and_then(|body| serde_json::from_slice::<Value>(&body).map_err(|e| e.to_string()));
        let rows = match &page {
            Ok(p) => p["rows"].as_array().map_or(&[][..], |r| r),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
        for row in rows.iter().map(|r| &r["row"]) {
            match listen(row) {
                Ok(s) => scores.push(s),
                Err(e) => {
                    failed += 1;
                    eprintln!("{}: {e}", row["track_id"]);
                }
            }
            sleep(BREATH);
        }
        eprint!("\r{} of {count}", scores.len());
    }
    eprintln!();

    let of = |solo: bool| scores.iter().filter(|s| s.solo == solo).collect::<Vec<_>>();
    let columns = [column(&scores.iter().collect::<Vec<_>>()), column(&of(false)), column(&of(true))];
    let markdown = args.iter().any(|a| a == "--markdown");
    let print = |name: &str, cells: [&str; 3]| {
        if markdown { println!("| {name} | {} |", cells.join(" | ")) } else { println!("{:<56}{:>15}{:>15}{:>15}", name.replace("**", ""), cells[0], cells[1], cells[2]) }
    };
    print("", ["All", "Accompaniment", "Solo"]);
    if markdown {
        println!("|---|---|---|---|");
    }
    for (i, name) in ROWS.iter().enumerate() {
        print(name, [&columns[0][i], &columns[1][i], &columns[2][i]]);
    }
    if failed > 0 {
        println!("\n{failed} of {count} excerpts could not be read");
    }
    ExitCode::SUCCESS
}
