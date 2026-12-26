//! Pictures in a terminal: two pixels per character cell, the upper one in the foreground of ▀.
use std::env;
use std::fmt::Write;

pub fn truecolor() -> bool {
    let has = |k: &str, words: &[&str]| env::var(k).is_ok_and(|v| words.iter().any(|w| v.to_lowercase().contains(w)));
    has("COLORTERM", &["truecolor", "24bit"]) || has("TERM_PROGRAM", &["iterm", "wezterm", "ghostty", "vscode"]) || env::var_os("WT_SESSION").is_some()
}

/// Nearest colour of the xterm cube or grey ramp.
fn xterm(c: &[u8]) -> u32 {
    const LEVELS: [i32; 6] = [0, 95, 135, 175, 215, 255];
    let c = [i32::from(c[0]), i32::from(c[1]), i32::from(c[2])];
    let q = c.map(|v| if v < 48 { 0 } else if v < 115 { 1 } else { ((v - 35) / 40).min(5) });
    let grey = ((f64::from(c[0] + c[1] + c[2]) / 3.0 - 8.0) / 10.0).round().clamp(0.0, 23.0) as i32;
    let far = |p: [i32; 3]| (0..3).map(|i| (p[i] - c[i]).pow(2)).sum::<i32>();
    if far([8 + 10 * grey; 3]) < far(q.map(|i| LEVELS[i as usize])) { 232 + grey as u32 } else { (16 + 36 * q[0] + 6 * q[1] + q[2]) as u32 }
}

pub fn blocks(rgb: &[u8], width: usize, full: bool) -> String {
    let colour = |c: &[u8]| if full { format!("2;{};{};{}", c[0], c[1], c[2]) } else { format!("5;{}", xterm(c)) };
    let mut out = String::new();
    for (y, pair) in rgb.chunks_exact(width * 6).enumerate() {
        if y > 0 {
            out.push_str("\r\n");
        }
        let (top, bottom) = pair.split_at(width * 3);
        let mut last = String::new();
        for (a, b) in top.chunks_exact(3).zip(bottom.chunks_exact(3)) {
            let sgr = format!("38;{};48;{}", colour(a), colour(b));
            if sgr != last {
                let _ = write!(out, "\x1b[{sgr}m");
                last = sgr;
            }
            out.push('▀');
        }
        out.push_str("\x1b[0m");
    }
    out
}

pub fn meter(v: f64) -> String {
    let n = (v.clamp(0.0, 1.0) * 12.0).round() as usize;
    "█".repeat(n) + &"░".repeat(12 - n)
}
