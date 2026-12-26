//! The terminal player: one picture, three lines of numbers, a handful of keys.
use crate::player::{Engine, Player, Size};
use crate::sound::Output;
use crate::terminal::{blocks, meter, truecolor};
use crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers, poll, read};
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode, size};
use crossterm::{cursor, execute};
use fract_core::complex::abs;
use std::io::{self, Write};
use std::time::{Duration, Instant};

fn clock(s: f64) -> String {
    format!("{}:{:02}", s as u64 / 60, s as u64 % 60)
}

/// Puts the terminal back, whatever happens.
struct Screen;
impl Screen {
    fn new() -> io::Result<Self> {
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen, cursor::Hide)?;
        Ok(Screen)
    }
}
impl Drop for Screen {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), cursor::Show, LeaveAlternateScreen);
        let _ = disable_raw_mode();
    }
}

fn status(p: &Player, engine: Engine, t: f64, ms: f64) -> [String; 3] {
    let (iso, m) = (&p.iso, &p.motion);
    let bars = t / (8.0 * iso.bar.slot);
    let detail = match engine {
        Engine::Julia => {
            let c = m.c(iso, p.tour.as_ref(), t);
            let now = p.tour.as_ref().map(|tour| {
                let (s, rest) = tour.stops[tour.at(t, [0.0; 2]).stop];
                (u64::from(s.p), u64::from(s.q), rest.dim)
            });
            let (n, q, dim) = now.unwrap_or((iso.rotation.p, iso.rotation.q, iso.lock.dim));
            format!("c {:.5} {} {:.5}i   bulb {n}/{q}, {q} arms   dim J {dim:.3} ≈ track {:.3}", c[0], if c[1] < 0.0 { '−' } else { '+' }, c[1].abs(), iso.target)
        }
        Engine::Loop => iso.cycle.as_ref().map_or("this bar spells no short cycle: showing the dragon".into(), |l| {
            let word: String = iso.word.iter().map(u8::to_string).collect();
            format!("bar {word}   period {}   zoom ×{:.1} per {} bar(s), forever", l.period, abs(l.multiplier), l.period / iso.word.len())
        }),
        Engine::Address => {
            let k = ((t / iso.bar.slot) as usize).min(iso.contour.len());
            let word: String = iso.contour[k.saturating_sub(24)..k].iter().map(u8::to_string).collect();
            format!("symbol {k}/{} …{word}   zoom 1e{:.1}", iso.contour.len(), iso.depth_at(t) * 2f64.log10())
        }
        Engine::Dragon => format!("slice {:.0} %   time folded onto the Heighway dragon", 100.0 * t / p.stats().duration),
    };
    [
        format!("{} / {}   bar {}.{}   {} BPM   {ms:.0} ms", clock(t), clock(p.stats().duration), bars as u64 + 1, (bars.fract() * 4.0) as u64 + 1, p.stats().bpm),
        detail,
        format!("loud {}  bright {}  spread {}  {}", meter(m.amp), meter(m.freq), meter(m.tex), if m.pulse > 0.3 { '●' } else { '○' }),
    ]
}

pub fn play(p: &mut Player, mut engine: Engine, sound: Option<Output>, from: f64, seconds: Option<f64>) -> io::Result<()> {
    let (duration, full) = (p.stats().duration, truecolor());
    let end = seconds.map_or(duration, |s| (from + s).min(duration));
    let (mut t, mut paused, mut ms) = (from, false, 0.0);
    if let Some(s) = &sound {
        s.seek(from);
    }
    p.snap(from);
    let _screen = Screen::new()?;
    let mut last = Instant::now();
    while t < end {
        while poll(Duration::ZERO)? {
            let Event::Key(k) = read()? else { continue };
            if k.kind == KeyEventKind::Release {
                continue;
            }
            match k.code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
                KeyCode::Right | KeyCode::Left => {
                    let step = if k.code == KeyCode::Right { 10.0 } else { -10.0 };
                    t = (t + step).clamp(0.0, duration - 0.1);
                    if let Some(s) = &sound {
                        s.seek(t);
                    }
                }
                KeyCode::Char(' ') => {
                    paused = !paused;
                    if let Some(s) = &sound {
                        s.pause(paused);
                    }
                }
                KeyCode::Char(c) => {
                    if let Some(e) = c.to_digit(10).and_then(|d| Engine::ALL.get((d as usize).wrapping_sub(1))) {
                        engine = e.0;
                    }
                }
                _ => {}
            }
        }
        let now = Instant::now();
        let dt = (now - last).as_secs_f64();
        last = now;
        // the sound is the clock when there is one
        t = match &sound {
            Some(s) => s.time(),
            None if paused => t,
            None => t + dt,
        };
        p.tick(dt, t, !paused);
        let (cols, rows) = size()?;
        let (cols, rows) = ((cols as usize).clamp(20, 220), (rows as usize).saturating_sub(5).max(4));
        // more samples a pixel as long as the last frame left room for them
        let taps = if ms < 8.0 { 4 } else if ms < 16.0 { 2 } else { 1 };
        let picture = p.frame(engine, Some(t), Size { width: cols, height: rows * 2, taps, plain: true });
        ms = now.elapsed().as_secs_f64() * 1000.0;
        let mut out = format!("\x1b[H{}", blocks(&picture, cols, full));
        for line in status(p, engine, t, ms) {
            out += &format!("\r\n{line}\x1b[K");
        }
        out += "\r\n";
        for (i, (e, name)) in Engine::ALL.iter().enumerate() {
            let (on, off) = if *e == engine { ("\x1b[7m", "\x1b[0m") } else { ("", "") };
            out += &format!("{on} {} {name} {off}", i + 1);
        }
        out += "  space pause  ←→ seek  q quit\x1b[K\x1b[J";
        let mut stdout = io::stdout().lock();
        stdout.write_all(out.as_bytes())?;
        stdout.flush()?;
        std::thread::sleep(Duration::from_secs_f64((1.0 / 30.0 - now.elapsed().as_secs_f64()).max(0.001)));
    }
    Ok(())
}
