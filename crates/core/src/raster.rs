//! Pictures: Julia sets at any depth and the dragon, as RGB bytes, on all cores.
use crate::complex::C;
use crate::dragon::{Dragon, dragon};
use crate::fixed::FixC;
use crate::parallel;
use crate::perturb::{DeepJulia, OrbitSample};
use std::f64::consts::LN_2;

/// sRGB, 0..1.
pub type Rgb = [f64; 3];

const fn hex(n: u32) -> Rgb {
    [((n >> 16) & 255) as f64 / 255.0, ((n >> 8) & 255) as f64 / 255.0, (n & 255) as f64 / 255.0]
}

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub id: &'static str,
    pub bg: Rgb,
    /// From near the background to the brightest mark.
    pub stops: [Rgb; 4],
}
const fn palette(id: &'static str, bg: u32, s: [u32; 4]) -> Palette {
    Palette { id, bg: hex(bg), stops: [hex(s[0]), hex(s[1]), hex(s[2]), hex(s[3])] }
}
pub const PALETTES: [Palette; 7] = [
    palette("tide", 0x0a0c0c, [0x0f2a2b, 0x16736f, 0x4fc1b4, 0xf2c35a]),
    palette("ink", 0x0b0b0c, [0x1d1d20, 0x55555c, 0xb4b4b9, 0xf4f2ec]),
    palette("paper", 0xeeece5, [0xcfccc2, 0x8a877e, 0x3c3b38, 0x0e0e10]),
    palette("vermilion", 0x0c0b0b, [0x2a1411, 0x8c2a1b, 0xe8553b, 0xf6e3d3]),
    palette("cobalt", 0x0a0b0e, [0x121a33, 0x23409a, 0x5d86ff, 0xe6ecff]),
    palette("moss", 0x0b0c0b, [0x14231a, 0x2f6644, 0x7cc492, 0xedf3e6]),
    palette("riso", 0x0b0b0e, [0x171b3a, 0x3354c4, 0xff6b5c, 0xf7ece2]),
];

#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub palette: Palette,
    pub hue: f64,
    /// Beat, loudness and texture, 0..1.
    pub pulse: f64,
    pub glow: f64,
    pub detail: f64,
    /// Colours depend on distance only, for self-similar zooms.
    pub periodic: bool,
    /// No contour lines: they alias on coarse terminal cells.
    pub plain: bool,
}
impl Look {
    pub fn new(palette: Palette) -> Self {
        Look { palette, hue: 0.2, pulse: 0.0, glow: 0.5, detail: 0.5, periodic: false, plain: false }
    }
}

/// The colouring of a pixel as bytes.
pub fn bytes(c: Rgb) -> [u8; 3] {
    c.map(|v| (unit(v) * 255.0).round() as u8)
}

fn unit(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}
fn mix(a: Rgb, b: Rgb, k: f64) -> Rgb {
    std::array::from_fn(|j| a[j] + (b[j] - a[j]) * k)
}
fn ease(t: f64) -> f64 {
    let t = unit(t);
    t * t * (3.0 - 2.0 * t)
}
/// Ping-pong into 0..1.
fn fold(t: f64) -> f64 {
    let u = t.rem_euclid(2.0);
    if u > 1.0 { 2.0 - u } else { u }
}
fn ramp(p: &Palette, t: f64) -> Rgb {
    let u = unit(t) * 3.0;
    let i = (u as usize).min(2);
    mix(p.stops[i], p.stops[i + 1], ease(u - i as f64))
}

/// Colour of one orbit; px = complex units per pixel, res = shorter side in pixels.
pub fn shade(s: &OrbitSample, px: f64, res: f64, l: &Look) -> Rgb {
    let p = &l.palette;
    let ink = || mix(ramp(p, 0.8), p.stops[3], 0.25 + 0.35 * l.pulse);
    if s.escaped {
        let dpx = s.de / px;
        let dv = dpx / res;
        // a tone hugging the set, on a faint wash
        let tone = (-dv * (150.0 - 65.0 * l.glow) * (1.0 - 0.25 * l.pulse)).exp();
        let wash = (-dv * 7.0).exp();
        let field = if l.periodic { 0.5 } else { fold(l.hue + 0.14 * (f64::from(s.n) - s.m2.log2().log2() + 4.0).max(1.0).log2()) };
        let mut col = mix(p.bg, ramp(p, 0.36 + 0.5 * field), unit(0.035 * wash + 0.4 * tone * tone));
        if !l.plain {
            // one contour line per octave of distance
            let x = dv.max(1e-9).log2() * 1.25 + 0.6 * l.pulse + 0.5;
            let line = 1.0 - ease((x - x.floor() - 0.5).abs() / (1.25 / (dpx * LN_2).max(1e-3)));
            col = mix(col, ramp(p, 0.78), line * ease((dpx - 3.0) / 11.0) * (0.22 + 0.38 * l.detail) * (0.35 + 0.65 * wash));
        }
        return mix(col, ink(), unit((-dpx * 0.8).exp()));
    }
    // not escaped: on the set when the derivative says chaotic, else interior
    if !s.interior && s.logdz > -2.0 * px.ln() {
        return ink();
    }
    let t = s.trap.sqrt();
    mix(p.bg, ramp(p, 0.3 + 0.35 * fold(l.hue + t * 0.6)), 0.06 + 0.12 * (-t * 4.0).exp())
}

pub struct JuliaJob {
    pub c: C,
    pub centre: FixC,
    /// Complex half-extent of the shorter side, and a clockwise turn in radians.
    pub scale: f64,
    pub turn: f64,
    pub look: Look,
    pub width: usize,
    pub height: usize,
    /// Samples per pixel: 1, 2, 4 or a square.
    pub taps: usize,
    pub max_iter: u32,
}

/// Iterations a view needs: symbols consumed on the way down, plus room to escape.
pub fn iterations_for_scale(scale: f64) -> u32 {
    (1200.0 + 40.0 * (-scale.log2()).max(0.0)).round() as u32
}

/// Sub-pixel positions: 1, 2 or 4 samples on a turned grid, n × n beyond.
pub fn taps(n: usize) -> Vec<[f64; 2]> {
    match n {
        0 | 1 => vec![[0.0, 0.0]],
        2 | 3 => vec![[-0.25, -0.25], [0.25, 0.25]],
        4 => vec![[-0.125, 0.375], [0.375, 0.125], [0.125, -0.375], [-0.375, -0.125]],
        _ => {
            let side = (n as f64).sqrt().round() as usize;
            let at = |i: usize| (i as f64 + 0.5) / side as f64 - 0.5;
            (0..side * side).map(|k| [at(k % side), at(k / side)]).collect()
        }
    }
}

pub fn julia(j: &JuliaJob, engine: &DeepJulia) -> Vec<u8> {
    let (w, h) = (j.width as f64, j.height as f64);
    let res = w.min(h);
    let px = 2.0 * j.scale / res;
    let (sin, cos) = j.turn.sin_cos();
    let taps = taps(j.taps);
    parallel::map(j.height, |y| {
        (0..j.width)
            .flat_map(|x| {
                let sum = taps.iter().fold([0.0; 3], |sum, [tx, ty]| {
                    let (a, e) = ((x as f64 + 0.5 + tx - w / 2.0) * px, (h / 2.0 - (y as f64 + 0.5 + ty)) * px);
                    let c = shade(&engine.sample(cos * a - sin * e, sin * a + cos * e), px, res, &j.look);
                    std::array::from_fn(|k| sum[k] + c[k])
                });
                bytes(sum.map(|v| v / taps.len() as f64))
            })
            .collect::<Vec<u8>>()
    })
    .concat()
}

/// The dragon as a lookup from cells to slices of time, −1 where it is empty.
pub struct Figure {
    w: usize,
    h: usize,
    index: Vec<i32>,
}
impl Figure {
    pub fn new(order: u32) -> Self {
        let Dragon { cells, min, max, .. } = dragon(order);
        let (w, h) = ((max[0] - min[0] + 1) as usize, (max[1] - min[1] + 1) as usize);
        let mut index = vec![-1; w * h];
        for (k, c) in cells.iter().enumerate() {
            index[(c[1] - min[1]) as usize * w + (c[0] - min[0]) as usize] = k as i32;
        }
        Figure { w, h, index }
    }
}

/// Loudness and brightness of 2^order equal slices of a track, 0..1.
pub struct Slices {
    pub loud: Vec<f32>,
    pub bright: Vec<f32>,
}
impl Slices {
    pub fn new(pcm: &[f32], freq: &[f32], order: u32) -> Self {
        let n = 1usize << order;
        let db: Vec<f32> = (0..n)
            .map(|k| {
                let a = k * pcm.len() / n;
                let b = (a + 1).max((k + 1) * pcm.len() / n).min(pcm.len());
                let s: f64 = pcm[a..b].iter().map(|v| f64::from(*v).powi(2)).sum();
                (10.0 * (s / (b - a) as f64 + 1e-9).log10()) as f32
            })
            .collect();
        let mut sorted = db.clone();
        sorted.sort_unstable_by(f32::total_cmp);
        let (lo, hi) = (f64::from(sorted[(n as f64 * 0.05) as usize]), f64::from(sorted[(n as f64 * 0.98) as usize]));
        Slices {
            loud: db.into_iter().map(|v| unit((f64::from(v) - lo) / (hi - lo).max(1e-6)) as f32).collect(),
            bright: (0..n).map(|k| freq[(k * freq.len() / n).min(freq.len() - 1)]).collect(),
        }
    }
}

/// The track on its dragon: ramp position from brightness, weight from loudness. `played` is the share
/// already heard; the rest is dim.
pub fn dragon_picture(f: &Figure, s: &Slices, look: &Look, width: usize, height: usize, played: Option<f64>) -> Vec<u8> {
    let (w, h) = (width as f64, height as f64);
    // the longer side of the figure lies along the longer side of the picture
    let turn = (f.w >= f.h) != (width >= height);
    let (fw, fh) = if turn { (f.h, f.w) } else { (f.w, f.h) };
    let (fw, fh) = (fw as f64, fh as f64);
    // cells per pixel
    let k = (fw / (w * 0.94)).max(fh / (h * 0.94));
    let ss = (k.ceil() as usize).clamp(1, 4);
    let n = s.loud.len() as f64;
    let head = played.unwrap_or(1.0) * n;
    let p = &look.palette;
    let cell = |x: f64, y: f64| {
        let (a, e) = (((x - w / 2.0) * k + fw / 2.0).floor(), ((y - h / 2.0) * k + fh / 2.0).floor());
        let (u, v) = if turn { (e, a) } else { (a, e) };
        if u < 0.0 || v < 0.0 || u >= f.w as f64 || v >= f.h as f64 {
            return p.bg;
        }
        let slice = f.index[v as usize * f.w + u as usize];
        if slice < 0 {
            return p.bg;
        }
        let (i, at) = (slice as usize, f64::from(slice));
        if at <= head && head - at < n / 180.0 && played.is_some_and(|p| p < 1.0) {
            return p.stops[3];
        }
        let m = (0.1 + 0.9 * f64::from(s.loud[i]).powf(1.4)) * if at <= head { 1.0 } else { 0.22 };
        mix(p.bg, ramp(p, 0.25 + 0.75 * f64::from(s.bright[i])), m)
    };
    parallel::map(height, |y| {
        (0..width)
            .flat_map(|x| {
                let sum = (0..ss * ss).fold([0.0; 3], |sum, q| {
                    let c = cell(x as f64 + ((q % ss) as f64 + 0.5) / ss as f64, y as f64 + ((q / ss) as f64 + 0.5) / ss as f64);
                    std::array::from_fn(|j| sum[j] + c[j])
                });
                bytes(sum.map(|v| v / (ss * ss) as f64))
            })
            .collect::<Vec<u8>>()
    })
    .concat()
}
