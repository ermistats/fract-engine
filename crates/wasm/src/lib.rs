//! The engine as a WebAssembly module without any glue: numbers go in as arguments, longer results come
//! back through buffers whose address and length JavaScript reads. `web/engine.ts` is the other half.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
mod json;

use fract_core::audio::analyzer::{Analysis, Features, Stats};
use fract_core::audio::harmony::Probe;
use fract_core::audio::live::{Live, Moment};
use fract_core::audio::progression::INTERVAL_CLASSES;
use fract_core::audio::synth::{Groove, groove as beat};
use fract_core::complex::C;
use fract_core::deep_view::{DeepView, Symbols};
use fract_core::dragon::dragon as folded;
use fract_core::fixed::{FixC, to_decimal};
use fract_core::isomorph::{Isomorph, isomorph, loop_camera};
use fract_core::motion::{Motion, Rest, hue};
use fract_core::perturb::{DeepJulia, OrbitSample, Reference};
use fract_core::raster::{self, JuliaJob, Look, PALETTES, Slices, taps};
use fract_core::skip::SkipTable;
use fract_core::tour::{Stop, Tour};
use fract_core::{itinerary, rotation};
use json::{list, number, numbers, object, optional, text};
use std::alloc::{Layout, alloc as allocate, dealloc};
use std::cell::{Cell, RefCell};

thread_local! {
    static OUT: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static TEXT: RefCell<String> = const { RefCell::new(String::new()) };
    static SINGLES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static PIXELS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// The last track solved, for its arrays and pictures.
    static SOLVED: RefCell<Option<(Isomorph, Slices)>> = const { RefCell::new(None) };
    static PROBE: Probe = Probe::default();
    static SEED: Cell<u32> = const { Cell::new(0x9e37_79b9) };
}

fn give(v: Vec<f64>) -> usize {
    let n = v.len();
    OUT.set(v);
    n
}
fn say(s: String) -> usize {
    let n = s.len();
    TEXT.set(s);
    n
}
fn give_singles(v: Vec<f32>) -> usize {
    let n = v.len();
    SINGLES.set(v);
    n
}

// ── buffers ──

const ALIGN: usize = 16;
#[unsafe(no_mangle)]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    // SAFETY: the size is not zero
    Layout::from_size_align(bytes.max(1), ALIGN).map_or(std::ptr::null_mut(), |l| unsafe { allocate(l) })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn release(p: *mut u8, bytes: usize) {
    if let Ok(l) = Layout::from_size_align(bytes.max(1), ALIGN) {
        // SAFETY: the caller got p from alloc with this size
        unsafe { dealloc(p, l) }
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn out() -> *const f64 {
    OUT.with_borrow(|v| v.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn text_out() -> *const u8 {
    TEXT.with_borrow(|v| v.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn singles() -> *const f32 {
    SINGLES.with_borrow(|v| v.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn pixels() -> *const u8 {
    PIXELS.with_borrow(|v| v.as_ptr())
}
/// SAFETY: JavaScript passes a buffer from alloc holding n values.
unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

// ── solving ──

fn pair(c: C) -> String {
    numbers(&c)
}
/// In the order of STATS in web/engine.ts.
fn stats(a: &Analysis) -> [f64; 8] {
    let s = &a.stats;
    [s.duration, s.bpm, s.energy, s.brightness, a.complexity(), s.mean_amp, s.mean_freq, s.mean_tex]
}
fn word(w: &[u8]) -> String {
    list(w.iter().map(u8::to_string))
}
fn orbit(centre: &FixC, c: C, iter: usize) -> String {
    numbers(Reference::new(centre, c, iter as u32).z.as_flattened())
}

fn describe(i: &Isomorph) -> String {
    let c = i.lock.c;
    let h = &i.harmony;
    let digits = (f64::from(i.address.bits) / 10f64.log2()) as usize;
    object(&[
        ("stats", numbers(&stats(&i.analysis))),
        ("harmony", object(&[
            ("interval", optional(h.interval.as_ref(), |v| object(&[
                ("p", v.ratio.p.to_string()), ("q", v.ratio.q.to_string()), ("path", text(&v.ratio.path)), ("cents", number(v.cents)), ("error", number(v.error)), ("strength", number(v.strength)),
            ]))),
            ("progression", list(h.progression.iter().map(|s| object(&[("start", number(s.start)), ("end", number(s.end)), ("cls", s.class.to_string()), ("share", number(s.share))])))),
            ("votes", list(h.votes.iter().map(numbers))),
            ("windowSec", number(h.window)),
            ("histogram", numbers(&h.histogram)),
        ])),
        ("multifractal", optional(i.multifractal.as_ref(), |m| object(&[("hurst", number(m.hurst)), ("fit", number(m.fit))]))),
        ("rotation", object(&[("p", i.rotation.p.to_string()), ("q", i.rotation.q.to_string()), ("turns", number(i.rotation.turns())), ("fromInterval", i.rotation.from_interval.to_string())])),
        ("locks", list(i.locks.iter().map(|l| {
            let dim = if l.r == i.lock.r { i.lock.dim } else { l.dim };
            object(&[("r", number(l.r)), ("c", pair(l.c)), ("dim", number(dim)), ("connected", l.connected.to_string()), ("clamped", l.clamped.to_string()), ("approximate", l.approximate.to_string())])
        }))),
        ("lock", i.locks.iter().position(|l| l.r == i.lock.r).unwrap_or(0).to_string()),
        ("bounds", numbers(&[i.enclosure.lo, i.enclosure.hi])),
        ("ray", object(&[("r", numbers(&i.ray.r)), ("dim", numbers(&i.ray.dim))])),
        ("higuchi", object(&[("x", numbers(&i.higuchi.x)), ("y", numbers(&i.higuchi.y)), ("dim", number(i.higuchi.dim)), ("intercept", number(i.higuchi.intercept)), ("r2", number(i.higuchi.r2))])),
        ("target", number(i.target)),
        ("bar", object(&[("slotSec", number(i.bar.slot)), ("contrast", number(i.bar.contrast)), ("weights", optional(i.bar.weights, |w| numbers(&w)))])),
        ("word", word(&i.word)),
        ("loop", optional(i.cycle.as_ref(), |p| object(&[
            ("z", pair(p.z)), ("period", p.period.to_string()), ("multiplier", pair(p.multiplier)),
            ("orbit", optional(i.cycle_centre.as_ref(), |z| orbit(z, c, 900))),
        ]))),
        ("contour", word(&i.contour)),
        ("address", object(&[
            ("bits", i.address.bits.to_string()), ("re", text(&to_decimal(&i.address.re, i.address.bits, digits))), ("im", text(&to_decimal(&i.address.im, i.address.bits, digits))),
            ("orbit", orbit(&i.address, c, i.contour.len() + 600)),
        ])),
        ("depth", numbers(&i.depth)),
    ])
}

/// Mono PCM at the analysis rate → the solution as JSON. Its longer curves are fetched with `curve`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solve(pcm: *const f32, n: usize, order: u32) -> usize {
    let pcm = unsafe { slice(pcm, n) };
    let iso = isomorph(pcm);
    let slices = Slices::new(pcm, &iso.analysis.features.freq, order);
    let json = describe(&iso);
    SOLVED.set(Some((iso, slices)));
    say(json)
}
/// Loudness, brightness, spread per frame; loudness, brightness per slice of the dragon.
#[unsafe(no_mangle)]
pub extern "C" fn curve(which: u32) -> usize {
    give_singles(SOLVED.with_borrow(|s| {
        s.as_ref().map_or(Vec::new(), |(iso, slices)| {
            let f = &iso.analysis.features;
            match which {
                0 => &f.amp,
                1 => &f.freq,
                2 => &f.texture,
                3 => &slices.loud,
                _ => &slices.bright,
            }
            .clone()
        })
    }))
}
#[unsafe(no_mangle)]
pub extern "C" fn groove(ratio: f64, bpm: f64, bars: usize) -> usize {
    give_singles(beat(&Groove { ratio, bpm, bars, ..Groove::default() }))
}

// ── parameters ──

#[unsafe(no_mangle)]
pub extern "C" fn c_from_multiplier(turns: f64, r: f64) -> usize {
    give(rotation::c_from_multiplier(turns, r).to_vec())
}
#[unsafe(no_mangle)]
pub extern "C" fn multiplier_of(re: f64, im: f64) -> usize {
    let (turns, r) = rotation::multiplier_of([re, im]);
    give(vec![turns, r])
}
#[unsafe(no_mangle)]
pub extern "C" fn interval_ratio(cents: f64) -> usize {
    let r = rotation::interval_ratio(cents, fract_core::audio::harmony::TOLERANCE_CENTS);
    give(vec![r.p as f64, r.q as f64])
}
#[unsafe(no_mangle)]
pub extern "C" fn beta(re: f64, im: f64) -> usize {
    give(itinerary::beta([re, im]).to_vec())
}
/// |multiplier| of the cycle the critical orbit settles on, then its points; or nothing.
#[unsafe(no_mangle)]
pub extern "C" fn attracting_cycle(re: f64, im: f64, max_period: usize, settle: usize) -> usize {
    give(rotation::attracting_cycle([re, im], max_period, settle).map_or(Vec::new(), |y| [&[y.multiplier], y.points.as_flattened()].concat()))
}
/// Bounding box, then the cells.
#[unsafe(no_mangle)]
pub extern "C" fn dragon(order: u32) -> usize {
    let d = folded(order);
    give([d.min[0], d.min[1], d.max[0], d.max[1]].iter().chain(d.cells.as_flattened()).map(|v| f64::from(*v)).collect())
}

/// a, b, p, q of the eleven intervals.
#[unsafe(no_mangle)]
pub extern "C" fn interval_classes() -> usize {
    give(INTERVAL_CLASSES.iter().flat_map(|c| [c.a, c.b, c.p, c.q]).map(f64::from).collect())
}

// ── how the music moves c ──

/// A track or live sound, the state it is in, and where c rests.
pub struct Mover {
    analysis: Analysis,
    motion: Motion,
    rest: Rest,
}
impl Mover {
    fn new(analysis: Analysis, rest: Rest) -> Self {
        Mover { motion: Motion::new(&analysis), analysis, rest }
    }
    /// Loudness, brightness, spread, beat, phase, c, hue, whether anything moves.
    fn report(&self, t: f64, moving: bool) {
        let m = &self.motion;
        let c = m.c(&self.rest, t);
        give(vec![m.amp, m.freq, m.tex, m.pulse, m.phase, c[0], c[1], hue(&self.analysis.stats), f64::from(moving)]);
    }
}
fn time(t: f64) -> Option<f64> {
    (!t.is_nan()).then_some(t)
}

/// `curves` holds loudness, brightness and spread of n frames, one after the other; `stats` the eight numbers;
/// `stops` start, end, p, q of m segments. c follows the stops, else rests at (turns, r), else, for r = 0, is
/// styled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_new(curves: *const f32, n: usize, stats: *const f64, stops: *const f64, m: usize, dimension: f64, turns: f64, r: f64) -> *mut Mover {
    let (curves, s) = unsafe { (slice(curves, 3 * n), slice(stats, 8)) };
    let stats = Stats { duration: s[0], bpm: s[1], energy: s[2], brightness: s[3], complexity: s[4], mean_amp: s[5], mean_freq: s[6], mean_tex: s[7] };
    let features = Features { amp: curves[..n].to_vec(), freq: curves[n..2 * n].to_vec(), texture: curves[2 * n..].to_vec() };
    let stops: Vec<Stop> = unsafe { slice(stops, 4 * m) }.chunks_exact(4).map(|s| Stop { start: s[0], end: s[1], p: s[2] as u32, q: s[3] as u32 }).collect();
    let lock = if r > 0.0 { Rest::Lock { turns, r } } else { Rest::styled(&stats) };
    let rest = if m > 0 { Tour::new(&stops, dimension).map_or(lock, Rest::Tour) } else { lock };
    Box::into_raw(Box::new(Mover::new(Analysis { features, stats }, rest)))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_free(m: *mut Mover) {
    drop(unsafe { Box::from_raw(m) });
}
/// Less turning in quiet passages; less motion altogether.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_set(m: *mut Mover, calm: bool, gentle: bool) {
    let m = unsafe { &mut *m };
    (m.motion.calm, m.motion.gentle) = (calm, gentle);
}
/// Without a time (NaN): the track's means.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_snap(m: *mut Mover, t: f64) {
    let m = unsafe { &mut *m };
    m.motion.snap(&m.analysis, time(t));
    m.report(t.max(0.0), false);
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_update(m: *mut Mover, dt: f64, t: f64, playing: bool) {
    let m = unsafe { &mut *m };
    let moving = m.motion.update(&m.analysis, dt, time(t), playing);
    m.report(t.max(0.0), moving);
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_path(m: *const Mover, n: usize) -> usize {
    let m = unsafe { &*m };
    give(m.motion.path(&m.analysis, &m.rest, n).into_flattened())
}
/// λ, dimension and c at rest, and whether it is only the nearest, per segment. Empty when c does not follow them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_stops(m: *const Mover) -> usize {
    give(unsafe { &*m }.rest.tour().map_or(Vec::new(), |tour| {
        let c = |s: &Stop| tour.at((s.start + s.end) / 2.0, [0.0; 2]).c;
        tour.stops.iter().flat_map(|(s, r)| [r.lambda, r.dim, c(s)[0], c(s)[1], f64::from(r.clamped)]).collect()
    }))
}
/// The segment at a time, and 1 when c is in its bulb, 0 on the way there.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mover_stop(m: *const Mover, t: f64) -> usize {
    give(unsafe { &*m }.rest.tour().map_or(Vec::new(), |tour| {
        let p = tour.at(t, [0.0; 2]);
        vec![p.stop as f64, f64::from(p.lambda.is_some())]
    }))
}

// ── an orbit whose first steps are skipped ──

/// `orbit` holds n points.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn skip_new(orbit: *const C, n: usize, eps: f64) -> *mut SkipTable {
    Box::into_raw(Box::new(SkipTable::new(unsafe { slice(orbit, n) }, eps)))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn skip_free(s: *mut SkipTable) {
    drop(unsafe { Box::from_raw(s) });
}
/// Steps, and log₂ and argument of their product.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn skip_at(s: *const SkipTable, log2_r: f64) -> usize {
    let k = unsafe { &*s }.at(log2_r);
    give(vec![k.steps as f64, k.log2, k.arg])
}

// ── a view at any depth ──

/// The given symbols over and over; without any, random ones.
fn symbols(word: &[u8]) -> Symbols {
    let word = word.to_vec();
    let mut i = 0;
    let mut s = SEED.replace(SEED.get().wrapping_mul(0x9e37_79b9) | 1);
    Box::new(move || {
        if word.is_empty() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            return (s & 1) as u8;
        }
        i += 1;
        word[(i - 1) % word.len()]
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_new(x: f64, y: f64, scale: f64, re: f64, im: f64, word: *const u8, n: usize) -> *mut DeepView {
    Box::into_raw(Box::new(DeepView::new([x, y], scale, [re, im], Some(symbols(unsafe { slice(word, n) })))))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_free(v: *mut DeepView) {
    drop(unsafe { Box::from_raw(v) });
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_symbols(v: *mut DeepView, word: *const u8, n: usize) {
    unsafe { &mut *v }.set_symbols(symbols(unsafe { slice(word, n) }));
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_apply(v: *mut DeepView, ux: f64, uy: f64, zoom: f64) {
    unsafe { &mut *v }.apply([ux, uy], zoom);
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_follow(v: *mut DeepView, re: f64, im: f64) {
    unsafe { &mut *v }.follow([re, im]);
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_snap(v: *mut DeepView) {
    unsafe { &mut *v }.snap();
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_nearest(v: *const DeepView, reach: f64) -> usize {
    give(unsafe { &*v }.nearest(reach).map_or(Vec::new(), |p| p.to_vec()))
}
/// Centre, symbol index, on J or not, c, log₂ scale, angle, headroom.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_state(v: *const DeepView) -> usize {
    let v = unsafe { &*v };
    let (z, c) = (v.centre(), v.c());
    give(vec![z[0], z[1], v.symbol_index() as f64, f64::from(v.on_set()), c[0], c[1], v.log2_scale(), v.angle(), v.headroom()])
}
/// Skipped steps, their linear map, min |Z|² over them, then the orbit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_reference(v: *const DeepView, reach: f64, eps: f64, iter: usize) -> usize {
    let r = unsafe { &*v }.reference(reach, eps, iter);
    let mut out = vec![r.start as f64, r.d[0], r.d[1], r.trap];
    out.extend_from_slice(r.z.as_flattened());
    give(out)
}
/// Symbols from..to of its address, −1 beyond what is known.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_address(v: *const DeepView, from: isize, to: isize) -> usize {
    let v = unsafe { &*v };
    give((from..to).map(|i| if i < 0 { -1.0 } else { v.symbol(i as usize).map_or(-1.0, f64::from) }).collect())
}
/// The centre to that many decimal places: real part, line break, imaginary part.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_coordinate(v: *const DeepView, digits: usize) -> usize {
    let z = unsafe { &*v }.coordinate(digits);
    say(format!("{}\n{}", to_decimal(&z.re, z.bits, digits), to_decimal(&z.im, z.bits, digits)))
}

// ── sound ──

/// Voices (Hz, salience) of 8192 samples; their spectrum is in `singles`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn voices(x: *const f32, n: usize) -> usize {
    let mut mag = Vec::new();
    let found = PROBE.with(|p| p.at(unsafe { slice(x, n) }, 0, &mut mag));
    SINGLES.set(mag.into_iter().map(|m| m as f32).collect());
    give(found.iter().flat_map(|v| [v.hz, v.salience]).collect())
}
/// Live sound, and how it moves c once there is a snapshot.
pub struct Feed {
    live: Live,
    now: Option<Moment>,
    /// Strongest onset since the last update.
    beat: f64,
    mover: Option<Mover>,
}
#[unsafe(no_mangle)]
pub extern "C" fn live_new() -> *mut Feed {
    Box::into_raw(Box::new(Feed { live: Live::default(), now: None, beat: 0.0, mover: None }))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn live_free(l: *mut Feed) {
    drop(unsafe { Box::from_raw(l) });
}
/// Loudness, brightness, spread, beat, sounding, seconds heard.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn live_hop(l: *mut Feed, x: *const f32, n: usize) {
    let l = unsafe { &mut *l };
    let m = l.live.hop(unsafe { slice(x, n) });
    l.beat = l.beat.max(m.onset);
    l.now = Some(m);
    give(vec![m.amp, m.freq, m.tex, m.onset, f64::from(m.sounding), l.live.heard()]);
}
/// Analyses the last minute of sound. False when there is nothing new; else its stats are in `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn live_snapshot(l: *mut Feed) -> bool {
    let l = unsafe { &mut *l };
    let Some(a) = l.live.snapshot() else { return false };
    give(stats(&a).to_vec());
    let rest = Rest::styled(&a.stats);
    match &mut l.mover {
        Some(m) => {
            m.motion.retune(&a);
            (m.analysis, m.rest) = (a, rest);
        }
        None => {
            let mut m = Mover::new(a, rest);
            if let Some(now) = l.now {
                (m.motion.amp, m.motion.freq, m.motion.tex) = (now.amp, now.freq, now.tex);
            }
            l.mover = Some(m);
        }
    }
    true
}
/// As mover_update. False before the first snapshot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn live_update(l: *mut Feed, dt: f64, playing: bool, calm: bool, gentle: bool) -> bool {
    let l = unsafe { &mut *l };
    let (Some(m), Some(now)) = (&mut l.mover, &l.now) else { return false };
    (m.motion.calm, m.motion.gentle) = (calm, gentle);
    let moving = m.motion.follow(dt, now, std::mem::take(&mut l.beat), playing);
    m.report(0.0, moving);
    true
}

// ── pictures, for checking the shaders ──

struct Paint {
    look: Look,
    width: usize,
    height: usize,
}
fn paint(width: usize, height: usize, hue: f64, pulse: f64, glow: f64, detail: f64, periodic: bool) -> Paint {
    Paint { look: Look { hue, pulse, glow, detail, periodic, ..Look::new(PALETTES[0]) }, width, height }
}
/// The solved track's loop (0) or address (1) at a time, `zoom` times closer than it should be.
#[unsafe(no_mangle)]
pub extern "C" fn picture(kind: u32, t: f64, zoom: f64, width: usize, height: usize, hue: f64, pulse: f64, glow: f64, detail: f64) -> usize {
    SOLVED.with_borrow(|s| {
        let Some((iso, _)) = s else { return 0 };
        let p = paint(width, height, hue, pulse, glow, detail, kind == 0);
        let (centre, scale, turn) = match (kind, &iso.cycle, &iso.cycle_centre) {
            (0, Some(cycle), Some(z)) => {
                let cam = loop_camera(cycle, iso.word.len(), t / (8.0 * iso.bar.slot), 1e-10);
                (z.clone(), cam.scale, cam.turn)
            }
            (0, ..) => return 0,
            _ => (iso.address.clone(), (-iso.depth_at(t)).exp2(), 0.0),
        };
        let job = JuliaJob { c: iso.lock.c, centre, scale: scale / zoom, turn, look: p.look, width, height, taps: 4, max_iter: 6000 };
        let engine = DeepJulia::new(job.c, &job.centre, job.max_iter);
        PIXELS.set(raster::julia(&job, &engine));
        3 * width * height
    })
}
/// A deep view, `shift` view units aside.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn view_picture(v: *const DeepView, turn: f64, shift: f64, width: usize, height: usize, hue: f64, pulse: f64, glow: f64, detail: f64) -> usize {
    let p = paint(width, height, hue, pulse, glow, detail, false);
    let sampler = unsafe { &*v }.sampler(1300);
    let res = p.width.min(p.height) as f64;
    let px = 2.0 / res;
    let (sin, cos) = turn.sin_cos();
    let taps = taps(4);
    let mut out = Vec::with_capacity(3 * width * height);
    for i in 0..width * height {
        let (x, y) = ((i % width) as f64, (i / width) as f64);
        let sum = taps.iter().fold([0.0; 3], |sum: [f64; 3], [tx, ty]| {
            let (a, e) = ((x + 0.5 + tx - width as f64 / 2.0) * px, (height as f64 / 2.0 - (y + 0.5 + ty)) * px);
            let s = sampler.sample([cos * a - sin * e + shift, sin * a + cos * e]);
            let s = OrbitSample { n: s.n as u32, escaped: s.escaped, interior: s.interior || s.spread * px <= 4.0, m2: s.m2, logdz: 1e9, de: s.de, trap: s.trap };
            let c = raster::shade(&s, px, res, &p.look);
            std::array::from_fn(|k| sum[k] + c[k])
        });
        out.extend(raster::bytes(sum.map(|v| v / taps.len() as f64)));
    }
    PIXELS.set(out);
    3 * width * height
}
