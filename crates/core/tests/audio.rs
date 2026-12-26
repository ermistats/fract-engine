//! The audio side against what the TypeScript engine answered (tests/golden/audio.txt).
use fract_core::audio::analyzer::analyze;
use fract_core::audio::harmony::{self, Probe};
use fract_core::audio::live::Live;
use fract_core::audio::multifractal::mfdfa;
use fract_core::audio::resample::resample;
use fract_core::audio::synth::{Groove, cascade, dyad, groove};
use fract_core::audio::{analyzer, progression};
use fract_core::isomorph::isomorph;
use fract_core::motion::{Motion, Rest};

const GOLDEN: &str = include_str!("golden/audio.txt");

fn rows(key: &'static str) -> impl Iterator<Item = Vec<&'static str>> {
    GOLDEN.lines().filter_map(move |l| {
        let mut w = l.split(' ');
        (w.next() == Some(key)).then(|| w.collect())
    })
}
fn numbers(row: &[&str]) -> Vec<f64> {
    row.iter().map(|x| x.parse().unwrap()).collect()
}
#[track_caller]
fn near(a: f64, b: f64, tol: f64) {
    assert!(a == b || (a - b).abs() <= tol * b.abs().max(1.0), "{a} against {b}");
}
fn track(name: &str) -> Vec<f32> {
    groove(&match name {
        "a" => Groove::default(),
        "b" => Groove { ratio: 4.0 / 3.0, pattern: "10010010", bpm: 104.0, bars: 16, ..Groove::default() },
        _ => Groove { ratio: 7.0 / 5.0, pattern: "10100100", bpm: 92.0, bars: 20, seed: 3 },
    })
}

#[test]
fn test_signals() {
    for r in rows("pcm") {
        let (pcm, want) = (track(r[0]), numbers(&r[1..]));
        assert_eq!(pcm.len() as f64, want[0]);
        for (i, w) in [1000, 40000, 99999, 200000].into_iter().zip(&want[1..]) {
            near(f64::from(pcm[i]), *w, 1e-7);
        }
    }
}

#[test]
fn features_and_tempo() {
    for r in rows("stats") {
        let a = analyzer::analyze(&track(r[0]));
        let s = a.stats;
        let got = [s.duration, s.bpm, s.energy, s.brightness, s.complexity, s.mean_amp, s.mean_freq, s.mean_tex];
        for (g, w) in got.into_iter().zip(numbers(&r[1..])) {
            near(g, w, 1e-7);
        }
        for f in rows("frame").filter(|f| f[0] == r[0]) {
            let want = numbers(&f[1..]);
            let i = want[0] as usize;
            for (g, w) in [&a.features.amp, &a.features.freq, &a.features.texture].into_iter().zip(&want[1..]) {
                near(f64::from(g[i]), *w, 1e-6);
            }
        }
    }
}

#[test]
fn harmony_and_its_changes() {
    for r in rows("interval") {
        let h = harmony::analyze(&track(r[0]));
        let i = h.interval.unwrap();
        for (g, w) in [i.ratio.p as f64, i.ratio.q as f64, i.cents, i.error, i.strength].into_iter().zip(numbers(&r[1..])) {
            near(g, w, 1e-7);
        }
        let want: Vec<_> = rows("segment").filter(|s| s[0] == r[0]).map(|s| numbers(&s[1..])).collect();
        assert_eq!(h.progression.len(), want.len());
        for (g, w) in h.progression.iter().zip(want) {
            near(g.start, w[0], 1e-12);
            near(g.end, w[1], 1e-12);
            assert_eq!(g.class as f64, w[2]);
            near(g.share, w[3], 1e-6);
        }
    }
    let mut mag = Vec::new();
    let voices = Probe::default().around(&dyad(1.25, 6.0), 3.0, &mut mag);
    let want: Vec<_> = rows("voice").map(|r| numbers(&r)).collect();
    assert_eq!(voices.len(), want.len());
    for (g, w) in voices.iter().zip(want) {
        near(g.hz, w[0], 1e-8);
        near(g.salience, w[1], 1e-8);
    }
}

#[test]
fn whole_solution() {
    for r in rows("solved") {
        let x = isomorph(&track(r[0]));
        let n = |i: usize| -> f64 { r[i].parse().unwrap() };
        assert_eq!((x.rotation.p as f64, x.rotation.q as f64), (n(1), n(2)));
        near(x.target, n(3), 1e-8);
        near(x.lock.r, n(4), 1e-4);
        near(x.lock.dim, n(5), 1e-4);
        assert_eq!(x.lock.connected, n(6) == 1.0);
        near(x.enclosure.lo, n(7), 2e-3);
        near(x.enclosure.hi, n(8), 2e-3);
        near(x.bar.slot, n(9), 1e-12);
        near(x.bar.contrast, n(10), 1e-5);
        let text = |w: &[u8]| w.iter().map(u8::to_string).collect::<String>();
        assert_eq!(text(&x.word), r[11]);
        assert_eq!(x.cycle.as_ref().map_or(0, |p| p.period) as f64, n(12));
        assert_eq!(text(&x.contour), r[13]);
        assert!((f64::from(x.address.bits) - n(14)).abs() <= 1.0);
        near(*x.depth.last().unwrap(), n(15), 1e-3);
        near(x.depth_at(11.3), n(16), 1e-3);
        let m = x.multifractal.as_ref().unwrap();
        near(m.hurst, n(17), 1e-9);
        near(m.fit, n(18), 1e-9);
        near(x.higuchi.r2, n(19), 1e-9);
        assert_eq!(x.tour().is_some(), !x.harmony.progression.is_empty());
    }
}

#[test]
fn scaling_and_resampling() {
    let q: Vec<f64> = (-5..=5).map(f64::from).collect();
    let m = mfdfa(&cascade(0.3, 14), &q, 16, (1 << 14) / 6).unwrap();
    let want = numbers(&rows("mfdfa").next().unwrap());
    for (g, w) in m.h.iter().chain([&m.fit]).zip(want) {
        near(*g, w, 1e-9);
    }
    let x: Vec<f32> = (0..44100).map(|i| ((f64::from(i) * 0.05).sin() + 0.3 * (f64::from(i) * 1.9).sin()) as f32).collect();
    let y = resample(&x, 44100.0, 22050.0);
    let want = numbers(&rows("resample").next().unwrap());
    assert_eq!(y.len() as f64, want[0]);
    for (i, w) in [10, 1000, 11111, 22049].into_iter().zip(&want[1..]) {
        near(f64::from(y[i]), *w, 1e-6);
    }
}

#[test]
fn silence_and_scraps() {
    for n in [0, 1, 500, 2048, 22050, 60000] {
        let h = harmony::analyze(&vec![0.0; n]);
        assert!(h.interval.is_none() && h.progression.is_empty());
        let a = analyzer::analyze(&vec![0.0; n]);
        assert!(a.features.amp.iter().chain(&a.features.freq).all(|v| v.is_finite()));
    }
    assert!(isomorph(&vec![0.0; 66150]).lock.dim.is_finite());
    assert!(progression::decode(&[], 2.0).is_empty());
}

/// Sound arriving hop by hop ends up measured like the same sound as a file.
#[test]
fn live_sound() {
    let pcm = groove(&Groove { bpm: 126.0, bars: 20, ..Groove::default() });
    let whole = analyze(&pcm).stats;
    let mut live = Live::default();
    let (mut last, mut beats, mut snapshots) = (None, 0, 0);
    for (i, hop) in pcm.chunks_exact(512).enumerate() {
        let m = live.hop(hop);
        assert!([m.amp, m.freq, m.tex, m.onset].iter().all(|v| (0.0..=1.0).contains(v)));
        beats += usize::from(m.onset > 0.6);
        if i % 22 == 21 {
            if let Some(a) = live.snapshot() {
                assert!(live.heard() >= 3.0);
                snapshots += 1;
                last = Some(a);
            }
        }
    }
    let s = last.expect("a snapshot").stats;
    assert!(snapshots > 50 && beats > 40, "{snapshots} snapshots, {beats} beats");
    near(s.bpm, whole.bpm, 3.0);
    near(s.brightness / whole.brightness, 1.0, 0.05);
    near(s.energy, whole.energy, 0.05);
    near(s.complexity, whole.complexity, 0.05);
    // silence adds nothing to the window
    let heard = live.heard();
    let quiet = (0..200).map(|_| live.hop(&[0.0; 512])).last().unwrap();
    assert!(!quiet.sounding && quiet.amp <= 0.02 && live.heard() < heard + 0.2);
    live.snapshot();
    assert!(live.snapshot().is_none());
}

/// What moves c: at the track's means nothing does, and beats decay.
#[test]
fn motion() {
    let iso = isomorph(&groove(&Groove { bars: 16, ..Groove::default() }));
    let a = &iso.analysis;
    let lock = Rest::Lock { turns: iso.rotation.turns(), r: iso.lock.r };
    let mut m = Motion::new(a);
    let c = m.c(&lock, 0.0);
    near(c[0], iso.lock.c[0], 1e-12);
    near(c[1], iso.lock.c[1], 1e-12);
    assert!(!m.update(a, 0.02, None, false), "the portrait stands still");
    let mut beats = 0;
    for i in 0..600 {
        let before = m.pulse;
        assert!(m.update(a, 0.02, Some(f64::from(i) * 0.02), true));
        beats += usize::from(m.pulse > before + 0.3);
        assert!((0.0..=1.0).contains(&m.pulse));
    }
    assert!(beats > 10, "{beats} beats");
    near(m.phase, 12.0, 1e-9);
    // after pausing everything comes to rest
    assert!((0..200).any(|_| !m.update(a, 0.02, Some(12.0), false)) && m.pulse == 0.0);
}
