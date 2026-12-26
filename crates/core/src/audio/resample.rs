//! Band-limited resampling: windowed sinc (Blackman, 16 periods a side), cut off at 0.46 of the lower
//! rate. Plain interpolation would fold treble back and read as brightness that is not there.
use crate::parallel;
use std::f64::consts::PI;

pub fn resample(x: &[f32], from: f64, to: f64) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    const PHASES: usize = 512;
    let fc = 0.46 * from.min(to) / from;
    let half = (16.0 / fc).ceil() as isize;
    let width = 2 * half as usize;
    let table: Vec<Vec<f32>> = (0..=PHASES)
        .map(|q| {
            let row: Vec<f64> = (0..width as isize)
                .map(|k| {
                    let t = (k - half + 1) as f64 - q as f64 / PHASES as f64;
                    let s = if t == 0.0 { 2.0 * fc } else { (2.0 * PI * fc * t).sin() / (PI * t) };
                    let u = (t + half as f64) / width as f64;
                    if u <= 0.0 || u >= 1.0 { 0.0 } else { s * (0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos()) }
                })
                .collect();
            let sum: f64 = row.iter().sum();
            row.into_iter().map(|w| (w / sum) as f32).collect()
        })
        .collect();
    let n = (x.len() as f64 * to / from) as usize;
    const RUN: usize = 8192;
    parallel::map(n.div_ceil(RUN), |r| {
        (r * RUN..n.min((r + 1) * RUN))
            .map(|i| {
                let p = i as f64 * from / to;
                let j = p.floor();
                let row = &table[((p - j) * PHASES as f64).round() as usize];
                let a = j as isize - half + 1;
                row.iter().zip(a..).filter(|(_, i)| *i >= 0 && (*i as usize) < x.len()).map(|(w, i)| f64::from(x[i as usize]) * f64::from(*w)).sum::<f64>() as f32
            })
            .collect::<Vec<f32>>()
    })
    .concat()
}
