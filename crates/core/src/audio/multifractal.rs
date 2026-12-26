//! Multifractal detrended fluctuation analysis (Kantelhardt et al. 2002): F_q(s) ~ s^h(q). h(2) is the
//! Hurst exponent; h falling with q means loud and quiet spells scale differently.
use super::analyzer::line;

#[derive(Clone, Debug)]
pub struct Multifractal {
    pub q: Vec<f64>,
    pub h: Vec<f64>,
    pub tau: Vec<f64>,
    pub alpha: Vec<f64>,
    pub f: Vec<f64>,
    /// h(2), NaN when 2 is not among q.
    pub hurst: f64,
    /// Worst R² of the log–log fits: below about 0.98 the scaling is no clean power law.
    pub fit: f64,
}

/// Scales up to n/6 make sense. None when they do not span a factor of four.
pub fn mfdfa(x: &[f64], q: &[f64], min_scale: usize, max_scale: usize) -> Option<Multifractal> {
    const SCALES: usize = 20;
    let n = x.len();
    if max_scale < 4 * min_scale {
        return None;
    }
    let mean = x.iter().sum::<f64>() / n as f64;
    let mut acc = 0.0;
    let profile: Vec<f64> = x.iter().map(|v| { acc += v - mean; acc }).collect();
    let mut scales: Vec<usize> = (0..SCALES)
        .map(|i| (min_scale as f64 * (max_scale as f64 / min_scale as f64).powf(i as f64 / (SCALES - 1) as f64)).round() as usize)
        .collect();
    scales.dedup();
    let mut log_f = vec![Vec::new(); q.len()];
    for &s in &scales {
        // variance around the least-squares line of a segment
        let detrended = |y: &[f64]| {
            let m = s as f64;
            let (sy, sxy, syy) = y.iter().enumerate().fold((0.0, 0.0, 0.0), |(a, b, c), (i, y)| (a + y, b + i as f64 * y, c + y * y));
            let (mx, my) = ((m - 1.0) / 2.0, sy / m);
            let cov = sxy - m * mx * my;
            ((syy - m * my * my - cov * cov / (m * (m * m - 1.0) / 12.0)) / m).max(1e-24)
        };
        // from both ends, so the remainder is not thrown away
        let mut vars: Vec<f64> = profile.chunks_exact(s).map(detrended).collect();
        if n % s != 0 {
            vars.extend(profile[n % s..].chunks_exact(s).map(detrended));
        }
        for (q, out) in q.iter().zip(&mut log_f) {
            let m = vars.iter().map(|v| if *q == 0.0 { v.ln() } else { v.powf(q / 2.0) }).sum::<f64>() / vars.len() as f64;
            out.push(if *q == 0.0 { m / 2.0 } else { m.ln() / q });
        }
    }
    let log_s: Vec<f64> = scales.iter().map(|s| (*s as f64).ln()).collect();
    let fits: Vec<_> = log_f.iter().map(|y| line(&log_s, y)).collect();
    let h: Vec<f64> = fits.iter().map(|f| f.slope).collect();
    let tau: Vec<f64> = q.iter().zip(&h).map(|(q, h)| q * h - 1.0).collect();
    let alpha: Vec<f64> = (0..q.len())
        .map(|k| {
            let (a, b) = (k.saturating_sub(1), (k + 1).min(q.len() - 1));
            (tau[b] - tau[a]) / (q[b] - q[a])
        })
        .collect();
    Some(Multifractal {
        f: (0..q.len()).map(|k| q[k] * alpha[k] - tau[k]).collect(),
        hurst: q.iter().position(|q| *q == 2.0).map_or(f64::NAN, |k| h[k]),
        fit: fits.iter().map(|f| f.r2).fold(f64::INFINITY, f64::min),
        q: q.to_vec(),
        h,
        tau,
        alpha,
    })
}
