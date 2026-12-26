//! Magnitude spectrum of a real frame, by a complex FFT of half its length.
use crate::complex::{C, TAU, mul};

pub struct Spectrum {
    n: usize,
    window: Vec<f64>,
    twiddle: Vec<C>,
    reverse: Vec<u32>,
}

impl Spectrum {
    /// `window` has the frame's length, a power of two.
    pub fn new(window: Vec<f64>) -> Self {
        let n = window.len();
        assert!(n.is_power_of_two() && n >= 4);
        let twiddle = (0..n / 2).map(|k| { let (s, c) = (-TAU * k as f64 / n as f64).sin_cos(); [c, s] }).collect();
        let bits = (n / 2).trailing_zeros();
        let reverse = (0..n as u32 / 2).map(|i| i.reverse_bits() >> (32 - bits)).collect();
        Spectrum { n, window, twiddle, reverse }
    }

    /// |X(k)| for k < n/2 of the windowed frame at `start`, zero outside the signal.
    pub fn magnitudes(&self, pcm: &[f32], start: isize, out: &mut Vec<f64>) {
        let m = self.n / 2;
        let at = |i: usize| {
            let k = start + i as isize;
            if k < 0 { 0.0 } else { pcm.get(k as usize).map_or(0.0, |&x| f64::from(x)) * self.window[i] }
        };
        let mut z: Vec<C> = self.reverse.iter().map(|&r| [at(2 * r as usize), at(2 * r as usize + 1)]).collect();
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            // the table is for n points, this stage has len
            let stride = self.n / len;
            for block in z.chunks_exact_mut(len) {
                let (a, b) = block.split_at_mut(half);
                for k in 0..half {
                    let v = mul(b[k], self.twiddle[k * stride]);
                    let u = a[k];
                    a[k] = [u[0] + v[0], u[1] + v[1]];
                    b[k] = [u[0] - v[0], u[1] - v[1]];
                }
            }
            len *= 2;
        }
        // even and odd samples were the real and imaginary parts: take them apart
        out.clear();
        out.extend((0..m).map(|k| {
            let (a, b) = (z[k], z[(m - k) % m]);
            let even = [(a[0] + b[0]) / 2.0, (a[1] - b[1]) / 2.0];
            let odd = [(a[1] + b[1]) / 2.0, (b[0] - a[0]) / 2.0];
            let t = mul(odd, self.twiddle[k]);
            let (x, y) = (even[0] + t[0], even[1] + t[1]);
            (x * x + y * y).sqrt()
        }));
    }
}
