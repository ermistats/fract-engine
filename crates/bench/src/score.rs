//! Scores against annotations.
use fract_core::audio::progression::CLASSES;

#[derive(Clone, Copy, Debug)]
pub struct Note {
    pub onset: f64,
    pub offset: f64,
    pub midi: f64,
}

/// MIREX tempo rules: within 4 % of the truth, or of its double, triple, half or third.
pub fn tempo(estimate: f64, truth: f64) -> (bool, bool) {
    let near = |k: f64| (estimate - truth * k).abs() <= 0.04 * truth * k;
    (near(1.0), [1.0, 2.0, 3.0, 0.5, 1.0 / 3.0].into_iter().any(near))
}

/// Pitches at time t.
pub fn sounding(notes: &[Note], t: f64) -> Vec<f64> {
    notes.iter().filter(|n| n.onset <= t && t < n.offset).map(|n| n.midi).collect()
}

/// Voices that are annotated notes, one to one, within half a semitone.
pub fn matched(voices: &[f64], truth: &[f64]) -> usize {
    let mut left = truth.to_vec();
    voices
        .iter()
        .filter(|v| {
            let near = (0..left.len()).filter(|&i| (left[i] - **v).abs() <= 0.5).min_by(|&a, &b| (left[a] - **v).abs().total_cmp(&(left[b] - **v).abs()));
            near.map(|i| left.swap_remove(i)).is_some()
        })
        .count()
}

/// Adds the semitone classes between every pair of pitches, octaves folded. Index 0 is one semitone.
pub fn intervals(pitches: &[f64], into: &mut [f64; CLASSES]) {
    for (i, a) in pitches.iter().enumerate() {
        for b in &pitches[i + 1..] {
            let k = (a - b).abs().round() as usize % 12;
            if k > 0 {
                into[k - 1] += 1.0;
            }
        }
    }
}

/// How many classes weigh more than this one. None if it never occurs.
pub fn rank(of: usize, among: &[f64; CLASSES]) -> Option<usize> {
    (among[of] > 0.0).then(|| among.iter().filter(|x| **x > among[of]).count())
}

pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let size = (dot(a, a) * dot(b, b)).sqrt();
    if size > 0.0 { dot(a, b) / size } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_percent_either_way_and_the_usual_multiples() {
        assert_eq!(tempo(124.0, 120.0), (true, true));
        assert_eq!(tempo(126.0, 120.0), (false, false));
        for k in [2.0, 3.0, 0.5, 1.0 / 3.0] {
            assert_eq!(tempo(120.0 * k, 120.0), (false, true));
        }
        assert_eq!(tempo(180.0, 120.0), (false, false));
    }
    #[test]
    fn voices_are_matched_one_to_one() {
        assert_eq!(matched(&[60.0, 60.1], &[60.0]), 1);
        assert_eq!(matched(&[60.4, 64.0, 71.0], &[60.0, 64.3, 67.0]), 2);
        assert_eq!(matched(&[], &[60.0]), 0);
    }
    #[test]
    fn a_major_triad_over_two_octaves() {
        let mut v = [0.0; CLASSES];
        intervals(&[48.0, 64.0, 67.0, 60.0], &mut v);
        assert_eq!(v, [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!([rank(3, &v), rank(6, &v), rank(2, &v), rank(0, &v)], [Some(0), Some(0), Some(2), None]);
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-12 && cosine(&v, &[0.0; CLASSES]) == 0.0);
    }
    #[test]
    fn a_note_sounds_from_its_onset_up_to_its_offset() {
        let notes = [Note { onset: 1.0, offset: 2.0, midi: 60.0 }, Note { onset: 1.5, offset: 3.0, midi: 64.0 }];
        assert_eq!([0.9, 1.0, 1.7, 2.0, 3.0].map(|t| sounding(&notes, t).len()), [0, 1, 2, 1, 0]);
    }
}
