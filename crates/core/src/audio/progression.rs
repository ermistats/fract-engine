//! Which interval the harmony dwells on over time. A few seconds hold too few notes for a precise ratio,
//! so windows vote for one of eleven just intervals, one per semitone, and Viterbi's algorithm finds the
//! sequence that explains the votes with the fewest changes.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalClass {
    /// Frequency ratio a : b.
    pub a: u32,
    pub b: u32,
    /// Rotation number p/q = (a − b)/a in lowest terms.
    pub p: u32,
    pub q: u32,
}
const fn class(a: u32, b: u32) -> IntervalClass {
    let (mut x, mut y) = (a - b, a);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    IntervalClass { a, b, p: (a - b) / x, q: a / x }
}
pub const CLASSES: usize = 11;
/// Class k is k + 1 semitones. Their rotation numbers increase from 1/16 to 7/15.
pub const INTERVAL_CLASSES: [IntervalClass; CLASSES] = [
    class(16, 15), class(9, 8), class(6, 5), class(5, 4), class(4, 3), class(7, 5), class(3, 2), class(8, 5), class(5, 3), class(9, 5), class(15, 8),
];

/// Width of a class, cents.
const SIGMA: f64 = 25.0;
const EPSILON: f64 = 0.03;
/// Cost of a change, nats.
const KAPPA: f64 = 2.0;

pub type Votes = [f64; CLASSES];

/// Adds an interval of 0..1200 cents.
pub fn vote(votes: &mut Votes, cents: f64, weight: f64) {
    let k = (cents / 100.0).round();
    // a neighbour a semitone away would get e⁻⁸
    if (1.0..=11.0).contains(&k) {
        votes[k as usize - 1] += weight * (-(cents - 100.0 * k).powi(2) / (2.0 * SIGMA * SIGMA)).exp();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// Seconds.
    pub start: f64,
    pub end: f64,
    /// Index into [`INTERVAL_CLASSES`].
    pub class: usize,
    /// Mean share of the votes it won with.
    pub share: f64,
}

fn top(v: &Votes) -> usize {
    (1..CLASSES).fold(0, |i, k| if v[k] > v[i] { k } else { i })
}

/// Empty when nothing was heard.
pub fn decode(votes: &[Votes], window: f64) -> Vec<Segment> {
    let shares: Vec<Option<Votes>> = votes
        .iter()
        .map(|v| {
            let s: f64 = v.iter().sum();
            (s > 0.0).then(|| v.map(|x| x / s))
        })
        .collect();
    if shares.iter().all(Option::is_none) {
        return Vec::new();
    }
    // a silent window says nothing: every class scores the same
    let score = |t: usize| shares[t].map_or([0.0; CLASSES], |s| s.map(|x| (x + EPSILON).ln()));
    let mut best = score(0);
    let from: Vec<[usize; CLASSES]> = (1..votes.len())
        .map(|t| {
            let (lead, s, last) = (top(&best), score(t), best);
            std::array::from_fn(|k| {
                let stay = last[k] >= last[lead] - KAPPA;
                best[k] = s[k] + if stay { last[k] } else { last[lead] - KAPPA };
                if stay { k } else { lead }
            })
        })
        .collect();
    let mut path = vec![top(&best); votes.len()];
    for t in (1..votes.len()).rev() {
        path[t - 1] = from[t - 1][path[t]];
    }
    let mut t = 0;
    path.chunk_by(|a, b| a == b)
        .map(|run| {
            let (a, class) = (t, run[0]);
            t += run.len();
            let heard: Vec<f64> = shares[a..t].iter().flatten().map(|s| s[class]).collect();
            let share = if heard.is_empty() { 0.0 } else { heard.iter().sum::<f64>() / heard.len() as f64 };
            Segment { start: a as f64 * window, end: t as f64 * window, class, share }
        })
        .collect()
}
