//! A parallel map over an index range, on plain threads. Sequential in WebAssembly.

#[cfg(not(target_arch = "wasm32"))]
pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(n);
    if threads < 2 {
        return (0..n).map(f).collect();
    }
    // small blocks from a shared counter: items may take very different times
    let block = (n / (threads * 8)).max(1);
    let next = AtomicUsize::new(0);
    let mut parts: Vec<(usize, Vec<T>)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let a = next.fetch_add(block, Relaxed);
                        if a >= n {
                            return mine;
                        }
                        mine.push((a, (a..n.min(a + block)).map(&f).collect::<Vec<T>>()));
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().expect("a worker panicked")).collect()
    });
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

#[cfg(target_arch = "wasm32")]
pub fn map<T>(n: usize, f: impl Fn(usize) -> T) -> Vec<T> {
    (0..n).map(f).collect()
}
