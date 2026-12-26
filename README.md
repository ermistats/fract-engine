# fract-engine

Music in, dynamical systems out. The engine analyses a track and then **solves** for a Julia set whose invariants match it, instead of mapping loudness to a colour or pitch to a slider.

It is written in Rust: audio analysis, dynamics in f64 and in arbitrary precision, a terminal app, and an optional CUDA backend for large pictures and films. It runs on Windows, macOS and Linux as one program, about 3 MB, that needs nothing installed. A small web page shows the maths live.

```sh
git clone https://github.com/ermistats/fract-engine && cd fract-engine
cargo run --release -- play song.mp3
cargo run --release -- play synth:groove      # no file at hand
```

![A bar of rhythm as an endless zoom](docs/img/loop.gif)

*The bar `11010010` as a repelling cycle of z² + c. One bar zooms in 1304× and lands on the picture it started from.*

## The idea

Most visualisers pick a parameter and wiggle it. Here each musical quantity goes to the dynamical quantity of the same kind, and the equation is solved for it.

| In the music | In the dynamics of z² + c | How it is found |
|---|---|---|
| Dominant interval, a ratio *a : b* | Rotation number of the α fixed point: *a* spiral arms | Harmonic sieve → Stern–Brocot → multiplier map |
| How that interval changes over the track | A path of *c* from bulb to bulb of the Mandelbrot set, through their roots | Viterbi → multiplier of the bulb's cycle, as a power series |
| Fractal dimension of the loudness curve | Hausdorff dimension of the Julia set | Eigenvalue of the transfer operator, with bounds, solved for c |
| Accent pattern of a bar, looped | A repelling cycle, whose multiplier is the zoom per loop | Periodic itinerary → pull-back → Newton |
| Up / down contour of the whole track | One point of the Julia set, which spells the track when iterated | Symbolic coding in arbitrary precision |
| The track's energy over time | The same measure on the plane | Heighway dragon as a measure-preserving fold |

| Fifth, 3 : 2 | Fourth, 4 : 3 |
|---|---|
| ![three arms](docs/img/fifth.png) | ![four arms](docs/img/fourth.png) |
| **Major third, 5 : 4** | **Major second, 9 : 8** |
| ![five arms](docs/img/third.png) | ![nine arms](docs/img/second.png) |

Same groove, different chord. Consonant intervals have small numbers and give few arms.

![A fifth turning into a major third](docs/img/harmony.png)

When the harmony changes, *c* moves to the next interval's bulb the only way that crosses just two bifurcations: here a fifth (3 arms) opens, passes through a loop, and closes as a major third (5 arms) ([how](docs/THEORY.md#following-it-through-the-track)).

The derivations are in [docs/THEORY.md](docs/THEORY.md), the architecture and audio pipeline in [docs/ENGINE.md](docs/ENGINE.md).

## Does it hold up?

`fract verify` checks every claim against a closed form, a published value or a slower exact computation. A selection (all of it: [docs/VALIDATION.md](docs/VALIDATION.md)):

| Check | Reference | Measured |
|---|---|---|
| dim J(−1) | proved: 1.268352 to 1.268353 (Pollicott) | 1.268353 |
| dim J of the rabbit | 1.3934 (McMullen) | 1.3934, bounds [1.3912, 1.3952] |
| Sets solved for dimensions 1.40, 1.55 and 1.60, by an independent box count | 1.40, 1.55, 1.60 | 1.405, 1.551, 1.600 |
| 1000 symbols stored in one point and read back | 0 errors | 0 errors |
| Deep zoom at 1e259 against exact arithmetic, 200 pixels | 0 wrong iteration counts | 0 |
| A view at 10³⁶², in float64, against exact arithmetic, 40 pixels | 0 wrong | 0 |
| Self-similarity of a looped bar, distance ratio against \|Λ\| | 0 error | below 1e-9 |

## Terminal app

```
fract play    <track> [--engine julia|loop|address|dragon] [--mute] [--from s]
fract analyze <track> [--json]
fract render  <track> [--engine …] [--at s] [--size 1200x900] [--samples 4] [--out file.png]
fract movie   <track> [--engine …] [--size 1920x1080] [--fps 60] [--out film.mp4]
fract gpu     checks an NVIDIA card against the CPU and measures it
fract verify  [group …]
```

`cargo install --path crates/cli` gives you the `fract` command. It reads mp3, m4a, flac, ogg, wav and aiff by itself; only `movie` needs ffmpeg, and without it writes the frames as PNGs. While playing: `1`–`4` switch engine, space pauses, ←/→ seek, `q` quits.

| Engine | What you see |
|---|---|
| `julia` | The solved set, breathing around its solution with brightness and loudness |
| `loop` | The bar as an endless zoom, one turn of the loop per pass |
| `address` | A dive to the track's own point, one symbol per eighth note. A 138-second song at 130 BPM ends at 1e189× |
| `dragon` | The whole track folded onto the Heighway dragon, with a playhead |

![A track on its dragon](docs/img/dragon.png)

*`dragon`: 49 seconds of music, 2¹⁸ slices of time, one cell each. Brightness is loudness, colour is the spectral centroid. The dark arm at the top right is the track's quiet opening.*

```
$ fract analyze synth:groove

  interval        694 cents ≈ 3/2 (+7.6), 22 % of the harmony
    → rotation    α turns by 1/3 (Stern–Brocot RL): 3 arms
  loudness curve  fractal dimension 1.4027
    → Julia set   dim_H = 1.4034 in [1.3957, 1.4130] at |f′(α)| = 1.1248, connected
    → c           -0.123051924049 + 0.761006380931i
  bar             11010010 (contrast 1.00)
    → cycle       period 8, |Λ| = 1287.36
```

## CUDA

`render` and `movie` draw on an NVIDIA card when there is one (`--device cpu` keeps them off it). The reference orbit is computed in arbitrary precision on the CPU; the card follows every pixel through it in f64, with the same linear blocks and rebasing as the CPU engine, in launches of about a tenth of a second so that Windows does not reset it. Nothing from CUDA is needed to build, and only the driver to run: the kernel is committed as PTX, which CI compiles again from [`julia.cu`](crates/cuda/kernels/julia.cu) and compares.

The runners have no NVIDIA card, so CI compiles the same source for the CPU and compares its pictures with the Rust engine. `fract gpu` does that comparison on a real card.

On an RTX 4070 under Windows 11, 1920 × 1080 with 4 samples a pixel:

| | CPU | GPU | Pixels that differ | Control: 2 % larger view |
|---|---|---|---|---|
| Julia | 219 ms | 32 ms | 0.000 % | 10.2 % |
| Loop, 10¹⁰× | 479 ms | 81 ms | 0.000 % | 10.4 % |
| Address, a quarter down | 784 ms | 127 ms | 0.000 % | 8.6 % |
| Address, at the end | 722 ms | 128 ms | 0.000 % | 14.3 % |

A pixel differs when a channel is more than two levels apart. The CPU side uses every core.

## The page

The same engine as a WebAssembly module, with WebGL2 shaders. It needs Rust's `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`) and Node:

```sh
cd web && npm install && npm run dev
```

![Controls, the fractal, and the maths](docs/img/page.png)

Controls on the left: a file, or any audio you put in `songs/` (ignored by git), the four fractals, and at the foot one button for the microphone, another tab and downloading the picture. The small bar on the picture zooms and turns it, and every new track gets a random palette. Maths on the right, live: the equation being iterated with its current values, the spectrum with the voices found in it, the interval histogram, c on the parameter plane with the ray it was solved on, the critical orbit, dim J against r, the bar and the contour as symbols, and the digits of the track's own point lighting up as the zoom needs them.

Julia zooms without limit, and **stays on its detail while the music moves c**. Hold **+** to dive: it aims at the nearest point of the set and then follows an address spelled by the track. In the picture above the zoom is 10⁵⁷, a third of the way into the song. The orbit is computed backwards, where errors shrink, so ordinary float64 does it at any depth; big numbers are only used to print the coordinate ([how](docs/THEORY.md#6-a-view-that-follows-c)). At 10¹²⁰⁵ the float32 GPU picture still agrees with the CPU on 99.9 % of the pixels.

Everything stays in the browser: no file and no sound is uploaded.

## Library

```rust
use fract_core::{dimension, isomorph::isomorph, pressure};

let iso = isomorph(&pcm);                                        // mono f32 at 22 050 Hz
iso.lock.c;                                                      // the solved constant
pressure::enclose_dimension([-1.0, 0.0], &Default::default());   // dim 1.2684 and its bounds
dimension::lock_dimension(1.4, &dimension::scan_ray(1.0 / 3.0)); // every c on that ray with dimension 1.4
```

## Limits

- **The interval is the strongest one, not "the key".** In dense mixes it can hold as little as 8 % of the harmonic weight. `analyze` prints that share. Followed over time, notes played one after the other blur into the same frame, which favours seconds.
- **Some dimensions are out of reach.** Along the 1/3 ray the peak is about 1.6. Above it the closest set is used and marked as clamped.
- **The solved dimension is measured, not proved.** Over 32 combinations of ray and target, 40 of 42 measured solutions held up to 0.002 against a finer net, the worst to 0.005. Next to parabolic parameters the measurement does not settle: 5 more solutions came from a cheaper estimate and are marked `approximate`. The bounds are checked at a few thousand points, not everywhere.
- **Tempo:** on 72 synthetic grooves from 72 to 176 BPM, 52 were read exactly, 6 an octave off and 14 wrong. All 14 were at 150 BPM or faster, with even hi-hats.
- **Loudness is not a clean power law.** On three real tracks the log–log fits reached only R² ≈ 0.97: a steady beat has a preferred scale. The dimension is a well-defined estimate, not proof that the curve is a fractal.
- **"New" means new here.** A short search found music visualisers that steer Julia sets, but none that solve for these invariants. That was a web search, not a literature review.

## On real recordings

`cargo run --release -p fract-bench` scores the engine against [GuitarSet](docs/BENCHMARK.md), 120 annotated guitar excerpts. Tempo is right on 59 % (75 % allowing doubles and halves). The solved interval is among the three commonest ones played in 92 % of the accompaniments, and no better than a guess in solos.

## Development

```sh
cargo test --release --workspace   # against closed forms, published values and exact arithmetic
cd web && npm test                 # the shaders against the engine, in headless Chrome
```

| | |
|---|---|
| [`crates/core`](crates/core) | Analysis, dynamics, solver, pictures, self-checks. No I/O, one dependency (big integers) |
| [`crates/cli`](crates/cli) | The `fract` program: decoding, sound, terminal, PNG, films |
| [`crates/cuda`](crates/cuda) | The CUDA kernel and its host |
| [`crates/wasm`](crates/wasm) | The core for the browser |
| [`crates/bench`](crates/bench) | Scores against annotated recordings |
| [`web`](web) | The page: shaders, controls, plots |

## Licence

[MIT](LICENSE)
