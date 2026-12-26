# Engine

```
crates/
  core/       audio/       analyzer, harmony, progression, rhythm, multifractal, resample, synth, live
              rotation, dimension, pressure, itinerary, component, tour, dragon      the maths
              fixed, perturb, skip, deep_view                                        any depth
              isomorph     music → solved c, cycle, address
              motion       the sound of a moment → c, for the terminal, films and the page
              raster       pictures on the CPU
              verify       every claim, checked
  cli/        the `fract` program: files, sound, terminal, PNG, films
  cuda/       the kernel, its PTX, and the host that runs it
  wasm/       the same core for the browser, 0.4 MB, without glue code
  bench/      scores against annotated recordings
web/          the page: GLSL shaders, controls, plots
```

`core` does no I/O and has one dependency, big integers. Everything that computes something is there and is called from the terminal, CUDA and the browser alike; `web/` only draws and handles input. `web/engine.ts` is the whole border between the two: numbers in, numbers out.

## Audio

Mono, 22 050 Hz, 2048-point Hann frames every 512 samples (43.07 frames per second).

| Measure | Definition |
|---|---|
| Loudness | Frame RMS in dB, Gaussian-smoothed (σ = 2 frames), scaled between the track's 5th and 97th percentiles |
| Brightness | log₂ of the magnitude-weighted spectral centroid above 40 Hz, 5th–95th percentile |
| Spread | log₂ of the mean absolute deviation from the centroid, 5th–95th percentile |
| Silence gate | Frames under −60 dBFS, or 40 dB below the track's 95th percentile, are left out of every percentile and hold the last timbre |
| Onsets | Half-wave rectified flux of log(1 + magnitude), minus its 16-frame mean |
| Tempo | Autocorrelation of the onsets, scored over 1–4 beats, with a log-normal prior at 115 BPM |
| Energy | 0.25 loudness + 0.35 flux + 0.1 onset rate + 0.2 tempo + 0.1 compression, through a mild contrast curve |
| Dimension | Higuchi, k_max = 20, on the loudness curve |

Magnitude weighting rather than power keeps the centroid from collapsing onto the bass. Percentiles rather than extremes keep one loud hit from flattening a track.

**Decoding.** The terminal app reads mp3, aac, flac, vorbis, wav and aiff by itself, the page leaves it to the browser. Resampling is a windowed sinc (Blackman, 32 zero crossings) cut at 0.46 of the lower rate. A 15 kHz tone at 44.1 kHz comes out more than 70 dB down instead of folding to 7 kHz and reading as brightness.

**Live.** An AudioWorklet mixes to mono, resamples and posts 512-sample hops. `live.rs` measures each hop as it does a file. Every 500 ms the last 60 s of sound (silence skipped) are analysed as if they were a track; its bounds normalise the next frames and its statistics glide in log space. Features arrive one hop after the sound.

## Solving

A five-minute song takes 0.6 s from mp3 to solution on all cores of an M4 Pro, one to three seconds in the browser, which uses one. It is split between the two sets of spectra and the dimension solver. Intervals with large numbers are the slow ones: their rays run close to parabolic parameters.

1. Interval → ρ = (a − b)/a. Without two pitched voices, ρ = 1/q with q = 3…9 from the mean brightness.
2. Higuchi dimension D → all c on the ray with dim J = D → a connected one if there is one.
3. Bar word → repelling cycle on that J, refined to 256 bits.
4. Contour word → address, cut where it would need more than 920 bits of zoom.

`motion.rs` then moves c around the solution. Within a bulb it moves λ, elsewhere w = r·e^{iθ}: brightness turns it (by less in quiet passages, where a centroid is mostly noise), loudness and beats push it outwards. Live sound has no solution; there, brightness, tempo and dimension choose the place.

## Rendering on the CPU

One colour model for every depth, all of it a function of the distance estimate in pixels: flat ground, a tone hugging the set, one contour line per octave of distance, and filaments about 1.5 px wide. It matches the GLSL, so the GPU and the CPU draw the same picture. Rows are shared out over all cores.

## On the page

| Key | System | What the music drives |
|---|---|---|
| `julia` | z² + c; plain float32 to 8×, then a `DeepView` at any depth | c along and across the cardioid |
| `loop` | The endless zoom of a repeated bar, float32 at any depth | One loop of the zoom per loop of the bar |
| `address` | The dive to the track's point, float32 at any depth | One symbol per eighth note |
| `dragon` | The track folded onto the Heighway dragon | Cell brightness and colour, and the playhead |

Julia zooms without limit. Past 8× `DeepPilot` folds the controller's pans and zooms into a `DeepView` every frame and re-charts the controller to the origin, so gestures and easing never see a large or a small number; `deep.frag` is the one shader behind Julia at depth, `loop` and `address`. `loop`, `address` and `dragon` need a solved whole track, so they are not available for live sound. The contract between a renderer and its host is the header of `web/render/registry.ts`. The host, `Stage`, lowers sample count before resolution when the GPU falls behind, goes back to full quality when that does not make frames any faster (a 30 Hz cap, not a slow GPU), settles into one full-quality frame, and survives context loss.

`npm test` opens the page's renderers in headless Chrome with a software GL and compares the deep pictures pixel by pixel with the engine's own, up to 10⁴⁵².
