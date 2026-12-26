# Engine

```
src/
  audio/      analyzer    PCM → features, tempo, energy              any runtime
              harmony     PCM → modal interval                       any runtime
              progression interval votes → segments over time        any runtime
              rhythm      onset curve → bar word, contour word       any runtime
              multifractal, synth                                    any runtime
              decode      files → PCM                                Node
              live        tab / microphone → features, 43 per s      browser
  dynamics/   rotation, dimension, pressure, itinerary, perturb, deepView, component, tour, fixed, dragon
  isomorph    music → solved c, cycle, address
  cpu         rasterisers for Julia sets at any depth, and the dragon
  render/     ten real-time renderers, their contract, and a host     browser
  verify      every claim, checked
cli/          terminal app, PNG writer, worker pool
web/          the page: controls, renderers, live maths
```

`dynamics/`, `isomorph` and `cpu` touch neither the DOM nor Node.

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

**Decoding.** WAVE is parsed directly; other formats go through ffmpeg. Resampling is a windowed sinc (Blackman, 32 zero crossings) cut at 0.46 of the lower rate. A 15 kHz tone at 44.1 kHz comes out more than 70 dB down instead of folding to 7 kHz and reading as brightness.

**Live.** An AudioWorklet mixes to mono, resamples and posts 512-sample hops. The main thread measures each hop with the same `SpectralMeter` as a file. Every 500 ms the last 60 s of sound (silence skipped) are analysed as if they were a track; its bounds normalise the next frames and its statistics glide in log space. Features arrive one hop after the sound.

## Solving

`isomorph(pcm)` takes one to two and a half seconds for a three- to five-minute track, split between the two sets of spectra and the dimension solver. Intervals with large numbers are the slow ones: their rays run close to parabolic parameters.

1. Interval → ρ = (a − b)/a. Without two pitched voices, ρ = 1/q with q = 3…9 from the mean brightness.
2. Higuchi dimension D → all c on the ray with dim J = D → a connected one if there is one.
3. Bar word → repelling cycle on that J, refined to 256 bits.
4. Contour word → address, cut where it would need more than 920 bits of zoom.

`isomorphSignature` hands the solution to the real-time renderers. With `param: 'multiplier'` their live mapping moves w = r·e^{iθ} around the solved value: brightness turns θ (by less in quiet passages, where a centroid is mostly noise), loudness and beats push r.

## Rendering on the CPU

One colour model for every depth, all of it a function of the distance estimate in pixels: flat ground, a tone hugging the set, one contour line per octave of distance, and filaments about 1.5 px wide. It matches the GLSL, so the GPU and the CPU draw the same picture. Pictures are split into 16-row bands over all cores but one; each worker rebuilds the reference orbit, which takes milliseconds.

## Real-time renderers

| Key | System | What the music drives |
|---|---|---|
| `julia` | z² + c; plain float32 to 8×, then a `DeepView` at any depth | c along and across the cardioid |
| `loop` | The endless zoom of a repeated bar, float32 at any depth | One loop of the zoom per loop of the bar |
| `address` | The dive to the track's point, float32 at any depth | One symbol per eighth note |
| `dragon` | The track folded onto the Heighway dragon | Cell brightness and colour, and the playhead |
| `qjulia` | q² + c on quaternions, sphere-traced | The 4D slice, tilt and camera |
| `newton` | Relaxed Newton with a Nova term; one root per section of the track | Root radii, relaxation, beat kick |
| `lyapunov` | Logistic map forced by the bar's accents as a continuous A/B sequence | The sequence itself and the window |
| `flame` | Chaos game over 3–5 maps with non-linear variations | Map scales, twist, exposure |
| `tree` | Binary branching, depth from the fractal dimension | Spread, bend, wind |
| `walk` | A turtle: brightness turns, loudness steps | The path |

Julia zooms without limit. Past 8× `DeepPilot` folds the controller's pans and zooms into a `DeepView` every frame and re-charts the controller to the origin, so gestures and easing never see a large or a small number; `deepProgram.ts` is the one shader behind Julia at depth, `loop` and `address`. `loop`, `address` and `dragon` need a solved whole track, so they are not available for live sound. A style is one file and one registry entry. The contract is the header of `src/render/registry.ts`: the host owns the context, `setSong` runs once per track, `draw` paints one complete frame, and returning `true` asks for another (progressive refinement). `Stage` is the host to copy: it lowers sample count before resolution when the GPU falls behind, goes back to full quality when that does not make frames any faster (a 30 Hz cap, not a slow GPU), settles into one full-quality frame, and survives context loss.
