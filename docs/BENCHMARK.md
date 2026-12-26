# Benchmark

How well the engine hears, on recordings somebody else annotated. The tests in this repository use synthetic sound, where the truth is known and the engine does well. This is the other side.

**Data.** [GuitarSet](https://zenodo.org/records/3371780) (Xi, Bittner, Pauwels, Ye and Bello 2018, CC BY 4.0): six guitarists, five styles, about 30 seconds each, played to a click, every note annotated. Here 120 of the 360 excerpts, spread evenly over players. The microphone channel, mixed to mono at 22 050 Hz. A percentage over 60 excerpts is uncertain by about ± 12 points (95 %), over 120 by about ± 9.

|  | All | Accompaniment | Solo |
|---|---|---|---|
| Excerpts | 120 | 60 | 60 |
| **Tempo** within 4 % | 59 % | 57 % | 62 % |
| or a double, triple, half or third of it | 75 % | 72 % | 78 % |
| always the same tempo, the luckiest one | 30 % | 30 % | 30 % |
| **Voices** that are real notes (precision) | 54 % | 58 % | 46 % |
| real notes that are found (recall) | 71 % | 63 % | 94 % |
| **Interval** of the excerpt is the commonest one played | 43 % | 58 % | 28 % |
| is among the three commonest | 65 % | 92 % | 35 % |
| always the same interval, the luckiest one | 31 % | 41 % | 26 % |
| Interval histogram, cosine to the notes’ own | 0.68 | 0.84 | 0.50 |

The constant rows are the bar to clear: the single answer that would score best without listening, chosen with hindsight.

## Reading it

- **Tempo** is right on 59 % of the excerpts, twice as often as the luckiest constant. Another 16 % are off by a factor of two or three. The remaining quarter is wrong.
- **Voices.** Of the notes that sound, 71 % are found, nearly all of them when one note sounds at a time. But 46 % of the voices reported are not annotated notes. That is the weakest link: every false voice adds false intervals.
- **Interval.** In accompaniment the interval reported is among the three commonest 92 % of the time, and the commonest itself 58 % of the time against 41 % for the constant. In solos it is no better than guessing (28 % against 26 %): with one note at a time there is hardly an interval to hear, and what is measured are notes that overlap.

So the rotation number of a chordal track means something, and that of a solo line does not. The next thing to improve is the precision of the voices.

## Run it

```sh
cargo run --release -p fract-bench                    # 60 excerpts, a few minutes
cargo run --release -p fract-bench -- 360 --markdown
```

The clips are streamed from [a public copy](https://huggingface.co/datasets/jhartquist/guitarset), analysed in memory and dropped. The host limits anonymous clients, so the program reads one clip at a time and waits when it is asked to. It is not part of CI, which should not depend on somebody else's server.

One instrument is a narrow test. Nothing here says how the engine does on full mixes, and the solved dimension has no ground truth to compare with: it is checked in [VALIDATION.md](VALIDATION.md).
