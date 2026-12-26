# Theory

Throughout, f(z) = z² + c, J is its Julia set, M the Mandelbrot set, and fⁿ the n-th iterate.

## 1. An interval is a rotation number

The α fixed point satisfies z = z² + c. Writing its multiplier f′(α) = 2α as w gives α = w/2 and

    c(w) = w/2 − w²/4 .                                                                    (1)

|w| = 1 is the boundary of the main cardioid, and w = e^{2πiρ} means f turns its neighbourhood of α by ρ of a turn per step. At a rational ρ = p/q the q-th iterate is tangent to the identity there: q petals meet at α, and just outside (|w| slightly above 1) the critical orbit is captured by an attracting cycle of period q whose points are permuted around α as a rotation by p/q. That is what the eye reads as a set with q arms.

Two tones a : b are in the same situation. The slower one completes b/a of a cycle for every cycle of the faster one, so relative to it the phase returns after a steps, having turned by −b/a ≡ (a − b)/a (mod 1). So

    ratio a : b   →   ρ = (a − b)/a ,   q = a arms.                                        (2)

Conjugating c mirrors J and sends ρ to 1 − ρ, so the choice of sign is only a choice of half-plane.

| Interval | Ratio | ρ | Arms |
|---|---|---|---|
| fifth | 3 : 2 | 1/3 | 3 |
| fourth | 4 : 3 | 1/4 | 4 |
| major third | 5 : 4 | 1/5 | 5 |
| major sixth | 5 : 3 | 2/5 | 5 |
| minor third | 6 : 5 | 1/6 | 6 |
| tritone | 7 : 5 | 2/7 | 7 |
| major second | 9 : 8 | 1/9 | 9 |
| minor second | 16 : 15 | 1/16 | 16 |

**From sound to a : b.** Spectral peaks of one note already stand in the ratios 2 : 1, 3 : 2, 4 : 3. `audio/harmony.ts` therefore takes the most salient fundamental, deletes its harmonics, and repeats, so only intervals *between* notes are counted. Their modal value, in cents, is widened to ±18 cents and handed to the Stern–Brocot tree: the first node inside a window is the fraction with the smallest numerator and denominator there. Equal temperament is up to 17.5 cents away from the ratios above, which is what sets the width.

`rotation.ts` measures ρ back from the dynamics (the cyclic order of the critical cycle around α). It does not reuse (1), so the check is a real one.

### Following it through the track

A few seconds of music do not hold enough notes for ±18 cents. Window by window, real songs jump between ratios like 24 : 23 and 17 : 11. So over time (`audio/progression.ts`) every two seconds vote for one of eleven intervals, one per semitone, and Viterbi's algorithm finds the sequence k_t with

    max  Σ_t log(share_t(k_t) + 0.03) − 2 · #{t : k_t ≠ k_{t−1}} .

Each class has its bulb of the Mandelbrot set, the one attached to the main cardioid at e^{2πi·p/q}. In the bulb every c has one attracting cycle of period q, and its multiplier λ is a conformal coordinate: the bulb is the disc |λ| < 1 (Douady and Hubbard). So c is given by λ instead of by an angle and a radius,

    f_c^q(z) = z ,     (f_c^q)'(z) = λ ,

and the music moves λ. However hard it pushes, |λ| ≤ 0.92 keeps c in the bulb, and with it the q arms and a connected J (`dynamics/component.ts`).

These equations degenerate at the root λ = 1, where the cycle shrinks onto α like (1 − λ)^{1/q}, and Newton's method slips onto α itself. But c(λ) is analytic on the closed disc, so it is solved on the circle |λ| = 0.8 only and continued as its Taylor series. The coefficients are below 10⁻¹⁶ from the 24th on. Summed at λ = 1 the series gives the known root to 2·10⁻¹⁴, which was not put in.

**Between two bulbs** (`dynamics/tour.ts`) c goes back to the root, along the inside of the cardioid, and in through the next root. Any path between them has to cross at least these two bifurcations: at the first the a arms open at α, at the second the new ones close. This one crosses no others, checked on all 110 ordered pairs with the music at full swing. The straight line does in 84 of them.

dim J = D is solved along the real axis of each bulb, where the dimension grows from the root outwards. Small bulbs do not reach low dimensions (1/16 starts at about 1.56). There the nearest rest point is used and `clamped` is set. On the way along the cardioid J is a quasicircle with a dimension near 1.2.

## 2. The set has the dimension of the sound

Higuchi's method gives the loudness curve a fractal dimension D ∈ [1, 2]. We look for c on the ray arg w = 2πρ with

    dim_H J(c) = D .                                                                       (3)

**Forward problem.** For expanding f, Bowen's formula says dim_H J is the zero of the pressure P(−s log|f′|), and

    P(s) = lim (1/n) log Σ_{fⁿ(y) = x} |(fⁿ)′(y)|^{−s} .                                   (4)

Truncating (4) at a fixed n is the textbook route, and it fails exactly where the pictures are good. Near ∂M some branches have contracted by 2²⁰ while others, trapped near α, have barely moved; successive estimates oscillate with the period of the nearest cycle. For the rabbit, n = 8, 12, 16, 18 gave 1.193, 1.491, 1.377, 1.449.

`dimension.ts` cuts the preimage tree by scale:

    𝓛(T) = { y : |(fⁿ)′(y)| > T for the first time along its branch } ,
    F_T(s) = Σ_{y ∈ 𝓛(T)} |(fⁿ)′(y)|^{−s} .                                               (5)

𝓛(T) covers J by pieces of size comparable to 1/T. By bounded distortion F_T(s) is bounded above and below uniformly in T if and only if s = dim J. One walk of the tree collects 𝓛(T) for every octave of T, and the estimate is the s for which the regression of log F_T(s) on log T has slope zero. Each term keeps its own overshoot past T, which matters: for c = 0 all derivatives are powers of two, and a plain count N(T) would jump instead of scaling. This is robust and takes a millisecond, but it can be off by a few hundredths and does not say by how much. With T from 2⁷ to 2¹⁵ the rabbit comes out at 1.3923 (published: 1.3934).

**With bounds.** `pressure.ts` solves for the eigenfunction of the transfer operator

    (L_s φ)(x) = Σ_{y² + c = x} |2y|^{−s} φ(y) ,      L_s φ = λ(s) φ ,      λ(dim J) = 1 .

φ is kept as value and gradient of log φ on a net of points of J, and interpolated to second order. It is steep where preimages nearly coincide, around the critical orbit, so the spacing of the net is a fixed share κ of the distance to that orbit.

For the bounds φ need not be the eigenfunction. If any positive function, bounded above and below, has L_s^m φ ≤ φ on J, iterating shows that the norms of L_s^n stay bounded, so the pressure is ≤ 0 and dim J ≤ s. With ≥ it is ≥. So the solver takes an s a little above the solution, solves for φ there, and checks L_s⁴φ ≤ φ at points of J that are not on the net; if one fails it goes further out. The same below. That is a finite sample in float64, not interval arithmetic: a numerical enclosure, not a proof.

| | κ | dim J | Bounds | Points |
|---|---|---|---|---|
| Rabbit | 0.2 | 1.39312 | ± 0.017 | 424 |
| | 0.1 | 1.39337 | ± 0.006 | 1066 |
| | 0.05 | 1.39344 | ± 0.002 | 2749 |
| Basilica, c = −1 | 0.02 | 1.268353 | ± 0.0002 | 3874 |

For the basilica Pollicott (2025) proves 1.268352 ≤ dim J ≤ 1.268353. For real c < −2 there is an unrelated method that converges faster than exponentially, the determinant of L_s from the periodic points of f (Jenkinson and Pollicott 2002). At c = −5 it gives 0.484798294438, and the net agrees to 10⁻⁷.

Next to parabolic parameters f barely expands, the iteration needs thousands of steps, and the solver returns NaN when its budget runs out. `lockDimension` then falls back on the cover and marks the solution `approximate`.

**Inverse problem.** Along a ray at p/q, the dimension rises from 1 inside the cardioid, climbs through the limb attached at p/q, peaks near ∂M and then falls to 0 as J disperses. A target below the peak is therefore usually met twice, once by a connected set and once by a Cantor set. `lockDimension` scans r = |w| over (1, 1.9] with the cheap cover to see where the target is crossed, and then runs a secant search on the precise measurement; the app prefers a connected solution. If no set on the ray has dimension D, the closest one is returned with `clamped: true`. The `dim` it reports is always a measurement, never the target repeated.

The solution is tested with an unrelated method: a box count of J, with boxes accepted by the distance estimate |z| log|z| / |(fⁿ)′|. For targets 1.40, 1.55 and 1.60 it reads 1.405, 1.551 and 1.600.

## 3. A track is a point

f has two inverse branches, g₀(z) = +√(z − c) and g₁ = −g₀ with the principal root. Every bit string picks a point

    z(b) = g_{b₀} ∘ g_{b₁} ∘ … ∘ g_{b_{N−1}}(β) ,      b_k = [ f^k(z) lies in the left half-plane ] .    (6)

The second half of (6) reads the bits back. The track supplies one bit per eighth note: is this slot brighter than the last? (A Parsons code of the spectral centroid, so it needs no melody.)

Going forward multiplies an error by |(f^k)′(z)|, so reading N symbols needs log₂|(f^N)′(z)| bits, about one per symbol here. A 1000-symbol track needs 1095 bits. In float64 the decoder makes its first mistake after about 53 symbols, and the test suite checks that it does. All arithmetic is fixed point on `BigInt`.

Zooming in on z(b) with magnification |(f^k)′(z)| shows a conformal copy of J around f^k(z) (Koebe distortion), so the dive reads the track one symbol at a time. It also means that a deep zoom contains nothing that is absent at the surface: only the *path* is particular to the track.

The partition into half-planes is not Markov. Coding and decoding are exact regardless, but two tracks with the same opening are not guaranteed to be neighbours if the branch cut separates them.

## 4. A loop is an endless zoom

Repeat one bar's accents, w = b₀…b₇, forever. Then z = z(w^∞) satisfies f^p(z) = z: a repelling cycle with multiplier Λ = (f^p)′(z), |Λ| > 1. By Koenigs' theorem there is a chart φ near z with φ ∘ f^p = Λφ and φ′(z) = 1. J is invariant under f, so in that chart it is invariant under multiplication by Λ:

    J − z   ≈   Λ · (J − z)      at small scales, with error O(scale).                     (7)

A camera that zooms by |Λ| and turns back by arg Λ in one bar ends on the frame it began with. Played in a cycle, it never arrives and never runs out of precision. The app does this at scale 1e-10, where the error in (7) is far below a pixel. (The colours use distance only, because iteration counts shift by p each time round.)

The pull-back of a word sometimes crosses the branch cut and closes only after m > 1 readings. The point then has period m·|w| and the zoom repeats every m bars; `10101010` does this at many parameters.

## 5. Deep zoom at a fixed c

A pixel is z = Z + δ, with Z the arbitrary-precision orbit of the centre rounded to float64:

    δ ← 2Zδ + δ² .                                                                         (8)

This is perturbation theory as used for the Mandelbrot set. Two things change when c is the same for every pixel.

**Blocks are linear.** The Mandelbrot recurrence has a third term δc, so a block of steps is bivariate, δ ← Aδ + Bδc. Here B vanishes. A block is one complex number A = Π 2Z_k with one radius, inside which dropping δ² costs less than 2⁻⁴⁶ relative:

    A₁₂ = A₂A₁ ,      R₁₂ = min( R₁ , R₂ / |A₁| ) .                                        (9)

The same A advances the derivative needed for the distance estimate.

**Rebasing needs a second orbit.** When |Z + δ| < |δ| the two terms of (8) nearly cancel and δ loses its digits. For the Mandelbrot set the remedy (Zhuoran, 2021) is to restart the pixel at index 0 of the same reference, which works because that reference begins at the critical point 0. A Julia reference begins at the view centre. So a second reference is kept, the critical orbit 0, c, c² + c, …, and the pixel continues on it with δ = z.

Measured on an Apple M4 Pro, one thread, c = c(1.02·e^{2πi/3}), a view with interior:

| Zoom | Reference orbit | Per pixel | Without blocks | Exact arithmetic | Speed-up over exact |
|---|---|---|---|---|---|
| 1e12 | 3 ms | 3.5 µs | 3.9 µs | 350 µs | 100× |
| 1e100 | 6 ms | 4.7 µs | 18 µs | 2.5 ms | 540× |
| 1e259 | 59 ms | 3.8 µs | 32 µs | 11.0 ms | 2890× |

**The whole dive as one product.** For the views that sit on a point of J (sections 3 and 4) more is possible. If every pixel's offset satisfies |δ| < ε|2Z_k| up to step k₀, then for the whole picture

    δ_{k₀} = A δ₀ ,      A = Π_{k<k₀} 2Z_k .                                               (10)

|A| is about ε/|δ₀|, so the depth cancels: at 1e217× the pixel spacing of 1e-220 times |A| is an ordinary number near 1e-8. The product is formed on the CPU in logarithms. The GPU starts at step k₀ with offsets of about 1e-6, well inside float32, and runs a few hundred steps with the orbit in a float texture. The cost no longer depends on the depth. A prefix minimum of log₂(ε|2Z_k|/|A_k|) makes finding k₀ a binary search, so it can follow the camera every frame.

| View | Zoom | Steps in the product | Pixels that differ from the CPU engine | Control: one octave deeper |
|---|---|---|---|---|
| address | 1 | 0 | 0.01 % | 16 % |
| address | 1e25 | 59 | 0.02 % | 33 % |
| address | 1e105 | 340 | 0.03 % | 29 % |
| address | 1e217 | 707 | 0.05 % | 41 % |
| loop | 1e12 | 17 | 0.03 % | 24 % |

(540 × 405 pixels, float32 against the float64 engine; a pixel differs when a channel is off by more than 12 of 255.)

On short orbits the CPU blocks cost more than they save, so they are switched off below 128 steps. The CPU engine's limit is float64's exponent: pixels below 1e-285 are not supported.

## 6. A view that follows c

Sections 3 and 4 zoom into points that were constructed. A free view at depth has two problems: its centre needs thousands of digits, and the moment c moves by 0.001 the detail is 10³⁰⁰ screens away. Both go away if the view is stored as an *address* instead of a coordinate.

Let Z₀ be the centre, Z_k = f^k(Z₀) and A_K = Π_{k<K} 2Z_k. Near Z₀ the map f^K is almost linear, so what is on screen is a conformal copy of the neighbourhood of the ordinary point Z_K. The state is the orbit Z₀ … Z_K and

    σ = s · A_K ,                                                                          (11)

the size and angle of the view (half-extent s) as seen at step K. K is chosen so that |σ| lies between 2⁻⁷ and 2⁻⁴. Every number is O(1); s only exists as a logarithm.

**No big numbers.** Forward iteration doubles errors, the pull-back

    Z_k = ±√(Z_{k+1} − c)                                                                  (12)

halves them. Computed from its far end, every Z_k is correct to the last bit of float64, for any K. A pan by u view units enters as δ₀ = s·u, is carried up to step K by (8) and (10), and shifts Z_K by an ordinary amount. `BigInt` is used for one thing: printing the coordinate.

**Following c.** Choose each root in (12) as the one nearer to the previous Z_k. As c moves, Z₀(c) keeps its address; this is the holomorphic motion of J (Mañé, Sad and Sullivan 1983), which exists as long as c stays in one hyperbolic component, or in the escape locus. The far end of the orbit is a point 64 symbols past K, or β(c) when the view rides on J, and is what the rest hangs on.

**What to hold fixed.** Not s. |A_K| is a product of K factors that each change a little, so at constant s a picture at K = 1000 would swell or shrink by many octaves while c breathes. Holding σ fixes the picture in the frame it is a copy of. The zoom number moves instead, and so does the angle against the axes, which eases back to upright near the surface.

Measured at 10³⁰², c moving by 0.038 (c = c(e^{2πi/5}·1.17)): the centre moved by 0.09, about 10³⁰¹ screens; the zoom by 19 octaves; the angle by 4.2 turns. 80 % of a 21 × 21 grid kept its distance to J within an octave. At the old coordinate, 0 % did. Following costs 0.2 ms a frame there, and 8.5 ms at 10¹⁰⁰⁰¹ (33 225 symbols).

| Zoom | K | Steps in the product | GPU pixels that differ from the CPU | Control: 5 % of a view aside |
|---|---|---|---|---|
| 10¹³ | 32 | 20 | 0.02 % | 18 % |
| 10¹²² | 395 | 383 | 0.03 % | 16 % |
| 10⁴⁵² | 1507 | 1494 | 0.03 % | 17 % |
| 10¹²⁰⁵ | 4033 | 4021 | 0.07 % | 26 % |

(540 × 405 pixels, float32 against float64. The float64 side is checked against exact arithmetic at 10³⁶² in [VALIDATION.md](VALIDATION.md).)

Two limits. If c crosses the boundary of the Mandelbrot set, earlier symbols can swap: the picture carries on, but going back to the first c may end on another point with the same recent symbols. And if the centre is a preimage of the critical point 0 to more than ten bits, K cannot pass it and the zoom stops there; any pan gets around it.

## 7. Time folded into area

Edge k of the Heighway dragon turns by the k-th term of the paper-folding sequence. No edge is walked twice, so giving each edge the lattice cell at its midpoint is a bijection between 2ⁿ time slices and 2ⁿ unit cells. Three consequences:

- Neighbours in time are neighbours in the plane.
- A dyadic span of time is a dragon again. Halving the track gives two copies at 1/√2 scale, so sections that repeat at dyadic positions print congruent patches.
- Cell mass equals slice mass. Every dyadic partition sum Σμ^q is the same in both domains, and with it τ(q) and the singularity spectrum f(α).

## 8. Scaling of the loudness

`audio/multifractal.ts` is MF-DFA with linear detrending. It reproduces h(q) of the binomial cascade and h = ½ for white noise within the tolerances in [VALIDATION.md](VALIDATION.md). On three real tracks the fits were *not* clean power laws (R² between 0.970 and 0.975), because a steady beat singles out one time scale. So nothing is solved from it, and `analyze` prints the fit next to the exponent.

## References

- R. Bowen, *Hausdorff dimension of quasi-circles*, Publ. Math. IHÉS 50 (1979).
- D. Ruelle, *Repellers for real analytic maps*, Ergodic Theory Dynam. Systems 2 (1982). The expansion 1 + |c|²/(4 ln 2).
- O. Jenkinson, M. Pollicott, *Calculating Hausdorff dimension of Julia sets and Kleinian limit sets*, Amer. J. Math. 124 (2002). The determinant.
- M. Pollicott, [*The dimension of the Basilica Julia set*](https://warwick.ac.uk/fac/sci/maths/people/staff/mark_pollicott/p3/basilica-revisited-21september.pdf), note, September 2025. Theorem 1.3: the bounds for c = −1.
- C. McMullen, *Hausdorff dimension and conformal dynamics III: Computation of dimension*, Amer. J. Math. 120 (1998). The reference values.
- J. Milnor, *Dynamics in One Complex Variable*. Multipliers, Koenigs linearisation, parabolic points.
- A. Douady, J. H. Hubbard, *Étude dynamique des polynômes complexes*, Publ. Math. d’Orsay (1984–85). The multiplier map.
- R. Mañé, P. Sad, D. Sullivan, *On the dynamics of rational maps*, Ann. Sci. ÉNS 16 (1983). Holomorphic motion.
- T. Higuchi, *Approach to an irregular time series on the basis of the fractal theory*, Physica D 31 (1988).
- J. W. Kantelhardt et al., *Multifractal detrended fluctuation analysis of nonstationary time series*, Physica A 316 (2002).
- Zhuoran, rebasing for perturbation, fractalforums.org (2021).
- J. C. Hart, D. J. Sandin, L. H. Kauffman, *Ray tracing deterministic 3-D fractals*, SIGGRAPH 1989. The quaternion renderer.
- S. Draves, E. Reckase, *The fractal flame algorithm* (2003).
