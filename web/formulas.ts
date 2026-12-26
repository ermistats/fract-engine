/** The equations, as MathML. */
import type { FractalType } from '../src/core/types.ts';

const i = (s: string) => `<mi>${s}</mi>`, n = (s: string | number) => `<mn>${s}</mn>`, o = (s: string) => `<mo>${s}</mo>`;
/** Leading and trailing spaces are kept (MathML trims plain ones). */
const t = (s: string) => `<mtext>${s.replace(/^ | $/g, '\u00a0')}</mtext>`;
const row = (...x: string[]) => `<mrow>${x.join('')}</mrow>`;
const sub = (a: string, b: string) => `<msub>${a}${b}</msub>`, sup = (a: string, b: string) => `<msup>${a}${b}</msup>`;
const subsup = (a: string, b: string, c: string) => `<msubsup>${a}${b}${c}</msubsup>`;
const frac = (a: string, b: string) => `<mfrac>${a}${b}</mfrac>`;
const under = (a: string, b: string) => `<munder>${a}${b}</munder>`;
const abs = (...x: string[]) => row(o('|'), ...x, o('|'));
const par = (...x: string[]) => row(o('('), ...x, o(')'));
const math = (...x: string[]) => `<math display="inline">${x.join('')}</math>`;
const zn = sub(i('z'), i('n')), zn1 = sub(i('z'), row(i('n'), o('+'), n(1)));
const eip = sup(i('e'), row(n(2), i('π'), i('i'), i('ρ')));

/** What a view past plain coordinates is made of. */
export const DEEP_VIEW = [
  math(sub(i('Z'), i('k')), o('='), o('±'), `<msqrt>${row(sub(i('Z'), row(i('k'), o('+'), n(1))), o('−'), i('c'))}</msqrt>`, o(','), i('σ'), o('='), i('s'), under(o('∏'), row(i('k'), o('&lt;'), i('K'))), n(2), sub(i('Z'), i('k'))),
];

/** How c is placed when it follows the harmony. */
export const BULB = [
  math(subsup(i('f'), i('c'), i('q')), par(i('z')), o('='), i('z'), o(','), sup(par(subsup(i('f'), i('c'), i('q'))), o('′')), par(i('z')), o('='), i('λ'), o(','), abs(i('λ')), o('&lt;'), n(1)),
];

export const EQUATIONS: Record<FractalType, { eq: string[]; why: string }> = {
  julia: {
    eq: [
      math(zn1, o('='), sup(zn, n(2)), o('+'), i('c')),
      math(i('c'), o('='), frac(i('w'), n(2)), o('−'), frac(sup(i('w'), n(2)), n(4)), o(','), i('w'), o('='), i('r'), eip, o('='), sup(i('f'), o('′')), par(i('α'))),
      math(sub(i('dim'), i('H')), i('J'), par(i('c')), o('='), sub(i('D'), t('track'))),
    ],
    why: 'The angle ρ comes from the interval, the distance from the cardioid from the dimension. Brightness and loudness then move c around that solution.',
  },
  loop: {
    eq: [
      math(sup(i('f'), i('p')), par(sup(i('z'), o('*'))), o('='), sup(i('z'), o('*')), o(','), i('Λ'), o('='), sup(par(sup(i('f'), i('p'))), o('′')), par(sup(i('z'), o('*')))),
      math(i('J'), o('−'), sup(i('z'), o('*')), o('≈'), i('Λ'), par(i('J'), o('−'), sup(i('z'), o('*')))),
    ],
    why: 'The bar, repeated, spells a repelling cycle. Around it the set is unchanged by multiplication with Λ, so zooming by |Λ| per loop returns to the same picture.',
  },
  address: {
    eq: [
      math(sup(i('z'), o('*')), o('='), sub(i('g'), sub(i('b'), n(0))), o('∘'), sub(i('g'), sub(i('b'), n(1))), o('∘'), o('⋯'), par(i('β')), o(','), sub(i('g'), i('b')), par(i('z')), o('='), o('±'), `<msqrt>${row(i('z'), o('−'), i('c'))}</msqrt>`),
      math(sub(i('δ'), i('k')), o('='), par(under(o('∏'), row(i('j'), o('&lt;'), i('k'))), n(2), sub(i('Z'), i('j'))), sub(i('δ'), n(0))),
    ],
    why: 'Each eighth note is one bit b, brighter or darker than the last. The second line is what makes the depth free: all linear steps are one multiplication.',
  },
  dragon: {
    eq: [
math(i('k'), o('='), sup(n(2), i('v')), i('m'), o(','), i('m'), t(' odd'), o(':'), sub(i('t'), i('k')), o('='), sup(par(o('−'), n(1)), frac(row(i('m'), o('−'), n(1)), n(2)))),
      math(under(o('∑'), t('time')), sup(i('μ'), i('q')), o('='), under(o('∑'), t('plane')), sup(i('μ'), i('q')), t(' for every '), i('q')),
    ],
    why: 'Fold a strip of paper in half again and again, then open every crease to a right angle. Crease k turns by t; slice k of the track gets one cell of the plane, and no cell is used twice.',
  },
  qjulia: {
    eq: [
      math(sub(i('q'), row(i('n'), o('+'), n(1))), o('='), subsup(i('q'), i('n'), n(2)), o('+'), i('c'), o(','), i('q'), o('∈'), i('ℍ')),
      math(i('d'), o('≥'), frac(row(abs(i('q')), i('ln'), abs(i('q'))), row(n(2), abs(sup(i('q'), o('′'))))) ),
    ],
    why: 'The same map on quaternions, cut by a three-dimensional slice and walked along each ray by the distance estimate d.',
  },
  newton: {
    eq: [math(i('z'), o('←'), i('z'), o('−'), i('a'), frac(row(i('p'), par(i('z'))), row(sup(i('p'), o('′')), par(i('z')))), o('+'), i('κ'), o(','), i('p'), o('='), under(o('∏'), i('k')), par(i('z'), o('−'), sub(i('r'), i('k'))))],
    why: 'One root per section of the track, as far out as that section is loud. A pixel takes the colour of the root it falls into.',
  },
  lyapunov: {
    eq: [
      math(sub(i('x'), row(i('n'), o('+'), n(1))), o('='), sub(i('r'), i('n')), sub(i('x'), i('n')), par(n(1), o('−'), sub(i('x'), i('n')))),
      math(i('λ'), o('='), under(i('lim'), i('N')), frac(n(1), i('N')), under(o('∑'), i('n')), i('ln'), abs(sub(i('r'), i('n')), par(n(1), o('−'), n(2), sub(i('x'), i('n'))))),
    ],
    why: 'The accents of the bar decide how rₙ alternates between the two axes. Colour is order (λ < 0), dark is chaos.',
  },
  flame: {
    eq: [math(i('x'), o('←'), under(o('∑'), i('j')), sub(i('v'), row(i('m'), i('j'))), sub(i('V'), i('j')), par(sub(i('A'), i('m')), i('x')), o(','), i('m'), o('∼'), i('P'))],
    why: 'A chaos game: jump through a randomly chosen map m again and again, and expose every landing on a logarithmic density.',
  },
  tree: {
    eq: [math(sub(i('ℓ'), row(i('d'), o('+'), n(1))), o('='), i('s'), sub(i('ℓ'), i('d')), o(','), sub(i('θ'), row(i('d'), o('+'), n(1))), o('='), sub(i('θ'), i('d')), o('±'), i('φ'), par(t('brightness')))],
    why: 'Every branch splits in two. The dimension of the loudness curve sets how many times.',
  },
  walk: {
    eq: [math(sub(i('x'), row(i('n'), o('+'), n(1))), o('='), sub(i('x'), i('n')), o('+'), sub(i('a'), i('n')), sup(i('e'), row(i('i'), sub(i('θ'), i('n')))), o(','), sub(i('θ'), i('n')), o('∝'), sub(i('z'), t('bright')))],
    why: 'One step per frame of music: loudness is the length, brightness the heading.',
  },
};
