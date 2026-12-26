//! What `analyze` prints.
use fract_core::audio::progression::INTERVAL_CLASSES;
use fract_core::complex::abs;
use fract_core::fixed::to_decimal;
use fract_core::isomorph::Isomorph;

fn text(word: &[u8]) -> String {
    word.iter().map(u8::to_string).collect()
}
fn sign(x: f64) -> char {
    if x < 0.0 { '−' } else { '+' }
}

pub fn report(iso: &Isomorph, name: &str) -> String {
    let (s, l, e) = (&iso.analysis.stats, &iso.lock, &iso.enclosure);
    let interval = iso.harmony.interval.as_ref();
    let deepest = iso.depth[iso.depth.len() - 1];
    let mut rows: Vec<(&str, String)> = vec![
        ("track", format!("{name}, {:.1} s", s.duration)),
        ("tempo, energy", format!("{} BPM, {:.0} %", s.bpm, s.energy * 100.0)),
        ("centroid", format!("{:.0} Hz", s.brightness)),
        ("", String::new()),
        ("interval", interval.map_or("none heard".into(), |i| format!("{:.0} cents ≈ {}/{} ({:+.1}), {:.0} % of the harmony", i.cents, i.ratio.p, i.ratio.q, i.error, i.strength * 100.0))),
        ("  → rotation", format!("α turns by {}/{}{}: {} arms", iso.rotation.p, iso.rotation.q, interval.map_or(" (from brightness)".into(), |i| format!(" (Stern–Brocot {})", i.ratio.path)), iso.rotation.q)),
    ];
    if iso.harmony.progression.len() > 1 {
        let parts: Vec<String> = iso.harmony.progression.iter().map(|g| format!("{}:{} {:.0}s", INTERVAL_CLASSES[g.class].a, INTERVAL_CLASSES[g.class].b, g.end - g.start)).collect();
        rows.push(("over time", parts.join(", ")));
    }
    let bounds = if (e.lo + e.hi).is_finite() { format!(" in [{:.4}, {:.4}]", e.lo, e.hi) } else { String::new() };
    let notes = [(l.clamped, " (closest this ray allows)"), (l.approximate, " (approximate)")].iter().filter(|n| n.0).map(|n| n.1).collect::<String>();
    rows.extend([
        ("loudness curve", format!("fractal dimension {:.4}", iso.target)),
        ("  → Julia set", format!("dim_H = {:.4}{bounds} at |f′(α)| = {:.4}, {}{notes}", l.dim, l.r, if l.connected { "connected" } else { "Cantor dust" })),
        ("  → c", format!("{:.12} {} {:.12}i", l.c[0], sign(l.c[1]), l.c[1].abs())),
        ("bar", format!("{} (contrast {:.2})", text(&iso.word), iso.bar.contrast)),
        ("  → cycle", iso.cycle.as_ref().map_or("no short cycle spells it".into(), |p| format!("period {} at {:.6} {} {:.6}i, |Λ| = {:.2}", p.period, p.z[0], sign(p.z[1]), p.z[1].abs(), abs(p.multiplier)))),
        ("contour", format!("{} symbols {}…", iso.contour.len(), text(&iso.contour[..iso.contour.len().min(32)]))),
        ("  → address", format!("{}…", to_decimal(&iso.address.re, iso.address.bits, 40))),
        ("", format!("{}…i", to_decimal(&iso.address.im, iso.address.bits, 40))),
        ("", format!("{} bits, read back by zooming to 1e{:.0}", iso.address.bits, deepest * 2f64.log10())),
        ("scaling", iso.multifractal.as_ref().map_or("track too short".into(), |m| {
            format!("h(2) = {:.3} above 1 s, log–log fit R² ≥ {:.3}{}", m.hurst, m.fit, if m.fit < 0.98 { ": not a clean power law" } else { "" })
        })),
    ]);
    let lines: Vec<String> = rows.iter().map(|(k, v)| if k.is_empty() && v.is_empty() { String::new() } else { format!("  {k:<16}{v}") }).collect();
    lines.join("\n")
}

/// The solution for other programs.
pub fn json(iso: &Isomorph, name: &str) -> String {
    let n = |x: f64| if x.is_finite() { x.to_string() } else { "null".into() };
    let (s, l, e, a) = (&iso.analysis.stats, &iso.lock, &iso.enclosure, &iso.address);
    let segments: Vec<String> = iso
        .harmony
        .progression
        .iter()
        .map(|g| format!(r#"{{"start":{},"end":{},"interval":"{}:{}","share":{}}}"#, n(g.start), n(g.end), INTERVAL_CLASSES[g.class].a, INTERVAL_CLASSES[g.class].b, n(g.share)))
        .collect();
    let name: String = name.chars().flat_map(|c| if c == '"' || c == '\\' { vec!['\\', c] } else if c.is_control() { vec![' '] } else { vec![c] }).collect();
    format!(
        concat!(
            "{{\n  \"track\": \"{}\",\n  \"duration\": {},\n  \"bpm\": {},\n  \"energy\": {},\n  \"rotation\": [{}, {}],\n  \"progression\": [{}],\n",
            "  \"target\": {},\n  \"c\": [{}, {}],\n  \"dim\": {},\n  \"bounds\": [{}, {}],\n  \"connected\": {},\n  \"clamped\": {},\n  \"approximate\": {},\n",
            "  \"bar\": \"{}\",\n  \"contour\": \"{}\",\n  \"address\": {{\"bits\": {}, \"re\": \"{}\", \"im\": \"{}\"}}\n}}"
        ),
        name, n(s.duration), n(s.bpm), n(s.energy), iso.rotation.p, iso.rotation.q, segments.join(", "), n(iso.target), n(l.c[0]), n(l.c[1]), n(l.dim), n(e.lo), n(e.hi),
        l.connected, l.clamped, l.approximate, text(&iso.word), text(&iso.contour), a.bits, to_decimal(&a.re, a.bits, 300), to_decimal(&a.im, a.bits, 300),
    )
}
