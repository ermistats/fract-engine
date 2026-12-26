//! Just enough JSON to hand a solution to JavaScript. Numbers that are not finite become null.
use std::fmt::Write;

pub fn number(x: f64) -> String {
    if x.is_finite() { format!("{x}") } else { "null".into() }
}
pub fn numbers<'a>(v: impl IntoIterator<Item = &'a f64>) -> String {
    list(v.into_iter().map(|x| number(*x)))
}
pub fn list(v: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", v.into_iter().collect::<Vec<_>>().join(","))
}
pub fn text(s: &str) -> String {
    format!("\"{s}\"")
}
/// {"key":value,…} from values that are JSON already.
pub fn object(fields: &[(&str, String)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in fields.iter().enumerate() {
        let _ = write!(out, "{}\"{k}\":{v}", if i > 0 { "," } else { "" });
    }
    out + "}"
}
pub fn optional<T>(v: Option<T>, f: impl FnOnce(T) -> String) -> String {
    v.map_or("null".into(), f)
}
