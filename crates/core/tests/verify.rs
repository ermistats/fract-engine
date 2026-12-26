//! The self-checks as tests, one per group.
use fract_core::verify::GROUPS;

fn run(name: &str) {
    let checks = GROUPS.iter().find(|g| g.0 == name).expect("a group of that name").1();
    let failed: Vec<String> = checks.iter().filter(|c| !c.pass).map(|c| format!("{}: want {}, got {}", c.claim, c.expected, c.got)).collect();
    assert!(!checks.is_empty() && failed.is_empty(), "{}", failed.join("\n"));
}
macro_rules! groups { ($($test:ident $name:literal),*) => {
    $(#[test] fn $test() { run($name) })*
    #[test] fn none_left_out() { assert_eq!(GROUPS.map(|g| g.0), [$($name),*]); }
} }
groups!(
    dimension "dimension", bounds "bounds", lock "lock", rotation "rotation", harmony "harmony", itinerary "itinerary", deep "deep",
    bulbs "bulbs", view "view", looped "loop", multifractal "multifractal", dragon "dragon", raster "raster"
);
