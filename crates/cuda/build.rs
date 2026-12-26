//! Finds the compiled kernel; with `kernel-on-cpu`, compiles its source as plain C++ too.
fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rustc-check-cfg=cfg(has_ptx)");
    if std::path::Path::new("kernels/julia.ptx").exists() {
        println!("cargo:rustc-cfg=has_ptx");
    }
    if std::env::var_os("CARGO_FEATURE_KERNEL_ON_CPU").is_some() {
        // a .cu file means nothing to a C++ compiler
        let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets it")).join("julia.cpp");
        std::fs::copy("kernels/julia.cu", &out).expect("the kernel is there");
        cc::Build::new().cpp(true).opt_level(2).file(out).compile("julia_on_cpu");
    }
}
