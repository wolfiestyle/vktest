fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(profile_gpu_markers)");

    // Cargo reports the debug info setting for both built-in and custom profiles.
    if std::env::var("DEBUG").as_deref() == Ok("true") {
        println!("cargo:rustc-cfg=profile_gpu_markers");
    }
}
