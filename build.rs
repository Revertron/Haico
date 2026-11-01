//! Copies ANGLE's libEGL.dll and libGLESv2.dll next to the executable.
//!
//! Servo renders through ANGLE on Windows (the `no-wgl` feature): mozangle builds the two DLLs
//! into its own OUT_DIR and links the exe against libEGL, but nothing puts them where the exe
//! looks for them. A build script runs after its package's dependencies are built, so
//! mozangle's output is already there.

use std::path::{Path, PathBuf};

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // OUT_DIR is <target>/<profile>/build/<pkg>-<hash>/out.
    let build_dir = out_dir.ancestors().nth(2).unwrap().to_path_buf();
    let profile_dir = build_dir.parent().unwrap().to_path_buf();

    let Some(angle_out) = newest_mozangle_out(&build_dir) else {
        println!("cargo:warning=mozangle output not found; ANGLE DLLs were not copied");
        return;
    };
    for dll in ["libEGL.dll", "libGLESv2.dll"] {
        let from = angle_out.join(dll);
        let to = profile_dir.join(dll);
        if let Err(e) = std::fs::copy(&from, &to) {
            println!("cargo:warning=copying {} failed: {}", from.display(), e);
        }
        println!("cargo:rerun-if-changed={}", from.display());
    }
    println!("cargo:rerun-if-changed=build.rs");
}

// Several mozangle build dirs can exist side by side (feature sets, old hashes); the one
// that built the DLLs most recently is the one this build linked against.
fn newest_mozangle_out(build_dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(build_dir)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("mozangle-"))
        .map(|e| e.path().join("out"))
        .filter(|out| out.join("libEGL.dll").is_file())
        .max_by_key(|out| out.join("libEGL.dll").metadata().and_then(|m| m.modified()).ok())
}
