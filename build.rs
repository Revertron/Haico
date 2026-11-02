//! Embeds the app icon and copies ANGLE's libEGL.dll and libGLESv2.dll next to the executable.
//!
//! Servo renders through ANGLE on Windows (the `no-wgl` feature): mozangle builds the two DLLs
//! into its own OUT_DIR and links the exe against libEGL, but nothing puts them where the exe
//! looks for them. Cargo doesn't order this script after mozangle's build script (mozangle has
//! no `links` key), so on a clean build the DLLs may not exist yet: we wait for them.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How long to wait for mozangle to produce the DLLs before giving up with a warning.
const WAIT_LIMIT: Duration = Duration::from_secs(5 * 60);
const POLL_EVERY: Duration = Duration::from_secs(1);
const DLLS: [&str; 2] = ["libEGL.dll", "libGLESv2.dll"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    embed_icon();
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // OUT_DIR is <target>/<profile>/build/<pkg>-<hash>/out.
    let build_dir = out_dir.ancestors().nth(2).unwrap().to_path_buf();
    let profile_dir = build_dir.parent().unwrap().to_path_buf();

    let Some(angle_out) = wait_for_angle(&build_dir) else {
        println!(
            "cargo:warning=ANGLE DLLs did not appear within {} s; copy libEGL.dll and libGLESv2.dll \
             from {}\\mozangle-*\\out next to the exe",
            WAIT_LIMIT.as_secs(),
            build_dir.display()
        );
        return;
    };
    for dll in DLLS {
        let from = angle_out.join(dll);
        let to = profile_dir.join(dll);
        if let Err(e) = std::fs::copy(&from, &to) {
            println!("cargo:warning=copying {} failed: {}", from.display(), e);
        }
        println!("cargo:rerun-if-changed={}", from.display());
    }
}

/// Embeds the app icon (shown by Explorer, the taskbar and shortcuts) into the exe.
fn embed_icon() {
    println!("cargo:rerun-if-changed=res/icon.ico");
    let mut res = winresource::WindowsResource::new();
    res.set_icon("res/icon.ico");
    if let Err(e) = res.compile() {
        println!("cargo:warning=embedding the icon failed: {e}");
    }
}

/// Polls the build dir until mozangle's DLLs are complete and returns the dir holding them.
fn wait_for_angle(build_dir: &Path) -> Option<PathBuf> {
    let deadline = Instant::now() + WAIT_LIMIT;
    let mut last: Option<(PathBuf, Vec<u64>)> = None;
    loop {
        if let Some(out) = ready_angle_out(build_dir) {
            // The linker may still be writing: accept once the sizes hold still for one poll.
            let sizes = dll_sizes(&out);
            if last.as_ref() == Some(&(out.clone(), sizes.clone())) {
                return Some(out);
            }
            last = Some((out, sizes));
        } else {
            last = None;
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(POLL_EVERY);
    }
}

/// The mozangle out dir to copy from, or None while mozangle hasn't run or is still building.
/// Several mozangle dirs can exist side by side (feature sets, old hashes): if any of them is
/// mid-build, that's the one this build links against; otherwise the newest one is.
fn ready_angle_out(build_dir: &Path) -> Option<PathBuf> {
    let outs: Vec<PathBuf> = std::fs::read_dir(build_dir)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("mozangle-"))
        .map(|e| e.path().join("out"))
        .filter(|out| out.is_dir())
        .collect();
    if outs.iter().any(|out| DLLS.iter().any(|dll| !out.join(dll).is_file())) {
        return None;
    }
    outs.into_iter()
        .max_by_key(|out| out.join(DLLS[0]).metadata().and_then(|m| m.modified()).ok())
}

fn dll_sizes(out: &Path) -> Vec<u64> {
    DLLS.iter()
        .map(|dll| out.join(dll).metadata().map(|m| m.len()).unwrap_or(0))
        .collect()
}
