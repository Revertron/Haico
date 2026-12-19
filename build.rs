//! Embeds the app icon. GPUI loads the window's icon from resource 1, which is where
//! winresource puts it.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=res/icon.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let mut res = winresource::WindowsResource::new();
    res.set_icon("res/icon.ico");
    if let Err(e) = res.compile() {
        println!("cargo:warning=embedding the icon failed: {e}");
    }
}
