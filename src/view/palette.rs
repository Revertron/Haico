//! Haico's colors, and the gpui-kit themes built from them (theme.json) for the widgets the
//! view borrows from gpui-kit.

use gpui_kit::component::{Theme, ThemeMode, ThemeRegistry};
use gpui_kit::{App, Hsla, Window, WindowAppearance, rgb, rgba};

#[derive(Clone, Copy)]
pub struct Palette {
    /// Behind everything: the sidebar's ground.
    pub app: Hsla,
    /// The main panel.
    pub bg: Hsla,
    /// Raised surfaces: the composer, menus, dialogs.
    pub panel: Hsla,
    pub text: Hsla,
    pub text_2: Hsla,
    pub muted: Hsla,
    pub faint: Hsla,
    pub border: Hsla,
    pub border_strong: Hsla,
    pub hover: Hsla,
    pub active: Hsla,
    pub soft: Hsla,
    pub bubble: Hsla,
    pub accent: Hsla,
    pub accent_hover: Hsla,
    pub accent_text: Hsla,
    pub accent_soft: Hsla,
    pub danger: Hsla,
    pub plus: Hsla,
    pub warn: Hsla,
    pub shadow: Hsla,
    /// The line under the chat's title at its strongest, darker than the panel in both themes.
    pub header_line: Hsla,
}

fn light() -> Palette {
    Palette {
        app: rgb(0xf3f4f3).into(),
        bg: rgb(0xffffff).into(),
        panel: rgb(0xffffff).into(),
        text: rgb(0x1c1e1d).into(),
        text_2: rgb(0x4a4f4c).into(),
        muted: rgb(0x8b908d).into(),
        faint: rgb(0xb9bdbb).into(),
        border: rgb(0xe4e6e5).into(),
        border_strong: rgb(0xd6d9d7).into(),
        hover: rgb(0xebedec).into(),
        active: rgb(0xe3e6e4).into(),
        soft: rgb(0xf4f5f4).into(),
        bubble: rgb(0xf1f3f2).into(),
        accent: rgb(0x1f6f43).into(),
        accent_hover: rgb(0x258250).into(),
        accent_text: rgb(0x1f6f43).into(),
        accent_soft: rgb(0xe5f1ea).into(),
        danger: rgb(0xc4372f).into(),
        plus: rgb(0x2e9d5b).into(),
        warn: rgb(0xd69a1e).into(),
        shadow: rgba(0x141e1914).into(),
        header_line: rgb(0xd6d9d7).into(),
    }
}

fn dark() -> Palette {
    Palette {
        app: rgb(0x1f2221).into(),
        bg: rgb(0x272b29).into(),
        panel: rgb(0x2f3331).into(),
        text: rgb(0xe6e9e7).into(),
        text_2: rgb(0xbcc2bf).into(),
        muted: rgb(0x979e9a).into(),
        faint: rgb(0x707773).into(),
        border: rgb(0x393e3b).into(),
        border_strong: rgb(0x4a504d).into(),
        hover: rgb(0x353a38).into(),
        active: rgb(0x3f4542).into(),
        soft: rgb(0x2c302e).into(),
        bubble: rgb(0x373c39).into(),
        accent: rgb(0x2f8a57).into(),
        accent_hover: rgb(0x38a066).into(),
        accent_text: rgb(0x5cc68a).into(),
        accent_soft: rgb(0x264735).into(),
        danger: rgb(0xef6b62).into(),
        plus: rgb(0x5cc68a).into(),
        warn: rgb(0xd69a1e).into(),
        shadow: rgba(0x00000040).into(),
        header_line: rgb(0x181b1a).into(),
    }
}

pub fn palette(cx: &App) -> Palette {
    if Theme::global(cx).is_dark() { dark() } else { light() }
}

/// Registers Haico's light and dark themes as the ones gpui-kit switches between.
pub fn install(cx: &mut App) {
    let registry = ThemeRegistry::global_mut(cx);
    registry.load_themes_from_str(include_str!("theme.json")).expect("theme.json is valid");
    let light = registry.themes().get("Haico Light").cloned().expect("Haico Light");
    let dark = registry.themes().get("Haico Dark").cloned().expect("Haico Dark");
    let theme = Theme::global_mut(cx);
    theme.light_theme = light;
    theme.dark_theme = dark;
}

/// Applies the theme setting: "light", "dark", or "system" to follow Windows.
pub fn apply(setting: &str, window: &mut Window, cx: &mut App) {
    let mode = match setting {
        "light" => ThemeMode::Light,
        "dark" => ThemeMode::Dark,
        _ => match window.appearance() {
            WindowAppearance::Dark | WindowAppearance::VibrantDark => ThemeMode::Dark,
            _ => ThemeMode::Light,
        },
    };
    Theme::change(mode, Some(window), cx);
    title_bar(window, cx);
}

/// Makes the window's title bar dark or light with the theme. GPUI only has it follow Windows,
/// so a light Haico on a dark Windows had a black title bar.
#[cfg(windows)]
pub fn title_bar(window: &Window, cx: &App) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};

    let Ok(handle) = HasWindowHandle::window_handle(window) else { return };
    let RawWindowHandle::Win32(handle) = handle.as_raw() else { return };
    let dark = i32::from(Theme::global(cx).is_dark());
    // Windows builds without the attribute refuse it, and keep the title bar they had.
    unsafe {
        DwmSetWindowAttribute(
            handle.hwnd.get() as _,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            (&raw const dark).cast(),
            size_of::<i32>() as u32,
        );
    }
}

#[cfg(not(windows))]
pub fn title_bar(_: &Window, _: &App) {}
