//! The window: winit, one Servo WebView filling it, and the bridge to the page.
//!
//! The page is served from a made-up origin, `http://haico.app/`, by intercepting its loads;
//! the files are compiled into the exe. The page talks to Rust by `console.log` lines that
//! start with `IPC_PREFIX` (Servo's intercepted requests carry no body), and Rust answers by
//! evaluating `haico.recv(...)` in it.

use crate::controller::{Input, UiCmd};
use crate::keyutils::keyboard_event_from_winit;
use crate::store::Store;
use euclid::Scale;
use servo::{
    ConsoleLogLevel, Cursor, DevicePoint, EmbedderControl, EmbedderControlId, EventLoopWaker, ImeEvent,
    InputEvent, LoadStatus, MouseButton as ServoMouseButton, MouseButtonAction, MouseButtonEvent,
    MouseLeftViewportEvent, MouseMoveEvent, NavigationRequest, Servo, ServoBuilder, Theme, WebResourceLoad,
    WebResourceResponse, WebView, WebViewBuilder, WebViewDelegate, WheelDelta, WheelEvent, WheelMode,
    WindowRenderingContext,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;
use url::Url;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition};
use winit::event::{ElementState, Ime, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoopProxy};
use winit::keyboard::ModifiersState;
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::{CursorIcon, Icon, Window, WindowId};

const ORIGIN: &str = "http://haico.app/";
const IPC_PREFIX: &str = "\u{1}haico:";
/// Pixels per wheel "line", as servoshell uses.
const LINE_HEIGHT: f32 = 38.0;
/// Lines per wheel notch when the system does not say; Windows' own default.
const DEFAULT_WHEEL_LINES: u32 = 3;

/// Lines one wheel notch scrolls, from Windows' mouse settings. Read on every scroll, so a
/// change there applies at once; "one screen at a time" falls back to the default.
#[cfg(windows)]
fn wheel_lines() -> f32 {
    use windows_sys::Win32::UI::WindowsAndMessaging::{SPI_GETWHEELSCROLLLINES, SystemParametersInfoW};
    // WinUser.h's WHEEL_PAGESCROLL: "scroll one screen", which windows-sys does not export.
    const WHEEL_PAGESCROLL: u32 = u32::MAX;
    let mut lines: u32 = 0;
    // SAFETY: SPI_GETWHEELSCROLLLINES writes one u32 to the pointer it is given.
    let ok = unsafe { SystemParametersInfoW(SPI_GETWHEELSCROLLLINES, 0, (&raw mut lines).cast(), 0) };
    let lines = if ok == 0 || lines == 0 || lines == WHEEL_PAGESCROLL { DEFAULT_WHEEL_LINES } else { lines };
    lines as f32
}

#[cfg(not(windows))]
fn wheel_lines() -> f32 {
    DEFAULT_WHEEL_LINES as f32
}

pub enum AppEvent {
    /// Servo has work to do on this thread.
    Wake,
    /// Script for the page, from the core.
    Js(String),
    /// "system", "light" or "dark".
    Theme(String),
    /// Testing aids, from HAICO_EVAL and HAICO_SCREENSHOT.
    Eval(String),
    Screenshot(String),
}

struct Asset {
    path: &'static str,
    mime: &'static str,
    body: &'static [u8],
}

/// One of KaTeX's fonts. Only the woff2 files are bundled; the CSS lists them first.
macro_rules! katex_font {
    ($name:literal) => {
        Asset {
            path: concat!("/katex/fonts/", $name, ".woff2"),
            mime: "font/woff2",
            body: include_bytes!(concat!("../ui/katex/fonts/", $name, ".woff2")),
        }
    };
}

const ASSETS: &[Asset] = &[
    Asset { path: "/", mime: "text/html; charset=utf-8", body: include_bytes!("../ui/index.html") },
    Asset { path: "/app.css", mime: "text/css; charset=utf-8", body: include_bytes!("../ui/app.css") },
    Asset { path: "/icons.css", mime: "text/css; charset=utf-8", body: include_bytes!("../ui/icons.css") },
    Asset { path: "/app.js", mime: "text/javascript; charset=utf-8", body: include_bytes!("../ui/app.js") },
    Asset { path: "/icons.ttf", mime: "font/ttf", body: include_bytes!("../ui/icons.ttf") },
    // KaTeX draws the formulas in replies; Servo has no MathML.
    Asset { path: "/katex/katex.min.js", mime: "text/javascript; charset=utf-8", body: include_bytes!("../ui/katex/katex.min.js") },
    Asset { path: "/katex/katex.min.css", mime: "text/css; charset=utf-8", body: include_bytes!("../ui/katex/katex.min.css") },
    katex_font!("KaTeX_AMS-Regular"),
    katex_font!("KaTeX_Caligraphic-Bold"),
    katex_font!("KaTeX_Caligraphic-Regular"),
    katex_font!("KaTeX_Fraktur-Bold"),
    katex_font!("KaTeX_Fraktur-Regular"),
    katex_font!("KaTeX_Main-Bold"),
    katex_font!("KaTeX_Main-BoldItalic"),
    katex_font!("KaTeX_Main-Italic"),
    katex_font!("KaTeX_Main-Regular"),
    katex_font!("KaTeX_Math-BoldItalic"),
    katex_font!("KaTeX_Math-Italic"),
    katex_font!("KaTeX_SansSerif-Bold"),
    katex_font!("KaTeX_SansSerif-Italic"),
    katex_font!("KaTeX_SansSerif-Regular"),
    katex_font!("KaTeX_Script-Regular"),
    katex_font!("KaTeX_Size1-Regular"),
    katex_font!("KaTeX_Size2-Regular"),
    katex_font!("KaTeX_Size3-Regular"),
    katex_font!("KaTeX_Size4-Regular"),
    katex_font!("KaTeX_Typewriter-Regular"),
];

pub struct App {
    proxy: EventLoopProxy<AppEvent>,
    core: UnboundedSender<Input>,
    store: Store,
    theme: String,
    state: Option<Rc<State>>,
}

impl App {
    pub fn new(proxy: EventLoopProxy<AppEvent>, core: UnboundedSender<Input>, store: Store, theme: String) -> App {
        App { proxy, core, store, theme, state: None }
    }
}

struct State {
    window: Window,
    servo: Servo,
    rendering_context: Rc<WindowRenderingContext>,
    webview: RefCell<Option<WebView>>,
    proxy: EventLoopProxy<AppEvent>,
    core: UnboundedSender<Input>,
    /// Where chat images are read from for the page.
    store: Store,
    modifiers: Cell<ModifiersState>,
    mouse: Cell<DevicePoint>,
    ime_open: Cell<Option<EmbedderControlId>>,
    forced_theme: Cell<Option<winit::window::Theme>>,
    /// The window is minimized: the webview is hidden so nothing animates or paints unseen.
    minimized: Cell<bool>,
}

impl State {
    fn webview(&self) -> Option<WebView> {
        self.webview.borrow().clone()
    }

    /// The page's own idea of light or dark: the window's, which follows the system unless
    /// a theme was forced with `set_theme`.
    fn apply_theme(&self, theme: &str) {
        let forced = match theme {
            "dark" => Some(winit::window::Theme::Dark),
            "light" => Some(winit::window::Theme::Light),
            _ => None,
        };
        self.forced_theme.set(forced);
        self.window.set_theme(forced);
        self.notify_theme();
    }

    // On Windows `window.theme()` keeps reporting the system's theme after `set_theme`, so a
    // forced one is remembered here.
    fn notify_theme(&self) {
        if let Some(webview) = self.webview() {
            webview.notify_theme_change(match self.forced_theme.get().or(self.window.theme()) {
                Some(winit::window::Theme::Dark) => Theme::Dark,
                _ => Theme::Light,
            });
        }
    }
}

impl WebViewDelegate for State {
    fn notify_new_frame_ready(&self, _: WebView) {
        self.window.request_redraw();
    }

    fn load_web_resource(&self, _: WebView, load: WebResourceLoad) {
        let url = load.request().url.clone();
        if url.host_str() != Some("haico.app") {
            // Nothing outside the app is fetched by the page; a stray request (an image
            // URL in a reply, say) is let through to fail on its own.
            return;
        }
        let found = match url.path().strip_prefix("/images/").and_then(|rest| rest.split_once('/')) {
            // A chat's image, from its folder.
            Some((chat_id, name)) => self
                .store
                .image_path(chat_id, name)
                .and_then(|path| std::fs::read(path).ok())
                .map(|body| (crate::store::image_mime(name), body)),
            None => ASSETS.iter().find(|a| a.path == url.path()).map(|a| (a.mime, a.body.to_vec())),
        };
        let Some((mime, body)) = found else {
            let mut intercepted =
                load.intercept(WebResourceResponse::new(url).status_code(http::StatusCode::NOT_FOUND));
            intercepted.send_body_data(b"not found".to_vec());
            intercepted.finish();
            return;
        };
        let mut headers = http::HeaderMap::new();
        headers.insert(http::header::CONTENT_TYPE, http::HeaderValue::from_static(mime));
        let mut intercepted = load.intercept(WebResourceResponse::new(url).headers(headers));
        intercepted.send_body_data(body);
        intercepted.finish();
    }

    fn request_navigation(&self, _: WebView, request: NavigationRequest) {
        let url = request.url.clone();
        if url.as_str().starts_with(ORIGIN) {
            request.allow();
        } else {
            request.deny();
            open_external(&url);
        }
    }

    fn show_console_message(&self, _: WebView, level: ConsoleLogLevel, message: String) {
        if let Some(payload) = message.strip_prefix(IPC_PREFIX) {
            match serde_json::from_str::<UiCmd>(payload) {
                Ok(cmd) => {
                    let _ = self.core.send(Input::Ui(cmd));
                }
                Err(e) => eprintln!("bad command from the page: {e}: {}", payload.chars().take(200).collect::<String>()),
            }
        } else if matches!(level, ConsoleLogLevel::Error | ConsoleLogLevel::Warn) || cfg!(debug_assertions) {
            eprintln!("page: {message}");
        }
    }

    fn notify_cursor_changed(&self, _: WebView, cursor: Cursor) {
        let icon = match cursor {
            Cursor::None => {
                self.window.set_cursor_visible(false);
                return;
            }
            Cursor::Pointer => CursorIcon::Pointer,
            Cursor::Text => CursorIcon::Text,
            Cursor::Wait => CursorIcon::Wait,
            Cursor::Progress => CursorIcon::Progress,
            Cursor::Move => CursorIcon::Move,
            Cursor::Grab => CursorIcon::Grab,
            Cursor::Grabbing => CursorIcon::Grabbing,
            Cursor::NotAllowed => CursorIcon::NotAllowed,
            Cursor::ColResize | Cursor::EwResize | Cursor::EResize | Cursor::WResize => CursorIcon::EwResize,
            Cursor::RowResize | Cursor::NsResize | Cursor::NResize | Cursor::SResize => CursorIcon::NsResize,
            Cursor::Crosshair => CursorIcon::Crosshair,
            Cursor::Help => CursorIcon::Help,
            _ => CursorIcon::Default,
        };
        self.window.set_cursor(icon);
        self.window.set_cursor_visible(true);
    }

    fn notify_load_status_changed(&self, _: WebView, status: LoadStatus) {
        if status != LoadStatus::Complete {
            return;
        }
        // Testing aids: run a script, then save what the window shows and quit.
        if let Ok(script) = std::env::var("HAICO_EVAL") {
            send_later(&self.proxy, 1500, AppEvent::Eval(script));
        }
        if let Ok(path) = std::env::var("HAICO_SCREENSHOT") {
            let delay = std::env::var("HAICO_SCREENSHOT_DELAY").ok().and_then(|d| d.parse().ok()).unwrap_or(3000);
            send_later(&self.proxy, delay, AppEvent::Screenshot(path));
        }
    }

    fn show_embedder_control(&self, _: WebView, control: EmbedderControl) {
        // Only the IME is needed: the page draws its own menus and pickers, since Servo's
        // native <select> and context menu would need popups drawn here.
        if let EmbedderControl::InputMethod(input) = control {
            let rect = input.position();
            let scale = self.window.scale_factor();
            self.ime_open.set(Some(input.id()));
            self.window.set_ime_allowed(true);
            self.window.set_ime_cursor_area(
                LogicalPosition::new(rect.min.x as f64 / scale, rect.min.y as f64 / scale),
                LogicalSize::new((rect.max.x - rect.min.x) as f64 / scale, (rect.max.y - rect.min.y) as f64 / scale),
            );
        }
    }

    fn hide_embedder_control(&self, _: WebView, id: EmbedderControlId) {
        if self.ime_open.get() == Some(id) {
            self.ime_open.set(None);
            self.window.set_ime_allowed(false);
        }
    }
}

fn send_later(proxy: &EventLoopProxy<AppEvent>, ms: u64, event: AppEvent) {
    let proxy = proxy.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(ms));
        let _ = proxy.send_event(event);
    });
}

pub fn open_external(url: &Url) {
    if !matches!(url.scheme(), "http" | "https" | "mailto") {
        return;
    }
    #[cfg(windows)]
    let result = std::process::Command::new("explorer").arg(url.as_str()).spawn();
    #[cfg(not(windows))]
    let result = std::process::Command::new("xdg-open").arg(url.as_str()).spawn();
    if let Err(e) = result {
        eprintln!("opening {url}: {e}");
    }
}

#[derive(Clone)]
struct Waker(EventLoopProxy<AppEvent>);

impl EventLoopWaker for Waker {
    fn clone_box(&self) -> Box<dyn EventLoopWaker> {
        Box::new(self.clone())
    }
    fn wake(&self) {
        let _ = self.0.send_event(AppEvent::Wake);
    }
}

fn window_icon() -> Option<Icon> {
    let image = image::load_from_memory(include_bytes!("../res/icon.png")).ok()?.into_rgba8();
    let (w, h) = image.dimensions();
    Icon::from_rgba(image.into_raw(), w, h).ok()
}

impl ApplicationHandler<AppEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("Haico")
            .with_window_icon(window_icon())
            .with_inner_size(LogicalSize::new(1180.0, 780.0))
            .with_min_inner_size(LogicalSize::new(640.0, 420.0));
        let window = event_loop.create_window(attributes).expect("creating the window");
        let display = event_loop.display_handle().expect("display handle");
        let handle = window.window_handle().expect("window handle");
        let rendering_context = Rc::new(
            WindowRenderingContext::new(display, handle, window.inner_size()).expect("creating the GL context"),
        );
        let _ = servo::RenderingContext::make_current(&*rendering_context);

        let servo = ServoBuilder::default().event_loop_waker(Box::new(Waker(self.proxy.clone()))).build();
        let state = Rc::new(State {
            window,
            servo,
            rendering_context,
            webview: RefCell::new(None),
            proxy: self.proxy.clone(),
            core: self.core.clone(),
            store: self.store.clone(),
            modifiers: Cell::new(ModifiersState::empty()),
            mouse: Cell::new(DevicePoint::zero()),
            ime_open: Cell::new(None),
            forced_theme: Cell::new(None),
            minimized: Cell::new(false),
        });
        let webview = WebViewBuilder::new(&state.servo, state.rendering_context.clone())
            .url(Url::parse(ORIGIN).unwrap())
            .hidpi_scale_factor(Scale::new(state.window.scale_factor() as f32))
            .delegate(state.clone())
            .build();
        webview.set_focused(true);
        *state.webview.borrow_mut() = Some(webview);
        state.apply_theme(&self.theme);
        self.state = Some(state);
    }

    fn user_event(&mut self, _: &ActiveEventLoop, event: AppEvent) {
        let Some(state) = &self.state else { return };
        match event {
            AppEvent::Wake => {}
            AppEvent::Js(script) | AppEvent::Eval(script) => {
                if let Some(webview) = state.webview() {
                    webview.evaluate_javascript(script, |result| {
                        if let Err(e) = result {
                            eprintln!("script failed: {e:?}");
                        }
                    });
                }
            }
            AppEvent::Theme(theme) => state.apply_theme(&theme),
            AppEvent::Screenshot(path) => {
                if let Some(webview) = state.webview() {
                    webview.take_screenshot(None, move |result| {
                        match result {
                            Ok(image) => match image.save(&path) {
                                Ok(()) => eprintln!("saved {path}"),
                                Err(e) => eprintln!("saving {path}: {e}"),
                            },
                            Err(e) => eprintln!("screenshot failed: {e:?}"),
                        }
                        std::process::exit(0);
                    });
                }
            }
        }
        state.servo.spin_event_loop();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(state) = &self.state else { return };
        state.servo.spin_event_loop();
        let Some(webview) = state.webview() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                webview.paint();
                servo::RenderingContext::present(&*state.rendering_context);
            }
            // Minimizing reports a 0x0 size. Passing it on would lay the page out at 1x1, and
            // an unseen window's presents don't wait for vsync, so animations would run at
            // Servo's 120 Hz timer instead of the display's rate. Hiding stops both.
            WindowEvent::Resized(size) if size.width == 0 || size.height == 0 => {
                if !state.minimized.replace(true) {
                    webview.hide();
                }
            }
            WindowEvent::Resized(size) => {
                if state.minimized.replace(false) {
                    webview.show();
                }
                webview.resize(size);
                state.window.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                webview.set_hidpi_scale_factor(Scale::new(scale_factor as f32));
            }
            WindowEvent::ThemeChanged(_) => state.notify_theme(),
            WindowEvent::Focused(focused) => webview.set_focused(focused),
            WindowEvent::ModifiersChanged(modifiers) => state.modifiers.set(modifiers.state()),
            WindowEvent::KeyboardInput { event, .. } => {
                let event = keyboard_event_from_winit(&event, state.modifiers.get());
                webview.notify_input_event(InputEvent::Keyboard(event));
            }
            WindowEvent::CursorMoved { position, .. } => {
                let point = to_device_point(position);
                state.mouse.set(point);
                webview.notify_input_event(InputEvent::MouseMove(MouseMoveEvent::new(point.into())));
            }
            WindowEvent::CursorLeft { .. } => {
                webview.notify_input_event(InputEvent::MouseLeftViewport(MouseLeftViewportEvent::default()));
            }
            WindowEvent::MouseInput { state: pressed, button, .. } => {
                let button = match button {
                    MouseButton::Left => ServoMouseButton::Primary,
                    MouseButton::Right => ServoMouseButton::Secondary,
                    MouseButton::Middle => ServoMouseButton::Auxiliary,
                    MouseButton::Back => ServoMouseButton::Back,
                    MouseButton::Forward => ServoMouseButton::Forward,
                    MouseButton::Other(n) => ServoMouseButton::Other(n),
                };
                let action = match pressed {
                    ElementState::Pressed => MouseButtonAction::Down,
                    ElementState::Released => MouseButtonAction::Up,
                };
                webview.notify_input_event(InputEvent::MouseButton(MouseButtonEvent::new(
                    action,
                    button,
                    state.mouse.get().into(),
                )));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => {
                        let step = LINE_HEIGHT * wheel_lines();
                        ((x * step) as f64, (y * step) as f64)
                    }
                    MouseScrollDelta::PixelDelta(d) => (d.x, d.y),
                };
                let delta = WheelDelta { x, y, z: 0.0, mode: WheelMode::DeltaPixel };
                webview.notify_input_event(InputEvent::Wheel(WheelEvent::new(delta, state.mouse.get().into())));
            }
            WindowEvent::Ime(ime) => {
                let composition = |state, data| {
                    InputEvent::Ime(ImeEvent::Composition(servo::CompositionEvent { state, data }))
                };
                match ime {
                    Ime::Enabled => {
                        webview.notify_input_event(composition(servo::CompositionState::Start, String::new()));
                    }
                    Ime::Preedit(text, _) => {
                        webview.notify_input_event(composition(servo::CompositionState::Update, text));
                    }
                    Ime::Commit(text) => {
                        webview.notify_input_event(composition(servo::CompositionState::End, text));
                    }
                    Ime::Disabled => {
                        if state.ime_open.take().is_some() {
                            webview.notify_input_event(InputEvent::Ime(ImeEvent::Dismissed));
                        }
                    }
                }
            }
            WindowEvent::DroppedFile(path) => {
                let _ = state.core.send(Input::Dropped(path));
            }
            _ => {}
        }
    }
}

fn to_device_point(position: PhysicalPosition<f64>) -> DevicePoint {
    DevicePoint::new(position.x as f32, position.y as f32)
}
