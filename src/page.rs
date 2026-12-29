//! `view_page`: a page of the project as a browser shows it, for the model to look at what it has
//! made. A page among the project's files is served to the browser (`browser.rs`) from the DevTools
//! connection, at an address of its own: from file:// neither JS modules nor paths like
//! /css/site.css work. A dev server's page is opened where it is. Neither can reach the internet, but
//! for the hosts a call names, which it is asked about whatever the policy (`gate::rule`).

use crate::browser::{self, Browser};
use crate::files;
use crate::steps::{self, Step};
use crate::tools::Output;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use url::{Host, Url};

pub const NAME: &str = "view_page";

/// Where the project's files are, for the browser. Nothing listens there.
const HOST: &str = "project.localhost";
const WIDTH: u64 = 1280;
const HEIGHT: u64 = 800;
/// Below this width the browser is a phone: its own height, touch, and `<meta name=viewport>` counts.
const PHONE_BELOW: u64 = 600;
const PHONE_HEIGHT: u64 = 844;
/// The widths a page can be shown at.
const WIDTHS: std::ops::RangeInclusive<u64> = 240..=3840;
/// How long a page gets to load before it is shown as far as it is.
const LOAD_WITHIN: Duration = Duration::from_secs(30);
/// A page is done when it has asked for nothing this long.
const QUIET: Duration = Duration::from_millis(500);
/// The same once it has scrolled: things that load or appear only then have been asked for by now.
const QUIET_SCROLLED: Duration = Duration::from_millis(150);
/// How long after it has loaded a page may go on asking for things.
const QUIET_WITHIN: Duration = Duration::from_secs(5);
/// How long something a step waits for gets to show up.
const WAIT_WITHIN: Duration = Duration::from_secs(10);
/// The most a page takes at one width: one whose script never ends answers nothing.
const ALL_WITHIN: Duration = Duration::from_secs(60);
/// Characters of a page's title, or of one message in its console, that the model is told.
const TEXT: usize = 300;
/// Lines each part of the report has at most: a page that fails does it hundreds of times.
const LINES: usize = 15;

/// Finds its way around in the page.
const SCROLL: &str = include_str!("page.js");

/// Fonts, and animations that have an end; one that has none, or takes long, is caught as it is.
const SETTLED: &str = "Promise.race([new Promise(r => setTimeout(r, 2000)), document.fonts.ready.then(() => Promise.all(\
document.getAnimations().filter(a => a.effect && isFinite(a.effect.getComputedTiming().endTime))\
.map(a => a.finished.catch(() => 0))))]).then(() => 0)";

/// Whether the tool can be had on this computer.
pub fn available() -> bool {
    crate::browser::find().is_some()
}

pub fn definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": NAME,
            "description": format!(
                "Look at a web page as a browser shows it: you get screenshots, and a report of errors in its console, files \
                 that didn't load, and what is wider than the screen. Use it to check a page you have made or changed, and with \
                 steps what its menus, forms and buttons do. It opens \
                 an HTML file of the project as it is, without a server, or a page of a dev server that is running on this \
                 computer. The browser has no access to the internet, so fonts, scripts and images from other sites are \
                 missing, unless you name their hosts. By default you see the first screen at {WIDTH}x{HEIGHT}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {
                        "type": "string",
                        "description": "An HTML file, relative to the project folder, such as \"site/index.html\", or an address on this computer, such as \"http://localhost:5173/about\""
                    },
                    "widths": {
                        "type": "array",
                        "items": { "type": "integer" },
                        "description": format!("The window widths to show it at, such as [{WIDTH}, 390] (default [{WIDTH}]). Below {PHONE_BELOW} it is shown as on a phone")
                    },
                    "full_page": {
                        "type": "boolean",
                        "description": "Scroll through all of it, with a screenshot of every screen, rather than only the first (default false)"
                    },
                    "selector": {
                        "type": "string",
                        "description": "A CSS selector, such as \"#pricing\", to see only that element"
                    },
                    "hosts": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Hosts on the internet the page may load from, such as [\"fonts.googleapis.com\", \"fonts.gstatic.com\"]. It has to be approved, so leave it out unless the report says that something the page needs was kept from loading"
                    },
                    "steps": steps::schema(),
                    "dark": { "type": "boolean", "description": "Show it to a user who prefers dark colors (default false)" }
                },
                "required": ["page"]
            }
        }
    })
}

/// How a call wants to see the page.
#[derive(Debug, PartialEq)]
struct Wanted {
    widths: Vec<u64>,
    full: bool,
    selector: Option<String>,
    dark: bool,
    hosts: Vec<String>,
    steps: Vec<Step>,
}

/// The hosts on the internet a call wants its page to reach. Err when one of them isn't the name of
/// a single host: what is asked about has to be what is let through.
pub fn hosts(args: &Value) -> Result<Vec<String>, String> {
    let given = match &args["hosts"] {
        Value::Array(list) => list.clone(),
        Value::Null => Vec::new(),
        one => vec![one.clone()],
    };
    let mut hosts = Vec::new();
    for host in &given {
        let name = host.as_str().unwrap_or_default().trim();
        if name.is_empty() && host.is_string() {
            continue;
        }
        // Models give the address of what they want as well.
        let url = if name.contains("://") { Url::parse(name) } else { Url::parse(&format!("https://{name}/")) };
        let url = url.ok();
        // Those need no leave, and nobody is to be asked about them.
        if url.as_ref().is_some_and(is_local) {
            continue;
        }
        let read = url.and_then(|u| u.host_str().map(str::to_lowercase));
        // Not a pattern, which *.com or .com would be to the browser, nor two in one.
        let plain = |h: &String| h.chars().all(|c| c.is_ascii_alphanumeric() || "-._".contains(c)) && !h.starts_with('.');
        let Some(read) = read.filter(plain) else {
            return Err(format!("{host} is not a host to load from. Name each one in full, such as \"fonts.googleapis.com\"."));
        };
        if !hosts.contains(&read) {
            hosts.push(read);
        }
    }
    Ok(hosts)
}

fn wanted(args: &Value) -> Result<Wanted, String> {
    // Models write a list of one as the thing itself now and then, and numbers and switches as text.
    let given = match &args["widths"] {
        Value::Array(list) => list.clone(),
        Value::Null => vec![json!(WIDTH)],
        one => vec![one.clone()],
    };
    let mut widths = Vec::new();
    for width in &given {
        let n = width.as_f64().or_else(|| width.as_str()?.trim().trim_end_matches("px").parse().ok()).map(|n| n as u64);
        let Some(n) = n.filter(|n| WIDTHS.contains(n)) else {
            return Err(format!("{width} is no width to show a page at: they go from {} to {}.", WIDTHS.start(), WIDTHS.end()));
        };
        if !widths.contains(&n) {
            widths.push(n);
        }
    }
    if widths.is_empty() {
        widths.push(WIDTH);
    }
    let on = |key: &str| args[key].as_bool().unwrap_or_else(|| args[key] == "true");
    let selector = args["selector"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from);
    Ok(Wanted { widths, full: on("full_page"), selector, dark: on("dark"), hosts: hosts(args)?, steps: steps::read(args)? })
}

/// What a call asks to see.
#[derive(Debug)]
struct Target {
    url: Url,
    /// What to call it in answers.
    shown: String,
    /// The folder of a page of the project, relative to it.
    folder: Option<String>,
}

/// Whether an address is on this computer; the browser's proxy lets no other through.
fn is_local(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(name)) => name == "localhost" || name.ends_with(".localhost"),
        Some(Host::Ipv4(ip)) => ip == std::net::Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(ip)) => ip == std::net::Ipv6Addr::LOCALHOST,
        None => false,
    }
}

/// `root` is canonical.
fn target(root: &Path, page: &str) -> Result<Target, String> {
    let page = page.trim();
    if page.is_empty() {
        return Err("view_page needs a `page`: an HTML file of the project, or an address on this computer.".into());
    }
    let mut path = page.to_string();
    if page.contains("://") {
        let url = Url::parse(page).map_err(|e| format!("{page} is not a usable address: {e}"))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(format!("{page} can't be opened: give a file's path in the project, or an http address on this computer."));
        }
        if !is_local(&url) {
            return Err(format!("{page} is not on this computer, and view_page has no access to the internet."));
        }
        if url.host_str() != Some(HOST) {
            return Ok(Target { url, shown: page.to_string(), folder: None });
        }
        // The address a page of the project has in here, which the model may have seen in one.
        path = decoded(url.path().trim_start_matches('/'));
    }
    let Some((mut file, mut shown)) = find(root, &path)? else {
        return Err(format!("There is no file {path} in the project."));
    };
    if file.is_dir() {
        file.push("index.html");
        shown = if shown == "." { "index.html".into() } else { format!("{shown}/index.html") };
        if !file.is_file() {
            return Err(format!("There is no file {shown} in the project. Name the page to look at."));
        }
    }
    let mut url = Url::parse(&format!("http://{HOST}/")).expect("static URL");
    url.path_segments_mut().expect("http has a path").clear().extend(shown.split('/'));
    let folder = shown.rsplit_once('/').map(|(folder, _)| folder.to_string()).unwrap_or_default();
    Ok(Target { url, shown, folder: Some(folder) })
}

/// A file or folder of the project, and its name in answers. None when there is none.
fn find(root: &Path, path: &str) -> Result<Option<(PathBuf, String)>, String> {
    // Before anything looks at the disk: Windows would go to the network for \\server\share, and a
    // page could send out what it likes in such names.
    if path.starts_with("//") || path.contains('\0') || path.starts_with(r"\\") || path.starts_with(r"/\") || path.starts_with(r"\/") {
        return Err(format!("{path} is not a path in the project."));
    }
    let (file, shown) = files::resolve(root, if path.is_empty() { "." } else { path })?;
    Ok(file.exists().then_some((file, shown)))
}

/// `%20` and the like as what they stand for.
fn decoded(path: &str) -> String {
    let hex = |b: Option<&u8>| b.and_then(|b| (*b as char).to_digit(16));
    let bytes = path.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < bytes.len() {
        match (bytes[i], hex(bytes.get(i + 1)), hex(bytes.get(i + 2))) {
            (b'%', Some(high), Some(low)) => {
                out.push((high * 16 + low) as u8);
                i += 3;
            }
            (byte, ..) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// What the browser is told a file is; it goes by that, not by the name.
fn content_type(file: &Path) -> &'static str {
    let ext = file.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "html" | "htm" => "text/html",
        "css" => "text/css",
        "js" | "mjs" => "text/javascript",
        "json" | "map" => "application/json",
        "webmanifest" => "application/manifest+json",
        "xml" => "application/xml",
        "txt" | "md" | "csv" => "text/plain",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "avif" => "image/avif",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "ogg" => "audio/ogg",
        "wasm" => "application/wasm",
        "pdf" => "application/pdf",
        _ => "application/octet-stream",
    }
}

/// A served file, or what there is instead of one.
#[derive(Debug, PartialEq)]
enum Served {
    File { kind: &'static str, bytes: Vec<u8> },
    /// To a folder's own address, which its page's relative paths go by.
    Moved(String),
    Missing,
}

/// What is at a path of the project's address. A path from the top that the project doesn't have is
/// taken from the page's folder too: a site kept in a subfolder has /css/site.css mean its own.
fn serve(root: &Path, folder: &str, url: &str) -> Served {
    let Ok(url) = Url::parse(url) else { return Served::Missing };
    let path = decoded(url.path().strip_prefix('/').unwrap_or(url.path()));
    let places = [path.clone(), format!("{folder}/{path}")];
    let found = places.iter().take(if folder.is_empty() { 1 } else { 2 }).find_map(|p| {
        let (file, _) = find(root, p).ok()??;
        // A folder without a page is nothing to serve.
        (!file.is_dir() || file.join("index.html").is_file()).then_some(file)
    });
    let Some(mut file) = found else { return Served::Missing };
    if file.is_dir() {
        if !path.is_empty() && !path.ends_with('/') {
            return Served::Moved(format!("{}/", url.path()));
        }
        file.push("index.html");
    }
    match std::fs::read(&file) {
        Ok(bytes) => Served::File { kind: content_type(&file), bytes },
        Err(_) => Served::Missing,
    }
}

/// Runs a call. `root` is the project's folder.
pub async fn call(root: &Path, args: &Value, sight: files::Sight) -> Output {
    let root = match root.canonicalize() {
        Ok(root) => root,
        Err(e) => return Output::err(format!("The project folder {} can't be opened: {e}", root.display())),
    };
    let asked = target(&root, args["page"].as_str().unwrap_or_default()).and_then(|t| Ok((t, wanted(args)?)));
    let (target, wanted) = match asked {
        Ok(asked) => asked,
        Err(why) => return Output::err(why),
    };
    let shown = target.shown.clone();
    // Before the time starts: others may be ahead.
    let turn = browser::turn().await;
    let within = ALL_WITHIN * wanted.widths.len() as u32;
    match tokio::time::timeout(within, look(turn, root, target, wanted, sight)).await {
        Ok(Ok(out)) => out,
        Ok(Err(why)) => Output::err(why),
        Err(_) => Output::err(format!(
            "{shown} couldn't be shown within {} s, so the browser was closed. A script of it may never end.",
            within.as_secs()
        )),
    }
}

/// Opens the page at every width, and says what there is to say about it.
async fn look(turn: browser::Turn, root: PathBuf, target: Target, wanted: Wanted, sight: files::Sight) -> Result<Output, String> {
    let browser = Browser::start(turn, &wanted.hosts).await?;
    let mut tab = Tab::new(browser, root, target.folder.clone().unwrap_or_default(), wanted.hosts.clone());
    let seen = tab.look_all(&target, &wanted, sight.page_shots).await;
    tab.browser.close().await;
    Ok(report(&target, &wanted, seen?, &tab.trouble, sight))
}

/// The page at one width.
#[derive(Default)]
struct Seen {
    title: String,
    shots: Vec<Shot>,
    notes: Vec<String>,
}

struct Shot {
    /// What it shows, for the model.
    about: String,
    png: Vec<u8>,
}

/// What the browser said went wrong, at any width, each with how many times it did.
#[derive(Default)]
struct Trouble {
    console: Vec<(String, usize)>,
    failed: Vec<(String, usize)>,
    /// The hosts on the internet it wanted something from.
    blocked: BTreeSet<String>,
}

fn count(list: &mut Vec<(String, usize)>, line: String) {
    match list.iter_mut().find(|(l, _)| *l == line) {
        Some((_, n)) => *n += 1,
        None => list.push((line, 1)),
    }
}

/// At most `LINES` of them, one to a line.
fn lines(list: &[(String, usize)]) -> String {
    let line = |(text, n): &(String, usize)| if *n > 1 { format!("\n- {text} ({n} times)") } else { format!("\n- {text}") };
    let mut text: String = list.iter().take(LINES).map(line).collect();
    if list.len() > LINES {
        text.push_str(&format!("\n- and {} more", list.len() - LINES));
    }
    text
}

fn report(target: &Target, wanted: &Wanted, seen: Vec<Seen>, trouble: &Trouble, sight: files::Sight) -> Output {
    let title = seen.iter().map(|s| s.title.as_str()).find(|t| !t.is_empty());
    let title = title.map_or("without a title".to_string(), |t| format!("titled {t:?}"));
    let (mut images, mut shown, mut notes) = (Vec::new(), String::new(), Vec::<String>::new());
    for mut width in seen {
        for shot in width.shots {
            match files::to_show("A screenshot", shot.png, sight.max_image_mb) {
                Some(Ok((_, picture))) => {
                    images.push(picture);
                    shown.push_str(&format!("\n{}. {}", images.len(), shot.about));
                }
                Some(Err(why)) => width.notes.push(why),
                None => width.notes.push("The browser gave no screenshot.".into()),
            }
        }
        // Much of it is the same at every width.
        for note in width.notes {
            if !notes.contains(&note) {
                notes.push(note);
            }
        }
    }
    let mut text = format!("{}, {title}{}.", target.shown, if wanted.dark { ", in dark colors" } else { "" });
    if !wanted.steps.is_empty() {
        text.push_str(&format!("\nSteps: {}.", listed(&wanted.steps)));
    }
    if !shown.is_empty() {
        text.push_str(&format!("\n\nScreenshots, in this order:{shown}"));
    }
    if !notes.is_empty() {
        text.push_str(&format!("\n\n{}", notes.join("\n")));
    }
    if !trouble.console.is_empty() {
        text.push_str(&format!("\n\nIn the console:{}", lines(&trouble.console)));
    }
    if !trouble.failed.is_empty() {
        text.push_str(&format!("\n\nDidn't load:{}", lines(&trouble.failed)));
    }
    if !trouble.blocked.is_empty() {
        let hosts: Vec<(String, usize)> = trouble.blocked.iter().map(|h| (h.clone(), 1)).collect();
        text.push_str(&format!(
            "\n\nKept from loading, since view_page has no access to the internet unless you name the host in `hosts`:{}",
            lines(&hosts)
        ));
    }
    if trouble.console.is_empty() && trouble.failed.is_empty() && trouble.blocked.is_empty() {
        text.push_str("\n\nNo errors in the console, and everything loaded.");
    }
    Output { error: images.is_empty(), images, text }
}

fn listed(steps: &[Step]) -> String {
    steps.iter().map(|s| cut(&s.to_string())).collect::<Vec<_>>().join("; ")
}

/// The browser's one tab, and what has happened in it.
struct Tab {
    browser: Browser,
    session: String,
    /// The page itself, as opposed to frames in it.
    frame: String,
    root: PathBuf,
    folder: String,
    /// The ones on the internet that it can reach.
    hosts: Vec<String>,
    loaded: bool,
    /// The HTTP status the page came with.
    status: u64,
    /// The requests under way.
    busy: HashSet<String>,
    /// The address of every request, which the browser says only once.
    urls: HashMap<String, String>,
    trouble: Trouble,
}

impl Tab {
    fn new(browser: Browser, root: PathBuf, folder: String, hosts: Vec<String>) -> Self {
        Tab {
            browser,
            session: String::new(),
            frame: String::new(),
            root,
            folder,
            hosts,
            loaded: false,
            status: 0,
            busy: HashSet::new(),
            urls: HashMap::new(),
            trouble: Trouble::default(),
        }
    }

    /// Goes on in a new tab of this width. The page isn't resized instead: many look at the width
    /// only as they load.
    async fn open(&mut self, width: u64, dark: bool) -> Result<(), String> {
        let last = std::mem::take(&mut self.frame);
        self.session.clear();
        self.busy.clear();
        self.urls.clear();
        (self.loaded, self.status) = (false, 0);
        if !last.is_empty() {
            self.call("Target.closeTarget", json!({ "targetId": last })).await?;
        }
        let made = self.call("Target.createTarget", json!({ "url": "about:blank" })).await?;
        let id = made["targetId"].as_str().unwrap_or_default().to_string();
        let joined = self.call("Target.attachToTarget", json!({ "targetId": id, "flatten": true })).await?;
        // A page's top frame has the id of its target.
        self.frame = id;
        self.session = joined["sessionId"].as_str().unwrap_or_default().to_string();
        for part in ["Page", "Network", "Runtime", "Log"] {
            self.call(&format!("{part}.enable"), json!({})).await?;
        }
        self.call("Page.setLifecycleEventsEnabled", json!({ "enabled": true })).await?;
        self.call("Fetch.enable", json!({ "patterns": [{ "urlPattern": format!("http://{HOST}/*") }] })).await?;
        let (height, phone) = window(width);
        let size = json!({ "width": width, "height": height, "deviceScaleFactor": 1, "mobile": phone });
        self.call("Emulation.setDeviceMetricsOverride", size).await?;
        self.call("Emulation.setTouchEmulationEnabled", json!({ "enabled": phone })).await?;
        let scheme = if dark { "dark" } else { "light" };
        let media = json!({ "features": [{ "name": "prefers-color-scheme", "value": scheme }] });
        self.call("Emulation.setEmulatedMedia", media).await?;
        Ok(())
    }

    async fn send(&mut self, method: &str, params: Value) -> Result<u64, String> {
        let session = (!self.session.is_empty()).then_some(self.session.as_str());
        self.browser.send(session, method, params).await
    }

    /// Runs a command and gives its answer. What happens in between is seen to: a page only opens
    /// once its files have been served.
    async fn call(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.send(method, params).await?;
        loop {
            let mut message = self.browser.next().await?;
            if message["id"] == id {
                return match message["error"]["message"].as_str() {
                    Some(why) => Err(format!("The browser failed at {method}: {why}")),
                    None => Ok(message["result"].take()),
                };
            }
            self.on(message).await?;
        }
    }

    /// What a script in the page comes to.
    async fn ask(&mut self, script: &str) -> Result<Value, String> {
        let asked = json!({ "expression": script, "returnByValue": true, "awaitPromise": true });
        match self.call("Runtime.evaluate", asked).await {
            Ok(mut answer) => Ok(answer["result"]["value"].take()),
            // The page went on to another while the script ran, as after a click on a link.
            Err(why) if why.contains("navigated or closed") || why.contains("context was destroyed") => Ok(Value::Null),
            Err(why) => Err(why),
        }
    }

    /// Sees to the next thing that happens, unless nothing does until `by`.
    async fn step(&mut self, by: Instant) -> Result<(), String> {
        if let Ok(message) = tokio::time::timeout_at(by.into(), self.browser.next()).await {
            self.on(message?).await?;
        }
        Ok(())
    }

    async fn on(&mut self, message: Value) -> Result<(), String> {
        // What a closed tab still had to say.
        if message["sessionId"].as_str().unwrap_or_default() != self.session {
            return Ok(());
        }
        let event = &message["params"];
        let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
        let request = || text(&event["requestId"]);
        let here = event["frameId"] == self.frame.as_str();
        match message["method"].as_str().unwrap_or_default() {
            "Fetch.requestPaused" => self.answer(request(), text(&event["request"]["url"])).await?,
            // A page that goes on to another by itself starts anew.
            "Page.lifecycleEvent" if here && event["name"] == "init" => self.loaded = false,
            "Page.lifecycleEvent" if here && event["name"] == "load" => self.loaded = true,
            "Network.requestWillBeSent" => {
                self.urls.insert(request(), text(&event["request"]["url"]));
                // An event stream never ends, and says nothing about the page being done.
                if event["type"] != "EventSource" {
                    self.busy.insert(request());
                }
            }
            "Network.webSocketCreated" => {
                self.urls.insert(request(), text(&event["url"]));
            }
            "Network.loadingFinished" => {
                self.busy.remove(&request());
            }
            "Network.loadingFailed" => {
                self.busy.remove(&request());
                // One the page has given up itself is no failure.
                if event["canceled"] != true && event["errorText"] != "net::ERR_ABORTED" {
                    let cors = event["corsErrorStatus"]["corsError"].as_str().map(|e| format!("refused by CORS, {e}"));
                    let why = cors.or_else(|| event["blockedReason"].as_str().map(|r| format!("blocked, {r}")));
                    self.failed(&request(), &why.unwrap_or_else(|| text(&event["errorText"])));
                }
            }
            "Network.webSocketFrameError" => self.failed(&request(), &text(&event["errorMessage"])),
            "Network.responseReceived" => {
                let status = event["response"]["status"].as_u64().unwrap_or(0);
                if here && event["type"] == "Document" {
                    self.status = status;
                } else if status >= 400 {
                    let url = text(&event["response"]["url"]);
                    // The browser asks for it by itself, whether the page names one or not.
                    if !(event["type"] == "Other" && url.ends_with("/favicon.ico")) {
                        count(&mut self.trouble.failed, format!("{} (HTTP {status})", place(&url)));
                    }
                }
            }
            "Runtime.consoleAPICalled" if matches!(event["type"].as_str(), Some("error" | "warning" | "assert")) => {
                let args = event["args"].as_array().map(Vec::as_slice).unwrap_or_default();
                let kind = if event["type"] == "warning" { "warning" } else { "error" };
                let at = &event["stackTrace"]["callFrames"][0];
                self.say(kind, &logged(args), &at["url"], &at["lineNumber"]);
            }
            "Runtime.exceptionThrown" => {
                let thrown = &event["exceptionDetails"];
                let what = match thrown["exception"]["description"].as_str() {
                    // The stack comes with it.
                    Some(all) => all.lines().next().unwrap_or_default().to_string(),
                    None => format!("{} {}", text(&thrown["text"]), logged(std::slice::from_ref(&thrown["exception"]))),
                };
                // A script's own stack has its address where the event leaves it out.
                let frame = &thrown["stackTrace"]["callFrames"][0];
                let url = if thrown["url"].is_string() { &thrown["url"] } else { &frame["url"] };
                self.say("uncaught error", &what, url, &thrown["lineNumber"]);
            }
            // What didn't load comes here too, and is told of already.
            "Log.entryAdded" if event["entry"]["source"] != "network" => {
                let entry = &event["entry"];
                if let Some(kind @ ("error" | "warning")) = entry["level"].as_str() {
                    self.say(kind, &text(&entry["text"]), &entry["url"], &entry["lineNumber"]);
                }
            }
            "Page.windowOpen" => {
                let url = place(&text(&event["url"]));
                count(&mut self.trouble.console, format!("a new tab was opened, which is not shown: {url}"));
            }
            // The page stands still until somebody answers.
            "Page.javascriptDialogOpening" => {
                self.say(&format!("{} box, closed for you", text(&event["type"])), &text(&event["message"]), &Value::Null, &Value::Null);
                self.send("Page.handleJavaScriptDialog", json!({ "accept": true })).await?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Keeps a line of the console, with where it comes from. `line` counts from 0.
    fn say(&mut self, kind: &str, what: &str, url: &Value, line: &Value) {
        let what = cut(what);
        let at = match (url.as_str().filter(|u| !u.is_empty()), line.as_u64()) {
            (Some(url), Some(line)) => format!(" ({}:{})", place(url), line + 1),
            (Some(url), None) => format!(" ({})", place(url)),
            _ => String::new(),
        };
        count(&mut self.trouble.console, format!("{kind}: {what}{at}"));
    }

    fn failed(&mut self, request: &str, why: &str) {
        let Some(url) = self.urls.get(request) else { return };
        match Url::parse(url) {
            // One it can reach has failed by itself.
            Ok(parsed) if parsed.host_str().is_some_and(|h| !is_local(&parsed) && !self.hosts.iter().any(|a| a == h)) => {
                self.trouble.blocked.insert(parsed.host_str().unwrap_or_default().to_string());
            }
            _ => count(&mut self.trouble.failed, format!("{} ({why})", place(url))),
        }
    }

    /// Serves a request for one of the project's files.
    async fn answer(&mut self, id: String, url: String) -> Result<(), String> {
        let (root, folder) = (self.root.clone(), self.folder.clone());
        let served = tokio::task::spawn_blocking(move || serve(&root, &folder, &url)).await.unwrap_or(Served::Missing);
        let (code, header, body) = match served {
            Served::File { kind, bytes } => (200, ("Content-Type", kind.to_string()), STANDARD.encode(bytes)),
            Served::Moved(to) => (301, ("Location", to), String::new()),
            Served::Missing => (404, ("Content-Type", "text/plain".to_string()), String::new()),
        };
        let headers = json!([{ "name": header.0, "value": header.1 }]);
        // Its answer isn't waited for: the page may have dropped the request meanwhile.
        let answer = json!({ "requestId": id, "responseCode": code, "responseHeaders": headers, "body": body });
        self.send("Fetch.fulfillRequest", answer).await?;
        Ok(())
    }

    /// Looks at the page at every width, with `most` screenshots in all.
    async fn look_all(&mut self, target: &Target, wanted: &Wanted, most: usize) -> Result<Vec<Seen>, String> {
        let (mut all, mut left) = (Vec::new(), most);
        for (i, width) in wanted.widths.iter().enumerate() {
            if left == 0 {
                let missing: Vec<String> = wanted.widths[i..].iter().map(u64::to_string).collect();
                let note = format!("Not shown at {}: the user's settings allow {most} screenshots a call.", missing.join(", "));
                all.push(Seen { notes: vec![note], ..Seen::default() });
                break;
            }
            // Shared out evenly; what one width leaves goes to the next.
            let share = left.div_ceil(wanted.widths.len() - i);
            let seen = self.look(target, wanted, *width, share, most).await?;
            left -= seen.shots.len();
            all.push(seen);
        }
        Ok(all)
    }

    /// Looks at the page at one width, with `share` of the call's `most` screenshots.
    async fn look(&mut self, target: &Target, wanted: &Wanted, width: u64, share: usize, most: usize) -> Result<Seen, String> {
        self.open(width, wanted.dark).await?;
        let opened = self.call("Page.navigate", json!({ "url": target.url.as_str() })).await?;
        if let Some(why) = opened["errorText"].as_str().filter(|e| !e.is_empty()) {
            return Err(not_opened(&target.shown, why));
        }
        let mut notes = Vec::new();
        if !self.load().await? {
            notes.push(format!("It had not finished loading after {} s and is shown as it was then.", LOAD_WITHIN.as_secs()));
        } else if !self.settle(QUIET).await? {
            notes.push(format!("It was still loading things {} s after it opened and is shown as it was then.", QUIET_WITHIN.as_secs()));
        }
        if let Some(problem) = self.act(&wanted.steps).await? {
            notes.push(format!("At {width}, {problem}"));
        }
        if self.status >= 400 {
            notes.insert(0, format!("The server answered with HTTP {}.", self.status));
        }

        let selector = json!(wanted.selector);
        let find = |step: Option<u8>| format!("({SCROLL})({selector}, {}, {})", json!(step), wanted.full);
        let mut view = self.ask(&find(Some(0))).await?;
        let mut screens: Vec<(f64, Vec<u8>)> = Vec::new();
        let mut size = String::new();
        loop {
            // The browser's own error page.
            if view["url"].as_str().is_some_and(|url| url.starts_with("chrome-error:")) {
                return Err(format!("{} went on to another address, and that didn't open. view_page has no access to the internet.", target.shown));
            }
            if let Some(problem) = view["problem"].as_str() {
                notes.push(format!("No screenshot at {width}: {problem}."));
                return Ok(Seen { notes, ..Seen::default() });
            }
            self.settle(QUIET_SCROLLED).await?;
            // Things may have moved as they loaded or appeared.
            view = self.ask(&find(None)).await?;
            let Some(at) = view["at"].as_f64() else {
                return Err(format!("{} can't be looked at: it has no document, or was gone again at once.", target.shown));
            };
            // It scrolls no further, whatever its height says.
            if screens.last().is_some_and(|(last, _)| at <= *last) {
                break;
            }
            let shot = self.call("Page.captureScreenshot", json!({ "format": "png" })).await?;
            let png = STANDARD.decode(shot["data"].as_str().unwrap_or_default());
            let mut png = png.map_err(|e| format!("The browser gave no screenshot: {e}"))?;
            if let Some(clip) = view["clip"].as_array() {
                let clip: Vec<f64> = clip.iter().filter_map(Value::as_f64).collect();
                let cropped = tokio::task::spawn_blocking(move || crop(&png, &clip)).await;
                (png, size) = cropped.map_err(|e| e.to_string())??;
            }
            screens.push((at, png));
            if !more(&view) || !wanted.full || screens.len() >= share {
                break;
            }
            view = self.ask(&find(Some(1))).await?;
        }

        let number = |key: &str| view[key].as_f64().unwrap_or(0.);
        let shown = screens.len();
        // It starts further down where the address or a step has scrolled there.
        let above = screens.first().is_some_and(|(at, _)| *at > 1.);
        let all = match more(&view) || above {
            true => ((number("total") / number("page").max(1.)).ceil() as usize).max(shown + 1),
            false => shown,
        };
        let (height, phone) = window(width);
        let what = match &wanted.selector {
            Some(selector) => format!("{selector} at {width} wide"),
            None => format!("{width}x{height}"),
        };
        let phone = if phone { ", as on a phone" } else { "" };
        let shots = screens.into_iter().enumerate().map(|(i, (at, png))| {
            let part = match (all, &wanted.selector) {
                (1, None) => ", all of the page".to_string(),
                (1, Some(_)) => format!(", {size} px"),
                _ if above => format!(", from {at:.0} px down of {:.0}", number("total")),
                _ => format!(", screen {} of {all}, from {at:.0} px down", i + 1),
            };
            Shot { about: format!("{what}{phone}{part}"), png }
        });
        let shots = shots.collect();
        if all > shown {
            let rest = all - shown;
            notes.push(match wanted.full {
                false => format!("At {width} there is more of it, {rest} of {all} screens; set full_page to see them all."),
                true => format!(
                    "At {width}, {rest} of {all} screens are left out: the user's settings allow {most} screenshots a call. See \
                     one width at a time, or a part of the page with selector."
                ),
            });
        }
        if let Some(inside) = view["inside"].as_str().filter(|_| wanted.selector.is_none()) {
            notes.push(format!("At {width} not the page scrolls but {inside} in it."));
        }
        if let Some(cut) = view["cut"].as_f64() {
            notes.push(format!("At {width} the page is {cut:.0} px high but can't be scrolled (overflow: hidden), so the rest can't be seen."));
        }
        if let (Some(selector), Some(over)) = (&wanted.selector, view["covered"].as_str()) {
            notes.push(format!("At {width}, {selector} is covered by {} in its middle, which is what the screenshot shows there.", cut(over)));
        }
        let matches = view["matches"].as_u64().unwrap_or(0);
        if let Some(selector) = wanted.selector.as_ref().filter(|_| matches > 1) {
            notes.push(format!("{selector} matches {matches} elements; the first that is visible is shown."));
        }
        let wide: Vec<(String, usize)> =
            view["wide"].as_array().into_iter().flatten().filter_map(|w| Some((cut(w.as_str()?), 1))).collect();
        if !wide.is_empty() {
            notes.push(format!("At {width} the page scrolls sideways, as these reach past its right edge:{}", lines(&wide)));
        }
        let now = view["url"].as_str().unwrap_or_default();
        if now != target.url.as_str() {
            notes.push(format!("It is now at {}.", place(now)));
        }
        Ok(Seen { title: cut(view["title"].as_str().unwrap_or_default().trim()), shots, notes })
    }

    /// Does the steps, up to one that can't be done; then why, for the model.
    async fn act(&mut self, all: &[Step]) -> Result<Option<String>, String> {
        for (i, step) in all.iter().enumerate() {
            if let Some(why) = self.do_step(step).await? {
                let left = all.len() - i - 1;
                let rest = if left > 0 { format!(" The {left} after it were left out.") } else { String::new() };
                return Ok(Some(format!("step {} ({}) wasn't done: {}.{rest}", i + 1, cut(&step.to_string()), cut(&why))));
            }
            // A click may lead to another page, which then has to load as the first did.
            self.settle(QUIET_SCROLLED).await?;
            if !self.loaded {
                self.load().await?;
                self.settle(QUIET).await?;
            }
        }
        Ok(None)
    }

    async fn do_step(&mut self, step: &Step) -> Result<Option<String>, String> {
        let find = |kind: &str, target: Option<&str>, text: &str| {
            format!("({})({}, {}, {})", steps::FIND, json!(kind), json!(target), json!(text))
        };
        let problem = |found: &Value| match found.is_object() {
            true => found["problem"].as_str().map(String::from),
            false => Some("the page couldn't be asked about it".into()),
        };
        match step {
            Step::Click(target) | Step::Hover(target) => {
                let click = matches!(step, Step::Click(_));
                let find = find(if click { "click" } else { "hover" }, Some(target), "");
                let mouse = |kind: &str, at: &Value, button: &str| {
                    json!({ "type": kind, "x": at["x"], "y": at["y"], "button": button, "clickCount": u8::from(button == "left") })
                };
                let mut at = Value::Null;
                // The mouse leaving a tooltip or a menu closes it, and what it had pushed down moves
                // away from under the mouse. One that never holds still is clicked where it was last.
                for _ in 0..5 {
                    let found = self.ask(&find).await?;
                    if let Some(why) = problem(&found) {
                        return Ok(Some(why));
                    }
                    if found == at {
                        break;
                    }
                    at = found;
                    self.call("Input.dispatchMouseEvent", mouse("mouseMoved", &at, "none")).await?;
                }
                if click {
                    self.call("Input.dispatchMouseEvent", mouse("mousePressed", &at, "left")).await?;
                    self.call("Input.dispatchMouseEvent", mouse("mouseReleased", &at, "left")).await?;
                }
            }
            Step::Type(text, into) => {
                let found = self.ask(&find("type", into.as_deref(), text)).await?;
                if let Some(why) = problem(&found) {
                    return Ok(Some(why));
                }
                if found["type"] == true {
                    // What the field had is selected, so either puts an end to it.
                    match text.is_empty() {
                        true => self.press(&steps::key("Delete").expect("a key")).await?,
                        false => _ = self.call("Input.insertText", json!({ "text": text })).await?,
                    }
                }
            }
            Step::Press(key) => self.press(key).await?,
            Step::ScrollTo(target) => return Ok(problem(&self.ask(&find("scroll", Some(target), "")).await?)),
            Step::WaitFor(target) => {
                let by = Instant::now() + WAIT_WITHIN;
                while let Some(why) = problem(&self.ask(&find("wait", Some(target), "")).await?) {
                    if Instant::now() >= by {
                        return Ok(Some(format!("after {} s, {why}", WAIT_WITHIN.as_secs())));
                    }
                    let next = Instant::now() + Duration::from_millis(100);
                    while Instant::now() < next {
                        self.step(next).await?;
                    }
                }
            }
        }
        Ok(None)
    }

    async fn press(&mut self, key: &steps::Key) -> Result<(), String> {
        for event in key.events() {
            self.call("Input.dispatchKeyEvent", event).await?;
        }
        Ok(())
    }

    /// Waits for the page to load; false when it takes too long.
    async fn load(&mut self) -> Result<bool, String> {
        let by = Instant::now() + LOAD_WITHIN;
        while !self.loaded {
            if Instant::now() >= by {
                return Ok(false);
            }
            self.step(by).await?;
        }
        Ok(true)
    }

    /// Waits until the page has asked for nothing for this long, and nothing in it moves; false when
    /// it goes on asking.
    async fn settle(&mut self, quiet: Duration) -> Result<bool, String> {
        let by = Instant::now() + QUIET_WITHIN;
        let mut last = Instant::now();
        let done = loop {
            let now = Instant::now();
            if !self.busy.is_empty() {
                last = now;
            }
            if now >= last + quiet {
                break true;
            }
            if now >= by {
                break false;
            }
            self.step(by.min(last + quiet)).await?;
        };
        self.ask(SETTLED).await?;
        Ok(done)
    }
}

/// The window's height at a width, and whether it is a phone's.
fn window(width: u64) -> (u64, bool) {
    if width < PHONE_BELOW { (PHONE_HEIGHT, true) } else { (HEIGHT, false) }
}

/// Whether there is more below what is shown. Parts of a pixel are not.
fn more(view: &Value) -> bool {
    view["total"].as_f64().unwrap_or(0.) - view["seen"].as_f64().unwrap_or(0.) > 1.
}

/// A part of a screenshot (left, top, right, bottom), and its size.
fn crop(png: &[u8], clip: &[f64]) -> Result<(Vec<u8>, String), String> {
    let failed = |e: image::ImageError| format!("The screenshot can't be read: {e}");
    let whole = image::load_from_memory_with_format(png, image::ImageFormat::Png).map_err(failed)?;
    let &[left, top, right, bottom] = clip else { return Err("The element has no place in the page.".into()) };
    let within = |n: f64, most: u32| n.clamp(0., most as f64) as u32;
    let (x, y) = (within(left.floor(), whole.width()), within(top.floor(), whole.height()));
    let (to_x, to_y) = (within(right.ceil(), whole.width()), within(bottom.ceil(), whole.height()));
    if to_x <= x || to_y <= y {
        return Err("The element is outside the window even once scrolled to.".into());
    }
    let mut out = Vec::new();
    let part = whole.crop_imm(x, y, to_x - x, to_y - y);
    part.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png).map_err(failed)?;
    Ok((out, format!("{}x{}", to_x - x, to_y - y)))
}

/// An address as the model knows it: a file of the project by its path.
fn place(url: &str) -> String {
    match url.strip_prefix("http://").and_then(|u| u.strip_prefix(HOST)).and_then(|u| u.strip_prefix('/')) {
        Some(path) => decoded(path),
        None => cut(url),
    }
}

/// The start of a text a page may make as long as it likes, on one line.
fn cut(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match text.char_indices().nth(TEXT) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text,
    }
}

/// What console.error and the like were given, as the console shows it.
fn logged(args: &[Value]) -> String {
    let show = |arg: &Value| -> String {
        let plain = |v: &Value| v.as_str().map_or_else(|| v.to_string(), String::from);
        if let Some(fields) = arg["preview"]["properties"].as_array().filter(|_| arg["subtype"] != "error") {
            let each = |f: &Value| match arg["subtype"] == "array" {
                true => plain(&f["value"]),
                false => format!("{}: {}", plain(&f["name"]), plain(&f["value"])),
            };
            return format!("{{{}}}", fields.iter().map(each).collect::<Vec<_>>().join(", "));
        }
        match (&arg["value"], arg["description"].as_str()) {
            // An error's stack comes with it.
            (Value::Null, Some(about)) => about.lines().next().unwrap_or_default().to_string(),
            (Value::Null, None) => arg["unserializableValue"].as_str().or(arg["type"].as_str()).unwrap_or_default().to_string(),
            (value, _) => plain(value),
        }
    };
    let mut rest = args.iter();
    let mut out = String::new();
    // React has its messages in this form.
    if let Some(format) = args.first().and_then(|a| a["value"].as_str()).filter(|_| args.len() > 1) {
        rest.next();
        let mut parts = format.split('%');
        out.push_str(parts.next().unwrap_or_default());
        while let Some(part) = parts.next() {
            match part.chars().next() {
                Some(kind @ ('s' | 'd' | 'i' | 'f' | 'o' | 'O' | 'c')) if rest.len() > 0 => {
                    let value = rest.next().map(show).unwrap_or_default();
                    // Styles, for the console only.
                    if kind != 'c' {
                        out.push_str(&value);
                    }
                    out.push_str(&part[1..]);
                }
                Some(_) => out.push_str(&format!("%{part}")),
                // %% stands for one, and what follows is text.
                None => out.push_str(&format!("%{}", parts.next().unwrap_or_default())),
            }
        }
    }
    for arg in rest {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&show(arg));
    }
    out
}

/// Why a page didn't open, with what to do about it.
fn not_opened(shown: &str, why: &str) -> String {
    let hint = match why {
        "net::ERR_CONNECTION_REFUSED" => "Nothing answers there. Start the server first, and check its port.",
        "net::ERR_PROXY_CONNECTION_FAILED" => "It leads to the internet, which view_page has no access to.",
        "net::ERR_ABORTED" => "It is a download or has no content, not a page.",
        _ => "",
    };
    format!("{shown} didn't open: {why}. {hint}").trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::{Arc, Mutex};

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("haico-page-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("site/css")).unwrap();
        std::fs::create_dir_all(dir.join("site/my docs")).unwrap();
        std::fs::write(dir.join("site/index.html"), "home").unwrap();
        std::fs::write(dir.join("site/css/site.css"), "h1{}").unwrap();
        std::fs::write(dir.join("site/my docs/index.html"), "docs").unwrap();
        dir.canonicalize().unwrap()
    }

    #[test]
    fn a_page_is_a_file_of_the_project_or_on_this_computer() {
        let root = folder("target");
        let open = |page: &str| target(&root, page).map(|t| (t.url.to_string(), t.shown, t.folder));
        let home = ("http://project.localhost/site/index.html".to_string(), "site/index.html".to_string(), Some("site".to_string()));
        // Elsewhere a backslash is a letter like any other.
        let slashed = if cfg!(windows) { r"site\index.html" } else { "site//index.html" };
        for page in ["site/index.html", "./site/", "site", slashed, "http://project.localhost/site/index.html"] {
            assert_eq!(open(page).as_ref(), Ok(&home), "{page}");
        }
        assert_eq!(open("site/my docs").unwrap().0, "http://project.localhost/site/my%20docs/index.html");
        for page in ["http://localhost:5173/a?b#c", "https://127.0.0.1/", "http://[::1]:80/", "http://app.localhost/"] {
            assert_eq!(open(page).unwrap().1, page);
        }
        for page in [
            "", "https://example.com/", "http://127.0.0.2/", "http://localhost.example.com/", "http://192.168.0.1/", "file:///C:/Windows/win.ini",
            "../other.html", "C:/Windows/win.ini", r"\\server\share\a.html", "//server/share", "missing.html", ".",
        ] {
            assert!(open(page).is_err(), "{page}");
        }
    }

    #[test]
    fn only_the_projects_files_are_served() {
        let root = folder("serve");
        std::fs::write(root.parent().unwrap().join("haico-page-outside.txt"), "secret").unwrap();
        let get = |path: &str| serve(&root, "site", &format!("http://project.localhost{path}"));
        let css = Served::File { kind: "text/css", bytes: b"h1{}".to_vec() };
        assert_eq!(get("/site/css/site.css?v=2"), css);
        // As the site has it once it is at the top of a server.
        assert_eq!(get("/css/site.css"), css);
        assert_eq!(get("/site"), Served::Moved("/site/".into()));
        assert_eq!(get("/site/my%20docs/"), Served::File { kind: "text/html", bytes: b"docs".to_vec() });
        for path in [
            "/nothing.png", "/site/css/", "/..%2fhaico-page-outside.txt", "/site/..%5c..%5chaico-page-outside.txt", "/C:/Windows/win.ini",
            "/%5C%5Cserver%5Cshare%5Ca", "//server/share/a", "/%2f%2fserver/share", "/%2f%5cserver/share", "/a%00b",
        ] {
            assert_eq!(get(path), Served::Missing, "{path}");
        }
    }

    /// A server that answers every request with this, and the paths it was asked for.
    fn server(address: &str, status: &'static str, body: &'static str) -> (u16, Arc<Mutex<Vec<String>>>) {
        let listener = std::net::TcpListener::bind((address, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let log = log.clone();
                // Each on its own: browsers open connections ahead that they send nothing on.
                std::thread::spawn(move || {
                    let mut head = [0; 4096];
                    let n = stream.read(&mut head).unwrap_or(0);
                    let Some(path) = String::from_utf8_lossy(&head[..n]).split(' ').nth(1).map(String::from) else { return };
                    log.lock().unwrap().push(path);
                    let length = body.len();
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status}\r\nContent-Type: text/html\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{body}"
                    );
                });
            }
        });
        (port, asked)
    }

    fn sight(max_image_mb: u64, page_shots: usize) -> files::Sight {
        files::Sight { max_image_mb, page_shots, ..crate::store::Config::default().sight(false) }
    }

    /// The colors the first screenshot has at these points.
    fn colors(out: &Output, points: &[(u32, u32)]) -> Vec<[u8; 3]> {
        let image = image::load_from_memory(&out.images[0].bytes).unwrap().to_rgb8();
        assert_eq!(image.dimensions(), (WIDTH as u32, HEIGHT as u32));
        points.iter().map(|(x, y)| image.get_pixel(*x, *y).0).collect()
    }

    /// The browser tests need a browser, which a build machine may not have.
    fn no_browser() -> bool {
        if !available() {
            eprintln!("skipped: there is no Edge or Chrome here");
        }
        !available()
    }

    const RED: [u8; 3] = [255, 0, 0];
    const GREEN: [u8; 3] = [0, 255, 0];
    const BLUE: [u8; 3] = [0, 0, 255];

    #[tokio::test]
    async fn a_page_of_the_project_is_shown_with_its_files_and_without_the_internet() {
        if no_browser() {
            return;
        }
        let root = folder("shown");
        let (near, asked_near) = server("127.0.0.1", "200 OK", "near");
        // Stands for the internet: any address but the ones let through.
        let (far, asked_far) = server("127.0.0.2", "200 OK", "far");
        std::fs::write(root.join("site/css/site.css"), "body{margin:0;height:2000px} div,canvas{position:absolute;top:0;width:100px;height:100px}").unwrap();
        std::fs::write(root.join("site/blue.js"), "export const color = '#00f'").unwrap();
        let page = r#"<!doctype html><title>Colors</title><link rel="stylesheet" href="/css/site.css">
            <div id="a" style="left:0;background:#f00"></div><div id="b" style="left:100px"></div>
            <div id="c" style="left:200px"></div><canvas id="gl" style="left:300px"></canvas>
            <script type="module">
            import { color } from './blue.js';
            alert('nobody is there to close this');
            b.style.background = color;
            fetch('http://127.0.0.1:NEAR/near').then(() => c.style.background = '#0f0');
            fetch('http://127.0.0.2:FAR/fetched', { mode: 'no-cors' }).then(() => c.style.background = '#000');
            new WebSocket('ws://127.0.0.2:FAR/socket');
            new Image().src = 'http://127.0.0.2:FAR/image';
            const g = gl.getContext('webgl', { preserveDrawingBuffer: true });
            g.clearColor(0, 1, 0, 1);
            g.clear(g.COLOR_BUFFER_BIT);
            </script>"#;
        std::fs::write(root.join("site/index.html"), page.replace("NEAR", &near.to_string()).replace("FAR", &far.to_string())).unwrap();

        let out = call(&root, &json!({ "page": "site/index.html" }), sight(20, 6)).await;
        assert!(!out.error, "{}", out.text);
        assert!(out.text.contains(r#"titled "Colors""#) && out.text.contains("1. 1280x800, screen 1 of 3, from 0 px down"), "{}", out.text);
        assert_eq!(colors(&out, &[(50, 50), (150, 50), (250, 50), (350, 50)]), [RED, BLUE, GREEN, GREEN]);
        assert_eq!(*asked_near.lock().unwrap(), ["/near"]);
        assert!(asked_far.lock().unwrap().is_empty(), "{:?}", asked_far.lock().unwrap());

        let out = call(&root, &json!({ "page": "site" }), sight(0, 6)).await;
        assert!(out.error && out.images.is_empty() && out.text.contains("limit in Haico's settings is 0 MB"), "{}", out.text);
    }

    #[tokio::test]
    async fn a_servers_page_is_shown_and_one_that_does_not_open_says_why() {
        if no_browser() {
            return;
        }
        let root = folder("server");
        let look = async |page: String| call(&root, &json!({ "page": page }), sight(20, 6)).await;
        let (port, _) = server("127.0.0.1", "404 Not Found", "<body style='background:#00f'>");
        // A port nobody has: the one of a listener that is gone.
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let (away, _) = server("127.0.0.1", "200 OK", "<script>location = 'http://example.com/'</script>");
        let (moved, _) = server("127.0.0.1", "200 OK", "<script>if (location.pathname == '/') location = '/next'</script>");
        let (found, refused, left, moved) = tokio::join!(
            look(format!("http://127.0.0.1:{port}/x")),
            look(format!("http://127.0.0.1:{free}/")),
            look(format!("http://127.0.0.1:{away}/")),
            look(format!("http://127.0.0.1:{moved}/")),
        );
        assert!(!found.error && found.text.contains("HTTP 404") && found.text.contains("1. 1280x800, all of the page"), "{}", found.text);
        assert_eq!(colors(&found, &[(640, 400)]), [BLUE]);
        assert!(refused.error && refused.text.contains("Nothing answers there"), "{}", refused.text);
        assert!(left.error && left.images.is_empty() && left.text.contains("no access to the internet"), "{}", left.text);
        assert!(!moved.error && moved.text.contains("It is now at http://127.0.0.1:") && moved.text.contains("/next."), "{}", moved.text);
    }

    #[test]
    fn a_page_is_wanted_as_models_write_it() {
        let widths = |v: Value| wanted(&json!({ "widths": v })).map(|w| w.widths);
        assert_eq!(widths(Value::Null), Ok(vec![1280]));
        assert_eq!(widths(json!([])), Ok(vec![1280]));
        assert_eq!(widths(json!([1280, "390px", 390.0])), Ok(vec![1280, 390]));
        assert_eq!(widths(json!(768)), Ok(vec![768]));
        assert!(widths(json!([100])).unwrap_err().contains("from 240 to 3840"));
        assert!(widths(json!(["wide"])).is_err());
        let all = wanted(&json!({ "full_page": "true", "selector": " #a ", "dark": true })).unwrap();
        assert_eq!(all, Wanted { widths: vec![1280], full: true, selector: Some("#a".into()), dark: true, hosts: vec![], steps: vec![] });
        assert_eq!(wanted(&json!({ "selector": "" })).unwrap().selector, None);
    }

    #[test]
    fn only_whole_names_of_hosts_are_let_through() {
        let read = |v: Value| hosts(&json!({ "hosts": v }));
        assert_eq!(read(Value::Null), Ok(vec![]));
        assert_eq!(read(json!(["", "localhost:3000", "http://127.0.0.1/"])), Ok(vec![]));
        assert_eq!(read(json!("Fonts.Example.com")), Ok(vec!["fonts.example.com".into()]));
        let two = json!(["https://a.example/lib.js", "a.example", "b.example:8443"]);
        assert_eq!(read(two), Ok(vec!["a.example".into(), "b.example".into()]));
        for bad in ["*", "*.example.com", ".example.com", "a.example;*", "a.example,b.example", "<local>", "[2001:db8::1]", "a b", "https://"] {
            assert!(read(json!([bad])).is_err(), "{bad}");
        }
        assert!(read(json!([5, {}])).is_err());
    }

    #[test]
    fn console_messages_read_as_in_the_console() {
        let text = |t: &str| json!({ "type": "string", "value": t });
        assert_eq!(logged(&[text("a"), json!({ "type": "number", "value": 2, "description": "2" })]), "a 2");
        assert_eq!(logged(&[text("%cWarning: %s of 100%% in %s"), text("color:red"), text("x")]), "Warning: x of 100% in %s");
        assert_eq!(logged(&[text("50% off")]), "50% off");
        assert_eq!(logged(&[text("50% off"), text("now")]), "50% off now");
        let object = json!({ "type": "object", "description": "Object", "preview": { "properties": [{ "name": "a", "value": "1" }] } });
        assert_eq!(logged(&[text("got"), object]), "got {a: 1}");
        let error = json!({ "type": "object", "subtype": "error", "description": "Error: no\n    at x.js:1", "preview": { "properties": [] } });
        assert_eq!(logged(&[error]), "Error: no");
        assert_eq!(logged(&[json!({ "type": "undefined" })]), "undefined");
    }

    /// The size of each screenshot, and its color at a point.
    fn shots(out: &Output, x: u32, y: u32) -> Vec<((u32, u32), [u8; 3])> {
        let image = |i: &files::Picture| image::load_from_memory(&i.bytes).unwrap().to_rgb8();
        out.images.iter().map(image).map(|i| (i.dimensions(), i.get_pixel(x, y).0)).collect()
    }

    #[tokio::test]
    async fn what_is_wrong_with_a_page_is_reported() {
        if no_browser() {
            return;
        }
        let root = folder("trouble");
        let page = r#"<!doctype html><meta name="viewport" content="width=device-width"><title>Trouble</title>
            <link rel="stylesheet" href="https://fonts.example.com/inter.css">
            <body style="margin:0"><img src="missing.png">
            <div id="wide" class="a b" style="width:900px;height:50px"><p>within it</p></div>
            <div style="overflow-x:auto"><div id="fine" style="width:2000px">scrolls by itself</div></div>
            <script>
            console.log('not worth a line');
            console.error('%s is not a function', 'x');
            console.warn({ a: 1 });
            alert('hello');
            new WebSocket('wss://live.example.com/');
            document.body.style.background = matchMedia('(prefers-color-scheme: dark)').matches ? '#00f' : '#f00';
            if ('ontouchstart' in window) console.error('has touch');
            throw new Error('late');
            </script>"#;
        std::fs::write(root.join("site/index.html"), page).unwrap();
        let out = call(&root, &json!({ "page": "site", "widths": [1280, 390], "dark": true }), sight(20, 6)).await;
        assert!(!out.error, "{}", out.text);
        assert_eq!(shots(&out, 5, 700), [((1280, 800), BLUE), ((390, 844), BLUE)]);
        for line in [
            "titled \"Trouble\", in dark colors.",
            "\n1. 1280x800, all of the page",
            "\n2. 390x844, as on a phone, all of the page",
            "At 390 the page scrolls sideways, as these reach past its right edge:\n- div#wide (to 900 px)\n",
            "\n- error: x is not a function (site/index.html:8) (2 times)",
            "\n- warning: {a: 1} (site/index.html:9) (2 times)",
            "\n- alert box, closed for you: hello (2 times)",
            "\n- uncaught error: Error: late (site/index.html:14) (2 times)",
            "\n- error: has touch (site/index.html:13)\n",
            "Didn't load:\n- site/missing.png (HTTP 404) (2 times)\n",
            "in `hosts`:\n- fonts.example.com\n- live.example.com",
        ] {
            assert!(out.text.contains(line), "{line:?} is not in:\n{}", out.text);
        }
        for word in ["not worth", "#fine", "At 1280", "favicon", "No errors"] {
            assert!(!out.text.contains(word), "{word:?} is in:\n{}", out.text);
        }

        std::fs::write(root.join("site/index.html"), "<title>Good</title>").unwrap();
        let out = call(&root, &json!({ "page": "site" }), sight(20, 6)).await;
        assert!(out.text.ends_with("No errors in the console, and everything loaded."), "{}", out.text);
    }

    #[tokio::test]
    async fn a_page_reaches_the_hosts_it_was_allowed_and_no_others() {
        if no_browser() {
            return;
        }
        let root = folder("hosts");
        // Two addresses that are not let through by themselves, as in the internet test.
        let (named, asked_named) = server("127.0.0.2", "200 OK", "x");
        let (other, asked_other) = server("127.0.0.3", "200 OK", "x");
        let page = "<script>fetch('http://127.0.0.2:NAMED/a'); fetch('http://127.0.0.3:OTHER/b')</script>";
        std::fs::write(root.join("site/index.html"), page.replace("NAMED", &named.to_string()).replace("OTHER", &other.to_string())).unwrap();
        let out = call(&root, &json!({ "page": "site", "hosts": ["127.0.0.2"] }), sight(20, 6)).await;
        assert_eq!(*asked_named.lock().unwrap(), ["/a"], "{}", out.text);
        assert!(asked_other.lock().unwrap().is_empty() && out.text.contains("in `hosts`:\n- 127.0.0.3"), "{}", out.text);
        assert!(!out.text.contains("127.0.0.2"), "{}", out.text);
    }

    #[tokio::test]
    async fn a_long_page_is_shown_screen_by_screen_as_far_as_the_user_allows() {
        if no_browser() {
            return;
        }
        let root = folder("long");
        // Green once it has been scrolled to, as pages have their sections appear.
        let sections = r#"<div></div><div></div><div></div>
            <script>
            const seen = new IntersectionObserver(all => all.forEach(e => e.isIntersecting && (e.target.style.opacity = 1)), { threshold: 0.5 });
            document.querySelectorAll('div').forEach(d => seen.observe(d));
            </script>"#;
        let style = "html{scroll-behavior:smooth} body{margin:0} div{height:800px;background:#0f0;opacity:0;transition:opacity .3s}";
        std::fs::write(root.join("site/index.html"), format!("<!doctype html><style>{style}</style>{sections}")).unwrap();
        let app = format!("<!doctype html><style>{style} html,body{{height:100%}} main{{height:100%;overflow-y:auto;scroll-behavior:smooth}}</style><main>{sections}</main>");
        std::fs::write(root.join("site/app.html"), app).unwrap();
        std::fs::write(root.join("site/locked.html"), format!("<!doctype html><style>{style} body{{overflow:hidden}}</style>{sections}")).unwrap();

        let look = async |args: Value, most: usize| call(&root, &args, sight(20, most)).await;
        let (all, app, some, two, first, locked) = tokio::join!(
            look(json!({ "page": "site", "full_page": true }), 6),
            look(json!({ "page": "site/app.html", "full_page": true }), 6),
            look(json!({ "page": "site", "full_page": true }), 2),
            look(json!({ "page": "site", "full_page": true, "widths": [1280, 700, 390] }), 2),
            look(json!({ "page": "site" }), 6),
            look(json!({ "page": "site/locked.html", "full_page": true }), 6),
        );
        assert_eq!(shots(&all, 600, 400), [((1280, 800), GREEN); 3], "{}", all.text);
        assert!(all.text.contains("\n3. 1280x800, screen 3 of 3, from 1600 px down"), "{}", all.text);
        assert_eq!(shots(&app, 600, 400), [((1280, 800), GREEN); 3], "{}", app.text);
        assert!(app.text.contains("not the page scrolls but main in it"), "{}", app.text);
        assert_eq!(some.images.len(), 2);
        assert!(some.text.contains("At 1280, 1 of 3 screens are left out: the user's settings allow 2 screenshots"), "{}", some.text);
        assert_eq!(two.images.len(), 2);
        assert!(two.text.contains("Not shown at 390: the user's settings allow 2 screenshots"), "{}", two.text);
        assert_eq!(first.images.len(), 1);
        assert!(first.text.contains("At 1280 there is more of it, 2 of 3 screens; set full_page"), "{}", first.text);
        assert_eq!(locked.images.len(), 1);
        assert!(locked.text.contains("is 2400 px high but can't be scrolled"), "{}", locked.text);
    }

    #[tokio::test]
    async fn a_page_is_used_before_it_is_shown() {
        if no_browser() {
            return;
        }
        let root = folder("steps");
        let page = r##"<!doctype html><meta name="viewport" content="width=device-width"><title>Form</title>
            <style>body{margin:0} nav{display:none;height:100px;background:#0f0} nav.open{display:block} #far{margin-top:3000px}
            #under{position:absolute;top:300px} #over{position:absolute;top:280px;width:300px;height:80px;background:#ddd}
            #tip{display:none} #hint:hover + #tip{display:block} @media (min-width:600px){#menu{display:none}}</style>
            <nav></nav><button id="menu" onclick="document.querySelector('nav').classList.toggle('open')">Menu</button>
            <form onsubmit="event.preventDefault(); console.warn('sent', name.value, size.value, day.value, ok.checked);
                setTimeout(() => document.body.insertAdjacentHTML('beforeend', '<p class=done>Thanks</p>'), 400)">
            <input id="name" value="old"><select id="size"><option value="s">Small</option><option value="l">Large</option></select>
            <input id="day" type="date"><label><input id="ok" type="checkbox"> I agree</label><button type="button" disabled id="off">Off</button><button>Send</button></form>
            <span id="hint">?</span><b id="tip">tip</b><button id="under">Under</button><div id="over"></div>
            <a href="next.html">Next page</a><a href="http://project.localhost/site/next.html" target="_blank" id="tab">Tab</a><p id="far">far</p>
            <script>onkeydown = e => { if (e.ctrlKey) console.warn('keys', e.key, e.keyCode) }</script>"##;
        std::fs::write(root.join("site/index.html"), page).unwrap();
        std::fs::write(root.join("site/next.html"), "<title>Next</title><body style='background:#00f'>").unwrap();
        let look = async |steps: Value, widths: Value| {
            call(&root, &json!({ "page": "site", "steps": steps, "widths": widths }), sight(20, 6)).await
        };
        let fill = json!([
            { "type": "Ann", "into": "#name" }, { "type": "large", "into": "#size" }, { "type": "2026-12-31", "into": "#day" }, { "click": "I agree" },
            { "press": "Ctrl+K" }, { "click": "#name" }, { "press": "Enter" }, { "wait_for": ".done" }
        ]);
        let wide = || json!([1280]);
        let (menu, form, next, far, tab) = tokio::join!(
            look(json!([{ "click": "Menu" }]), json!([390, 1280])),
            look(fill, wide()),
            look(json!([{ "click": "next page" }]), wide()),
            look(json!([{ "scroll_to": "#far" }]), wide()),
            look(json!([{ "hover": "#hint" }, { "wait_for": "#tip" }, { "click": "#tab" }]), wide()),
        );
        // It opened where there is one, and the other width says why not.
        assert_eq!(shots(&menu, 5, 5).iter().map(|s| s.1).collect::<Vec<_>>(), [GREEN, [255; 3]], "{}", menu.text);
        assert!(menu.text.contains("\nSteps: click Menu.\n"), "{}", menu.text);
        assert!(menu.text.contains("At 1280, step 1 (click Menu) wasn't done: ") && !menu.text.contains("At 390, step"), "{}", menu.text);
        assert!(form.text.contains("- warning: sent Ann l 2026-12-31 true ") && form.text.contains("- warning: keys k 75 "), "{}", form.text);
        assert!(!form.text.contains("wasn't done"), "{}", form.text);
        assert!(next.text.contains("titled \"Next\"") && next.text.contains("It is now at site/next.html."), "{}", next.text);
        assert_eq!(colors(&next, &[(640, 400)]), [BLUE]);
        assert!(far.text.contains("1. 1280x800, from ") && !far.text.contains("all of the page"), "{}", far.text);
        assert!(tab.text.contains("a new tab was opened, which is not shown: site/next.html") && !tab.text.contains("wasn't done"), "{}", tab.text);

        let failing = [
            (json!([{ "click": "#under" }, { "click": "#off" }]), "#under is covered by div#over, so a user can't reach it. The 1 after it were left out."),
            (json!([{ "click": "#off" }]), "#off is disabled"),
            (json!([{ "click": "#nowhere" }]), "nothing matches #nowhere"),
            (json!([{ "type": "x" }]), "no field has the focus"),
            (json!([{ "type": "x", "into": "#ok" }]), "#ok is a checkbox input"),
            (json!([{ "type": "Huge", "into": "#size" }]), "#size has no option Huge"),
        ];
        assert_eq!(menu.images.len(), 2, "one that wasn't done still shows the page");
        // All in one page, which none of them changes: loading it anew takes a second each time.
        let browser = Browser::start(browser::turn().await, &[]).await.unwrap();
        let mut tab = Tab::new(browser, root.clone(), "site".into(), Vec::new());
        tab.look_all(&target(&root, "site").unwrap(), &wanted(&json!({})).unwrap(), 6).await.unwrap();
        for (steps, why) in failing {
            let told = tab.act(&steps::read(&json!({ "steps": steps })).unwrap()).await.unwrap().unwrap_or_default();
            assert!(told.contains(why), "{why:?} is not in {told:?}");
        }
        let under = wanted(&json!({ "selector": "#under" })).unwrap();
        let seen = tab.look_all(&target(&root, "site").unwrap(), &under, 6).await.unwrap();
        assert!(seen[0].notes[0].contains("#under is covered by div#over in its middle"), "{:?}", seen[0].notes);
        tab.browser.close().await;
    }

    #[tokio::test]
    async fn a_click_lands_where_a_phone_has_zoomed_out() {
        if no_browser() {
            return;
        }
        let root = folder("zoomed");
        let page = r#"<!doctype html><meta name="viewport" content="width=device-width"><style>body{margin:0} div{height:50px;width:900px}
            button{position:absolute;left:700px;top:600px;width:60px;height:30px}</style><div></div>
            <button onclick="document.body.style.background='#0f0'">Go</button>"#;
        std::fs::write(root.join("site/index.html"), page).unwrap();
        let out = call(&root, &json!({ "page": "site", "widths": [390], "steps": [{ "click": "Go" }] }), sight(20, 6)).await;
        assert_eq!(shots(&out, 5, 5), [((390, 844), GREEN)], "{}", out.text);
    }

    #[tokio::test]
    async fn one_element_can_be_shown() {
        if no_browser() {
            return;
        }
        let root = folder("element");
        let page = r#"<!doctype html><meta name="viewport" content="width=device-width"><style>body{margin:0}
            .b{position:relative;left:20px;width:200px;height:100px;background:#00f} #tall{height:1500px;background:#0f0}
            @media (max-width:500px){.b{display:none}}</style>
            <div style="height:3000px"></div><div class="b"></div><div class="b"></div><div id="tall"></div>"#;
        std::fs::write(root.join("site/index.html"), page).unwrap();
        let look = async |selector: &str, full: bool| {
            let args = json!({ "page": "site", "selector": selector, "full_page": full, "widths": [1280, 390] });
            call(&root, &args, sight(20, 6)).await
        };
        let (one, tall, none, bad) = tokio::join!(look(".b", false), look("#tall", true), look("#none", false), look("a[", false));
        assert_eq!(shots(&one, 0, 0), [((200, 100), BLUE)], "{}", one.text);
        for line in ["1. .b at 1280 wide, 200x100 px", "No screenshot at 390: what .b matches is not visible.", ".b matches 2 elements"] {
            assert!(one.text.contains(line), "{line:?} is not in:\n{}", one.text);
        }
        assert!(!one.text.contains("covered") && !tall.text.contains("covered"), "{}\n{}", one.text, tall.text);
        assert!(shots(&tall, 5, 5).iter().all(|(_, color)| *color == GREEN), "{}", tall.text);
        assert!(tall.text.contains("1. #tall at 1280 wide, screen 1 of 2, from 0 px down"), "{}", tall.text);
        assert!(none.error && none.text.contains("nothing matches #none"), "{}", none.text);
        assert!(bad.error && bad.text.contains("a[ is not a valid CSS selector"), "{}", bad.text);
    }

    #[tokio::test]
    async fn a_call_that_is_stopped_leaves_nothing_behind() {
        if no_browser() {
            return;
        }
        let root = folder("stopped");
        std::fs::write(root.join("site/index.html"), "<script>for (;;);</script>").unwrap();
        let mine = format!("{}-", std::process::id());
        let profiles = || -> HashSet<PathBuf> {
            let all = std::fs::read_dir(browser::profiles(browser::find().unwrap())).into_iter().flatten().flatten();
            all.filter(|e| e.file_name().to_string_lossy().starts_with(&mine)).map(|e| e.path()).collect()
        };
        let browser = Browser::start(browser::turn().await, &[]).await.unwrap();
        let with_it = profiles();
        assert!(!with_it.is_empty());
        let mut tab = Tab::new(browser, root.clone(), "site".into(), Vec::new());
        let page = target(&root, "site").unwrap();
        // As Stop does: the turn's task, and this future with it, is dropped.
        assert!(tokio::time::timeout(Duration::from_secs(2), tab.look_all(&page, &wanted(&json!({})).unwrap(), 6)).await.is_err());
        drop(tab);
        // On Windows its folder can go only once no process of the browser holds a file in it; elsewhere
        // `browser.rs` has a test that looks at the processes. The other tests'
        // browsers come and go meanwhile, but none of them for this long.
        let by = Instant::now() + Duration::from_secs(20);
        while with_it.iter().any(|p| p.exists()) {
            assert!(Instant::now() < by, "{:?}", profiles());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}
