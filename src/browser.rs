//! A browser of the app's own, for `view_page` (`page.rs`): the Edge, Chrome or Chromium that is installed,
//! with no window and an empty profile, spoken to over the DevTools protocol. One is started for
//! every call and gone after it, so nothing is carried from one page to the next.

use crate::command::KillTreeOnDrop;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};
use tokio::net::TcpStream;
use tokio::process::Child;
use tokio::sync::{Semaphore, SemaphorePermit};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;

/// Where they are installed, under the folder an environment variable names. Edge comes with Windows.
#[cfg(windows)]
const INSTALLED: [(&str, &str); 6] = [
    ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
    ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe"),
    ("LOCALAPPDATA", "Microsoft/Edge/Application/msedge.exe"),
    ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
    ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
    ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
];

/// What they are called on Linux. Chromium comes last, since on Ubuntu it is a snap, which starts slowly.
#[cfg(unix)]
const NAMES: [&str; 6] =
    ["google-chrome-stable", "google-chrome", "microsoft-edge-stable", "microsoft-edge", "chromium", "chromium-browser"];

#[cfg(windows)]
const NONE_HERE: &str = "There is neither Edge nor Chrome on this computer, and view_page needs one of them.";
#[cfg(unix)]
const NONE_HERE: &str = "There is no Chrome, Edge or Chromium on this computer, and view_page needs one of them.";

/// How many browsers run at a time, whichever chats and sub-agents want them; the others wait. Each
/// is half a dozen processes, and with a dozen starting at once, killing a command took over two
/// seconds, so that Stop came too late for it.
const AT_ONCE: usize = 2;

/// How long the browser gets to start; it takes under half a second.
const START_WITHIN: Duration = Duration::from_secs(15);
/// How long it gets to close by itself before it is killed.
const CLOSE_WITHIN: Duration = Duration::from_secs(3);
/// The file in the profile where the browser writes the port it listens on, and its address there.
const PORT_FILE: &str = "DevToolsActivePort";
/// The file in the profile that gets what the browser prints.
const PRINTED: &str = "haico_stderr.txt";
/// How much of that a failure tells the model, in characters.
const PRINTED_SHOWN: usize = 600;

/// The browser on this machine, looked for once.
pub fn find() -> Option<&'static Path> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND.get_or_init(look).as_deref()
}

#[cfg(windows)]
fn look() -> Option<PathBuf> {
    let paths = INSTALLED.iter().filter_map(|(root, rest)| Some(PathBuf::from(std::env::var_os(root)?).join(rest)));
    paths.into_iter().find(|p| p.is_file())
}

#[cfg(unix)]
fn look() -> Option<PathBuf> {
    // Not every session has the snaps on its PATH.
    let snap = PathBuf::from("/snap/bin/chromium");
    NAMES.iter().filter_map(|name| crate::shell::find_on_path(name)).chain([snap]).find(|p| p.is_file() && !is_stub(p))
}

/// Ubuntu's `chromium-browser` is a script that starts the snap, or, without one, only says how to
/// get it: view_page would be offered and fail every time.
#[cfg(unix)]
fn is_stub(program: &Path) -> bool {
    use std::io::Read as _;
    let mut start = Vec::new();
    let read = std::fs::File::open(program).and_then(|f| f.take(4096).read_to_end(&mut start));
    read.is_ok() && start.starts_with(b"#!") && String::from_utf8_lossy(&start).contains("/snap/bin/")
}

/// The folder the profiles of this browser are made in.
#[cfg(windows)]
pub fn profiles(_: &Path) -> PathBuf {
    std::env::temp_dir().join("haico_view_page")
}

/// The folder the profiles of this browser are made in. A snap has a /tmp of its own, where the port
/// it writes down would never be found, and may not open hidden folders; this one it shares. In
/// /tmp each user needs their own, or only the first could make profiles.
#[cfg(unix)]
pub fn profiles(program: &Path) -> PathBuf {
    let is_snap = program.canonicalize().is_ok_and(|p| p.file_name().is_some_and(|name| name == "snap"));
    match std::env::var_os("HOME") {
        Some(home) if is_snap => PathBuf::from(home).join("snap/chromium/common/haico_view_page"),
        _ => std::env::temp_dir().join(format!("haico_view_page-{}", unsafe { libc::getuid() })),
    }
}

/// Makes a folder, on Linux one that nobody else can look into: whoever knows the address in the port
/// file can use the browser.
fn make_private(dir: &Path) -> std::io::Result<()> {
    let mut folder = std::fs::DirBuilder::new();
    folder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut folder, 0o700);
    folder.create(dir)
}

/// Leave to run a browser, held for as long as it does.
pub struct Turn(#[expect(dead_code, reason = "held, not read")] SemaphorePermit<'static>);

/// Waits until there is room for another browser.
pub async fn turn() -> Turn {
    static ROOM: Semaphore = Semaphore::const_new(AT_ONCE);
    Turn(ROOM.acquire().await.expect("never closed"))
}

/// `hosts` are the ones on the internet it may reach, which have to be plain names: the list has a
/// syntax of its own.
fn arguments(profile: &Path, hosts: &[String]) -> Vec<String> {
    let mut args: Vec<String> = [
        "--headless",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-sync",
        "--hide-scrollbars",
        "--mute-audio",
        // With the GPU, a screenshot took 0.7 to 0.9 s, and without it 0.03 to 0.14 s.
        "--disable-gpu",
        // Everything goes to a proxy that isn't there, except to this computer: a page of the model's
        // making could otherwise send the project's files anywhere.
        "--proxy-server=http://127.0.0.1:9",
        // WebRTC goes around proxies unless it is told not to.
        "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
        // They keep a page of the project from an API on localhost: it isn't served from there.
        "--disable-features=LocalNetworkAccessChecks,LocalNetworkAccessChecksWebSockets",
    ]
    .map(String::from)
    .to_vec();
    // `<-loopback>` takes away the exception for all of 127.0.0.0/8 that there is by default.
    let direct: String = hosts.iter().map(|h| format!(";{h}")).collect();
    args.push(format!("--proxy-bypass-list=<-loopback>;localhost;*.localhost;127.0.0.1;[::1]{direct}"));
    args.push(format!("--user-data-dir={}", profile.display()));
    // Without the GPU, WebGL is drawn by the processor. On Windows that needs no asking; elsewhere what
    // it drew stayed blank. "Unsafe" is about pages of strangers: this is the model's own.
    #[cfg(unix)]
    args.push("--enable-unsafe-swiftshader".into());
    args.push("about:blank".into());
    args
}

/// A profile folder, deleted when it is dropped.
struct Profile(PathBuf);

impl Profile {
    fn new(all: &Path) -> Result<Self, String> {
        static LAST: AtomicU64 = AtomicU64::new(0);
        sweep(all);
        let dir = all.join(format!("{}-{}", std::process::id(), LAST.fetch_add(1, Ordering::Relaxed)));
        // One left by an app that had the same process id would bring its port file along.
        let _ = std::fs::remove_dir_all(&dir);
        make_private(&dir).map_err(|e| format!("Can't make a folder for the browser in {}: {e}", all.display()))?;
        Ok(Profile(dir))
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        let dir = std::mem::take(&mut self.0);
        // On a thread: the browser's processes hold its files for a moment after they are killed.
        std::thread::spawn(move || {
            for _ in 0..50 {
                match std::fs::remove_dir_all(&dir) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => std::thread::sleep(Duration::from_millis(100)),
                    _ => return,
                }
            }
        });
    }
}

/// Deletes the profiles of calls that the app exited in the middle of. By age, since another Haico
/// may be using its own; no call takes an hour.
fn sweep(all: &Path) {
    let old = |e: &std::fs::DirEntry| {
        let modified = e.metadata().and_then(|m| m.modified()).ok();
        modified.and_then(|m| SystemTime::now().duration_since(m).ok()).is_some_and(|age| age > Duration::from_secs(3600))
    };
    for left in std::fs::read_dir(all).into_iter().flatten().flatten().filter(old) {
        let _ = std::fs::remove_dir_all(left.path());
    }
}

/// A running browser. Dropping it kills it, which is what Stop does. The order of the fields is the
/// order they go in: the profile can be deleted once the processes are gone.
pub struct Browser {
    socket: WebSocketStream<TcpStream>,
    last_id: u64,
    tree: KillTreeOnDrop,
    child: Child,
    _profile: Profile,
    _turn: Turn,
}

impl Browser {
    pub async fn start(turn: Turn, hosts: &[String]) -> Result<Self, String> {
        Self::start_program(find().ok_or(NONE_HERE)?, turn, hosts).await
    }

    async fn start_program(program: &Path, turn: Turn, hosts: &[String]) -> Result<Self, String> {
        let failed = |e: std::io::Error| format!("Failed to start {}: {e}", program.display());
        let profile = Profile::new(&profiles(program))?;
        let printed = std::fs::File::create(profile.0.join(PRINTED)).map_err(failed)?;
        let mut command = tokio::process::Command::new(program);
        command
            .args(arguments(&profile.0, hosts))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(printed);
        // `KillTreeOnDrop` ends the group. It only asks, though, and the browser itself may be stuck.
        #[cfg(unix)]
        command.process_group(0).kill_on_drop(true);
        let mut child = command.spawn().map_err(failed)?;
        crate::shell::contain(&child);
        let tree = KillTreeOnDrop::new(&child);
        let (port, path) = tokio::select! {
            found = listening(&profile.0) => found?,
            // Without its sandbox, say, which some Linux systems don't let it have.
            _ = child.wait() => return Err(quit(program, &profile.0)),
        };
        let failed = |e: &dyn std::fmt::Display| format!("Can't connect to the browser: {e}");
        let stream = TcpStream::connect(("127.0.0.1", port)).await.map_err(|e| failed(&e))?;
        let url = format!("ws://127.0.0.1:{port}{path}");
        let (socket, _) = tokio_tungstenite::client_async(url, stream).await.map_err(|e| failed(&e))?;
        Ok(Browser { socket, last_id: 0, tree, child, _profile: profile, _turn: turn })
    }

    /// Sends a command, to one tab or to the browser itself, and gives the id its answer will have.
    pub async fn send(&mut self, session: Option<&str>, method: &str, params: Value) -> Result<u64, String> {
        self.last_id += 1;
        let mut command = json!({ "id": self.last_id, "method": method, "params": params });
        if let Some(session) = session {
            command["sessionId"] = json!(session);
        }
        self.socket.send(Message::text(command.to_string())).await.map_err(|e| gone(&e))?;
        Ok(self.last_id)
    }

    /// The next answer or event. Nothing is lost when this is dropped before there is one.
    pub async fn next(&mut self) -> Result<Value, String> {
        loop {
            match self.socket.next().await {
                Some(Ok(Message::Text(text))) => return serde_json::from_str(&text).map_err(|e| gone(&e)),
                Some(Ok(Message::Close(_))) | None => return Err(gone(&"it closed")),
                Some(Ok(_)) => {}
                Some(Err(e)) => return Err(gone(&e)),
            }
        }
    }

    /// Lets it exit by itself, which leaves nothing holding the profile's files.
    pub async fn close(mut self) {
        let _ = self.send(None, "Browser.close", json!({})).await;
        // Read on, or its answer could keep it from exiting.
        let exited = async {
            while self.next().await.is_ok() {}
            self.child.wait().await
        };
        if let Ok(Ok(_)) = tokio::time::timeout(CLOSE_WITHIN, exited).await {
            // The pid may belong to another process from now on.
            self.tree.disarm();
        }
    }
}

fn gone(why: &dyn std::fmt::Display) -> String {
    format!("Lost the browser: {why}")
}

/// Why the browser has exited at once, in its own words. A crash's comes with a stack, whose lines
/// begin with a #.
fn quit(program: &Path, profile: &Path) -> String {
    let printed = std::fs::read(profile.join(PRINTED)).unwrap_or_default();
    let printed = String::from_utf8_lossy(&printed);
    let lines: Vec<&str> = printed.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let said: String = lines.join("\n").chars().take(PRINTED_SHOWN).collect();
    let said = if said.is_empty() { "It didn't say why.".into() } else { format!("It said:\n{said}") };
    format!("The browser, {}, quit as soon as it was started. {said}", program.display())
}

/// The port the browser listens on and the path to connect to, once it has written them down.
async fn listening(profile: &Path) -> Result<(u16, String), String> {
    let started = Instant::now();
    let file = profile.join(PORT_FILE);
    while started.elapsed() < START_WITHIN {
        // Read in the middle of being written, it has no second line yet, or a part of one.
        if let Ok(text) = std::fs::read_to_string(&file)
            && let Some((port, path)) = text.trim_end().split_once('\n')
            && let Ok(port) = port.trim().parse()
            && path.trim().len() > "/devtools/browser/".len() + 30
        {
            return Ok((port, path.trim().to_string()));
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    Err(format!(
        "The browser didn't open its DevTools port within {} s. A policy on this computer may not allow remote debugging.",
        START_WITHIN.as_secs()
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    #[test]
    fn ubuntus_stand_in_is_not_a_browser() {
        let dir = std::env::temp_dir().join(format!("haico-browser-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let is_stub_with = |text: &str| {
            std::fs::write(dir.join("chromium-browser"), text).unwrap();
            is_stub(&dir.join("chromium-browser"))
        };
        assert!(is_stub_with("#!/bin/sh\nif ! [ -x /snap/bin/chromium ]; then exit 1; fi\nexec /snap/bin/chromium \"$@\"\n"));
        assert!(!is_stub_with("#!/bin/sh\nexec /usr/lib/chromium/chromium \"$@\"\n"));
        assert!(!is_stub_with("\x7fELF /snap/bin/"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn one_that_quits_at_once_says_why() {
        let started = Instant::now();
        // It knows none of the arguments.
        let why = Browser::start_program(Path::new("/bin/ls"), turn().await, &[]).await.err().unwrap();
        assert!(why.contains("/bin/ls, quit as soon as it was started. It said:") && why.contains("--headless"), "{why}");
        assert!(started.elapsed() < START_WITHIN, "it waited for the port all the same");
    }

    /// The processes of a group, and those that name `profile`: the crash handler leaves the group.
    fn processes(group: u32, profile: &str) -> Vec<String> {
        let all = std::fs::read_dir("/proc").unwrap().flatten().filter_map(|e| {
            let stat = std::fs::read_to_string(e.path().join("stat")).ok()?;
            let line = String::from_utf8_lossy(&std::fs::read(e.path().join("cmdline")).ok()?).replace('\0', " ");
            let fields: Vec<&str> = stat.rsplit_once(") ")?.1.split(' ').collect();
            // One that has exited, and only waits for its parent to ask, is no longer there.
            let is_ours = fields[0] != "Z" && (fields[2] == group.to_string() || line.contains(profile));
            is_ours.then(|| format!("{} {line}", e.file_name().display()))
        });
        all.collect()
    }

    #[tokio::test]
    async fn dropping_it_ends_all_its_processes() {
        if find().is_none() {
            eprintln!("skipped: there is no browser here");
            return;
        }
        for closed in [false, true] {
            let mut browser = Browser::start(turn().await, &[]).await.unwrap();
            let (group, profile) = (browser.child.id().unwrap(), browser._profile.0.clone());
            assert_eq!(profile.metadata().unwrap().permissions().mode() & 0o777, 0o700);
            // A page that never gives its process back.
            let page = json!({ "url": "data:text/html,<script>for(;;);</script>" });
            browser.send(None, "Target.createTarget", page).await.unwrap();
            tokio::time::sleep(Duration::from_millis(500)).await;
            assert!(processes(group, profile.to_str().unwrap()).len() > 2);
            if closed { browser.close().await } else { drop(browser) }
            let by = Instant::now() + Duration::from_secs(10);
            while !processes(group, profile.to_str().unwrap()).is_empty() || profile.exists() {
                assert!(Instant::now() < by, "closed: {closed}, {:?}", processes(group, profile.to_str().unwrap()));
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }
}
