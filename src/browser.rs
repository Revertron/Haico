//! A browser of the app's own, for `view_page` (`page.rs`): the Edge or Chrome that is installed,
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
const INSTALLED: [(&str, &str); 6] = [
    ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
    ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe"),
    ("LOCALAPPDATA", "Microsoft/Edge/Application/msedge.exe"),
    ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
    ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
    ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
];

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

/// The browser on this machine, looked for once.
pub fn find() -> Option<&'static Path> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    let look = || {
        let paths = INSTALLED.iter().filter_map(|(root, rest)| Some(PathBuf::from(std::env::var_os(root)?).join(rest)));
        paths.into_iter().find(|p| p.is_file())
    };
    FOUND.get_or_init(look).as_deref()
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
    args.push("about:blank".into());
    args
}

/// A profile folder, deleted when it is dropped.
struct Profile(PathBuf);

impl Profile {
    fn new() -> Result<Self, String> {
        static LAST: AtomicU64 = AtomicU64::new(0);
        let all = std::env::temp_dir().join("haico_view_page");
        sweep(&all);
        let dir = all.join(format!("{}-{}", std::process::id(), LAST.fetch_add(1, Ordering::Relaxed)));
        // One left by an app that had the same process id would bring its port file along.
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|e| format!("Can't make a folder for the browser in {}: {e}", all.display()))?;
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
        let program = find().ok_or("There is neither Edge nor Chrome on this computer, and view_page needs one of them.")?;
        let profile = Profile::new()?;
        let child = tokio::process::Command::new(program)
            .args(arguments(&profile.0, hosts))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to start {}: {e}", program.display()))?;
        crate::shell::contain(&child);
        let tree = KillTreeOnDrop::new(&child);
        let (port, path) = listening(&profile.0).await?;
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
