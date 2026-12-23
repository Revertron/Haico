//! A project's shell commands: `run_command`, and the background jobs `run_background`,
//! `background_output` and `background_stop`. Adapted from haico's `tools/shell.rs`; its
//! cargo-output condensing and library notes are not carried over.

use crate::shell::Shell;
use crate::tools::Output;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Seconds a command may run when the model gives no timeout, and the most it may ask for.
const DEFAULT_TIMEOUT: u64 = 120;
const MAX_TIMEOUT: u64 = 3600;

/// What one finished command may hand back to the model. Anything longer is cut in the middle
/// rather than at the end (`truncate_middle`).
const MAX_OUTPUT: usize = 30000;

/// How much of a running command's output is held, per stream. Over thirty times what the
/// model is shown, so the head-and-tail cut at the end still works from plenty; unbounded, a
/// chatty command left to run for its whole hour held everything it ever printed.
const RUN_OUTPUT_CAP: usize = 512 * 1024;

/// Where each line of output goes as it arrives: the tool card, while the command runs.
pub type Echo = Arc<dyn Fn(String) + Send + Sync>;

pub const NAME: &str = "run_command";

const DESCRIPTION: &str = "Run a shell command in the project: building, testing, running scripts, git. $shell_syntax \
The command starts in the project folder; pass cwd (relative to the project folder) to run it in a subfolder instead \
of a leading \"cd\". Quote paths with spaces. Timeout: 120s default, 3600s max; on timeout the command and everything \
it spawned are killed. The command gets no input, so anything that prompts fails: pass flags such as --yes instead. \
Never end a command with & to background it: the call waits for the command to finish. Prefer list_dir, glob, grep \
and read_file over ls, find, grep and cat.";

pub fn definition(shell: &Result<Shell, String>) -> Value {
    let note = shell.as_ref().map(Shell::syntax_note).unwrap_or("");
    json!({
        "type": "function",
        "function": {
            "name": NAME,
            "description": DESCRIPTION.replace("$shell_syntax", note),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "The shell command to execute" },
                    "cwd": { "type": "string", "description": "The folder to run it in, relative to the project folder (default: the project folder)" },
                    "timeout": { "type": "integer", "description": "Timeout in seconds (default 120, max 3600)" }
                },
                "required": ["command"]
            }
        }
    })
}

/// The folder a call runs in, as the file tools would resolve it; refused outside the project.
pub fn working_dir(root: &Path, args: &Value) -> Result<std::path::PathBuf, String> {
    let real_root = root.canonicalize().map_err(|e| format!("The project folder {} can't be opened: {e}", root.display()))?;
    let dir = match args["cwd"].as_str().map(str::trim).filter(|c| !c.is_empty()) {
        None => real_root,
        Some(cwd) => {
            let (dir, shown) = crate::files::resolve(&real_root, cwd)?;
            if !dir.is_dir() {
                return Err(format!("Working folder not found: {shown}"));
            }
            dir
        }
    };
    Ok(without_verbatim_prefix(dir))
}

/// `C:\x` for a canonicalized `\\?\C:\x`: cmd.exe can't take a `\\?\` path as its current
/// folder ("UNC paths are not supported") and falls back to the Windows folder, so a command
/// meant for the project would run in C:\Windows.
fn without_verbatim_prefix(path: std::path::PathBuf) -> std::path::PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => rest.into(),
        _ => path,
    }
}

/// A call's command started, as both run_command and run_background need it: refused in cmd
/// when it chains with `;`, no stdin, its output piped, in its working folder, and inside the
/// app's job object. `Err` is what the call answers instead. haico built the two each their
/// own way, and a fix to one could miss the other.
fn spawn(shell: &Result<Shell, String>, root: &Path, args: &Value, tool: &str) -> Result<tokio::process::Child, String> {
    let shell = shell.as_ref().map_err(Clone::clone)?;
    let Some(command) = args["command"].as_str().filter(|c| !c.trim().is_empty()) else {
        return Err(format!("{tool} needs a `command`."));
    };
    if *shell == Shell::Cmd && chains_with_semicolon(command) {
        return Err(SEMICOLON_REFUSAL.into());
    }
    let dir = working_dir(root, args)?;
    let mut builder = shell.command(command);
    builder
        // No stdin: nobody can answer a prompt, so a command that asks reads EOF and fails at
        // once instead of waiting out its timeout.
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .current_dir(&dir);
    // A process-group leader, so a timeout can signal the whole group. Windows gets the same
    // effect from taskkill /T instead.
    #[cfg(not(windows))]
    builder.process_group(0);
    let child = builder.spawn().map_err(|e| format!("Failed to start the command: {e}"))?;
    crate::shell::contain(&child);
    Ok(child)
}

pub async fn run(shell: &Result<Shell, String>, root: &Path, args: &Value, echo: Option<Echo>) -> Output {
    let timeout = args["timeout"].as_u64().unwrap_or(DEFAULT_TIMEOUT).clamp(1, MAX_TIMEOUT);
    if let (Ok(shell), Some(command)) = (shell, args["command"].as_str())
        && backgrounds_with_ampersand(shell, command)
    {
        return Output::err(BACKGROUND_REFUSAL.into());
    }
    let mut child = match spawn(shell, root, args, NAME) {
        Ok(child) => child,
        Err(why) => return Output::err(why),
    };
    let mut tree = KillTreeOnDrop::new(&child);

    // Both pipes are drained while the command runs. Read only after it exits, a command
    // that fills a pipe buffer would block forever waiting for someone to read it.
    let stdout_buf = Arc::new(Mutex::new(OutputBuffer::keeping_head(RUN_OUTPUT_CAP)));
    let stderr_buf = Arc::new(Mutex::new(OutputBuffer::keeping_head(RUN_OUTPUT_CAP)));
    let stdout_task = child.stdout.take().map(|pipe| tokio::spawn(pump_output(pipe, echo.clone(), stdout_buf.clone())));
    let stderr_task = child.stderr.take().map(|pipe| tokio::spawn(pump_output(pipe, echo, stderr_buf.clone())));

    let status = match tokio::time::timeout(Duration::from_secs(timeout), child.wait()).await {
        Ok(Ok(status)) => Some(status),
        Ok(Err(e)) => return Output::err(format!("Failed to run the command: {e}")),
        Err(_) => {
            // Killed along with anything it spawned: haico once dropped a timed-out child still
            // running, and the hung command outlived the call that started it.
            if let Some(pid) = child.id() {
                kill_tree(pid).await;
            }
            let _ = child.kill().await;
            None
        }
    };
    // Exited or killed: a pid that has been waited on may already belong to another process.
    tree.disarm();

    // The pumps finish the moment the pipes close; the grace period is only spent when
    // something still holds a pipe open (a killed command's surviving grandchild, a spawned
    // background process), and abandoning them there is the point.
    for task in [stdout_task, stderr_task].into_iter().flatten() {
        let mut task = task;
        if tokio::time::timeout(Duration::from_secs(2), &mut task).await.is_err() {
            task.abort();
        }
    }

    let stdout = String::from_utf8_lossy(stdout_buf.lock().unwrap().bytes()).into_owned();
    let stderr = String::from_utf8_lossy(stderr_buf.lock().unwrap().bytes()).into_owned();
    let mut text = stdout;
    if !stderr.is_empty() {
        if !text.is_empty() {
            text.push_str("\n--- stderr ---\n");
        }
        text.push_str(&stderr);
    }
    // Cut in the middle, not at the end: a build says what went wrong last.
    let text = truncate_middle(&text, MAX_OUTPUT);

    let Some(status) = status else {
        let before = if text.is_empty() { String::new() } else { format!("\n\nOutput before it was killed:\n{text}") };
        return Output::err(format!("Command timed out after {timeout} seconds and was killed.{before}"));
    };
    if status.success() {
        if text.is_empty() {
            return Output::ok(format!("Command completed successfully (exit code: {})", status.code().unwrap_or(0)));
        }
        Output::ok(text)
    } else {
        Output::err(format!("Command failed with exit code: {}\n\n{text}", status.code().unwrap_or(-1)))
    }
}

pub const BACKGROUND: &str = "run_background";
pub const BACKGROUND_OUTPUT: &str = "background_output";
pub const BACKGROUND_STOP: &str = "background_stop";

/// A dev server can log indefinitely, so what it printed an hour ago is not worth holding.
const BACKGROUND_OUTPUT_CAP: usize = 256 * 1024;
/// Seconds run_background waits for `wait_for` by default, and the most it may ask for.
const DEFAULT_WAIT: u64 = 30;
const MAX_WAIT: u64 = 300;
/// Without `wait_for`: just long enough to catch an immediate failure, such as a port in use.
const STARTUP_GRACE: Duration = Duration::from_millis(1500);
/// Output run_background shows when it returns, and background_output per read, in bytes.
const START_SHOWN: usize = 8000;
const READ_SHOWN: usize = 20000;

pub fn background_definitions(shell: &Result<Shell, String>) -> [Value; 3] {
    let note = shell.as_ref().map(Shell::syntax_note).unwrap_or("");
    let function = |name: &str, description: String, properties: Value, required: Value| {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": { "type": "object", "properties": properties, "required": required }
            }
        })
    };
    [
        function(
            BACKGROUND,
            format!(
                "Start a long-running command that must keep running while you do other things: a dev server, a file \
                 watcher, a database. Returns a job id at once instead of waiting for it to end. {note} Pass wait_for \
                 with text the command prints once it is ready (e.g. 'Listening on') so you do not move on before it can \
                 be reached; without it you get about a second and a half of output, enough to catch an immediate \
                 failure such as a port already in use. If wait_for times out but the job is still running, the program \
                 is probably buffering its output rather than failing: probe it directly instead of waiting again. Read \
                 later output with background_output and stop it with background_stop. Jobs are killed when the app \
                 closes. Use run_command for anything that finishes on its own."
            ),
            json!({
                "command": { "type": "string", "description": "The shell command to start in the background" },
                "cwd": { "type": "string", "description": "The folder to run it in, relative to the project folder (default: the project folder)" },
                "wait_for": { "type": "string", "description": "Text to wait for in the output before returning, e.g. 'Listening on'; matched case-insensitively" },
                "timeout": { "type": "integer", "description": "How long to wait for wait_for, in seconds (default 30, max 300)" }
            }),
            json!(["command"]),
        ),
        function(
            BACKGROUND_OUTPUT,
            "Read what a background job has printed since you last looked: whether a server came up, or why it failed. \
             With no id, lists every job and its status. Returns only new output unless from_start is set."
                .into(),
            json!({
                "id": { "type": "integer", "description": "The job id; leave it out to list every job" },
                "from_start": { "type": "boolean", "description": "Return everything still held instead of only what is new (default false)" }
            }),
            json!([]),
        ),
        function(
            BACKGROUND_STOP,
            "Stop a background job and everything it started; with no id, every running job. Do it as soon as a server \
             is no longer needed rather than leave it holding a port."
                .into(),
            json!({ "id": { "type": "integer", "description": "The job id; leave it out to stop every running job" } }),
            json!([]),
        ),
    ]
}

/// One background command. The child is owned by a waiter task, so its exit is recorded the
/// moment it happens; killing therefore goes by pid.
struct Job {
    command: String,
    pid: Option<u32>,
    output: Arc<Mutex<OutputBuffer>>,
    /// The offset already shown to the model, so a read returns only what is new.
    cursor: usize,
    started: std::time::Instant,
    exit: Arc<Mutex<Option<i32>>>,
    stopped: bool,
}

impl Job {
    fn status(&self) -> String {
        // "stopped" wins over an exit code, because killing the tree is what produced that
        // code: "exited (1)" for a server the model stopped reads as a crash, and sends it
        // looking for a bug that is not there.
        if self.stopped {
            return "stopped".into();
        }
        match *self.exit.lock().unwrap() {
            Some(code) => format!("exited ({code})"),
            None => format!("running for {}s", self.started.elapsed().as_secs()),
        }
    }

    fn running(&self) -> bool {
        !self.stopped && self.exit.lock().unwrap().is_none()
    }
}

/// One project chat's background jobs. They outlive the turn that started them, so a server
/// started in one reply can be used and stopped in the next.
#[derive(Default)]
pub struct Jobs {
    next_id: u32,
    jobs: std::collections::BTreeMap<u32, Job>,
}

pub type SharedJobs = Arc<Mutex<Jobs>>;

pub async fn run_background(shell: &Result<Shell, String>, root: &Path, args: &Value, jobs: &SharedJobs) -> Output {
    let mut child = match spawn(shell, root, args, BACKGROUND) {
        Ok(child) => child,
        Err(why) => return Output::err(why),
    };
    let command = args["command"].as_str().unwrap_or_default().to_string();
    let pid = child.id();
    // One buffer for both streams, so the output reads in the order a terminal would show it.
    // Never echoed into the card: a server's request log has no end.
    let output = Arc::new(Mutex::new(OutputBuffer::new(BACKGROUND_OUTPUT_CAP)));
    for pipe in [child.stdout.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Send + Unpin>),
        child.stderr.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Send + Unpin>)]
    .into_iter()
    .flatten()
    {
        tokio::spawn(pump_output(pipe, None, output.clone()));
    }
    // Without a waiter a server that crashed would only look silent.
    let exit = Arc::new(Mutex::new(None));
    let writer = exit.clone();
    tokio::spawn(async move {
        if let Ok(status) = child.wait().await {
            *writer.lock().unwrap() = Some(status.code().unwrap_or(-1));
        }
    });

    let started = std::time::Instant::now();
    let wait_for = args["wait_for"].as_str().map(str::trim).filter(|w| !w.is_empty()).map(str::to_string);
    let timeout = args["timeout"].as_u64().unwrap_or(DEFAULT_WAIT).clamp(1, MAX_WAIT);
    let deadline = started + if wait_for.is_some() { Duration::from_secs(timeout) } else { STARTUP_GRACE };
    let needle = wait_for.as_ref().map(|w| w.to_lowercase());
    let (mut matched, mut exited) = (false, false);
    loop {
        if exit.lock().unwrap().is_some() {
            exited = true;
            break;
        }
        if let Some(needle) = &needle
            && String::from_utf8_lossy(output.lock().unwrap().bytes()).to_lowercase().contains(needle)
        {
            matched = true;
            break;
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    // An exit is noticed before the pumps have read the last of the pipes.
    if exited {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let (captured, seen) = {
        let buffer = output.lock().unwrap();
        (String::from_utf8_lossy(buffer.bytes()).into_owned(), buffer.total())
    };
    let id = {
        let mut jobs = jobs.lock().unwrap();
        jobs.next_id += 1;
        let id = jobs.next_id;
        // What is shown below counts as read.
        let job = Job { command: command.clone(), pid, output, cursor: seen, started, exit: exit.clone(), stopped: false };
        jobs.jobs.insert(id, job);
        id
    };

    let elapsed = started.elapsed().as_secs_f32();
    let wanted = wait_for.as_deref().unwrap_or_default();
    let headline = if exited {
        let code = exit.lock().unwrap().unwrap_or(-1);
        format!("Job {id} exited immediately with code {code} after {elapsed:.1}s — it is NOT running.")
    } else if matched {
        format!("Job {id} started; matched {wanted:?} after {elapsed:.1}s.")
    } else if wait_for.is_some() {
        format!(
            "Job {id} started, but {wanted:?} did not appear within {timeout}s. It is still running — this often just \
             means the program buffers its output when it is not writing to a terminal. Probe it directly (curl, a port \
             check) instead of waiting longer, or restart it unbuffered (python -u). background_output with id {id} \
             shows whatever has arrived."
        )
    } else {
        format!("Job {id} started and is running.")
    };
    let body = if captured.trim().is_empty() { "(no output yet)" } else { truncate_at_boundary(&captured, START_SHOWN) };
    let text = format!("{headline}\nCommand: {command}\n\n{body}");
    let failed = *exit.lock().unwrap() != Some(0) && exited;
    if failed { Output::err(text) } else { Output::ok(text) }
}

pub fn background_output(args: &Value, jobs: &SharedJobs) -> Output {
    let mut jobs = jobs.lock().unwrap();
    let Some(id) = args["id"].as_u64() else {
        if jobs.jobs.is_empty() {
            return Output::ok("No background jobs.".into());
        }
        let listing: Vec<String> =
            jobs.jobs.iter().map(|(id, job)| format!("  {id}  [{}]  {}", job.status(), job.command)).collect();
        return Output::ok(format!("Background jobs:\n{}", listing.join("\n")));
    };
    let Some(job) = jobs.jobs.get_mut(&(id as u32)) else {
        return Output::err(format!("No background job with id {id}."));
    };
    let status = job.status();
    let (text, dropped) = {
        let buffer = job.output.lock().unwrap();
        let from_start = args["from_start"].as_bool().unwrap_or(false);
        let from = if from_start { buffer.dropped } else { job.cursor };
        let text = String::from_utf8_lossy(buffer.since(from)).into_owned();
        job.cursor = buffer.total();
        (text, if from_start { buffer.dropped } else { 0 })
    };
    let mut body = if text.trim().is_empty() { "(nothing new)".to_string() } else { truncate_at_boundary(&text, READ_SHOWN).to_string() };
    if dropped > 0 {
        body = format!("[{dropped} earlier bytes dropped]\n{body}");
    }
    Output::ok(format!("Job {id} [{status}]: {}\n\n{body}", job.command))
}

pub async fn background_stop(args: &Value, jobs: &SharedJobs) -> Output {
    let wanted = args["id"].as_u64().map(|id| id as u32);
    // Collected under the lock and killed outside it: killing awaits, and a std Mutex must not
    // be held across an await.
    let targets: Vec<(u32, Option<u32>, String)> = jobs
        .lock()
        .unwrap()
        .jobs
        .iter()
        .filter(|(id, job)| wanted.is_none_or(|w| w == **id) && job.running())
        .map(|(id, job)| (*id, job.pid, job.command.clone()))
        .collect();
    if targets.is_empty() {
        return Output::ok(match wanted {
            Some(id) => format!("Job {id} is not running."),
            None => "No running background jobs.".into(),
        });
    }
    let mut stopped = Vec::new();
    for (id, pid, command) in targets {
        if let Some(pid) = pid {
            kill_tree(pid).await;
        }
        if let Some(job) = jobs.lock().unwrap().jobs.get_mut(&id) {
            job.stopped = true;
        }
        stopped.push(format!("  {id}  {command}"));
    }
    Output::ok(format!("Stopped {} job(s):\n{}", stopped.len(), stopped.join("\n")))
}

/// Kills every job still running, for a chat that is deleted.
pub fn stop_all(jobs: &SharedJobs) {
    let pids: Vec<u32> = {
        let mut jobs = jobs.lock().unwrap();
        jobs.jobs.values_mut().filter(|job| job.running()).filter_map(|job| {
            job.stopped = true;
            job.pid
        }).collect()
    };
    for pid in pids {
        tokio::spawn(kill_tree(pid));
    }
}

/// A command's output, with a ceiling.
///
/// A background server logs for as long as it runs, so the oldest bytes go first (the newest
/// are what anyone asks about), and `dropped` keeps a reader's absolute offset meaningful.
///
/// A finished command's result is instead cut to its head and its tail (`truncate_middle`), so
/// its buffer keeps the first `head` bytes for good and drops from just after them: the middle
/// that cut would have removed anyway. With a head, `since` means nothing and isn't used.
struct OutputBuffer {
    data: Vec<u8>,
    dropped: usize,
    cap: usize,
    head: usize,
}

impl OutputBuffer {
    fn new(cap: usize) -> Self {
        Self { data: Vec::new(), dropped: 0, cap, head: 0 }
    }

    fn keeping_head(cap: usize) -> Self {
        Self { data: Vec::new(), dropped: 0, cap, head: cap / 2 }
    }

    fn push(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
        if self.data.len() > self.cap {
            let excess = self.data.len() - self.cap;
            self.data.drain(self.head..self.head + excess);
            self.dropped += excess;
        }
    }

    fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// Bytes ever written, held or not.
    fn total(&self) -> usize {
        self.dropped + self.data.len()
    }

    /// Everything past an absolute offset, clamped to what survives.
    fn since(&self, offset: usize) -> &[u8] {
        &self.data[offset.saturating_sub(self.dropped).min(self.data.len())..]
    }
}

async fn pump_output<R>(mut reader: R, echo: Option<Echo>, sink: Arc<Mutex<OutputBuffer>>)
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;

    // The line still arriving, echoed once its newline does.
    let mut partial: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let read = match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        sink.lock().unwrap().push(&chunk[..read]);
        if let Some(echo) = &echo {
            partial.extend_from_slice(&chunk[..read]);
            if let Some(end) = partial.iter().rposition(|&b| b == b'\n') {
                echo(String::from_utf8_lossy(&partial[..=end]).into_owned());
                partial.drain(..=end);
            }
        }
    }
    // A last line with no newline (a progress bar, a prompt) still deserves showing.
    if let Some(echo) = &echo
        && !partial.is_empty()
    {
        echo(String::from_utf8_lossy(&partial).into_owned());
    }
}

// Kills a command's whole tree if the call is dropped before it is done: Stop aborts the turn,
// which drops the future waiting on the command. In haico only the timeout used to kill
// anything, so an interrupted `cargo test` ran on, holding the build lock, while the model
// started the next command against it. Synchronous, because `Drop` cannot await; taskkill
// returns in milliseconds.
pub struct KillTreeOnDrop {
    pid: Option<u32>,
}

impl KillTreeOnDrop {
    pub fn new(child: &tokio::process::Child) -> Self {
        KillTreeOnDrop { pid: child.id() }
    }

    pub fn disarm(&mut self) {
        self.pid = None;
    }
}

impl Drop for KillTreeOnDrop {
    fn drop(&mut self) {
        if let Some(pid) = self.pid {
            let _ = tree_killer(pid).status();
        }
    }
}

async fn kill_tree(pid: u32) {
    let _ = tokio::process::Command::from(tree_killer(pid)).status().await;
}

// The command that kills `pid` and everything under it. A plain kill() only ends the shell:
// `cmd /C cargo build` that timed out left rustc running, holding the output pipe.
fn tree_killer(pid: u32) -> std::process::Command {
    #[cfg(windows)]
    let mut killer = {
        use std::os::windows::process::CommandExt as _;
        let mut c = std::process::Command::new("taskkill");
        c.args(["/T", "/F", "/PID", &pid.to_string()]).creation_flags(crate::shell::CREATE_NO_WINDOW);
        c
    };
    // A negative pid is the whole process group, which is why the child leads one.
    #[cfg(not(windows))]
    let mut killer = {
        let mut c = std::process::Command::new("kill");
        c.args(["-TERM", &format!("-{pid}")]);
        c
    };
    killer.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    killer
}

// It names the replacement, not just the problem: a model only told `;` failed re-sends the
// same line with the halves reordered.
const SEMICOLON_REFUSAL: &str = "Not run: `;` does not chain commands in Windows cmd — it is an ordinary argument \
    delimiter, so everything after it would be handed to the first program as extra arguments instead of being run. \
    Use `&&` to run the next command only if this one succeeds, `&` to run it either way, or send separate \
    run_command calls.";

// cmd.exe has no `;` operator, and the way that fails is worse than not running at all: in
// haico `curl -sS URL ; if exist hdr.txt type hdr.txt` reached curl as one argument list, and
// curl went off resolving `if` and `exist` as hostnames. The errors come from the first
// program, so the model debugs the wrong thing.
//
// Only a `;` with whitespace on one side is a separator: `set PATH=C:\a;C:\b` must still run.
// Single quotes are not tracked, since `'` does not quote in cmd.
fn chains_with_semicolon(command: &str) -> bool {
    let chars: Vec<char> = command.chars().collect();
    let mut in_double = false;
    for (i, &c) in chars.iter().enumerate() {
        match c {
            '"' => in_double = !in_double,
            ';' if !in_double => {
                let before = i.checked_sub(1).map(|j| chars[j]);
                let after = chars.get(i + 1).copied();
                if before.is_none_or(char::is_whitespace) || after.is_none_or(char::is_whitespace) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

const BACKGROUND_REFUSAL: &str = "Not run: run_command waits for the command to finish, so a trailing `&` cannot put \
    it in the background — the call would sit until the timeout killed it and return nothing. Run something that \
    finishes on its own instead, or ask the user to start the long-running process.";

// A model sent `cargo run --example smoke > out.txt 2>&1 &` to haico's run_command, waited out
// the whole timeout and captured nothing: in cmd the trailing `&` is a separator with nothing
// after it, and in sh the background process inherits the output pipe the call waits on.
//
// Only a lone `&` at the very end: `a && b`, `a & b`, a dangling `&&` and an escaped `&` run.
fn backgrounds_with_ampersand(shell: &Shell, command: &str) -> bool {
    let chars: Vec<char> = command.trim_end().chars().collect();
    let (mut in_double, mut in_single) = (false, false);
    let escape = shell.escape_char();
    for (i, &c) in chars.iter().enumerate() {
        let escaped = i > 0 && chars[i - 1] == escape;
        match c {
            '"' if !in_single && !escaped => in_double = !in_double,
            '\'' if shell.single_quotes_quote() && !in_double && !escaped => in_single = !in_single,
            _ => {}
        }
        if i + 1 == chars.len() && c == '&' && !in_double && !in_single {
            return !escaped && chars.get(i.wrapping_sub(1)) != Some(&'&');
        }
    }
    false
}

/// The longest prefix of `s` that fits `max` bytes and ends on a character boundary.
fn truncate_at_boundary(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// `s` cut to about `max` bytes by removing its middle, at line boundaries where it can: a
/// build says what it is doing first and what went wrong last.
pub fn truncate_middle(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let head = truncate_at_boundary(s, max / 3);
    let head_end = head.rfind('\n').map(|i| i + 1).unwrap_or(head.len());
    let mut tail_start = s.len() - (max - max / 3);
    while tail_start < s.len() && !s.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if let Some(i) = s[tail_start..].find('\n') {
        let snapped = tail_start + i + 1;
        if s.len() - snapped >= (s.len() - tail_start) / 2 {
            tail_start = snapped;
        }
    }
    let omitted = &s[head_end..tail_start];
    format!(
        "{}\n[... {} lines omitted, {} characters ...]\n{}",
        &s[..head_end],
        omitted.lines().count(),
        omitted.len(),
        &s[tail_start..]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_shell() -> Vec<Shell> {
        vec![
            Shell::Cmd,
            Shell::Powershell { program: "pwsh".into(), core: true },
            Shell::Bash { program: "bash".into() },
            Shell::Sh,
        ]
    }

    #[test]
    fn semicolon_is_a_separator_only_where_cmd_would_have_run_two_commands() {
        assert!(chains_with_semicolon("curl -sS URL ; type hdr.txt"));
        assert!(chains_with_semicolon("echo a ;echo b"));
        assert!(!chains_with_semicolon("set PATH=C:\\a;C:\\b"));
        assert!(!chains_with_semicolon("echo \"a ; b\""));
        assert!(!chains_with_semicolon("cargo build && cargo test"));
    }

    #[test]
    fn only_a_lone_trailing_ampersand_asks_for_the_background() {
        for shell in every_shell() {
            assert!(backgrounds_with_ampersand(&shell, "cargo run > out.txt 2>&1 &"), "{shell:?}");
            assert!(!backgrounds_with_ampersand(&shell, "a && b"), "{shell:?}");
            assert!(!backgrounds_with_ampersand(&shell, "a & b"), "{shell:?}");
            assert!(!backgrounds_with_ampersand(&shell, "a &&"), "{shell:?}");
            assert!(!backgrounds_with_ampersand(&shell, "echo \"x &\""), "{shell:?}");
        }
        assert!(!backgrounds_with_ampersand(&Shell::Cmd, "echo ^&"));
        assert!(!backgrounds_with_ampersand(&Shell::Bash { program: "bash".into() }, "echo \\&"));
    }

    #[test]
    fn a_long_output_keeps_both_ends() {
        let text: String = (0..5000).map(|i| format!("line {i}\n")).collect();
        let cut = truncate_middle(&text, 3000);
        assert!(cut.len() < 3200, "{}", cut.len());
        assert!(cut.starts_with("line 0\n"));
        assert!(cut.trim_end().ends_with("line 4999"));
        assert!(cut.contains("lines omitted"));

        let mut buffer = OutputBuffer::keeping_head(100);
        buffer.push(&[b'a'; 80]);
        buffer.push(&[b'b'; 80]);
        assert_eq!(buffer.bytes().len(), 100);
        assert!(buffer.bytes().starts_with(&[b'a'; 50]) && buffer.bytes().ends_with(&[b'b'; 50]));
    }

    fn project() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("haico-agent-cmd-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        dir
    }

    #[tokio::test]
    async fn runs_in_the_project_folder_and_reports_failures() {
        let root = project();
        let shell = Ok(Shell::platform_default());
        let pwd = if cfg!(windows) { "cd" } else { "pwd" };
        let out = run(&shell, &root, &json!({ "command": pwd, "cwd": "sub" }), None).await;
        assert!(!out.error, "{}", out.text);
        assert!(out.text.trim_end().ends_with("sub"), "{}", out.text);

        let out = run(&shell, &root, &json!({ "command": "exit 3" }), None).await;
        assert!(out.error && out.text.contains("exit code: 3"), "{}", out.text);

        // A cwd is resolved like a file tool's path, and refused outside the project.
        let out = run(&shell, &root, &json!({ "command": pwd, "cwd": ".." }), None).await;
        assert!(out.error && out.text.contains("outside the project"), "{}", out.text);
    }

    #[tokio::test]
    async fn a_background_job_waits_for_readiness_then_reports_only_new_output() {
        let root = project();
        let jobs = SharedJobs::default();
        let shell = Ok(Shell::platform_default());
        let (first, second, sleep) =
            if cfg!(windows) { ("echo ready", "echo later", "ping -n 30 127.0.0.1 >NUL") } else { ("echo ready", "echo later", "sleep 30") };
        let pause = if cfg!(windows) { "ping -n 2 127.0.0.1 >NUL" } else { "sleep 1" };
        let command = format!("{first} && {pause} && {second} && {sleep}");
        let out = run_background(&shell, &root, &json!({ "command": command, "wait_for": "READY" }), &jobs).await;
        assert!(!out.error && out.text.contains("matched"), "{}", out.text);

        tokio::time::sleep(Duration::from_secs(3)).await;
        let read = background_output(&json!({ "id": 1 }), &jobs);
        let body = read.text.split_once("\n\n").map(|(_, b)| b).unwrap_or_default();
        assert!(body.contains("later") && !body.contains("ready"), "{}", read.text);
        assert!(background_output(&json!({ "id": 1 }), &jobs).text.contains("(nothing new)"));
        assert!(background_output(&json!({}), &jobs).text.contains("running for"));

        let stopped = background_stop(&json!({}), &jobs).await;
        assert!(stopped.text.contains("Stopped 1 job"), "{}", stopped.text);
        // Stopped, not "exited (1)": the kill is what ended it.
        assert!(background_output(&json!({}), &jobs).text.contains("[stopped]"));
        assert!(background_stop(&json!({ "id": 1 }), &jobs).await.text.contains("not running"));
    }

    #[tokio::test]
    async fn a_job_that_dies_at_once_says_it_is_not_running() {
        let root = project();
        let jobs = SharedJobs::default();
        let out = run_background(&Ok(Shell::platform_default()), &root, &json!({ "command": "exit 3" }), &jobs).await;
        assert!(out.error && out.text.contains("NOT running") && out.text.contains("code 3"), "{}", out.text);
    }

    #[test]
    fn a_background_buffer_drops_the_oldest_and_keeps_offsets() {
        let mut buffer = OutputBuffer::new(10);
        buffer.push(b"0123456789");
        let seen = buffer.total();
        buffer.push(b"abcde");
        assert_eq!(buffer.bytes(), b"56789abcde");
        assert_eq!(buffer.since(seen), b"abcde");
        assert_eq!(buffer.since(0), b"56789abcde");
    }

    #[tokio::test]
    async fn every_line_is_echoed_as_it_arrives() {
        let root = project();
        let seen = Arc::new(Mutex::new(String::new()));
        let sink = seen.clone();
        let echo: Echo = Arc::new(move |text| sink.lock().unwrap().push_str(&text));
        let out = run(&Ok(Shell::platform_default()), &root, &json!({ "command": "echo one && echo two" }), Some(echo)).await;
        assert!(!out.error, "{}", out.text);
        let seen = seen.lock().unwrap().clone();
        assert!(seen.contains("one") && seen.contains("two"), "{seen:?}");
    }
}
