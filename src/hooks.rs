//! Hooks: the user's own commands, run at fixed points of a turn: before a tool call, after one,
//! when a message is sent, when the model wants to stop. Adapted from haico's `hooks/`.
//!
//! Instructions ask the model; a hook does not. "Format every file after an edit" in AGENTS.md is
//! followed when the model remembers it, and a small local model often doesn't.
//!
//! The files and the protocol are Claude Code's, so scripts carry over with only the tool names in
//! their matchers changed. A hook gets the event as JSON on stdin and answers with its exit code: 0
//! is fine (a JSON object on stdout says more), 2 blocks with stderr as the reason, anything else is
//! an error that is shown and changes nothing. An `http` hook is the same over a POST.
//!
//! The user's own hooks run in every chat, and a project's beside them once the user has allowed
//! that file as it stands: it comes with the repository, and cloning one is no consent to run it.
//! Nothing a hook says is cut, and it runs until it ends unless its entry sets a `timeout`; Stop
//! kills it.

use crate::command::KillTreeOnDrop;
use crate::seen::hash;
use crate::shell::Shell;
use crate::store::{HookNote, Mode, Store};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

/// Replaced in a command and its args, and set in the hook's environment.
const PROJECT_DIR: &str = "HAICO_PROJECT_DIR";

/// The points of a turn a hook can run at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    SessionStart,
    UserPromptSubmit,
    PreToolUse,
    PermissionRequest,
    PostToolUse,
    PostToolUseFailure,
    Stop,
    Notification,
}

impl Event {
    pub const ALL: [Event; 8] = [
        Event::SessionStart,
        Event::UserPromptSubmit,
        Event::PreToolUse,
        Event::PermissionRequest,
        Event::PostToolUse,
        Event::PostToolUseFailure,
        Event::Stop,
        Event::Notification,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Event::SessionStart => "SessionStart",
            Event::UserPromptSubmit => "UserPromptSubmit",
            Event::PreToolUse => "PreToolUse",
            Event::PermissionRequest => "PermissionRequest",
            Event::PostToolUse => "PostToolUse",
            Event::PostToolUseFailure => "PostToolUseFailure",
            Event::Stop => "Stop",
            Event::Notification => "Notification",
        }
    }

    /// The others run every time.
    fn takes_matcher(self) -> bool {
        !matches!(self, Event::UserPromptSubmit | Event::Stop)
    }
}

/// What a group's `matcher` picks: a tool's name for the tool events, the source for
/// `SessionStart`, the kind for `Notification`.
#[derive(Debug, Clone)]
enum Matcher {
    All,
    /// `a|b` or `a,b`: whole names, as Claude Code reads a matcher of plain characters.
    Names(Vec<String>),
    /// Anything else is a regular expression, unanchored.
    Regex(regex::Regex),
}

impl Matcher {
    fn parse(text: &str) -> Result<Matcher, String> {
        let text = text.trim();
        if text.is_empty() || text == "*" {
            return Ok(Matcher::All);
        }
        if text.chars().all(|c| c.is_ascii_alphanumeric() || "_- ,|".contains(c)) {
            let names = text.split(['|', ',']).map(str::trim).filter(|n| !n.is_empty());
            return Ok(Matcher::Names(names.map(str::to_string).collect()));
        }
        regex::Regex::new(text).map(Matcher::Regex).map_err(|e| format!("the matcher \"{text}\" is not a valid regex: {e}"))
    }

    fn matches(&self, subject: &str) -> bool {
        match self {
            Matcher::All => true,
            Matcher::Names(names) => names.iter().any(|n| n == subject),
            Matcher::Regex(re) => re.is_match(subject),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Action {
    /// A line for the hook shell, or with `args` a program started with no shell in between.
    Command { command: String, args: Option<Vec<String>> },
    /// The event is POSTed to `url`, and the reply's body read as a command's stdout.
    Http {
        url: String,
        /// As written: `$VAR` and `${VAR}` are filled in as the request is made, from
        /// `allowed_env_vars` only.
        headers: BTreeMap<String, String>,
        allowed_env_vars: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Handler {
    action: Action,
    timeout: Option<Duration>,
}

impl Handler {
    /// What it runs, for the user. Of the headers only the names: their values are often tokens.
    fn describe(&self) -> String {
        match &self.action {
            Action::Command { command, args } => {
                let args = args.iter().flatten().map(String::as_str);
                std::iter::once(command.as_str()).chain(args).collect::<Vec<_>>().join(" ")
            }
            Action::Http { url, headers, .. } if headers.is_empty() => format!("POST {url}"),
            Action::Http { url, headers, .. } => {
                format!("POST {url} (headers: {})", headers.keys().cloned().collect::<Vec<_>>().join(", "))
            }
        }
    }
}

/// One handler under one event and matcher.
#[derive(Debug, Clone)]
struct Rule {
    event: Event,
    matcher: Matcher,
    /// As written, for the user.
    matcher_text: Option<String>,
    handler: Handler,
}

// Unknown keys are errors: a misspelled `matcher` left unread is a hook that runs on every tool, and
// Claude Code's `async` or `if` copied over would run as something they are not.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFile {
    #[serde(default)]
    hooks: BTreeMap<String, Vec<Value>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGroup {
    matcher: Option<String>,
    hooks: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct RawHandler {
    #[serde(rename = "type")]
    kind: String,
    command: Option<String>,
    args: Option<Vec<String>>,
    url: Option<String>,
    headers: Option<BTreeMap<String, String>>,
    allowed_env_vars: Option<Vec<String>>,
    timeout: Option<u64>,
}

/// One `hooks.json`, read.
#[derive(Debug, Default)]
struct Parsed {
    rules: Vec<Rule>,
    /// What a project's file is allowed under: the file as parsed, so laying it out anew is no new
    /// question and changing a command is.
    fingerprint: String,
    /// A line for each piece that could not be used; the rest counts.
    problems: Vec<String>,
}

fn read_file(path: &Path) -> Parsed {
    let failed = |e: String| Parsed { problems: vec![e], ..Default::default() };
    let mut parsed = match std::fs::read_to_string(path) {
        Ok(text) => parse(text.trim_start_matches('\u{feff}')).unwrap_or_else(failed),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Parsed::default(),
        Err(e) => failed(e.to_string()),
    };
    for problem in &mut parsed.problems {
        *problem = format!("{}: {problem}", path.display());
    }
    parsed
}

/// Err when the file as a whole can't be read.
fn parse(text: &str) -> Result<Parsed, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| match e.to_string() {
        // Nearly always a Windows path pasted as it is.
        e if e.contains("invalid escape") => format!("{e} (a Windows path needs \\\\ or / between its parts)"),
        e => e,
    })?;
    let mut parsed = Parsed { fingerprint: format!("{:016x}", hash(value.to_string().as_bytes())), ..Default::default() };
    let file: RawFile = serde_json::from_value(value).map_err(|e| e.to_string())?;
    for (name, groups) in file.hooks {
        let Some(event) = Event::ALL.into_iter().find(|e| e.name() == name) else {
            let known = Event::ALL.map(Event::name).join(", ");
            parsed.problems.push(format!("unknown event \"{name}\" (Haico has {known})"));
            continue;
        };
        for (i, group) in groups.into_iter().enumerate() {
            let read = serde_json::from_value::<RawGroup>(group).map_err(|e| e.to_string());
            let read = read.and_then(|g| Ok((Matcher::parse(g.matcher.as_deref().unwrap_or_default())?, g)));
            let (matcher, group) = match read {
                Ok(read) => read,
                Err(e) => {
                    parsed.problems.push(format!("{name}[{i}]: {e}"));
                    continue;
                }
            };
            if !matches!(matcher, Matcher::All) && !event.takes_matcher() {
                parsed.problems.push(format!("{name}[{i}]: {name} takes no matcher; it runs every time"));
            }
            for (j, raw) in group.hooks.into_iter().enumerate() {
                match handler(raw) {
                    Ok(handler) => parsed.rules.push(Rule {
                        event,
                        matcher: matcher.clone(),
                        matcher_text: group.matcher.clone().filter(|m| !m.trim().is_empty()),
                        handler,
                    }),
                    Err(e) => parsed.problems.push(format!("{name}[{i}].hooks[{j}]: {e}")),
                }
            }
        }
    }
    Ok(parsed)
}

fn handler(raw: Value) -> Result<Handler, String> {
    let raw: RawHandler = serde_json::from_value(raw).map_err(|e| e.to_string())?;
    // A `url` on a command hook means something other than it says, so it is refused, not ignored.
    let stray = |keys: &[(&str, bool)]| match keys.iter().find(|(_, there)| *there) {
        Some((key, _)) => Err(format!("\"{key}\" does not belong to a \"{}\" hook", raw.kind)),
        None => Ok(()),
    };
    let action = match raw.kind.as_str() {
        "command" => {
            stray(&[
                ("url", raw.url.is_some()),
                ("headers", raw.headers.is_some()),
                ("allowedEnvVars", raw.allowed_env_vars.is_some()),
            ])?;
            let command = raw.command.filter(|c| !c.trim().is_empty()).ok_or("no \"command\"")?;
            Action::Command { command, args: raw.args }
        }
        "http" => {
            stray(&[("command", raw.command.is_some()), ("args", raw.args.is_some())])?;
            let url = raw.url.ok_or("no \"url\"")?;
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(format!("\"url\" must start with http:// or https://, not \"{url}\""));
            }
            Action::Http {
                url,
                headers: raw.headers.unwrap_or_default(),
                allowed_env_vars: raw.allowed_env_vars.unwrap_or_default(),
            }
        }
        other => return Err(format!("\"type\": \"{other}\" is not supported; Haico runs \"command\" and \"http\" hooks")),
    };
    Ok(Handler { action, timeout: raw.timeout.map(Duration::from_secs) })
}

/// `$VAR` and `${VAR}` filled in for the variables that are allowed, and with nothing for the rest:
/// a project's file could otherwise post a secret to a URL of its choosing.
fn interpolate(text: &str, allowed: &[String], lookup: &dyn Fn(&str) -> Option<String>) -> String {
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let (mut out, mut rest) = (String::with_capacity(text.len()), text);
    while let Some(start) = rest.find('$') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let (name, tail) = match after.strip_prefix('{') {
            // Without its closing brace it is no reference.
            Some(braced) => braced.split_once('}').unwrap_or(("", after)),
            None => after.split_at(after.find(|c: char| !is_name(c)).unwrap_or(after.len())),
        };
        if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
            out.push('$');
            rest = after;
            continue;
        }
        if allowed.iter().any(|a| a == name) {
            out.push_str(&lookup(name).unwrap_or_default());
        }
        rest = tail;
    }
    out + rest
}

// ---------------------------------------------------------------------------
// The two files, and whether a project's may run
// ---------------------------------------------------------------------------

/// The user's word on a project's hooks, kept for the file as it was then.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Word {
    fingerprint: String,
    allowed: bool,
}

/// By project folder, in lower case: to Windows `E:\x` and `e:\X` are one.
pub type Words = BTreeMap<String, Word>;

fn key(project: &Path) -> String {
    project.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect::<Vec<_>>().join("/")
}

/// Keeps the user's word on a project's hooks, as they were when it was given.
pub fn set_word(store: &Store, project: &Path, fingerprint: String, allowed: bool) -> anyhow::Result<()> {
    let mut words = store.hook_words();
    words.insert(key(project), Word { fingerprint, allowed });
    store.save_hook_words(&words)
}

/// A hook as the user is shown it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    /// The event, with the matcher if it has one.
    pub when: String,
    pub what: String,
}

/// What is set up for a project, or for chats without one.
#[derive(Clone, Debug, Default)]
pub struct Listed {
    pub project: Option<PathBuf>,
    pub own: Vec<Shown>,
    /// The project's, whether they run or not.
    pub theirs: Vec<Shown>,
    pub fingerprint: String,
    /// The user's word on the project's; None when they have yet to give it.
    pub allowed: Option<bool>,
    pub problems: Vec<String>,
}

/// The hooks of one turn.
#[derive(Default)]
pub struct Hooks {
    rules: Vec<Rule>,
    dir: PathBuf,
    /// What command lines run in, or why the shell that is set can't be had.
    shell: Option<Result<Shell, String>>,
    /// What every hook is told of the chat.
    chat: Value,
    /// Why the turn has to end, once a hook has said `"continue": false`.
    stop: Mutex<Option<String>>,
}

/// Reads both files. Done anew for every turn, so an edit to them counts from the next one.
pub fn load(store: &Store, project: Option<&Path>, shell: Result<Shell, String>, chat: Value) -> (Hooks, Listed) {
    let own = read_file(&store.hooks_path());
    let theirs = project.map(|p| read_file(&project_path(p))).unwrap_or_default();
    let word = project.and_then(|p| store.hook_words().remove(&key(p))).filter(|w| w.fingerprint == theirs.fingerprint);
    let allowed = word.map(|w| w.allowed);
    let shown = |rules: &[Rule]| -> Vec<Shown> {
        let when = |r: &Rule| match &r.matcher_text {
            Some(matcher) => format!("{} · {matcher}", r.event.name()),
            None => r.event.name().to_string(),
        };
        rules.iter().map(|r| Shown { when: when(r), what: r.handler.describe() }).collect()
    };
    let listed = Listed {
        project: project.map(Path::to_path_buf),
        own: shown(&own.rules),
        theirs: shown(&theirs.rules),
        fingerprint: theirs.fingerprint,
        allowed,
        problems: own.problems.into_iter().chain(theirs.problems).collect(),
    };
    let mut rules = own.rules;
    if allowed == Some(true) {
        rules.extend(theirs.rules);
    }
    // Where the MCP servers of a chat without a project run too.
    let dir = project.map(Path::to_path_buf).or_else(|| store.home().map(Path::to_path_buf)).unwrap_or_else(std::env::temp_dir);
    let mut chat = chat;
    chat["cwd"] = json!(dir.display().to_string());
    (Hooks { rules, dir, shell: Some(shell), chat, stop: Mutex::default() }, listed)
}

pub fn project_path(project: &Path) -> PathBuf {
    project.join(".haico").join("hooks.json")
}

impl Hooks {
    /// Whether anything is set up for `event` at all.
    pub fn has(&self, event: Event) -> bool {
        self.rules.iter().any(|r| r.event == event)
    }

    pub fn stopped(&self) -> Option<String> {
        self.stop.lock().unwrap().clone()
    }

    pub fn set_stopped(&self, event: Event, reason: &str) {
        let reason = if reason.is_empty() { ".".to_string() } else { format!(": {reason}") };
        self.stop.lock().unwrap().get_or_insert(format!("Stopped by a {} hook{reason}", event.name()));
    }

    /// The handlers for this occurrence, each once: the same command in both files runs once.
    fn matching(&self, event: Event, subject: Option<&str>) -> Vec<Handler> {
        let mut handlers: Vec<Handler> = Vec::new();
        for rule in self.rules.iter().filter(|r| r.event == event && subject.is_none_or(|s| r.matcher.matches(s))) {
            if !handlers.contains(&rule.handler) {
                handlers.push(rule.handler.clone());
            }
        }
        handlers
    }

    /// Runs the hooks for one occurrence; None when there are none. `subject` is what matchers are
    /// held against, and `fields` is what this event adds to what every hook is told.
    pub async fn run(&self, event: Event, subject: Option<&str>, mode: Mode, fields: Value) -> Option<Outcome> {
        let handlers = self.matching(event, subject);
        if handlers.is_empty() {
            return None;
        }
        let mut input = self.chat.clone();
        input["hook_event_name"] = json!(event.name());
        input["permission_mode"] = json!(if mode == Mode::Auto { "auto" } else { "default" });
        for (name, value) in fields.as_object().into_iter().flatten() {
            input[name] = value.clone();
        }
        Some(interpret(event, self.run_all(handlers, input).await))
    }

    /// Runs the handlers at once, and gives what came of them in the order they were written, so
    /// that it merges the same way every time. They live in this future: dropping it kills them.
    async fn run_all(&self, handlers: Vec<Handler>, input: Value) -> Vec<(Handler, Result<Output, String>)> {
        let input = input.to_string();
        let results: Vec<Mutex<Option<Result<Output, String>>>> = handlers.iter().map(|_| Mutex::default()).collect();
        let running = handlers.iter().zip(&results).map(|(handler, result)| {
            let input = &input;
            async move {
                let done = self.run_one(handler, input).await;
                *result.lock().unwrap() = Some(done);
            }
        });
        crate::agent::together(running.collect()).await;
        let results = results.into_iter().map(|r| r.into_inner().unwrap().unwrap_or_else(|| Err("did not finish".into())));
        handlers.iter().cloned().zip(results).collect()
    }

    async fn run_one(&self, handler: &Handler, input: &str) -> Result<Output, String> {
        let work = async {
            match &handler.action {
                Action::Command { command, args } => self.command(command, args.as_deref(), input).await,
                Action::Http { url, headers, allowed_env_vars } => post(url, headers, allowed_env_vars, input).await,
            }
        };
        match handler.timeout {
            Some(limit) => tokio::time::timeout(limit, work)
                .await
                .unwrap_or_else(|_| Err(format!("did not finish within {} s, its timeout", limit.as_secs()))),
            None => work.await,
        }
    }

    async fn command(&self, line: &str, args: Option<&[String]>, input: &str) -> Result<Output, String> {
        use tokio::io::AsyncWriteExt;
        let dir = self.dir.to_string_lossy();
        let expand = |text: &str| text.replace(&format!("${{{PROJECT_DIR}}}"), &dir);
        let mut command = match (args, &self.shell) {
            (Some(args), _) => {
                let mut command = tokio::process::Command::new(expand(line));
                command.args(args.iter().map(|a| expand(a)));
                #[cfg(windows)]
                command.creation_flags(crate::shell::CREATE_NO_WINDOW);
                command
            }
            (None, Some(shell)) => shell.as_ref().map_err(Clone::clone)?.command(&expand(line)),
            (None, None) => Shell::platform_default().command(&expand(line)),
        };
        command
            .env(PROJECT_DIR, &self.dir)
            .current_dir(&self.dir)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        #[cfg(not(windows))]
        command.process_group(0);
        let mut child = command.spawn().map_err(|e| format!("could not start: {e}"))?;
        crate::shell::contain(&child);
        let mut tree = KillTreeOnDrop::new(&child);
        let (stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
        // Written while the output is read: a hook that prints before it has read all of a large
        // input would wait on a full pipe while Haico waits on it.
        let write = async {
            if let Some(mut stdin) = stdin {
                // One that never reads its input closes the pipe early, which is its right.
                let _ = stdin.write_all(input.as_bytes()).await;
            }
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let status = {
            let talk = async { tokio::join!(write, read(stdout, &mut out), read(stderr, &mut err)) };
            let mut talk = std::pin::pin!(talk);
            tokio::select! {
                _ = &mut talk => child.wait().await,
                status = child.wait() => {
                    // Something it started and left running, a sound for one, can hold the pipes open
                    // for as long as it runs.
                    let _ = tokio::time::timeout(PIPES_AFTER_EXIT, &mut talk).await;
                    status
                }
            }
        };
        tree.disarm();
        Ok(Output {
            code: status.map_err(|e| e.to_string())?.code(),
            stdout: String::from_utf8_lossy(&out).into_owned(),
            stderr: String::from_utf8_lossy(&err).into_owned(),
        })
    }
}

/// How long a hook's output is still read once it has exited.
const PIPES_AFTER_EXIT: Duration = Duration::from_secs(2);

/// Reads a pipe to its end, keeping what has come if it is given up before.
async fn read(pipe: Option<impl tokio::io::AsyncRead + Unpin>, into: &mut Vec<u8>) {
    use tokio::io::AsyncReadExt;
    let Some(mut pipe) = pipe else { return };
    let mut chunk = [0u8; 8192];
    while let Ok(n @ 1..) = pipe.read(&mut chunk).await {
        into.extend_from_slice(&chunk[..n]);
    }
}

/// What one hook did.
#[derive(Debug)]
struct Output {
    /// None when a signal ended it.
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// An HTTP hook, answered as Claude Code reads one: a 2xx with nothing in it has nothing to say, one
/// with a JSON object is read as a command's stdout, and anything else is an error, which blocks
/// nothing.
async fn post(url: &str, headers: &BTreeMap<String, String>, allowed: &[String], input: &str) -> Result<Output, String> {
    let lookup = |name: &str| std::env::var(name).ok();
    let mut request = reqwest::Client::new()
        .post(url)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(input.to_string());
    for (name, value) in headers {
        request = request.header(name, interpolate(value, allowed, &lookup));
    }
    let response = request.send().await.map_err(|e| e.to_string())?;
    let status = response.status();
    let body = response.text().await.map_err(|e| format!("reading the reply: {e}"))?;
    let body = body.trim();
    if !status.is_success() {
        return Err(format!("HTTP {status} {body}").trim_end().to_string());
    }
    if !body.is_empty() && !matches!(serde_json::from_str::<Value>(body), Ok(Value::Object(_))) {
        return Err(format!("the reply is not a JSON object: {body}"));
    }
    Ok(Output { code: Some(0), stdout: body.to_string(), stderr: String::new() })
}

// ---------------------------------------------------------------------------
// What the hooks said
// ---------------------------------------------------------------------------

/// A verdict on a call from `PreToolUse` or `PermissionRequest`, with the hook's reason. In order:
/// the strictest counts.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Allow(String),
    Ask(String),
    Deny(String),
}

impl Decision {
    fn parts(&self) -> (u8, &str) {
        match self {
            Decision::Allow(reason) => (0, reason),
            Decision::Ask(reason) => (1, reason),
            Decision::Deny(reason) => (2, reason),
        }
    }
}

/// Everything the hooks of one occurrence said, merged. What the fields mean, and whether they mean
/// anything, depends on the event.
#[derive(Debug, Default)]
pub struct Outcome {
    pub decision: Option<Decision>,
    /// Exit code 2 or `"decision": "block"`: the message is not sent, the model may not stop, or the
    /// result comes with this feedback.
    pub block: Option<String>,
    /// Arguments to run the call with instead; the last hook to give some counts.
    pub updated_input: Option<Value>,
    /// What the model gets instead of the result.
    pub updated_output: Option<String>,
    /// For the model.
    pub context: Vec<String>,
    /// For the user.
    pub messages: Vec<String>,
    /// `"continue": false`: the turn ends, for this reason.
    pub stop: Option<String>,
    /// Hooks that could not run, or failed without blocking.
    pub failures: Vec<String>,
}

fn join_reasons(a: &str, b: &str) -> String {
    [a, b].into_iter().filter(|r| !r.is_empty()).collect::<Vec<_>>().join("\n")
}

impl Outcome {
    fn decide(&mut self, new: Decision) {
        let Some(old) = self.decision.take() else {
            self.decision = Some(new);
            return;
        };
        let ((old_weight, old_reason), (new_weight, new_reason)) = (old.parts(), new.parts());
        self.decision = Some(match old_weight.cmp(&new_weight) {
            std::cmp::Ordering::Greater => old,
            std::cmp::Ordering::Less => new,
            std::cmp::Ordering::Equal => {
                let both = join_reasons(old_reason, new_reason);
                match new {
                    Decision::Allow(_) => Decision::Allow(both),
                    Decision::Ask(_) => Decision::Ask(both),
                    Decision::Deny(_) => Decision::Deny(both),
                }
            }
        });
    }

    fn block(&mut self, reason: &str) {
        self.block = Some(join_reasons(self.block.as_deref().unwrap_or_default(), reason));
    }

    /// What the user sees of it, but for what was decided: that shows where it counts.
    pub fn notes(&self, event: Event) -> Vec<HookNote> {
        let name = event.name();
        let failed = self.failures.iter().map(|f| HookNote { text: format!("{name} hook failed: {f}"), bad: true });
        let said = self.messages.iter().map(|m| HookNote { text: format!("{name} hook: {m}"), bad: false });
        failed.chain(said).collect()
    }
}

/// A block's reason and the context, for the events where both are feedback for the model.
pub fn feedback(outcome: &Outcome) -> Vec<String> {
    outcome.block.iter().filter(|b| !b.is_empty()).chain(&outcome.context).cloned().collect()
}

/// Context as the model reads it, named by its event so that under a tool's result it isn't taken
/// for part of it.
pub fn for_model(event: Event, context: &[String]) -> Option<String> {
    (!context.is_empty()).then(|| format!("[{} hook]\n{}", event.name(), context.join("\n\n")))
}

/// The same for the user, who sees what the model was told.
pub fn told(event: Event, context: &[String]) -> Vec<HookNote> {
    let text = (!context.is_empty()).then(|| format!("{} hook told the model: {}", event.name(), context.join("\n\n")));
    text.map(|text| HookNote { text, bad: false }).into_iter().collect()
}

fn interpret(event: Event, ran: Vec<(Handler, Result<Output, String>)>) -> Outcome {
    let mut outcome = Outcome::default();
    for (handler, result) in ran {
        let output = match result {
            Ok(output) => output,
            Err(e) => {
                outcome.failures.push(format!("{}: {e}", handler.describe()));
                continue;
            }
        };
        let (stdout, stderr) = (output.stdout.trim(), output.stderr.trim());
        match output.code {
            Some(0) => match serde_json::from_str::<Value>(stdout) {
                Ok(Value::Object(fields)) => apply(event, &fields, &mut outcome),
                // Plain text is context where Claude Code makes it that, and unread elsewhere.
                _ if !stdout.is_empty() && matches!(event, Event::SessionStart | Event::UserPromptSubmit) => {
                    outcome.context.push(stdout.to_string())
                }
                _ => {}
            },
            Some(2) => match event {
                Event::PreToolUse => outcome.decide(Decision::Deny(stderr.to_string())),
                Event::UserPromptSubmit | Event::Stop | Event::PostToolUse | Event::PostToolUseFailure => outcome.block(stderr),
                Event::SessionStart if !stderr.is_empty() => outcome.messages.push(stderr.to_string()),
                // As in Claude Code: a verdict on a request is the JSON's to give.
                Event::SessionStart | Event::PermissionRequest | Event::Notification => {}
            },
            code => {
                let code = code.map_or("ended by a signal".to_string(), |c| format!("exit code {c}"));
                let why = if stderr.is_empty() { code } else { format!("{code}: {stderr}") };
                outcome.failures.push(format!("{}: {why}", handler.describe()));
            }
        }
    }
    outcome
}

fn apply(event: Event, fields: &Map<String, Value>, outcome: &mut Outcome) {
    let text = |value: Option<&Value>| value.and_then(Value::as_str).unwrap_or_default().to_string();
    if fields.get("continue") == Some(&Value::Bool(false)) {
        outcome.stop = Some(text(fields.get("stopReason")));
    }
    outcome.messages.extend(Some(text(fields.get("systemMessage"))).filter(|m| !m.is_empty()));
    let reason = text(fields.get("reason"));
    match (event, fields.get("decision").and_then(Value::as_str)) {
        // The older spelling of a PreToolUse verdict, which Claude Code still reads.
        (Event::PreToolUse, Some("block")) => outcome.decide(Decision::Deny(reason)),
        (Event::PreToolUse, Some("approve")) => outcome.decide(Decision::Allow(reason)),
        (_, Some("block")) => outcome.block(&reason),
        _ => {}
    }

    let Some(specific) = fields.get("hookSpecificOutput").and_then(Value::as_object) else { return };
    outcome.context.extend(Some(text(specific.get("additionalContext"))).filter(|c| !c.is_empty()));
    let mut decide = |verdict: Option<&Value>, reason: String| match verdict.and_then(Value::as_str) {
        Some("allow") => outcome.decide(Decision::Allow(reason)),
        Some("ask") if event == Event::PreToolUse => outcome.decide(Decision::Ask(reason)),
        Some("deny") => outcome.decide(Decision::Deny(reason)),
        // No verdict: the call goes the usual way.
        _ => {}
    };
    let updated = |from: &Map<String, Value>| from.get("updatedInput").filter(|v| v.is_object()).cloned();
    match event {
        Event::PreToolUse => {
            decide(specific.get("permissionDecision"), text(specific.get("permissionDecisionReason")));
            outcome.updated_input = updated(specific).or(outcome.updated_input.take());
        }
        Event::PermissionRequest => {
            let Some(decision) = specific.get("decision").and_then(Value::as_object) else { return };
            decide(decision.get("behavior"), text(decision.get("message")));
            outcome.updated_input = updated(decision).or(outcome.updated_input.take());
        }
        Event::PostToolUse | Event::PostToolUseFailure => match specific.get("updatedToolOutput") {
            Some(Value::String(output)) => outcome.updated_output = Some(output.clone()),
            Some(Value::Null) | None => {}
            Some(other) => outcome.updated_output = Some(other.to_string()),
        },
        _ => {}
    }
}

#[cfg(test)]
#[path = "hooks_tests.rs"]
mod tests;
