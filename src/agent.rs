//! Sub-agents: the model hands a task over with `sub_agent`, a helper with an empty context does
//! it with its own tools, and the call returns the helper's report. What it buys is a short
//! history: everything the helper reads is dropped when it answers. Adapted from haico's
//! `subagent.rs`.
//!
//! The call waits for the report, however many run: the calls of one reply run together, up to
//! what the model's server takes at once (`Slots`). A report that arrived later, as a message,
//! would find the turn over, or a model that had made the result up meanwhile.
//!
//! A helper writes only where the model tells it to (`write_to`), and no two of one reply write
//! the same file (`Claims`), though any may add to it. Every other call it makes gets past the
//! same gate as the chat's own. It lives in the turn's task, so Stop ends it with the turn.

use crate::compact;
use crate::command;
use crate::controller::Input;
use crate::files::{self, APPEND, Record, WRITES, Written};
use crate::gate::Gate;
use crate::llm::{Client, Reply, refuses_images};
use crate::markdown::split_think;
use crate::mcp;
use crate::page;
use crate::project::{join, today};
use crate::request;
use crate::store::{Chat, DEFAULT_COMPACT_AT, Expert, Message, Server, Step, Store, ToolCall, fallback_title};
use crate::tools::{self, Output, Setup, WebTools};
use crate::turn::LoopGuard;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::Poll;
use tokio::sync::Notify;
use tokio::sync::mpsc::UnboundedSender;

pub const NAME: &str = "sub_agent";

/// What a helper is offered, of what the chat has on; the ones that write only with a
/// `write_to`. Named here rather than "all but": nothing that starts a loop of its own, asks the
/// user, or leaves a job running that nobody would stop.
const TOOLS: [&str; 12] = [
    "web_search",
    "web_get",
    "web_fetch",
    "list_dir",
    "glob",
    "grep",
    "read_file",
    "write_file",
    "edit_file",
    APPEND,
    command::NAME,
    page::NAME,
];

/// Characters of a call's label kept with the chat; a command can be a whole script.
const LABEL: usize = 300;

pub const NO_WRITES: &str = "Writing files is switched off in this chat, so no sub-agent with a `write_to` was started. \
Leave `write_to` out: what it finds comes back in its report.";

/// Whether a chat with these tools has any a helper could work with.
pub fn has_tools(enabled: &[String]) -> bool {
    enabled.iter().any(|n| TOOLS.contains(&n.as_str()) && !WRITES.contains(&n.as_str()))
}

/// The tool as the model is offered it. `at_once` is told so that a model whose helpers take
/// turns doesn't split work up to save time.
pub fn definition(at_once: usize, enabled: &[String], mcp: &[mcp::Tool]) -> Value {
    let on = |name: &str| enabled.iter().any(|n| n == name);
    let mut can: Vec<String> = Vec::new();
    if on("read_file") {
        can.push("read and search the project's files".into());
    }
    if on(command::NAME) {
        can.push("run commands".into());
    }
    if on(page::NAME) {
        can.push("look at web pages of the project".into());
    }
    if on("web_search") || on("web_get") || on("web_fetch") {
        can.push("look things up on the web".into());
    }
    let lent: Vec<String> = mcp.iter().filter(|t| t.read_only && on(&t.name)).map(|t| t.name.clone()).collect();
    if !lent.is_empty() {
        can.push(format!("use {}", join(&lent)));
    }
    let pace = match at_once {
        0 | 1 => "Sub-agents run one at a time here, so they save your context, not time.".to_string(),
        n => format!(
            "Up to {n} run at the same time: for parts that don't depend on each other, make several calls in one reply."
        ),
    };
    let mut properties = json!({
        "title": { "type": "string", "description": "What it is about, in a few words; the user sees it" },
        "task": {
            "type": "string",
            "description": "The whole task, for someone who has seen none of this conversation: what to find out or make, which files, folders, commands or sites to look at, and exactly what to report back. Spell paths out in full."
        }
    });
    let mut writing = String::new();
    if WRITES.iter().any(|n| on(n)) {
        writing.push_str(
            " It can write files only where you say with write_to. Several can share a folder; give each its own files, \
             since none can change a file another has written.",
        );
        if on(APPEND) {
            writing.push_str(
                " To collect findings in one file, name it in the write_to of each and have them all add to it with \
                 append_to_file.",
            );
        }
        properties["write_to"] = json!({
            "type": "array",
            "items": { "type": "string" },
            "description": "Every folder or file it may write to, relative to the project folder, such as [\"research/pricing\", \"research/findings.md\"]. It can write nowhere else, so name a shared file too. Missing folders are created. Leave it out when the report is all you need. Say in the task what to write where."
        });
    }
    json!({
        "type": "function",
        "function": {
            "name": NAME,
            "description": format!(
                "Hand a self-contained task to a sub-agent that starts with an empty context, and get back only its report. \
                 It can {}. What it reads stays out of your context, so use it when answering means reading a lot to keep a \
                 little, and for the parts of a broad task that stand on their own. Not for one small thing you can do \
                 yourself. {pace}{writing}",
                join(&can)
            ),
            "parameters": { "type": "object", "properties": properties, "required": ["title", "task"] }
        }
    })
}

/// What a call names its helper; the start of the task when it doesn't.
pub fn title(args: &Value) -> String {
    let given = args["title"].as_str().map(str::trim).filter(|t| !t.is_empty());
    given.map(str::to_string).unwrap_or_else(|| fallback_title(args["task"].as_str().unwrap_or("Sub-agent")))
}

/// Where a call lets its helper write.
pub fn write_to(args: &Value) -> Vec<String> {
    // A list, since a helper told to write a file of its own and add to a shared one needs both.
    let given = match &args["write_to"] {
        Value::Array(places) => places.iter().filter_map(Value::as_str).collect(),
        // Models given a list to fill in still write a single one plainly.
        one => Vec::from_iter(one.as_str()),
    };
    given.into_iter().map(str::trim).filter(|p| !p.is_empty()).map(str::to_string).collect()
}

/// How many helpers one model runs at once, whichever chats started them. The number can change
/// while some wait: the user sets it, or the server is asked again.
pub struct Slots {
    state: Mutex<(usize, usize)>,
    changed: Notify,
}

impl Slots {
    pub fn new(limit: usize) -> Arc<Slots> {
        Arc::new(Slots { state: Mutex::new((0, limit.max(1))), changed: Notify::new() })
    }

    pub fn limit(&self) -> usize {
        self.state.lock().unwrap().1
    }

    pub fn set_limit(&self, limit: usize) {
        self.state.lock().unwrap().1 = limit.max(1);
        self.changed.notify_waiters();
    }

    /// Waits for a free slot, which is held until the result is dropped.
    pub async fn take(self: &Arc<Self>) -> Slot {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            // Listening before looking, or a slot freed in between would go unnoticed.
            changed.as_mut().enable();
            {
                let mut state = self.state.lock().unwrap();
                if state.0 < state.1 {
                    state.0 += 1;
                    return Slot(self.clone());
                }
            }
            changed.await;
        }
    }
}

pub struct Slot(Arc<Slots>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().0 -= 1;
        self.0.changed.notify_waiters();
    }
}

/// What a turn starts helpers with.
pub struct Helpers {
    /// The chat's model, effort and project, with none of its messages.
    pub chat: Chat,
    pub expert: Option<Expert>,
    pub slots: Arc<Slots>,
    /// Asked how many requests it takes, when the user has not said: a model loaded, or loaded
    /// anew, since the last listing may take another number.
    pub ask: Option<Server>,
    /// How full a helper's context may get, in percent, before it has to report.
    pub compact_at: u64,
}

/// A place in the project a helper may write to.
#[derive(Debug)]
struct Place {
    path: PathBuf,
    shown: String,
}

/// One `sub_agent` call, read and checked.
#[derive(Debug)]
pub struct Task {
    /// Which of the reply's calls it is.
    pub index: usize,
    pub call_id: String,
    pub title: String,
    task: String,
    /// Empty for a helper that only reports.
    places: Vec<Place>,
}

impl Task {
    /// Err with what the model is told when the call can't be carried out, whoever allows it.
    pub fn read(index: usize, call: &ToolCall, setup: &Setup) -> Result<Task, String> {
        let args: Value =
            serde_json::from_str(&call.arguments).map_err(|e| format!("The arguments are not valid JSON: {e}"))?;
        let Some(task) = args["task"].as_str().map(str::trim).filter(|t| !t.is_empty()) else {
            return Err("sub_agent needs a `task`, written for someone who has seen none of this conversation.".into());
        };
        let mut places = Vec::new();
        for place in write_to(&args) {
            let Some(root) = &setup.project else {
                return Err("This chat has no project folder to write to. Leave `write_to` out: what the sub-agent finds \
                            comes back in its report."
                    .into());
            };
            if !setup.enabled.iter().any(|n| WRITES.contains(&n.as_str())) {
                return Err(NO_WRITES.into());
            }
            let (path, shown) = files::resolve(&real(root)?, &place)?;
            places.push(Place { path, shown });
        }
        Ok(Task { index, call_id: call.id.clone(), title: title(&args), task: task.to_string(), places })
    }
}

fn real(root: &Path) -> Result<PathBuf, String> {
    root.canonicalize().map_err(|e| format!("The project folder {} can't be opened: {e}", root.display()))
}

/// Whether `path` is `place` or inside it. Letter case aside: what doesn't exist yet is spelled
/// as the model wrote it, and to Windows `Out` and `out` are one folder.
fn holds(place: &Path, path: &Path) -> bool {
    let parts = |p: &Path| p.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect::<Vec<_>>();
    parts(path).starts_with(&parts(place))
}

/// Who has written which file, among the helpers of one reply. They may share a folder, as
/// models give them one whatever they are told, and each would take the other's file for one
/// left from before.
#[derive(Default)]
pub struct Claims(Mutex<HashMap<String, BTreeSet<usize>>>);

impl Claims {
    /// Whether helper `who` may write to a file, and the claim if this is its first time. One
    /// another helper has written can only be added to, which loses nothing of it.
    fn claim(&self, path: &Path, who: usize, adds: bool) -> Option<Claim<'_>> {
        // As in `holds`: one file, however it is spelled.
        let file = path.to_string_lossy().to_lowercase();
        let mut claims = self.0.lock().unwrap();
        let writers = claims.entry(file.clone()).or_default();
        if !adds && writers.iter().any(|w| *w != who) {
            return None;
        }
        let new = writers.insert(who);
        Some(Claim { claims: self, file, who, new })
    }
}

/// A claim about to be used.
struct Claim<'a> {
    claims: &'a Claims,
    file: String,
    who: usize,
    new: bool,
}

impl Claim<'_> {
    /// Gives it back when nothing came of the write, or the file would be closed to the others
    /// with nobody having written it.
    fn failed(self) {
        if self.new
            && let Some(writers) = self.claims.0.lock().unwrap().get_mut(&self.file)
        {
            writers.remove(&self.who);
        }
    }
}

/// Runs futures side by side in the calling task, so that dropping it drops them all.
pub async fn together<F: Future<Output = ()>>(futures: Vec<F>) {
    let mut running: Vec<Pin<Box<F>>> = futures.into_iter().map(Box::pin).collect();
    std::future::poll_fn(|cx| {
        running.retain_mut(|f| f.as_mut().poll(cx).is_pending());
        if running.is_empty() { Poll::Ready(()) } else { Poll::Pending }
    })
    .await
}

/// A helper at work.
pub struct Agent<'a> {
    pub task: &'a Task,
    /// Shared with the other helpers of the reply.
    pub claims: &'a Claims,
    pub helpers: &'a Helpers,
    pub client: &'a Client,
    pub store: &'a Store,
    pub web: &'a WebTools,
    /// The chat's setup, narrowed by `setup` to the helper's own.
    pub setup: Setup,
    /// Cleared as the helper's: `Gate::agent` is set, and `seen` is the helper's.
    pub gate: Gate,
    pub window: Option<u64>,
    pub loop_limit: u64,
    pub tx: UnboundedSender<Input>,
    pub chat_id: &'a str,
    /// Keeps what a write replaced, for the user to undo.
    pub record: Record,
}

/// The chat's setup as a helper gets it. What it reads is its own: the chat's model has not seen
/// those files, and must not replace one as if it had. Of the MCP tools it gets those that only
/// read: what the others change, no `write_to` holds to a place.
pub fn setup(of: &Setup, task: &Task) -> Setup {
    let reads = |n: &String| of.mcp.iter().any(|t| t.name == *n && t.read_only);
    let offered = |n: &&String| reads(n) || TOOLS.contains(&n.as_str()) && (task.may_write() || !WRITES.contains(&n.as_str()));
    Setup {
        enabled: of.enabled.iter().filter(offered).cloned().collect(),
        search: of.search.clone(),
        client: of.client.clone(),
        base: of.base.clone(),
        project: of.project.clone(),
        shell: of.shell.clone(),
        jobs: Default::default(),
        seen: Default::default(),
        mcp: of.mcp.clone(),
        skills: Default::default(),
        sight: of.sight,
    }
}

/// The images a helper has read. They are in the chat's folder for its requests only: nothing in
/// the chat names them.
struct Images<'a> {
    store: &'a Store,
    chat_id: &'a str,
    names: Vec<String>,
}

impl Drop for Images<'_> {
    fn drop(&mut self) {
        for path in self.names.iter().filter_map(|name| self.store.image_path(self.chat_id, name)) {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Task {
    pub fn may_write(&self) -> bool {
        !self.places.is_empty()
    }

    /// Where it may write, in words.
    fn where_to(&self) -> String {
        let named = |p: &Place| if p.shown == "." { "any place in the project".to_string() } else { p.shown.clone() };
        join(&self.places.iter().map(named).collect::<Vec<_>>())
    }
}

impl Agent<'_> {
    /// Does the task and gives the report. A helper that failed says so in words the model can act
    /// on, with what it has written by then.
    pub async fn run(self) -> Output {
        let written: Arc<Mutex<Vec<String>>> = Arc::default();
        let (list, outer) = (written.clone(), self.record.clone());
        let record: Record = Arc::new(move |file: Written| {
            let mut list = list.lock().unwrap();
            if !list.contains(&file.path) {
                list.push(file.path.clone());
            }
            drop(list);
            outer(file);
        });
        let mut steps = 0;
        let result = self.work(record, &mut steps).await;
        let files = written.lock().unwrap().clone();
        finish(result, steps, &files)
    }

    async fn work(&self, record: Record, steps: &mut usize) -> Result<String, String> {
        let system = self.prompt();
        let tools = self.setup.definitions();
        let mut chat = self.helpers.chat.clone();
        chat.messages.push(Message::user(self.task.task.clone(), Vec::new()));
        let mut guard = LoopGuard::new(self.loop_limit);
        let mut images = Images { store: self.store, chat_id: self.chat_id, names: Vec::new() };
        // 0 leaves the chat's context to the user, who has no say in a helper's.
        let line = Some(self.helpers.compact_at.min(100)).filter(|p| *p > 0).unwrap_or(DEFAULT_COMPACT_AT);
        let limit = self.window.map(|w| w * line / 100);
        // Why it has to stop and report, as it is told.
        let why = loop {
            if limit.is_some_and(|l| compact::used(&chat, &system) > l) {
                break "Your context is nearly full.";
            }
            let mut body = request::body(&chat, &system, self.helpers.expert.as_ref(), self.store);
            body["tools"] = tools.clone();
            let reply = match self.client.stream_chat(body, |_| {}).await {
                Ok(reply) => reply,
                Err(e) => {
                    let error = format!("{e:#}");
                    if !compact::is_overflow(&error) {
                        if request::has_whole_videos(&chat) && refuses_images(&error) {
                            chat.watches = false;
                            continue;
                        }
                        if request::has_read_images(&chat) && refuses_images(&error) {
                            chat.blind = true;
                            continue;
                        }
                        return Err(error);
                    }
                    self.make_room(&mut chat, &system).await;
                    break "Your context is full.";
                }
            };
            if reply.tool_calls.is_empty() {
                match report(&reply) {
                    Some(report) => return Ok(report),
                    None => break "You replied with nothing.",
                }
            }
            chat.context_tokens = reply.usage.as_ref().and_then(|u| u["total_tokens"].as_u64()).or(chat.context_tokens);
            let calls = reply.tool_calls.clone();
            let content = split_think(&reply.content).1.to_string();
            let mut message = Message { content, tool_calls: reply.tool_calls, ..Message::assistant() };
            for (call, done) in calls.iter().zip(&mut message.tool_calls) {
                guard.observe(&call.name, &call.arguments);
                let (mut out, notes) = self.call(*steps, call, record.clone()).await;
                *steps += 1;
                done.images = out.keep_images(self.store, self.chat_id);
                images.names.extend(done.images.iter().cloned());
                done.result = Some(out.text);
                done.error = out.error;
                done.note = (!notes.is_empty()).then(|| notes.join("\n\n"));
                // It ends the whole turn, which has no use for a report any more.
                if let Some(why) = self.gate.hooks.stopped() {
                    return Err(why);
                }
            }
            if let (Some(last), Some(nudge)) = (message.tool_calls.last_mut(), guard.nudge()) {
                last.note = Some(last.note.take().map_or(nudge.clone(), |note| format!("{note}\n\n{nudge}")));
            }
            chat.messages.push(message);
            if guard.stuck().is_some() {
                break "You keep making the same call.";
            }
        };
        // Offered no tools: a request that has them invites another call.
        chat.messages.push(Message::user(
            format!("{why} Stop now and give your report from what you have found so far. Say plainly what you did not get to."),
            Vec::new(),
        ));
        let body = request::body(&chat, &system, self.helpers.expert.as_ref(), self.store);
        match self.client.stream_chat(body, |_| {}).await {
            Ok(reply) => report(&reply).ok_or_else(|| "it gave no report when it was asked for one".to_string()),
            Err(e) => Err(format!("{e:#}")),
        }
    }

    /// Has notes take the place of the older steps, after the server refused the request for its
    /// length: the one for the report would be refused as well.
    async fn make_room(&self, chat: &mut Chat, system: &str) {
        let used = compact::used(chat, system);
        if let Some(plan) = compact::plan(chat, Some(used / 2), Some(self.window.map_or(used, |w| w.min(used))))
            && let Ok(notes) = compact::write(self.client, plan.body).await
        {
            let compaction = compact::compaction(chat, plan.at, &notes);
            chat.compactions.push(compaction);
        }
    }

    /// Runs one of the helper's calls, its `step`th. Gives what hooks have to say of it too.
    async fn call(&self, step: usize, call: &ToolCall, record: Record) -> (Output, Vec<String>) {
        let (chat_id, index) = (self.chat_id.to_string(), self.task.index);
        let label = tools::label(&call.name, &call.arguments);
        let label = match label.char_indices().nth(LABEL) {
            Some((cut, _)) => format!("{}…", &label[..cut]),
            None => label,
        };
        let begun = Step { tool: call.name.clone(), label, done: false, error: false, verdict: None };
        let _ = self.tx.send(Input::Step { chat_id: chat_id.clone(), index, step: begun });
        let mut notes = Vec::new();
        let out = match self.may(call) {
            Err(why) => Output::err(why),
            Ok(claim) => match self.gate.clear(step, &call.name, &call.arguments).await {
                Err(refused) => {
                    claim.into_iter().for_each(Claim::failed);
                    Output::err(refused)
                }
                Ok(cleared) => {
                    notes = cleared.notes;
                    let (out, ran) = match cleared.arguments {
                        None => (self.run_claimed(call, claim, record).await, call.clone()),
                        // Held to its places again, or a hook could move a write out of them.
                        Some(arguments) => {
                            claim.into_iter().for_each(Claim::failed);
                            let call = ToolCall { arguments, ..call.clone() };
                            let out = match self.may(&call) {
                                Err(why) => Output::err(why),
                                Ok(claim) => self.run_claimed(&call, claim, record).await,
                            };
                            (out, call)
                        }
                    };
                    let mut out = out;
                    notes.extend(self.gate.after(step, &ran.name, &ran.arguments, &mut out).await);
                    out
                }
            },
        };
        let _ = self.tx.send(Input::StepDone { chat_id, index, step, error: out.error });
        (out, notes)
    }

    async fn run_claimed(&self, call: &ToolCall, claim: Option<Claim<'_>>, record: Record) -> Output {
        let out = self.web.call(&self.setup, &call.name, &call.arguments, None, Some(record)).await;
        if let Some(claim) = claim.filter(|_| out.error) {
            claim.failed();
        }
        out
    }

    /// Whether the call is one the helper may make at all, before anybody is asked about it; a
    /// write comes with its claim on the file.
    fn may(&self, call: &ToolCall) -> Result<Option<Claim<'_>>, String> {
        if !self.setup.enabled.contains(&call.name) {
            return Err(format!("`{}` is not available to you. Your tools are: {}.", call.name, self.setup.enabled.join(", ")));
        }
        let Some(root) = self.setup.project.as_ref().filter(|_| WRITES.contains(&call.name.as_str())) else {
            return Ok(None);
        };
        let args: Value = serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
        let (path, shown) = files::resolve(&real(root)?, args["path"].as_str().map(str::trim).unwrap_or_default())?;
        if !self.task.places.iter().any(|p| holds(&p.path, &path)) {
            return Err(format!(
                "ERROR: nothing was written; {shown} is not where you may write, which is {}. Name a file by its whole path \
                 from the project folder.",
                self.task.where_to()
            ));
        }
        let claim = self.claims.claim(&path, self.task.index, call.name == APPEND);
        claim.map(Some).ok_or_else(|| {
            let add = self.setup.enabled.iter().any(|n| n == APPEND);
            format!(
                "ERROR: nothing was written; another sub-agent working beside you has written {shown}, and you would undo \
                 its work. Use another file name{}.",
                if add { ", or add to this one with append_to_file" } else { "" }
            )
        })
    }

    fn prompt(&self) -> String {
        let mut text = PROMPT.to_string();
        let on = |name: &str| self.setup.enabled.iter().any(|n| n == name);
        if self.task.may_write() && on(APPEND) {
            text.push_str(
                "\n- To note findings as you go, or in a file that others add to as well, use append_to_file: it changes \
                 nothing already there.",
            );
        }
        text.push_str(match (self.task.may_write(), on(command::NAME)) {
            (true, true) => "\n- Write files with the file tools only, never with a command.",
            (true, false) => "",
            (false, true) => {
                "\n- You cannot change files, with a command either: no redirects into files, nothing that installs, commits or \
                 deletes. If the task needs a change, say in your report which and where."
            }
            (false, false) => "\n- You cannot change files. If the task needs a change, say in your report which and where.",
        });
        text.push_str(&format!("\n\n# Environment\nToday is {}. Platform: {}.", today(), std::env::consts::OS));
        if let Some(dir) = &self.setup.project {
            text.push_str(&format!(
                " You work in the project folder {}; paths are relative to it, and nothing outside it can be reached.",
                dir.display()
            ));
            if self.task.may_write() {
                text.push_str(&format!(
                    " You may write to {}, and nowhere else; name files there by their whole path from the project folder.",
                    self.task.where_to()
                ));
            }
        }
        if let (Ok(shell), true) = (&self.setup.shell, on(command::NAME)) {
            text.push_str(&format!(" {}", shell.syntax_note()));
        }
        text
    }
}

const PROMPT: &str = "\
You are a sub-agent working for another AI assistant, which is in the middle of a task for its user. It has handed you \
one self-contained task. Do it with your tools and report back.

Your context is your own and is thrown away when you answer: the assistant sees only your report. So read as much as the \
task needs, and make the report short and exact.

# How to work
- Search first and read the parts that matter, rather than reading long files or pages from top to bottom.
- Several calls that don't depend on each other can be made in one reply.
- Stop as soon as the task is done. Do not keep exploring after the question is settled.
- There is nobody to ask, neither the assistant nor the user. Do not announce what you will do: either call a tool or give \
the report.
- A reply without a tool call is your report and ends your work. Answer exactly what the task asked, in the shape it asked \
for, without an introduction. Quote the lines, names, numbers and errors the answer turns on, with file paths and line \
numbers or URLs. If you wrote files, say what is in each rather than repeating it.
- If you could not find something or could not finish, say so plainly. \"Not found\" is worth more than a guess.";

/// A reply's text as a report; None when there is none.
fn report(reply: &Reply) -> Option<String> {
    let text = split_think(&reply.content).1.trim().to_string();
    if text.is_empty() {
        return None;
    }
    Some(match reply.finish_reason.as_deref() {
        Some("length") => format!("{text}\n\n[haico] The report was cut off here: it reached the token limit."),
        _ => text,
    })
}

/// What the chat's model gets. The files are the ones that were written, not the ones the helper
/// says it wrote.
fn finish(result: Result<String, String>, steps: usize, files: &[String]) -> Output {
    let calls = format!("{steps} tool call{}", if steps == 1 { "" } else { "s" });
    let wrote = match files {
        [] => "It wrote no files.".to_string(),
        files => format!("Files it wrote: {}.", files.join(", ")),
    };
    match result {
        Ok(report) => Output::ok(format!(
            "{report}\n\n[haico] The sub-agent made {calls}. {wrote} What it read is not in your context: read a file \
             yourself before you change it."
        )),
        Err(error) => Output::err(format!(
            "The sub-agent failed after {calls}: {error}\n{wrote} Nothing else of its work reached you. Hand the task over \
             again if the error looks temporary, or do it yourself."
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_place_holds_what_is_in_it_however_it_is_spelled() {
        let held = |place: &str, path: &str| holds(Path::new(place), Path::new(path));
        assert!(held("C:/p/out", "C:/p/Out/a.md") && held("C:/p/out/a.md", "C:/p/out/a.md"));
        // A name that only begins the same is another folder.
        assert!(!held("C:/p/out", "C:/p/output/a.md") && !held("C:/p/out/a", "C:/p/out"));
    }

    #[test]
    fn a_file_belongs_to_the_helper_that_wrote_it_and_all_may_add_to_it() {
        let claims = Claims::default();
        let (mine, shared) = (Path::new("C:/p/out/mine.md"), Path::new("C:/p/out/shared.md"));
        assert!(claims.claim(mine, 0, false).is_some() && claims.claim(mine, 0, false).is_some());
        assert!(claims.claim(Path::new("C:/p/Out/Mine.md"), 1, false).is_none());
        // Added to by two, it can be rewritten by neither.
        assert!(claims.claim(shared, 0, true).is_some() && claims.claim(shared, 1, true).is_some());
        assert!(claims.claim(shared, 0, false).is_none() && claims.claim(shared, 2, true).is_some());
        // A write that failed leaves the file to others, but not one that worked before it.
        let other = Path::new("C:/p/out/other.md");
        claims.claim(other, 0, false).unwrap().failed();
        assert!(claims.claim(other, 1, false).is_some());
        claims.claim(other, 1, false).unwrap().failed();
        assert!(claims.claim(other, 0, false).is_none());
    }

    #[tokio::test]
    async fn slots_follow_a_limit_that_changes_while_some_wait() {
        let slots = Slots::new(1);
        let first = slots.take().await;
        let soon = |slots: &Arc<Slots>| {
            let slots = slots.clone();
            async move { tokio::time::timeout(Duration::from_millis(50), slots.take()).await.ok() }
        };
        assert!(soon(&slots).await.is_none());
        let waiting = tokio::spawn({
            let slots = slots.clone();
            async move { slots.take().await }
        });
        tokio::task::yield_now().await;
        slots.set_limit(2);
        let second = waiting.await.unwrap();
        assert!(soon(&slots).await.is_none());
        // Lowered: the ones at work finish, and nobody new starts until enough have.
        slots.set_limit(1);
        drop(first);
        assert!(soon(&slots).await.is_none());
        drop(second);
        assert!(soon(&slots).await.is_some());
    }

    #[test]
    fn the_model_is_told_how_many_run_and_offered_writing_only_with_it() {
        let enabled = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let web = enabled(&["web_search", NAME]);
        let one = definition(1, &web, &[])["function"].clone();
        assert!(one["description"].as_str().unwrap().contains("one at a time"));
        assert!(one["parameters"]["properties"]["write_to"].is_null());
        let four = definition(4, &enabled(&["read_file", "write_file"]), &[])["function"].clone();
        assert!(four["description"].as_str().unwrap().contains("Up to 4"));
        assert!(four["parameters"]["properties"]["write_to"].is_object());
        assert!(has_tools(&web) && !has_tools(&enabled(&["write_file", "todo_write"])));
    }
}
