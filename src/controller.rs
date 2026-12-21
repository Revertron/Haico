//! The app's state and logic, as one actor on the tokio runtime.
//!
//! The view sends commands (`UiCmd`) and gets `Event`s back; nothing here knows about GPUI
//! or the window. A turn runs as its own task and reports to the actor through the same
//! channel, so the actor is the only owner of the chats. An agent loop with tools can later
//! be a different turn runner speaking the same events.

use crate::files;
use crate::gate::{Access, Answer, Approval, Gate, SharedAccess, Stage};
use crate::llm::{self, Chunk, Client, ModelInfo};
use crate::markdown;
use crate::shell::Shell;
use crate::store::{Chat, Config, Folder, Message, Mode, Policies, Policy, Role, Stats, Store, ToolCall, Verdict, now_ms, policy};
use crate::tools::{self, WebTools};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

/// How often a streaming reply is re-rendered in the view.
const FLUSH_EVERY: Duration = Duration::from_millis(100);
/// How much of a running command's output its card shows, from the end; the model gets the
/// whole result (`command.rs`) once the command is done.
const LIVE_TAIL: usize = 20_000;
pub const IMAGE_EXTENSIONS: [&str; 4] = ["png", "jpg", "jpeg", "gif"];

#[derive(Debug)]
pub enum UiCmd {
    Ready,
    OpenChat { id: String },
    DeleteChat { id: String },
    RenameChat { id: String, title: String },
    /// `folder` files a new chat; a message to an existing chat leaves it where it is.
    Send { chat_id: Option<String>, text: String, attachments: Vec<u64>, options: ChatOptions, folder: Option<String> },
    Stop { chat_id: String },
    Regenerate { chat_id: String, options: ChatOptions },
    EditLast { chat_id: String, text: String, options: ChatOptions },
    DeleteMessage { chat_id: String, index: usize },
    ListModels { server: String },
    ProbeServer { server: crate::store::Server },
    SaveSettings { config: Config },
    SetTheme { theme: String },
    PickImages,
    /// Asks for a directory and makes a project of it, starting with these options and filed
    /// in `folder`.
    PickProject { options: ChatOptions, folder: Option<String> },
    /// Makes a folder, and files `with_chat` in it (its "Move to folder › New folder…").
    CreateFolder { name: String, with_chat: Option<String> },
    RenameFolder { id: String, name: String },
    /// Removes a folder; its chats and projects go with it or are unfiled.
    DeleteFolder { id: String, with_contents: bool },
    SetFolderCollapsed { id: String, collapsed: bool },
    /// Files a chat or project in a folder, or unfiles it with None.
    MoveChat { id: String, folder: Option<String> },
    RemoveAttachment { id: u64 },
    ExportChat { id: String },
    /// The user's answer to the call a chat is waiting on.
    Answer { chat_id: String, answer: Answer },
    /// The mode or a tool's policy changed in a chat; it applies at once, mid-turn too.
    SetAccess { chat_id: String, mode: Mode, policies: Policies },
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatOptions {
    pub server: String,
    pub model: String,
    pub expert: String,
    pub effort: Option<String>,
    pub mode: Mode,
    /// Each tool's policy where it isn't the default.
    pub policies: Policies,
}

/// What the view is told.
pub enum Event {
    Init { version: &'static str, config: Config, chats: Vec<ChatMeta>, folders: Vec<Folder> },
    Config(Config),
    Chats(Vec<ChatMeta>),
    Folders(Vec<Folder>),
    /// A chat to show in full; `turn` when a reply has just started in it.
    Chat { chat: ChatView, turn: bool },
    /// One message of a chat changed: the one being written, or one just finished.
    Msg { chat_id: String, index: usize, msg: MessageView, context_tokens: Option<u64> },
    Busy { chat_id: String, busy: bool },
    Models { server: String, result: Result<Vec<ModelInfo>, String> },
    /// An image added to the composer, for its thumbnail.
    Attachment { id: u64, name: String, ext: String, bytes: Arc<Vec<u8>> },
    Toast(String),
    /// The answer to `UiCmd::ProbeServer`: how many models the server listed.
    Probe(Result<usize, String>),
    /// A chat now waits for the user's answer about a call, or no longer does.
    Approval { chat_id: String, approval: Option<Approval> },
}

/// A chat as the sidebar lists it.
#[derive(Clone, Debug)]
pub struct ChatMeta {
    pub id: String,
    pub title: String,
    pub updated: u64,
    pub busy: bool,
    pub project: Option<PathBuf>,
    /// The sidebar folder's id; None when unfiled.
    pub folder: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ChatView {
    pub id: String,
    pub title: String,
    /// The folder, when the chat is a project.
    pub project: Option<PathBuf>,
    pub options: ChatOptions,
    pub context_tokens: Option<u64>,
    pub busy: bool,
    pub messages: Vec<MessageView>,
    /// The call the chat waits on the user about.
    pub approval: Option<Approval>,
}

#[derive(Clone, Debug)]
pub struct MessageView {
    pub role: Role,
    /// The answer, without an inline `<think>` preamble.
    pub text: String,
    pub reasoning: String,
    /// Reasoning is being written and no answer has started yet.
    pub thinking: bool,
    pub streaming: bool,
    pub images: Vec<PathBuf>,
    pub stats: Option<Stats>,
    pub error: Option<String>,
    pub stopped: bool,
    pub tools: Vec<ToolView>,
    /// Tool calls the model is still writing out, while it streams.
    pub drafting: Vec<ToolDraft>,
}

/// A tool call still being generated.
#[derive(Clone, Debug)]
pub struct ToolDraft {
    /// Empty until the name has arrived.
    pub name: String,
    /// What the call is about, once that much of it has arrived.
    pub label: Option<String>,
    /// Bytes of arguments so far.
    pub bytes: usize,
}

#[derive(Clone, Debug)]
pub struct ToolView {
    pub name: String,
    /// What the call was about: the query or the URL.
    pub label: String,
    pub result: Option<String>,
    pub error: bool,
    /// Being reviewed or waiting for the user, while it is.
    pub stage: Option<Stage>,
    pub verdict: Option<Verdict>,
    /// A running command's output so far (the last `LIVE_TAIL` of it).
    pub live: Option<String>,
}

pub enum Input {
    Ui(UiCmd),
    Chunk { chat_id: String, chunk: Chunk },
    Done { chat_id: String, result: Result<(llm::Reply, Stats), String> },
    /// A reply that called tools; they run next.
    Round { chat_id: String, reply: llm::Reply, stats: Stats },
    ToolResult { chat_id: String, index: usize, text: String, error: bool, note: Option<String> },
    /// The tool results are in and the model is asked again.
    NextRound { chat_id: String },
    Title { chat_id: String, title: String },
    Models { server: String, result: Result<Vec<ModelInfo>, String> },
    Attach(Vec<PathBuf>),
    /// An image pasted from the clipboard, as bytes in the format its extension names.
    Paste { ext: String, bytes: Vec<u8> },
    /// A directory to make a project of, and the sidebar folder to file it in.
    NewProject { dir: PathBuf, options: ChatOptions, folder: Option<String> },
    /// A call that waits for the user, and where their answer goes.
    Ask { chat_id: String, approval: Approval, reply: tokio::sync::oneshot::Sender<Answer> },
    /// A call started or stopped being reviewed or waiting.
    Stage { chat_id: String, index: usize, stage: Option<Stage> },
    /// How a call that had to be cleared was answered.
    Verdict { chat_id: String, index: usize, verdict: Verdict },
    /// More of a running command's output.
    ToolOutput { chat_id: String, index: usize, text: String },
}

/// An image waiting in the composer; it gets a file in the chat's folder when sent.
struct Attachment {
    name: String,
    ext: String,
    bytes: Arc<Vec<u8>>,
}

struct Turn {
    task: tokio::task::JoinHandle<()>,
    started: Instant,
    reasoning_started: Option<Instant>,
    reasoning_ended: Option<Instant>,
    /// This round's tool calls as they stream in, name and arguments; shown, never saved.
    drafts: Vec<(String, String)>,
    /// The call being reviewed or waiting for the user.
    stage: Option<(usize, Stage)>,
    /// The running command's output so far, by its call's index; shown, never saved.
    live: Option<(usize, String)>,
}

pub struct Controller {
    store: Store,
    config: Config,
    chats: Vec<Chat>,
    /// The sidebar's folders, by name.
    folders: Vec<Folder>,
    turns: HashMap<String, Turn>,
    /// New chats still to be named: the first message and the options it went with. Asked
    /// only once the reply is done, so the request neither races the model's loading nor
    /// shares the GPU with the reply and skews its speed.
    untitled: HashMap<String, (String, ChatOptions)>,
    dirty: HashSet<String>,
    /// Chats whose running command printed more since the last flush.
    dirty_live: HashSet<String>,
    /// Each chat's permissions for this session, made when first needed.
    access: HashMap<String, SharedAccess>,
    /// The call each chat waits on the user about, and where the answer goes.
    asking: HashMap<String, (Approval, tokio::sync::oneshot::Sender<Answer>)>,
    /// Each project's background jobs, which outlive the turn that started them.
    jobs: HashMap<String, crate::command::SharedJobs>,
    attachments: Vec<(u64, Attachment)>,
    next_attachment: u64,
    events: UnboundedSender<Event>,
    tx: UnboundedSender<Input>,
    web: WebTools,
    /// Context window by (server, model id), from the last model listing.
    context_lengths: HashMap<(String, String), u64>,
}

impl Controller {
    pub fn new(store: Store, events: UnboundedSender<Event>, tx: UnboundedSender<Input>) -> Controller {
        let config = store.load_config();
        let chats = store.load_chats();
        let mut folders = store.load_folders();
        sort_folders(&mut folders);
        Controller {
            store,
            config,
            chats,
            folders,
            turns: HashMap::new(),
            untitled: HashMap::new(),
            dirty: HashSet::new(),
            dirty_live: HashSet::new(),
            access: HashMap::new(),
            asking: HashMap::new(),
            jobs: HashMap::new(),
            attachments: Vec::new(),
            next_attachment: 1,
            events,
            tx,
            web: WebTools::new(),
            context_lengths: HashMap::new(),
        }
    }

    pub fn theme(&self) -> String {
        self.config.theme.clone()
    }

    pub async fn run(mut self, mut rx: UnboundedReceiver<Input>) {
        let mut tick = tokio::time::interval(FLUSH_EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                input = rx.recv() => match input {
                    Some(input) => self.handle(input),
                    None => break,
                },
                _ = tick.tick(), if !self.dirty.is_empty() || !self.dirty_live.is_empty() => self.flush(),
            }
        }
    }

    fn emit(&self, event: Event) {
        let _ = self.events.send(event);
    }

    fn toast(&self, text: impl Into<String>) {
        self.emit(Event::Toast(text.into()));
    }

    fn chat(&mut self, id: &str) -> Option<&mut Chat> {
        self.chats.iter_mut().find(|c| c.id == id)
    }

    fn handle(&mut self, input: Input) {
        match input {
            Input::Ui(cmd) => self.handle_ui(cmd),
            Input::Attach(paths) => self.attach(paths),
            Input::Paste { ext, bytes } => self.paste(ext, bytes),
            Input::NewProject { dir, options, folder } => self.new_project(dir, options, folder),
            Input::Chunk { chat_id, chunk } => self.on_chunk(chat_id, chunk),
            Input::Done { chat_id, result } => self.on_done(chat_id, result),
            Input::Round { chat_id, reply, stats } => {
                if !self.turns.contains_key(&chat_id) {
                    return;
                }
                self.dirty.remove(&chat_id);
                self.finish_reply(&chat_id, reply, stats);
                self.emit_last_message(&chat_id, false);
            }
            Input::ToolResult { chat_id, index, text, error, note } => {
                if !self.turns.contains_key(&chat_id) {
                    return;
                }
                if let Some(turn) = self.turns.get_mut(&chat_id)
                    && turn.live.as_ref().is_some_and(|(i, _)| *i == index)
                {
                    turn.live = None;
                }
                let Some(chat) = self.chat(&chat_id) else { return };
                if let Some(call) = chat.messages.last_mut().and_then(|m| m.tool_calls.get_mut(index)) {
                    call.result = Some(text);
                    call.error = error;
                    call.note = note;
                }
                let chat = chat.clone();
                self.save(&chat);
                self.emit_last_message(&chat_id, false);
            }
            Input::Ask { chat_id, approval, reply } => {
                if !self.turns.contains_key(&chat_id) {
                    return;
                }
                self.emit(Event::Approval { chat_id: chat_id.clone(), approval: Some(approval.clone()) });
                self.asking.insert(chat_id, (approval, reply));
            }
            Input::Stage { chat_id, index, stage } => {
                let Some(turn) = self.turns.get_mut(&chat_id) else { return };
                turn.stage = stage.map(|s| (index, s));
                self.emit_last_message(&chat_id, false);
            }
            Input::Verdict { chat_id, index, verdict } => {
                if !self.turns.contains_key(&chat_id) {
                    return;
                }
                let Some(chat) = self.chat(&chat_id) else { return };
                if let Some(call) = chat.messages.last_mut().and_then(|m| m.tool_calls.get_mut(index)) {
                    call.verdict = Some(verdict);
                }
                let chat = chat.clone();
                self.save(&chat);
                self.emit_last_message(&chat_id, false);
            }
            Input::ToolOutput { chat_id, index, text } => {
                let Some(turn) = self.turns.get_mut(&chat_id) else { return };
                match &mut turn.live {
                    Some((i, live)) if *i == index => live.push_str(&text),
                    _ => turn.live = Some((index, text)),
                }
                if let Some((_, live)) = &mut turn.live
                    && live.len() > LIVE_TAIL
                {
                    let mut cut = live.len() - LIVE_TAIL;
                    while !live.is_char_boundary(cut) {
                        cut += 1;
                    }
                    live.drain(..cut);
                }
                self.dirty_live.insert(chat_id);
            }
            Input::NextRound { chat_id } => {
                let Some(turn) = self.turns.get_mut(&chat_id) else { return };
                turn.reasoning_started = None;
                turn.reasoning_ended = None;
                turn.drafts.clear();
                turn.stage = None;
                turn.live = None;
                let Some(chat) = self.chat(&chat_id) else { return };
                chat.messages.push(Message::assistant());
                self.emit_last_message(&chat_id, true);
            }
            Input::Title { chat_id, title } => {
                if let Some(chat) = self.chat(&chat_id) {
                    chat.title = title;
                    let chat = chat.clone();
                    self.save(&chat);
                    self.emit_chat_list();
                }
            }
            Input::Models { server, result } => match result {
                Ok(models) => {
                    for m in &models {
                        if let Some(n) = m.context_length {
                            self.context_lengths.insert((server.clone(), m.id.clone()), n);
                        }
                    }
                    self.emit(Event::Models { server, result: Ok(models) })
                }
                Err(error) => self.emit(Event::Models { server, result: Err(error) }),
            },
        }
    }

    fn handle_ui(&mut self, cmd: UiCmd) {
        match cmd {
            UiCmd::Ready => self.emit(Event::Init {
                version: env!("CARGO_PKG_VERSION"),
                config: self.config.clone(),
                chats: self.chat_list(),
                folders: self.folders.clone(),
            }),
            UiCmd::OpenChat { id } => {
                if let Some(chat) = self.chats.iter().find(|c| c.id == id) {
                    self.emit(Event::Chat { chat: self.chat_view(chat), turn: false });
                }
            }
            UiCmd::DeleteChat { id } => {
                self.delete_chat(&id);
                self.emit_chat_list();
            }
            UiCmd::CreateFolder { name, with_chat } => {
                let name = name.trim().to_string();
                if name.is_empty() {
                    return;
                }
                let id = format!("{:x}", now_ms());
                self.folders.push(Folder { id: id.clone(), name, collapsed: false });
                self.save_folders();
                if let Some(chat_id) = with_chat {
                    self.move_chat(&chat_id, Some(id));
                    self.emit_chat_list();
                }
            }
            UiCmd::RenameFolder { id, name } => {
                let name = name.trim().to_string();
                if let Some(folder) = self.folders.iter_mut().find(|f| f.id == id).filter(|_| !name.is_empty()) {
                    folder.name = name;
                    self.save_folders();
                }
            }
            UiCmd::DeleteFolder { id, with_contents } => {
                let filed: Vec<String> =
                    self.chats.iter().filter(|c| c.folder.as_deref() == Some(id.as_str())).map(|c| c.id.clone()).collect();
                for chat_id in filed {
                    if with_contents {
                        self.delete_chat(&chat_id);
                    } else {
                        self.move_chat(&chat_id, None);
                    }
                }
                self.folders.retain(|f| f.id != id);
                self.save_folders();
                self.emit_chat_list();
            }
            UiCmd::SetFolderCollapsed { id, collapsed } => {
                if let Some(folder) = self.folders.iter_mut().find(|f| f.id == id) {
                    folder.collapsed = collapsed;
                    // The view has already drawn it; only kept for the next start.
                    if let Err(e) = self.store.save_folders(&self.folders) {
                        self.toast(format!("Saving folders failed: {e:#}"));
                    }
                }
            }
            UiCmd::MoveChat { id, folder } => {
                self.move_chat(&id, folder);
                self.emit_chat_list();
            }
            UiCmd::RenameChat { id, title } => {
                let title = title.trim().to_string();
                if title.is_empty() {
                    return;
                }
                self.untitled.remove(&id);
                if let Some(chat) = self.chat(&id) {
                    chat.title = title;
                    let chat = chat.clone();
                    self.save(&chat);
                    self.emit_chat_list();
                }
            }
            UiCmd::Send { chat_id, text, attachments, options, folder } => {
                self.send(chat_id, text, attachments, options, folder)
            }
            UiCmd::Stop { chat_id } => {
                self.stop_asking(&chat_id);
                if let Some(turn) = self.turns.remove(&chat_id) {
                    turn.task.abort();
                    let elapsed = turn.started.elapsed();
                    if let Some(chat) = self.chat(&chat_id) {
                        if let Some(last) = chat.messages.last_mut().filter(|m| m.role == Role::Assistant) {
                            last.stopped = true;
                            last.stats = Some(Stats { duration_ms: elapsed.as_millis() as u64, model: chat.model.clone(), ..Default::default() });
                        }
                        let chat = chat.clone();
                        self.save(&chat);
                        self.emit_last_message(&chat_id, false);
                    }
                    self.emit_busy(&chat_id);
                }
            }
            UiCmd::Regenerate { chat_id, options } => {
                if self.turns.contains_key(&chat_id) {
                    return;
                }
                let Some(chat) = self.chat(&chat_id) else { return };
                while chat.messages.last().is_some_and(|m| m.role == Role::Assistant) {
                    chat.messages.pop();
                }
                if chat.messages.is_empty() {
                    return;
                }
                self.start_turn(&chat_id, options);
            }
            UiCmd::EditLast { chat_id, text, options } => {
                if self.turns.contains_key(&chat_id) || text.trim().is_empty() {
                    return;
                }
                let Some(chat) = self.chat(&chat_id) else { return };
                let Some(index) = chat.messages.iter().rposition(|m| m.role == Role::User) else { return };
                let images = chat.messages[index].images.clone();
                chat.messages.truncate(index);
                chat.messages.push(Message::user(text, images));
                self.start_turn(&chat_id, options);
            }
            UiCmd::DeleteMessage { chat_id, index } => {
                if self.turns.contains_key(&chat_id) {
                    return;
                }
                let Some(chat) = self.chat(&chat_id) else { return };
                if index >= chat.messages.len() {
                    return;
                }
                // A reply that used tools spans several assistant messages; they go together.
                let (mut start, mut end) = (index, index + 1);
                if chat.messages[index].role == Role::Assistant {
                    while start > 0 && chat.messages[start - 1].role == Role::Assistant {
                        start -= 1;
                    }
                    while end < chat.messages.len() && chat.messages[end].role == Role::Assistant {
                        end += 1;
                    }
                }
                chat.messages.drain(start..end);
                // The meter showed the last exchange; it is known again after the next one.
                chat.context_tokens = None;
                let chat = chat.clone();
                self.save(&chat);
                self.store.prune_images(&chat);
                self.emit(Event::Chat { chat: self.chat_view(&chat), turn: false });
            }
            UiCmd::ListModels { server } => self.list_models(server),
            UiCmd::ProbeServer { server } => {
                let events = self.events.clone();
                tokio::spawn(async move {
                    let result = Client::new(&server).list_models(&server.kind).await;
                    let _ = events.send(Event::Probe(result.map(|m| m.len()).map_err(|e| format!("{e:#}"))));
                });
            }
            UiCmd::SaveSettings { config } => {
                self.config = config;
                self.save_config();
                self.emit(Event::Config(self.config.clone()));
            }
            UiCmd::SetTheme { theme } => {
                self.config.theme = theme;
                self.save_config();
            }
            UiCmd::PickImages => {
                let tx = self.tx.clone();
                tokio::spawn(async move {
                    let picked = rfd::AsyncFileDialog::new()
                        .add_filter("Images", &IMAGE_EXTENSIONS)
                        .set_title("Attach images")
                        .pick_files()
                        .await;
                    if let Some(files) = picked {
                        let _ = tx.send(Input::Attach(files.iter().map(|f| f.path().to_path_buf()).collect()));
                    }
                });
            }
            UiCmd::PickProject { options, folder } => {
                let tx = self.tx.clone();
                tokio::spawn(async move {
                    let picked = rfd::AsyncFileDialog::new().set_title("Open a folder as a project").pick_folder().await;
                    if let Some(dir) = picked {
                        let _ = tx.send(Input::NewProject { dir: dir.path().to_path_buf(), options, folder });
                    }
                });
            }
            UiCmd::RemoveAttachment { id } => self.attachments.retain(|(i, _)| *i != id),
            UiCmd::ExportChat { id } => self.export(id),
            UiCmd::Answer { chat_id, answer } => {
                if let Some((_, reply)) = self.asking.remove(&chat_id) {
                    let _ = reply.send(answer);
                    self.emit(Event::Approval { chat_id, approval: None });
                }
            }
            UiCmd::SetAccess { chat_id, mode, policies } => {
                if let Some(access) = self.access.get(&chat_id) {
                    let mut access = access.lock().unwrap();
                    access.mode = mode;
                    access.policies = policies.clone();
                }
                // Switched to Auto while a call waits: the reviewer answers it instead.
                if mode == Mode::Auto
                    && let Some((_, reply)) = self.asking.remove(&chat_id)
                {
                    let _ = reply.send(Answer::Review);
                    self.emit(Event::Approval { chat_id: chat_id.clone(), approval: None });
                }
                if let Some(chat) = self.chat(&chat_id).filter(|c| c.mode != mode || c.policies != policies) {
                    chat.mode = mode;
                    chat.policies = policies;
                    let chat = chat.clone();
                    self.save(&chat);
                }
            }
        }
    }

    /// A chat's permissions for this session, made from what it was saved with.
    fn access_for(&mut self, chat_id: &str) -> SharedAccess {
        if let Some(access) = self.access.get(chat_id) {
            return access.clone();
        }
        let (mode, policies) = self.chat(chat_id).map(|c| (c.mode, c.policies.clone())).unwrap_or_default();
        let access = Arc::new(std::sync::Mutex::new(Access::new(mode, policies)));
        self.access.insert(chat_id.to_string(), access.clone());
        access
    }

    /// Drops the question a chat was waiting on, when its turn is gone.
    fn stop_asking(&mut self, chat_id: &str) {
        if self.asking.remove(chat_id).is_some() {
            self.emit(Event::Approval { chat_id: chat_id.to_string(), approval: None });
        }
    }

    fn save(&self, chat: &Chat) {
        if let Err(e) = self.store.save_chat(chat) {
            self.toast(format!("Saving the chat failed: {e:#}"));
        }
    }

    fn delete_chat(&mut self, id: &str) {
        self.stop_asking(id);
        if let Some(turn) = self.turns.remove(id) {
            turn.task.abort();
        }
        self.access.remove(id);
        if let Some(jobs) = self.jobs.remove(id) {
            crate::command::stop_all(&jobs);
        }
        self.untitled.remove(id);
        self.chats.retain(|c| c.id != id);
        if let Err(e) = self.store.delete_chat(id) {
            self.toast(format!("{e:#}"));
        }
    }

    fn move_chat(&mut self, id: &str, folder: Option<String>) {
        let folder = folder.filter(|f| self.folders.iter().any(|x| &x.id == f));
        if let Some(chat) = self.chat(id).filter(|c| c.folder != folder) {
            chat.folder = folder;
            let chat = chat.clone();
            self.save(&chat);
        }
    }

    fn save_folders(&mut self) {
        sort_folders(&mut self.folders);
        if let Err(e) = self.store.save_folders(&self.folders) {
            self.toast(format!("Saving folders failed: {e:#}"));
        }
        self.emit(Event::Folders(self.folders.clone()));
    }

    fn save_config(&self) {
        if let Err(e) = self.store.save_config(&self.config) {
            self.toast(format!("Saving settings failed: {e:#}"));
        }
    }

    fn attach(&mut self, paths: Vec<PathBuf>) {
        for path in paths {
            let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            if !IMAGE_EXTENSIONS.contains(&ext.as_str()) {
                self.toast(format!("{name}: only PNG, JPEG and GIF images can be attached"));
                continue;
            }
            match std::fs::read(&path) {
                Ok(bytes) => self.add_attachment(name, ext, bytes),
                Err(e) => self.toast(format!("{name}: {e}")),
            }
        }
    }

    /// A pasted image. Formats servers don't take are converted to PNG first, off this thread:
    /// a screenshot arrives as an uncompressed bitmap, and encoding a large one would hold up
    /// the replies streaming meanwhile.
    fn paste(&mut self, ext: String, bytes: Vec<u8>) {
        if IMAGE_EXTENSIONS.contains(&ext.as_str()) {
            self.add_attachment(format!("Pasted image.{ext}"), ext, bytes);
            return;
        }
        let (tx, events) = (self.tx.clone(), self.events.clone());
        tokio::task::spawn_blocking(move || {
            let png = image::load_from_memory(&bytes).and_then(|image| {
                let mut png = Vec::new();
                image.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
                Ok(png)
            });
            match png {
                Ok(png) => drop(tx.send(Input::Paste { ext: "png".into(), bytes: png })),
                Err(e) => drop(events.send(Event::Toast(format!("The pasted {ext} image can't be read: {e}")))),
            }
        });
    }

    fn add_attachment(&mut self, name: String, ext: String, bytes: Vec<u8>) {
        if bytes.len() as u64 > self.config.max_image_mb.saturating_mul(1024 * 1024) {
            self.toast(format!("{name} is larger than {} MB", self.config.max_image_mb));
            return;
        }
        let bytes = Arc::new(bytes);
        let id = self.next_attachment;
        self.next_attachment += 1;
        self.emit(Event::Attachment { id, name: name.clone(), ext: ext.clone(), bytes: bytes.clone() });
        self.attachments.push((id, Attachment { name, ext, bytes }));
    }

    fn send(
        &mut self,
        chat_id: Option<String>,
        text: String,
        attachment_ids: Vec<u64>,
        options: ChatOptions,
        folder: Option<String>,
    ) {
        let mut attachments = Vec::new();
        for id in &attachment_ids {
            if let Some(pos) = self.attachments.iter().position(|(i, _)| i == id) {
                attachments.push(self.attachments.remove(pos).1);
            }
        }
        if text.trim().is_empty() && attachments.is_empty() {
            return;
        }
        let id = match chat_id.filter(|id| self.chats.iter().any(|c| &c.id == id)) {
            Some(id) => {
                if self.turns.contains_key(&id) {
                    return;
                }
                id
            }
            None => {
                let now = now_ms();
                let chat = Chat {
                    id: format!("{now:x}"),
                    title: fallback_title(&text),
                    created: now,
                    updated: now,
                    server: options.server.clone(),
                    model: options.model.clone(),
                    expert: options.expert.clone(),
                    effort: options.effort.clone(),
                    thinking: None,
                    mode: options.mode,
                    policies: options.policies.clone(),
                    tools: Vec::new(),
                    web: None,
                    project: None,
                    folder: folder.filter(|f| self.folders.iter().any(|x| &x.id == f)),
                    messages: Vec::new(),
                    context_tokens: None,
                };
                let id = chat.id.clone();
                self.chats.insert(0, chat);
                self.untitled.insert(id.clone(), (text.clone(), options.clone()));
                id
            }
        };
        let mut images = Vec::new();
        for a in attachments {
            match self.store.save_image(&id, &a.bytes, &a.ext) {
                Ok(file) => images.push(file),
                Err(e) => self.toast(format!("{}: {e:#}", a.name)),
            }
        }
        self.chat(&id).unwrap().messages.push(Message::user(text, images));
        self.start_turn(&id, options);
    }

    /// Makes a project of a folder and opens it. Unlike a chat it exists before its first
    /// message, named after the folder, which is also why it isn't titled by the model.
    fn new_project(&mut self, dir: PathBuf, options: ChatOptions, folder: Option<String>) {
        if !dir.is_dir() {
            self.toast(format!("{} is not a folder", dir.display()));
            return;
        }
        let now = now_ms();
        let title = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| dir.display().to_string());
        let chat = Chat {
            id: format!("{now:x}"),
            title,
            created: now,
            updated: now,
            server: options.server,
            model: options.model,
            expert: options.expert,
            effort: options.effort,
            thinking: None,
            mode: options.mode,
            policies: options.policies,
            tools: Vec::new(),
            web: None,
            project: Some(dir),
            folder: folder.filter(|f| self.folders.iter().any(|x| &x.id == f)),
            messages: Vec::new(),
            context_tokens: None,
        };
        self.save(&chat);
        self.emit(Event::Chat { chat: self.chat_view(&chat), turn: false });
        self.chats.insert(0, chat);
        self.emit_chat_list();
    }

    fn start_turn(&mut self, chat_id: &str, options: ChatOptions) {
        let Some(server) = self.config.server(&options.server).cloned() else {
            self.toast("Add a server in Settings first");
            return;
        };
        let expert = self.config.expert(&options.expert).cloned();
        self.config.last = crate::store::Last {
            server: server.name.clone(),
            model: options.model.clone(),
            expert: expert.as_ref().map(|e| e.name.clone()).unwrap_or_default(),
            effort: options.effort.clone(),
            mode: options.mode,
            policies: options.policies.clone(),
            tools: Vec::new(),
            web: None,
        };
        self.save_config();

        let access = self.access_for(chat_id);
        {
            let mut access = access.lock().unwrap();
            access.mode = options.mode;
            access.policies = options.policies.clone();
        }
        let shell = Shell::resolve(self.config.shell);
        let store = self.store.clone();
        let chat = self.chat(chat_id).unwrap();
        chat.server = server.name.clone();
        chat.model = options.model.clone();
        chat.expert = expert.as_ref().map(|e| e.name.clone()).unwrap_or_default();
        chat.effort = options.effort.clone();
        chat.mode = options.mode;
        chat.policies = options.policies.clone();
        chat.updated = now_ms();
        let body = request_body(chat, expert.as_ref(), &store);
        chat.messages.push(Message::assistant());
        let chat = chat.clone();
        // Most recently used first.
        if let Some(pos) = self.chats.iter().position(|c| c.id == chat.id) {
            let c = self.chats.remove(pos);
            self.chats.insert(0, c);
        }
        self.save(&chat);

        let client = Client::new(&server);
        let tx = self.tx.clone();
        let id = chat_id.to_string();
        let model = options.model.clone();
        let window = self.context_lengths.get(&(server.name.clone(), model.clone())).copied();
        // A tool set to Deny is not offered at all: a tool the model cannot see is one it does
        // not spend a round trying.
        let mut enabled: Vec<String> = tools::ALL.iter().map(|n| n.to_string()).collect();
        if chat.project.is_some() {
            enabled.extend(files::ALL.iter().chain([&crate::command::NAME, &crate::command::BACKGROUND]).map(|n| n.to_string()));
        }
        enabled.retain(|n| policy(&options.policies, n) != Policy::Deny);
        let jobs = self.jobs.entry(chat_id.to_string()).or_default().clone();
        let gate = Gate {
            access,
            tx: tx.clone(),
            chat_id: id.clone(),
            client: client.clone(),
            model: model.clone(),
            project: chat.project.clone(),
        };
        let web = (!enabled.is_empty()).then(|| {
            // web_fetch extracts with the same model and effort the reply uses.
            let mut base = json!({});
            for key in ["model", "reasoning_effort", "chat_template_kwargs"] {
                if let Some(v) = body.get(key) {
                    base[key] = v.clone();
                }
            }
            let setup = tools::Setup {
                enabled,
                search: self.config.search.clone(),
                client: client.clone(),
                base,
                project: chat.project.clone(),
                shell,
                jobs,
            };
            (self.web.clone(), setup)
        });
        let task = tokio::spawn(async move {
            let mut body = body;
            // Rounds are not capped: a last round offered no tools let models that still wanted to
            // research write their tool calls as plain text, which ended the reply as its answer.
            if let Some((_, setup)) = &web {
                body["tools"] = tools::definitions(&setup.enabled, &setup.shell);
            }
            loop {
                let result = stream_round(&client, body.clone(), &tx, &id, &model).await;
                let (reply, stats) = match result {
                    Ok(done) => done,
                    Err(e) => {
                        let _ = tx.send(Input::Done { chat_id: id, result: Err(format!("{e:#}")) });
                        return;
                    }
                };
                let Some((tools, setup)) = web.as_ref().filter(|_| !reply.tool_calls.is_empty()) else {
                    let _ = tx.send(Input::Done { chat_id: id, result: Ok((reply, stats)) });
                    return;
                };
                let calls = reply.tool_calls.clone();
                body["messages"].as_array_mut().expect("messages").push(assistant_json(&reply.content, &calls));
                // The model can't tell how full its context is, so each result says it; the
                // server only counts up to its last reply, the results since are estimated.
                let mut used = stats.prompt_tokens.zip(stats.completion_tokens).map(|(p, c)| p + c);
                let _ = tx.send(Input::Round { chat_id: id.clone(), reply, stats });
                for (index, call) in calls.iter().enumerate() {
                    let out = match gate.clear(index, &call.name, &call.arguments).await {
                        Ok(()) => {
                            let (tx, id) = (tx.clone(), id.clone());
                            let echo: crate::command::Echo = Arc::new(move |text| {
                                let _ = tx.send(Input::ToolOutput { chat_id: id.clone(), index, text });
                            });
                            tools.call(setup, &call.name, &call.arguments, Some(echo)).await
                        }
                        Err(refused) => tools::Output::err(refused),
                    };
                    used = used.map(|n| n + estimate_tokens(&out.text));
                    let note = used.zip(window).map(|(used, window)| context_note(used, window));
                    body["messages"].as_array_mut().expect("messages").push(json!({
                        "role": "tool", "tool_call_id": call.id, "content": with_note(&out.text, note.as_deref()),
                    }));
                    let _ = tx.send(Input::ToolResult { chat_id: id.clone(), index, text: out.text, error: out.error, note });
                }
                let _ = tx.send(Input::NextRound { chat_id: id.clone() });
            }
        });
        self.turns.insert(
            chat_id.to_string(),
            Turn {
                task,
                started: Instant::now(),
                reasoning_started: None,
                reasoning_ended: None,
                drafts: Vec::new(),
                stage: None,
                live: None,
            },
        );
        self.emit_chat_list();
        self.emit(Event::Chat { chat: self.chat_view(&chat), turn: true });
    }

    fn on_chunk(&mut self, chat_id: String, chunk: Chunk) {
        let Some(turn) = self.turns.get_mut(&chat_id) else { return };
        match &chunk {
            Chunk::Reasoning(_) if turn.reasoning_started.is_none() => turn.reasoning_started = Some(Instant::now()),
            Chunk::Content(_) | Chunk::ToolCall { .. } if turn.reasoning_started.is_some() && turn.reasoning_ended.is_none() => {
                turn.reasoning_ended = Some(Instant::now())
            }
            _ => {}
        }
        match &chunk {
            Chunk::ToolCall { index, name, arguments } => {
                while turn.drafts.len() <= *index {
                    turn.drafts.push(Default::default());
                }
                turn.drafts[*index].0.push_str(name);
                turn.drafts[*index].1.push_str(arguments);
            }
            Chunk::Retrying { .. } => turn.drafts.clear(),
            _ => {}
        }
        let Some(chat) = self.chats.iter_mut().find(|c| c.id == chat_id) else { return };
        let Some(last) = chat.messages.last_mut() else { return };
        match chunk {
            Chunk::Content(text) => last.content.push_str(&text),
            Chunk::Reasoning(text) => last.reasoning.push_str(&text),
            Chunk::ToolCall { .. } => {}
            Chunk::Retrying { error, delay } => {
                last.content.clear();
                last.reasoning.clear();
                self.toast(format!("{error} — retrying in {}s", delay.as_secs()));
            }
        }
        self.dirty.insert(chat_id);
    }

    fn on_done(&mut self, chat_id: String, result: Result<(llm::Reply, Stats), String>) {
        if !self.turns.contains_key(&chat_id) {
            return;
        }
        self.dirty.remove(&chat_id);
        match result {
            Ok((reply, mut stats)) => {
                // The answer's time covers the whole turn, tool rounds included, as Stop records it;
                // the earlier rounds' messages keep their own.
                if let Some(turn) = self.turns.get(&chat_id) {
                    stats.duration_ms = turn.started.elapsed().as_millis() as u64;
                }
                self.finish_reply(&chat_id, reply, stats);
                if let Some((text, options)) = self.untitled.remove(&chat_id) {
                    self.spawn_title(&chat_id, &text, &options);
                }
            }
            Err(error) => {
                if let Some(chat) = self.chat(&chat_id) {
                    if let Some(last) = chat.messages.last_mut() {
                        last.error = Some(error);
                    }
                    chat.updated = now_ms();
                    let chat = chat.clone();
                    self.save(&chat);
                }
            }
        }
        self.turns.remove(&chat_id);
        self.stop_asking(&chat_id);
        self.emit_last_message(&chat_id, false);
        self.emit_busy(&chat_id);
    }

    /// Puts a completed model reply into the chat's last message and saves the chat.
    fn finish_reply(&mut self, chat_id: &str, reply: llm::Reply, mut stats: Stats) {
        let Some(turn) = self.turns.get(chat_id) else { return };
        if let (Some(a), Some(b)) = (turn.reasoning_started, turn.reasoning_ended.or(Some(Instant::now()))) {
            stats.thinking_ms = Some((b - a).as_millis() as u64);
        }
        let Some(chat) = self.chats.iter_mut().find(|c| c.id == chat_id) else { return };
        let Some(last) = chat.messages.last_mut() else { return };
        last.content = reply.content;
        if !reply.reasoning.is_empty() {
            last.reasoning = reply.reasoning;
        }
        // Inline <think> becomes reasoning proper, so history and display agree.
        if last.reasoning.is_empty()
            && let (Some(think), answer) = markdown::split_think(&last.content)
        {
            let (think, answer) = (think.trim().to_string(), answer.to_string());
            last.reasoning = think;
            last.content = answer;
        }
        if let Some(usage) = &reply.usage {
            chat.context_tokens =
                usage["total_tokens"].as_u64().or_else(|| Some(stats.prompt_tokens? + stats.completion_tokens.unwrap_or(0)));
        }
        if reply.finish_reason.as_deref() == Some("length") {
            last.error = Some("The reply was cut off: it reached the token limit.".into());
        }
        last.tool_calls = reply.tool_calls;
        last.stats = Some(stats);
        chat.updated = now_ms();
        let chat = chat.clone();
        self.save(&chat);
    }

    fn flush(&mut self) {
        for chat_id in std::mem::take(&mut self.dirty) {
            self.emit_last_message(&chat_id, true);
        }
        // Not streaming: the message being shown is the one whose calls run, done being written.
        for chat_id in std::mem::take(&mut self.dirty_live) {
            self.emit_last_message(&chat_id, false);
        }
    }

    fn emit_last_message(&self, chat_id: &str, streaming: bool) {
        let Some(chat) = self.chats.iter().find(|c| c.id == chat_id) else { return };
        let Some(message) = chat.messages.last() else { return };
        let index = chat.messages.len() - 1;
        let mut msg = message_view(&self.store, chat_id, message, streaming);
        if let Some(turn) = self.turns.get(chat_id) {
            running_calls(&mut msg, turn);
        }
        if streaming && let Some(turn) = self.turns.get(chat_id) {
            msg.drafting = turn
                .drafts
                .iter()
                .map(|(name, arguments)| ToolDraft {
                    name: name.clone(),
                    label: tools::partial_label(name, arguments),
                    bytes: arguments.len(),
                })
                .collect();
            // The reasoning is over once a call is being written.
            msg.thinking &= msg.drafting.is_empty();
        }
        self.emit(Event::Msg { chat_id: chat_id.to_string(), index, msg, context_tokens: chat.context_tokens });
    }

    fn emit_busy(&self, chat_id: &str) {
        self.emit(Event::Busy { chat_id: chat_id.to_string(), busy: self.turns.contains_key(chat_id) });
        self.emit_chat_list();
    }

    fn emit_chat_list(&self) {
        self.emit(Event::Chats(self.chat_list()));
    }

    fn chat_list(&self) -> Vec<ChatMeta> {
        self.chats
            .iter()
            .map(|c| ChatMeta {
                id: c.id.clone(),
                title: c.title.clone(),
                updated: c.updated,
                busy: self.turns.contains_key(&c.id),
                project: c.project.clone(),
                // One whose folder is gone shows unfiled rather than nowhere.
                folder: c.folder.clone().filter(|f| self.folders.iter().any(|x| &x.id == f)),
            })
            .collect()
    }

    fn chat_view(&self, chat: &Chat) -> ChatView {
        let turn = self.turns.get(&chat.id);
        let busy = turn.is_some();
        let count = chat.messages.len();
        let mut messages: Vec<MessageView> = chat
            .messages
            .iter()
            .enumerate()
            .map(|(i, m)| message_view(&self.store, &chat.id, m, busy && i + 1 == count))
            .collect();
        if let (Some(turn), Some(last)) = (turn, messages.last_mut()) {
            running_calls(last, turn);
        }
        ChatView {
            id: chat.id.clone(),
            title: chat.title.clone(),
            project: chat.project.clone(),
            options: ChatOptions {
                server: chat.server.clone(),
                model: chat.model.clone(),
                expert: chat.expert.clone(),
                effort: chat.effort.clone(),
                mode: chat.mode,
                policies: chat.policies.clone(),
            },
            context_tokens: chat.context_tokens,
            busy,
            messages,
            approval: self.asking.get(&chat.id).map(|(a, _)| a.clone()),
        }
    }

    fn list_models(&self, server_name: String) {
        let Some(server) = self.config.server(&server_name).cloned() else {
            self.emit(Event::Models { server: server_name, result: Err("No such server".into()) });
            return;
        };
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let result = Client::new(&server).list_models(&server.kind).await.map_err(|e| format!("{e:#}"));
            let _ = tx.send(Input::Models { server: server_name, result });
        });
    }

    /// Asks the model for a short title. The first words of the message stand in meanwhile,
    /// and stay if the model's answer is unusable.
    fn spawn_title(&self, chat_id: &str, text: &str, options: &ChatOptions) {
        let Some(server) = self.config.server(&options.server).cloned() else { return };
        let excerpt: String = text.chars().take(1500).collect();
        let mut body = json!({
            "messages": [
                { "role": "system", "content": "Write a title of at most six words for a conversation that starts with the user's message below. Reply with the title only: no quotes, no trailing period." },
                { "role": "user", "content": excerpt },
            ],
            "max_tokens": 48,
            "temperature": 0.3,
            "stream": false,
        });
        set_effort(&mut body, "none");
        if !options.model.is_empty() {
            body["model"] = json!(options.model);
        }
        let tx = self.tx.clone();
        let chat_id = chat_id.to_string();
        tokio::spawn(async move {
            if let Ok(answer) = Client::new(&server).complete(body).await {
                let (_, answer) = markdown::split_think(&answer);
                let title = answer.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or_default();
                let title = title.trim_matches(|c: char| c == '"' || c == '\'' || c == '*' || c == '#').trim_end_matches('.').trim();
                if !title.is_empty() && title.chars().count() <= 80 {
                    let _ = tx.send(Input::Title { chat_id, title: title.to_string() });
                }
            }
        });
    }

    fn export(&self, id: String) {
        let Some(chat) = self.chats.iter().find(|c| c.id == id) else { return };
        let mut text = format!("# {}\n\n", chat.title);
        for m in chat.messages.iter().filter(|m| !m.content.trim().is_empty()) {
            let who = if m.role == Role::User { "User" } else { "Assistant" };
            text.push_str(&format!("## {who}\n\n{}\n\n", m.content.trim()));
        }
        let file_name: String =
            chat.title.chars().map(|c| if c.is_alphanumeric() || c == ' ' || c == '-' { c } else { '_' }).collect();
        let events = self.events.clone();
        tokio::spawn(async move {
            let picked = rfd::AsyncFileDialog::new()
                .set_file_name(format!("{}.md", file_name.trim()))
                .add_filter("Markdown", &["md"])
                .save_file()
                .await;
            if let Some(file) = picked {
                let message = match std::fs::write(file.path(), text) {
                    Ok(()) => format!("Saved to {}", file.path().display()),
                    Err(e) => format!("Export failed: {e}"),
                };
                let _ = events.send(Event::Toast(message));
            }
        });
    }
}

/// One model request of a turn, streamed to the actor, with its timing.
async fn stream_round(
    client: &Client,
    body: Value,
    tx: &UnboundedSender<Input>,
    chat_id: &str,
    model: &str,
) -> anyhow::Result<(llm::Reply, Stats)> {
    let started = Instant::now();
    let mut first: Option<Instant> = None;
    let reply = client
        .stream_chat(body, |chunk| {
            if first.is_none() && !matches!(chunk, Chunk::Retrying { .. }) {
                first = Some(Instant::now());
            }
            let _ = tx.send(Input::Chunk { chat_id: chat_id.to_string(), chunk });
        })
        .await?;
    let end = Instant::now();
    let usage = reply.usage.clone().unwrap_or(Value::Null);
    let completion = usage["completion_tokens"].as_u64();
    let generating = first.map(|f| end - f).unwrap_or_default().as_secs_f64();
    let stats = Stats {
        prompt_tokens: usage["prompt_tokens"].as_u64(),
        completion_tokens: completion,
        ttft_ms: first.map(|f| (f - started).as_millis() as u64),
        duration_ms: (end - started).as_millis() as u64,
        tokens_per_sec: completion.filter(|_| generating > 0.05).map(|n| n as f64 / generating),
        thinking_ms: None,
        model: model.to_string(),
    };
    Ok((reply, stats))
}

/// An assistant message that called tools, as the API takes it back in the history.
fn assistant_json(content: &str, calls: &[ToolCall]) -> Value {
    let calls: Vec<Value> = calls
        .iter()
        .map(|c| json!({ "id": c.id, "type": "function", "function": { "name": c.name, "arguments": c.arguments } }))
        .collect();
    json!({ "role": "assistant", "content": content, "tool_calls": calls })
}

/// A rough token count for text the server hasn't counted yet; about 4 characters per token
/// in English, fewer in other scripts, so it errs low there.
fn estimate_tokens(text: &str) -> u64 {
    text.chars().count().div_ceil(4) as u64
}

fn context_note(used: u64, window: u64) -> String {
    let pct = used * 100 / window.max(1);
    format!("[Context: {} of {} tokens used ({pct}%)]", short_tokens(used), short_tokens(window))
}

fn with_note(text: &str, note: Option<&str>) -> String {
    match note {
        Some(note) => format!("{text}\n\n{note}"),
        None => text.to_string(),
    }
}

/// 38200 → "38.2k", 65536 → "65.5k", 900 → "900".
fn short_tokens(n: u64) -> String {
    if n < 1000 {
        return n.to_string();
    }
    let k = format!("{:.1}", n as f64 / 1000.0);
    format!("{}k", k.strip_suffix(".0").unwrap_or(&k))
}

/// Today's date as YYYY-MM-DD (UTC), for the web prompt: without it a model searching for
/// "latest" has no idea what now is.
fn today() -> String {
    let days = (now_ms() / 86_400_000) as i64;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Folders show by name, case aside.
fn sort_folders(folders: &mut [Folder]) {
    folders.sort_by_cached_key(|f| f.name.to_lowercase());
}

fn fallback_title(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().take(6).collect();
    if words.is_empty() { "New chat".into() } else { words.join(" ") }
}

fn message_view(store: &Store, chat_id: &str, m: &Message, streaming: bool) -> MessageView {
    // While streaming, an inline <think> preamble shows as reasoning already.
    let (think, answer) = if m.reasoning.is_empty() { markdown::split_think(&m.content) } else { (None, m.content.as_str()) };
    let reasoning = if m.reasoning.is_empty() { think.unwrap_or_default() } else { &m.reasoning };
    MessageView {
        role: m.role.clone(),
        text: answer.to_string(),
        reasoning: reasoning.to_string(),
        thinking: streaming && answer.trim().is_empty() && !reasoning.is_empty(),
        streaming,
        images: m.images.iter().filter_map(|name| store.image_path(chat_id, name)).collect(),
        stats: m.stats.clone(),
        error: m.error.clone(),
        stopped: m.stopped,
        tools: m
            .tool_calls
            .iter()
            .map(|c| ToolView {
                name: c.name.clone(),
                label: tools::label(&c.name, &c.arguments),
                result: c.result.clone(),
                error: c.error,
                stage: None,
                verdict: c.verdict.clone(),
                live: None,
            })
            .collect(),
        drafting: Vec::new(),
    }
}

/// The running turn's view of the calls in its last message: which is being reviewed or waits
/// for the user, and what a running command has printed so far.
fn running_calls(msg: &mut MessageView, turn: &Turn) {
    if let Some((index, stage)) = turn.stage
        && let Some(call) = msg.tools.get_mut(index)
    {
        call.stage = Some(stage);
    }
    if let Some((index, live)) = &turn.live
        && let Some(call) = msg.tools.get_mut(*index).filter(|c| c.result.is_none())
    {
        call.live = Some(live.clone());
    }
}

/// The request for the next reply: the expert's system prompt and sampling, then the
/// history. Failed replies are left out; a reply's reasoning is not sent back.
fn request_body(chat: &Chat, expert: Option<&crate::store::Expert>, store: &Store) -> Value {
    let mut messages = Vec::new();
    let mut system = expert.map(|e| e.system_prompt.trim().to_string()).unwrap_or_default();
    let on = |name: &str| policy(&chat.policies, name) != Policy::Deny;
    let abilities: Vec<&str> = [
        (on("web_search"), "search the web with web_search"),
        (on("web_get"), "read a page with web_get"),
        (on("web_fetch"), "have web_fetch extract a specific fact from a page"),
    ]
    .into_iter()
    .filter_map(|(on, text)| on.then_some(text))
    .collect();
    if !abilities.is_empty() {
        let note = format!(
            "Today is {}. You can {}; use them for anything recent or that you are unsure of, and cite the URLs you used.",
            today(),
            join_abilities(&abilities)
        );
        system = if system.is_empty() { note } else { format!("{system}\n\n{note}") };
    }
    if let Some(dir) = &chat.project {
        let abilities: Vec<&str> = [
            (on("list_dir"), "see what is in a folder with list_dir"),
            (on("glob"), "find files by name with glob"),
            (on("grep"), "search their contents with grep"),
            (on("read_file"), "read a file with read_file"),
            (on("edit_file"), "change part of a file with edit_file"),
            (on("write_file"), "create or replace a file with write_file"),
            (on(crate::command::NAME), "run shell commands in it with run_command"),
            (on(crate::command::BACKGROUND), "keep a dev server or watcher running with run_background"),
        ]
        .into_iter()
        .filter_map(|(on, text)| on.then_some(text))
        .collect();
        let mut note = format!("You are working in the project folder {}.", dir.display());
        if !abilities.is_empty() {
            note.push_str(&format!(
                " You can {}; paths are relative to the project folder, and nothing outside it can be reached.",
                join_abilities(&abilities)
            ));
        }
        if on("read_file") {
            note.push_str(" Look before you answer about the project's files, and read a file before you change it.");
        }
        // Told up front, or the model learns of a prompt only from a refusal it then argues with.
        let asks: Vec<&str> = ["write_file", "edit_file", crate::command::NAME, crate::command::BACKGROUND]
            .into_iter()
            .filter(|n| policy(&chat.policies, n) == Policy::Ask)
            .collect();
        if !asks.is_empty() {
            note.push_str(&format!(
                " Calls to {} have to be approved before they run; one that is refused comes back saying why, and is \
                 not to be retried as is.",
                join_abilities(&asks)
            ));
        }
        system = if system.is_empty() { note } else { format!("{system}\n\n{note}") };
    }
    if !system.is_empty() {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for m in &chat.messages {
        match m.role {
            Role::User if m.images.is_empty() => messages.push(json!({ "role": "user", "content": m.content })),
            Role::User => {
                let mut parts = vec![json!({ "type": "text", "text": m.content })];
                for name in &m.images {
                    match store.image_data_url(&chat.id, name) {
                        Ok(url) => parts.push(json!({ "type": "image_url", "image_url": { "url": url } })),
                        // A missing file is left out rather than failing the whole request.
                        Err(e) => eprintln!("chat {}: {e:#}", chat.id),
                    }
                }
                messages.push(json!({ "role": "user", "content": parts }));
            }
            Role::Assistant if !m.tool_calls.is_empty() => {
                messages.push(assistant_json(&m.content, &m.tool_calls));
                // Every call needs an answer, even one a stop cut short.
                for call in &m.tool_calls {
                    let result = call.result.as_deref().unwrap_or("The call was interrupted before it finished.");
                    let result = with_note(result, call.note.as_deref());
                    messages.push(json!({ "role": "tool", "tool_call_id": call.id, "content": result }));
                }
            }
            Role::Assistant if m.content.trim().is_empty() => {}
            Role::Assistant => messages.push(json!({ "role": "assistant", "content": m.content })),
        }
    }
    let mut body = json!({ "messages": messages });
    if !chat.model.is_empty() {
        body["model"] = json!(chat.model);
    }
    if let Some(e) = expert {
        if let Some(t) = e.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(p) = e.top_p {
            body["top_p"] = json!(p);
        }
        if let Some(n) = e.max_tokens {
            body["max_tokens"] = json!(n);
        }
    }
    if let Some(effort) = chat.effort.as_deref().filter(|e| !e.is_empty()) {
        set_effort(&mut body, effort);
    }
    body
}

/// "a", "a and b", "a, b and c".
fn join_abilities(items: &[&str]) -> String {
    match items {
        [] => String::new(),
        [one] => one.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// The effort goes out twice, because servers read different fields for it. LM Studio's
/// OpenAI endpoint takes `reasoning_effort` in OpenAI's levels ("none" is off; "on"/"off" are
/// refused with a 400), but checks the level against the model's metadata and may swap it
/// before the template sees it. llama.cpp hands `reasoning_effort` to a template that may
/// ignore it, and its templates obey `chat_template_kwargs` instead: `enable_thinking` for
/// off, `reasoning_effort` for a level.
fn set_effort(body: &mut Value, effort: &str) {
    body["reasoning_effort"] = json!(effort);
    body["chat_template_kwargs"] = if effort == "none" {
        json!({ "enable_thinking": false })
    } else {
        json!({ "reasoning_effort": effort })
    };
}
