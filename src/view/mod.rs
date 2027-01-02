//! The window: one GPUI view that mirrors what the controller tells it and sends commands
//! back. It owns no chat data of its own beyond that mirror.

mod backdrop;
mod changes;
mod composer;
mod icons;
mod math;
mod mentions;
mod notices;
mod palette;
mod settings;
mod sidebar;
mod transcript;

use crate::controller::{
    ChatMeta, ChatOptions, ChatView, Event, IMAGE_EXTENSIONS, Input, MessageView, Place, QueuedView, UiCmd,
};
use crate::gate::{Answer, Approval};
use crate::hooks;
use crate::llm::ModelInfo;
use crate::mcp::{self, McpServer};
use crate::store::{Compaction, Config, Folder, Mode, Placement, Policy, Project, Store, Todo, policy};
use crate::tasks::Question;
use crate::video;
use gpui_kit::component::{
    Icon, IconNamed, TitleBar, WindowExt as _,
    input::{InputEvent, InputState, TextareaState},
};
use gpui_kit::{TaskExt as _, prelude::FluentBuilder as _, *};
pub use icons::Mdi;
pub use palette::{Palette, palette};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

actions!(haico, [NewChat, NewChatHere, NewProject, OpenSettings, StopReply]);

/// What the window is called, in its title bar and the desktop's lists of windows.
const TITLE: &str = concat!("Haico ", env!("CARGO_PKG_VERSION"));

/// The default window size, and the smallest it can be made.
const WINDOW_SIZE: (f32, f32) = (1180., 780.);
const WINDOW_MIN: (f32, f32) = (640., 420.);

/// The height of the line under the chat's title, which fades downward like a shadow.
const HEADER_LINE: f32 = 4.;

/// What the composer of a project's new chat says.
const PROJECT_PROMPT: &str = "Ask about this project, or say what to change. @ names a file, / a skill…";

/// The room under the last message, when no question is pinned or the answer has outgrown it.
const SPACER_MIN: Pixels = px(24.);
/// Rows laid out past the visible ones, so a scroll shows measured rows.
const LIST_OVERDRAW: Pixels = px(1000.);
/// The height a row counts as until it is measured: without one a long chat's scrollbar knew only
/// the rows seen so far, and dragging it to the top went no further than those.
const ROW_GUESS: Pixels = px(150.);
/// Frames a fresh pin is pushed back to the top while rows are still being measured. Past that
/// it is left where it landed rather than fight a layout that can't hold it.
const PIN_TRIES: u32 = 10;

pub fn run(store: Store, core: UnboundedSender<Input>, events: UnboundedReceiver<Event>, theme: String) {
    gpui_kit::application().with_assets(icons::Assets).run(move |cx| {
        gpui_kit::init(cx);
        // After init, which reads Windows' "Animation effects" switch: with it off every
        // animation froze on its first frame, and the busy pulses (the "Generating tool call…"
        // chip among them) sat faint and still, as if nothing was happening.
        gpui_kit::base::set_reduce_motion_preference(gpui_kit::base::ReduceMotionPreference::Allow, cx);
        palette::install(cx);
        cx.bind_keys([
            KeyBinding::new("ctrl-n", NewChat, None),
            KeyBinding::new("ctrl-t", NewChatHere, None),
            KeyBinding::new("ctrl-shift-n", NewProject, None),
            KeyBinding::new("ctrl-,", OpenSettings, None),
            KeyBinding::new("escape", StopReply, Some("Haico")),
        ]);
        cx.on_window_closed(|cx, _| cx.quit()).detach();

        let options = WindowOptions {
            titlebar: Some(TitlebarOptions { title: Some(TITLE.into()), ..Default::default() }),
            window_bounds: Some(initial_bounds(&store, cx)),
            window_min_size: Some(size(px(WINDOW_MIN.0), px(WINDOW_MIN.1))),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, move |window, cx| {
            cx.new(|cx| HaicoView::new(store, core, events, theme, window, cx))
        })
        .detach_and_log_err(cx);
    });
}

/// Where the window opens: where it was closed, unless that spot is off every screen now.
fn initial_bounds(store: &Store, cx: &App) -> WindowBounds {
    let default_size = size(px(WINDOW_SIZE.0), px(WINDOW_SIZE.1));
    let Some(p) = store.load_placement() else {
        return WindowBounds::Windowed(Bounds::centered(None, default_size, cx));
    };
    let saved = size(px(p.width as f32), px(p.height as f32));
    let bounds = Bounds { origin: point(px(p.x as f32), px(p.y as f32)), size: saved };
    // The title bar must be reachable to move the window back.
    let grip = point(bounds.origin.x + px(40.), bounds.origin.y + px(12.));
    let bounds = if cx.displays().iter().any(|d| d.bounds().contains(&grip)) {
        bounds
    } else {
        Bounds::centered(None, saved, cx)
    };
    if p.maximized { WindowBounds::Maximized(bounds) } else { WindowBounds::Windowed(bounds) }
}

fn save_placement(store: &Store, changes_share: Option<f32>, window: &Window) {
    let (bounds, maximized) = match window.window_bounds() {
        WindowBounds::Windowed(b) => (b, false),
        WindowBounds::Maximized(b) | WindowBounds::Fullscreen(b) => (b, true),
    };
    let placement = Placement {
        x: f32::from(bounds.origin.x) as i32,
        y: f32::from(bounds.origin.y) as i32,
        width: f32::from(bounds.size.width) as f64,
        height: f32::from(bounds.size.height) as f64,
        maximized,
        changes_share,
    };
    if let Err(e) = store.save_placement(&placement) {
        eprintln!("saving the window's placement: {e:#}");
    }
}

/// The window as the user sees it, in its own coordinates. One without a frame from the desktop
/// draws its shadow itself, and `viewport_size` has that too.
pub fn frame(window: &Window) -> Bounds<Pixels> {
    let shadow = gpui_kit::component::window_paddings(window);
    let whole = window.viewport_size();
    Bounds::from_corners(
        point(shadow.left, shadow.top),
        point(whole.width - shadow.right, whole.height - shadow.bottom),
    )
}

/// The models a server listed, or why it couldn't.
#[derive(Default)]
pub struct Models {
    pub list: Vec<ModelInfo>,
    pub error: Option<String>,
    pub loading: bool,
}

/// The chat on screen.
pub struct OpenChat {
    pub id: String,
    pub title: SharedString,
    /// Its project's directory.
    pub project: Option<PathBuf>,
    pub busy: bool,
    pub context_tokens: Option<u64>,
    pub messages: Vec<Rc<MessageView>>,
    /// Messages sent while the turn runs, waiting for its next round.
    pub queue: Vec<QueuedView>,
    /// What the model waits on the user's answer to.
    pub question: Option<Question>,
    /// The model's task list.
    pub todos: Vec<Todo>,
    /// The notes that stand for older messages in what the model is sent.
    pub compactions: Vec<Compaction>,
    /// Such notes are being written now.
    pub compacting: bool,
    /// The next request waits for the last thinking to be shortened.
    pub shortening: bool,
    /// The event whose hooks the turn waits for.
    pub hooking: Option<&'static str>,
    /// The project's instruction file the model is given, by name.
    pub instructions: Option<&'static str>,
}

/// An image waiting in the composer.
pub struct Thumb {
    pub id: u64,
    pub name: String,
    pub image: Arc<Image>,
    /// What it is, when it is a video.
    pub video: Option<String>,
}

pub struct HaicoView {
    core: UnboundedSender<Input>,
    pub config: Config,
    pub version: &'static str,
    pub chats: Vec<ChatMeta>,
    /// The sidebar's folders, by name.
    pub folders: Vec<Folder>,
    pub projects: Vec<Project>,
    /// None while a new one is being written.
    pub chat: Option<OpenChat>,
    /// Where the next new chat goes.
    pub new_in: Place,
    /// The instruction file the model will be given in it, by name.
    pub new_instructions: Option<&'static str>,
    /// What a message can name with an @, and the list of it while one is typed.
    pub files: mentions::Files,
    pub mention: Option<mentions::Menu>,
    pub skills: mentions::Skills,
    /// The hooks there are where the open or the new chat is; None until the list has come.
    pub hooks: Option<hooks::Listed>,
    /// Projects whose chats are all listed in the sidebar, by id.
    pub all_chats: HashSet<String>,
    /// Chats whose turn ended while the user looked elsewhere.
    pub unseen: HashSet<String>,
    /// Windows has been told Haico's name, which its notifications need.
    named: bool,
    pub opts: ChatOptions,
    pub models: HashMap<String, Models>,
    /// The MCP servers that were started, for any chat.
    pub mcp: Vec<mcp::Status>,
    pub attachments: Vec<Thumb>,
    pub filter: String,
    /// Reasoning and tool sections opened by hand ("chat:index", "chat:index:toolN"); all start
    /// collapsed.
    pub open: HashSet<String>,
    pub sidebar_open: bool,
    pub sidebar_scroll: ScrollHandle,
    /// The user message being edited in place.
    pub editing: Option<usize>,
    pub focus: FocusHandle,
    pub composer: Entity<TextareaState>,
    pub edit_input: Entity<TextareaState>,
    pub search: Entity<InputState>,
    pub model_search: Entity<InputState>,
    pub model_query: String,
    /// The size of a model's context, set by hand, and the server and model it is for: picking
    /// another closes the menu, which is what puts the number in force.
    pub window_input: Entity<InputState>,
    window_for: (String, String),
    /// The calls chats wait on the user about, by chat id.
    pub approvals: HashMap<String, Approval>,
    /// What the model should do instead, sent with a rejection.
    pub reject_note: Entity<InputState>,
    /// The user's own answer to the model's question.
    pub own_answer: Entity<InputState>,
    /// The task list shows every task, not just the current one.
    pub todos_open: bool,
    pub composer_focused: bool,
    /// The open chat's changed files, and the panel that shows them.
    pub changes: changes::Panel,
    pub changes_scroll: UniformListScrollHandle,
    /// The transcript's rows: one per message, then the spacer.
    pub list: ListState,
    /// What its rows show as markdown.
    pub texts: transcript::Texts,
    /// The user has scrolled it since the last frame.
    pub moved: Rc<Cell<bool>>,
    /// The user went to the end of the chat while the model worked, to stay there: the turns after
    /// that don't pin their question.
    chase: bool,
    /// Its width in the last frame.
    list_width: Pixels,
    /// The question held at the top of the view while its answer comes in.
    pin: Option<usize>,
    pin_tries: u32,
    /// The spacer row's height, from the last layout.
    pub spacer: Pixels,
    settings: Option<WeakEntity<settings::Settings>>,
    /// Saves the window's placement, before it closes.
    keep_placement: Rc<dyn Fn(&Window, &App)>,
    pub backdrop: backdrop::Backdrop,
    checks: Checks,
    _subscriptions: Vec<Subscription>,
    _pump: Task<()>,
}

/// What the startup hooks (`run_checks`) still have to do once a chat has opened.
#[derive(Default)]
struct Checks {
    top: bool,
    send: Option<String>,
}

impl HaicoView {
    fn new(
        store: Store,
        core: UnboundedSender<Input>,
        mut events: UnboundedReceiver<Event>,
        theme: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        // Themed before the first frame, so it doesn't flash light first.
        palette::apply(&theme, window, cx);
        let mut changes = changes::Panel::default();
        changes.share = store.load_placement().and_then(|p| p.changes_share).filter(|s| s.is_finite());
        let this = cx.weak_entity();
        let keep_placement: Rc<dyn Fn(&Window, &App)> = Rc::new(move |window, cx| {
            let share = this.read_with(cx, |this, _| this.changes.share).ok().flatten();
            save_placement(&store, share, window);
        });
        window.on_window_should_close(cx, {
            let keep_placement = keep_placement.clone();
            move |window, cx| {
                keep_placement(window, cx);
                true
            }
        });

        let composer =
            cx.new(|cx| TextareaState::new(window, cx).placeholder("Ask anything…").auto_grow(1, 10).submit_on_enter(true));
        let edit_input = cx.new(|cx| TextareaState::new(window, cx).auto_grow(2, 14).submit_on_enter(true));
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search chats"));
        let model_search = cx.new(|cx| InputState::new(window, cx).placeholder("Search models"));
        let window_input = cx.new(|cx| InputState::new(window, cx));
        let reject_note = cx.new(|cx| InputState::new(window, cx).placeholder("Or tell it what to do instead…"));
        let own_answer = cx.new(|cx| InputState::new(window, cx).placeholder("Or write your own answer…"));
        let composer_focus = composer.read(cx).focus_handle(cx);

        let subscriptions = vec![
            cx.on_focus_in(&composer_focus, window, |this, _, cx| {
                this.composer_focused = true;
                cx.notify();
            }),
            cx.on_focus_out(&composer_focus, window, |this, _, _, cx| {
                this.composer_focused = false;
                cx.notify();
            }),
            cx.subscribe_in(&composer, window, |this, _, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { shift: false, .. } = event {
                    this.submit(window, cx);
                } else if let InputEvent::Change = event {
                    cx.notify();
                }
            }),
            cx.subscribe_in(&edit_input, window, |this, _, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { shift: false, .. } = event {
                    this.send_edit(window, cx);
                }
            }),
            cx.subscribe_in(&reject_note, window, |this, state, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    let note = state.read(cx).value().to_string();
                    this.answer(Answer::Reject(note), window, cx);
                }
            }),
            cx.subscribe_in(&own_answer, window, |this, state, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    let answer = state.read(cx).value().to_string();
                    // An empty answer would read as passing on the question.
                    if !answer.trim().is_empty() {
                        this.reply(Some(answer), window, cx);
                    }
                }
            }),
            cx.subscribe_in(&search, window, |this, state, event: &InputEvent, _, cx| {
                if let InputEvent::Change = event {
                    this.filter = state.read(cx).value().to_lowercase();
                    cx.notify();
                }
            }),
            cx.subscribe_in(&model_search, window, |this, state, event: &InputEvent, _, cx| {
                if let InputEvent::Change = event {
                    this.model_query = state.read(cx).value().to_lowercase();
                    cx.notify();
                }
            }),
            cx.subscribe_in(&window_input, window, |this, _, event: &InputEvent, _, cx| match event {
                InputEvent::PressEnter { .. } => this.keep_window(cx),
                InputEvent::Change => cx.notify(),
                _ => {}
            }),
            cx.observe_window_activation(window, |this, window, cx| this.attended(window, cx)),
            cx.observe_window_appearance(window, |this, window, cx| {
                if this.config.theme == "system" {
                    palette::apply("system", window, cx);
                }
                // GPUI sets the title bar to Windows' new theme right after this returns, so
                // Haico's own is put back once that is done.
                cx.spawn_in(window, async move |_, cx| cx.update(|window, cx| palette::title_bar(window, cx)))
                    .detach_and_log_err(cx);
            }),
        ];

        // Everything that arrived since the last wake-up is handled in one go, so a burst of
        // events costs one frame.
        let pump = cx.spawn_in(window, async move |this, cx| {
            while let Some(first) = events.recv().await {
                let mut batch = vec![first];
                while let Ok(more) = events.try_recv() {
                    batch.push(more);
                }
                let handled = this.update_in(cx, |this, window, cx| {
                    for event in batch {
                        this.on_event(event, window, cx);
                    }
                    cx.notify();
                });
                if handled.is_err() {
                    break;
                }
            }
        });

        notices::listen(window, cx);
        let _ = core.send(Input::Ui(UiCmd::Ready));
        let list = ListState::new(1, ListAlignment::Top, LIST_OVERDRAW);
        let texts = transcript::Texts::default();
        list.set_item_measurement_readiness({
            let texts = texts.clone();
            move |ix, cx| texts.ready(ix, cx)
        });
        let moved = Rc::new(Cell::new(false));
        list.set_scroll_handler({
            let moved = moved.clone();
            move |_, _, _| moved.set(true)
        });
        let view = HaicoView {
            core,
            config: Config::default(),
            version: "",
            chats: Vec::new(),
            folders: Vec::new(),
            projects: Vec::new(),
            chat: None,
            new_in: Place::Unfiled,
            new_instructions: None,
            files: mentions::Files::default(),
            mention: None,
            skills: mentions::Skills::default(),
            hooks: None,
            all_chats: HashSet::new(),
            unseen: HashSet::new(),
            named: false,
            opts: ChatOptions::default(),
            models: HashMap::new(),
            mcp: Vec::new(),
            attachments: Vec::new(),
            filter: String::new(),
            open: HashSet::new(),
            sidebar_open: true,
            sidebar_scroll: ScrollHandle::new(),
            editing: None,
            focus: cx.focus_handle(),
            composer,
            edit_input,
            search,
            model_search,
            model_query: String::new(),
            window_input,
            window_for: Default::default(),
            approvals: HashMap::new(),
            reject_note,
            own_answer,
            todos_open: true,
            composer_focused: false,
            changes,
            changes_scroll: UniformListScrollHandle::new(),
            list,
            texts,
            moved,
            chase: false,
            list_width: px(0.),
            pin: None,
            pin_tries: 0,
            spacer: SPACER_MIN,
            settings: None,
            keep_placement,
            backdrop: backdrop::Backdrop::default(),
            checks: Checks::default(),
            _subscriptions: subscriptions,
            _pump: pump,
        };
        view.composer.update(cx, |s, cx| s.focus(window, cx));
        view
    }

    pub fn send(&self, cmd: UiCmd) {
        let _ = self.core.send(Input::Ui(cmd));
    }

    fn on_event(&mut self, event: Event, window: &mut Window, cx: &mut Context<Self>) {
        match event {
            Event::Init { version, config, chats, folders, projects } => {
                self.version = version;
                self.chats = chats;
                self.folders = folders;
                self.projects = projects;
                self.set_config(config, window, cx);
                self.new_chat(window, cx);
                self.run_checks(window, cx);
            }
            Event::Config(config) => {
                self.models.clear();
                self.set_config(config, window, cx);
                let server = self.opts.server.clone();
                self.ensure_models(&server);
            }
            Event::Chats(chats) => {
                self.chats = chats;
                if let Some(chat) = &mut self.chat
                    && let Some(meta) = self.chats.iter().find(|c| c.id == chat.id)
                {
                    chat.title = meta.title.clone().into();
                }
            }
            Event::Folders(folders) => self.folders = folders,
            Event::Projects(projects) => self.projects = projects,
            Event::Draft { dir, options, instructions } => {
                self.new_chat(window, cx);
                if let Some(options) = options {
                    self.opts = options;
                    self.fix_opts();
                    let server = self.opts.server.clone();
                    self.ensure_models(&server);
                }
                self.new_in = Place::Project(dir);
                self.new_instructions = instructions;
                self.composer.update(cx, |s, cx| s.set_placeholder(PROJECT_PROMPT, window, cx));
                self.send_check(window, cx);
            }
            Event::Files { dir, files } => self.set_files(dir, files),
            Event::Attention { chat_id, title, why, text } => self.on_attention(chat_id, title, why, text, window, cx),
            Event::Chat { chat, turn } => {
                // A message that waited in another chat has started a turn there; showing it
                // would take the user out of the chat they are in.
                if !turn || self.chat.as_ref().is_some_and(|c| c.id == chat.id) {
                    self.show_chat(chat, turn, window, cx);
                }
            }
            Event::Msg { chat_id, index, msg, context_tokens } => {
                let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) else { return };
                chat.context_tokens = context_tokens;
                let msg = Rc::new(msg);
                if index < chat.messages.len() {
                    chat.messages[index] = msg;
                    self.list.remeasure_items(index..index + 1);
                } else {
                    // In before the spacer row, which stays last.
                    let end = chat.messages.len();
                    chat.messages.push(msg);
                    self.list.splice(end..end, 1);
                }
            }
            Event::Busy { chat_id, busy } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.busy = busy;
                    if !busy {
                        chat.hooking = None;
                    }
                    // The last row's actions come and go with it.
                    let last = chat.messages.len().saturating_sub(1);
                    self.list.remeasure_items(last..last + 1);
                }
            }
            Event::Models { server, result } => {
                let entry = self.models.entry(server).or_default();
                entry.loading = false;
                match result {
                    Ok(list) => {
                        entry.list = list;
                        entry.error = None;
                    }
                    Err(e) => entry.error = Some(e),
                }
            }
            Event::Attachment { id, name, ext, bytes, video } => {
                let format = match ext.as_str() {
                    "png" => ImageFormat::Png,
                    "gif" => ImageFormat::Gif,
                    _ => ImageFormat::Jpeg,
                };
                let image = Arc::new(Image::from_bytes(format, (*bytes).clone()));
                self.attachments.push(Thumb { id, name, image, video });
            }
            Event::Toast(text) => window.push_notification(text, cx),
            Event::Approval { chat_id, approval } => match approval {
                Some(approval) => {
                    self.approvals.insert(chat_id, approval);
                }
                None => {
                    self.approvals.remove(&chat_id);
                }
            },
            Event::Queue { chat_id, queue } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.queue = queue;
                }
            }
            Event::Todos { chat_id, todos } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.todos = todos;
                }
            }
            Event::Question { chat_id, question } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.question = question;
                }
            }
            Event::Compacting { chat_id, on } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.compacting = on;
                }
            }
            Event::Shortening { chat_id, on } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.shortening = on;
                }
            }
            Event::Hooking { chat_id, on } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.hooking = on;
                }
            }
            Event::Hooks(listed) => {
                // Of another project when a waiting message starts a turn there.
                if listed.project.as_ref() == self.project_dir() {
                    self.hooks = Some(listed);
                }
                if let Some(settings) = self.settings.as_ref().and_then(|s| s.upgrade()) {
                    settings.update(cx, |_, cx| cx.notify());
                }
            }
            Event::Compactions { chat_id, compactions, context_tokens } => {
                if let Some(chat) = self.chat.as_mut().filter(|c| c.id == chat_id) {
                    chat.context_tokens = context_tokens;
                    chat.compactions = compactions;
                    // The line where the notes begin is part of the row under it.
                    let at = chat.compactions.last().map_or(0, |c| c.at);
                    self.list.remeasure_items(at..at + 1);
                }
            }
            Event::Changes { chat_id, rev, files } => {
                if self.chat.as_ref().is_some_and(|c| c.id == chat_id) && rev > self.changes.rev {
                    self.changes.rev = rev;
                    self.changes.set(files);
                }
            }
            Event::AskUndo { chat_id, files, then } => changes::ask_undo(chat_id, files, then, window, cx),
            Event::Probe(result) => {
                if let Some(settings) = self.settings.as_ref().and_then(|s| s.upgrade()) {
                    let result = result.map(|n| format!("Connected · {n} model{}", if n == 1 { "" } else { "s" }));
                    settings.update(cx, |s, cx| s.probe_result(result, cx));
                }
            }
            Event::AuditProbe(result) => {
                if let Some(settings) = self.settings.as_ref().and_then(|s| s.upgrade()) {
                    settings.update(cx, |s, cx| s.probe_result(result, cx));
                }
            }
            Event::Mcp(servers) => self.mcp = servers,
            Event::Skills { project, skills } => {
                self.set_skills(project, skills);
                if let Some(settings) = self.settings.as_ref().and_then(|s| s.upgrade()) {
                    settings.update(cx, |_, cx| cx.notify());
                }
            }
            Event::McpProbe(result) => {
                if let Some(settings) = self.settings.as_ref().and_then(|s| s.upgrade()) {
                    let result = result.map(|tools| match tools.len() {
                        0 => "Connected, but it has no tools".to_string(),
                        n => format!("Connected · {n} tool{}: {}", if n == 1 { "" } else { "s" }, tools.join(", ")),
                    });
                    settings.update(cx, |s, cx| s.probe_result(result, cx));
                }
            }
        }
    }

    /// Startup hooks for checking the UI without clicking: HAICO_OPEN opens a chat by id
    /// ("first" for the newest), HAICO_PROJECT makes a project of a folder, HAICO_TOP starts
    /// the chat at the top, HAICO_SEND sends a message (into that chat or project, or a new
    /// chat), HAICO_SETTINGS opens a settings tab.
    fn run_checks(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        self.checks.top = env("HAICO_TOP").is_some();
        self.checks.send = env("HAICO_SEND");
        match (env("HAICO_OPEN"), env("HAICO_PROJECT")) {
            (Some(id), _) => {
                let id = if id == "first" { self.chats.first().map(|c| c.id.clone()) } else { Some(id) };
                if let Some(id) = id {
                    self.open_chat(id);
                }
            }
            (None, Some(dir)) => {
                let _ = self.core.send(Input::NewProject { dir: dir.into(), folder: None });
            }
            (None, None) => self.send_check(window, cx),
        }
        let tab = match env("HAICO_SETTINGS").as_deref() {
            Some("servers") => Some(settings::Tab::Servers),
            Some("experts") => Some(settings::Tab::Experts),
            Some("web") => Some(settings::Tab::Web),
            Some("projects") => Some(settings::Tab::Projects),
            Some("audit") => Some(settings::Tab::Audit),
            Some("mcp") => Some(settings::Tab::Mcp),
            Some("skills") => Some(settings::Tab::Skills),
            Some("hooks") => Some(settings::Tab::Hooks),
            Some("media") => Some(settings::Tab::Media),
            Some("general") => Some(settings::Tab::General),
            _ => None,
        };
        if let Some(tab) = tab {
            self.open_settings(tab, window, cx);
        }
    }

    /// Sends HAICO_SEND's message, once.
    fn send_check(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = self.checks.send.take() {
            self.composer.update(cx, |s, cx| s.set_value(text, window, cx));
            self.submit(window, cx);
        }
    }

    fn set_config(&mut self, config: Config, window: &mut Window, cx: &mut Context<Self>) {
        palette::apply(&config.theme, window, cx);
        self.config = config;
        self.fix_opts();
    }

    /// Points the options at a server and expert that exist.
    fn fix_opts(&mut self) {
        let c = &self.config;
        if !c.servers.iter().any(|s| s.name == self.opts.server) {
            self.opts.server = c.servers.first().map(|s| s.name.clone()).unwrap_or_default();
        }
        if !c.experts.iter().any(|x| x.name == self.opts.expert) {
            self.opts.expert = c.experts.first().map(|x| x.name.clone()).unwrap_or_default();
        }
    }

    pub fn ensure_models(&mut self, server: &str) {
        if server.is_empty() || self.models.contains_key(server) {
            return;
        }
        self.models.insert(server.to_string(), Models { loading: true, ..Default::default() });
        self.send(UiCmd::ListModels { server: server.to_string() });
    }

    pub fn refresh_models(&mut self) {
        let server = self.opts.server.clone();
        self.models.remove(&server);
        self.ensure_models(&server);
    }

    pub fn current_model(&self) -> Option<&ModelInfo> {
        self.models.get(&self.opts.server)?.list.iter().find(|m| m.id == self.opts.model)
    }

    fn show_chat(&mut self, chat: ChatView, turn: bool, window: &mut Window, cx: &mut Context<Self>) {
        let first_open = self.chat.as_ref().is_none_or(|c| c.id != chat.id);
        if first_open {
            self.editing = None;
            self.texts.clear();
            self.chase = false;
            // The new chat's own list follows.
            self.changes.set(Vec::new());
        }
        self.opts = chat.options.clone();
        self.fix_opts();
        let server = self.opts.server.clone();
        self.ensure_models(&server);
        match chat.approval {
            Some(approval) => self.approvals.insert(chat.id.clone(), approval),
            None => self.approvals.remove(&chat.id),
        };
        let count = chat.messages.len();
        let last_user = chat.messages.iter().rposition(|m| m.role == crate::store::Role::User);
        let placeholder = match (&chat.project, count) {
            (Some(_), 0) => PROJECT_PROMPT,
            _ => "Continue this conversation…",
        };
        self.chat = Some(OpenChat {
            id: chat.id,
            title: chat.title.into(),
            project: chat.project,
            busy: chat.busy,
            context_tokens: chat.context_tokens,
            messages: chat.messages.into_iter().map(Rc::new).collect(),
            queue: chat.queue,
            question: chat.question,
            todos: chat.todos,
            compactions: chat.compactions,
            compacting: chat.compacting,
            shortening: chat.shortening,
            hooking: chat.hooking,
            instructions: chat.instructions,
        });
        self.composer.update(cx, |s, cx| s.set_placeholder(placeholder, window, cx));

        let kept = self.list.logical_scroll_top();
        let following = self.list.is_following_tail();
        // A turn that goes on with a reply begun before (Continue) has nothing new to pin.
        let goes_on = self.chat.as_ref().zip(last_user).is_some_and(|(chat, question)| {
            chat.messages[question + 1..].iter().any(|m| !m.text.is_empty() || !m.tools.is_empty())
        });
        self.list.reset_with_uniform_height(count + 1, ROW_GUESS);
        self.moved.set(false);
        self.pin = None;
        if turn && (self.chase || goes_on) {
            self.list.set_follow_mode(FollowMode::Tail);
        } else if turn && let Some(question) = last_user {
            self.pin_to(question);
        } else if first_open && std::mem::take(&mut self.checks.top) {
            self.list.set_follow_mode(FollowMode::Normal);
            self.list.scroll_to(ListOffset { item_ix: 0, offset_in_item: px(0.) });
        } else if first_open || following {
            self.list.set_follow_mode(FollowMode::Tail);
        } else {
            // The same chat again (a message was deleted): the view stays where it was.
            self.list.set_follow_mode(FollowMode::Normal);
            self.list.scroll_to(kept);
        }
        self.attended(window, cx);
        self.send_check(window, cx);
    }

    pub fn new_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.chat = None;
        self.new_in = Place::Unfiled;
        self.editing = None;
        let last = &self.config.last;
        self.opts = ChatOptions {
            server: if last.server.is_empty() { self.opts.server.clone() } else { last.server.clone() },
            model: if last.model.is_empty() { self.opts.model.clone() } else { last.model.clone() },
            expert: if last.expert.is_empty() { self.opts.expert.clone() } else { last.expert.clone() },
            effort: last.effort.clone(),
            thoughts: last.thoughts,
            mode: last.mode,
            policies: last.policies.clone(),
        };
        self.fix_opts();
        let server = self.opts.server.clone();
        self.ensure_models(&server);
        self.pin = None;
        self.chase = false;
        self.texts.clear();
        self.list.reset(1);
        self.composer.update(cx, |s, cx| {
            s.set_placeholder("Ask anything…", window, cx);
            s.focus(window, cx);
        });
        cx.notify();
    }

    /// A new chat that is filed in `folder` once sent.
    pub fn new_chat_in(&mut self, folder: String, window: &mut Window, cx: &mut Context<Self>) {
        self.new_chat(window, cx);
        self.new_in = Place::Folder(folder);
    }

    /// A new chat beside the open one: in its project, or in its folder.
    pub fn new_chat_here(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(dir) = self.project_dir().cloned() {
            return self.send(UiCmd::DraftIn { dir });
        }
        let folder = match &self.chat {
            Some(chat) => self.chats.iter().find(|c| c.id == chat.id).and_then(|c| c.folder.clone()),
            None => None,
        };
        match folder {
            Some(folder) => self.new_chat_in(folder, window, cx),
            None => self.new_chat(window, cx),
        }
    }

    /// The directory of the project the open or the new chat is in.
    pub fn project_dir(&self) -> Option<&PathBuf> {
        match (&self.chat, &self.new_in) {
            (Some(chat), _) => chat.project.as_ref(),
            (None, Place::Project(dir)) => Some(dir),
            _ => None,
        }
    }

    pub fn project(&self) -> Option<&Project> {
        let dir = self.project_dir()?;
        self.projects.iter().find(|p| &p.dir == dir)
    }

    /// Asks for a directory; the controller makes the project, files it in `folder` and offers
    /// a chat in it.
    pub fn new_project(&mut self, folder: Option<String>) {
        self.send(UiCmd::PickProject { folder });
    }

    /// Puts the question at the top of the view, for the answer to grow below it rather than
    /// have the view chase the bottom. The spacer row (`layout_pin`) leaves it the room.
    fn pin_to(&mut self, question: usize) {
        self.pin = Some(question);
        self.pin_tries = 0;
        self.list.set_follow_mode(FollowMode::Normal);
        self.list.scroll_to(ListOffset { item_ix: question, offset_in_item: px(0.) });
    }

    /// Whether the transcript shows its end, going by the last layout. Not the list's own
    /// `is_scrolled_to_end`, which doesn't know until it has measured every row: in a long chat
    /// the button to the end never showed.
    pub fn at_end(&self) -> bool {
        self.list.is_following_tail()
            || self.list.max_offset_for_scrollbar().y + self.list.scroll_px_offset_for_scrollbar().y < px(1.)
    }

    /// Follows the end of the chat once the user has scrolled there. After a send the list doesn't
    /// (`pin_to`), and by itself it looks only after the layout, when a streaming reply has
    /// already grown past the end the user reached.
    fn follow(&mut self) {
        let width = self.list.viewport_bounds().size.width;
        if width != self.list_width {
            self.list_width = width;
            // The list forgets every height with its width.
            _ = self.list.clone().with_uniform_item_height(ROW_GUESS);
        }
        if self.moved.take() {
            self.pin_tries = PIN_TRIES;
            let at_end = self.at_end();
            let busy = self.chat.as_ref().is_some_and(|c| c.busy);
            self.chase = at_end && (busy || self.chase);
            if at_end && !self.list.is_following_tail() {
                self.list.set_follow_mode(FollowMode::Tail);
            }
        }
        // The question has gone off the top, so the answer needs no room kept for it.
        if self.list.is_following_tail() && self.pin.is_some_and(|pin| self.list.logical_scroll_top().item_ix > pin) {
            self.pin = None;
        }
    }

    /// Sizes the spacer under the transcript from the last layout, and keeps a fresh pin at the
    /// top until it holds there. One frame late: rows are only measured once laid out.
    fn layout_pin(&mut self, cx: &mut Context<Self>) {
        let Some(chat) = &self.chat else { return };
        let count = chat.messages.len();
        let viewport = self.list.viewport_bounds();
        let spacer = match self.pin {
            None => SPACER_MIN,
            Some(pin) => match (self.list.bounds_for_item(pin), self.list.bounds_for_item(count.saturating_sub(1))) {
                // A reply that outgrows the view brings this down to the minimum by itself.
                (Some(question), Some(last)) => (viewport.size.height - (last.bottom() - question.top())).max(SPACER_MIN),
                // A row with no height yet: the streaming reply, remeasured on every update, or
                // rows scrolled far off. The room stays as it was until it can be measured.
                _ => self.spacer,
            },
        };
        if (spacer - self.spacer).abs() > px(0.5) {
            self.spacer = spacer;
            self.list.remeasure_items(count..count + 1);
            cx.notify();
        }
        if let Some(pin) = self.pin
            && self.pin_tries < PIN_TRIES
        {
            let settled = self.list.bounds_for_item(pin).is_some_and(|b| (b.top() - viewport.top()).abs() < px(1.));
            if settled {
                self.pin_tries = PIN_TRIES;
            } else {
                self.pin_tries += 1;
                self.list.scroll_to(ListOffset { item_ix: pin, offset_in_item: px(0.) });
                cx.notify();
            }
        }
    }

    pub fn jump_to_latest(&mut self, cx: &mut Context<Self>) {
        self.pin = None;
        self.chase = self.chat.as_ref().is_some_and(|c| c.busy);
        self.list.set_follow_mode(FollowMode::Tail);
        cx.notify();
    }

    pub fn open_chat(&mut self, id: String) {
        if self.chat.as_ref().is_some_and(|c| c.id == id) {
            return;
        }
        self.send(UiCmd::OpenChat { id });
    }

    pub fn busy(&self) -> bool {
        self.chat.as_ref().is_some_and(|c| c.busy)
    }

    /// Sends what is in the composer; while a turn runs the controller has it wait for the next
    /// round. Never stops the turn: Enter used to, which lost the work of whoever pressed it to
    /// add something.
    pub fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let text = self.composer.read(cx).value().to_string();
        if text.trim().is_empty() && self.attachments.is_empty() {
            return;
        }
        // Text typed while the model waits for an answer is the answer. Sent as a message it
        // would wait for the round to end, and the round for the answer.
        if self.attachments.is_empty() && self.chat.as_ref().is_some_and(|c| c.question.is_some()) {
            self.composer.update(cx, |s, cx| s.set_value("", window, cx));
            return self.reply(Some(text), window, cx);
        }
        self.send(UiCmd::Send {
            chat_id: self.chat.as_ref().map(|c| c.id.clone()),
            text,
            attachments: self.attachments.iter().map(|a| a.id).collect(),
            options: self.opts.clone(),
            place: self.new_in.clone(),
        });
        self.config.last = crate::store::Last {
            server: self.opts.server.clone(),
            model: self.opts.model.clone(),
            expert: self.opts.expert.clone(),
            effort: self.opts.effort.clone(),
            thoughts: self.opts.thoughts,
            mode: self.opts.mode,
            policies: self.opts.policies.clone(),
            tools: Vec::new(),
            web: None,
        };
        self.attachments.clear();
        self.composer.update(cx, |s, cx| s.set_value("", window, cx));
        cx.notify();
    }

    /// Switches between Manual and Auto; an open chat takes it at once, even mid-turn.
    pub fn set_mode(&mut self, mode: Mode, cx: &mut Context<Self>) {
        self.opts.mode = mode;
        self.sync_access();
        cx.notify();
    }

    pub fn set_policy(&mut self, tool: &str, policy: Policy, cx: &mut Context<Self>) {
        self.opts.policies.insert(tool.to_string(), policy);
        self.sync_access();
        cx.notify();
    }

    /// Sets the policy of an MCP server or one of its tools. A server that is switched on starts
    /// right away, for its tools to be seen before the model gets them.
    pub fn set_mcp(&mut self, key: &str, value: Policy, cx: &mut Context<Self>) {
        self.set_policy(key, value, cx);
        match mcp::split(key) {
            // Set to what its server has, it goes on following it.
            Some((server, _)) if policy(&self.opts.policies, server) == value => {
                self.opts.policies.remove(key);
                self.sync_access();
            }
            None if value != Policy::Deny => self.start_mcp(key.to_string(), false),
            _ => {}
        }
    }

    pub fn start_mcp(&self, server: String, again: bool) {
        self.send(UiCmd::StartMcp { server, project: self.project_dir().cloned(), again });
    }

    /// The MCP servers this chat has on. One that works in a project's folder counts in a project
    /// only.
    pub fn mcp_on(&self) -> impl Iterator<Item = &McpServer> {
        let project = self.project_dir().is_some();
        let on = |s: &&McpServer| policy(&self.opts.policies, &s.key()) != Policy::Deny;
        self.config.mcp_servers.iter().filter(on).filter(move |s| project || !s.per_project())
    }

    /// How a server is doing, as far as this chat is concerned; None when it wasn't started.
    pub fn mcp_status(&self, key: &str) -> Option<&mcp::Status> {
        self.mcp.iter().find(|s| s.key == key && (s.project.is_none() || s.project.as_ref() == self.project_dir()))
    }

    fn sync_access(&self) {
        if let Some(chat) = &self.chat {
            self.send(UiCmd::SetAccess {
                chat_id: chat.id.clone(),
                mode: self.opts.mode,
                policies: self.opts.policies.clone(),
            });
        }
    }

    /// The approval the open chat waits on, if any.
    pub fn approval(&self) -> Option<&Approval> {
        self.approvals.get(&self.chat.as_ref()?.id)
    }

    /// Answers the call the open chat waits on.
    pub fn answer(&mut self, answer: Answer, window: &mut Window, cx: &mut Context<Self>) {
        let Some(chat) = &self.chat else { return };
        if self.approvals.remove(&chat.id).is_none() {
            return;
        }
        self.send(UiCmd::Answer { chat_id: chat.id.clone(), answer });
        self.reject_note.update(cx, |s, cx| s.set_value("", window, cx));
        self.composer.update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    /// Answers the model's question; None leaves it to the model.
    pub fn reply(&mut self, answer: Option<String>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(chat) = self.chat.as_mut().filter(|c| c.question.is_some()) else { return };
        chat.question = None;
        let chat_id = chat.id.clone();
        self.send(UiCmd::Reply { chat_id, answer });
        self.own_answer.update(cx, |s, cx| s.set_value("", window, cx));
        self.composer.update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    /// Has the older messages summarized for the model, to free its context.
    pub fn compact(&self) {
        let options = self.opts.clone();
        if !self.busy() {
            self.send_for_chat(|chat_id| UiCmd::Compact { chat_id, options });
        }
    }

    pub fn stop(&mut self) {
        if let Some(chat) = self.chat.as_ref().filter(|c| c.busy) {
            self.send(UiCmd::Stop { chat_id: chat.id.clone() });
        }
    }

    pub fn regenerate(&mut self) {
        if let Some(chat) = &self.chat {
            self.send(UiCmd::Regenerate { chat_id: chat.id.clone(), options: self.opts.clone(), undo: None });
        }
    }

    fn send_for_chat(&self, cmd: impl FnOnce(String) -> UiCmd) {
        if let Some(chat) = &self.chat {
            self.send(cmd(chat.id.clone()));
        }
    }

    /// Asks to put the files back to how they were before a message; the controller answers
    /// with what that means, and the user confirms it.
    pub fn undo_from(&self, from: usize) {
        self.send_for_chat(|chat_id| UiCmd::Undo { chat_id, from, sure: false });
    }

    pub fn show_changes(&mut self, open: bool, cx: &mut Context<Self>) {
        self.changes.open = open;
        if open {
            // The files may have been edited elsewhere since the list was made.
            self.send_for_chat(|chat_id| UiCmd::ListChanges { chat_id });
        }
        cx.notify();
    }

    /// Goes on with the open chat's turn, which was stopped or failed.
    pub fn continue_turn(&mut self) {
        if let Some(chat) = &self.chat {
            self.send(UiCmd::Continue { chat_id: chat.id.clone(), options: self.opts.clone() });
        }
    }

    pub fn start_edit(&mut self, index: usize, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.editing = Some(index);
        self.edit_input.update(cx, |s, cx| {
            s.set_value(text.to_string(), window, cx);
            s.focus(window, cx);
        });
        self.list.remeasure_items(index..index + 1);
        cx.notify();
    }

    pub fn cancel_edit(&mut self, cx: &mut Context<Self>) {
        if let Some(index) = self.editing.take() {
            self.list.remeasure_items(index..index + 1);
            cx.notify();
        }
    }

    pub fn send_edit(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let Some(chat) = &self.chat else { return };
        let text = self.edit_input.read(cx).value().to_string();
        if text.trim().is_empty() {
            return;
        }
        self.send(UiCmd::EditLast { chat_id: chat.id.clone(), text, options: self.opts.clone(), undo: None });
        self.editing = None;
        cx.notify();
    }

    pub fn delete_message(&mut self, index: usize) {
        if let Some(chat) = self.chat.as_ref().filter(|c| !c.busy) {
            self.send(UiCmd::DeleteMessage { chat_id: chat.id.clone(), index });
        }
    }

    /// Opens or closes a reasoning or tool section; its row is measured again.
    pub fn toggle_open(&mut self, key: String, index: usize, cx: &mut Context<Self>) {
        if !self.open.remove(&key) {
            self.open.insert(key);
        }
        self.list.remeasure_items(index..index + 1);
        cx.notify();
    }

    pub fn set_theme(&mut self, theme: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.config.theme = theme.to_string();
        palette::apply(theme, window, cx);
        self.send(UiCmd::SetTheme { theme: theme.to_string() });
        cx.notify();
    }

    /// The size of the chosen model's context as its server has it.
    pub fn auto_window(&self) -> Option<u64> {
        crate::llm::answering(&self.models.get(&self.opts.server)?.list, &self.opts.model)?.context_length
    }

    /// The size of the chosen model's context: the user's number, else the server's.
    pub fn window(&self) -> Option<u64> {
        self.config.window(&self.opts.server, &self.opts.model).or_else(|| self.auto_window())
    }

    /// Puts the chosen model's number into the field, as the menu opens.
    pub fn load_window(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (server, model) = (self.opts.server.clone(), self.opts.model.clone());
        let own = self.config.window(&server, &model).map(|n| n.to_string()).unwrap_or_default();
        let auto = self.auto_window().map_or("e.g. 128K".to_string(), |n| n.to_string());
        self.window_for = (server, model);
        self.window_input.update(cx, |s, cx| {
            s.set_placeholder(auto, window, cx);
            s.set_value(own, window, cx);
        });
    }

    /// Puts the number in the field in force. Not as it is typed: a turn would find the first
    /// digits to be the size, and summarize the chat to fit them.
    pub fn keep_window(&mut self, cx: &mut Context<Self>) {
        let Ok(tokens) = read_tokens(&self.window_input.read(cx).value()) else { return };
        let (server, model) = self.window_for.clone();
        if self.config.window(&server, &model) != tokens {
            self.config.set_window(&server, &model, tokens);
            self.send(UiCmd::SetWindow { server, model, tokens });
        }
        cx.notify();
    }

    /// Whether asking the chosen model for a level of effort may change anything. Only LM Studio
    /// says; other servers' models are taken to.
    pub fn takes_effort(&self) -> bool {
        let list = self.models.get(&self.opts.server).map(|m| m.list.as_slice()).unwrap_or_default();
        !crate::llm::answering(list, &self.opts.model).is_some_and(|m| m.no_effort)
    }

    /// How many sub-agents the chosen model runs at once when the user leaves it to the server.
    pub fn auto_at_once(&self) -> Option<usize> {
        crate::llm::answering(&self.models.get(&self.opts.server)?.list, &self.opts.model)?.parallel
    }

    /// Sets how many sub-agents the chosen model runs at once; None leaves it to the server.
    pub fn set_at_once(&mut self, at_once: Option<usize>, cx: &mut Context<Self>) {
        let (server, model) = (self.opts.server.clone(), self.opts.model.clone());
        self.config.set_at_once(&server, &model, at_once);
        self.send(UiCmd::SetAtOnce { server, model, at_once });
        cx.notify();
    }

    pub fn open_settings(&mut self, tab: settings::Tab, window: &mut Window, cx: &mut Context<Self>) {
        // They may have been added to since the last time.
        self.list_skills();
        self.list_hooks();
        let app = cx.entity().downgrade();
        let settings = cx.new(|cx| settings::Settings::new(self.config.clone(), &self.opts, tab, app, window, cx));
        self.settings = Some(settings.downgrade());
        // The backdrop shows what the dialog has, and goes back to what is saved once it is gone.
        cx.observe(&settings, |_, _, cx| cx.notify()).detach();
        cx.observe_release(&settings, |_, _, cx| cx.notify()).detach();
        settings::open(settings, window, cx);
    }

    pub fn list_hooks(&self) {
        self.send(UiCmd::ListHooks { project: self.project_dir().cloned() });
    }

    /// The hooks where the open or the new chat is, not those of the one before it.
    pub fn hooks_here(&self) -> Option<&hooks::Listed> {
        self.hooks.as_ref().filter(|h| h.project.as_ref() == self.project_dir())
    }

    /// Gives the user's word on the project's hooks they are shown.
    pub fn allow_hooks(&self, allow: bool) {
        if let Some(hooks::Listed { project: Some(project), fingerprint, .. }) = self.hooks_here() {
            self.send(UiCmd::AllowHooks { project: project.clone(), fingerprint: fingerprint.clone(), allow });
        }
    }

    pub fn save_settings(&mut self, config: Config) {
        // The dialog is gone before the controller sends the config back, and the old picture would
        // be read again in between.
        self.config.background = config.background.clone();
        self.config.background_opacity = config.background_opacity;
        self.send(UiCmd::SaveSettings { config });
    }

    pub fn probe(&self, server: crate::store::Server) {
        self.send(UiCmd::ProbeServer { server });
    }

    pub fn probe_audit(&self, audit: crate::store::Audit) {
        self.send(UiCmd::ProbeAudit { audit });
    }

    pub fn probe_mcp(&self, server: McpServer) {
        self.send(UiCmd::ProbeMcp { server, project: self.project_dir().cloned() });
    }

    pub fn copy(text: &str, window: &mut Window, cx: &mut App) {
        cx.write_to_clipboard(ClipboardItem::new_string(text.to_string()));
        window.push_notification("Copied", cx);
    }

    fn drop_files(&mut self, paths: &ExternalPaths) {
        let taken = |ext: &str| IMAGE_EXTENSIONS.contains(&ext) || video::EXTENSIONS.contains(&ext);
        let fit: Vec<_> = paths
            .paths()
            .iter()
            .filter(|p| p.extension().is_some_and(|e| taken(e.to_string_lossy().to_lowercase().as_str())))
            .cloned()
            .collect();
        // Other files are refused by the controller, which says why.
        let _ = self.core.send(Input::Attach(if fit.is_empty() { paths.paths().to_vec() } else { fit }));
    }

    /// Ctrl+V in the composer: attaches a pasted image, or files copied in Explorer.
    /// Returns false to let the text paste go on.
    pub fn paste(&mut self, cx: &mut App) -> bool {
        let Some(item) = cx.read_from_clipboard() else { return false };
        // Text wins when both are there: Excel and Word put a picture of the copied cells or
        // text beside it, and that picture is not what the user meant to paste.
        if item.entries().iter().any(|e| matches!(e, ClipboardEntry::String(s) if !s.text().trim().is_empty())) {
            return false;
        }
        for entry in item.entries() {
            match entry {
                // A model can't see an SVG; its markup, if any came along, pastes as text.
                ClipboardEntry::Image(image) if image.format != ImageFormat::Svg => {
                    let ext = image.format.extension().to_string();
                    let _ = self.core.send(Input::Paste { ext, bytes: image.bytes.clone() });
                    return true;
                }
                ClipboardEntry::ExternalPaths(paths) => {
                    self.drop_files(paths);
                    return true;
                }
                _ => {}
            }
        }
        false
    }
}

impl Render for HaicoView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.follow();
        self.layout_pin(cx);
        self.track_mention(window, cx);
        self.update_backdrop(window, cx);
        let p = palette(cx);
        let title = self.chat.as_ref().map(|c| c.title.clone()).unwrap_or_else(|| "New chat".into());
        let project = self.project_dir().map(|d| d.display().to_string());
        let changes_open = self.changes.open && project.is_some() && self.chat.is_some();
        let changes_known = project.is_some() && self.chat.is_some() && !self.changes.files.is_empty();
        // Where a chat started from a folder's + menu will be filed.
        let new_in = match (&self.chat, &self.new_in) {
            (None, Place::Folder(id)) => self.folders.iter().find(|f| &f.id == id).map(|f| format!("in {}", f.name)),
            _ => None,
        };
        let in_project = project.is_some();

        let title_bar = self.title_bar(window, &p);
        let root = v_flex_root()
            .id("haico")
            .key_context("Haico")
            .track_focus(&self.focus)
            .size_full()
            .bg(p.app)
            .text_color(p.text)
            .on_action(cx.listener(|this, _: &NewChat, window, cx| this.new_chat(window, cx)))
            .on_action(cx.listener(|this, _: &NewChatHere, window, cx| this.new_chat_here(window, cx)))
            .on_action(cx.listener(|this, _: &NewProject, _, _| this.new_project(None)))
            .on_action(cx.listener(|this, _: &OpenSettings, window, cx| {
                this.open_settings(settings::Tab::Servers, window, cx)
            }))
            .on_action(cx.listener(|this, _: &StopReply, _, _| this.stop()))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, _| this.drop_files(paths)))
            .children(self.backdrop.layer())
            .children(title_bar);
        let panes = h_flex_root()
            .w_full()
            .flex_1()
            .min_h_0()
            .when(self.sidebar_open, |d| d.child(sidebar::render(self, &p, cx)))
            .child(
                v_flex_root()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .bg(p.bg)
                    .when(self.sidebar_open, |d| d.border_l_1().border_color(p.border))
                    .overflow_hidden()
                    .children(self.backdrop.layer())
                    .child(
                        div()
                            .h(px(40.))
                            .flex_none()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .px(px(12.))
                            .when(!self.sidebar_open, |d| {
                                d.child(icon_btn("expand", Mdi::DockLeft, 18., "Show sidebar", &p).on_click(cx.listener(
                                    |this, _, _, cx| {
                                        this.sidebar_open = true;
                                        cx.notify();
                                    },
                                )))
                            })
                            .when(project.is_some(), |d| d.child(icon(Mdi::CodeBlockBraces, 18.).text_color(p.text_2)))
                            .child(div().font_weight(FontWeight::MEDIUM).truncate().max_w(relative(0.6)).child(title))
                            .when_some(project.or(new_in), |d, note| {
                                d.child(div().min_w_0().truncate().text_size(px(12.5)).text_color(p.muted).child(note))
                            })
                            .when_some(self.chat.as_ref().map(|c| c.id.clone()), |d, id| {
                                d.child(sidebar::chat_menu("chat-menu".into(), id, cx))
                            })
                            .child(div().flex_1())
                            .when(in_project && self.chat.is_some(), |d| {
                                d.child(
                                    icon_btn("new-chat-here", Mdi::Plus, 18., "New chat in this project (Ctrl+T)", &p)
                                        .on_click(cx.listener(|this, _, window, cx| this.new_chat_here(window, cx))),
                                )
                            })
                            .when(changes_known && !changes_open, |d| {
                                let (added, removed) = self.changes.totals();
                                d.child(
                                    div()
                                        .id("show-changes")
                                        .flex()
                                        .flex_none()
                                        .items_center()
                                        .gap(px(6.))
                                        .h(px(28.))
                                        .px(px(8.))
                                        .rounded(px(4.))
                                        .cursor_pointer()
                                        .hover(move |s| s.bg(p.hover))
                                        .tooltip(|window, cx| {
                                            gpui_kit::component::tooltip::Tooltip::new("Show what the model changed").build(window, cx)
                                        })
                                        .child(changes::counts(added, removed, &p))
                                        .child(icon(Mdi::DockRight, 18.).text_color(p.muted))
                                        .on_click(cx.listener(|this, _, _, cx| this.show_changes(true, cx))),
                                )
                            }),
                    )
                    .child(
                        div()
                            .relative()
                            .flex_1()
                            .min_h_0()
                            .flex()
                            .flex_col()
                            .child(transcript::render(self, &p, cx))
                            // The line under the header, over the messages that scroll under it.
                            .child(div().absolute().top_0().left_0().right_0().h(px(HEADER_LINE)).bg(linear_gradient(
                                180.,
                                linear_color_stop(p.header_line, 0.),
                                linear_color_stop(p.header_line.opacity(0.1), 1.),
                            ))),
                    )
                    .child(composer::render(self, &p, cx)),
            )
            .when(changes_open, |d| d.child(changes::panel(self, &p, window, cx)));
        root.child(panes)
    }
}

impl HaicoView {
    /// The bar that moves, maximizes and closes the window, where the desktop leaves it to the
    /// app (GNOME on Wayland); elsewhere it would be a second one.
    fn title_bar(&self, window: &Window, p: &Palette) -> Option<TitleBar> {
        if !matches!(window.window_decorations(), Decorations::Client { .. }) {
            return None;
        }
        let keep_placement = self.keep_placement.clone();
        let title = div().text_size(px(12.5)).text_color(p.muted).child(TITLE);
        // Without a ground of its own, it has the root's and the backdrop.
        let bar = TitleBar::new().bg(transparent_black()).border_color(p.border).child(title);
        Some(bar.on_close_window(move |_, window, cx| {
            // GPUI asks `on_window_should_close` only when the desktop closes the window.
            keep_placement(window, cx);
            window.remove_window();
        }))
    }
}

fn h_flex_root() -> Div {
    div().flex().flex_row()
}

fn v_flex_root() -> Div {
    div().flex().flex_col()
}

/// An icon drawn at `size` pixels.
pub fn icon(name: impl IconNamed, size: f32) -> Icon {
    Icon::new(name).size(px(size))
}

/// A square, borderless button showing one icon; `tip` says what it does.
pub fn icon_btn(id: impl Into<ElementId>, name: Mdi, size: f32, tip: &'static str, p: &Palette) -> Stateful<Div> {
    let hover = (p.hover, p.text);
    div()
        .id(id)
        .size(px(30.))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(4.))
        .text_color(p.muted)
        .cursor_pointer()
        .hover(move |s| s.bg(hover.0).text_color(hover.1))
        .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(tip).build(window, cx))
        .child(icon(name, size))
}

/// How long one pulse of a busy indicator takes.
const PULSE: std::time::Duration = std::time::Duration::from_millis(1200);

/// Makes `el` pulse between faint and full, `delay` seconds behind an undelayed pulse, the
/// way the Servo page's `pulse` animation did.
pub fn pulse<E: IntoElement + Styled + 'static>(el: E, id: impl Into<ElementId>, delay: f32) -> AnimationElement<E> {
    let shift = delay / PULSE.as_secs_f32();
    el.with_animation(id, Animation::new(PULSE).repeat(), move |el, t| {
        let t = (t - shift).rem_euclid(1.0);
        let wave = 0.5 - 0.5 * (t * std::f32::consts::TAU).cos();
        el.opacity(0.25 + 0.75 * wave)
    })
}

/// "8.4s" under a minute, "1m 35s" from there.
pub fn duration_text(ms: u64) -> String {
    if ms < 60_000 {
        return format!("{:.1}s", ms as f64 / 1000.0);
    }
    let secs = (ms + 500) / 1000;
    format!("{}m {:02}s", secs / 60, secs % 60)
}

/// 1200 → "1K", 131072 → "131K", 2000000 → "2M".
pub fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        let m = n as f64 / 1_000_000.0;
        return if n % 1_000_000 == 0 { format!("{m:.0}M") } else { format!("{m:.1}M") };
    }
    if n >= 1000 {
        return format!("{}K", (n as f64 / 1000.0).round());
    }
    n.to_string()
}

/// Reads a number of tokens as people write one: 131072, 131,072, 128K, 1M. None when there is
/// none, and Err when it is something else.
pub fn read_tokens(text: &str) -> Result<Option<u64>, ()> {
    let text: String = text.to_lowercase().chars().filter(|c| !c.is_whitespace() && !",_".contains(*c)).collect();
    if text.is_empty() {
        return Ok(None);
    }
    let (digits, unit) = match text.strip_suffix('k') {
        Some(digits) => (digits, 1e3),
        None => text.strip_suffix('m').map_or((text.as_str(), 1.), |digits| (digits, 1e6)),
    };
    let tokens = digits.parse::<f64>().map_err(|_| ())? * unit;
    if tokens.is_finite() && tokens >= 1. { Ok(Some(tokens as u64)) } else { Err(()) }
}

#[cfg(test)]
mod tests {
    // By name: GPUI brings a `test` macro of its own.
    use super::read_tokens;

    #[test]
    fn a_number_of_tokens_is_read_as_people_write_it() {
        for (text, tokens) in [("131072", 131_072), ("131,072", 131_072), (" 32 768 ", 32_768), ("128K", 128_000), ("1.5m", 1_500_000)] {
            assert_eq!(read_tokens(text), Ok(Some(tokens)), "{text}");
        }
        assert_eq!(read_tokens(" "), Ok(None));
        for bad in ["big", "0", "-5", "k", "inf", "12x"] {
            assert_eq!(read_tokens(bad), Err(()), "{bad}");
        }
    }
}
