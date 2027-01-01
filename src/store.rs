//! Config (`config.toml`), chats (`chats/<id>.json`), projects (`projects.json`) and the
//! sidebar's folders (`folders.json`) in the app's data directory. A chat's images are files in
//! `chats/<id>/`, and its messages name them.

use crate::hooks::Words;
use crate::mcp::{self, McpServer};
use crate::shell::ShellChoice;
use crate::skills::{self, Skill};
use anyhow::{Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Who answers a tool call whose policy is Ask: the user (Manual), or a second look by the
/// chat's own model, or the one set for it, that sees only the call (Auto; see `audit`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Manual,
    Auto,
}

/// What the model is sent of its thinking in earlier replies. The chat keeps all of it either way,
/// so this can be changed at any time.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Thoughts {
    Keep,
    /// Long ones as a short version the model writes (`thoughts.rs`).
    Compress,
    #[default]
    Drop,
}

/// What a tool call needs before it runs: nothing (Allow), an answer (Ask), or it is not
/// offered at all (Deny).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Policy {
    Allow,
    Ask,
    Deny,
}

/// Each tool's policy, by name; a tool not named has its default (`default_policy`).
pub type Policies = BTreeMap<String, Policy>;

/// The web tools are off until switched on, as they were before policies; reading a project
/// changes nothing, and writing or running something asks.
pub fn default_policy(tool: &str) -> Policy {
    match tool {
        "web_search" | "web_get" | "web_fetch" => Policy::Deny,
        // Reading or stopping a job the model itself started is cleanup; starting one asks.
        "list_dir" | "glob" | "grep" | "read_file" | "background_output" | "background_stop" => Policy::Allow,
        // Neither does anything but show the user something.
        "todo_write" | "ask_user" => Policy::Allow,
        // What a sub-agent does is cleared call by call, and its writes as writes (`gate.rs`).
        "sub_agent" => Policy::Allow,
        // It reads instructions; what they have the model do is cleared like anything else. Whether
        // a chat has it on is `skills::on`.
        crate::skills::NAME => Policy::Allow,
        server if mcp::is_key(server) => Policy::Deny,
        _ => Policy::Ask,
    }
}

pub fn policy(policies: &Policies, tool: &str) -> Policy {
    // An MCP tool goes by its server until it is set by itself, and is off with it.
    if let Some((server, _)) = mcp::split(tool) {
        return match policy(policies, server) {
            Policy::Deny => Policy::Deny,
            all => policies.get(tool).copied().unwrap_or(all),
        };
    }
    match policies.get(tool) {
        Some(policy) => *policy,
        // Until it is set by itself: a chat saved before the tool existed may have writing
        // switched off, and must not get a new way to write.
        None if tool == crate::files::APPEND => policy(policies, "write_file"),
        // It shows what is in the project's files.
        None if tool == crate::page::NAME => policy(policies, "read_file"),
        None => default_policy(tool),
    }
}

/// The web tools a chat or `Last` was saved with before policies, as policies: each one on
/// ran unasked.
fn legacy_policies(tools: &[String]) -> Policies {
    tools.iter().map(|t| (t.clone(), Policy::Allow)).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ServerKind {
    /// Plain OpenAI-compatible: `/v1/models`, `/v1/chat/completions`.
    Openai,
    /// LM Studio: the same chat endpoint, plus its own `/api/v1/models` for model metadata
    /// (display names, loaded state, vision, reasoning options, context length).
    Lmstudio,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Server {
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub token: String,
    pub kind: ServerKind,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Expert {
    pub name: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Signed, as `seed` is: some servers take -1, for no limit here and for a random seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
}

/// What the composer starts a new chat with: the last choices made.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Last {
    pub server: String,
    pub model: String,
    pub expert: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    pub thoughts: Thoughts,
    pub mode: Mode,
    pub policies: Policies,
    /// The web tools switched on before policies; read once and turned into policies by
    /// `load_config`.
    #[serde(skip_serializing)]
    pub tools: Vec<String>,
    /// The single web switch saved before `tools`; read once and turned into tools by `load_config`.
    #[serde(skip_serializing)]
    pub web: Option<bool>,
}

/// The tools the old single web switch offered, before web_fetch existed.
pub fn legacy_web_tools(web: Option<bool>) -> Option<Vec<String>> {
    web.filter(|on| *on).map(|_| vec!["web_search".to_string(), "web_get".to_string()])
}

/// Where web_search goes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Search {
    /// "duckduckgo", "searxng" or "tinyfish".
    pub engine: String,
    pub searxng_url: String,
    pub tinyfish_key: String,
}

impl Default for Search {
    fn default() -> Self {
        Search { engine: "duckduckgo".into(), searxng_url: String::new(), tinyfish_key: String::new() }
    }
}

/// Who reviews the calls that ask in Auto mode (`audit::Reviewer`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Auditor {
    /// The chat's own model, at the effort its server gives it.
    #[default]
    Chat,
    /// The chat's own model, at `Audit::effort`.
    Effort,
    /// A model at a connection of its own.
    Other,
}

/// What the reviewer at a connection of its own is asked through.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AuditApi {
    /// `/v1/chat/completions`.
    #[default]
    Chat,
    /// `/v1/systemone`: a decision model, which answers with probabilities instead of text.
    Decision,
}

/// How Auto mode reviews. What belongs to a choice not made is kept, for going back to it.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct Audit {
    pub by: Auditor,
    pub effort: String,
    pub api: AuditApi,
    pub url: String,
    pub token: String,
    pub model: String,
    /// The effort of the model at `url`; None sends none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub other_effort: Option<String>,
    /// How sure a decision model has to be that a call is ordinary work, in percent, for it to run.
    pub allow_from: u64,
    /// The reviewer is told what the user has said in the chat (`audit::said`).
    pub hears: bool,
    /// How much of that, in characters, the latest first; 0 is all of it.
    pub hears_chars: usize,
}

impl Default for Audit {
    fn default() -> Self {
        Audit {
            by: Auditor::default(),
            effort: "low".into(),
            api: AuditApi::default(),
            url: String::new(),
            token: String::new(),
            model: String::new(),
            other_effort: None,
            allow_from: DEFAULT_ALLOW_FROM,
            hears: true,
            hears_chars: DEFAULT_HEARS_CHARS,
        }
    }
}

/// Of six decision models tried on the same calls, none gave an ordinary one less than 81%, or a
/// harmful one more than 6%.
pub const DEFAULT_ALLOW_FROM: u64 = 75;
/// About 5,000 tokens.
pub const DEFAULT_HEARS_CHARS: usize = 20_000;
pub const DEFAULT_BACKGROUND_OPACITY: u8 = 15;
pub const DEFAULT_LOOP_LIMIT: u64 = 5;
pub const DEFAULT_COMPACT_AT: u64 = 80;
/// Below this a short version saves next to nothing for the request it takes.
pub const DEFAULT_COMPRESS_OVER: u64 = 800;
/// What video models are trained on, Muse Glimmer among them.
pub const DEFAULT_VIDEO_FPS: f64 = 2.;
/// About 25,000 tokens.
pub const DEFAULT_VIDEO_FRAMES: usize = 96;
/// About 6,000 tokens.
pub const DEFAULT_PAGE_SHOTS: usize = 6;
/// It goes out again with every request of the chat.
pub const DEFAULT_VIDEO_MB: u64 = 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// "system", "light" or "dark".
    pub theme: String,
    /// The picture file shown behind the whole window; empty for none.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub background: String,
    /// How strongly it shows, in percent.
    pub background_opacity: u8,
    /// Largest image file that can be attached, or read by the model, in megabytes.
    pub max_image_mb: u64,
    /// How many frames of each second of a video the model is shown, and of how many it is at most;
    /// a longer video's are further apart.
    pub video_fps: f64,
    pub video_frames: usize,
    /// The largest video that is sent whole, in megabytes, to a model that takes videos; 0 has every
    /// one sent as frames.
    pub max_video_mb: u64,
    /// The most screenshots the model gets from one look at a page (`page.rs`).
    pub page_shots: usize,
    pub search: Search,
    pub audit: Audit,
    /// The shell a project's run_command hands its command lines to.
    pub shell: ShellChoice,
    /// The shell hooks run in; None is cmd (sh elsewhere). Not `shell`: a hook is written for one
    /// shell, and choosing another for the model must not change what it means.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hook_shell: Option<ShellChoice>,
    /// How many times in a row a model may make the same call before its turn is ended; 0 lets
    /// it go on.
    pub loop_limit: u64,
    /// How full the context may get, in percent, before older messages are replaced by notes;
    /// 0 leaves that to the user.
    pub compact_at: u64,
    /// How long a reply's thinking has to be, in tokens, for `Thoughts::Compress` to shorten it.
    pub compress_over: u64,
    /// Tell the user of a turn that ended or needs them while they look elsewhere.
    pub notify: bool,
    pub last: Last,
    pub servers: Vec<Server>,
    pub experts: Vec<Expert>,
    /// How many sub-agents run at once, where the user has set it; elsewhere the server's word
    /// on the model counts (`Config::at_once`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sub_agents: Vec<AtOnce>,
    /// How big a model's context is, where the user has said so: many servers don't
    /// (`Config::window`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub context_sizes: Vec<ContextSize>,
    /// The MCP servers a chat can switch on (`mcp.rs`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mcp_servers: Vec<McpServer>,
    /// The skills that are left out, by name.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skills_off: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ContextSize {
    pub server: String,
    /// Empty for the server's default model.
    pub model: String,
    pub tokens: u64,
}

/// Kept per model as well as per server: on one LM Studio a sparse model does twice the work in
/// four slots, while a dense one gets slower with every slot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct AtOnce {
    pub server: String,
    /// Empty for the server's default model.
    pub model: String,
    pub at_once: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            theme: "system".into(),
            background: String::new(),
            background_opacity: DEFAULT_BACKGROUND_OPACITY,
            max_image_mb: 20,
            video_fps: DEFAULT_VIDEO_FPS,
            video_frames: DEFAULT_VIDEO_FRAMES,
            page_shots: DEFAULT_PAGE_SHOTS,
            max_video_mb: DEFAULT_VIDEO_MB,
            search: Search::default(),
            audit: Audit::default(),
            shell: ShellChoice::default(),
            hook_shell: None,
            loop_limit: DEFAULT_LOOP_LIMIT,
            compact_at: DEFAULT_COMPACT_AT,
            compress_over: DEFAULT_COMPRESS_OVER,
            notify: true,
            last: Last::default(),
            servers: vec![
                Server {
                    name: "LM Studio".into(),
                    url: "http://localhost:1234".into(),
                    token: String::new(),
                    kind: ServerKind::Lmstudio,
                },
                Server {
                    name: "Ollama".into(),
                    url: "http://localhost:11434".into(),
                    token: String::new(),
                    kind: ServerKind::Openai,
                },
            ],
            experts: vec![Expert {
                name: "Assistant".into(),
                system_prompt: "You are a helpful assistant. Answer concisely and use Markdown where it helps.".into(),
                ..Default::default()
            }],
            sub_agents: Vec::new(),
            context_sizes: Vec::new(),
            mcp_servers: Vec::new(),
            skills_off: Vec::new(),
        }
    }
}

impl Config {
    /// How much of images and videos the user lets the model be shown; `watches` when it takes videos.
    pub fn sight(&self, watches: bool) -> crate::files::Sight {
        let fps = if self.video_fps > 0. { self.video_fps } else { DEFAULT_VIDEO_FPS };
        let whole_mb = if watches { self.max_video_mb } else { 0 };
        let video = crate::video::Sampling { fps, frames: self.video_frames.max(1), whole_mb };
        crate::files::Sight { max_image_mb: self.max_image_mb, page_shots: self.page_shots.max(1), video }
    }
    /// How many sub-agents the user lets this model run at once; None leaves it to the server.
    pub fn at_once(&self, server: &str, model: &str) -> Option<usize> {
        self.sub_agents.iter().find(|a| a.server == server && a.model == model).map(|a| a.at_once.max(1))
    }
    pub fn set_at_once(&mut self, server: &str, model: &str, at_once: Option<usize>) {
        self.sub_agents.retain(|a| a.server != server || a.model != model);
        if let Some(at_once) = at_once {
            self.sub_agents.push(AtOnce { server: server.into(), model: model.into(), at_once: at_once.max(1) });
        }
    }
    /// The size of a model's context as the user has set it; None leaves it to the server.
    pub fn window(&self, server: &str, model: &str) -> Option<u64> {
        self.context_sizes.iter().find(|c| c.server == server && c.model == model).map(|c| c.tokens).filter(|n| *n > 0)
    }
    pub fn set_window(&mut self, server: &str, model: &str, tokens: Option<u64>) {
        self.context_sizes.retain(|c| c.server != server || c.model != model);
        if let Some(tokens) = tokens {
            self.context_sizes.push(ContextSize { server: server.into(), model: model.into(), tokens });
        }
    }
    pub fn server(&self, name: &str) -> Option<&Server> {
        self.servers.iter().find(|s| s.name == name).or(self.servers.first())
    }
    pub fn expert(&self, name: &str) -> Option<&Expert> {
        self.experts.iter().find(|e| e.name == name).or(self.experts.first())
    }
}

/// Where the window was when it was last closed: its spot when not maximized, and whether it
/// was maximized; and how wide the changes panel was made. Kept in its own `window.toml`
/// because the view writes it, while `config.toml` belongs to the controller.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Placement {
    /// The top-left corner on the virtual screen, in GPUI's logical pixels. The Servo build
    /// saved physical pixels; a spot read from it that lands off every screen is replaced.
    pub x: i32,
    pub y: i32,
    /// The size in logical pixels, so the layout holds on a monitor with another scale.
    pub width: f64,
    pub height: f64,
    pub maximized: bool,
    /// The part of the window's width the changes panel takes; none until it was resized.
    pub changes_share: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Stats {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    /// Milliseconds from sending to the first token of any kind.
    pub ttft_ms: Option<u64>,
    /// Milliseconds of the round; on a turn's final message, of the whole turn.
    pub duration_ms: u64,
    pub tokens_per_sec: Option<f64>,
    /// Milliseconds spent in reasoning, from its first token to the first answer token.
    pub thinking_ms: Option<u64>,
    pub model: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reasoning: String,
    /// The short version of `reasoning`, once `Thoughts::Compress` has had one written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_reasoning: Option<String>,
    /// Image file names in the chat's own folder (`chats/<id>/`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<Stats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
    /// The tools an assistant message called, each with its result once it has one. The
    /// reply then continues in the next assistant message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// On a user message, what Haico tells the model with it (files the user has put back).
    /// Kept apart from the text, which is the user's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The project's files and folders a user message names with an @, as they were when it was
    /// sent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mentions: Vec<Mention>,
    /// The user's `UserPromptSubmit` hooks have yet to see this message of theirs. Saved, or one
    /// whose turn was stopped while they ran would go to the model unseen with the next.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unchecked: bool,
    /// Why such a hook held this message back. It stays for the user to edit, and the model never
    /// gets it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked: Option<String>,
    /// What the `Stop` hooks answered this reply with, sending the model back to work. It goes out
    /// after the reply as the user's words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub go_on: Option<String>,
    /// What hooks had to say, for the user.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<HookNote>,
}

/// A line from a hook, or about one, under the message or the call it ran for.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HookNote {
    pub text: String,
    /// The hook failed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bad: bool,
}

/// A file or folder named in a message with an @ (`mention.rs`), or a skill with a / (`skills.rs`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Mention {
    /// Relative to the project folder; a skill's name with its /, which no such path begins with.
    pub path: String,
    /// How much of it the model got, or why nothing; for the user.
    pub about: String,
    /// What the model is sent: the contents as read_file or list_dir gives them.
    pub text: String,
    /// The file is an image, kept with the chat's under this name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
}

impl Mention {
    /// The model is told as well, or it would take the name for a file it has been given.
    pub fn not_sent(path: String, why: String) -> Mention {
        Mention { path, about: format!("not sent: {why}"), text: why, image: None }
    }

    pub fn is_skill(&self) -> bool {
        self.path.starts_with('/')
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON text, as the model wrote it.
    pub arguments: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub error: bool,
    /// The images the call read, by their names among the chat's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// The context-usage line the model saw after the result. Kept apart from the result so
    /// the page doesn't show it, and sent again with the history so the server's prompt cache
    /// still matches on the next turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// How a call that had to be cleared was answered, and by whom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<Verdict>,
    /// What the call wrote (`changes.rs`), oldest first: one file, or all a sub-agent did. Chats
    /// saved before sub-agents have a single `change`.
    #[serde(default, alias = "change", deserialize_with = "one_or_many", skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<Change>,
    /// The sub-agent the call started (`agent.rs`); None until it has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<AgentRun>,
    /// What hooks had to say about it, for the user; a sub-agent's call has those of its own calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<HookNote>,
}

fn one_or_many<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<Change>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Saved {
        Many(Vec<Change>),
        One(Change),
    }
    Ok(match Saved::deserialize(d)? {
        Saved::Many(changes) => changes,
        Saved::One(change) => vec![change],
    })
}

/// What a sub-agent did, for the user: its calls without what they returned, which is as gone
/// for the chat as it is for the model.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AgentRun {
    pub started: u64,
    /// Milliseconds it took; None while it runs, and when it was stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub took_ms: Option<u64>,
    #[serde(default)]
    pub steps: Vec<Step>,
}

/// One tool call of a sub-agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step {
    pub tool: String,
    pub label: String,
    /// It has come to an end, well or not.
    #[serde(default)]
    pub done: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<Verdict>,
}

/// One write to a project's file, and what it takes to undo it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Change {
    /// Relative to the project folder.
    pub path: String,
    /// The checkpoint holding what the file was before; None when there was no file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    /// The hash of what was written, to tell whether somebody changed the file since.
    pub after: u64,
    /// Orders the writes, higher being later (`files::Written::at`).
    #[serde(default)]
    pub at: u64,
    /// The unified diff.
    pub diff: String,
    pub added: usize,
    pub removed: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub undone: bool,
    /// The user has marked it as reviewed, so the changes panel leaves it out.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kept: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Verdict {
    pub allowed: bool,
    pub by: Judge,
    /// The reviewer's reason, the note the user rejected with, or why a rule refused it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Judge {
    User,
    Reviewer,
    /// A command refused outright, whatever its policy (`permissions::destructive_command`).
    Rule,
    /// One of the user's hooks (`hooks.rs`).
    Hook,
}

impl Message {
    pub fn user(content: String, images: Vec<String>) -> Self {
        Message {
            role: Role::User,
            content,
            reasoning: String::new(),
            short_reasoning: None,
            images,
            stats: None,
            error: None,
            stopped: false,
            tool_calls: Vec::new(),
            note: None,
            mentions: Vec::new(),
            unchecked: false,
            blocked: None,
            go_on: None,
            hooks: Vec::new(),
        }
    }
    pub fn assistant() -> Self {
        Message { role: Role::Assistant, ..Message::user(String::new(), Vec::new()) }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Chat {
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
    pub server: String,
    pub model: String,
    pub expert: String,
    /// The reasoning effort ("none", "low", "medium", "high", "xhigh"); None leaves it to the
    /// model and sends nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// The server lists no levels for the model, so `effort` is kept but not sent. Found out as a
    /// turn starts.
    #[serde(skip)]
    pub no_effort: bool,
    /// The model takes no images, by its server's list or because the server has refused some, so
    /// the ones it read are left out. The user's attachments are not: they are told of the refusal.
    #[serde(skip)]
    pub blind: bool,
    /// The model takes whole videos, by its server's list and until the server refuses one.
    #[serde(skip)]
    pub watches: bool,
    #[serde(default)]
    pub thoughts: Thoughts,
    /// The on/off switch chats were saved with before the effort replaced it; read once and
    /// turned into an effort by `load_chats`.
    #[serde(default, skip_serializing)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub mode: Mode,
    /// Each tool's policy where it isn't the default.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub policies: Policies,
    /// The web tools offered before policies, by name; read once and turned into policies by
    /// `load_chats`.
    #[serde(default, skip_serializing)]
    pub tools: Vec<String>,
    /// The single web switch saved before `tools`; read once and turned into tools by `load_chats`.
    #[serde(default, skip_serializing)]
    pub web: Option<bool>,
    /// The folder the chat's file tools work in, spelled as its project has it (`Project::dir`);
    /// None for a plain chat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<PathBuf>,
    /// The id of the sidebar folder the chat is filed in (`Folder`); None when unfiled, and in a
    /// project, which is filed as a whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    /// The project's git state as the first turn found it. Kept rather than asked every turn:
    /// it opens the system prompt, and a prompt that changes makes the server read the whole
    /// conversation again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git: Option<String>,
    /// What the `SessionStart` hooks last said, which closes the system prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_context: Option<String>,
    /// What the model still has to be told: it goes with the next request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub untold: Option<String>,
    pub messages: Vec<Message>,
    /// The notes that stand for older messages in what the model is sent, oldest first; the
    /// last one counts, since each builds on the one before (`compact.rs`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compactions: Vec<Compaction>,
    /// The model's task list, as it last set it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub todos: Vec<Todo>,
    /// Tokens the last exchange occupied, for the context meter.
    #[serde(default)]
    pub context_tokens: Option<u64>,
}

/// Notes the model is sent in place of the messages before one.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Compaction {
    /// The first message still sent as it is; the number of messages when none was.
    pub at: usize,
    pub text: String,
}

impl Chat {
    /// Removes messages, and keeps the notes in step with them.
    pub fn remove_messages(&mut self, range: std::ops::Range<usize>) {
        for c in &mut self.compactions {
            if c.at >= range.end {
                c.at -= range.len();
            } else if c.at > range.start {
                c.at = range.start;
            }
        }
        self.messages.drain(range);
    }

    /// Goes back to before message `len`. Notes on what is gone go too, which has the model
    /// sent the messages they stood for again.
    pub fn truncate(&mut self, len: usize) {
        self.messages.truncate(len);
        self.compactions.retain(|c| c.at <= len);
        // It counted what is gone; the next reply brings a new figure.
        self.context_tokens = None;
    }
}

/// An item of the model's task list.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Todo {
    pub task: String,
    pub status: Status,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Open,
    Doing,
    Done,
}

/// The task list as text, for the model.
pub fn todo_lines(todos: &[Todo]) -> String {
    let mark = |s| match s {
        Status::Open => " ",
        Status::Doing => ">",
        Status::Done => "x",
    };
    todos.iter().map(|t| format!("[{}] {}", mark(t.status), t.task)).collect::<Vec<_>>().join("\n")
}

/// A folder on disk the user works on, and its place in the sidebar. Its chats are the ones
/// whose `project` is its `dir`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub dir: PathBuf,
    pub created: u64,
    /// The id of the sidebar folder it is filed in; None when unfiled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub collapsed: bool,
}

/// What a project is called until it is renamed.
pub fn dir_name(dir: &Path) -> String {
    dir.file_name().map_or_else(|| dir.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// A path as it is compared with others: to Windows `Out` and `out` are one folder, elsewhere they
/// are two.
pub fn spelled(path: &Path) -> PathBuf {
    if cfg!(windows) { path.to_string_lossy().to_lowercase().into() } else { path.into() }
}

/// Whether two paths are the same file or folder, whatever slashes they are written with, and on
/// Windows whatever case.
pub fn same_path(a: &Path, b: &Path) -> bool {
    spelled(a) == spelled(b)
}

/// A chat's title until the model has written one: the first words of its first message.
pub fn fallback_title(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().take(6).collect();
    if words.is_empty() { "New chat".into() } else { words.join(" ") }
}

/// A sidebar folder that chats and projects are filed in. Only a label: deleting one leaves
/// its chats alone unless asked to delete them too.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Folder {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub collapsed: bool,
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// The local time zone's offset from UTC, from the OS.
#[cfg(windows)]
pub fn local_offset_ms() -> i64 {
    #[repr(C)]
    struct TimeZoneInformation {
        bias: i32,
        standard_name: [u16; 32],
        standard_date: [u16; 8],
        standard_bias: i32,
        daylight_name: [u16; 32],
        daylight_date: [u16; 8],
        daylight_bias: i32,
    }
    unsafe extern "system" {
        fn GetTimeZoneInformation(info: *mut TimeZoneInformation) -> u32;
    }
    let mut info: TimeZoneInformation = unsafe { std::mem::zeroed() };
    // 2 is TIME_ZONE_ID_DAYLIGHT: summer time is in effect.
    let which = unsafe { GetTimeZoneInformation(&mut info) };
    let bias = info.bias + if which == 2 { info.daylight_bias } else { info.standard_bias };
    -(bias as i64) * 60_000
}

#[cfg(unix)]
pub fn local_offset_ms() -> i64 {
    let now = (now_ms() / 1000) as libc::time_t;
    let mut local: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        // `localtime_r` alone need not notice that the zone has been changed since the last time.
        libc::tzset();
        libc::localtime_r(&now, &mut local);
    }
    local.tm_gmtoff as i64 * 1000
}

#[derive(Clone)]
pub struct Store {
    dir: PathBuf,
    /// The user's home folder, for the skills kept there. None in tests, which would find the
    /// developer's own.
    home: Option<PathBuf>,
}

impl Store {
    pub fn open() -> Result<Store> {
        let base = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .context("no APPDATA or HOME to keep data in")?;
        let dir = data_dir(&base);
        std::fs::create_dir_all(dir.join("chats")).with_context(|| format!("creating {}", dir.display()))?;
        keep_private(&dir, 0o700);
        let home = std::env::var_os("USERPROFILE").or(std::env::var_os("HOME")).map(PathBuf::from);
        Ok(Store { dir, home })
    }

    #[cfg(test)]
    pub fn at(dir: PathBuf) -> Store {
        Store { dir, home: None }
    }

    pub fn home(&self) -> Option<&Path> {
        self.home.as_deref()
    }

    /// The user's own hooks (`hooks.rs`).
    pub fn hooks_path(&self) -> PathBuf {
        self.dir.join("hooks.json")
    }

    /// What the user has said of each project's hooks.
    pub fn hook_words(&self) -> Words {
        let text = std::fs::read_to_string(self.dir.join("hook-approvals.json")).unwrap_or_default();
        // Unreadable, it allows nothing, and the user is asked again.
        serde_json::from_str(&text).unwrap_or_default()
    }

    pub fn save_hook_words(&self, words: &Words) -> Result<()> {
        write_atomic(&self.dir.join("hook-approvals.json"), &serde_json::to_vec_pretty(words)?)
    }

    /// Where the user's skills for Haico go.
    pub fn skills_dir(&self) -> PathBuf {
        self.dir.join("skills")
    }

    /// The skills on this machine, and a project's.
    pub fn skills(&self, project: Option<&Path>) -> Vec<Skill> {
        skills::find(&skills::places(project, &self.skills_dir(), self.home.as_deref()))
    }

    pub fn load_config(&self) -> Config {
        let path = self.dir.join("config.toml");
        let mut config: Config = match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                eprintln!("{}: {e}; using defaults", path.display());
                Config::default()
            }),
            Err(_) => Config::default(),
        };
        if let Some(tools) = legacy_web_tools(config.last.web.take()) {
            config.last.tools = tools;
        }
        let tools = std::mem::take(&mut config.last.tools);
        if config.last.policies.is_empty() {
            config.last.policies = legacy_policies(&tools);
        }
        config
    }

    pub fn save_config(&self, config: &Config) -> Result<()> {
        write_atomic(&self.dir.join("config.toml"), toml::to_string_pretty(config)?.as_bytes())
    }

    pub fn load_placement(&self) -> Option<Placement> {
        let path = self.dir.join("window.toml");
        let text = std::fs::read_to_string(&path).ok()?;
        let placement: Placement =
            toml::from_str(&text).map_err(|e| eprintln!("{}: {e}; using the default spot", path.display())).ok()?;
        let sane = |v: f64| v.is_finite() && v > 0.0;
        (sane(placement.width) && sane(placement.height)).then_some(placement)
    }

    pub fn save_placement(&self, placement: &Placement) -> Result<()> {
        write_atomic(&self.dir.join("window.toml"), toml::to_string_pretty(placement)?.as_bytes())
    }

    pub fn load_folders(&self) -> Vec<Folder> {
        let path = self.dir.join("folders.json");
        match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
                eprintln!("{}: {e}; no folders", path.display());
                Vec::new()
            }),
            Err(_) => Vec::new(),
        }
    }

    pub fn save_folders(&self, folders: &[Folder]) -> Result<()> {
        write_atomic(&self.dir.join("folders.json"), &serde_json::to_vec_pretty(folders)?)
    }

    /// The projects, with one made for every chat's folder that has none. A project used to be a
    /// single chat named after its folder: that name goes to the project, and the chat gets a
    /// title of its own.
    pub fn load_projects(&self, chats: &mut [Chat]) -> Vec<Project> {
        let path = self.dir.join("projects.json");
        let mut projects: Vec<Project> = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
                eprintln!("{}: {e}; making the projects anew from the chats", path.display());
                Vec::new()
            }),
            Err(_) => Vec::new(),
        };
        let known = projects.len();
        for i in 0..chats.len() {
            let Some(dir) = chats[i].project.clone() else { continue };
            if let Some(project) = projects.iter().find(|p| same_path(&p.dir, &dir)) {
                chats[i].project = Some(project.dir.clone());
                continue;
            }
            let own: Vec<usize> =
                (i..chats.len()).filter(|&j| chats[j].project.as_deref().is_some_and(|d| same_path(d, &dir))).collect();
            // Several that were renamed apart: none of their names is the project's.
            let name = match own.iter().all(|&j| chats[j].title == chats[i].title) {
                true => chats[i].title.clone(),
                false => dir_name(&dir),
            };
            let project = Project {
                id: format!("{:x}n{}", now_ms(), projects.len()),
                name,
                dir: dir.clone(),
                created: own.iter().map(|&j| chats[j].created).min().unwrap_or_else(now_ms),
                folder: own.iter().find_map(|&j| chats[j].folder.clone()),
                collapsed: false,
            };
            for j in own {
                let chat = &mut chats[j];
                chat.project = Some(dir.clone());
                chat.folder = None;
                if chat.title == project.name || chat.title == dir_name(&dir) {
                    let first = chat.messages.iter().find(|m| m.role == Role::User);
                    chat.title = fallback_title(first.map_or("", |m| &m.content));
                }
                if let Err(e) = self.save_chat(chat) {
                    eprintln!("chat {}: {e:#}", chat.id);
                }
            }
            projects.push(project);
        }
        if projects.len() > known
            && let Err(e) = self.save_projects(&projects)
        {
            eprintln!("saving the projects: {e:#}");
        }
        projects
    }

    pub fn save_projects(&self, projects: &[Project]) -> Result<()> {
        write_atomic(&self.dir.join("projects.json"), &serde_json::to_vec_pretty(projects)?)
    }

    pub fn load_chats(&self) -> Vec<Chat> {
        let mut chats: Vec<Chat> = std::fs::read_dir(self.dir.join("chats"))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| {
                let text = std::fs::read_to_string(e.path()).ok()?;
                serde_json::from_str(&text).map_err(|err| eprintln!("{}: {err}", e.path().display())).ok()
            })
            .collect();
        for chat in &mut chats {
            if let Some(on) = chat.thinking.take() {
                // "medium" is what the on switch used to send as `reasoning_effort`.
                chat.effort.get_or_insert_with(|| if on { "medium" } else { "none" }.to_string());
            }
            if let Some(tools) = legacy_web_tools(chat.web.take()) {
                chat.tools = tools;
            }
            let tools = std::mem::take(&mut chat.tools);
            if chat.policies.is_empty() {
                chat.policies = legacy_policies(&tools);
            }
            // No turn survives the app, so a reply that was still calling tools was cut off by
            // it closing. Marked as stopped, or it would look finished with no way to go on.
            if let Some(last) = chat.messages.last_mut()
                && last.role == Role::Assistant
                && last.error.is_none()
                && (!last.tool_calls.is_empty() || (last.stats.is_none() && last.content.is_empty()))
            {
                last.stopped = true;
            }
            self.move_out_images(chat);
        }
        chats.sort_by_key(|c| std::cmp::Reverse(c.updated));
        chats
    }

    /// Chats saved before images had their own files kept them inline as data: URLs; those
    /// are written out to files and the chat saved again.
    fn move_out_images(&self, chat: &mut Chat) {
        let mut changed = false;
        for message in &mut chat.messages {
            for image in &mut message.images {
                let Some((ext, bytes)) = decode_data_url(image) else { continue };
                match self.save_image(&chat.id, &bytes, ext, None) {
                    Ok(name) => {
                        *image = name;
                        changed = true;
                    }
                    Err(e) => eprintln!("chat {}: {e:#}", chat.id),
                }
            }
        }
        if changed && let Err(e) = self.save_chat(chat) {
            eprintln!("chat {}: {e:#}", chat.id);
        }
    }

    pub fn save_chat(&self, chat: &Chat) -> Result<()> {
        write_atomic(&self.chat_path(&chat.id), &serde_json::to_vec_pretty(chat)?)
    }

    pub fn delete_chat(&self, id: &str) -> Result<()> {
        for dir in [self.images_dir(id), self.checkpoints_dir(id)] {
            match std::fs::remove_dir_all(dir) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e).context("deleting the chat's files"),
                _ => {}
            }
        }
        std::fs::remove_file(self.chat_path(id)).context("deleting chat")
    }

    /// Writes an image into the chat's folder and returns the file name it got.
    /// `at` is the time of a video's frame, or the length of a whole video, in milliseconds
    /// (`frame_time`, `video_length`).
    pub fn save_image(&self, chat_id: &str, bytes: &[u8], ext: &str, at: Option<u64>) -> Result<String> {
        let dir = self.images_dir(chat_id);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let base = format!("{:x}", now_ms());
        let end = at.map_or(format!(".{ext}"), |at| format!("-t{at}.{ext}"));
        for n in 0.. {
            let name = if n == 0 { format!("{base}{end}") } else { format!("{base}-{n}{end}") };
            let path = dir.join(&name);
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    use std::io::Write;
                    file.write_all(bytes).with_context(|| format!("writing {}", path.display()))?;
                    return Ok(name);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e).with_context(|| format!("creating {}", path.display())),
            }
        }
        unreachable!()
    }

    /// Where a chat's image is, or None for a name that isn't a plain file name.
    pub fn image_path(&self, chat_id: &str, name: &str) -> Option<PathBuf> {
        let plain = !name.is_empty()
            && !name.starts_with('.')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.');
        plain.then(|| self.images_dir(chat_id).join(name))
    }

    /// An image as a data: URL, which is how it goes to the model.
    pub fn image_data_url(&self, chat_id: &str, name: &str) -> Result<String> {
        let path = self.image_path(chat_id, name).context("bad image name")?;
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        Ok(format!("data:{};base64,{}", image_mime(name), base64::engine::general_purpose::STANDARD.encode(bytes)))
    }

    /// Keeps what a project's file held before the model changed it, and returns the name to
    /// ask for it by. The same contents are kept once.
    pub fn save_checkpoint(&self, chat_id: &str, bytes: &[u8]) -> Result<String> {
        let dir = self.checkpoints_dir(chat_id);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let name = format!("{:016x}-{}", crate::seen::hash(bytes), bytes.len());
        let path = dir.join(&name);
        if !path.exists() {
            write_atomic(&path, bytes)?;
        }
        Ok(name)
    }

    pub fn checkpoint(&self, chat_id: &str, name: &str) -> Result<Vec<u8>> {
        anyhow::ensure!(name.chars().all(|c| c.is_ascii_hexdigit() || c == '-'), "bad checkpoint name");
        let path = self.checkpoints_dir(chat_id).join(name);
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
    }

    /// Deletes the chat's checkpoints that no change names any more.
    pub fn prune_checkpoints(&self, chat: &Chat) {
        let Ok(entries) = std::fs::read_dir(self.checkpoints_dir(&chat.id)) else { return };
        let calls = chat.messages.iter().flat_map(|m| &m.tool_calls);
        let used: std::collections::HashSet<&str> = calls.flat_map(|c| &c.changes).filter_map(|c| c.before.as_deref()).collect();
        for entry in entries.flatten() {
            if !entry.file_name().to_str().is_some_and(|n| used.contains(n)) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    /// Deletes the chat's image files that no message names any more.
    pub fn prune_images(&self, chat: &Chat) {
        let dir = self.images_dir(&chat.id);
        let Ok(entries) = std::fs::read_dir(&dir) else { return };
        let read = |m| -> Vec<&String> {
            let m: &Message = m;
            m.tool_calls.iter().flat_map(|c| &c.images).chain(m.mentions.iter().filter_map(|n| n.image.as_ref())).collect()
        };
        let used: std::collections::HashSet<&str> =
            chat.messages.iter().flat_map(|m| m.images.iter().chain(read(m))).map(String::as_str).collect();
        for entry in entries.flatten() {
            if !entry.file_name().to_str().is_some_and(|n| used.contains(n)) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        // Only goes when empty.
        let _ = std::fs::remove_dir(&dir);
    }

    pub fn chat_path(&self, id: &str) -> PathBuf {
        self.dir.join("chats").join(format!("{}.json", safe_id(id)))
    }

    fn images_dir(&self, id: &str) -> PathBuf {
        self.dir.join("chats").join(safe_id(id))
    }

    /// Apart from the images, whose folder is cleared of everything no message shows.
    fn checkpoints_dir(&self, id: &str) -> PathBuf {
        self.dir.join("checkpoints").join(safe_id(id))
    }
}

/// Ids are made here (hex timestamps), but a crafted one from the page must not walk out of
/// the directory.
fn safe_id(id: &str) -> String {
    id.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// The time in milliseconds of an image that is a video's frame, which its file name has.
pub fn frame_time(name: &str) -> Option<u64> {
    stamp(name).filter(|(_, ext)| !crate::video::EXTENSIONS.contains(ext)).map(|(ms, _)| ms)
}

/// The length in milliseconds of one among a chat's images that is a whole video. Its frames follow.
pub fn video_length(name: &str) -> Option<u64> {
    stamp(name).filter(|(_, ext)| crate::video::EXTENSIONS.contains(ext)).map(|(ms, _)| ms)
}

/// What `save_image` put into a name as `at`, and the extension.
fn stamp(name: &str) -> Option<(u64, &str)> {
    let (stem, ext) = name.rsplit_once('.')?;
    Some((stem.rsplit_once('-')?.1.strip_prefix('t')?.parse().ok()?, ext))
}

/// Whether the image `next` goes on the video that the one before it is from: only within one do
/// the times rise.
pub fn same_video(name: &str, next: &str) -> bool {
    frame_time(next).is_some_and(|next| video_length(name).is_some() || frame_time(name).is_some_and(|at| at < next))
}

/// The MIME type for the file name of an image or a video, by its extension.
pub fn image_mime(name: &str) -> &'static str {
    match name.rsplit('.').next().map(str::to_ascii_lowercase).as_deref() {
        Some("mp4" | "m4v") => "video/mp4",
        Some("mov") => "video/quicktime",
        Some("webm") => "video/webm",
        Some("mkv") => "video/x-matroska",
        Some("avi") => "video/x-msvideo",
        Some("wmv") => "video/x-ms-wmv",
        Some("png") => "image/png",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        _ => "image/jpeg",
    }
}

/// The extension and bytes of a base64 `data:image/...` URL.
fn decode_data_url(url: &str) -> Option<(&'static str, Vec<u8>)> {
    let (head, data) = url.strip_prefix("data:")?.split_once(";base64,")?;
    let ext = match head {
        "image/png" => "png",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "jpg",
    };
    Some((ext, base64::engine::general_purpose::STANDARD.decode(data).ok()?))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write as _;
    let tmp = path.with_extension("tmp");
    let write = || {
        let mut file = std::fs::File::create(&tmp)?;
        // Before there is anything in it.
        keep_private(&tmp, 0o600);
        file.write_all(bytes)
    };
    write().with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
}

/// The app's folder in `base`. Up to 0.7.3 it was `haico_agent`: one that is still there is moved,
/// or the user's chats and settings would seem to be gone. Where it can't be moved, it is used as it
/// is, and the next start tries again.
fn data_dir(base: &Path) -> PathBuf {
    let dir = base.join("haico");
    let old = base.join("haico_agent");
    if !dir.exists() && old.is_dir()
        && let Err(e) = std::fs::rename(&old, &dir)
    {
        eprintln!("moving {} to {}: {e}", old.display(), dir.display());
        // Unless another Haico, started at the same moment, has just moved it.
        if !dir.exists() {
            return old;
        }
    }
    dir
}

/// Leaves a file or a folder to the user alone. There are API keys in the config, and Linux lets
/// everybody on the computer read what is created without more ado; `%APPDATA%` is the user's own.
/// Not every file system has permissions, and one without them is no reason not to save.
#[cfg(unix)]
fn keep_private(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    if let Err(e) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)) {
        eprintln!("{}: others may be able to read it: {e}", path.display());
    }
}

#[cfg(not(unix))]
fn keep_private(_: &Path, _: u32) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_saved_with_a_single_change_is_read_as_a_list() {
        let change = r#"{"path":"a.txt","after":1,"diff":"","added":1,"removed":0}"#;
        let read = |field: &str| -> ToolCall {
            serde_json::from_str(&format!(r#"{{"id":"c","name":"write_file","arguments":"{{}}",{field}}}"#)).unwrap()
        };
        assert_eq!(read(&format!(r#""change":{change}"#)).changes[0].path, "a.txt");
        let call = read(&format!(r#""changes":[{change},{change}]"#));
        assert_eq!(call.changes.len(), 2);
        let again: ToolCall = serde_json::from_str(&serde_json::to_string(&call).unwrap()).unwrap();
        assert_eq!(again.changes.len(), 2);
    }

    #[test]
    fn adding_to_files_goes_by_the_policy_for_writing_them_until_it_has_its_own() {
        let mut policies = Policies::new();
        assert_eq!(policy(&policies, "append_to_file"), Policy::Ask);
        policies.insert("write_file".into(), Policy::Deny);
        assert_eq!(policy(&policies, "append_to_file"), Policy::Deny);
        policies.insert("append_to_file".into(), Policy::Allow);
        assert_eq!((policy(&policies, "append_to_file"), policy(&policies, "write_file")), (Policy::Allow, Policy::Deny));
    }

    #[test]
    fn looking_at_pages_goes_by_the_policy_for_reading_files_until_it_has_its_own() {
        let mut policies = Policies::new();
        assert_eq!(policy(&policies, "view_page"), Policy::Allow);
        policies.insert("read_file".into(), Policy::Deny);
        assert_eq!(policy(&policies, "view_page"), Policy::Deny);
        policies.insert("view_page".into(), Policy::Ask);
        assert_eq!(policy(&policies, "view_page"), Policy::Ask);
    }

    #[test]
    fn how_many_sub_agents_run_is_kept_per_server_and_model() {
        let mut config = Config::default();
        config.set_at_once("s", "sparse", Some(4));
        config.set_at_once("s", "dense", Some(0));
        let mut config: Config = toml::from_str(&toml::to_string_pretty(&config).unwrap()).unwrap();
        assert_eq!((config.at_once("s", "sparse"), config.at_once("s", "dense")), (Some(4), Some(1)));
        assert_eq!(config.at_once("other", "sparse"), None);
        config.set_at_once("s", "sparse", None);
        assert_eq!(config.at_once("s", "sparse"), None);
    }

    #[test]
    fn letter_case_tells_folders_apart_except_on_windows() {
        let same = |a: &str, b: &str| same_path(Path::new(a), Path::new(b));
        assert!(same("/home/me/app", "/home/me/app/") && !same("/home/me/app", "/home/me/apps"));
        assert_eq!(same("/home/me/App", "/home/me/app"), cfg!(windows));
    }

    #[cfg(unix)]
    #[test]
    fn what_is_saved_is_the_users_alone() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("haico-store-private-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // One that others could read, from before.
        std::fs::write(dir.join("config.toml"), "").unwrap();
        std::fs::set_permissions(dir.join("config.toml"), std::fs::Permissions::from_mode(0o644)).unwrap();
        Store::at(dir.clone()).save_config(&Config::default()).unwrap();
        assert_eq!(std::fs::metadata(dir.join("config.toml")).unwrap().permissions().mode() & 0o777, 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn the_time_zone_is_the_systems() {
        let said = std::process::Command::new("date").arg("+%z").output().unwrap().stdout;
        let said: i64 = String::from_utf8(said).unwrap().trim().parse().unwrap();
        assert_eq!(local_offset_ms(), (said / 100 * 60 + said % 100) * 60_000);
    }

    #[test]
    fn the_folder_of_earlier_versions_is_moved_once() {
        let base = std::env::temp_dir().join(format!("haico-store-moved-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (old, new) = (base.join("haico_agent"), base.join("haico"));
        std::fs::create_dir_all(old.join("chats")).unwrap();
        std::fs::write(old.join("chats/a.json"), "old").unwrap();
        assert_eq!(data_dir(&base), new);
        assert_eq!(std::fs::read_to_string(new.join("chats/a.json")).unwrap(), "old");
        assert!(!old.exists());

        // One that turns up later, from an earlier version run again, doesn't replace what is there.
        std::fs::create_dir_all(&old).unwrap();
        assert_eq!(data_dir(&base), new);
        assert!(old.exists() && new.join("chats/a.json").exists());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn chats_that_were_projects_get_one_and_a_title_of_their_own() {
        let dir = std::env::temp_dir().join(format!("haico-store-projects-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("chats")).unwrap();
        let store = Store::at(dir);
        let chat = |id: &str, title: &str, at: &str, asked: &str| Chat {
            id: id.into(),
            title: title.into(),
            project: Some(at.into()),
            folder: Some("f1".into()),
            messages: if asked.is_empty() { Vec::new() } else { vec![Message::user(asked.into(), Vec::new())] },
            ..Default::default()
        };
        let mut chats = vec![
            chat("a", "Shop", "C:/code/shop", "fix the cart please, it loses items"),
            chat("b", "site", "C:/code/site", "add a page"),
            chat("c", "Site redesign", if cfg!(windows) { "c:\\Code\\site\\" } else { "C:/code//site/" }, ""),
            Chat { id: "d".into(), title: "plain".into(), ..Default::default() },
        ];
        let projects = store.load_projects(&mut chats);
        // A renamed project keeps its name; two chats of one folder share a project.
        let names: Vec<_> = projects.iter().map(|p| (p.name.as_str(), p.folder.as_deref())).collect();
        assert_eq!(names, [("Shop", Some("f1")), ("site", Some("f1"))]);
        let titles: Vec<_> = chats.iter().map(|c| c.title.as_str()).collect();
        assert_eq!(titles, ["fix the cart please, it loses", "add a page", "Site redesign", "plain"]);
        assert_eq!(chats[2].project, chats[1].project);
        assert!(chats.iter().all(|c| c.folder.is_none()));

        // Done once: a chat the user names like its project keeps that name.
        chats[0].title = "Shop".into();
        assert_eq!(store.load_projects(&mut chats), projects);
        assert_eq!(chats[0].title, "Shop");
    }
}
