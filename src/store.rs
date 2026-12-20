//! Config (`config.toml`), chats (`chats/<id>.json`) and the sidebar's folders
//! (`folders.json`) in the app's data directory. A chat's images are files in `chats/<id>/`,
//! and its messages name them.

use crate::shell::ShellChoice;
use anyhow::{Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Who answers a tool call whose policy is Ask: the user (Manual), or a second look by the
/// chat's own model that sees only the call (Auto; see `audit`).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Manual,
    Auto,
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
        _ => Policy::Ask,
    }
}

pub fn policy(policies: &Policies, tool: &str) -> Policy {
    policies.get(tool).copied().unwrap_or_else(|| default_policy(tool))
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Expert {
    pub name: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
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

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// "system", "light" or "dark".
    pub theme: String,
    /// Largest image file that can be attached, in megabytes.
    pub max_image_mb: u64,
    pub search: Search,
    /// The shell a project's run_command hands its command lines to.
    pub shell: ShellChoice,
    pub last: Last,
    pub servers: Vec<Server>,
    pub experts: Vec<Expert>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            theme: "system".into(),
            max_image_mb: 20,
            search: Search::default(),
            shell: ShellChoice::default(),
            last: Last::default(),
            servers: vec![Server {
                name: "LM Studio".into(),
                url: "http://localhost:1234".into(),
                token: String::new(),
                kind: ServerKind::Lmstudio,
            }],
            experts: vec![Expert {
                name: "Assistant".into(),
                system_prompt: "You are a helpful assistant. Answer concisely and use Markdown where it helps.".into(),
                temperature: None,
                top_p: None,
                max_tokens: None,
            }],
        }
    }
}

impl Config {
    pub fn server(&self, name: &str) -> Option<&Server> {
        self.servers.iter().find(|s| s.name == name).or(self.servers.first())
    }
    pub fn expert(&self, name: &str) -> Option<&Expert> {
        self.experts.iter().find(|e| e.name == name).or(self.experts.first())
    }
}

/// Where the window was when it was last closed: its spot when not maximized, and whether it
/// was maximized. Kept in its own `window.toml` because the view writes it, while
/// `config.toml` belongs to the controller.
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON text, as the model wrote it.
    pub arguments: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub error: bool,
    /// The context-usage line the model saw after the result. Kept apart from the result so
    /// the page doesn't show it, and sent again with the history so the server's prompt cache
    /// still matches on the next turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// How a call that had to be cleared was answered, and by whom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<Verdict>,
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
}

impl Message {
    pub fn user(content: String, images: Vec<String>) -> Self {
        Message {
            role: Role::User,
            content,
            reasoning: String::new(),
            images,
            stats: None,
            error: None,
            stopped: false,
            tool_calls: Vec::new(),
        }
    }
    pub fn assistant() -> Self {
        Message { role: Role::Assistant, ..Message::user(String::new(), Vec::new()) }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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
    /// The folder of a project, where its file tools work; None for a plain chat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<PathBuf>,
    /// The id of the sidebar folder the chat is filed in (`Folder`); None when unfiled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    pub messages: Vec<Message>,
    /// Tokens the last exchange occupied, for the context meter.
    #[serde(default)]
    pub context_tokens: Option<u64>,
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

#[derive(Clone)]
pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn open() -> Result<Store> {
        let base = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .context("no APPDATA or HOME to keep data in")?;
        let dir = base.join("haico_agent");
        std::fs::create_dir_all(dir.join("chats")).with_context(|| format!("creating {}", dir.display()))?;
        Ok(Store { dir })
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
                match self.save_image(&chat.id, &bytes, ext) {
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
        match std::fs::remove_dir_all(self.images_dir(id)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e).context("deleting the chat's images"),
            _ => {}
        }
        std::fs::remove_file(self.chat_path(id)).context("deleting chat")
    }

    /// Writes an image into the chat's folder and returns the file name it got.
    pub fn save_image(&self, chat_id: &str, bytes: &[u8], ext: &str) -> Result<String> {
        let dir = self.images_dir(chat_id);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let base = format!("{:x}", now_ms());
        for n in 0.. {
            let name = if n == 0 { format!("{base}.{ext}") } else { format!("{base}-{n}.{ext}") };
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

    /// Deletes the chat's image files that no message names any more.
    pub fn prune_images(&self, chat: &Chat) {
        let dir = self.images_dir(&chat.id);
        let Ok(entries) = std::fs::read_dir(&dir) else { return };
        let used: std::collections::HashSet<&str> =
            chat.messages.iter().flat_map(|m| m.images.iter().map(String::as_str)).collect();
        for entry in entries.flatten() {
            if !entry.file_name().to_str().is_some_and(|n| used.contains(n)) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        // Only goes when empty.
        let _ = std::fs::remove_dir(&dir);
    }

    fn chat_path(&self, id: &str) -> PathBuf {
        self.dir.join("chats").join(format!("{}.json", safe_id(id)))
    }

    fn images_dir(&self, id: &str) -> PathBuf {
        self.dir.join("chats").join(safe_id(id))
    }
}

/// Ids are made here (hex timestamps), but a crafted one from the page must not walk out of
/// the directory.
fn safe_id(id: &str) -> String {
    id.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// The MIME type for an image file name, by its extension.
pub fn image_mime(name: &str) -> &'static str {
    match name.rsplit('.').next().map(str::to_ascii_lowercase).as_deref() {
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
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
}
