//! Config (`config.toml`) and chats (`chats/<id>.json`) in the app's data directory.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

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
    pub web: bool,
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
    /// Most model requests one reply may make while it uses tools; the last one is offered no
    /// tools, so it has to answer.
    pub max_tool_rounds: u32,
    pub search: Search,
    pub last: Last,
    pub servers: Vec<Server>,
    pub experts: Vec<Expert>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            theme: "system".into(),
            max_image_mb: 20,
            max_tool_rounds: 10,
            search: Search::default(),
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
    /// Images as data: URLs, which is what goes on the wire too.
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
    /// Some(true/false) when the user chose; None leaves it to the model.
    #[serde(default)]
    pub thinking: Option<bool>,
    /// Whether the web tools are offered.
    #[serde(default)]
    pub web: bool,
    pub messages: Vec<Message>,
    /// Tokens the last exchange occupied, for the context meter.
    #[serde(default)]
    pub context_tokens: Option<u64>,
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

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
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                eprintln!("{}: {e}; using defaults", path.display());
                Config::default()
            }),
            Err(_) => Config::default(),
        }
    }

    pub fn save_config(&self, config: &Config) -> Result<()> {
        write_atomic(&self.dir.join("config.toml"), toml::to_string_pretty(config)?.as_bytes())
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
        chats.sort_by_key(|c| std::cmp::Reverse(c.updated));
        chats
    }

    pub fn save_chat(&self, chat: &Chat) -> Result<()> {
        write_atomic(&self.chat_path(&chat.id), &serde_json::to_vec_pretty(chat)?)
    }

    pub fn delete_chat(&self, id: &str) -> Result<()> {
        std::fs::remove_file(self.chat_path(id)).context("deleting chat")
    }

    fn chat_path(&self, id: &str) -> PathBuf {
        // Ids are made here (hex timestamps), but a crafted one from the page must not
        // walk out of the directory.
        let safe: String = id.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        self.dir.join("chats").join(format!("{safe}.json"))
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
}
