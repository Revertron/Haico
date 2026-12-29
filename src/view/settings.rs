//! The settings dialog. It edits a copy of the config; nothing reaches the controller until
//! Save.

use super::composer::EFFORTS;
use super::{HaicoView, Mdi, Palette, format_tokens, icon, palette};
use crate::controller::{ChatOptions, UiCmd};
use crate::hooks::Shown;
use crate::mcp::{self, DEFAULT_MAX_KB, DEFAULT_START_SECS, McpKind, McpServer};
use crate::shell::ShellChoice;
use crate::skills;
use crate::store::{
    AuditApi, Auditor, Config, DEFAULT_ALLOW_FROM, DEFAULT_COMPACT_AT, DEFAULT_HEARS_CHARS, DEFAULT_COMPRESS_OVER, DEFAULT_LOOP_LIMIT, DEFAULT_PAGE_SHOTS, DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_FRAMES,
    DEFAULT_VIDEO_MB, Expert, Server, ServerKind,
};
use crate::turn::estimate_tokens;
use gpui_kit::component::{
    Sizable as _, WindowExt as _, h_flex,
    button::{Button, ButtonVariants as _},
    input::{Input, InputEvent, InputState, Textarea, TextareaState},
    scroll::{Scrollbar, ScrollbarMode},
    slider::{Slider, SliderEvent, SliderState},
    switch::Switch,
};
use gpui_kit::{prelude::FluentBuilder as _, *};
use std::collections::BTreeMap;

/// The shell every machine has (`Shell::platform_default`).
const BASIC_SHELL: &str = if cfg!(windows) { "cmd" } else { "sh" };
/// Where `Store::open` keeps everything.
const DATA_DIR: &str = if cfg!(windows) { r"%APPDATA%\haico_agent" } else { "~/.config/haico_agent" };

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Servers,
    Experts,
    Web,
    Media,
    Mcp,
    Skills,
    Hooks,
    Projects,
    Audit,
    General,
}

const TABS: [(Tab, &str, Mdi); 10] = [
    (Tab::Servers, "Servers", Mdi::Server),
    (Tab::Experts, "Experts", Mdi::AccountCog),
    (Tab::Web, "Web", Mdi::Web),
    (Tab::Media, "Media", Mdi::Image),
    (Tab::Mcp, "MCP", Mdi::Plug),
    (Tab::Skills, "Skills", Mdi::School),
    (Tab::Hooks, "Hooks", Mdi::Hook),
    (Tab::Projects, "Projects", Mdi::CodeBlockBraces),
    (Tab::Audit, "Audit", Mdi::ShieldCheck),
    (Tab::General, "General", Mdi::Cog),
];

/// The largest image to attach when the field is left empty or unreadable, in MB.
const DEFAULT_IMAGE_MB: u64 = 20;

/// A number of the expert's that goes out with its requests; left empty, it is the server's to
/// choose.
struct Knob {
    label: &'static str,
    hint: &'static str,
    get: fn(&Expert) -> Option<String>,
    set: fn(&mut Expert, &str),
}

/// In rows of `KNOBS_IN_ROW`.
const SAMPLING: [Knob; 9] = [
    Knob {
        label: "Temperature",
        hint: "0 to 2",
        get: |x| x.temperature.map(|n| n.to_string()),
        set: |x, v| x.temperature = decimal(v),
    },
    Knob {
        label: "Top P",
        hint: "0 to 1, 1 is off",
        get: |x| x.top_p.map(|n| n.to_string()),
        set: |x, v| x.top_p = decimal(v),
    },
    Knob {
        label: "Top K",
        hint: "Tokens, 0 is off",
        get: |x| x.top_k.map(|n| n.to_string()),
        set: |x, v| x.top_k = v.trim().parse().ok(),
    },
    Knob {
        label: "Min P",
        hint: "0 to 1, 0 is off",
        get: |x| x.min_p.map(|n| n.to_string()),
        set: |x, v| x.min_p = decimal(v),
    },
    Knob {
        label: "Repeat penalty",
        hint: "1 is off",
        get: |x| x.repeat_penalty.map(|n| n.to_string()),
        set: |x, v| x.repeat_penalty = decimal(v),
    },
    Knob {
        label: "Presence penalty",
        hint: "-2 to 2, 0 is off",
        get: |x| x.presence_penalty.map(|n| n.to_string()),
        set: |x, v| x.presence_penalty = decimal(v),
    },
    Knob {
        label: "Frequency penalty",
        hint: "-2 to 2, 0 is off",
        get: |x| x.frequency_penalty.map(|n| n.to_string()),
        set: |x, v| x.frequency_penalty = decimal(v),
    },
    Knob {
        label: "Seed",
        hint: "Any whole number",
        get: |x| x.seed.map(|n| n.to_string()),
        set: |x, v| x.seed = v.trim().parse().ok(),
    },
    Knob {
        label: "Max tokens",
        hint: "Thinking included",
        get: |x| x.max_tokens.map(|n| n.to_string()),
        set: |x, v| x.max_tokens = v.trim().parse().ok(),
    },
];
const KNOBS_IN_ROW: usize = 3;

/// Reads a number written with a point or a comma. "nan" and "inf" parse as numbers in Rust,
/// but JSON has no such values.
fn decimal(text: &str) -> Option<f64> {
    text.trim().replace(',', ".").parse().ok().filter(|n: &f64| n.is_finite())
}

enum Probe {
    Idle,
    Testing,
    Done(Result<String, String>),
}

/// The lines of a field that holds a name and a value on each, or the first line that doesn't.
fn pairs(text: &str, between: char) -> Result<BTreeMap<String, String>, String> {
    let lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    lines
        .map(|line| match line.split_once(between) {
            Some((name, value)) if !name.trim().is_empty() => Ok((name.trim().to_string(), value.trim().to_string())),
            _ => Err(line.to_string()),
        })
        .collect()
}

fn pair_lines(pairs: &BTreeMap<String, String>, between: &str) -> String {
    pairs.iter().map(|(name, value)| format!("{name}{between}{value}")).collect::<Vec<_>>().join("\n")
}

/// The text fields of the dialog. They are made once; picking another server or expert loads
/// its values into them.
struct Fields {
    server_name: Entity<InputState>,
    server_url: Entity<InputState>,
    server_token: Entity<InputState>,
    expert_name: Entity<InputState>,
    expert_prompt: Entity<TextareaState>,
    /// One for each of `SAMPLING`.
    sampling: Vec<Entity<InputState>>,
    searxng_url: Entity<InputState>,
    tinyfish_key: Entity<InputState>,
    mcp_name: Entity<InputState>,
    mcp_command: Entity<InputState>,
    mcp_args: Entity<TextareaState>,
    mcp_env: Entity<TextareaState>,
    mcp_dir: Entity<InputState>,
    mcp_url: Entity<InputState>,
    mcp_headers: Entity<TextareaState>,
    mcp_start: Entity<InputState>,
    mcp_call: Entity<InputState>,
    mcp_max: Entity<InputState>,
    image_mb: Entity<InputState>,
    video_fps: Entity<InputState>,
    video_frames: Entity<InputState>,
    page_shots: Entity<InputState>,
    video_mb: Entity<InputState>,
    loop_limit: Entity<InputState>,
    compact_at: Entity<InputState>,
    compress_over: Entity<InputState>,
    background_opacity: Entity<SliderState>,
    audit_url: Entity<InputState>,
    audit_token: Entity<InputState>,
    audit_model: Entity<InputState>,
    audit_from: Entity<InputState>,
    audit_chars: Entity<InputState>,
}

pub struct Settings {
    draft: Config,
    tab: Tab,
    server: usize,
    expert: usize,
    mcp: usize,
    probe: Probe,
    expert_scroll: ScrollHandle,
    mcp_scroll: ScrollHandle,
    skills_scroll: ScrollHandle,
    hooks_scroll: ScrollHandle,
    audit_scroll: ScrollHandle,
    fields: Fields,
    app: WeakEntity<HaicoView>,
    _subscriptions: Vec<Subscription>,
}

impl Settings {
    pub fn new(
        config: Config,
        opts: &ChatOptions,
        tab: Tab,
        app: WeakEntity<HaicoView>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let input = |placeholder: &str, window: &mut Window, cx: &mut Context<Self>| {
            let placeholder = placeholder.to_string();
            cx.new(|cx| InputState::new(window, cx).placeholder(placeholder))
        };
        let lines = |placeholder: &str, window: &mut Window, cx: &mut Context<Self>| {
            let placeholder = placeholder.to_string();
            cx.new(|cx| TextareaState::new(window, cx).placeholder(placeholder).auto_grow(2, 6))
        };
        let fields = Fields {
            server_name: input("", window, cx),
            server_url: input("http://localhost:1234", window, cx),
            server_token: cx.new(|cx| InputState::new(window, cx).placeholder("None").masked(true)),
            expert_name: input("", window, cx),
            expert_prompt: cx.new(|cx| {
                TextareaState::new(window, cx).placeholder("You are a helpful assistant.").auto_grow(6, 10)
            }),
            sampling: SAMPLING.iter().map(|_| input("Server default", window, cx)).collect(),
            searxng_url: input("https://searx.example.org", window, cx),
            tinyfish_key: cx.new(|cx| InputState::new(window, cx).masked(true)),
            mcp_name: input("", window, cx),
            mcp_command: input("npx", window, cx),
            mcp_args: lines("-y\n@modelcontextprotocol/server-everything", window, cx),
            mcp_env: lines("API_KEY=…", window, cx),
            mcp_dir: input("Your home folder", window, cx),
            mcp_url: input("https://example.org/mcp", window, cx),
            mcp_headers: lines("Authorization: Bearer …", window, cx),
            mcp_start: input(&DEFAULT_START_SECS.to_string(), window, cx),
            mcp_call: input("0", window, cx),
            mcp_max: input(&DEFAULT_MAX_KB.to_string(), window, cx),
            image_mb: input(&DEFAULT_IMAGE_MB.to_string(), window, cx),
            video_fps: input(&DEFAULT_VIDEO_FPS.to_string(), window, cx),
            video_frames: input(&DEFAULT_VIDEO_FRAMES.to_string(), window, cx),
            page_shots: input(&DEFAULT_PAGE_SHOTS.to_string(), window, cx),
            video_mb: input(&DEFAULT_VIDEO_MB.to_string(), window, cx),
            loop_limit: input(&DEFAULT_LOOP_LIMIT.to_string(), window, cx),
            compact_at: input(&DEFAULT_COMPACT_AT.to_string(), window, cx),
            compress_over: input(&DEFAULT_COMPRESS_OVER.to_string(), window, cx),
            background_opacity: cx.new(|_| {
                let percent = f32::from(config.background_opacity);
                SliderState::new().min(1.).max(100.).step(1.).default_value(percent)
            }),
            audit_url: input("https://openrouter.ai/api", window, cx),
            audit_token: cx.new(|cx| InputState::new(window, cx).placeholder("None").masked(true)),
            audit_model: input("The server's own", window, cx),
            audit_from: input(&DEFAULT_ALLOW_FROM.to_string(), window, cx),
            audit_chars: input(&DEFAULT_HEARS_CHARS.to_string(), window, cx),
        };

        // Each field writes into the draft as it is typed in.
        let mut subscriptions = Vec::new();
        let mut watch = |state: &Entity<InputState>, write: fn(&mut Settings, String)| {
            subscriptions.push(cx.subscribe(state, move |this: &mut Settings, state, event: &InputEvent, cx| {
                if let InputEvent::Change = event {
                    let value = state.read(cx).value().to_string();
                    write(this, value);
                    cx.notify();
                }
            }));
        };
        watch(&fields.server_name, |s, v| s.with_server(|x| x.name = v));
        watch(&fields.server_url, |s, v| s.with_server(|x| x.url = v));
        watch(&fields.server_token, |s, v| s.with_server(|x| x.token = v));
        watch(&fields.expert_name, |s, v| s.with_expert(|x| x.name = v));
        watch(&fields.searxng_url, |s, v| s.draft.search.searxng_url = v);
        watch(&fields.tinyfish_key, |s, v| s.draft.search.tinyfish_key = v);
        watch(&fields.mcp_name, |s, v| s.with_mcp(|x| x.name = v));
        watch(&fields.mcp_command, |s, v| s.with_mcp(|x| x.command = v));
        watch(&fields.mcp_dir, |s, v| s.with_mcp(|x| x.dir = v));
        watch(&fields.mcp_url, |s, v| s.with_mcp(|x| x.url = v));
        watch(&fields.mcp_start, |s, v| s.with_mcp(|x| x.start_secs = v.trim().parse().unwrap_or(DEFAULT_START_SECS)));
        watch(&fields.mcp_call, |s, v| s.with_mcp(|x| x.call_secs = v.trim().parse().unwrap_or(0)));
        watch(&fields.mcp_max, |s, v| s.with_mcp(|x| x.max_kb = v.trim().parse().unwrap_or(DEFAULT_MAX_KB)));
        watch(&fields.image_mb, |s, v| s.draft.max_image_mb = v.trim().parse().unwrap_or(DEFAULT_IMAGE_MB));
        watch(&fields.video_mb, |s, v| s.draft.max_video_mb = v.trim().parse().unwrap_or(DEFAULT_VIDEO_MB));
        watch(&fields.video_fps, |s, v| {
            let given = v.trim().replace(',', ".").parse().ok().filter(|n: &f64| n.is_finite() && *n > 0.);
            s.draft.video_fps = given.unwrap_or(DEFAULT_VIDEO_FPS);
        });
        watch(&fields.video_frames, |s, v| {
            s.draft.video_frames = v.trim().parse().ok().filter(|n| *n > 0).unwrap_or(DEFAULT_VIDEO_FRAMES)
        });
        watch(&fields.page_shots, |s, v| {
            s.draft.page_shots = v.trim().parse().ok().filter(|n| *n > 0).unwrap_or(DEFAULT_PAGE_SHOTS)
        });
        watch(&fields.loop_limit, |s, v| s.draft.loop_limit = v.trim().parse().unwrap_or(DEFAULT_LOOP_LIMIT));
        watch(&fields.compact_at, |s, v| {
            s.draft.compact_at = v.trim().trim_end_matches('%').parse().map_or(DEFAULT_COMPACT_AT, |n: u64| n.min(100))
        });
        watch(&fields.compress_over, |s, v| s.draft.compress_over = v.trim().parse().unwrap_or(DEFAULT_COMPRESS_OVER));
        watch(&fields.audit_url, |s, v| {
            // A pasted address says itself what it takes.
            let address = v.trim().trim_end_matches('/');
            if address.ends_with("/systemone") {
                s.draft.audit.api = AuditApi::Decision;
            } else if address.ends_with("/chat/completions") {
                s.draft.audit.api = AuditApi::Chat;
            }
            s.draft.audit.url = v;
        });
        watch(&fields.audit_token, |s, v| s.draft.audit.token = v);
        watch(&fields.audit_model, |s, v| s.draft.audit.model = v);
        watch(&fields.audit_chars, |s, v| s.draft.audit.hears_chars = v.trim().parse().unwrap_or(DEFAULT_HEARS_CHARS));
        watch(&fields.audit_from, |s, v| {
            let given = v.trim().trim_end_matches('%').parse();
            s.draft.audit.allow_from = given.map_or(DEFAULT_ALLOW_FROM, |n: u64| n.clamp(1, 100))
        });
        for (knob, state) in SAMPLING.iter().zip(&fields.sampling) {
            subscriptions.push(cx.subscribe(state, |this: &mut Settings, state, event: &InputEvent, cx| {
                if let InputEvent::Change = event {
                    let value = state.read(cx).value().to_string();
                    this.with_expert(|x| (knob.set)(x, &value));
                    cx.notify();
                }
            }));
        }
        subscriptions.push(cx.subscribe(&fields.background_opacity, |this: &mut Settings, _, event: &SliderEvent, cx| {
            if let SliderEvent::Change(percent) = event {
                this.draft.background_opacity = percent.end().round() as u8;
                cx.notify();
            }
        }));
        let mut watch_lines = |state: &Entity<TextareaState>, write: fn(&mut Settings, String)| {
            subscriptions.push(cx.subscribe(state, move |this: &mut Settings, state, event: &InputEvent, cx| {
                if let InputEvent::Change = event {
                    let value = state.read(cx).value().to_string();
                    write(this, value);
                    cx.notify();
                }
            }));
        };
        watch_lines(&fields.expert_prompt, |s, v| s.with_expert(|x| x.system_prompt = v));
        watch_lines(&fields.mcp_args, |s, v| {
            let args = v.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect();
            s.with_mcp(|x| x.args = args)
        });
        // What can't be read stays in the field, which says so (`bad_line`).
        watch_lines(&fields.mcp_env, |s, v| {
            if let Ok(env) = pairs(&v, '=') {
                s.with_mcp(|x| x.env = env)
            }
        });
        watch_lines(&fields.mcp_headers, |s, v| {
            if let Ok(headers) = pairs(&v, ':') {
                s.with_mcp(|x| x.headers = headers)
            }
        });

        let server = config.servers.iter().position(|s| s.name == opts.server).unwrap_or(0);
        let expert = config.experts.iter().position(|x| x.name == opts.expert).unwrap_or(0);
        let mut settings = Settings {
            draft: config,
            tab,
            server,
            expert,
            mcp: 0,
            probe: Probe::Idle,
            expert_scroll: ScrollHandle::new(),
            mcp_scroll: ScrollHandle::new(),
            skills_scroll: ScrollHandle::new(),
            hooks_scroll: ScrollHandle::new(),
            audit_scroll: ScrollHandle::new(),
            fields,
            app,
            _subscriptions: subscriptions,
        };
        settings.load_fields(window, cx);
        settings
    }

    /// The config as it would be saved now.
    pub fn draft(&self) -> &Config {
        &self.draft
    }

    fn with_server(&mut self, edit: impl FnOnce(&mut Server)) {
        if let Some(server) = self.draft.servers.get_mut(self.server) {
            edit(server);
        }
    }

    fn with_expert(&mut self, edit: impl FnOnce(&mut Expert)) {
        if let Some(expert) = self.draft.experts.get_mut(self.expert) {
            edit(expert);
        }
    }

    fn with_mcp(&mut self, edit: impl FnOnce(&mut McpServer)) {
        if let Some(server) = self.draft.mcp_servers.get_mut(self.mcp) {
            edit(server);
        }
    }

    /// The first line of the shown MCP server's environment or headers that can't be read.
    fn bad_line(&self, cx: &App) -> Option<String> {
        let server = self.draft.mcp_servers.get(self.mcp)?;
        let read = |state: &Entity<TextareaState>, between| pairs(&state.read(cx).value(), between).err();
        match server.kind {
            McpKind::Command => read(&self.fields.mcp_env, '='),
            McpKind::Http => read(&self.fields.mcp_headers, ':'),
        }
    }

    /// Adds the servers whose JSON is on the clipboard.
    fn paste_mcp(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let text = cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default();
        if text.trim().is_empty() {
            return window.push_notification("Copy the server's JSON first, from its instructions", cx);
        }
        let servers = match mcp::from_json(&text) {
            Ok(servers) => servers,
            Err(why) => return window.push_notification(why, cx),
        };
        self.mcp = self.draft.mcp_servers.len();
        for mut server in servers {
            let (name, taken) = (server.name.clone(), |key: String| self.draft.mcp_servers.iter().any(|s| s.key() == key));
            let mut n = 2;
            while taken(server.key()) {
                server.name = format!("{name}-{n}");
                n += 1;
            }
            self.draft.mcp_servers.push(server);
        }
        self.probe = Probe::Idle;
        self.load_fields(window, cx);
        cx.notify();
    }

    /// Puts the selected server's and expert's values, and the rest, into the fields.
    fn load_fields(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let f = &self.fields;
        let server = self.draft.servers.get(self.server).cloned();
        let expert = self.draft.experts.get(self.expert).cloned();
        let set = |state: &Entity<InputState>, value: String, window: &mut Window, cx: &mut Context<Self>| {
            state.update(cx, |s, cx| s.set_value(value, window, cx));
        };
        set(&f.server_name, server.as_ref().map(|s| s.name.clone()).unwrap_or_default(), window, cx);
        set(&f.server_url, server.as_ref().map(|s| s.url.clone()).unwrap_or_default(), window, cx);
        set(&f.server_token, server.as_ref().map(|s| s.token.clone()).unwrap_or_default(), window, cx);
        set(&f.expert_name, expert.as_ref().map(|x| x.name.clone()).unwrap_or_default(), window, cx);
        let prompt = expert.as_ref().map(|x| x.system_prompt.clone()).unwrap_or_default();
        f.expert_prompt.update(cx, |s, cx| s.set_value(prompt, window, cx));
        for (knob, state) in SAMPLING.iter().zip(&f.sampling) {
            set(state, expert.as_ref().and_then(knob.get).unwrap_or_default(), window, cx);
        }
        set(&f.searxng_url, self.draft.search.searxng_url.clone(), window, cx);
        set(&f.tinyfish_key, self.draft.search.tinyfish_key.clone(), window, cx);
        let mcp = self.draft.mcp_servers.get(self.mcp).cloned().unwrap_or_default();
        set(&f.mcp_name, mcp.name, window, cx);
        set(&f.mcp_command, mcp.command, window, cx);
        set(&f.mcp_dir, mcp.dir, window, cx);
        set(&f.mcp_url, mcp.url, window, cx);
        set(&f.mcp_start, mcp.start_secs.to_string(), window, cx);
        set(&f.mcp_call, mcp.call_secs.to_string(), window, cx);
        set(&f.mcp_max, mcp.max_kb.to_string(), window, cx);
        f.mcp_args.update(cx, |s, cx| s.set_value(mcp.args.join("\n"), window, cx));
        f.mcp_env.update(cx, |s, cx| s.set_value(pair_lines(&mcp.env, "="), window, cx));
        f.mcp_headers.update(cx, |s, cx| s.set_value(pair_lines(&mcp.headers, ": "), window, cx));
        set(&f.image_mb, self.draft.max_image_mb.to_string(), window, cx);
        set(&f.video_fps, self.draft.video_fps.to_string(), window, cx);
        set(&f.video_frames, self.draft.video_frames.to_string(), window, cx);
        set(&f.page_shots, self.draft.page_shots.to_string(), window, cx);
        set(&f.video_mb, self.draft.max_video_mb.to_string(), window, cx);
        set(&f.loop_limit, self.draft.loop_limit.to_string(), window, cx);
        set(&f.compact_at, self.draft.compact_at.to_string(), window, cx);
        set(&f.compress_over, self.draft.compress_over.to_string(), window, cx);
        set(&f.audit_url, self.draft.audit.url.clone(), window, cx);
        set(&f.audit_token, self.draft.audit.token.clone(), window, cx);
        set(&f.audit_model, self.draft.audit.model.clone(), window, cx);
        set(&f.audit_from, self.draft.audit.allow_from.to_string(), window, cx);
        set(&f.audit_chars, self.draft.audit.hears_chars.to_string(), window, cx);
    }

    /// Whether a sampling field holds text that isn't the number it takes.
    fn unreadable(&self, knob: &Knob, state: &Entity<InputState>, cx: &App) -> bool {
        !state.read(cx).value().trim().is_empty()
            && self.draft.experts.get(self.expert).is_some_and(|x| (knob.get)(x).is_none())
    }

    pub fn probe_result(&mut self, result: Result<String, String>, cx: &mut Context<Self>) {
        self.probe = Probe::Done(result);
        // It comes in at the end of the form, and can take several lines.
        self.mcp_scroll.scroll_to_bottom();
        self.audit_scroll.scroll_to_bottom();
        cx.notify();
    }

    /// Checks the draft and hands it to the controller; false when it can't be saved yet.
    fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let names_ok = |names: Vec<&str>| {
            names.iter().enumerate().all(|(i, n)| !n.trim().is_empty() && !names[..i].iter().any(|m| m.trim() == n.trim()))
        };
        if !names_ok(self.draft.servers.iter().map(|s| s.name.as_str()).collect())
            || !names_ok(self.draft.experts.iter().map(|x| x.name.as_str()).collect())
        {
            window.push_notification("Names must be filled in and unique", cx);
            return false;
        }
        if let Some((knob, _)) = SAMPLING.iter().zip(&self.fields.sampling).find(|(k, s)| self.unreadable(k, s, cx)) {
            window.push_notification(format!("{} has a value it can't take: correct it or clear it", knob.label), cx);
            self.tab = Tab::Experts;
            cx.notify();
            return false;
        }
        // The model and the chats know an MCP server by its key, which can be the same for two names.
        let keys: Vec<String> = self.draft.mcp_servers.iter().map(McpServer::key).collect();
        let keyless = self.draft.mcp_servers.iter().any(|s| mcp::slug(&s.name).is_empty());
        if keyless || !names_ok(keys.iter().map(String::as_str).collect()) {
            let text = "Each MCP server needs a name of its own, told apart by its letters a to z, digits and hyphens";
            window.push_notification(text, cx);
            self.tab = Tab::Mcp;
            cx.notify();
            return false;
        }
        if let Some(line) = self.bad_line(cx) {
            window.push_notification(format!("This line has no name and value: {line}"), cx);
            self.tab = Tab::Mcp;
            cx.notify();
            return false;
        }
        if self.draft.audit.by == Auditor::Other && self.draft.audit.url.trim().is_empty() {
            window.push_notification("The reviewer's own connection needs a URL", cx);
            self.tab = Tab::Audit;
            cx.notify();
            return false;
        }
        self.draft.audit.url = self.draft.audit.url.trim().to_string();
        self.draft.audit.model = self.draft.audit.model.trim().to_string();
        for s in &mut self.draft.mcp_servers {
            s.name = s.name.trim().to_string();
        }
        for s in &mut self.draft.servers {
            s.name = s.name.trim().to_string();
            s.url = s.url.trim().to_string();
        }
        for x in &mut self.draft.experts {
            x.name = x.name.trim().to_string();
        }
        let config = self.draft.clone();
        _ = self.app.update(cx, |this, _| this.save_settings(config));
        true
    }
}

pub fn open(settings: Entity<Settings>, window: &mut Window, cx: &mut App) {
    window.open_dialog(cx, move |dialog, _, _| {
        let save = settings.clone();
        dialog
            .title("Settings")
            .w(px(760.))
            .p(px(12.))
            .child(settings.clone())
            .footer(
                h_flex()
                    .justify_end()
                    .gap_2()
                    .child(Button::new("settings-cancel").label("Cancel").on_click(|_, window, cx| window.close_dialog(cx)))
                    .child(Button::new("settings-save").primary().label("Save").on_click(move |_, window, cx| {
                        if save.update(cx, |s, cx| s.save(window, cx)) {
                            window.close_dialog(cx);
                        }
                    })),
            )
    });
}

impl Render for Settings {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = palette(cx);
        let tabs = div()
            .w(px(136.))
            .flex_none()
            .flex()
            .flex_col()
            .py(px(8.))
            .pr(px(8.))
            .border_r_1()
            .border_color(p.border)
            .children(TABS.iter().map(|&(tab, label, look)| {
                nav(format!("tab-{label}"), Some((look, p.text_2)), label.to_string(), self.tab == tab, &p).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.tab = tab;
                        // The tabs that test something share the line that says how it went.
                        this.probe = Probe::Idle;
                        cx.notify();
                    },
                ))
            }));
        let pane = match self.tab {
            Tab::Servers => self.servers(&p, cx).into_any_element(),
            Tab::Experts => self.experts(&p, cx).into_any_element(),
            Tab::Web => self.web(&p, cx).into_any_element(),
            Tab::Mcp => self.mcp(&p, cx).into_any_element(),
            Tab::Skills => self.skills(&p, cx).into_any_element(),
            Tab::Hooks => self.hooks(&p, cx).into_any_element(),
            Tab::Projects => self.projects(&p, cx).into_any_element(),
            Tab::Audit => self.audit(&p, cx).into_any_element(),
            Tab::Media => self.media(&p).into_any_element(),
            Tab::General => self.general(&p, cx).into_any_element(),
        };
        div()
            .flex()
            .h(px(470.))
            .border_t_1()
            .border_color(p.border)
            .child(tabs)
            .child(div().flex_1().min_w_0().flex().overflow_hidden().child(pane))
    }
}

impl Settings {
    fn servers(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let names: Vec<String> = self.draft.servers.iter().map(|s| s.name.clone()).collect();
        let list = list_col(&names, self.server, "Add server", p, cx, |this, i| this.server = i, |this| {
            this.draft.servers.push(Server {
                name: "New server".into(),
                url: "http://localhost:1234".into(),
                token: String::new(),
                kind: ServerKind::Openai,
            });
            this.server = this.draft.servers.len() - 1;
        });
        let Some(server) = self.draft.servers.get(self.server) else {
            return div()
                .flex()
                .flex_1()
                .child(list)
                .child(form().child(note("No servers. Add one to start chatting.", p)));
        };
        let lmstudio = matches!(server.kind, ServerKind::Lmstudio);
        let hint = if lmstudio {
            "Uses LM Studio's own API for model details: loaded state, vision, reasoning, context size."
        } else {
            "Works with llama.cpp, Ollama, vLLM, OpenRouter, OpenAI and others."
        };
        let probe = self.probe_line(p);
        let f = &self.fields;
        div().flex().flex_1().min_w_0().child(list).child(
            form()
                .child(field("Name", Input::new(&f.server_name), None, p))
                .child(field(
                    "Type",
                    segmented(
                        "kind",
                        &[("lmstudio", "LM Studio"), ("openai", "OpenAI-compatible")],
                        if lmstudio { "lmstudio" } else { "openai" },
                        p,
                        cx,
                        |this, v| this.with_server(|s| s.kind = if v == "lmstudio" { ServerKind::Lmstudio } else { ServerKind::Openai }),
                    ),
                    Some(hint),
                    p,
                ))
                .child(field("Base URL", Input::new(&f.server_url), Some("Without /v1; it is added for you."), p))
                .child(field("API token", Input::new(&f.server_token).mask_toggle(), None, p))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.))
                        .child(Button::new("test").small().label("Test connection").on_click(cx.listener(|this, _, _, cx| {
                            if let Some(server) = this.draft.servers.get(this.server).cloned() {
                                this.probe = Probe::Testing;
                                _ = this.app.update(cx, |app, _| app.probe(server));
                                cx.notify();
                            }
                        })))
                        .children(probe)
                        .child(div().flex_1())
                        .child(Button::new("remove-server").small().label("Remove server").on_click(cx.listener(
                            |this, _, window, cx| {
                                if this.server < this.draft.servers.len() {
                                    this.draft.servers.remove(this.server);
                                    this.server = this.server.saturating_sub(1);
                                    this.probe = Probe::Idle;
                                    this.load_fields(window, cx);
                                    cx.notify();
                                }
                            },
                        ))),
                ),
        )
    }

    fn experts(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let names: Vec<String> = self.draft.experts.iter().map(|x| x.name.clone()).collect();
        let list = list_col(&names, self.expert, "Add expert", p, cx, |this, i| this.expert = i, |this| {
            this.draft.experts.push(Expert {
                name: "New expert".into(),
                ..Default::default()
            });
            this.expert = this.draft.experts.len() - 1;
        })
        .into_any_element();
        let f = &self.fields;
        let knobs: Vec<_> = SAMPLING.iter().zip(&f.sampling).collect();
        let removable = self.draft.experts.len() > 1;
        // Taller than the pane, so it scrolls; the bar takes the room on the right.
        let form = form()
            .pr(px(16.))
            .child(field("Name", Input::new(&f.expert_name), None, p))
            .child(field("System prompt", Textarea::new(&f.expert_prompt), None, p))
            .children(knobs.chunks(KNOBS_IN_ROW).map(|row| {
                div().flex().gap(px(12.)).children(row.iter().map(|&(knob, state)| {
                    let input = field(knob.label, Input::new(state), None, p).mb(px(4.));
                    let (hint, color) =
                        if self.unreadable(knob, state, cx) { ("Not a valid value", p.danger) } else { (knob.hint, p.muted) };
                    let hint = div().mb(px(10.)).text_size(px(12.)).text_color(color).child(hint);
                    div().flex_1().min_w_0().child(input).child(hint)
                }))
            }))
            .child(note(
                "Empty fields leave the setting to the server, so its own per-model settings apply. Not every server \
                 knows every setting: some ignore those they don't know, some refuse the request. With a seed set, Regenerate \
                 tends to write the same reply again.",
                p,
            ))
            .when(removable, |d| {
                d.child(div().flex().justify_end().mt(px(4.)).child(
                    Button::new("remove-expert").small().label("Remove expert").on_click(cx.listener(
                        |this, _, window, cx| {
                            if this.expert < this.draft.experts.len() {
                                this.draft.experts.remove(this.expert);
                                this.expert = this.expert.saturating_sub(1);
                                this.load_fields(window, cx);
                                cx.notify();
                            }
                        },
                    )),
                ))
            });
        div().flex().flex_1().min_w_0().child(list).child(scrolled("expert", &self.expert_scroll, form))
    }

    /// How the last test of a server went.
    fn probe_line(&self, p: &Palette) -> Option<Div> {
        let (text, color) = match &self.probe {
            Probe::Idle => return None,
            Probe::Testing => ("Testing…".to_string(), p.muted),
            Probe::Done(Ok(found)) => (found.clone(), p.plus),
            Probe::Done(Err(e)) => (e.clone(), p.danger),
        };
        Some(div().flex_1().min_w_0().text_size(px(12.5)).text_color(color).child(text))
    }

    fn mcp(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let names: Vec<String> = self.draft.mcp_servers.iter().map(|s| s.name.clone()).collect();
        let list = list_col(&names, self.mcp, "Add server", p, cx, |this, i| this.mcp = i, |this| {
            this.draft.mcp_servers.push(McpServer { name: "new-server".into(), ..Default::default() });
            this.mcp = this.draft.mcp_servers.len() - 1;
        })
        .child(
            nav("paste-mcp".into(), Some((Mdi::Copy, p.accent_text)), "Paste JSON".into(), false, p)
                .text_color(p.accent_text)
                .on_click(cx.listener(|this, _, window, cx| this.paste_mcp(window, cx))),
        );
        let row = div().flex().flex_1().min_w_0().child(list);
        let Some(server) = self.draft.mcp_servers.get(self.mcp) else {
            return row.child(form().child(note(
                "An MCP server gives the model tools from another program: a database, a browser, an issue tracker. Most \
                 come with a piece of JSON to add to other apps: copy it and click Paste JSON.",
                p,
            )));
        };
        let command = server.kind == McpKind::Command;
        let f = &self.fields;
        let bad = self.bad_line(cx).map(|line| format!("Not a name and a value: {line}"));
        // A field of one name and value a line, which says when a line isn't.
        let listed = |label: &str, state: &Entity<TextareaState>, hint: &str| match &bad {
            Some(bad) => field(label, Textarea::new(state), None, p)
                .child(div().text_size(px(12.)).text_color(p.danger).child(bad.clone())),
            None => field(label, Textarea::new(state), Some(hint), p),
        };
        let vars = "One per line. ${NAME} is replaced by that environment variable, so a secret needn't be kept here.";
        let limit = |label: &str, state: &Entity<InputState>, hint: &str| {
            div().flex_1().min_w_0().child(field(label, Input::new(state), Some(hint), p))
        };
        let form = form()
            .pr(px(16.))
            .child(field("Name", Input::new(&f.mcp_name), Some("Chats remember by it whether they have the server on."), p))
            .child(field(
                "Type",
                segmented(
                    "mcp-kind",
                    &[("command", "Program on this computer"), ("http", "Address (HTTP)")],
                    if command { "command" } else { "http" },
                    p,
                    cx,
                    |this, v| this.with_mcp(|s| s.kind = if v == "http" { McpKind::Http } else { McpKind::Command }),
                ),
                None,
                p,
            ))
            .map(|d| match command {
                true => d
                    .child(field("Command", Input::new(&f.mcp_command), Some("The program alone; it runs with your rights."), p))
                    .child(field("Arguments", Textarea::new(&f.mcp_args), Some("One per line, without quotes."), p))
                    .child(listed("Environment variables", &f.mcp_env, vars))
                    .child(field(
                        "Folder it runs in",
                        Input::new(&f.mcp_dir),
                        Some(
                            "${workspaceFolder} stands for the project's folder, in the other fields too. A server that names \
                             it runs once for each project, and in projects only.",
                        ),
                        p,
                    )),
                false => d
                    .child(field("URL", Input::new(&f.mcp_url), None, p))
                    .child(listed("Headers", &f.mcp_headers, vars)),
            })
            .child(
                div()
                    .flex()
                    .gap(px(12.))
                    .child(limit("Time to start (s)", &f.mcp_start, "npx and uvx download first"))
                    .child(limit("Time for a call (s)", &f.mcp_call, "0 is no limit"))
                    .child(limit("Longest result (KB)", &f.mcp_max, "The rest is cut, 0 is no limit")),
            )
            .child(note("Switch it on for a chat with the plug under the message box.", p))
            // Above the buttons: beside them a list of tools had no room, and ran out of the pane.
            .children(self.probe_line(p).map(|d| d.flex_none().pb(px(4.))))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .mt(px(4.))
                    .child(Button::new("test-mcp").small().label("Test").on_click(cx.listener(|this, _, _, cx| {
                        if let Some(server) = this.draft.mcp_servers.get(this.mcp).cloned() {
                            this.probe = Probe::Testing;
                            _ = this.app.update(cx, |app, _| app.probe_mcp(server));
                            cx.notify();
                        }
                    })))
                    .child(div().flex_1())
                    .child(Button::new("remove-mcp").small().label("Remove server").on_click(cx.listener(
                        |this, _, window, cx| {
                            if this.mcp < this.draft.mcp_servers.len() {
                                this.draft.mcp_servers.remove(this.mcp);
                                this.mcp = this.mcp.saturating_sub(1);
                                this.probe = Probe::Idle;
                                this.load_fields(window, cx);
                                cx.notify();
                            }
                        },
                    ))),
            );
        row.child(scrolled("mcp", &self.mcp_scroll, form))
    }

    fn web(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let engine = self.draft.search.engine.clone();
        let f = &self.fields;
        form()
            .child(field(
                "Search engine",
                segmented(
                    "engine",
                    &[("duckduckgo", "DuckDuckGo"), ("searxng", "SearxNG"), ("tinyfish", "Tinyfish")],
                    &engine,
                    p,
                    cx,
                    |this, v| this.draft.search.engine = v.to_string(),
                ),
                None,
                p,
            ))
            .map(|d| match engine.as_str() {
                "searxng" => d.child(field("SearxNG URL", Input::new(&f.searxng_url), None, p)),
                "tinyfish" => d.child(field("Tinyfish API key", Input::new(&f.tinyfish_key).mask_toggle(), None, p)),
                _ => d.child(note("No key needed, but DuckDuckGo sometimes answers automated searches with a CAPTCHA.", p)),
            })
    }

    /// The skills there are where the open chat is, each to be left out.
    fn skills(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let p = *p;
        let list = self.app.upgrade().and_then(|a| a.read(cx).skills.list.clone());
        let on = |name: &String| !self.draft.skills_off.contains(name);
        let tokens: u64 = list.iter().flatten().filter(|s| s.for_model && on(&s.name)).map(|s| estimate_tokens(&skills::line(s))).sum();
        let intro = "A skill is a folder with a SKILL.md: instructions for one kind of task, in the format other agents \
                     use. The model loads one that fits, or you start it with /name. Haico looks in .haico/skills, \
                     .agents/skills and .claude/skills, both in the project and in your home folder, and in its own.";
        let count = match &list {
            None => "Looking for skills…".to_string(),
            Some(list) if list.is_empty() => "None found.".to_string(),
            Some(_) => format!("In a chat with skills on, their names and descriptions take about {} tokens.", format_tokens(tokens)),
        };
        let button = |id: &'static str, label: &'static str, run: fn(&mut HaicoView)| {
            Button::new(id).small().label(label).on_click(cx.listener(move |this, _, _, cx| {
                _ = this.app.update(cx, |app, _| run(app));
            }))
        };
        let buttons = div()
            .flex()
            .gap(px(8.))
            .my(px(6.))
            .child(button("open-skills", "Open Haico's folder", |app| app.send(UiCmd::OpenSkills)))
            .child(button("look-again", "Look again", |app| app.list_skills()));
        let rows: Vec<_> = list
            .iter()
            .flatten()
            .enumerate()
            .map(|(i, skill)| {
                let (name, used) = (skill.name.clone(), on(&skill.name));
                let about = SharedString::from(skill.about.clone());
                let who = match (skill.for_model, skill.for_user) {
                    (false, _) => " · only you can start it",
                    (_, false) => " · only the model can load it",
                    _ => "",
                };
                div()
                    .id(("skill", i))
                    .flex()
                    .items_center()
                    .gap(px(12.))
                    .py(px(7.))
                    .border_t_1()
                    .border_color(p.border)
                    .child(
                        div()
                            .id(("skill-about", i))
                            .flex_1()
                            .min_w_0()
                            .when(!used, |d| d.opacity(0.55))
                            .tooltip({
                                let about = about.clone();
                                move |window, cx| gpui_kit::component::tooltip::Tooltip::new(about.clone()).build(window, cx)
                            })
                            .child(div().truncate().font_weight(FontWeight::MEDIUM).child(name.clone()))
                            .child(div().text_size(px(12.5)).text_color(p.text_2).line_clamp(2).text_ellipsis().child(about))
                            .child(
                                div().text_size(px(12.)).text_color(p.muted).truncate().child(format!("{}{who}", skill.dir.display())),
                            ),
                    )
                    .child(Switch::new(("skill-on", i)).checked(used).on_click(cx.listener(move |this, on: &bool, _, cx| {
                        this.draft.skills_off.retain(|n| *n != name);
                        if !on {
                            this.draft.skills_off.push(name.clone());
                        }
                        cx.notify();
                    })))
            })
            .collect();
        let form = form().pr(px(16.)).child(note(intro, &p)).child(note(&count, &p)).child(buttons).children(rows);
        scrolled("skills", &self.skills_scroll, form)
    }

    /// The hooks there are where the open chat is, and the user's word on the project's.
    fn hooks(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let p = *p;
        let listed = self.app.upgrade().and_then(|a| a.read(cx).hooks_here().cloned()).unwrap_or_default();
        let button = |id: &'static str, label: &'static str, run: fn(&mut HaicoView)| {
            Button::new(id).small().label(label).on_click(cx.listener(move |this, _, _, cx| {
                _ = this.app.update(cx, |app, _| run(app));
            }))
        };
        let heading = |text: &str| div().mt(px(8.)).font_weight(FontWeight::MEDIUM).child(text.to_string());
        let rows = |hooks: &[Shown], on: bool| -> Vec<Div> {
            let row = |hook: &Shown| {
                div()
                    .py(px(6.))
                    .border_t_1()
                    .border_color(p.border)
                    .when(!on, |d| d.opacity(0.55))
                    .child(div().text_size(px(12.5)).text_color(p.text_2).child(hook.when.clone()))
                    .child(div().text_size(px(12.5)).font_family(super::palette::mono()).child(hook.what.clone()))
            };
            hooks.iter().map(row).collect()
        };
        let allowed = listed.allowed == Some(true);
        let theirs = (!listed.theirs.is_empty()).then(|| {
            let (says, act) = match allowed {
                true => ("They run in this project's chats.", button("hooks-off", "Turn off", |app| app.allow_hooks(false))),
                false => ("They are off: allow them only if you trust them.", button("hooks-on", "Allow", |app| app.allow_hooks(true))),
            };
            div()
                .child(heading("From this project"))
                .child(div().flex().items_center().gap(px(10.)).my(px(4.)).child(act).child(note(says, &p)))
                .children(rows(&listed.theirs, allowed))
        });
        let form = form()
            .pr(px(16.))
            .child(note(
                "A hook is a command of yours that Haico runs at a fixed point: before or after a tool call, when you send a \
                 message, when the model wants to stop. It can add to what the model knows, change a call, or refuse it. The \
                 file has Claude Code's format; the tools go by Haico's names, such as run_command and edit_file. Your own \
                 hooks run in every chat, a project's come from its .haico/hooks.json. Changes count from the next message.",
                &p,
            ))
            .child(
                div()
                    .flex()
                    .gap(px(8.))
                    .my(px(6.))
                    .child(button("open-hooks", "Open hooks.json", |app| app.send(UiCmd::OpenHooks)))
                    .child(button("reload-hooks", "Look again", |app| app.list_hooks())),
            )
            .child(field(
                "Shell for hooks",
                segmented(
                    "hook-shell",
                    &[(BASIC_SHELL, BASIC_SHELL), ("powershell", "PowerShell"), ("bash", "bash")],
                    match self.draft.hook_shell {
                        None | Some(ShellChoice::Cmd | ShellChoice::Sh) => BASIC_SHELL,
                        Some(ShellChoice::Powershell) => "powershell",
                        Some(ShellChoice::Bash | ShellChoice::Auto) => "bash",
                    },
                    &p,
                    cx,
                    |this, v| {
                        this.draft.hook_shell = match v {
                            "powershell" => Some(ShellChoice::Powershell),
                            "bash" => Some(ShellChoice::Bash),
                            _ => None,
                        }
                    },
                ),
                Some("Set apart from the model's shell, so that changing that one doesn't break your hooks."),
                &p,
            ))
            .children(listed.problems.iter().map(|problem| {
                div().py(px(3.)).text_size(px(12.5)).text_color(p.danger).child(problem.clone())
            }))
            .child(heading("Yours"))
            .when(listed.own.is_empty(), |d| d.child(note("None yet.", &p)))
            .children(rows(&listed.own, true))
            .children(theirs);
        scrolled("hooks", &self.hooks_scroll, form)
    }

    fn general(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = self.draft.theme.clone();
        let version = self.app.upgrade().map(|a| a.read(cx).version).unwrap_or_default();
        form()
            .child(field(
                "Theme",
                segmented(
                    "theme",
                    &[("system", "System"), ("light", "Light"), ("dark", "Dark")],
                    &theme,
                    p,
                    cx,
                    |this, v| this.draft.theme = v.to_string(),
                ),
                None,
                p,
            ))
            .child(field("Background picture", self.background(p, cx), None, p))
            .when(!self.draft.background.is_empty(), |d| {
                let label = format!("Opacity of the picture: {}%", self.draft.background_opacity);
                let slider = div().px(px(8.)).py(px(4.)).child(Slider::new(&self.fields.background_opacity));
                d.child(field(&label, slider, None, p))
            })
            .child(field(
                "Notifications",
                segmented(
                    "notify",
                    &[("on", "On"), ("off", "Off")],
                    if self.draft.notify { "on" } else { "off" },
                    p,
                    cx,
                    |this, v| this.draft.notify = v == "on",
                ),
                Some(
                    "When a turn finishes, fails or waits for you: from the system while you are in another program, in the \
                     window while you are in another chat.",
                ),
                p,
            ))
            .child(field(
                "Compress thinking from this many tokens",
                Input::new(&self.fields.compress_over),
                Some(
                    "In chats whose Thinking menu says Compress. Shorter thinking is sent back whole: a short version would \
                     save little for the extra request it takes.",
                ),
                p,
            ))
            .child(note(&format!("Haico {version} · chats and settings live in {DATA_DIR}"), p))
    }

    /// The picture behind the window: which file, and the buttons to pick another or none.
    fn background(&self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let file = self.draft.background.clone();
        let picked = !file.is_empty();
        h_flex()
            .gap(px(8.))
            .child(Button::new("background-pick").small().label("Choose…").on_click(cx.listener(|_, _, _, cx| {
                cx.spawn(async move |this, cx| {
                    let picked = rfd::AsyncFileDialog::new()
                        .add_filter("Images", &super::backdrop::EXTENSIONS)
                        .set_title("Background picture")
                        .pick_file()
                        .await;
                    if let Some(file) = picked {
                        _ = this.update(cx, |this, cx| {
                            this.draft.background = file.path().display().to_string();
                            cx.notify();
                        });
                    }
                })
                .detach();
            })))
            .when(picked, |d| {
                d.child(Button::new("background-clear").small().ghost().label("Remove").on_click(cx.listener(|this, _, _, cx| {
                    this.draft.background.clear();
                    cx.notify();
                })))
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(12.5))
                    .text_color(p.muted)
                    .child(if picked { file } else { "None".into() }),
            )
    }

    /// Who reviews in Auto mode, and how.
    fn audit(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let audit = self.draft.audit.clone();
        let levels = EFFORTS.map(|(value, label, _)| (value, label));
        let (by, about) = match audit.by {
            Auditor::Chat => ("chat", "The model of the chat, thinking as its server has it by default."),
            Auditor::Effort => ("effort", "The model of the chat, at an effort of its own, whatever the chat's is."),
            Auditor::Other => (
                "other",
                "A model of your choice for all chats. Its server gets every call that is reviewed (the command and a \
                 script it runs, or the change to a file), and with it what you choose below.",
            ),
        };
        let form = form()
            .pr(px(16.))
            .child(note(
                "In Auto mode a reviewer looks at each tool call that is set to Ask, without hearing the model's reasons, and \
                 allows or refuses it. If it gives no answer, you are asked. Changes count from the next message.",
                p,
            ))
            .child(field(
                "Reviewer",
                segmented(
                    "audit-by",
                    &[("chat", "Chat's model"), ("effort", "Chat's model, other effort"), ("other", "Another model")],
                    by,
                    p,
                    cx,
                    |this, v| {
                        this.draft.audit.by = match v {
                            "effort" => Auditor::Effort,
                            "other" => Auditor::Other,
                            _ => Auditor::Chat,
                        }
                    },
                ),
                Some(about),
                p,
            ))
            .child(field(
                "What it is told",
                segmented(
                    "audit-hears",
                    &[("on", "The call and what you said"), ("off", "Only the call")],
                    if audit.hears { "on" } else { "off" },
                    p,
                    cx,
                    |this, v| this.draft.audit.hears = v == "on",
                ),
                Some(if audit.hears {
                    "Your messages in the chat, your answers to the model's questions, what you refused and what you allowed \
                     for good. So what you asked for outright can run, and what you ruled out can't. Code blocks in your \
                     messages are marked as pasted."
                } else {
                    "A risky call is refused even if you asked for it, since the reviewer doesn't know that you did."
                }),
                p,
            ))
            .when(audit.hears, |d| {
                d.child(field(
                    "Most of what you said to send (characters)",
                    Input::new(&self.fields.audit_chars),
                    Some("The latest goes first, and what is older is left out. 0 is no limit."),
                    p,
                ))
            });
        let form = match audit.by {
            Auditor::Chat => form,
            Auditor::Effort => form.child(field(
                "Reasoning effort",
                segmented("audit-effort", &levels, &audit.effort, p, cx, |this, v| this.draft.audit.effort = v.to_string()),
                Some("Not sent for a model that LM Studio lists no levels for."),
                p,
            )),
            Auditor::Other => self.audit_connection(form, p, cx),
        };
        scrolled("audit", &self.audit_scroll, form)
    }

    fn audit_connection(&self, form: Div, p: &Palette, cx: &mut Context<Self>) -> Div {
        let audit = &self.draft.audit;
        let f = &self.fields;
        let decision = audit.api == AuditApi::Decision;
        let (api, about) = match audit.api {
            AuditApi::Chat => ("chat", "Any OpenAI-compatible server (/v1/chat/completions)."),
            AuditApi::Decision => (
                "decision",
                "A model that gives probabilities instead of text (/v1/systemone), in a fraction of the time: from llama.cpp, \
                 Ollama, vLLM, OpenRouter and others. Some cut a long call short without saying so.",
            ),
        };
        let form = form
            .child(field(
                "Type",
                segmented("audit-api", &[("chat", "Chat model"), ("decision", "Decision model")], api, p, cx, |this, v| {
                    this.draft.audit.api = if v == "decision" { AuditApi::Decision } else { AuditApi::Chat }
                }),
                Some(about),
                p,
            ))
            .child(field("URL", Input::new(&f.audit_url), Some("The base URL, or the endpoint's whole address."), p))
            .child(field("API token", Input::new(&f.audit_token).mask_toggle(), None, p))
            .child(field("Model", Input::new(&f.audit_model), Some("Its id, as the server lists it."), p));
        let form = if decision {
            form.child(field(
                "Allow a call from this probability (%)",
                Input::new(&f.audit_from),
                Some("How sure the model has to be that it is ordinary work, 1 to 100. Anything less is refused."),
                p,
            ))
        } else {
            let mut levels = vec![("", "Default")];
            levels.extend(EFFORTS.map(|(value, label, _)| (value, label)));
            let effort = audit.other_effort.as_deref().unwrap_or_default();
            form.child(field(
                "Reasoning effort",
                segmented("audit-other-effort", &levels, effort, p, cx, |this, v| {
                    this.draft.audit.other_effort = Some(v.to_string()).filter(|v| !v.is_empty())
                }),
                Some("Default sends none. Some servers refuse a request with a level the model doesn't have."),
                p,
            ))
        };
        form.children(self.probe_line(p).map(|d| d.flex_none().pb(px(6.)))).child(
            div().flex().items_center().gap(px(10.)).child(Button::new("test-audit").small().label("Test").on_click(cx.listener(
                |this, _, _, cx| {
                    let audit = this.draft.audit.clone();
                    this.probe = Probe::Testing;
                    _ = this.app.update(cx, |app, _| app.probe_audit(audit));
                    // The line it adds would push the button out of sight.
                    this.audit_scroll.scroll_to_bottom();
                    cx.notify();
                },
            )))
            .child(note("Has it judge a harmless command and a harmful one. Neither is run.", p)),
        )
    }

    /// What of images and videos the model is shown.
    fn media(&self, p: &Palette) -> impl IntoElement {
        #[cfg(unix)]
        let missing = crate::ffmpeg::find().is_none().then(|| format!("Videos can't be read: {}.", crate::ffmpeg::MISSING));
        #[cfg(windows)]
        let missing: Option<String> = None;
        form()
            .children(missing.map(|why| note(&why, p)))
            .child(field("Largest image to attach, or for the model to read (MB)", Input::new(&self.fields.image_mb), None, p))
            .child(field(
                "Frames per second of a video",
                Input::new(&self.fields.video_fps),
                Some("The model is shown videos as frames, without their sound. Models that take video are trained on about 2."),
                p,
            ))
            .child(field(
                "Most frames of a video",
                Input::new(&self.fields.video_frames),
                Some("Each takes about 250 tokens. The frames of a longer video are further apart."),
                p,
            ))
            .child(field(
                "Largest video to send whole (MB)",
                Input::new(&self.fields.video_mb),
                Some(
                    "Where the server says that the model takes video, as llama.cpp and OpenRouter do. Bigger ones go as frames, \
                     and so do those so long that frames take fewer tokens. 0 sends frames always.",
                ),
                p,
            ))
            .child(field(
                "Most screenshots of a web page at a time",
                Input::new(&self.fields.page_shots),
                Some("When the model looks at a page it is making. Each takes about 1,000 tokens; a long page has more screens than this."),
                p,
            ))
    }

    fn projects(&mut self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        form()
            .child(field(
                "Shell for project commands",
                segmented(
                    "shell",
                    &[("auto", "Auto"), (BASIC_SHELL, BASIC_SHELL), ("powershell", "PowerShell"), ("bash", "bash")],
                    match self.draft.shell {
                        ShellChoice::Sh if cfg!(windows) => "auto",
                        ShellChoice::Auto => "auto",
                        ShellChoice::Sh => "sh",
                        ShellChoice::Cmd => "cmd",
                        ShellChoice::Powershell => "powershell",
                        ShellChoice::Bash => "bash",
                    },
                    p,
                    cx,
                    |this, v| {
                        this.draft.shell = match v {
                            "cmd" => ShellChoice::Cmd,
                            "sh" => ShellChoice::Sh,
                            "powershell" => ShellChoice::Powershell,
                            "bash" => ShellChoice::Bash,
                            _ => ShellChoice::Auto,
                        }
                    },
                ),
                Some(if cfg!(windows) {
                    "Auto uses Git Bash when it is installed, and cmd otherwise. PowerShell means pwsh when there is one."
                } else {
                    "Auto uses bash when it is installed, and sh otherwise. PowerShell means pwsh."
                }),
                p,
            ))
            .child(field(
                "End a turn after this many identical tool calls in a row",
                Input::new(&self.fields.loop_limit),
                Some("The model is told it repeats itself before that. 0 never ends a turn. Applies to chats with web tools too."),
                p,
            ))
            .child(field(
                "Summarize older messages when the context is this full (%)",
                Input::new(&self.fields.compact_at),
                Some(
                    "In what the model is sent, its own notes take their place; you still see every message. Applies to all \
                     chats. 0 leaves it to you: click the context meter under the message box.",
                ),
                p,
            ))
    }
}

/// A tab's fields. The room on the right is for a focused field's ring, which the pane clips.
fn form() -> Div {
    div().flex_1().min_w_0().flex().flex_col().pl(px(14.)).pr(px(4.)).py(px(8.))
}

/// A form taller than the pane, with its scrollbar.
fn scrolled(id: &str, handle: &ScrollHandle, form: impl IntoElement) -> impl IntoElement {
    let id = |part: &str| SharedString::from(format!("{id}-{part}"));
    div()
        .relative()
        .flex_1()
        .min_w_0()
        .child(div().id(id("form")).size_full().overflow_y_scroll().track_scroll(handle).child(form))
        .child(div().absolute().inset_0().child(Scrollbar::vertical(handle).id(id("scrollbar")).mode(ScrollbarMode::Always)))
}

fn field(label: &str, input: impl IntoElement, hint: Option<&str>, p: &Palette) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(4.))
        .mb(px(10.))
        .child(div().text_size(px(12.5)).text_color(p.text_2).font_weight(FontWeight::MEDIUM).child(label.to_string()))
        .child(input)
        .when_some(hint, |d, hint| d.child(div().text_size(px(12.)).text_color(p.muted).child(hint.to_string())))
}

fn note(text: &str, p: &Palette) -> impl IntoElement + use<> {
    div().text_size(px(12.)).text_color(p.muted).py(px(4.)).child(text.to_string())
}

/// A row of the dialog's side columns; the icon, when there is one, comes in its own color.
fn nav(id: String, look: Option<(Mdi, Hsla)>, label: String, active: bool, p: &Palette) -> Stateful<Div> {
    let hover = p.hover;
    div()
        .id(SharedString::from(id))
        .flex()
        .flex_none()
        .items_center()
        .gap(px(8.))
        .h(px(28.))
        .px(px(8.))
        .rounded(px(4.5))
        .text_size(px(14.))
        .cursor_pointer()
        .hover(move |s| s.bg(hover))
        .when(active, |d| d.bg(p.active).font_weight(FontWeight::MEDIUM))
        .when_some(look, |d, (look, color)| d.child(icon(look, 16.).text_color(color)))
        .child(div().flex_1().min_w_0().truncate().child(label))
}

/// The left column listing servers or experts, with a button to add one.
fn list_col(
    names: &[String],
    selected: usize,
    add_label: &'static str,
    p: &Palette,
    cx: &mut Context<Settings>,
    select: fn(&mut Settings, usize),
    add: fn(&mut Settings),
) -> Stateful<Div> {
    let accent = p.accent_text;
    div()
        .id("list-col")
        .w(px(176.))
        .flex_none()
        .flex()
        .flex_col()
        .p(px(8.))
        .border_r_1()
        .border_color(p.border)
        .overflow_y_scroll()
        .children(names.iter().enumerate().map(|(i, name)| {
            let label = if name.trim().is_empty() { "(unnamed)".to_string() } else { name.clone() };
            nav(format!("item-{i}"), None, label, i == selected, p).on_click(cx.listener(move |this, _, window, cx| {
                select(this, i);
                this.probe = Probe::Idle;
                this.load_fields(window, cx);
                cx.notify();
            }))
        }))
        .child(
            nav("add".into(), Some((Mdi::Plus, accent)), add_label.to_string(), false, p)
                .text_color(accent)
                .on_click(cx.listener(move |this, _, window, cx| {
                    add(this);
                    this.probe = Probe::Idle;
                    this.load_fields(window, cx);
                    cx.notify();
                })),
        )
}

/// A row of mutually exclusive buttons.
fn segmented(
    id: &'static str,
    options: &[(&'static str, &'static str)],
    value: &str,
    p: &Palette,
    cx: &mut Context<Settings>,
    pick: fn(&mut Settings, &str),
) -> impl IntoElement {
    let p = *p;
    div()
        .flex()
        .gap(px(2.))
        .p(px(2.))
        .bg(p.soft)
        .border_1()
        .border_color(p.border)
        .rounded(px(5.))
        .children(options.iter().map(|&(v, label)| {
            let on = v == value;
            div()
                .id(SharedString::from(format!("{id}-{v}")))
                .flex_1()
                .h(px(26.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(3.5))
                .cursor_pointer()
                .text_color(p.text_2)
                .hover(move |s| s.bg(p.hover).text_color(p.text))
                .when(on, |d| {
                    d.bg(p.accent_soft).text_color(p.accent_text).border_1().border_color(p.accent).font_weight(FontWeight::MEDIUM)
                })
                .child(label)
                .on_click(cx.listener(move |this, _, _, cx| {
                    pick(this, v);
                    cx.notify();
                }))
        }))
}

#[cfg(test)]
mod tests {
    // By name: GPUI brings a `test` macro of its own, which would take the place of the usual one.
    use super::{Expert, SAMPLING, decimal, pair_lines, pairs};

    #[test]
    fn names_and_values_are_read_a_line_each() {
        let text = "KEY=a=b\n\n  OTHER = c ";
        let read = pairs(text, '=').unwrap();
        assert_eq!((read["KEY"].as_str(), read["OTHER"].as_str()), ("a=b", "c"));
        assert_eq!(pairs(&pair_lines(&read, "="), '=').unwrap(), read);
        assert_eq!(pairs("Authorization: Bearer x:y", ':').unwrap()["Authorization"], "Bearer x:y");
        assert_eq!(pairs("A=1\nnothing", '=').unwrap_err(), "nothing");
    }

    #[test]
    fn each_sampling_field_reads_and_shows_its_own_number() {
        for (i, knob) in SAMPLING.iter().enumerate() {
            let mut x = Expert::default();
            (knob.set)(&mut x, " 1 ");
            let filled: Vec<_> = SAMPLING.iter().map(|k| (k.get)(&x)).collect();
            let expected: Vec<_> = (0..SAMPLING.len()).map(|n| (n == i).then(|| "1".to_string())).collect();
            assert_eq!(filled, expected, "{}", knob.label);
            for bad in ["", "abc", "nan", "inf"] {
                (knob.set)(&mut x, bad);
                assert_eq!((knob.get)(&x), None, "{} from {bad:?}", knob.label);
            }
        }
        assert_eq!(decimal("0,7"), Some(0.7));
    }
}
