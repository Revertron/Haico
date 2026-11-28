//! Saving, resuming and compacting a conversation.
//!
//! This file is the session on disk; `estimate`, `compact` and `reasoning` are the rest,
//! re-exported here so the paths callers use did not move.

mod compact;
mod estimate;
mod reasoning;
pub(crate) use compact::*;
pub(crate) use estimate::*;
pub(crate) use reasoning::*;

use crate::tools::TodoItem;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::PathBuf;

// A saved conversation. Versioned so a later format change can be recognized and declined
// rather than deserializing into something subtly wrong.
#[derive(Serialize, Deserialize)]
pub(crate) struct SavedSession {
    pub(crate) version: u32,
    pub(crate) cwd: String,
    pub(crate) model: String,
    pub(crate) saved_at: String,
    // Everything after the system prompt. The prompt itself is rebuilt on load so the date,
    // branch and git status are current rather than whatever they were last time.
    pub(crate) messages: Vec<Value>,
    #[serde(default)]
    pub(crate) todos: Vec<TodoItem>,
    // What the user typed for each of their messages, which is not always what the message
    // holds: a skill goes in as its instructions and an `@file` as the file. Kept beside the
    // history, which goes to the server as it is. `None` in a conversation saved before it
    // was kept, whose prompts are then read back from the history (`prompts_for`); after that
    // a user message with no prompt is one haico wrote in the user's voice.
    #[serde(default)]
    pub(crate) prompts: Option<Vec<Prompt>>,
}

// One typed message: `at` is its index in the saved history (the system prompt not counted).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub(crate) struct Prompt {
    pub(crate) at: usize,
    pub(crate) text: String,
}

// What was typed for a message saved before haico kept that. A skill can be read back from
// the heading its instructions start with; anything else is taken as it was sent, which for
// a message with an `@file` in it includes the file.
fn typed_from(text: &str) -> String {
    let Some(name) = text.strip_prefix(crate::skills::HEADING).and_then(|rest| rest.lines().next()) else {
        return text.to_string();
    };
    let args = text.lines().find_map(|line| line.strip_prefix(crate::skills::INVOKED_WITH));
    match args {
        Some(args) => format!("/{} {}", name.trim(), args.trim()),
        None => format!("/{}", name.trim()),
    }
}

// The prompts of a conversation saved before they were kept: every user message but the
// notes of a compaction, read back as well as `typed_from` can.
pub(crate) fn prompts_for(history: &[Value]) -> Vec<Prompt> {
    history
        .iter()
        .enumerate()
        .filter(|(_, m)| m["role"] == "user" && !is_notes(m))
        .map(|(at, m)| Prompt { at, text: typed_from(&message_text(m)) })
        .collect()
}

// The prompts again after compaction, which leaves the history as one message of notes and,
// after it, the recent rounds as they were: an unchanged suffix of the history before, which
// was `old_len` long. A prompt in that suffix moves up by what the history shrank; one before
// it went into the notes. With no rounds kept, the one message after the notes is the
// assistant's, so no prompt lands on it.
pub(crate) fn prompts_after(prompts: Vec<Prompt>, old_len: usize, history: &[Value]) -> Vec<Prompt> {
    prompts
        .into_iter()
        .filter_map(|p| {
            let at = (p.at + history.len()).checked_sub(old_len).filter(|&at| at > 0)?;
            history.get(at).filter(|m| m["role"] == "user")?;
            Some(Prompt { at, text: p.text })
        })
        .collect()
}


pub(crate) const SESSION_FORMAT_VERSION: u32 = 1;

// Where this directory's session is kept. Since each conversation has a file of its own,
// this is the one from before, still read, and its name without `.json` is their folder.
//
// Keyed by working directory, so each project resumes its own conversation. The directory
// name is included for legibility when poking around, and a hash of the full path
// disambiguates two projects that happen to share a final component.

pub(crate) fn session_file_path() -> Option<PathBuf> {
    let cwd = env::current_dir().ok()?;
    let path = session_file_path_for(&cwd)?;
    adopt_legacy_session(&cwd, &path);
    Some(path)
}

// Split out from session_file_path so it can be exercised without changing the process's
// working directory, which every other test that walks "." would race against.

pub(crate) fn session_file_path_for(cwd: &std::path::Path) -> Option<PathBuf> {
    let store = crate::store::dir()?;
    Some(store.join("sessions").join(format!("{}-{:016x}.json", session_label(cwd), path_digest(cwd))))
}

fn session_label(cwd: &std::path::Path) -> String {
    cwd.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "root".to_string())
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .take(40)
        .collect()
}

// The hash in a session's file name, which has to come out the same on every build.
//
// It was `DefaultHasher`, whose output the standard library explicitly does not promise to
// keep between Rust releases: a toolchain upgrade could have moved every project's session
// to a new name, and `--resume` would have found nothing, with the old file still sitting
// beside it. FNV-1a is a dozen lines and is defined by its constants, not by a release.
//
// Windows paths are compared without regard to case, so they are hashed that way too —
// `E:\proj` and `e:\proj` are one directory, and were two sessions.
fn path_digest(cwd: &std::path::Path) -> u64 {
    let text = cwd.to_string_lossy();
    let text = if cfg!(windows) { text.to_lowercase() } else { text.into_owned() };
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3))
}

// Moves a session saved under the old `DefaultHasher` name to the stable one, once.
//
// Without it the switch to a stable hash would itself be the upgrade that loses every
// session. The old name can only be computed by the toolchain that wrote it, which is why
// this has to run now, while builds still share that hasher; it can go once there are no
// sessions left that predate the change. Best-effort: a rename that fails leaves the old
// file where it was, which is no worse than not trying.
fn adopt_legacy_session(cwd: &std::path::Path, path: &std::path::Path) {
    use std::hash::{Hash, Hasher};

    if path.exists() {
        return;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    cwd.hash(&mut hasher);
    let legacy = path.with_file_name(format!("{}-{:016x}.json", session_label(cwd), hasher.finish()));
    if legacy != path && legacy.exists() {
        let _ = fs::rename(&legacy, path);
    }
}

// One file per conversation, in a folder named like the directory's session file without
// its extension. The session file from before stays where it is, and is read as one more
// conversation.
//
// Named by the second it was started; a second one in the same second gets -2, -3, ...
pub(crate) fn new_conversation_path_in(dir: &std::path::Path, now: chrono::DateTime<chrono::Local>) -> PathBuf {
    let stamp = now.format("%Y%m%d-%H%M%S");
    let mut path = dir.join(format!("{stamp}.json"));
    let mut n = 1;
    while path.exists() {
        n += 1;
        path = dir.join(format!("{stamp}-{n}.json"));
    }
    path
}

pub(crate) fn new_conversation_path() -> Option<PathBuf> {
    Some(new_conversation_path_in(&session_file_path()?.with_extension(""), chrono::Local::now()))
}

// One saved conversation as the `/resume` list shows it. The first prompt is the task a
// compaction kept, once the prompts before it went into the notes.
pub(crate) struct Conversation {
    pub(crate) path: PathBuf,
    pub(crate) saved_at: String,
    pub(crate) prompt_count: usize,
    pub(crate) first_prompt: String,
}

// The conversations in the folder beside `legacy`, and `legacy` itself if it is there; none
// are read.
fn conversation_files_in(legacy: &std::path::Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(legacy.with_extension(""))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    if legacy.exists() {
        paths.push(legacy.to_path_buf());
    }
    paths
}

pub(crate) fn conversation_files() -> Vec<PathBuf> {
    session_file_path().map(|legacy| conversation_files_in(&legacy)).unwrap_or_default()
}

// Every readable conversation of `conversation_files_in`, newest first by the file's time as
// `newest_conversation` goes, and how many could not be loaded (damaged, or from a newer
// format). Each one is read whole, so this is for the `/resume` list only.
fn list_conversations_in(legacy: &std::path::Path) -> (Vec<Conversation>, usize) {
    let paths = conversation_files_in(legacy);
    let count = paths.len();
    let mut loaded: Vec<(PathBuf, SavedSession)> =
        paths.into_iter().filter_map(|path| Some((path.clone(), load_session(&path).ok()?))).collect();
    let unreadable = count - loaded.len();
    // Resumed, the legacy file's conversation went on in a file of its own that starts with the
    // same history, and only that one is listed.
    if let Some(at) = loaded.iter().position(|(path, _)| path == legacy) {
        let old = &loaded[at].1.messages;
        if loaded.iter().any(|(path, s)| path != legacy && s.messages.starts_with(old)) {
            loaded.remove(at);
        }
    }
    let modified = |path: &std::path::Path| fs::metadata(path).and_then(|m| m.modified()).ok();
    loaded.sort_by_key(|(path, _)| std::cmp::Reverse(modified(path)));
    let conversations = loaded
        .into_iter()
        .map(|(path, s)| {
            // For a conversation saved before they were kept, read back as well as they can be.
            let prompts = s.prompts.unwrap_or_else(|| prompts_for(&s.messages));
            // A compacted one is titled by its task, and its notes count for the prompts they
            // stand in for.
            let compacted = s.messages.first().is_some_and(is_notes);
            let first_prompt = if compacted {
                original_task(&s.messages).map(|task| typed_from(&task)).unwrap_or_default()
            } else {
                prompts.first().map(|p| p.text.clone()).unwrap_or_default()
            };
            let prompt_count = prompts.len() + usize::from(compacted);
            Conversation { path, saved_at: s.saved_at, prompt_count, first_prompt }
        })
        .collect();
    (conversations, unreadable)
}

pub(crate) fn list_conversations() -> (Vec<Conversation>, usize) {
    session_file_path().map(|legacy| list_conversations_in(&legacy)).unwrap_or_default()
}

// The conversation saved last, by the file's own time rather than by reading every one.
pub(crate) fn newest_conversation() -> Option<PathBuf> {
    conversation_files().into_iter().max_by_key(|p| fs::metadata(p).and_then(|m| m.modified()).ok())
}

// Where the conversation proper starts. The system message is optional — a model can be
// configured without haico's prompt, and in a project with no instruction file that leaves
// none at all — so index 0 cannot be assumed to be it.

pub(crate) fn history_start(messages: &[Value]) -> usize {
    usize::from(messages.first().is_some_and(|m| m["role"] == "system"))
}

// Put the system message in place, replacing or removing whatever is there now. Used when
// /model switches to a model whose config asks for a different prompt.

pub(crate) fn set_system_message(messages: &mut Vec<Value>, content: Option<&str>) {
    let present = history_start(messages) == 1;
    match (present, content) {
        (true, Some(content)) => messages[0] = json!({"role": "system", "content": content}),
        (true, None) => {
            messages.remove(0);
        }
        (false, Some(content)) => {
            messages.insert(0, json!({"role": "system", "content": content}))
        }
        (false, None) => {}
    }
}

// Persist the conversation so closing the terminal does not lose it.
//
// Written beside the file and renamed over it, because this runs after every turn and the
// file is the only copy: a plain write interrupted by a kill (a second Ctrl+C, a scheduled
// `-p --resume` stopped by its scheduler) left it truncated, and the next `--resume`
// answered "could not be read" for the whole conversation. A rename replaces the file
// whole or not at all. The error is returned rather than dropped, so a session that is
// not being saved is something the user hears about before they need it.

pub(crate) fn save_session(path: &std::path::Path, messages: &[Value], model: &str, todos: &[TodoItem], prompts: &[Prompt]) -> Result<()> {
    // Skip the system prompt: it is rebuilt on load.
    let Some(rest) = messages.get(history_start(messages)..) else { return Ok(()) };

    let session = SavedSession {
        version: SESSION_FORMAT_VERSION,
        cwd: env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        model: model.to_string(),
        saved_at: chrono::Local::now().to_rfc3339(),
        messages: rest.to_vec(),
        todos: todos.to_vec(),
        prompts: Some(prompts.iter().filter(|p| p.at < rest.len()).cloned().collect()),
    };

    let json = serde_json::to_string(&session).context("could not serialize the session")?;
    crate::util::write_atomically(path, json.as_bytes())
}


pub(crate) fn load_session(path: &std::path::Path) -> Result<SavedSession> {
    let raw = fs::read_to_string(path).context("no saved session for this directory")?;
    let mut session: SavedSession =
        serde_json::from_str(&raw).context("saved session could not be read")?;

    if session.version != SESSION_FORMAT_VERSION {
        bail!(
            "saved session is version {}, this build writes version {}",
            session.version,
            SESSION_FORMAT_VERSION
        );
    }

    // A session saved before 'done' became 'completed' is the same format and loads fine,
    // so it is not worth a version bump — but left alone its finished items would come
    // back looking outstanding, and the model would be handed a plan it has to do twice.
    for item in &mut session.todos {
        if let Some(status) = crate::tools::normalize_status(&item.status) {
            item.status = status.to_string();
        }
    }

    Ok(session)
}

// Where the REPL keeps its input history between sessions.

// Named `history` inside the store rather than staying a second dotfile beside it: it was
// `~/.haico_history` only because the home directory was the whole of haico's storage, and
// there is no reason for the input history to be the one thing that lives outside.
pub(crate) fn history_file_path() -> Option<PathBuf> {
    crate::store::path("history")
}
#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use crate::config::*;
    use crate::llm::*;
    use crate::permissions::*;
    use crate::render::*;
    use crate::session::*;
    use crate::testutil::*;
    use crate::tools::*;
    use crate::util::*;
    use serde_json::json;

    #[test]
    fn transcript_keeps_the_shape_of_the_session_and_trims_tool_output() {
        use crate::session::render_transcript;

        let huge = "x".repeat(50_000);
        let messages = vec![
            json!({"role": "system", "content": "SYSTEM PROMPT SHOULD NOT APPEAR"}),
            json!({"role": "user", "content": "find the parser"}),
            json!({
                "role": "assistant",
                "content": "Looking.",
                "tool_calls": [{"id": "c1", "function": {"name": "grep", "arguments": "{}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": huge}),
            json!({"role": "assistant", "content": "It is in src/readable.rs."}),
        ];

        let transcript = render_transcript(&messages, 60_000);

        // The system prompt is re-attached unchanged, so it must not be summarized too.
        assert!(!transcript.contains("SYSTEM PROMPT SHOULD NOT APPEAR"));
        assert!(transcript.contains("find the parser"));
        assert!(transcript.contains("[called grep]"));
        assert!(transcript.contains("src/readable.rs"));
        // The 50k tool result is the bulk of the session and gets cut down.
        assert!(transcript.len() < 10_000, "got {} bytes", transcript.len());
    }


    #[tokio::test]
    async fn compaction_replaces_history_without_orphaning_tool_calls() {
        use crate::session::{compact_history, estimate_tokens};

        let body = concat!(
            "{\"choices\":[{\"message\":{\"role\":\"assistant\",",
            "\"content\":\"Fixed the parser; tests still to run.\"}}]}"
        );
        let url = serve_once(body, "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        let mut messages = vec![
            json!({"role": "system", "content": "system prompt"}),
            json!({"role": "user", "content": "fix the parser"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "edit", "arguments": "{}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "y".repeat(20_000)}),
            json!({"role": "assistant", "content": "Done."}),
        ];
        let before = estimate_tokens(&messages);

        let report = compact_history(&client, &mut messages, 131_072, 0, 0).await.unwrap();
        assert!(report.contains("Compacted"), "got: {}", report);

        // System prompt survives verbatim; the summary carries the rest.
        assert_eq!(messages[0]["content"], "system prompt");
        assert!(messages[1]["content"]
            .as_str()
            .unwrap()
            .contains("Fixed the parser"));

        // Nothing referencing a tool call is left, so no tool_call_id can be orphaned —
        // the failure the server would reject the next request for.
        assert!(messages.iter().all(|m| m.get("tool_calls").is_none()));
        assert!(messages.iter().all(|m| m["role"] != "tool"));
        assert!(estimate_tokens(&messages) < before / 2);
    }


    // A session shaped like the p2p_auth one: a task, an early read of a file that was then
    // rewritten, a long middle, and a latest build whose errors are the state to continue from.
    fn long_session(middle_turns: usize, thinking: &str) -> Vec<serde_json::Value> {
        let call = |id: &str, name: &str, arguments: serde_json::Value| {
            json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments.to_string()}})
        };
        let mut messages = vec![
            json!({"role": "system", "content": "system prompt"}),
            json!({"role": "user", "content": "THE TASK: build a p2p node"}),
            json!({"role": "assistant", "content": "", "reasoning_content": thinking,
                   "tool_calls": [call("r1", "read", json!({"file_path": "src/lib.rs"}))]}),
            json!({"role": "tool", "tool_call_id": "r1", "content": "OLD LIB CONTENTS ".repeat(200)}),
            json!({"role": "assistant", "content": "", "tool_calls": [call("w1", "write_file",
                   json!({"file_path": "src/lib.rs", "content": "fn new() {}\n".repeat(300)}))]}),
            json!({"role": "tool", "tool_call_id": "w1", "content": "Wrote src/lib.rs"}),
        ];
        for turn in 0..middle_turns {
            let id = format!("m{turn}");
            messages.push(json!({"role": "assistant", "content": "", "reasoning_content": thinking,
                                 "tool_calls": [call(&id, "run_command", json!({"command": "cargo check"}))]}));
            messages.push(json!({"role": "tool", "tool_call_id": id, "content": format!("OLD BUILD {turn} ").repeat(300)}));
        }
        messages.push(json!({"role": "assistant", "content": "", "reasoning_content": "LATEST THOUGHT",
                             "tool_calls": [call("last", "run_command", json!({"command": "cargo test"}))]}));
        messages.push(json!({"role": "tool", "tool_call_id": "last",
                             "content": "error[E0425]: cannot find value `bob_pk` in this scope"}));
        messages
    }

    #[test]
    fn the_compactor_sees_the_task_the_latest_state_and_the_reasons() {
        use crate::session::render_transcript;
        let messages = long_session(40, "I chose X because Y.");
        let transcript = render_transcript(&messages, 20_000);

        assert!(!transcript.contains("system prompt"));
        assert!(transcript.contains("THE TASK: build a p2p node"));
        // The end, which the old renderer cut off first.
        assert!(transcript.contains("cannot find value `bob_pk`"), "{transcript}");
        assert!(transcript.contains("assistant (thinking): LATEST THOUGHT"));
        assert!(transcript.contains("I chose X because Y."));
        // An old read of a file written since is a marker, not the old contents.
        assert!(transcript.contains("[the contents of src/lib.rs as read then; it was changed afterwards]"));
        assert!(!transcript.contains("OLD LIB CONTENTS"));
        // An old write is its path and size, not its contents.
        assert!(transcript.contains("[called write_file — content: (300 lines); file_path: src/lib.rs]"), "{transcript}");
        // Old builds are cut short; the calls themselves still say what was run.
        assert!(transcript.contains("command: cargo check"));
        assert!(transcript.len() < 40_000, "{} bytes", transcript.len());
    }

    #[tokio::test]
    async fn an_over_budget_transcript_has_its_largest_thinking_compressed_first() {
        use crate::session::compact_history;
        // A chatty model: every turn thinks at length. 131k-token window, so a 196 KB budget,
        // and twelve 30 KB traces are well over it.
        let chatty = "Let me think about the handshake ordering again. ".repeat(600);
        let mut messages = long_session(12, &chatty);
        let summary = "I settled the handshake ordering: the dialer's keys first.";
        let notes = "Task: build a p2p node\nCurrent state: error[E0425] bob_pk\nNext step: rename";
        let bodies: &'static [&'static str] = Box::leak(Box::new([
            &*Box::leak(reply(summary).to_string().into_boxed_str()),
            &*Box::leak(reply(summary).to_string().into_boxed_str()),
            &*Box::leak(reply(summary).to_string().into_boxed_str()),
            &*Box::leak(reply(summary).to_string().into_boxed_str()),
            &*Box::leak(reply(summary).to_string().into_boxed_str()),
            &*Box::leak(reply(summary).to_string().into_boxed_str()),
            &*Box::leak(reply(summary).to_string().into_boxed_str()),
            &*Box::leak(reply(notes).to_string().into_boxed_str()),
        ]));
        let (url, served) = serve_sequence(bodies).await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        let report = compact_history(&client, &mut messages, 131_072, 118_000, 0).await.unwrap();
        let requests = *served.lock().unwrap();
        // Some traces were compressed — not all thirteen, only until it fit — then the notes.
        assert!(requests > 1 && requests < 14, "{requests} requests");
        assert!(report.contains("chains of thought compressed to fit"), "{report}");
        assert!(report.starts_with("Compacted: ~118000 ->"), "{report}");
        assert!(messages[1]["content"].as_str().unwrap().contains("Current state"));
    }

    #[tokio::test]
    async fn notes_that_continue_the_transcript_are_asked_for_again_and_the_task_is_kept() {
        use crate::session::compact_history;
        // The p2p_auth run's answer: more transcript, in the transcript's own format.
        let continued = "The remaining errors are: `_inner` needs renaming. Let me fix them.\n\n\
                         [called read — file_path: src/lib.rs; limit: 15]\ntool: use chacha20poly1305::aead;";
        let notes = "Task: a p2p node\nDone: lib.rs\nCurrent state: 2 errors\nNext step: fix them";
        let bodies: &'static [&'static str] = Box::leak(Box::new([
            &*Box::leak(reply(continued).to_string().into_boxed_str()),
            &*Box::leak(reply(notes).to_string().into_boxed_str()),
            &*Box::leak(reply("Task: same\nCurrent state: 1 error").to_string().into_boxed_str()),
        ]));
        let (url, served) = serve_sequence(bodies).await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);
        let mut messages = long_session(3, "thinking");

        compact_history(&client, &mut messages, 131_072, 0, 0).await.unwrap();
        assert_eq!(*served.lock().unwrap(), 2, "the continuation was not asked for again");
        let first = messages[1]["content"].as_str().unwrap().to_string();
        assert!(first.starts_with("The task, as it was given:\n\nTHE TASK: build a p2p node"), "{first}");
        assert!(first.contains("Current state: 2 errors") && !first.contains("[called read"), "{first}");

        // A second compaction carries the task as it was given, not the first one's notes.
        messages.push(json!({"role": "assistant", "content": "Fixed one."}));
        compact_history(&client, &mut messages, 131_072, 0, 0).await.unwrap();
        let first = messages[1]["content"].as_str().unwrap();
        assert!(first.starts_with("The task, as it was given:\n\nTHE TASK: build a p2p node\n\nNotes"), "{first}");
        assert!(first.contains("Current state: 1 error") && !first.contains("2 errors"), "{first}");
    }

    #[tokio::test]
    async fn compaction_refuses_rather_than_destroying_history() {
        use crate::session::compact_history;

        // Nothing worth compacting yet: the history must be left alone.
        let url = serve_once("{}", "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);
        let mut messages = vec![json!({"role": "system", "content": "s"})];
        assert!(compact_history(&client, &mut messages, 131_072, 0, 0).await.is_err());
        assert_eq!(messages.len(), 1);

        // An empty summary must not wipe a real conversation either.
        let empty = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"  \"}}]}";
        let url = serve_once(empty, "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);
        let mut messages = vec![
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": "important context"}),
            json!({"role": "assistant", "content": "noted"}),
        ];
        assert!(compact_history(&client, &mut messages, 131_072, 0, 0).await.is_err());
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1]["content"], "important context");
    }

    /// The newest rounds are carried over as they happened, each tool reply with its call,
    /// straight after the notes; older ones become notes.
    #[tokio::test]
    async fn compaction_keeps_the_last_rounds_as_they_were() {
        use crate::session::compact_history;
        let notes = "Task: a p2p node\nCurrent state: bob_pk\nNext step: rename";
        let url = serve_once(Box::leak(reply(notes).to_string().into_boxed_str()), "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);
        let mut messages = long_session(10, "thinking");

        // 32k with nothing else in the window: a third of the ~24k below the line, room for
        // three of these rounds.
        let report = compact_history(&client, &mut messages, 32_768, 0, 0).await.unwrap();
        assert!(report.contains("the last 3 rounds kept as they were"), "{report}");
        assert_eq!(messages[1]["role"], "user");
        assert!(messages[1]["content"].as_str().unwrap().ends_with("The most recent steps follow as they happened."));
        // No agreement in between: the notes run straight into the rounds.
        assert_eq!(messages[2]["role"], "assistant");
        assert!(messages[2]["tool_calls"].is_array());
        assert_eq!(messages.iter().filter(|m| m["role"] == "assistant").count(), 3);
        // The latest build, word for word, and the thinking that went with it.
        assert!(messages.iter().any(|m| m["content"] == "error[E0425]: cannot find value `bob_pk` in this scope"));
        assert!(messages.iter().any(|m| m["reasoning_content"] == "LATEST THOUGHT"));
        // Every reply kept answers a call that was kept.
        let ids: Vec<&Value> = messages
            .iter()
            .filter_map(|m| m["tool_calls"].as_array())
            .flatten()
            .map(|call| &call["id"])
            .collect();
        for reply in messages.iter().filter(|m| m["role"] == "tool") {
            assert!(ids.contains(&&reply["tool_call_id"]), "orphaned: {reply}");
        }
        // An old build is not among them.
        assert!(!messages.iter().any(|m| m["content"].as_str().is_some_and(|c| c.contains("OLD BUILD 0 "))));
    }

    /// The kept rounds are sized by the room the window has left after the tools, not by the
    /// window: on a small one the tools alone can take most of it.
    #[tokio::test]
    async fn the_kept_rounds_fit_the_room_left_after_the_tools() {
        use crate::session::compact_history;
        let notes = "Task: a p2p node\nCurrent state: bob_pk\nNext step: rename";
        let body: &'static str = Box::leak(reply(notes).to_string().into_boxed_str());

        // ~4.4k left below the line, a third of it ~1.5k: the small last round and one build.
        let client = crate::LMStudioClient::new(serve_once(body, "application/json").await, "m".to_string(), None);
        let mut messages = long_session(10, "thinking");
        let report = compact_history(&client, &mut messages, 32_768, 0, 20_000).await.unwrap();
        assert!(report.contains("the last 2 rounds kept as they were"), "{report}");

        // Nothing left at all: notes only, bridged as before.
        let client = crate::LMStudioClient::new(serve_once(body, "application/json").await, "m".to_string(), None);
        let mut messages = long_session(10, "thinking");
        let report = compact_history(&client, &mut messages, 32_768, 0, 24_576).await.unwrap();
        assert!(!report.contains("kept as"), "{report}");
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[2]["content"], "Understood — I have the context above and will continue from there.");
    }

    /// Facts are kept by haico across compactions: each compactor adds new ones and names
    /// stale ones by number, and the rest is carried word for word.
    #[tokio::test]
    async fn established_facts_survive_compactions_until_called_obsolete() {
        use crate::session::compact_history;
        let first = "Task: a chat server\nDone: lib.rs\nCurrent state: builds\n\
                     Established:\n- mio 1.x renamed `poll_timeout` to `poll`\n- the server binds 0.0.0.0:8080\n\
                     Obsolete: none\nNext step: tests";
        let second = "Task: a chat server\nCurrent state: 2 tests fail\n\
                      Established:\n- the tests need --test-threads=1\nObsolete: 2\nNext step: fix them";
        let third = "Task: a chat server\nCurrent state: all pass\nNext step: done";
        let bodies: &'static [&'static str] = Box::leak(Box::new([
            &*Box::leak(reply(first).to_string().into_boxed_str()),
            &*Box::leak(reply(second).to_string().into_boxed_str()),
            &*Box::leak(reply(third).to_string().into_boxed_str()),
        ]));
        let (url, _) = serve_sequence(bodies).await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);
        let mut messages = vec![
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": "THE TASK: a chat server"}),
            json!({"role": "assistant", "content": "Working."}),
        ];

        let report = compact_history(&client, &mut messages, 131_072, 0, 0).await.unwrap();
        assert!(report.contains("2 established facts (+2, -0)"), "{report}");
        let text = messages[1]["content"].as_str().unwrap().to_string();
        assert!(text.starts_with("The task, as it was given:\n\nTHE TASK: a chat server\n\n"), "{text}");
        assert!(text.contains("[1] mio 1.x renamed `poll_timeout` to `poll`\n[2] the server binds 0.0.0.0:8080"), "{text}");
        // The facts are in their own block, not repeated in the notes.
        let notes = text.split("Notes from the conversation so far:").nth(1).unwrap();
        assert!(notes.contains("Current state: builds") && !notes.contains("mio") && !notes.contains("Obsolete"), "{notes}");

        messages.push(json!({"role": "assistant", "content": "Ran the tests."}));
        let report = compact_history(&client, &mut messages, 131_072, 0, 0).await.unwrap();
        assert!(report.contains("2 established facts (+1, -1)"), "{report}");
        let text = messages[1]["content"].as_str().unwrap().to_string();
        assert!(text.contains("[1] mio 1.x renamed `poll_timeout` to `poll`\n[2] the tests need --test-threads=1"), "{text}");
        assert!(!text.contains("0.0.0.0"), "{text}");
        // The task is still the task, not the task with the facts glued on.
        assert!(text.starts_with("The task, as it was given:\n\nTHE TASK: a chat server\n\nEstablished facts"), "{text}");

        // A compactor that says nothing about facts leaves them as they were.
        messages.push(json!({"role": "assistant", "content": "Fixed."}));
        compact_history(&client, &mut messages, 131_072, 0, 0).await.unwrap();
        let text = messages[1]["content"].as_str().unwrap();
        assert!(text.contains("[1] mio") && text.contains("[2] the tests need"), "{text}");
        assert!(text.contains("Current state: all pass"), "{text}");
    }

    /// The notes as small models actually format them: markdown headings, numbered and
    /// wrapped facts, a placeholder for "nothing new", obsolete numbers in brackets.
    #[test]
    fn the_notes_are_taken_apart_however_they_are_marked_up() {
        let notes = "**Task:** a server\n## Done\n- Done with the parser\n**Established facts:**\n\
                     1. a fact that\n   wraps\n* another one\n- [2] a kept fact repeated\n\
                     ## Obsolete\n[3], 5\n**Next steps:** go";
        let split = super::compact::split_notes_for_test(notes);
        assert_eq!(split.0, ["a fact that wraps", "another one", "a kept fact repeated"]);
        assert_eq!(split.1, [3, 5]);
        assert!(split.2.contains("- Done with the parser") && split.2.contains("Next steps:** go"), "{}", split.2);
        assert!(!split.2.contains("another one"), "{}", split.2);

        let none = super::compact::split_notes_for_test("Task: x\nEstablished: none\nObsolete: none\nNext step: y");
        assert!(none.0.is_empty() && none.1.is_empty(), "{:?}", none.0);

        // Both as a 9B model writes them: a placeholder dressed as a fact, and bullets quoted
        // whole. A fact that merely starts with the letters stays.
        let live = super::compact::split_notes_for_test(
            "Established:\n- none new this session — [1]–[48] already cover it\n\
             \"- repl.rs /bg lists jobs as id [status] command\"\n- nonexistent paths are refused\n\
             - no newline is added after the last line\n- \"- `;` does not chain commands in cmd\"",
        );
        assert_eq!(
            live.0,
            [
                "repl.rs /bg lists jobs as id [status] command",
                "nonexistent paths are refused",
                "no newline is added after the last line",
                "`;` does not chain commands in cmd"
            ]
        );
    }


    // A completion whose content is built at runtime. `serve_once` wants a `&'static str`
    // because it answers from a spawned task, and a test body long enough to be worth
    // measuring is not worth writing out as a literal.
    fn reply(content: &str) -> &'static str {
        let body = json!({"choices": [{"message": {"role": "assistant", "content": content}}]});
        Box::leak(body.to_string().into_boxed_str())
    }

    // A reply carrying `chars` characters of chain of thought, as the assembler would build it.
    // Words rather than filler: a compression is checked against the trace's vocabulary, and a
    // trace of one repeated letter has none for a summary to share.
    fn thought(chars: usize) -> serde_json::Value {
        json!({
            "role": "assistant",
            "content": "Done.",
            "reasoning_content": thinking(chars),
        })
    }

    fn thinking(chars: usize) -> String {
        "Tried the regex path first, but it was too slow on long inputs, so the parser has to be          written by hand. "
            .chars()
            .cycle()
            .take(chars)
            .collect()
    }



    #[tokio::test]
    async fn keep_leaves_the_chain_of_thought_where_it_is() {
        let url = serve_once("{}", "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        let mut message = thought(8_000);
        let note = apply_reasoning(&client, &mut message, Reasoning::Keep, 800).await;

        // The default must not touch the message at all — no request, no rewrite.
        assert!(note.is_none());
        assert_eq!(message["reasoning_content"].as_str().unwrap().len(), 8_000);
    }


    #[tokio::test]
    async fn drop_removes_the_field_rather_than_emptying_it() {
        let url = serve_once("{}", "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        let mut message = thought(8_000);
        let note = apply_reasoning(&client, &mut message, Reasoning::Drop, 800).await;

        // Removed outright: an empty string is still a key the chat template will read and
        // render as an empty thought, which is not the same as never having sent one.
        assert!(message.get("reasoning_content").is_none());
        assert_eq!(message["content"], "Done.");
        // 8000 chars at four to the token, reported so /context can total it up.
        assert_eq!(note, Some(ReasoningOutcome::Dropped { tokens: 2_000 }));
    }


    #[tokio::test]
    async fn compress_ignores_a_thought_too_short_to_be_worth_a_round_trip() {
        let body = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"summary\"}}]}";
        let url = serve_once(body, "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        // 400 chars is ~100 estimated tokens, well under the threshold.
        let mut message = thought(400);
        let note = apply_reasoning(&client, &mut message, Reasoning::Compress, 800).await;

        assert!(note.is_none());
        assert_eq!(message["reasoning_content"].as_str().unwrap().len(), 400);
    }


    #[tokio::test]
    async fn compress_replaces_a_long_thought_and_strips_the_compressors_own_thinking() {
        // The compressor is the same model, so it may think about the summary before
        // writing it. Storing that instead of the summary would defeat the whole exercise.
        let body = concat!(
            "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":",
            "\"<think>What matters here?</think>Tried the regex path, too slow.\"}}]}"
        );
        // Capturing rather than `serve_once`: a request this size is not drained by the
        // one-shot server, and a socket closed over an unread body is an RST on Windows —
        // which the client reports as a failed compression rather than as a bad fixture.
        let (url, sent) = serve_once_capturing(body, "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        let mut message = thought(8_000);
        let note = apply_reasoning(&client, &mut message, Reasoning::Compress, 800).await;

        // The trace itself is what the compressor was asked about, not a summary of the
        // conversation around it: this request has no history in it at all.
        let sent = sent.lock().unwrap().clone();
        assert!(sent.contains(&thinking(300)), "the trace was not sent");
        // Inside the tags the prompt names, so it cannot be taken for part of the instruction.
        // (The body is JSON, so the newline arrives escaped.)
        assert!(sent.contains(r"<trace>\nTried the regex path"), "the trace was not in its tags");

        let stored = message["reasoning_content"].as_str().unwrap();
        assert_eq!(stored, "Tried the regex path, too slow.");
        assert!(!stored.contains("What matters here"));
        // The content of the reply is untouched — only the thinking is rewritten.
        assert_eq!(message["content"], "Done.");
        // Both figures come back, not a sentence: the transcript line and the session
        // totals want different things out of the same result.
        let before = crate::session::estimate_reasoning_tokens(&thinking(8_000));
        let after = crate::session::estimate_reasoning_tokens("Tried the regex path, too slow.");
        assert_eq!(note, Some(ReasoningOutcome::Compressed { before, after }));
    }


    #[tokio::test]
    async fn a_failed_compression_keeps_the_original_thought() {
        // Nothing listening: the request cannot succeed. Losing a chain of thought to a
        // summarizer that fell over would be a worse outcome than the tokens it saves.
        let client = crate::LMStudioClient::new(
            "http://127.0.0.1:1".to_string(),
            "m".to_string(),
            None,
        );

        let mut message = thought(8_000);
        let note = apply_reasoning(&client, &mut message, Reasoning::Compress, 800).await;

        assert!(note.is_none());
        assert_eq!(message["reasoning_content"].as_str().unwrap().len(), 8_000);
    }


    // The trace and the reply of the compression that went wrong, cut down: the compressor took
    // the trace for part of its instruction and refused, and the refusal was stored as thinking.
    const REFUSED_TRACE: &str = "Now I have all the API details. Let me also verify HKDF 0.13 API         quickly, and confirm getrandom 0.4 fill API.

HKDF 0.13: `Hkdf::<Sha256>::new(Some(salt),         ikm)`, `.expand(info, &mut okm)`. Also `.prk()`.

getrandom 0.4: `getrandom::fill(&mut buf)`         returns Result. Let me verify quickly but I'm fairly confident. Actually getrandom 0.4 API —         `getrandom::fill` exists. Let me just write the code and let cargo check tell me.

Now,         design decisions to finalize:

**Keygen**: Ed25519 identity key. Secret stored as raw 32         bytes (seed). Public key = verifying_key. The binary writes secret key file — I'll store the         32-byte seed in the file. Then `--key <file>` reads 32 bytes and constructs         SigningKey::from_bytes. That's clean.

Wait — \"prints the public key in hex\". So keygen         prints pubkey hex. Good.

**Node**:
- `new(identity: SigningKey, trusted:         HashSet<VerifyingKey>, listen_addr: SocketAddr) -> Node`
- The task says a node is created         from those two plus a listen address. Should Node own the SigningKey? Yes.";
    const REFUSAL: &str = "There's no prior chain of thought here to condense — this is the first         turn in the conversation, so nothing preceded it for me to shorten. I'm not going to invent         a reasoning trace (e.g., about an Ed25519/X25519 P2P handshake) and rewrite that as if it         were mine; there's no such text supplied. If you paste the actual trace you want         shortened, I'll compress it per your rules.";

    #[test]
    fn a_refusal_is_not_a_summary_and_a_summary_is() {
        assert!(!reads_as_a_summary(REFUSED_TRACE, REFUSAL));
        let summary = "I'll store the identity as the raw 32-byte seed and rebuild it with             SigningKey::from_bytes; keygen prints the verifying key in hex. HKDF 0.13 is             Hkdf::<Sha256>::new(Some(salt), ikm) then expand, and getrandom 0.4 is getrandom::fill,             which cargo check will confirm. Node owns the SigningKey, the trusted HashSet and the             listen address.";
        assert!(reads_as_a_summary(REFUSED_TRACE, summary));
        // Too short to judge either way: let through, the length guard has already seen it.
        assert!(reads_as_a_summary(REFUSED_TRACE, "Going with raw seeds."));
    }

    #[tokio::test]
    async fn a_compression_that_is_not_a_summary_keeps_the_original_thought() {
        let (url, _sent) = serve_once_capturing(reply(REFUSAL), "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        let mut message = json!({"role": "assistant", "content": "Done.", "reasoning_content": REFUSED_TRACE});
        let note = apply_reasoning(&client, &mut message, Reasoning::Compress, 100).await;

        assert!(note.is_none());
        assert_eq!(message["reasoning_content"], REFUSED_TRACE);
    }

    #[tokio::test]
    async fn a_compression_that_grew_the_thought_is_rejected() {
        // Small models do expand rather than compress when the trace is terse. The
        // substitution is only worth making when it actually shrinks something, and the
        // model's own words are the better fallback when it does not.
        let (url, _sent) = serve_once_capturing(
            reply(&"much longer than the original ".repeat(200)),
            "application/json",
        )
        .await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        let mut message = thought(4_000);
        let note = apply_reasoning(&client, &mut message, Reasoning::Compress, 800).await;

        assert!(note.is_none());
        assert_eq!(message["reasoning_content"].as_str().unwrap().len(), 4_000);
    }


    #[tokio::test]
    async fn a_reply_with_no_thinking_is_left_alone_under_every_policy() {
        let url = serve_once("{}", "application/json").await;
        let client = crate::LMStudioClient::new(url, "m".to_string(), None);

        // A non-thinking model, and the empty-string case a server can send instead.
        for mut message in [
            json!({"role": "assistant", "content": "Done."}),
            json!({"role": "assistant", "content": "Done.", "reasoning_content": "   "}),
        ] {
            for policy in [Reasoning::Keep, Reasoning::Compress, Reasoning::Drop] {
                let note = apply_reasoning(&client, &mut message, policy, 800).await;
                assert!(note.is_none(), "{:?} acted on a reply with no thinking", policy);
            }
            assert_eq!(message["content"], "Done.");
        }
    }


    #[test]
    fn the_session_total_counts_compressions_and_ignores_drops() {
        let mut stats = ReasoningStats::default();
        assert_eq!(stats.turns, 0);
        assert_eq!(stats.saved(), 0);

        stats.record(ReasoningOutcome::Compressed { before: 1_200, after: 300 });
        stats.record(ReasoningOutcome::Compressed { before: 800, after: 100 });

        // Dropping is not compression and must not inflate the figure /context reports —
        // the question that line answers is whether the extra request is paying for
        // itself, and a drop costs no request.
        stats.record(ReasoningOutcome::Dropped { tokens: 5_000 });

        assert_eq!(stats.turns, 2);
        assert_eq!(stats.before, 2_000);
        assert_eq!(stats.after, 400);
        assert_eq!(stats.saved(), 1_600);
    }


    #[test]
    fn only_a_compression_over_the_threshold_counts_as_work() {
        // What the activity bar is gated on. It has to agree with what `apply_reasoning`
        // then actually does, or the bar announces a request that never goes out — or
        // worse, a compression runs with no bar and a frozen input box.
        let long = thought(8_000);
        let short = thought(400);
        let none = json!({"role": "assistant", "content": "Done."});

        assert!(reasoning_needs_a_request(&long, Reasoning::Compress, 800));
        assert!(!reasoning_needs_a_request(&short, Reasoning::Compress, 800));
        assert!(!reasoning_needs_a_request(&none, Reasoning::Compress, 800));

        // Neither of the other two ever reaches the server.
        for policy in [Reasoning::Keep, Reasoning::Drop] {
            assert!(!reasoning_needs_a_request(&long, policy, 800));
        }

        // Exactly at the threshold is over it, the same comparison the compressor makes.
        assert!(reasoning_needs_a_request(&thought(3_200), Reasoning::Compress, 800));
    }


    #[test]
    fn reasoning_names_parse_the_way_the_config_file_spells_them() {
        assert_eq!(Reasoning::parse("keep"), Some(Reasoning::Keep));
        assert_eq!(Reasoning::parse(" Compress "), Some(Reasoning::Compress));
        assert_eq!(Reasoning::parse("DROP"), Some(Reasoning::Drop));
        assert_eq!(Reasoning::parse("compact"), None);

        // /reasoning prints these back and the config file reads them, so the two
        // spellings have to stay the same string.
        assert_eq!(Reasoning::Compress.to_string(), "compress");
    }


    #[test]
    fn sessions_round_trip_without_the_stale_system_prompt() {
        use crate::session::{load_session, save_session};
        use crate::tools::TodoItem;

        let dir = scratch("anchor4", "").parent().unwrap().to_path_buf();
        let path = dir.join("session.json");
        let _ = std::fs::remove_file(&path);

        let messages = vec![
            json!({"role": "system", "content": "system prompt from LAST time"}),
            json!({"role": "user", "content": "fix the parser"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "edit", "arguments": "{}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "done"}),
            json!({"role": "assistant", "content": "Fixed."}),
        ];
        let todos = vec![TodoItem {
            task: "run tests".to_string(),
            status: "pending".to_string(),
        }];

        save_session(&path, &messages, "some-model", &todos, &[]).unwrap();
        let restored = load_session(&path).unwrap();

        // The system prompt is rebuilt on load, so the saved one must not come back — it
        // carries the date, branch and git status from whenever the session was saved.
        assert_eq!(restored.messages.len(), messages.len() - 1);
        assert!(!restored
            .messages
            .iter()
            .any(|m| m["role"] == "system"));
        assert_eq!(restored.messages[0]["content"], "fix the parser");
        assert_eq!(restored.model, "some-model");
        assert_eq!(restored.todos.len(), 1);
        assert_eq!(restored.todos[0].task, "run tests");

        // Tool calls survive paired with their replies; an orphaned tool_call_id would make
        // the first request after resuming fail server-side.
        let call_ids: Vec<&str> = restored
            .messages
            .iter()
            .filter_map(|m| m.get("tool_calls").and_then(|c| c.as_array()))
            .flatten()
            .filter_map(|c| c["id"].as_str())
            .collect();
        for id in call_ids {
            assert!(
                restored
                    .messages
                    .iter()
                    .any(|m| m["role"] == "tool" && m["tool_call_id"] == id),
                "tool_call {} came back with no reply",
                id
            );
        }

        // A future format is declined rather than misread as this one.
        let mut raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        raw["version"] = json!(crate::session::SESSION_FORMAT_VERSION + 1);
        std::fs::write(&path, raw.to_string()).unwrap();
        assert!(load_session(&path).is_err());

        // So is a file that is not a session at all.
        std::fs::write(&path, "not json").unwrap();
        assert!(load_session(&path).is_err());

        let _ = std::fs::remove_file(&path);
    }


    #[test]
    fn typed_prompts_are_saved_beside_the_history_and_optional_on_load() {
        use crate::session::{load_session, save_session, Prompt};
        let dir = crate::testutil::TempDir::new("session-prompts");
        let path = dir.join("conversation.json");
        let messages = vec![
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": "# Skill: review\n..."}),
        ];
        let prompts = vec![
            Prompt { at: 0, text: "/review".to_string() },
            // Past the end of the history (a turn undone, say): not saved.
            Prompt { at: 5, text: "gone".to_string() },
        ];
        save_session(&path, &messages, "m", &[], &prompts).unwrap();
        assert_eq!(load_session(&path).unwrap().prompts, Some(vec![Prompt { at: 0, text: "/review".to_string() }]));

        // A session written before prompts were kept loads with none.
        let mut raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        raw.as_object_mut().unwrap().remove("prompts");
        std::fs::write(&path, raw.to_string()).unwrap();
        assert_eq!(load_session(&path).unwrap().prompts, None);
    }

    #[test]
    fn prompts_follow_their_messages_through_a_compaction() {
        use crate::session::{prompts_after, Prompt};
        let user = |text: &str| json!({"role": "user", "content": text});
        let assistant = json!({"role": "assistant", "content": "ok"});
        let prompts = || vec![
            Prompt { at: 0, text: "first".to_string() },
            Prompt { at: 2, text: "second".to_string() },
            Prompt { at: 4, text: "third".to_string() },
            Prompt { at: 6, text: "past the end".to_string() },
        ];
        // Six messages before; the last three kept after the notes, so "third" moved from 4 to 2
        // and the other two went into the notes.
        let history = vec![user("notes"), assistant.clone(), user("third"), assistant.clone()];
        assert_eq!(prompts_after(prompts(), 6, &history), vec![Prompt { at: 2, text: "third".to_string() }]);
        // No rounds kept: the notes and the assistant's reply to them, which no prompt lands on.
        assert!(prompts_after(prompts(), 6, &[user("notes"), assistant.clone()]).is_empty());
        assert!(prompts_after(prompts(), 5, &[user("notes"), assistant]).is_empty());
    }

    #[test]
    fn the_prompts_of_an_old_conversation_are_read_back_from_its_history() {
        use crate::session::{prompts_for, Prompt};
        use crate::skills::{HEADING, INVOKED_WITH};
        let history = vec![
            json!({"role": "user", "content": format!("{}review\n\n{}src/main.rs\n\n---\n\nbody", HEADING, INVOKED_WITH)}),
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url"}]}),
            json!({"role": "user", "content": format!("{}init\n\nbody", HEADING)}),
            json!({"role": "user", "content": "Notes from the conversation so far:\n\nGoal: x"}),
        ];
        assert_eq!(
            prompts_for(&history),
            vec![
                Prompt { at: 0, text: "/review src/main.rs".to_string() },
                Prompt { at: 2, text: "look\n[an image]".to_string() },
                Prompt { at: 3, text: "/init".to_string() },
            ]
        );
    }

    #[test]
    fn session_paths_are_per_directory() {
        use crate::session::session_file_path_for;
        use std::path::Path;

        // Two different working directories must not share one saved conversation.
        let a = session_file_path_for(Path::new("/projects/alpha"))
            .expect("a home directory is set in tests");
        let b = session_file_path_for(Path::new("/projects/beta")).unwrap();
        assert_ne!(a, b);

        // Same directory, same file, every time — otherwise --resume would never find it.
        assert_eq!(a, session_file_path_for(Path::new("/projects/alpha")).unwrap());

        // Projects sharing a final component still get separate files: the name is only for
        // legibility, the hash is what distinguishes them.
        let one = session_file_path_for(Path::new("/work/one/src")).unwrap();
        let two = session_file_path_for(Path::new("/work/two/src")).unwrap();
        assert_ne!(one, two);
        assert!(one.file_name().unwrap().to_string_lossy().starts_with("src-"));

        assert!(a.extension().is_some_and(|e| e == "json"));
    }

    #[test]
    fn the_session_hash_is_fixed_rather_than_whatever_the_toolchain_hashes_to() {
        use super::path_digest;
        use std::path::Path;

        // Pinned, because the point is that no release may change it: a different value
        // here is every user's `--resume` finding nothing. FNV-1a's own published value
        // for the empty input is the offset basis.
        assert_eq!(path_digest(Path::new("")), 0xcbf2_9ce4_8422_2325);
        assert_eq!(path_digest(Path::new("a")), 0xaf63_dc4c_8601_ec8c);

        // One directory spelled in two cases is one directory on Windows.
        if cfg!(windows) {
            assert_eq!(path_digest(Path::new(r"E:\Proj")), path_digest(Path::new(r"e:\proj")));
        }
    }

    #[test]
    fn a_session_under_the_old_hash_is_moved_to_the_new_name() {
        use super::{adopt_legacy_session, session_label};
        use std::hash::{Hash, Hasher};

        let dir = scratch("legacy-session", "").parent().unwrap().to_path_buf();
        let cwd = dir.join("project");
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        cwd.hash(&mut hasher);
        let legacy = dir.join(format!("{}-{:016x}.json", session_label(&cwd), hasher.finish()));
        let current = dir.join("project-current.json");
        let _ = std::fs::remove_file(&current);
        std::fs::write(&legacy, "{}").unwrap();

        adopt_legacy_session(&cwd, &current);
        assert!(current.exists());
        assert!(!legacy.exists());

        // A session already under the new name is never replaced by an old one.
        std::fs::write(&legacy, "old").unwrap();
        std::fs::write(&current, "new").unwrap();
        adopt_legacy_session(&cwd, &current);
        assert_eq!(std::fs::read_to_string(&current).unwrap(), "new");
        let _ = std::fs::remove_file(&legacy);
        let _ = std::fs::remove_file(&current);
    }

    // Saves `messages` as a session written before the prompts were kept, so its prompts are
    // read back from the history, with the file's time `age` seconds ago, so the order is not
    // up to the clock.
    fn saved_as_before_prompts(path: &std::path::Path, messages: &[Value], age: u64) {
        save_session(path, messages, "m", &[], &[]).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        v.as_object_mut().unwrap().remove("prompts");
        std::fs::write(path, v.to_string()).unwrap();
        let then = std::time::SystemTime::now() - std::time::Duration::from_secs(age);
        std::fs::File::options().write(true).open(path).unwrap().set_modified(then).unwrap();
    }

    fn typed(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    #[test]
    fn conversations_list_newest_first_and_include_the_legacy_file() {
        let tmp = TempDir::new("conversations-list");
        let dir = tmp.subdir("legacy");
        let legacy = tmp.join("legacy.json");
        saved_as_before_prompts(&legacy, &[typed("old")], 400);
        saved_as_before_prompts(&dir.join("a.json"), &[typed("a")], 300);
        saved_as_before_prompts(&dir.join("b.json"), &[typed("b\n  two")], 100);
        saved_as_before_prompts(&dir.join("c.json"), &[typed("c")], 200);

        let (conversations, unreadable) = list_conversations_in(&legacy);
        let titles: Vec<&str> = conversations.iter().map(|c| c.first_prompt.as_str()).collect();
        assert_eq!(titles, ["b\n  two", "c", "a", "old"]);
        assert_eq!(conversations[3].path, legacy);
        assert_eq!(unreadable, 0);
    }

    #[test]
    fn the_legacy_file_is_not_listed_beside_the_conversation_it_went_on_in() {
        let tmp = TempDir::new("conversations-continued");
        let dir = tmp.subdir("legacy");
        let legacy = tmp.join("legacy.json");
        saved_as_before_prompts(&legacy, &[typed("old")], 200);
        saved_as_before_prompts(&dir.join("a.json"), &[typed("old"), json!({"role": "assistant", "content": "ok"})], 100);
        let (conversations, _) = list_conversations_in(&legacy);
        assert_eq!(conversations.len(), 1);
        assert_eq!(conversations[0].path, dir.join("a.json"));
    }

    #[test]
    fn a_conversation_titled_by_its_text_parts_when_images_were_pasted() {
        let tmp = TempDir::new("conversations-parts");
        let dir = tmp.subdir("conversations");
        let parts = json!([
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:x"}},
            {"type": "text", "text": "here"},
        ]);
        let message = json!({"role": "user", "content": parts});
        let path = dir.join("a.json");
        saved_as_before_prompts(&path, std::slice::from_ref(&message), 0);
        let (conversations, _) = list_conversations_in(&tmp.join("conversations.json"));
        assert_eq!(conversations[0].first_prompt, "look\n[an image]\nhere");

        // A conversation that kept its prompts is titled by what was typed, and counts only those.
        let prompts = [Prompt { at: 0, text: "look at @shot.png".to_string() }];
        save_session(&path, &[message, json!({"role": "assistant", "content": "ok"})], "m", &[], &prompts).unwrap();
        let (conversations, _) = list_conversations_in(&tmp.join("conversations.json"));
        assert_eq!((conversations[0].first_prompt.as_str(), conversations[0].prompt_count), ("look at @shot.png", 1));
    }

    #[test]
    fn a_compacted_conversation_is_titled_by_its_task() {
        let tmp = TempDir::new("conversations-compacted");
        let dir = tmp.subdir("conversations");
        let notes = typed("The task, as it was given:\n\nfix the build\n\nNotes from the conversation so far:\n\nGoal: x");
        saved_as_before_prompts(&dir.join("a.json"), &[notes, json!({"role": "assistant", "content": "ok"})], 0);
        let (conversations, _) = list_conversations_in(&tmp.join("conversations.json"));
        assert_eq!((conversations[0].first_prompt.as_str(), conversations[0].prompt_count), ("fix the build", 1));
    }

    #[test]
    fn unreadable_conversations_are_counted_and_not_listed() {
        let tmp = TempDir::new("conversations-bad");
        let dir = tmp.subdir("conversations");
        std::fs::write(dir.join("bad.json"), "not json").unwrap();
        std::fs::write(
            dir.join("v2.json"),
            r#"{"version":2,"cwd":"","model":"m","saved_at":"2026-01-01T00:00:00+00:00","messages":[]}"#,
        )
        .unwrap();
        let (conversations, unreadable) = list_conversations_in(&tmp.join("conversations.json"));
        assert!(conversations.is_empty());
        assert_eq!(unreadable, 2);
    }

    #[test]
    fn conversation_files_are_the_folder_s_json_files_and_the_legacy_file() {
        let tmp = TempDir::new("conversation-files");
        let dir = tmp.subdir("proj");
        let legacy = tmp.join("proj.json");
        std::fs::write(dir.join("a.json"), "{}").unwrap();
        std::fs::write(dir.join("a.json.tmp"), "").unwrap();
        assert_eq!(conversation_files_in(&legacy), [dir.join("a.json")]);
        std::fs::write(&legacy, "{}").unwrap();
        assert_eq!(conversation_files_in(&legacy), [dir.join("a.json"), legacy]);
    }

    #[test]
    fn two_conversations_in_one_second_get_different_names() {
        let tmp = TempDir::new("conversations-names");
        let t = chrono::Local::now();
        let first = new_conversation_path_in(tmp.path(), t);
        std::fs::write(&first, "{}").unwrap();
        let second = new_conversation_path_in(tmp.path(), t);
        assert_ne!(first, second);
        assert!(second.to_string_lossy().ends_with("-2.json"));
    }

    #[test]
    fn a_session_that_cannot_be_written_says_so() {
        use crate::session::save_session;

        // A directory where the file should be: the rename cannot replace it.
        let dir = scratch("unsaveable", "").parent().unwrap().join("unsaveable-session.json");
        std::fs::create_dir_all(&dir).unwrap();
        let messages = vec![json!({"role": "user", "content": "hi"})];
        assert!(save_session(&dir, &messages, "m", &[], &[]).is_err());
        // …and leaves no temporary behind.
        let leftovers = std::fs::read_dir(dir.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("unsaveable-session.json."))
            .count();
        assert_eq!(leftovers, 0);
        let _ = std::fs::remove_dir(&dir);
    }
}
