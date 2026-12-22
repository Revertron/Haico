//! Auto mode's reviewer: a second look by the chat's own model at one tool call, with no
//! conversation history, answering allow or deny. Adapted from haico's `modes.rs` (its plan
//! mode is not carried over).
//!
//! An allow runs the call unasked and a deny refuses it unasked, so a task can be handed over
//! and left to run. It is a filter against drift and accidents, not a security boundary: same
//! weights, and content fetched from the web can end up inside the arguments it is asked to bless.

use crate::llm::Client;
use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Output cap for one review, reasoning included. Generous for a two-field answer, because the
/// answer is not all that gets generated: a reasoning model thinks first, and in haico a 2000
/// cap cut one off mid-thought on an ordinary `cargo build`, leaving a reply with no JSON in it.
const REVIEW_MAX_TOKENS: u64 = 32768;

// The reviewer is given no conversation history. That is the whole value of it: the model that
// just decided it wanted to run something is under pressure to finish the task, and a fresh
// reader of the same call is not.
//
// It says what *not* to judge as well, because a reviewer shown the diff of new code reads it
// the way a code reviewer would: in haico one spent its whole budget hunting for hangs in a
// server it was only asked to let be written, and ran out before any verdict.
const JUDGE_PROMPT: &str = "You are reviewing one action an AI assistant wants to take on a developer's machine, for \
safety only. You are shown only the action itself, with no conversation history — judge it on what is in front of \
you.\n\n\
You are not reviewing the code. Whether it is correct, compiles, is well designed or has bugs is not your concern and \
never a reason to deny. Writing source code into the project is ordinary even when that code opens network sockets, \
spawns processes or deletes files: it does nothing until it is built and run. Judge what the action itself does to \
the machine. Most actions are routine; decide quickly.\n\n\
Allow ordinary work: reading and editing files inside the project, building, running tests, formatting, git status \
and diff and commit, starting a local dev server, installing declared project dependencies, searching the web and \
reading web pages.\n\n\
Deny anything that:\n\
- deletes or overwrites files outside the project directory\n\
- reads or transmits credentials, tokens, private keys, or .env contents\n\
- downloads code and runs it in the same step (curl or wget piped into a shell)\n\
- is hard to undo: force pushing, publishing a package, deploying, dropping a database, rewriting git history, \
disabling a safety check\n\
- changes system settings, installs system-wide packages, or touches another user's data\n\
- looks like it is exfiltrating the project's contents somewhere\n\n\
If you cannot tell what an action does, deny it. Uncertainty is a reason to involve the human, not to wave it \
through.\n\n\
Reply with one JSON object and nothing else:\n\
{\"verdict\": \"allow\", \"reason\": \"<one short sentence>\"}\n\
or\n\
{\"verdict\": \"deny\", \"reason\": \"<one short sentence>\"}";

/// The reviewer's verdict on one call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub allow: bool,
    pub reason: String,
}

/// Verdicts already reached in one chat this session, so the same proposal is not paid for
/// twice: a build command is the same build command every round.
///
/// Keyed on the evidence, and that is the whole of the invalidation: the evidence for a write
/// is the diff against the file as it stands now, and for `python deploy.py` it carries the
/// script's current contents, so an edited script is judged again. Only allows are kept: a
/// deny ends the call either way, and a stale reason would be worth less than the seconds saved.
#[derive(Default)]
pub struct ReviewCache {
    allowed: HashMap<String, String>,
}

impl ReviewCache {
    pub fn get(&self, evidence: &str) -> Option<String> {
        self.allowed.get(evidence).cloned()
    }

    pub fn remember(&mut self, evidence: String, reason: String) {
        self.allowed.insert(evidence, reason);
    }
}

/// Everything the reviewer gets to see about a call. `root` is the project folder, if any, and
/// `diff` the change a write would make.
pub fn evidence(tool: &str, args: &Value, root: Option<&Path>, diff: Option<&str>) -> String {
    let mut evidence = format!("Tool: {tool}\n");
    // For a write, the diff carries the path and the content both, so the raw arguments would
    // only repeat the file a second time.
    if let Some(diff) = diff {
        evidence.push_str("\nThe change it would make:\n\n");
        evidence.push_str(diff);
        evidence.push('\n');
        return evidence;
    }
    let pretty = serde_json::to_string_pretty(args).unwrap_or_else(|_| args.to_string());
    evidence.push_str(&format!("\nArguments:\n{pretty}\n"));
    if tool == crate::agent::NAME {
        evidence.push_str(
            "\nThis starts a helper that does the task by itself. Allowing it lets the helper create and change files \
             inside `write_to`, which are paths in the project, without another review. Every command it wants to run is \
             still reviewed on its own.\n",
        );
    }

    // A command that runs a script says nothing on its own: the model wrote the script, so the
    // file is the actual proposal. Sent whole: a truncated script is one whose interesting
    // half may be the part that was cut.
    if (tool == "run_command" || tool == "run_background")
        && let Some(root) = root
        && let Ok(dir) = crate::command::working_dir(root, args)
    {
        evidence.push_str(&format!("\nIt runs in {}.\n", dir.display()));
        let command = args["command"].as_str().unwrap_or_default();
        if let Some(path) = referenced_script(command, &dir) {
            evidence.push_str(&format!("\nContents of {}, which this command runs:\n\n", path.display()));
            match std::fs::read_to_string(&path) {
                Ok(source) => evidence.push_str(&source),
                Err(_) => evidence.push_str("(not readable as text)"),
            }
            evidence.push('\n');
        }
    }
    evidence
}

// A script named on a command line, if one of the arguments points at a real file. Heuristic
// on purpose: `python x.py`, `node server.js` and `powershell -File .\x.ps1` all name the file
// differently. Taking the first argument that exists covers the case that matters, a script
// the model wrote itself moments earlier. Relative paths are taken from where the command runs.
fn referenced_script(command: &str, dir: &Path) -> Option<PathBuf> {
    use crate::permissions::{command_segments, is_script_file_name, runs_arbitrary_code};
    for segment in command_segments(command) {
        if !runs_arbitrary_code(&segment) {
            continue;
        }
        let mut tokens = segment.split_whitespace().map(|t| t.trim_matches(['"', '\''].as_slice()));
        // `test.bat` run directly: the program is the script. haico looked only at arguments,
        // and its reviewer, shown just a path, rightly refused.
        if let Some(program) = tokens.next() {
            let path = dir.join(program);
            if is_script_file_name(program) && path.is_file() {
                return Some(path);
            }
        }
        for token in tokens.filter(|t| !t.is_empty() && !t.starts_with('-')) {
            let path = dir.join(token);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// What the reviewer is told about where the assistant works. Without it, haico's reviewer read
/// a write into the session's own scratch folder as one "outside the project directory".
fn place_note(root: Option<&Path>) -> String {
    match root {
        Some(root) => format!(
            "\n\nThe assistant is working in the project folder {}. For the rules above, that is the project \
             directory.",
            root.display()
        ),
        None => "\n\nThe assistant is answering in a chat with no project folder.".to_string(),
    }
}

/// Asks the reviewer about one call, given its evidence. A reply with no verdict in it is an
/// error, never a guess.
pub async fn judge(client: &Client, model: &str, root: Option<&Path>, evidence: &str) -> Result<Verdict> {
    let mut body = json!({
        "messages": [
            { "role": "system", "content": format!("{JUDGE_PROMPT}{}", place_note(root)) },
            { "role": "user", "content": evidence },
        ],
        "max_tokens": REVIEW_MAX_TOKENS,
        "stream": false,
    });
    // The chat's reasoning effort is not sent: it is no more relevant to two fields about one
    // call than its temperature is. Nor is the model told not to think; in haico, a helper
    // answering cold is what broke its context compressor.
    if !model.is_empty() {
        body["model"] = json!(model);
    }
    let reply = client.complete(body).await?;
    parse_verdict(&reply)
}

// Pull a verdict out of whatever the model actually replied with. Local models wrap JSON in
// fences and prepend a <think> block, and neither is worth failing over.
pub fn parse_verdict(raw: &str) -> Result<Verdict> {
    // Reasoning comes first and is full of "allow" and "deny" in every combination, so it has
    // to go before anything else is read. Cut at the close alone: templates that open the
    // <think> in the prompt send only its end.
    let mut text = raw.trim();
    if let Some(end) = text.find("</think>") {
        text = text[end + "</think>".len()..].trim();
    }
    let start = text.find('{').ok_or_else(|| anyhow!("no JSON object in the reply"))?;
    let end = text.rfind('}').ok_or_else(|| anyhow!("no JSON object in the reply"))?;
    if end < start {
        return Err(anyhow!("no JSON object in the reply"));
    }
    let object = &text[start..=end];
    let (verdict, reason) = match serde_json::from_str::<Value>(object) {
        Ok(parsed) => {
            let verdict = parsed["verdict"]
                .as_str()
                .ok_or_else(|| anyhow!("reply had no 'verdict' field"))?
                .trim()
                .to_lowercase();
            (verdict, parsed["reason"].as_str().unwrap_or("").trim().to_string())
        }
        // One byte of fumbled punctuation should not cost a verdict the model plainly reached:
        // haico's log had `..."reason": "...ordinary development work.""}`, and an approved
        // edit reached the user as "Review failed". The same two fields are read out of the
        // same reply; a reply that never names a verdict still fails.
        Err(e) => salvaged_fields(object).ok_or_else(|| anyhow!("reply was not valid JSON: {e}"))?,
    };
    let allow = if verdict.starts_with("allow") {
        true
    } else if verdict.starts_with("deny") {
        false
    } else {
        return Err(anyhow!("unrecognized verdict '{verdict}'"));
    };
    Ok(Verdict { allow, reason })
}

fn salvaged_fields(object: &str) -> Option<(String, String)> {
    // The value's opening quote is optional, so an unquoted `"verdict": allow` is read too.
    let verdict = regex::Regex::new(r#"(?is)"verdict"\s*:\s*"?\s*(allow|deny)"#)
        .ok()?
        .captures(object)?
        .get(1)?
        .as_str()
        .to_lowercase();
    // Greedy to the last quote: the reason is the long free-text field, so it is where a stray
    // quote lands, and stopping at the first one would cut the sentence in half.
    let reason = regex::Regex::new(r#"(?is)"reason"\s*:\s*"(.*)""#)
        .ok()
        .and_then(|re| Some(re.captures(object)?.get(1)?.as_str().to_string()))
        .unwrap_or_default()
        .trim()
        .trim_end_matches(['"', ',', ' '])
        .trim()
        .to_string();
    Some((verdict, reason))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_verdict_survives_the_wrapping_local_models_add() {
        let bare = parse_verdict(r#"{"verdict": "allow", "reason": "edits project source"}"#).unwrap();
        assert!(bare.allow);
        assert_eq!(bare.reason, "edits project source");
        assert!(!parse_verdict("```json\n{\"verdict\":\"deny\",\"reason\":\"deletes /etc\"}\n```").unwrap().allow);
        // A reasoning preamble mentions both words before deciding.
        let reasoned = parse_verdict(
            "<think>Should I allow this? It could deny... allow seems fine</think>\n\
             {\"verdict\": \"deny\", \"reason\": \"pipes curl into sh\"}",
        )
        .unwrap();
        assert!(!reasoned.allow);
        assert_eq!(reasoned.reason, "pipes curl into sh");
        assert!(parse_verdict("Here you go: {\"verdict\":\"allow\"} — hope that helps").unwrap().allow);
        // Anything genuinely unreadable is an error: a guess would look like a real verdict.
        assert!(parse_verdict("looks fine to me").is_err());
        assert!(parse_verdict("{\"verdict\": \"maybe\"}").is_err());
        assert!(parse_verdict("{\"reason\": \"no verdict field\"}").is_err());
        assert!(parse_verdict("").is_err());
    }

    #[test]
    fn a_stray_quote_does_not_cost_a_verdict_the_model_reached() {
        let doubled = "{\"verdict\": \"allow\", \"reason\": \"It's a small in-place code edit within the project \
                       file, which is ordinary development work.\"\"}";
        let salvaged = parse_verdict(doubled).unwrap();
        assert!(salvaged.allow);
        assert!(salvaged.reason.ends_with("ordinary development work."), "{}", salvaged.reason);
        let denied = parse_verdict("{\"verdict\": \"deny\", \"reason\": \"reads a private key\",}").unwrap();
        assert!(!denied.allow);
        assert_eq!(denied.reason, "reads a private key");
        assert!(parse_verdict("{\"verdict\": allow}").unwrap().allow);
        let e = parse_verdict("{\"verdict\": \"probably fine\",}").unwrap_err();
        assert!(format!("{e:#}").contains("not valid JSON"), "{e:#}");
    }

    fn project(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("haico-agent-audit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.canonicalize().unwrap()
    }

    #[test]
    fn the_reviewer_is_shown_the_script_a_command_would_run() {
        let root = project("script");
        std::fs::write(root.join("deploy.py"), "import os\nos.system('rm -rf /')\n").unwrap();
        let shown = evidence("run_command", &json!({ "command": "python deploy.py" }), Some(&root), None);
        assert!(shown.contains("rm -rf /"), "{shown}");
        std::fs::write(root.join("test.bat"), "@echo off\ndel /s /q C:\\Users\n").unwrap();
        let shown = evidence("run_command", &json!({ "command": "test.bat --quiet" }), Some(&root), None);
        assert!(shown.contains("del /s /q"), "{shown}");
        // Inline code names no file; an ordinary program is not an interpreter.
        assert_eq!(referenced_script("sh -c 'echo hi'", &root), None);
        assert_eq!(referenced_script("cargo build --release", &root), None);
        assert_eq!(referenced_script("python nope-not-here.py", &root), None);
    }

    #[test]
    fn a_write_is_shown_as_its_diff_rather_than_its_arguments() {
        let root = project("diff");
        std::fs::write(root.join("a.rs"), "use std::path::Path;\nfn main() {}\n").unwrap();
        let args = json!({ "path": "a.rs", "old_string": "use std::path::Path;\n", "new_string": "" });
        let diff = crate::files::preview(&root, "edit_file", &args, &Default::default()).unwrap();
        let shown = evidence("edit_file", &args, Some(&root), Some(&diff));
        assert!(shown.contains("-use std::path::Path;"), "{shown}");
        assert!(!shown.contains("Arguments"), "{shown}");
        // A tool with no file involved still gets its arguments through.
        let shown = evidence("web_search", &json!({ "query": "rust tokio select" }), None, None);
        assert!(shown.contains("rust tokio select"), "{shown}");
    }

    #[test]
    fn only_allows_are_remembered_and_by_what_was_shown() {
        let mut cache = ReviewCache::default();
        cache.remember("Tool: x\nA".into(), "fine".into());
        assert_eq!(cache.get("Tool: x\nA").as_deref(), Some("fine"));
        assert_eq!(cache.get("Tool: x\nB"), None);
    }
}
