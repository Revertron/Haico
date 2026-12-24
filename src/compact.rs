//! Making room in the context: the older part of a conversation is replaced, in what the model
//! is sent, by notes the model writes about it. The chat keeps every message and the user
//! still sees them all. Adapted from haico's `session/compact.rs`.

use crate::command::truncate_middle;
use crate::llm::Client;
use crate::markdown::split_think;
use crate::request;
use crate::store::{Chat, Compaction, Message, Role, ToolCall, frame_time, same_video, todo_lines, video_length};
use crate::turn::estimate_tokens;
use crate::video::{FRAME_TOKENS, whole_tokens};
use anyhow::{Result, bail};
use serde_json::{Value, json};

/// The share of the window the transcript may take, and the bytes a token is counted at: the
/// other half is for the prompt, the model's own thinking and the notes. Three bytes to a
/// token, since code and tool output have more tokens than prose.
const TRANSCRIPT_SHARE: f64 = 0.5;
const BYTES_PER_TOKEN: f64 = 3.0;
/// The newest messages are shown to the note taker in full, up to this share of the transcript,
/// and older ones briefly: the newest are the state the work goes on from.
const RECENT_SHARE: f64 = 0.5;
/// How much of one tool result each way of showing it keeps, cut in the middle.
const FULL_RESULT: usize = 6000;
const BRIEF_RESULT: usize = 400;
/// The newest steps that stay in the conversation as they were, if they fit in this share of
/// the limit: notes about the last build's errors are a poor stand-in for the errors.
const KEEP_STEPS: usize = 3;
const KEEP_SHARE: u64 = 4;
/// What they may take when nothing says how big the window is.
const KEEP_TOKENS: u64 = 8000;
/// Notes take a few hundred tokens themselves, so replacing less than this frees nothing.
const WORTH_IT: u64 = 1000;

// A record under fixed headings, and explicitly not a continuation: asked only for notes for
// whoever goes on, models in haico wrote the next message of the conversation instead, and the
// work stopped there.
const PROMPT: &str = "The transcript in the next message is a conversation between a user and an assistant that is \
about to be deleted. The notes you write are all that will remain of it, and the assistant will go on from them. Write \
them as a record, not as the conversation's next message: do not do the work, and do not write \"Let me\" or \"I will \
now\". Use these headings:\n\
Task: what the user asked for, with every requirement and constraint, word for word where the wording matters.\n\
Done: what has been done, found out or changed so far; in a project, file by file.\n\
Current state: where things stand: the result of the last build or test run with the errors still failing quoted \
exactly, and anything left half done.\n\
Established: what would be costly to find out again: causes of failures, approaches that did not work and why, quirks \
of the environment, facts and URLs from the web, decisions the user made. Not what the project's files contain: they \
can be read again.\n\
Next step: the one thing to do next, or \"none\" when everything asked for is done.\n\
Be specific: name files, functions, versions and error codes. Leave out tool output that no longer matters. Write in \
the language of the conversation.";

// After the transcript, so it is the last thing read: a transcript this regular was otherwise
// continued, tool calls and all.
const WRITE: &str = "Now write the notes on the conversation in the transcript above, under the headings Task, Done, \
Current state, Established and Next step. A record, not the next message; no tool calls.";
const NOT_NOTES: &str = "Your previous answer continued the transcript instead of recording it. Write the notes \
themselves, starting with the line \"Task:\".";

/// What an image is counted as. How many tokens one takes is the model's own business, by its size
/// or not; the server's count comes with the next reply.
const IMAGE_TOKENS: u64 = 1000;

/// What images take, by their names among the chat's; a video's frames are made smaller, and are not
/// sent when the model `watches` it whole.
pub fn image_tokens(images: &[String], watches: bool) -> u64 {
    let each = |shown: &[String]| match video_length(&shown[0]) {
        Some(ms) if watches => whole_tokens(ms),
        Some(_) => (shown.len() as u64 - 1) * FRAME_TOKENS,
        None if frame_time(&shown[0]).is_some() => shown.len() as u64 * FRAME_TOKENS,
        None => IMAGE_TOKENS,
    };
    images.chunk_by(|a, b| same_video(a, b)).map(each).sum()
}

/// A compaction to be made: the request for the notes, and the first message that stays.
#[derive(Debug)]
pub struct Plan {
    pub at: usize,
    pub body: Value,
}

/// How much of the history to replace, given the most tokens the conversation may take; None
/// when there is nothing worth replacing.
pub fn plan(chat: &Chat, limit: Option<u64>, window: Option<u64>) -> Option<Plan> {
    let start = chat.compactions.last().map_or(0, |c| c.at);
    let at = first_kept(chat, start, limit.map_or(KEEP_TOKENS, |l| l / KEEP_SHARE));
    let mut freed: u64 = chat.messages[start..at].iter().map(|m| tokens(chat, m)).sum();
    if let Some(question) = question_to_keep(chat, at) {
        freed = freed.saturating_sub(estimate_tokens(&question.content));
    }
    if freed < WORTH_IT {
        return None;
    }
    let budget = window.map(|w| (w as f64 * TRANSCRIPT_SHARE * BYTES_PER_TOKEN) as usize);
    let mut transcript = String::new();
    if let Some(last) = chat.compactions.last() {
        transcript.push_str(&format!("notes on what came before: {}\n\n", last.text));
    }
    transcript.push_str(&render(&chat.messages[start..at], budget));
    if let Some(budget) = budget {
        transcript = truncate_middle(&transcript, budget);
    }
    let mut body = request::model_fields(chat);
    body["messages"] = json!([
        { "role": "system", "content": PROMPT },
        { "role": "user", "content": format!("<transcript>\n{transcript}\n</transcript>\n\n{WRITE}") },
    ]);
    body["stream"] = json!(false);
    Some(Plan { at, body })
}

/// Has the model write the notes.
pub async fn write(client: &Client, mut body: Value) -> Result<String> {
    let mut notes = String::new();
    for attempt in 0..2 {
        if attempt > 0 {
            let request = body["messages"][1]["content"].as_str().unwrap_or_default().to_string();
            body["messages"][1]["content"] = json!(format!("{request}\n\n{NOT_NOTES}"));
        }
        let reply = match client.complete(body.clone()).await {
            Ok(reply) => reply,
            // Poor notes are still better than none at the edge of the window.
            Err(_) if !notes.is_empty() => break,
            Err(e) => return Err(e),
        };
        let answer = split_think(&reply).1.trim().to_string();
        if !answer.is_empty() {
            notes = answer;
        }
        if are_notes(&notes) {
            break;
        }
    }
    if notes.is_empty() {
        bail!("the model wrote no notes");
    }
    Ok(notes)
}

/// Has the headings the work can't go on without. In another language they are translated, so
/// any two lines that read as headings do.
fn are_notes(notes: &str) -> bool {
    let heading = |line: &&str| {
        let line = line.trim().trim_matches(['*', '#', ' ']);
        line.split_once(':').map_or(line, |(head, _)| head).split_whitespace().count() <= 3 && !line.is_empty()
    };
    !notes.contains("[called ") && notes.lines().filter(heading).count() >= 2
}

/// What takes the place of the messages before `at`: the notes, with what must not depend on
/// how good they are kept word for word.
pub fn compaction(chat: &Chat, at: usize, notes: &str) -> Compaction {
    let mut text = format!(
        "[haico] The conversation so far was summarized to make room. These notes stand for it:\n\n{}",
        notes.trim()
    );
    let kept = chat.messages.get(at..).unwrap_or_default().iter().find(|m| m.blocked.is_none());
    if let Some(last) = question_to_keep(chat, at) {
        text.push_str(&format!("\n\nThe user's latest message, word for word:\n{}", last.content));
    }
    if !chat.todos.is_empty() {
        text.push_str(&format!("\n\nThe task list as it stands:\n{}", todo_lines(&chat.todos)));
    }
    if kept.is_none_or(|m| m.role == Role::Assistant) {
        text.push_str(match kept.is_none() {
            true => "\n\nGo on from the next step. Read a file again before you change it.",
            false => "\n\nThe latest steps follow as they happened. Read a file again before you change it.",
        });
    }
    Compaction { at, text }
}

/// The user's latest message, when it is among those before `at`: it is what the model works
/// on, so it goes along word for word.
fn question_to_keep(chat: &Chat, at: usize) -> Option<&Message> {
    let last = chat.messages.iter().rposition(|m| m.role == Role::User && m.blocked.is_none()).filter(|&i| i < at)?;
    chat.messages.get(last)
}

/// Where the messages that stay begin: as many of the newest steps as fit, and always the
/// question when it has no answer yet.
fn first_kept(chat: &Chat, start: usize, budget: u64) -> usize {
    let messages = &chat.messages;
    let mut kept = messages.len();
    let mut used = 0;
    let mut steps = 0;
    for i in (start..messages.len()).rev() {
        let unanswered = i + 1 == messages.len() && messages[i].role == Role::User;
        used += tokens(chat, &messages[i]);
        if !unanswered && (used > budget || steps == KEEP_STEPS) {
            break;
        }
        steps += usize::from(messages[i].role == Role::Assistant);
        kept = i;
    }
    kept
}

/// What came after the last reply, whose tokens the server has counted: the results of its
/// calls, what a hook answered it with, and the user's messages since.
fn since_last_reply(chat: &Chat) -> u64 {
    let last = chat.messages.iter().rposition(|m| m.role == Role::Assistant);
    let results: u64 = last.map_or(0, |i| {
        let reply = &chat.messages[i];
        reply.tool_calls.iter().map(|c| result_tokens(chat, c)).sum::<u64>() + pushed_back(reply)
    });
    results + chat.messages[last.map_or(0, |i| i + 1)..].iter().map(|m| tokens(chat, m)).sum::<u64>()
}

/// About how many tokens the next request takes.
pub fn used(chat: &Chat, system: &str) -> u64 {
    chat.context_tokens.map_or_else(|| estimated(chat, system), |n| n + since_last_reply(chat))
}

fn estimated(chat: &Chat, system: &str) -> u64 {
    let (at, notes) = chat.compactions.last().map_or((0, 0), |c| (c.at, estimate_tokens(&c.text)));
    let messages = chat.messages.get(at..).unwrap_or_default();
    estimate_tokens(system) + notes + messages.iter().map(|m| tokens(chat, m)).sum::<u64>()
}

/// The meter's figure once notes have replaced messages; the server's comes with the next reply.
pub fn recount(chat: &mut Chat, system: &str) {
    chat.context_tokens = Some(estimated(chat, system).saturating_sub(since_last_reply(chat)));
}

/// About how many tokens a message takes in a request, tool results included.
fn tokens(chat: &Chat, m: &Message) -> u64 {
    if m.blocked.is_some() {
        return 0;
    }
    let calls: u64 = m.tool_calls.iter().map(|c| estimate_tokens(&c.arguments) + result_tokens(chat, c)).sum();
    let named: u64 = m.mentions.iter().map(|n| estimate_tokens(&n.text) + seen_tokens(chat, n.image.as_slice())).sum();
    let thoughts = request::thoughts(chat, m).map_or(0, estimate_tokens);
    // A note can be long: what a hook says goes in it whole.
    let note = m.note.as_deref().map_or(0, estimate_tokens);
    let attached = image_tokens(&m.images, chat.watches);
    estimate_tokens(&m.content) + attached + thoughts + named + note + calls + pushed_back(m)
}

/// What the images the model has read take.
fn seen_tokens(chat: &Chat, images: &[String]) -> u64 {
    if chat.blind { 0 } else { image_tokens(images, chat.watches) }
}

fn pushed_back(m: &Message) -> u64 {
    m.go_on.as_deref().map_or(0, estimate_tokens)
}

fn result_tokens(chat: &Chat, call: &ToolCall) -> u64 {
    let texts: u64 = [&call.result, &call.note].into_iter().flatten().map(|text| estimate_tokens(text)).sum();
    texts + seen_tokens(chat, &call.images)
}

fn render(messages: &[Message], budget: Option<usize>) -> String {
    let recent = budget.map_or(usize::MAX, |b| (b as f64 * RECENT_SHARE) as usize);
    let mut full_from = messages.len();
    let mut used = 0;
    for i in (0..messages.len()).rev() {
        used += render_one(&messages[i], true).len();
        // The newest one always, however long.
        if used > recent && full_from < messages.len() {
            break;
        }
        full_from = i;
    }
    messages.iter().enumerate().map(|(i, m)| render_one(m, i >= full_from)).collect()
}

fn render_one(m: &Message, full: bool) -> String {
    let who = if m.role == Role::User { "user" } else { "assistant" };
    let mut out = String::new();
    // A hook has kept it from the model, which is who reads this.
    if m.blocked.is_some() {
        return out;
    }
    // The reasons and the dead ends are in the thinking, and nowhere else.
    if full && !m.reasoning.trim().is_empty() {
        out.push_str(&format!("{who} (thinking): {}\n\n", m.reasoning.trim()));
    }
    if !m.content.trim().is_empty() {
        out.push_str(&format!("{who}: {}\n\n", m.content.trim()));
    }
    for named in &m.mentions {
        let shown = truncate_middle(&named.text, if full { FULL_RESULT } else { BRIEF_RESULT });
        out.push_str(&format!("[given with the message: {}]\n{shown}\n\n", named.path));
    }
    if let Some(note) = &m.note {
        out.push_str(&format!("{note}\n\n"));
    }
    for call in &m.tool_calls {
        let result = call.result.as_deref().unwrap_or("(interrupted)");
        let shown = truncate_middle(result, if full { FULL_RESULT } else { BRIEF_RESULT });
        out.push_str(&format!("[called {}: {}]\n{shown}\n\n", call.name, arguments(call, full)));
    }
    if let Some(go_on) = &m.go_on {
        out.push_str(&format!("{go_on}\n\n"));
    }
    out
}

/// A call's arguments; a long text among them (a file's contents) by its start and size.
fn arguments(call: &ToolCall, full: bool) -> String {
    let Ok(Value::Object(args)) = serde_json::from_str(&call.arguments) else { return call.arguments.clone() };
    let most = if full { 400 } else { 200 };
    let shown: Vec<String> = args
        .iter()
        .map(|(key, value)| {
            let text = value.as_str().map(str::to_string).unwrap_or_else(|| value.to_string());
            if text.chars().count() <= most {
                return format!("{key}={text}");
            }
            let start: String = text.chars().take(most).collect();
            format!("{key}={start}… ({} lines)", text.lines().count())
        })
        .collect();
    shown.join("; ")
}

/// Whether a server refused a request because it was too long for the model's context.
pub fn is_overflow(error: &str) -> bool {
    let error = error.to_lowercase();
    error.contains("context")
        && ["length", "size", "window", "overflow", "exceed", "too long", "too large"].iter().any(|w| error.contains(w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Status, Todo};

    fn step(result: &str) -> Message {
        let call = ToolCall { name: "grep".into(), arguments: r#"{"pattern":"x"}"#.into(), result: Some(result.into()), ..Default::default() };
        Message { tool_calls: vec![call], ..Message::assistant() }
    }

    fn user(text: &str) -> Message {
        Message::user(text.into(), Vec::new())
    }

    fn answer(text: &str) -> Message {
        Message { content: text.into(), ..Message::assistant() }
    }

    fn chat(messages: Vec<Message>) -> Chat {
        Chat { messages, ..Default::default() }
    }

    #[test]
    fn the_newest_steps_stay_and_the_rest_goes_into_the_transcript() {
        let big = "line\n".repeat(4000);
        let c = chat(vec![user("the task"), step(&big), step("two"), step("three"), step("four")]);
        let plan = plan(&c, Some(8000), Some(10_000)).unwrap();
        assert_eq!(plan.at, 2);
        let asked = plan.body["messages"][1]["content"].as_str().unwrap();
        assert!(asked.contains("user: the task") && asked.contains("[called grep: pattern=x]"), "{asked}");
        assert!(asked.contains("omitted") && !asked.contains("three"), "{asked}");
        // A last step too big to keep goes too: at a small window it is what fills it.
        let c = chat(vec![user("the task"), step("one"), step(&big)]);
        assert_eq!(super::plan(&c, Some(8000), None).unwrap().at, 3);
    }

    #[test]
    fn a_question_with_no_answer_yet_always_stays() {
        let big = "word ".repeat(20_000);
        let c = chat(vec![user("one"), answer(&big), user(&big)]);
        assert_eq!(plan(&c, Some(1000), None).unwrap().at, 2);
        // Nothing before it, or next to nothing: there is no room to be made.
        assert!(plan(&chat(vec![user(&big)]), Some(1000), None).is_none());
        assert!(plan(&chat(vec![user("hi"), answer("hello"), user(&big)]), Some(1000), None).is_none());
        // The question would go along word for word, so replacing it frees nothing either.
        assert!(plan(&chat(vec![user(&big), step("one")]), Some(1000), None).is_none());
    }

    #[test]
    fn what_must_survive_is_kept_word_for_word() {
        let mut c = chat(vec![user("Rename it to `Frobnicate`, exactly."), step("one"), step("two")]);
        c.todos = vec![Todo { task: "rename".into(), status: Status::Doing }];
        let text = compaction(&c, 3, "Task: rename\nNext step: go on").text;
        assert!(text.contains("Rename it to `Frobnicate`, exactly.") && text.contains("[>] rename"), "{text}");
        assert!(text.contains("Go on from the next step"));
        // A question that stays speaks for itself.
        let c = chat(vec![user("one"), answer("fine"), user("two")]);
        let text = compaction(&c, 2, "Task: x").text;
        assert!(!text.contains("word for word") && !text.contains("follow as they happened"), "{text}");
    }

    #[test]
    fn a_second_compaction_builds_on_the_first() {
        let big = "line\n".repeat(4000);
        let mut c = chat(vec![user("old"), step("old"), user("new"), step(&big), step("b")]);
        c.compactions = vec![Compaction { at: 2, text: "FIRST NOTES".into() }];
        let plan = plan(&c, Some(0), None).unwrap();
        let asked = plan.body["messages"][1]["content"].as_str().unwrap();
        assert!(asked.contains("FIRST NOTES") && asked.contains("user: new") && !asked.contains("user: old"), "{asked}");
    }

    #[test]
    fn notes_are_told_from_a_continued_transcript() {
        assert!(are_notes("**Task:** fix it\n\n## Current state\nIt builds."));
        assert!(are_notes("Задача: исправить\nТекущее состояние: собирается"));
        assert!(!are_notes("Let me look at the file first and then decide what to do about the failing build."));
        assert!(!are_notes("Task:\nDone:\n[called read_file: path=a]"));
    }

    #[test]
    fn only_a_request_too_long_counts_as_overflow() {
        assert!(is_overflow("the request exceeds the available context size (8192 tokens)"));
        assert!(is_overflow("This model's maximum context length is 4096 tokens"));
        assert!(!is_overflow("Could not reach the server"));
        assert!(!is_overflow("invalid size"));
    }
}
