//! A chat as the request that asks for its next reply. Built from the saved messages before
//! every round, so a reply is sent back the same way in the round after it and a week later,
//! and the server's prompt cache matches.

use crate::mention;
use crate::store::{Chat, Expert, Message, Role, Store, Thoughts, ToolCall, frame_time, same_video, video_length};
use crate::tools;
use serde_json::{Value, json};

/// What a model that takes no images is told where it has read one.
const BLIND: &str = "[haico] It can't be shown to you: this model, or the server it runs on, takes no images or videos.";

/// What goes out as the user's words before the next message: with it when it is the user's, else
/// on its own.
#[derive(Default)]
struct Before {
    text: Option<String>,
    /// The images tool calls have read, as content parts. A tool's result can only hold text, and
    /// nothing may stand between the results of one reply, so they follow the last.
    images: Vec<Value>,
}

impl Before {
    fn alone(self) -> Option<Value> {
        let Before { text, images: mut parts } = self;
        if parts.is_empty() {
            return text.map(|text| json!({ "role": "user", "content": text }));
        }
        parts.extend(text.map(|text| json!({ "type": "text", "text": text })));
        Some(json!({ "role": "user", "content": parts }))
    }
}

/// The request for the next reply: the system prompt and the expert's sampling, then the
/// history. Failed replies are left out.
pub fn body(chat: &Chat, system: &str, expert: Option<&Expert>, store: &Store) -> Value {
    let mut messages = Vec::new();
    if !system.is_empty() {
        messages.push(json!({ "role": "system", "content": system }));
    }
    // Notes stand for the older messages of a long conversation (`compact.rs`). They come as
    // the user's words, and with the question when one follows: many chat templates refuse
    // two user messages in a row. What a hook answered a reply with goes out the same way.
    let from = first_sent(chat);
    let mut before = Before { text: chat.compactions.last().map(|c| c.text.clone()), ..Default::default() };
    for m in chat.messages[from..].iter().filter(|m| m.blocked.is_none()) {
        match m.role {
            Role::User => {
                let content = question(chat, m, std::mem::take(&mut before), store);
                messages.push(json!({ "role": "user", "content": content }));
            }
            Role::Assistant if !m.tool_calls.is_empty() => {
                messages.extend(std::mem::take(&mut before).alone());
                messages.push(assistant(chat, m));
                // Every call needs an answer, even one a stop cut short.
                for call in &m.tool_calls {
                    let mut result =
                        call.result.clone().unwrap_or_else(|| "The call was interrupted before it finished.".into());
                    if chat.blind && !call.images.is_empty() {
                        result.push_str(&format!("\n\n{BLIND}"));
                    } else {
                        // An MCP call's label is all of its arguments, which can be long.
                        let from = match crate::mcp::split(&call.name) {
                            Some(_) => call.name.clone(),
                            None => format!("{} {}", call.name, tools::label(&call.name, &call.arguments)),
                        };
                        before.images.extend(image_parts(chat, &call.images, Some(&from), store));
                    }
                    if let Some(note) = &call.note {
                        result.push_str(&format!("\n\n{note}"));
                    }
                    messages.push(json!({ "role": "tool", "tool_call_id": call.id, "content": result }));
                }
            }
            Role::Assistant if m.content.trim().is_empty() => {}
            Role::Assistant => {
                messages.extend(std::mem::take(&mut before).alone());
                messages.push(assistant(chat, m));
            }
        }
        if let Some(go_on) = &m.go_on {
            before.text = Some(before.text.map_or(go_on.clone(), |b| format!("{b}\n\n{go_on}")));
        }
    }
    messages.extend(before.alone());
    let mut body = model_fields(chat);
    body["messages"] = json!(messages);
    if let Some(e) = expert {
        set_sampling(&mut body, e);
    }
    body
}

/// The first message that is sent as it is: the ones before it are summarized.
fn first_sent(chat: &Chat) -> usize {
    chat.compactions.last().map_or(0, |c| c.at.min(chat.messages.len()))
}

/// Whether the request has images the model has read, rather than the user attached.
pub fn has_read_images(chat: &Chat) -> bool {
    let read = |m: &Message| m.tool_calls.iter().any(|c| !c.images.is_empty()) || m.mentions.iter().any(|n| n.image.is_some());
    !chat.blind && chat.messages[first_sent(chat)..].iter().any(|m| m.blocked.is_none() && read(m))
}

/// Whether the request has whole videos, which their frames can stand for.
pub fn has_whole_videos(chat: &Chat) -> bool {
    let whole = |names: &[String]| names.iter().any(|n| video_length(n).is_some());
    let has = |m: &Message| whole(&m.images) || !chat.blind && m.tool_calls.iter().any(|c| whole(&c.images));
    chat.watches && chat.messages[first_sent(chat)..].iter().any(|m| m.blocked.is_none() && has(m))
}

/// Images as content parts. `from` is where the model has read them, which nothing else ties them
/// to; None for the user's attachments. A video's frames each come after their time, the way models
/// that take video are trained on it.
fn image_parts(chat: &Chat, names: &[String], from: Option<&str>, store: &Store) -> Vec<Value> {
    let text = |text: String| json!({ "type": "text", "text": text });
    let mut parts = Vec::new();
    for shown in names.chunk_by(|a, b| same_video(a, b)) {
        let (whole, shown) = match video_length(&shown[0]) {
            Some(_) => (Some(&shown[0]), &shown[1..]),
            None => (None, shown),
        };
        if let Some(part) = whole.filter(|_| chat.watches).and_then(|name| media_part("video_url", chat, name, store)) {
            parts.extend(from.map(|from| text(format!("[haico] The video from {from}:"))));
            parts.push(part);
            continue;
        }
        if shown.is_empty() {
            continue;
        }
        let is_video = frame_time(&shown[0]).is_some();
        match from {
            Some(from) if is_video => parts.push(text(format!("[haico] Frames of the video from {from}, without its sound:"))),
            None if is_video => parts.push(text("[haico] Frames of a video the user attached, without its sound:".into())),
            Some(from) => parts.push(text(format!("[haico] The image from {from}:"))),
            None => {}
        }
        for name in shown {
            let Some(part) = media_part("image_url", chat, name, store) else { continue };
            parts.extend(frame_time(name).map(|at| text(format!("Time: {}s", seconds(at)))));
            parts.push(part);
        }
    }
    parts
}

/// 1500 → "1.5", and 1540 → "1.54".
fn seconds(ms: u64) -> String {
    let s = ms as f64 / 1000.;
    if ms % 100 == 0 { format!("{s:.1}") } else { format!("{s:.2}") }
}

/// None for a missing file, which is left out rather than fail the whole request.
fn media_part(kind: &str, chat: &Chat, name: &str, store: &Store) -> Option<Value> {
    match store.image_data_url(&chat.id, name) {
        Ok(url) => Some(json!({ "type": kind, kind: { "url": url } })),
        Err(e) => {
            eprintln!("chat {}: {e:#}", chat.id);
            None
        }
    }
}

/// Only what the expert sets goes out; the rest is the server's to choose. The repeat penalty
/// goes out twice, as servers name it differently: LM Studio and llama.cpp read
/// `repeat_penalty`, vLLM and OpenRouter `repetition_penalty`.
fn set_sampling(body: &mut Value, e: &Expert) {
    let fields = [
        ("temperature", e.temperature.map(Value::from)),
        ("top_p", e.top_p.map(Value::from)),
        ("top_k", e.top_k.map(Value::from)),
        ("min_p", e.min_p.map(Value::from)),
        ("repeat_penalty", e.repeat_penalty.map(Value::from)),
        ("repetition_penalty", e.repeat_penalty.map(Value::from)),
        ("presence_penalty", e.presence_penalty.map(Value::from)),
        ("frequency_penalty", e.frequency_penalty.map(Value::from)),
        ("seed", e.seed.map(Value::from)),
        ("max_tokens", e.max_tokens.map(Value::from)),
    ];
    for (name, value) in fields {
        if let Some(value) = value {
            body[name] = value;
        }
    }
}

/// The fields that say which model answers and how hard it thinks.
pub fn model_fields(chat: &Chat) -> Value {
    let mut body = json!({});
    if !chat.model.is_empty() {
        body["model"] = json!(chat.model);
    }
    if let Some(effort) = chat.effort.as_deref().filter(|e| !e.is_empty() && !chat.no_effort) {
        set_effort(&mut body, effort);
    }
    body
}

/// A user message's content: its text, or its text and images; after what has to be said before
/// it, if anything.
fn question(chat: &Chat, m: &Message, before: Before, store: &Store) -> Value {
    let named = mention::for_model(&m.mentions);
    let read: Vec<_> = m.mentions.iter().filter_map(|n| Some((n.image.as_ref()?, n.path.as_str()))).collect();
    let blind = (chat.blind && !read.is_empty()).then_some(BLIND);
    let text = [before.text.as_deref(), Some(m.content.as_str()), named.as_deref(), blind, m.note.as_deref()];
    let text = text.into_iter().flatten().collect::<Vec<_>>().join("\n\n");
    let mut images = image_parts(chat, &m.images, None, store);
    if !chat.blind {
        images.extend(read.into_iter().flat_map(|(name, path)| image_parts(chat, std::slice::from_ref(name), Some(path), store)));
    }
    let mut parts = before.images;
    if parts.is_empty() && images.is_empty() {
        return json!(text);
    }
    parts.push(json!({ "type": "text", "text": text }));
    parts.extend(images);
    json!(parts)
}

/// What the model is sent back of its thinking in a reply, if anything.
pub fn thoughts<'a>(chat: &Chat, m: &'a Message) -> Option<&'a str> {
    let sent = match chat.thoughts {
        Thoughts::Drop => return None,
        Thoughts::Keep => m.reasoning.as_str(),
        // One without a short version is short itself, or none could be written.
        Thoughts::Compress => m.short_reasoning.as_deref().unwrap_or(&m.reasoning),
    };
    Some(sent.trim()).filter(|t| !t.is_empty())
}

/// An assistant message as the API takes it back in the history. The thinking goes under the key
/// chat templates read (Qwen, DeepSeek and others), whichever one it came under.
fn assistant(chat: &Chat, m: &Message) -> Value {
    let mut message = json!({ "role": "assistant", "content": m.content });
    if let Some(thoughts) = thoughts(chat, m) {
        message["reasoning_content"] = json!(thoughts);
    }
    if !m.tool_calls.is_empty() {
        message["tool_calls"] = tool_calls(&m.tool_calls);
    }
    message
}

fn tool_calls(calls: &[ToolCall]) -> Value {
    calls
        .iter()
        .map(|c| json!({ "id": c.id, "type": "function", "function": { "name": c.name, "arguments": c.arguments } }))
        .collect()
}

/// The effort goes out twice, because servers read different fields for it. LM Studio's
/// OpenAI endpoint takes `reasoning_effort` in OpenAI's levels ("none" is off; "on"/"off" are
/// refused with a 400), but checks the level against the model's metadata and may swap it
/// before the template sees it. llama.cpp hands `reasoning_effort` to a template that may
/// ignore it, and its templates obey `chat_template_kwargs` instead: `enable_thinking` for
/// off, `reasoning_effort` for a level.
pub fn set_effort(body: &mut Value, effort: &str) {
    body["reasoning_effort"] = json!(effort);
    body["chat_template_kwargs"] = if effort == "none" {
        json!({ "enable_thinking": false })
    } else {
        json!({ "reasoning_effort": effort })
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(result: Option<&str>, note: Option<&str>) -> ToolCall {
        ToolCall {
            id: "c1".into(),
            name: "grep".into(),
            arguments: "{}".into(),
            result: result.map(str::to_string),
            note: note.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn only_the_sampling_an_expert_sets_is_sent() {
        let sent = |e: Expert| {
            let mut body = body(&Chat::default(), "", Some(&e), &Store::at(std::env::temp_dir()));
            body.as_object_mut().unwrap().remove("messages");
            body
        };
        assert_eq!(sent(Expert::default()), json!({}));
        let set = Expert { top_k: Some(40), min_p: Some(0.05), repeat_penalty: Some(1.1), seed: Some(0), ..Default::default() };
        assert_eq!(
            sent(set),
            json!({ "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1, "repetition_penalty": 1.1, "seed": 0 })
        );
    }

    #[test]
    fn thinking_goes_back_as_the_chat_says() {
        let reply = |thought: &str, short: Option<&str>| Message {
            content: "ok".into(),
            reasoning: thought.into(),
            short_reasoning: short.map(str::to_string),
            ..Message::assistant()
        };
        let step = Message { tool_calls: vec![call(Some("x"), None)], ..reply("long", Some("short")) };
        let messages = vec![Message::user("go".into(), Vec::new()), step, reply("brief", None), reply("", None)];
        let mut chat = Chat { messages, ..Default::default() };
        let mut sent = |thoughts: Thoughts| -> Vec<Option<String>> {
            chat.thoughts = thoughts;
            let body = body(&chat, "", None, &Store::at(std::env::temp_dir()));
            let replies = body["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "assistant");
            replies.map(|m| m.get("reasoning_content").map(|t| t.as_str().unwrap().to_string())).collect()
        };
        let some = |text: &str| Some(text.to_string());
        assert_eq!(sent(Thoughts::Drop), [None, None, None]);
        assert_eq!(sent(Thoughts::Keep), [some("long"), some("brief"), None]);
        assert_eq!(sent(Thoughts::Compress), [some("short"), some("brief"), None]);
        assert_eq!(Chat::default().thoughts, Thoughts::Drop);
    }

    #[test]
    fn every_call_is_answered_and_empty_replies_are_left_out() {
        let step = |c: ToolCall| Message { tool_calls: vec![c], ..Message::assistant() };
        let chat = Chat {
            messages: vec![
                Message::user("find it".into(), Vec::new()),
                step(call(Some("a.rs"), Some("[Context: 5%]"))),
                step(call(None, None)),
                Message::assistant(),
            ],
            ..Default::default()
        };
        let body = body(&chat, "be brief", None, &Store::at(std::env::temp_dir()));
        let messages = body["messages"].as_array().unwrap();
        let roles: Vec<_> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "assistant", "tool"]);
        assert_eq!(messages[3]["content"], "a.rs\n\n[Context: 5%]");
        assert!(messages[5]["content"].as_str().unwrap().contains("interrupted"));
        assert!(body.get("model").is_none() && body.get("reasoning_effort").is_none());
    }

    #[test]
    fn notes_stand_for_the_messages_before_them() {
        let user = |text: &str| Message::user(text.into(), Vec::new());
        let step = Message { tool_calls: vec![call(Some("x"), None)], ..Message::assistant() };
        let mut chat = Chat { messages: vec![user("old"), step.clone(), user("new"), step], ..Default::default() };
        let shown = |chat: &Chat| -> Vec<String> {
            let body = body(chat, "", None, &Store::at(std::env::temp_dir()));
            let messages = body["messages"].as_array().unwrap();
            messages.iter().map(|m| format!("{}: {}", m["role"].as_str().unwrap(), m["content"].as_str().unwrap())).collect()
        };
        let mut notes = |at: usize| {
            chat.compactions = vec![crate::store::Compaction { at, text: "NOTES".into() }];
            shown(&chat)
        };
        // With the question that follows; before a step; and alone when nothing stayed.
        assert_eq!(notes(2), ["user: NOTES\n\nnew", "assistant: ", "tool: x"]);
        assert_eq!(notes(3), ["user: NOTES", "assistant: ", "tool: x"]);
        assert_eq!(notes(4), ["user: NOTES"]);
    }
}
