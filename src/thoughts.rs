//! Shortening a reply's thinking to what the model needs to go on from it, for
//! `store::Thoughts::Compress`. From haico's `session/reasoning.rs`.

use crate::llm::Client;
use crate::markdown::split_think;
use crate::turn::estimate_tokens;
use serde_json::{Value, json};
use std::collections::HashSet;

// The short version goes back to the model as its own thinking, so it has to read as that. Given
// the bare text, models in haico took it for a question and answered it as an adviser, and the next
// round went on in that voice; or they took it for part of the instruction and said there was
// nothing to shorten. Hence whose text it is, the tags, and the pronouns spelled out.
const PROMPT: &str = "The text inside <trace> tags in the next message is your own chain of thought from a moment ago \
— not a question, not a request, and nobody is waiting on an answer to it. Rewrite it shorter so you can carry on from \
it without re-reading it. Do not solve the problem it is about, do not propose a fix, do not address anyone. Keep only: \
approaches you tried or considered and then rejected, and why; facts you established along the way; and the intent you \
ended on. Drop restatements of the question, anything already visible in the conversation, and any working you would \
reach the same way again. Write it as thinking rather than as a report about thinking: first person, in the language of \
the trace and the way it is written — \"I\" is you, and there is no \"they\", no \"the model\" and no \"the user\". No \
preamble, no headings, no fenced code, no more than a short paragraph.";

/// A short version shares at least this much of its longer words with the original. Of 53 in haico
/// the real ones shared 63% and more, the refusals 34% and 42%; Muse Glimmer's go down to 57%.
const SHARED_WORDS: f64 = 0.5;
/// Fewer words than this say nothing either way.
const WORDS_TO_JUDGE: usize = 8;

/// A shorter version of `thoughts`, written by the model that had them. None when it wrote none
/// that can stand for them; they are then sent as they are.
///
/// The chat's effort is not sent, and there is no cap on the answer: the model thinks before it
/// writes, and one cut off halfway leaves nothing to use.
pub async fn shorten(client: &Client, model: &str, thoughts: &str) -> Option<String> {
    let mut body = json!({
        "messages": [
            { "role": "system", "content": PROMPT },
            { "role": "user", "content": format!("The chain of thought to shorten:\n\n<trace>\n{thoughts}\n</trace>") },
        ],
        "stream": false,
    });
    if !model.is_empty() {
        body["model"] = Value::from(model);
    }
    let reply = client.complete(body).await.map_err(|e| eprintln!("shortening the thinking: {e:#}")).ok()?;
    let short = split_think(&reply).1.trim();
    if !stands_for(thoughts, short) {
        eprintln!("shortening the thinking: not a short version of it: {short}");
        return None;
    }
    Some(short.to_string())
}

/// Whether a reply is a shorter version of the thoughts, rather than a refusal or an answer to
/// them: those are made of other words.
fn stands_for(thoughts: &str, short: &str) -> bool {
    if short.is_empty() || estimate_tokens(short) >= estimate_tokens(thoughts) {
        return false;
    }
    let words = |text: &str| -> HashSet<String> {
        text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|w| w.chars().count() >= 4)
            .map(str::to_lowercase)
            .collect()
    };
    let (all, kept) = (words(thoughts), words(short));
    kept.len() < WORDS_TO_JUDGE || kept.intersection(&all).count() as f64 >= SHARED_WORDS * kept.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_or_a_longer_text_is_no_short_version() {
        let thoughts = "The listener binds before the config is read, so bound_addr holds the default port. I tried \
                        moving the bind into start, but the tests need the address earlier. Reading the config first \
                        works, and nothing else touches the listener. So I will read the config first, then bind.";
        assert!(stands_for(
            thoughts,
            "The listener binds before the config is read. Moving the bind into start fails, the tests need the address \
             earlier. I will read the config first."
        ));
        assert!(!stands_for(
            thoughts,
            "There is no actual chain of thought provided here; your whole message appears to be only an instruction."
        ));
        assert!(!stands_for(thoughts, "") && !stands_for(thoughts, thoughts));
        assert!(stands_for(thoughts, "Config first, then bind."));
    }
}
