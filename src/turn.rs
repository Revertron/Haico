//! One turn: the model is asked, its tool calls run, and it is asked again until it answers
//! without any. Runs as its own task and tells the controller everything through `Input`; the
//! controller owns the chat, so before each round the task asks it for the request to send.

use crate::controller::Input;
use crate::gate::Gate;
use crate::llm::{self, Chunk, Client};
use crate::store::{Stats, Store, ToolCall};
use crate::tasks;
use crate::tools::{self, WebTools};
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

pub struct Runner {
    pub tx: UnboundedSender<Input>,
    pub store: Store,
    pub chat_id: String,
    pub client: Client,
    pub model: String,
    /// The model's context window, when the server says it.
    pub window: Option<u64>,
    pub gate: Gate,
    pub web: WebTools,
    /// What the tools work with; its `enabled` list is empty when none are offered.
    pub setup: tools::Setup,
    /// The project's folder when its git state is still to be found out.
    pub ask_git: Option<std::path::PathBuf>,
    pub loop_limit: u64,
    /// The user asked for the context to be freed: that is the whole turn.
    pub only_compact: bool,
}

/// Why the task asks the controller what comes next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    Round,
    /// The server refused the last request for its length.
    Room,
    /// The user wants the context freed, whatever it holds.
    Compaction,
}

/// What the controller has the task do.
pub enum Next {
    /// Send this request; its answer is the next message.
    Ask(Value),
    /// Have notes written with this request, for the messages before `at`.
    Compact { at: usize, body: Value },
    /// There is nothing to free.
    Full,
}

impl Runner {
    pub async fn run(self) {
        if self.only_compact {
            if let Some(Next::Compact { at, body }) = self.next(Need::Compaction).await {
                self.compact(at, body).await;
            }
            let _ = self.tx.send(Input::Freed { chat_id: self.chat_id.clone() });
            return;
        }
        let result = self.rounds().await;
        if let Some(result) = result {
            let _ = self.tx.send(Input::Done { chat_id: self.chat_id.clone(), result });
        }
    }

    /// The turn's end: its last reply, or why there is none. None when the chat is gone.
    async fn rounds(&self) -> Option<Result<(llm::Reply, Stats), String>> {
        if let Some(dir) = self.ask_git.clone() {
            // Not in the controller, which would stand still for every chat meanwhile.
            let state = tokio::task::spawn_blocking(move || crate::project::git_state(&dir)).await.unwrap_or_default();
            let _ = self.tx.send(Input::Git { chat_id: self.chat_id.clone(), state });
        }
        let offered = !self.setup.enabled.is_empty();
        let mut guard = LoopGuard::new(self.loop_limit);
        // Set when a request was refused for its length, with the refusal, until one goes through.
        let mut refused: Option<String> = None;
        // Rounds are not capped: a last round offered no tools let models that still wanted to
        // research write their tool calls as plain text, which ended the reply as its answer.
        loop {
            let need = if refused.is_some() { Need::Room } else { Need::Round };
            let mut body = match self.next(need).await? {
                Next::Ask(body) => body,
                Next::Compact { at, body } => {
                    // Room was made or it was not: either way the request is tried once more,
                    // and the server's own refusal is the honest end of it.
                    self.compact(at, body).await;
                    match self.next(Need::Round).await? {
                        Next::Ask(body) => body,
                        // The controller compacts once in a row.
                        _ => return Some(Err(refused.unwrap_or_else(|| "The context is full.".into()))),
                    }
                }
                Next::Full => return Some(Err(refused.unwrap_or_else(|| "The context is full.".into()))),
            };
            if offered {
                body["tools"] = tools::definitions(&self.setup.enabled, &self.setup.shell);
            }
            let (reply, stats) = match self.ask(body).await {
                Ok(done) => done,
                Err(e) => {
                    let error = format!("{e:#}");
                    if refused.is_none() && crate::compact::is_overflow(&error) {
                        refused = Some(error);
                        continue;
                    }
                    return Some(Err(error));
                }
            };
            refused = None;
            if !offered || reply.tool_calls.is_empty() {
                return Some(Ok((reply, stats)));
            }
            let calls = reply.tool_calls.clone();
            // The model can't tell how full its context is, so each result says it; the server
            // only counts up to its last reply, the results since are estimated.
            let used = stats.prompt_tokens.zip(stats.completion_tokens).map(|(p, c)| p + c);
            let _ = self.tx.send(Input::Round { chat_id: self.chat_id.clone(), reply, stats });
            if let Some(stuck) = self.run_calls(&calls, used, &mut guard).await {
                return Some(Err(stuck));
            }
        }
    }

    /// Asks the controller what comes next; None when the chat is gone.
    async fn next(&self, need: Need) -> Option<Next> {
        let (reply, next) = oneshot::channel();
        let _ = self.tx.send(Input::NextRound { chat_id: self.chat_id.clone(), need, reply });
        next.await.ok()
    }

    async fn compact(&self, at: usize, body: Value) {
        let notes = crate::compact::write(&self.client, body).await.map_err(|e| format!("{e:#}"));
        let _ = self.tx.send(Input::Compacted { chat_id: self.chat_id.clone(), at, notes });
    }

    /// The tools that only concern the user: the task list and a question. None for any other.
    async fn user_tool(&self, name: &str, arguments: &str) -> Option<tools::Output> {
        if !self.setup.enabled.iter().any(|n| n == name) {
            return None;
        }
        let args: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
        let chat_id = self.chat_id.clone();
        let done = match name {
            tasks::TODO => tasks::todos(&args).map(|todos| {
                let summary = tasks::summary(&todos);
                let _ = self.tx.send(Input::Todos { chat_id, todos });
                summary
            }),
            tasks::ASK => match tasks::question(&args) {
                Ok(question) => {
                    let (reply, answer) = oneshot::channel();
                    let _ = self.tx.send(Input::Question { chat_id, question, reply });
                    // Dropped only when the turn is stopped, which ends this task anyway.
                    Ok(tasks::answered(answer.await.unwrap_or_default().as_deref()))
                }
                Err(e) => Err(e),
            },
            _ => return None,
        };
        Some(done.map(tools::Output::ok).unwrap_or_else(tools::Output::err))
    }

    /// Runs a round's calls in order. Some when the model is going round in circles, saying so.
    async fn run_calls(&self, calls: &[ToolCall], mut used: Option<u64>, guard: &mut LoopGuard) -> Option<String> {
        for (index, call) in calls.iter().enumerate() {
            guard.observe(&call.name, &call.arguments);
            let out = match self.gate.clear(index, &call.name, &call.arguments).await {
                Ok(()) => {
                    let (tx, chat_id) = (self.tx.clone(), self.chat_id.clone());
                    let echo: crate::command::Echo = Arc::new(move |text| {
                        let _ = tx.send(Input::ToolOutput { chat_id: chat_id.clone(), index, text });
                    });
                    let record = self.recorder(call.id.clone());
                    match self.user_tool(&call.name, &call.arguments).await {
                        Some(out) => out,
                        None => self.web.call(&self.setup, &call.name, &call.arguments, Some(echo), Some(record)).await,
                    }
                }
                Err(refused) => tools::Output::err(refused),
            };
            used = used.map(|n| n + estimate_tokens(&out.text));
            let mut notes = Vec::new();
            // With the round's last result, which is the last thing the model reads.
            if index + 1 == calls.len() {
                notes.extend(guard.nudge());
            }
            notes.extend(used.zip(self.window).map(|(used, window)| context_note(used, window)));
            let note = (!notes.is_empty()).then(|| notes.join("\n\n"));
            let _ = self.tx.send(Input::ToolResult {
                chat_id: self.chat_id.clone(),
                index,
                text: out.text,
                error: out.error,
                note,
            });
        }
        guard.stuck()
    }

    /// Keeps what a call's write replaced, and tells the controller.
    fn recorder(&self, call_id: String) -> crate::files::Record {
        let (tx, chat_id, store) = (self.tx.clone(), self.chat_id.clone(), self.store.clone());
        Arc::new(move |written| {
            let change = crate::changes::record(&store, &chat_id, written).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Input::Changed { chat_id: chat_id.clone(), call_id: call_id.clone(), change });
        })
    }

    /// One model request, streamed to the controller, with its timing.
    async fn ask(&self, body: Value) -> anyhow::Result<(llm::Reply, Stats)> {
        let started = Instant::now();
        let mut first: Option<Instant> = None;
        let reply = self
            .client
            .stream_chat(body, |chunk| {
                if first.is_none() && !matches!(chunk, Chunk::Retrying { .. }) {
                    first = Some(Instant::now());
                }
                let _ = self.tx.send(Input::Chunk { chat_id: self.chat_id.clone(), chunk });
            })
            .await?;
        let end = Instant::now();
        let usage = reply.usage.clone().unwrap_or(Value::Null);
        let completion = usage["completion_tokens"].as_u64();
        let generating = first.map(|f| end - f).unwrap_or_default().as_secs_f64();
        let stats = Stats {
            prompt_tokens: usage["prompt_tokens"].as_u64(),
            completion_tokens: completion,
            ttft_ms: first.map(|f| (f - started).as_millis() as u64),
            duration_ms: (end - started).as_millis() as u64,
            tokens_per_sec: completion.filter(|_| generating > 0.05).map(|n| n as f64 / generating),
            thinking_ms: None,
            model: self.model.clone(),
        };
        Ok((reply, stats))
    }
}

/// How many calls before the limit the model is first told that it repeats itself.
const NUDGE_BEFORE: u64 = 2;

/// Notices a model making the same call over and over. Every round looks to it like a fresh
/// decision, so it can repeat one call for hours, and in Auto mode nobody is there to see it.
struct LoopGuard {
    limit: u64,
    last: Option<(String, String)>,
    count: u64,
}

impl LoopGuard {
    fn new(limit: u64) -> Self {
        LoopGuard { limit, last: None, count: 0 }
    }

    /// Counts a call, whatever comes of it: retrying one that was refused, or that isn't valid
    /// JSON, is a loop like any other. The result plays no part: a build that fails three times
    /// with nothing done in between is stuck whatever its errors say.
    fn observe(&mut self, tool: &str, arguments: &str) {
        // Waiting on a job is made of identical calls.
        if self.limit == 0 || tool == crate::command::BACKGROUND_OUTPUT {
            return;
        }
        // Parsed, sorted and written again, so the order of the keys and the spacing don't matter.
        let arguments = match serde_json::from_str::<Value>(arguments) {
            Ok(mut parsed) => {
                parsed.sort_all_objects();
                parsed.to_string()
            }
            Err(_) => arguments.to_string(),
        };
        let call = Some((tool.to_string(), arguments));
        if self.last == call {
            self.count += 1;
        } else {
            self.last = call;
            self.count = 1;
        }
    }

    /// What the model is told when it is close to the limit.
    fn nudge(&self) -> Option<String> {
        let (tool, _) = self.last.as_ref()?;
        // Never on a first call, however low the limit is set.
        let from = self.limit.saturating_sub(NUDGE_BEFORE).max(2);
        (self.limit > 0 && self.count >= from).then(|| {
            format!(
                "[haico] You have made this same {tool} call {} times in a row. It will not tell you anything new. Take \
                 a different approach, or stop and say what you are stuck on.",
                self.count
            )
        })
    }

    /// Why the turn ends, once the limit is reached.
    fn stuck(&self) -> Option<String> {
        let (tool, _) = self.last.as_ref()?;
        (self.limit > 0 && self.count >= self.limit).then(|| {
            format!(
                "Stopped: the model made the same {tool} call {} times in a row. The limit is in Settings, under Projects.",
                self.count
            )
        })
    }
}

/// A rough token count for text the server hasn't counted yet; about 4 characters per token
/// in English, fewer in other scripts, so it errs low there.
pub fn estimate_tokens(text: &str) -> u64 {
    text.chars().count().div_ceil(4) as u64
}

fn context_note(used: u64, window: u64) -> String {
    let pct = used * 100 / window.max(1);
    format!("[Context: {} of {} tokens used ({pct}%)]", short_tokens(used), short_tokens(window))
}

/// 38200 → "38.2k", 65536 → "65.5k", 900 → "900".
fn short_tokens(n: u64) -> String {
    if n < 1000 {
        return n.to_string();
    }
    let k = format!("{:.1}", n as f64 / 1000.0);
    format!("{}k", k.strip_suffix(".0").unwrap_or(&k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_call_over_and_over_is_warned_about_and_then_ends_the_turn() {
        let mut guard = LoopGuard::new(5);
        for n in 1..=5 {
            // The same arguments however they are written.
            guard.observe("grep", if n % 2 == 0 { r#"{"a":1,"b":2}"# } else { r#"{ "b": 2, "a": 1 }"# });
            assert_eq!(guard.nudge().is_some(), n >= 3, "{n}");
            assert_eq!(guard.stuck().is_some(), n >= 5, "{n}");
        }
        guard.observe("grep", r#"{"a":2}"#);
        assert!(guard.nudge().is_none() && guard.stuck().is_none());
    }

    #[test]
    fn waiting_on_a_job_and_a_limit_of_none_are_no_loop() {
        let (mut waiting, mut off) = (LoopGuard::new(3), LoopGuard::new(0));
        for _ in 0..50 {
            waiting.observe("background_output", r#"{"id":1}"#);
            off.observe("grep", "not json");
        }
        assert!(waiting.stuck().is_none() && waiting.nudge().is_none());
        assert!(off.stuck().is_none() && off.nudge().is_none());
        // Arguments that aren't JSON still count.
        let mut broken = LoopGuard::new(2);
        broken.observe("grep", "{oops");
        assert!(broken.nudge().is_none() && broken.stuck().is_none());
        broken.observe("grep", "{oops");
        assert!(broken.stuck().is_some());
    }

    #[test]
    fn tokens_read_short() {
        assert_eq!([900, 38_200, 65_536, 64_000].map(short_tokens), ["900", "38.2k", "65.5k", "64k"]);
    }
}
