//! One turn: the model is asked, its tool calls run, and it is asked again until it answers
//! without any. Runs as its own task and tells the controller everything through `Input`; the
//! controller owns the chat, so before each round the task asks it for the request to send.

use crate::agent::{self, Agent, Claims, Helpers, Task};
use crate::controller::Input;
use crate::gate::{ForAgent, Gate};
use crate::hooks::{self, Event};
use crate::llm::{self, Chunk, Client};
use crate::mcp;
use crate::store::{Policy, Stats, Store, ToolCall, policy};
use crate::tasks;
use crate::tools::{self, WebTools};
use serde_json::{Value, json};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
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
    /// Set when the model is offered sub-agents.
    pub helpers: Option<Helpers>,
    /// The MCP servers the chat has on, by key, and where they run. Their tools join `setup` once
    /// they have started, which can take a while.
    pub mcp_servers: Vec<String>,
    pub mcp: mcp::Hub,
    /// The project's folder when its git state is still to be found out.
    pub ask_git: Option<std::path::PathBuf>,
    /// What the `SessionStart` hooks are told the turn opens, when it is the chat's first since the
    /// app started: `startup` for a new chat, `resume` for one gone on with.
    pub session: Option<&'static str>,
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
    /// The server refused the last request for the images or videos in it.
    Blind,
    /// The user wants the context freed, whatever it holds.
    Compaction,
}

/// What the controller has the task do.
pub enum Next {
    /// Send this request; its answer is the next message.
    Ask(Value),
    /// Have notes written with this request, for the messages before `at`.
    Compact { at: usize, body: Value },
    /// Have the `UserPromptSubmit` hooks see this message of the user's.
    Check(String),
    /// There is nothing to free.
    Full,
}

impl Runner {
    pub async fn run(mut self) {
        if self.only_compact {
            if let Some(Next::Compact { at, body }) = self.next(Need::Compaction).await {
                self.compact(at, body).await;
            }
            let _ = self.tx.send(Input::Freed { chat_id: self.chat_id.clone() });
            return;
        }
        self.add_mcp_tools().await;
        let result = self.rounds().await;
        if let Some(result) = result {
            let _ = self.tx.send(Input::Done { chat_id: self.chat_id.clone(), result });
        }
    }

    async fn add_mcp_tools(&mut self) {
        if self.mcp_servers.is_empty() {
            return;
        }
        let tools = self.mcp.offer(&self.mcp_servers, self.setup.project.as_deref()).await;
        let policies = self.gate.access.lock().unwrap().policies.clone();
        let on = tools.iter().map(|t| t.name.clone()).filter(|n| policy(&policies, n) != Policy::Deny);
        self.setup.enabled.extend(on);
        self.setup.mcp = Arc::new(tools);
        self.gate.mcp = self.setup.mcp.clone();
    }

    /// Runs the `SessionStart` hooks; what they say goes into the system prompt.
    async fn session_start(&self, source: &'static str) {
        let outcome = self.gate.fire(Event::SessionStart, Some(source), json!({ "source": source }), None).await;
        self.gate.show(None, hooks::told(Event::SessionStart, &outcome.context));
        let context = (!outcome.context.is_empty()).then(|| outcome.context.join("\n\n"));
        let _ = self.tx.send(Input::Session { chat_id: self.chat_id.clone(), context });
    }

    /// What the `Stop` hooks have the model go on with, if they don't let it end; `again` when they
    /// have already sent it back in this turn, for a hook that always objects to know.
    async fn sent_back(&self, last: &str, again: bool) -> Option<String> {
        let fields = json!({ "stop_hook_active": again, "last_assistant_message": last });
        let outcome = self.gate.fire(Event::Stop, None, fields, None).await;
        let mut reasons = hooks::feedback(&outcome);
        // As in Claude Code, context alone sends it back too.
        if outcome.stop.is_some() || outcome.block.is_none() && reasons.is_empty() {
            return None;
        }
        if reasons.is_empty() {
            reasons.push("A hook of the user's says the work is not finished. Carry on.".into());
        }
        hooks::for_model(Event::Stop, &reasons)
    }

    /// The turn's end: its last reply (None when the chat has it already), or why there is none.
    /// None when the turn is over for the controller too, as when the chat is gone.
    async fn rounds(&self) -> Option<Result<Option<(llm::Reply, Stats)>, String>> {
        if let Some(source) = self.session {
            self.session_start(source).await;
        }
        if let Some(dir) = self.ask_git.clone() {
            // Not in the controller, which would stand still for every chat meanwhile.
            let state = tokio::task::spawn_blocking(move || crate::project::git_state(&dir)).await.unwrap_or_default();
            let _ = self.tx.send(Input::Git { chat_id: self.chat_id.clone(), state });
        }
        let offered = !self.setup.enabled.is_empty();
        // Made once: tools that changed halfway would have the server read everything again.
        let mut definitions = self.setup.definitions();
        if let (Some(helpers), Some(list)) = (&self.helpers, definitions.as_array_mut()) {
            list.push(agent::definition(helpers.slots.limit(), &self.setup.enabled, &self.setup.mcp));
        }
        let mut guard = LoopGuard::new(self.loop_limit);
        // Set when a request was refused for something that can be left out of the next, with the
        // refusal, until one goes through.
        let mut refused: Option<(Need, String)> = None;
        // The Stop hooks have sent the model back to work. How often they may is theirs to say.
        let mut sent_back = false;
        // Rounds are not capped: a last round offered no tools let models that still wanted to
        // research write their tool calls as plain text, which ended the reply as its answer.
        loop {
            let next = match refused {
                Some((need, _)) => self.next(need).await?,
                None => match self.next_round().await? {
                    Ok(next) => next,
                    Err(why) => return Some(Err(why)),
                },
            };
            let mut body = match next {
                Next::Ask(body) => body,
                Next::Compact { at, body } => {
                    // Room was made or it was not: either way the request is tried once more,
                    // and the server's own refusal is the honest end of it.
                    self.compact(at, body).await;
                    match self.next_round().await? {
                        Ok(Next::Ask(body)) => body,
                        Err(why) => return Some(Err(why)),
                        // The controller compacts once in a row.
                        _ => return Some(Err(refused.map_or("The context is full.".into(), |(_, why)| why))),
                    }
                }
                _ => return Some(Err(refused.map_or("The context is full.".into(), |(_, why)| why))),
            };
            if offered {
                body["tools"] = definitions.clone();
            }
            let (reply, stats) = match self.ask(body).await {
                Ok(done) => done,
                Err(e) => {
                    let error = format!("{e:#}");
                    let need = match () {
                        _ if crate::compact::is_overflow(&error) => Need::Room,
                        _ if llm::refuses_images(&error) => Need::Blind,
                        _ => return Some(Err(error)),
                    };
                    // Videos may go before images do, so the controller says when nothing is left.
                    if need == Need::Room && refused.is_some_and(|(before, _)| before == need) {
                        return Some(Err(error));
                    }
                    refused = Some((need, error));
                    continue;
                }
            };
            refused = None;
            if !offered || reply.tool_calls.is_empty() {
                if !self.gate.hooks.has(Event::Stop) {
                    return Some(Ok(Some((reply, stats))));
                }
                // The chat gets it before the hooks run: they can take minutes, and stopped then the
                // reply would count as cut short.
                let last = crate::markdown::split_think(&reply.content).1.trim().to_string();
                let _ = self.tx.send(Input::Round { chat_id: self.chat_id.clone(), reply, stats });
                let Some(text) = self.sent_back(&last, sent_back).await else { return Some(Ok(None)) };
                sent_back = true;
                let _ = self.tx.send(Input::GoOn { chat_id: self.chat_id.clone(), text });
                continue;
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

    /// What comes next, once the hooks have seen the messages that have come for it. Err when a hook
    /// has ended the turn, with why.
    async fn next_round(&self) -> Option<Result<Next, String>> {
        loop {
            if let Some(why) = self.gate.hooks.stopped() {
                return Some(Err(why));
            }
            match self.next(Need::Round).await? {
                Next::Check(prompt) => self.check(prompt).await,
                next => return Some(Ok(next)),
            }
        }
    }

    async fn compact(&self, at: usize, body: Value) {
        let notes = crate::compact::write(&self.client, body).await.map_err(|e| format!("{e:#}"));
        let done = notes.is_ok();
        let _ = self.tx.send(Input::Compacted { chat_id: self.chat_id.clone(), at, notes });
        // The server reads everything anew now anyway, so the system prompt may change.
        if done && self.gate.hooks.has(Event::SessionStart) {
            self.session_start("compact").await;
        }
    }

    /// Has the `UserPromptSubmit` hooks see the user's message, before the model does.
    async fn check(&self, prompt: String) {
        let outcome = self.gate.fire(Event::UserPromptSubmit, None, json!({ "prompt": prompt }), None).await;
        let blocked = outcome.block.or(outcome.stop);
        if blocked.is_none() {
            self.gate.show(None, hooks::told(Event::UserPromptSubmit, &outcome.context));
        }
        let note = hooks::for_model(Event::UserPromptSubmit, &outcome.context);
        let _ = self.tx.send(Input::Checked { chat_id: self.chat_id.clone(), blocked, note });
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

    /// Runs a round's calls in order, sub-agents called one after another side by side. Some when
    /// the turn has to end, saying why: the model is going round in circles, or a hook says so.
    async fn run_calls(&self, calls: &[ToolCall], mut used: Option<u64>, guard: &mut LoopGuard) -> Option<String> {
        let mut next = 0;
        while let Some(call) = calls.get(next) {
            if let Some(why) = self.gate.hooks.stopped() {
                return Some(why);
            }
            let index = next;
            if let Some(helpers) = self.helpers.as_ref().filter(|_| call.name == agent::NAME) {
                next += calls[index..].iter().take_while(|c| c.name == agent::NAME).count();
                for call in &calls[index..next] {
                    guard.observe(&call.name, &call.arguments);
                }
                let tokens = self.run_agents(helpers, calls, index..next).await;
                used = used.map(|n| n + tokens);
                if let Some(note) = self.note(Vec::new(), used, (next == calls.len()).then_some(&*guard)) {
                    let _ = self.tx.send(Input::ToolNote { chat_id: self.chat_id.clone(), index: next - 1, note });
                }
                continue;
            }
            next += 1;
            guard.observe(&call.name, &call.arguments);
            let mut notes = Vec::new();
            let mut out = match self.gate.clear(index, &call.name, &call.arguments).await {
                Ok(cleared) => {
                    let arguments = cleared.arguments.as_ref().unwrap_or(&call.arguments);
                    let (tx, chat_id) = (self.tx.clone(), self.chat_id.clone());
                    let echo: crate::command::Echo = Arc::new(move |text| {
                        let _ = tx.send(Input::ToolOutput { chat_id: chat_id.clone(), index, text });
                    });
                    let record = self.recorder(call.id.clone());
                    let mut out = match self.user_tool(&call.name, arguments).await {
                        Some(out) => out,
                        None => self.web.call(&self.setup, &call.name, arguments, Some(echo), Some(record)).await,
                    };
                    notes = cleared.notes;
                    notes.extend(self.gate.after(index, &call.name, arguments, &mut out).await);
                    out
                }
                Err(refused) => tools::Output::err(refused),
            };
            let images = out.keep_images(&self.store, &self.chat_id);
            let shown = crate::compact::image_tokens(&images, self.setup.sight.video.whole_mb > 0);
            used = used.map(|n| n + shown + estimate_tokens(&out.text) + notes.iter().map(|t| estimate_tokens(t)).sum::<u64>());
            let note = self.note(notes, used, (next == calls.len()).then_some(&*guard));
            let _ = self.tx.send(Input::ToolResult {
                chat_id: self.chat_id.clone(),
                index,
                text: out.text,
                error: out.error,
                note,
                images,
            });
        }
        self.gate.hooks.stopped().or(guard.stuck())
    }

    /// What goes with a call's result, after what hooks have to say of it; `last` is given with the
    /// round's last one, which is the last thing the model reads.
    fn note(&self, mut notes: Vec<String>, used: Option<u64>, last: Option<&LoopGuard>) -> Option<String> {
        notes.extend(last.and_then(LoopGuard::nudge));
        notes.extend(used.zip(self.window).map(|(used, window)| context_note(used, window)));
        (!notes.is_empty()).then(|| notes.join("\n\n"))
    }

    /// Runs the sub-agents a reply called in a row, each result sent as soon as it is there.
    /// Gives the tokens the results take.
    async fn run_agents(&self, helpers: &Helpers, calls: &[ToolCall], range: Range<usize>) -> u64 {
        let tokens = AtomicU64::new(0);
        let result = |index: usize, out: tools::Output, notes: Vec<String>| {
            let note = (!notes.is_empty()).then(|| notes.join("\n\n"));
            tokens.fetch_add(estimate_tokens(&out.text) + note.as_deref().map_or(0, estimate_tokens), Ordering::Relaxed);
            let (chat_id, text, error) = (self.chat_id.clone(), out.text, out.error);
            let _ = self.tx.send(Input::ToolResult { chat_id, index, text, error, note, images: Vec::new() });
        };
        // All are cleared before any starts, so the user can answer for them and walk away.
        let mut tasks = Vec::new();
        for index in range {
            let mut call = calls[index].clone();
            // A hook has ended the turn: what it leaves out shows as not run.
            if self.gate.hooks.stopped().is_some() {
                break;
            }
            let cleared = match Task::read(index, &call, &self.setup) {
                Ok(task) => self.gate.clear(index, &call.name, &call.arguments).await.map(|cleared| (task, cleared)),
                Err(why) => Err(why),
            };
            // Read again when a hook has changed it, for the places it may write to.
            let cleared = cleared.and_then(|(task, cleared)| match cleared.arguments {
                Some(arguments) => {
                    call.arguments = arguments;
                    Task::read(index, &call, &self.setup).map(|task| (task, cleared.notes))
                }
                None => Ok((task, cleared.notes)),
            });
            match cleared {
                Ok((task, notes)) => tasks.push((task, notes, call.arguments)),
                Err(why) => result(index, tools::Output::err(why), Vec::new()),
            }
        }
        if self.gate.hooks.stopped().is_some() {
            return tokens.into_inner();
        }
        // Not waited for: the slots take the new number whenever it comes.
        if let Some(server) = helpers.ask.clone().filter(|_| !tasks.is_empty()) {
            let (client, tx) = (self.client.clone(), self.tx.clone());
            tokio::spawn(async move {
                if let Ok(models) = client.list_models(&server.kind).await
                    // The plain listing it falls back to knows less than the view has.
                    && models.iter().any(|m| m.parallel.is_some())
                {
                    let _ = tx.send(Input::Models { server: server.name, result: Ok(models) });
                }
            });
        }
        let claims = Claims::default();
        let (result, claims) = (&result, &claims);
        let running = tasks.into_iter().map(|(task, mut notes, arguments)| async move {
            let mut out = {
                let _slot = helpers.slots.take().await;
                let _ = self.tx.send(Input::AgentStarted { chat_id: self.chat_id.clone(), index: task.index });
                self.agent(helpers, &task, claims).run().await
            };
            notes.extend(self.gate.after(task.index, agent::NAME, &arguments, &mut out).await);
            result(task.index, out, notes);
        });
        agent::together(running.collect()).await;
        tokens.load(Ordering::Relaxed)
    }

    fn agent<'a>(&'a self, helpers: &'a Helpers, task: &'a Task, claims: &'a Claims) -> Agent<'a> {
        let setup = agent::setup(&self.setup, task);
        let own = ForAgent { call: task.index, title: task.title.clone(), may_write: task.may_write() };
        Agent {
            gate: Gate { agent: Some(own), seen: setup.seen.clone(), ..self.gate.clone() },
            setup,
            task,
            claims,
            helpers,
            client: &self.client,
            store: &self.store,
            web: &self.web,
            window: self.window,
            loop_limit: self.loop_limit,
            tx: self.tx.clone(),
            chat_id: &self.chat_id,
            record: self.recorder(task.call_id.clone()),
        }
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
pub struct LoopGuard {
    limit: u64,
    last: Option<(String, String)>,
    count: u64,
}

impl LoopGuard {
    pub fn new(limit: u64) -> Self {
        LoopGuard { limit, last: None, count: 0 }
    }

    /// Counts a call, whatever comes of it: retrying one that was refused, or that isn't valid
    /// JSON, is a loop like any other. The result plays no part: a build that fails three times
    /// with nothing done in between is stuck whatever its errors say.
    pub fn observe(&mut self, tool: &str, arguments: &str) {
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
    pub fn nudge(&self) -> Option<String> {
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
    pub fn stuck(&self) -> Option<String> {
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
