//! The OpenAI-compatible client, trimmed from haico's `llm.rs` to what chat needs: streaming
//! with reasoning, retries of the server's own failures, and model listing (LM Studio's
//! native API when the server is one).

use crate::store::{Server, ServerKind, ToolCall};
use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use serde_json::{Value, json};
use std::time::Duration;

const USER_AGENT: &str = concat!("Haico/", env!("CARGO_PKG_VERSION"));

/// Waits before each retry of a request the server failed on its own account. Only tried
/// while nothing of the reply has arrived yet: a half-shown answer is not silently replaced.
const RETRY_DELAYS: [Duration; 3] = [Duration::from_secs(2), Duration::from_secs(4), Duration::from_secs(8)];
/// The model list waits for this, and is worth more than what it adds.
const PROPS_TIMEOUT: Duration = Duration::from_secs(3);

const ENDPOINTS: [&str; 2] = ["/chat/completions", "/systemone"];

pub fn normalize_base_url(url: &str) -> String {
    let url = url.trim().trim_end_matches('/');
    // Providers' pages give the whole address of an endpoint, and that is what gets pasted.
    let url = ENDPOINTS.iter().find_map(|e| url.strip_suffix(e)).unwrap_or(url).trim_end_matches('/');
    url.strip_suffix("/v1").unwrap_or(url).trim_end_matches('/').to_string()
}

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    base_url: String,
    token: Option<String>,
}

/// A piece of the reply as it lands.
pub enum Chunk {
    Content(String),
    Reasoning(String),
    /// A piece of tool call `index`: a fragment of its name, of its arguments, or of both.
    ToolCall { index: usize, name: String, arguments: String },
    /// The request failed and is sent again after `delay`.
    Retrying { error: String, delay: Duration },
}

#[derive(Default, Debug, Clone)]
pub struct Reply {
    pub content: String,
    pub reasoning: String,
    pub finish_reason: Option<String>,
    pub usage: Option<Value>,
    pub tool_calls: Vec<ToolCall>,
}

/// Folds one streamed `tool_calls` delta into the calls so far. Calls arrive in pieces keyed
/// by `index`: the id and name first, the arguments a fragment at a time.
fn merge_tool_calls(calls: &mut Vec<ToolCall>, deltas: &Value) {
    for (n, delta) in deltas.as_array().into_iter().flatten().enumerate() {
        let index = delta["index"].as_u64().map(|i| i as usize).unwrap_or(n);
        while calls.len() <= index {
            calls.push(ToolCall::default());
        }
        let call = &mut calls[index];
        if let Some(id) = delta["id"].as_str().filter(|s| !s.is_empty()) {
            call.id = id.to_string();
        }
        if let Some(name) = delta["function"]["name"].as_str() {
            call.name.push_str(name);
        }
        if let Some(args) = delta["function"]["arguments"].as_str() {
            call.arguments.push_str(args);
        }
    }
}

/// Calls that came without an id get one, since the tool results are matched up by it.
fn finish_tool_calls(calls: &mut Vec<ToolCall>) {
    calls.retain(|c| !c.name.is_empty());
    for (i, call) in calls.iter_mut().enumerate() {
        if call.id.is_empty() {
            call.id = format!("call_{i}");
        }
    }
}

#[derive(Debug)]
struct Transient(String);
impl std::fmt::Display for Transient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Transient {}

// "Not now" rather than "not this": a timeout, a rate limit, the server-side family.
fn status_is_transient(status: u16) -> bool {
    status == 408 || status == 429 || (500..600).contains(&status)
}

fn is_transient(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<Transient>()
            || cause.downcast_ref::<reqwest::Error>().is_some_and(|e| e.is_connect() || e.is_timeout())
    })
}

/// Whether a server refused a request for the images or videos in it: "image input is not supported"
/// (llama.cpp), "does not support images", "is not a multimodal model" and the like.
pub fn refuses_images(error: &str) -> bool {
    let error = error.to_lowercase();
    ["image", "vision", "multimodal", "mmproj", "video", "ffmpeg"].iter().any(|w| error.contains(w))
}

/// The readable text of an HTML error page: the body's text with tags dropped, minus the
/// `<head>` (whose title is usually just "Error").
fn html_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<body").unwrap_or(0);
    let end = lower.rfind("</body>").unwrap_or(html.len()).max(start);
    let mut text = String::new();
    let mut in_tag = false;
    for c in html[start..end].chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                text.push(' ');
            }
            _ if !in_tag => text.push(c),
            _ => {}
        }
    }
    let text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&");
    text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(500).collect()
}

fn error_message(error: &Value) -> String {
    error.get("message").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| error.to_string())
}

impl Client {
    pub fn new(server: &Server) -> Self {
        let http = reqwest::Client::builder().user_agent(USER_AGENT).build().expect("HTTP client");
        let token = Some(server.token.trim().to_string()).filter(|t| !t.is_empty());
        Client { http, base_url: normalize_base_url(&server.url), token }
    }

    fn get(&self, path: &str) -> reqwest::RequestBuilder {
        self.auth(self.http.get(format!("{}{}", self.base_url, path)))
    }

    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(token) => req.bearer_auth(token),
            None => req,
        }
    }

    async fn status_error(response: reqwest::Response) -> anyhow::Error {
        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED {
            return anyhow!("The server rejected the request (401 Unauthorized): check the server's API token in Settings.");
        }
        let body = response.text().await.unwrap_or_default();
        let detail = match serde_json::from_str::<Value>(&body).ok().and_then(|v| v.get("error").map(error_message)) {
            Some(detail) => detail,
            None if body.trim_start().starts_with('<') => html_text(&body),
            None => body.trim().chars().take(500).collect(),
        };
        // An error page that only repeats the status, as LM Studio's does, says nothing more.
        let reason = status.canonical_reason().unwrap_or_default();
        let message = if detail.is_empty() || detail.eq_ignore_ascii_case(reason) {
            format!("The server returned {status} without details (its log may say why)")
        } else {
            format!("The server returned {status}: {detail}")
        };
        // llama.cpp answers images it can't take with a 500, which no retry will change.
        let transient = status_is_transient(status.as_u16()) && !refuses_images(&message);
        if transient { anyhow::Error::new(Transient(message)) } else { anyhow!(message) }
    }

    /// Streams a chat completion, handing each piece to `on_chunk` as it arrives. Servers that
    /// ignore `"stream": true` are handled: the whole body is read as an ordinary completion.
    pub async fn stream_chat(&self, mut body: Value, mut on_chunk: impl FnMut(Chunk)) -> Result<Reply> {
        body["stream"] = json!(true);
        body["stream_options"] = json!({ "include_usage": true });
        let mut attempt = 0;
        loop {
            let mut produced = false;
            let result = self
                .stream_once(&body, &mut |chunk| {
                    produced = true;
                    on_chunk(chunk)
                })
                .await;
            match result {
                Err(e) if !produced && attempt < RETRY_DELAYS.len() && is_transient(&e) => {
                    let delay = RETRY_DELAYS[attempt];
                    attempt += 1;
                    on_chunk(Chunk::Retrying { error: format!("{e:#}"), delay });
                    tokio::time::sleep(delay).await;
                }
                other => return other,
            }
        }
    }

    async fn stream_once(&self, body: &Value, on_chunk: &mut impl FnMut(Chunk)) -> Result<Reply> {
        let mut response = self
            .auth(self.http.post(format!("{}/v1/chat/completions", self.base_url)))
            .json(body)
            .send()
            .await
            .context("Could not reach the server")?;
        if !response.status().is_success() {
            return Err(Self::status_error(response).await);
        }

        let mut reply = Reply::default();
        // Bytes, not a String: a network chunk can end inside a multi-byte character.
        let mut buffer: Vec<u8> = Vec::new();
        let mut raw: Vec<u8> = Vec::new();
        let mut saw_event = false;

        'read: while let Some(bytes) = response.chunk().await.context("The connection dropped mid-reply")? {
            raw.extend_from_slice(&bytes);
            buffer.extend_from_slice(&bytes);
            while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buffer.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(payload) = line.trim().strip_prefix("data:") else { continue };
                let payload = payload.trim();
                if payload == "[DONE]" {
                    break 'read;
                }
                let Ok(event) = serde_json::from_str::<Value>(payload) else { continue };
                saw_event = true;
                if let Some(error) = event.get("error").filter(|e| !e.is_null()) {
                    bail!("The server reported an error: {}", error_message(error));
                }
                if let Some(usage) = event.get("usage").filter(|u| u.is_object()) {
                    reply.usage = Some(usage.clone());
                }
                let choice = &event["choices"][0];
                if let Some(reason) = choice["finish_reason"].as_str() {
                    reply.finish_reason = Some(reason.to_string());
                }
                let delta = &choice["delta"];
                // Models stream their chain of thought under either key.
                for key in ["reasoning", "reasoning_content"] {
                    if let Some(text) = delta[key].as_str().filter(|s| !s.is_empty()) {
                        reply.reasoning.push_str(text);
                        on_chunk(Chunk::Reasoning(text.to_string()));
                    }
                }
                if let Some(text) = delta["content"].as_str().filter(|s| !s.is_empty()) {
                    reply.content.push_str(text);
                    on_chunk(Chunk::Content(text.to_string()));
                }
                if delta["tool_calls"].is_array() {
                    merge_tool_calls(&mut reply.tool_calls, &delta["tool_calls"]);
                    // Passed on too: a long call (a whole file for write_file) otherwise streams
                    // for minutes with nothing on screen.
                    for (n, call) in delta["tool_calls"].as_array().into_iter().flatten().enumerate() {
                        let name = call["function"]["name"].as_str().unwrap_or_default();
                        let arguments = call["function"]["arguments"].as_str().unwrap_or_default();
                        if !name.is_empty() || !arguments.is_empty() {
                            let index = call["index"].as_u64().map(|i| i as usize).unwrap_or(n);
                            on_chunk(Chunk::ToolCall { index, name: name.to_string(), arguments: arguments.to_string() });
                        }
                    }
                }
            }
        }

        if !saw_event {
            let parsed: Value = serde_json::from_slice(&raw)
                .map_err(|_| anyhow::Error::new(Transient("The server sent neither a stream nor a readable reply".into())))?;
            if let Some(error) = parsed.get("error").filter(|e| !e.is_null()) {
                bail!("The server reported an error: {}", error_message(error));
            }
            let message = &parsed["choices"][0]["message"];
            reply.reasoning = ["reasoning_content", "reasoning"]
                .iter()
                .find_map(|k| message[*k].as_str().filter(|s| !s.is_empty()))
                .unwrap_or_default()
                .to_string();
            reply.content = message["content"].as_str().unwrap_or_default().to_string();
            reply.finish_reason = parsed["choices"][0]["finish_reason"].as_str().map(str::to_string);
            reply.usage = parsed.get("usage").filter(|u| u.is_object()).cloned();
            merge_tool_calls(&mut reply.tool_calls, &message["tool_calls"]);
            if !reply.reasoning.is_empty() {
                on_chunk(Chunk::Reasoning(reply.reasoning.clone()));
            }
            if !reply.content.is_empty() {
                on_chunk(Chunk::Content(reply.content.clone()));
            }
        }
        finish_tool_calls(&mut reply.tool_calls);
        Ok(reply)
    }

    /// One short non-streamed answer, for side questions such as naming a chat.
    pub async fn complete(&self, body: Value) -> Result<String> {
        let parsed = self.post("/v1/chat/completions", &body).await?;
        Ok(parsed["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string())
    }

    /// Puts typed questions to a decision model (the System One API), and gives its answers by the
    /// questions' names.
    pub async fn decide(&self, body: Value) -> Result<Value> {
        let mut parsed = self.post("/v1/systemone", &body).await?;
        Ok(parsed["answers"].take())
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let response = self
            .auth(self.http.post(format!("{}{path}", self.base_url)))
            .json(body)
            .send()
            .await
            .context("Could not reach the server")?;
        if !response.status().is_success() {
            return Err(Self::status_error(response).await);
        }
        let parsed: Value = response.json().await.context("Unreadable reply")?;
        // Some servers report a failure such as a context overflow as an error object with a
        // success status; read as a reply, it would be an empty answer that says nothing.
        if let Some(error) = parsed.get("error").filter(|e| !e.is_null()) {
            bail!("The server reported an error: {}", error_message(error));
        }
        Ok(parsed)
    }

    /// The models a server offers. LM Studio's native API is asked first when the server is
    /// one, for what `/v1/models` cannot say; anything else gets the plain listing.
    pub async fn list_models(&self, kind: &ServerKind) -> Result<Vec<ModelInfo>> {
        if *kind == ServerKind::Lmstudio {
            match self.lmstudio_models().await {
                Ok(models) if !models.is_empty() => return Ok(models),
                Ok(_) => {}
                Err(e) => eprintln!("LM Studio model list failed, falling back to /v1/models: {e:#}"),
            }
        }
        let response = self.get("/v1/models").send().await.context("Could not reach the server")?;
        if !response.status().is_success() {
            return Err(Self::status_error(response).await);
        }
        let listed: Value = response.json().await.context("Unreadable model list")?;
        let listed = listed["data"].as_array().context("Unreadable model list")?;
        let mut models = Vec::new();
        for entry in listed {
            let Some(id) = entry["id"].as_str().map(str::to_string) else { continue };
            let context_length = match listed_context(entry) {
                None if entry["owned_by"] == "llamacpp" => self.llamacpp_context(&id).await,
                known => known,
            };
            // As llama.cpp and OpenRouter have it. Only a yes is taken from it: llama.cpp lists a model it
            // has yet to load, and knows nothing of, with text alone.
            let takes = |kind: &str| entry["architecture"]["input_modalities"].as_array().is_some_and(|a| a.iter().any(|m| m == kind));
            let vision = takes("image").then_some(true);
            models.push(ModelInfo { name: id.clone(), id, context_length, vision, video: takes("video"), ..Default::default() });
        }
        Ok(models)
    }

    /// The window llama.cpp runs a model with, which its list doesn't have: only the size the model
    /// was trained for, often many times that.
    async fn llamacpp_context(&self, id: &str) -> Option<u64> {
        // One that serves several models would load each it is asked about.
        let query = url::form_urlencoded::Serializer::new(String::new()).append_pair("model", id).append_pair("autoload", "false").finish();
        let request = self.get(&format!("/props?{query}")).timeout(PROPS_TIMEOUT);
        let props: Value = request.send().await.ok()?.error_for_status().ok()?.json().await.ok()?;
        props["default_generation_settings"]["n_ctx"].as_u64().filter(|n| *n > 0)
    }

    async fn lmstudio_models(&self) -> Result<Vec<ModelInfo>> {
        let response = self.get("/api/v1/models").send().await?;
        if !response.status().is_success() {
            return Err(Self::status_error(response).await);
        }
        let listed: Value = response.json().await?;
        let mut models: Vec<ModelInfo> = listed["models"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|m| !m["type"].as_str().unwrap_or_default().starts_with("embedding"))
            .filter_map(|m| {
                let id = m["key"].as_str()?.to_string();
                let instances = m["loaded_instances"].as_array().cloned().unwrap_or_default();
                // A loaded instance's own window is what the requests actually get.
                let loaded_ctx = instances.iter().find_map(|i| i["config"]["context_length"].as_u64());
                Some(ModelInfo {
                    name: m["display_name"].as_str().unwrap_or(&id).to_string(),
                    id,
                    loaded: !instances.is_empty(),
                    vision: m["capabilities"]["vision"].as_bool(),
                    // Its API refuses videos, though the llama.cpp under it takes them.
                    video: false,
                    no_effort: m["capabilities"]["reasoning"]["allowed_options"].as_array().is_none_or(|a| a.is_empty()),
                    context_length: loaded_ctx.or(m["max_context_length"].as_u64()),
                    parallel: instances.iter().find_map(|i| i["config"]["parallel"].as_u64()).map(|n| n as usize),
                    params: m["params_string"].as_str().map(str::to_string),
                    quant: m["quantization"]["name"].as_str().map(str::to_string),
                    publisher: m["publisher"].as_str().filter(|p| !p.is_empty()).map(str::to_string),
                })
            })
            .collect();
        // Loaded first: those answer without a minute of loading.
        models.sort_by(|a, b| b.loaded.cmp(&a.loaded).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
        Ok(models)
    }
}

/// The context window in an entry of `/v1/models`. OpenAI's own has none, and each server that adds
/// it has its name for it: OpenRouter, vLLM and SGLang, Groq, Mistral.
fn listed_context(entry: &Value) -> Option<u64> {
    let names = ["context_length", "max_model_len", "context_window", "max_context_length"];
    names.iter().find_map(|name| entry[*name].as_u64()).filter(|n| *n > 0)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub loaded: bool,
    /// Whether it takes images; None where the server doesn't say. Only LM Studio's no is one.
    pub vision: Option<bool>,
    /// The server says that it takes whole videos.
    pub video: bool,
    /// LM Studio lists no reasoning options for it. It may well think, but asking for a level
    /// changes nothing.
    pub no_effort: bool,
    pub context_length: Option<u64>,
    /// The requests a loaded model takes at once, as it was loaded.
    pub parallel: Option<usize>,
    pub params: Option<String>,
    pub quant: Option<String>,
    /// Who published it, as LM Studio says; elsewhere the name is the id, which has it if anything does.
    pub publisher: Option<String>,
}

/// The model of a list that answers a request naming `id`; one naming none goes to what the
/// server has loaded, or to the only one it has.
pub fn answering<'a>(models: &'a [ModelInfo], id: &str) -> Option<&'a ModelInfo> {
    models.iter().find(|m| if id.is_empty() { m.loaded || models.len() == 1 } else { m.id == id })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Server;

    #[tokio::test]
    async fn the_context_size_is_found_wherever_a_server_has_it() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let asked = String::from_utf8_lossy(&buf[..n]).into_owned();
                let (status, body) = if asked.starts_with("GET /v1/models") {
                    let takes = |id: &str| if id == "run" { vec!["text", "image", "video"] } else { vec!["text"] };
                    let llama = |id: &str| {
                        serde_json::json!({ "id": id, "owned_by": "llamacpp", "meta": { "n_ctx_train": 131072 },
                                            "architecture": { "input_modalities": takes(id) } })
                    };
                    let known = [("a", "context_length"), ("b", "max_model_len"), ("c", "context_window")];
                    let known = known.map(|(id, name)| serde_json::json!({ "id": id, name: 1000 }));
                    let data: Vec<_> = known.into_iter().chain([llama("run"), llama("idle"), serde_json::json!({ "id": "plain" })]).collect();
                    ("200 OK", serde_json::json!({ "data": data }))
                } else if asked.starts_with("GET /props?model=run&autoload=false") {
                    ("200 OK", serde_json::json!({ "default_generation_settings": { "n_ctx": 8192 } }))
                } else {
                    ("400 Bad Request", Value::Null)
                };
                let body = body.to_string();
                let _ = write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        let server = Server { name: "s".into(), url, token: String::new(), kind: ServerKind::Openai };
        let models = Client::new(&server).list_models(&server.kind).await.unwrap();
        let found: Vec<_> = models.iter().map(|m| (m.id.as_str(), m.context_length)).collect();
        let sized = [("a", Some(1000)), ("b", Some(1000)), ("c", Some(1000)), ("run", Some(8192)), ("idle", None), ("plain", None)];
        assert_eq!(found, sized);
        let seeing: Vec<_> = models.iter().map(|m| (m.vision, m.video)).collect();
        assert_eq!(seeing[3..], [(Some(true), true), (None, false), (None, false)]);
        // Named or not, a server's only model is the one that answers.
        assert!(answering(&models, "").is_none() && answering(&models[..1], "").is_some());
    }

    #[test]
    fn a_base_url_is_found_in_whatever_address_was_pasted() {
        for url in ["https://x.org/api", "https://x.org/api/v1/", " https://x.org/api/v1/systemone", "https://x.org/api/v1/chat/completions/"] {
            assert_eq!(normalize_base_url(url), "https://x.org/api", "{url}");
        }
    }

    #[test]
    fn error_page_text() {
        let page = "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>Error</title>\n</head>\n<body>\n<pre>Internal Server Error</pre>\n</body>\n</html>\n";
        assert_eq!(html_text(page), "Internal Server Error");
        assert_eq!(html_text("<body><pre>Model &quot;x&quot; failed &amp; quit</pre></body>"), "Model \"x\" failed & quit");
    }
}
