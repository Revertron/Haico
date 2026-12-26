//! The web tools the model can be offered, each switched on per chat: `web_search`, `web_get`
//! and `web_fetch`, from haico's `tools/web.rs`. A project's file tools (`files.rs`) are
//! offered and called through here too, and so is its `run_command` (`command.rs`).

use crate::command;
use crate::files;
use crate::shell::Shell;
use crate::skills;
use crate::llm::Client;
use crate::markdown;
use crate::page;
use crate::readable;
use crate::store::{Search, Store};
use crate::tasks;
use reqwest::header::HeaderValue;
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The Firefox release the web tools impersonate. A user agent that trails the real release
/// train by too many versions is itself a bot signal, so bump it now and then.
const FIREFOX_VERSION: &str = "153";
/// How long cookies are kept: long enough that an anti-bot cookie earned on one fetch is still
/// there for the next few, short enough not to carry tracking cookies around for hours.
const COOKIE_LIFETIME: Duration = Duration::from_secs(10 * 60);
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);
/// Longest page text handed back by web_get, in bytes; cut at a line boundary.
pub const MAX_PAGE_BYTES: usize = 65536;
/// Results web_search returns when the model does not ask for a number.
const DEFAULT_RESULTS: usize = 10;
const TINYFISH_URL: &str = "https://api.search.tinyfish.ai";

/// Every web tool, in the order they are offered and listed.
pub const ALL: [&str; 3] = ["web_search", "web_get", "web_fetch"];

/// The definitions of the enabled tools, in the OpenAI `tools` format. Each description only
/// points at tools that are on: a model told to "read it with web_get" calls web_get whether
/// it was offered or not.
fn definitions(enabled: &[String], shell: &Result<Shell, String>) -> Value {
    let on = |name: &str| enabled.iter().any(|n| n == name);
    let (get, fetch) = (on("web_get"), on("web_fetch"));
    let mut list = Vec::new();
    if on("web_search") {
        let next = match (get, fetch) {
            (true, true) => " If the snippets answer the question, you are done; otherwise read the most promising result with web_get, or have web_fetch pull a specific fact out of it.",
            (true, false) => " If the snippets answer the question, you are done; otherwise read the most promising result with web_get.",
            (false, true) => " If the snippets answer the question, you are done; otherwise have web_fetch pull what you need out of the most promising result.",
            (false, false) => "",
        };
        list.push(json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": format!("Search the web by keywords. Returns titles, URLs and snippets.{next}"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "The search query" },
                        "max_results": { "type": "integer", "description": "Maximum number of results (default 10)" }
                    },
                    "required": ["query"]
                }
            }
        }));
    }
    if get {
        let alt = if fetch { " Use web_fetch instead when the page is likely very big and you need only a specific fact from it." } else { "" };
        list.push(json!({
            "type": "function",
            "function": {
                "name": "web_get",
                "description": format!("Fetch a web page by its exact URL and return its readable text (navigation, ads and other page chrome removed).{alt}"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "The URL to fetch" }
                    },
                    "required": ["url"]
                }
            }
        }));
    }
    if fetch {
        let alt = if get { " Use web_get instead when you want the full text yourself." } else { "" };
        list.push(json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": format!("Fetch a web page by its exact URL, convert it to readable text, and have an assistant extract just what your prompt asks for. Use it when the page is likely very big and you need only a specific fact: it saves context, but takes longer.{alt}"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "The URL to fetch" },
                        "prompt": { "type": "string", "description": "What information to extract from the page" }
                    },
                    "required": ["url", "prompt"]
                }
            }
        }));
    }
    list.extend(files::ALL.iter().filter(|n| on(n)).filter_map(|n| files::definition(n)));
    list.extend([tasks::TODO, tasks::ASK].iter().filter(|n| on(n)).filter_map(|n| tasks::definition(n)));
    if on(skills::NAME) {
        list.push(skills::definition());
    }
    if on(page::NAME) {
        list.push(page::definition());
    }
    if on(command::NAME) {
        list.push(command::definition(shell));
    }
    // Reading and stopping jobs come with starting them, and only with it.
    if on(command::BACKGROUND) {
        list.extend(command::background_definitions(shell));
    }
    Value::Array(list)
}

/// What one turn's tool calls go by: the tools it offered, the search backend, the chat's
/// own server and model, which web_fetch extracts with, and a project's folder.
pub struct Setup {
    pub enabled: Vec<String>,
    pub search: Search,
    pub client: Client,
    /// The request fields the extraction shares with the chat's replies (model, effort).
    pub base: Value,
    /// The folder the file tools work in; None outside a project.
    pub project: Option<std::path::PathBuf>,
    /// The shell run_command uses, or why the configured one can't be had.
    pub shell: Result<Shell, String>,
    /// The project chat's background jobs.
    pub jobs: command::SharedJobs,
    /// What the model has read of the project's files.
    pub seen: crate::seen::SharedSeen,
    /// The tools of the chat's MCP servers; `enabled` names the ones that are on.
    pub mcp: Arc<Vec<crate::mcp::Tool>>,
    /// The skills there are, for the `skill` tool.
    pub skills: Arc<Vec<skills::Skill>>,
    /// How much of images and videos the model may be shown.
    pub sight: files::Sight,
}

impl Setup {
    /// The definitions of all the tools it has on, but for `sub_agent`.
    pub fn definitions(&self) -> Value {
        let mut list = definitions(&self.enabled, &self.shell);
        if let Some(list) = list.as_array_mut() {
            list.extend(self.mcp.iter().filter(|t| self.enabled.contains(&t.name)).map(|t| t.schema.clone()));
        }
        list
    }
}

/// A project's command tools, which `call` runs in its folder.
fn is_command_tool(name: &str) -> bool {
    [command::NAME, command::BACKGROUND, command::BACKGROUND_OUTPUT, command::BACKGROUND_STOP].contains(&name)
}

/// What a tool call came to: text for the model, and whether it is a failure.
pub struct Output {
    pub text: String,
    pub error: bool,
    /// Images to show the model.
    pub images: Vec<files::Picture>,
}

impl Output {
    pub fn ok(text: String) -> Self {
        Output { text, error: false, images: Vec::new() }
    }
    pub fn err(text: String) -> Self {
        Output { text, error: true, images: Vec::new() }
    }

    /// Puts its images with the chat's, and gives the names they got.
    pub fn keep_images(&mut self, store: &Store, chat_id: &str) -> Vec<String> {
        let kept: anyhow::Result<Vec<String>> =
            std::mem::take(&mut self.images).iter().map(|i| store.save_image(chat_id, &i.bytes, i.ext, i.at)).collect();
        kept.unwrap_or_else(|e| {
            self.text.push_str(&format!("\n\n[haico] What it has of images can't be shown to you: {e:#}"));
            Vec::new()
        })
    }
}

/// The argument a call's card names it by.
fn label_key(name: &str) -> &'static str {
    match name {
        "web_search" => "query",
        "glob" | "grep" => "pattern",
        "web_get" | "web_fetch" => "url",
        command::NAME | command::BACKGROUND => "command",
        tasks::ASK => "question",
        crate::agent::NAME => "title",
        skills::NAME => "name",
        page::NAME => "page",
        _ => "path",
    }
}

/// A short human label for a call, shown on its card: the query, the URL or the path.
pub fn label(name: &str, arguments: &str) -> String {
    let args: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
    if name == command::BACKGROUND_OUTPUT || name == command::BACKGROUND_STOP {
        return match args["id"].as_u64() {
            Some(id) => format!("job {id}"),
            None => "all jobs".to_string(),
        };
    }
    if name == tasks::TODO {
        let todos = tasks::todos(&args).unwrap_or_default();
        let done = todos.iter().filter(|t| t.status == crate::store::Status::Done).count();
        return format!("{done} of {} done", todos.len());
    }
    if name == crate::agent::NAME {
        return crate::agent::title(&args);
    }
    if name == skills::NAME
        && let (Some(skill), Some(file)) = (args["name"].as_str(), args["file"].as_str())
    {
        return format!("{skill} · {file}");
    }
    if crate::mcp::split(name).is_some() {
        return crate::mcp::label(&args);
    }
    let key = label_key(name);
    match args[key].as_str() {
        Some(value) => value.to_string(),
        None if name == "list_dir" => "the project folder".to_string(),
        None => arguments.to_string(),
    }
}

/// The label of a call whose arguments are still streaming in, so not yet valid JSON: the
/// label's string once its closing quote has arrived. Models write the path or URL first, so
/// it shows long before a big `content` is done.
pub fn partial_label(name: &str, arguments: &str) -> Option<String> {
    // Which of its arguments tell what an MCP call is about, nobody knows; which tool it is helps.
    if let Some(tool) = crate::mcp::shown(name) {
        return Some(tool);
    }
    let key = format!("\"{}\"", label_key(name));
    let rest = arguments[arguments.find(&key)? + key.len()..].trim_start();
    let mut chars = rest.strip_prefix(':')?.trim_start().strip_prefix('"')?.chars();
    let mut value = String::new();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(value),
            '\\' => value.push(match chars.next()? {
                'n' => '\n',
                't' => '\t',
                other => other,
            }),
            c => value.push(c),
        }
    }
    None
}

/// The web client, kept for the whole session so connections are pooled and cookies survive
/// from one fetch to the next.
#[derive(Clone)]
pub struct WebTools {
    client: reqwest::Client,
}

impl WebTools {
    pub fn new() -> Self {
        WebTools { client: browser_client() }
    }

    /// Runs one call; `echo` gets a running command's output as it arrives, and `record` the
    /// file it wrote.
    pub async fn call(
        &self,
        setup: &Setup,
        name: &str,
        arguments: &str,
        echo: Option<command::Echo>,
        record: Option<files::Record>,
    ) -> Output {
        // History can show calls to a tool switched off since, and models copy them.
        let offered = |n: &str| setup.enabled.iter().any(|e| e == n);
        let background_extra = [command::BACKGROUND_OUTPUT, command::BACKGROUND_STOP].contains(&name);
        if !offered(name) && !(background_extra && offered(command::BACKGROUND)) {
            return Output::err(format!("There is no tool named `{name}`."));
        }
        let args: Value = match serde_json::from_str(if arguments.trim().is_empty() { "{}" } else { arguments }) {
            Ok(v) => v,
            Err(e) => return Output::err(format!("The arguments are not valid JSON: {e}")),
        };
        if files::is_file_tool(name) || is_command_tool(name) {
            let Some(root) = &setup.project else {
                return Output::err(format!("There is no tool named `{name}`."));
            };
            return match name {
                command::NAME => command::run(&setup.shell, root, &args, echo).await,
                command::BACKGROUND => command::run_background(&setup.shell, root, &args, &setup.jobs).await,
                command::BACKGROUND_OUTPUT => command::background_output(&args, &setup.jobs),
                command::BACKGROUND_STOP => command::background_stop(&args, &setup.jobs).await,
                _ => files::call(root, name, &args, &setup.seen, setup.sight, record).await,
            };
        }
        if name == page::NAME {
            let Some(root) = &setup.project else {
                return Output::err(format!("There is no tool named `{name}`."));
            };
            return Box::pin(page::call(root, &args, setup.sight)).await;
        }
        if name == skills::NAME {
            let runs = setup.project.is_some() && offered(command::NAME);
            return skills::call(&setup.skills, &args, runs, setup.sight).await;
        }
        if let Some(tool) = setup.mcp.iter().find(|t| t.name == name) {
            // Boxed: rmcp's future is big enough to overflow the stack in a debug build.
            return Box::pin(tool.call(args, setup.sight.max_image_mb)).await;
        }
        let url = args["url"].as_str().map(str::trim).filter(|u| !u.is_empty());
        match name {
            "web_search" => {
                let Some(query) = args["query"].as_str().filter(|q| !q.trim().is_empty()) else {
                    return Output::err("web_search needs a `query`.".into());
                };
                let max = args["max_results"].as_u64().map(|n| n.clamp(1, 50) as usize).unwrap_or(DEFAULT_RESULTS);
                self.search(&setup.search, query, max).await
            }
            "web_get" => {
                let Some(url) = url else {
                    return Output::err("web_get needs a `url`.".into());
                };
                match self.page_text(url).await {
                    Ok((final_url, text)) => Output::ok(format!("URL: {final_url}\n\n=== Page Content ===\n\n{text}")),
                    Err(out) => out,
                }
            }
            "web_fetch" => {
                let Some(url) = url else {
                    return Output::err("web_fetch needs a `url`.".into());
                };
                let Some(prompt) = args["prompt"].as_str().filter(|p| !p.trim().is_empty()) else {
                    return Output::err("web_fetch needs a `prompt` saying what to extract.".into());
                };
                match self.page_text(url).await {
                    Ok((final_url, text)) => extract(setup, &final_url, &text, prompt).await,
                    Err(out) => out,
                }
            }
            other => Output::err(format!("There is no tool named `{other}`.")),
        }
    }

    /// A page's readable text and the URL it was finally read from; or, when there is no page
    /// to read, the answer the model gets instead.
    async fn page_text(&self, url: &str) -> Result<(String, String), Output> {
        let parsed = match url::Url::parse(url) {
            Ok(u) if u.scheme() == "http" || u.scheme() == "https" => u,
            Ok(_) => return Err(Output::err(format!("Only http and https URLs can be fetched: {url}"))),
            Err(e) => return Err(Output::err(format!("Invalid URL {url}: {e}"))),
        };
        let response = match self.client.get(parsed.clone()).send().await {
            Ok(r) => r,
            Err(e) => return Err(Output::err(format!("Failed to fetch {url}: {e}"))),
        };
        let final_url = response.url().to_string();
        // A redirect to another host is reported rather than followed silently: the model asked
        // for one site and should know it is reading another.
        if response.url().host_str() != parsed.host_str() {
            return Err(Output::ok(format!(
                "The URL redirected to a different host: {final_url}\nRequest that URL if you want to read it."
            )));
        }
        if let Some(reason) = blocked_reason(response.status(), response.headers()) {
            return Err(Output::err(format!("Failed to fetch {final_url}: {reason}")));
        }
        let html = match response.text().await {
            Ok(t) => t,
            Err(e) => return Err(Output::err(format!("Failed to read {final_url}: {e}"))),
        };
        // Readability and html2text are CPU work; keep it off the async workers.
        let page_url = final_url.clone();
        let text = tokio::task::spawn_blocking(move || readable::html_to_text(&html, &page_url)).await.unwrap_or_default();
        let text = if text.len() > MAX_PAGE_BYTES {
            let head = truncate_at_boundary(&text, MAX_PAGE_BYTES);
            let end = head.rfind('\n').unwrap_or(head.len());
            format!("{}\n\n[Page truncated]", &text[..end])
        } else {
            text
        };
        Ok((final_url, text))
    }

    async fn search(&self, search: &Search, query: &str, max: usize) -> Output {
        match search.engine.as_str() {
            "tinyfish" if !search.tinyfish_key.trim().is_empty() => self.tinyfish(search.tinyfish_key.trim(), query, max).await,
            "tinyfish" => Output::err("Tinyfish search is chosen in Settings, but no API key is set.".into()),
            "searxng" if !search.searxng_url.trim().is_empty() => {
                self.searxng(search.searxng_url.trim().trim_end_matches('/'), query, max).await
            }
            "searxng" => Output::err("SearxNG search is chosen in Settings, but no instance URL is set.".into()),
            _ => self.duckduckgo(query, max).await,
        }
    }

    async fn duckduckgo(&self, query: &str, max: usize) -> Output {
        let url = url::Url::parse_with_params("https://html.duckduckgo.com/html/", [("q", query)]).expect("static URL");
        // Looks like the search form on duckduckgo.com was submitted, so the Referer and
        // Sec-Fetch-Site have to agree with each other.
        let response = match self
            .client
            .get(url)
            .header(reqwest::header::REFERER, "https://duckduckgo.com/")
            .header("Sec-Fetch-Site", "same-site")
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => return Output::err(format!("Failed to fetch search results: {e}")),
        };
        let status = response.status();
        let html = match response.text().await {
            Ok(t) => t,
            Err(e) => return Output::err(format!("Failed to read search results: {e}")),
        };
        // Requests DuckDuckGo flags as automated get an HTTP 202 CAPTCHA page instead of results.
        if status == reqwest::StatusCode::ACCEPTED || html.contains("anomaly-modal") {
            return Output::err(format!(
                "DuckDuckGo blocked this search with a bot-detection challenge (HTTP {}). Web search is unavailable for now.",
                status.as_u16()
            ));
        }
        let results = parse_duckduckgo(&html, max);
        Output::ok(format_results(query, &results))
    }

    async fn searxng(&self, base: &str, query: &str, max: usize) -> Output {
        let Ok(search_url) = url::Url::parse_with_params(&format!("{base}/search"), [("q", query)]) else {
            return Output::err(format!("The SearxNG URL in Settings is not valid: {base}"));
        };
        // JSON is not in SearxNG's default formats, so fall back to the HTML page when refused.
        let mut json_url = search_url.clone();
        json_url.query_pairs_mut().append_pair("format", "json");
        if let Ok(response) = self.client.get(json_url).header(reqwest::header::ACCEPT, "application/json").send().await
            && response.status().is_success()
            && let Ok(body) = response.text().await
            && let Ok(parsed) = serde_json::from_str::<SearxngResponse>(&body)
        {
            let results: Vec<SearchResult> = parsed
                .results
                .into_iter()
                .take(max)
                .map(|r| SearchResult { title: r.title, url: r.url, snippet: r.content })
                .collect();
            return Output::ok(format_results(query, &results));
        }
        let html = match self.client.get(search_url).send().await.and_then(|r| r.error_for_status()) {
            Ok(r) => r.text().await.unwrap_or_default(),
            Err(e) => return Output::err(format!("SearxNG at {base} failed: {e}")),
        };
        let results = parse_searxng_html(&html, max);
        if results.is_empty() && !html.contains("id=\"urls\"") && !html.contains("id=\"results\"") {
            return Output::err(format!(
                "SearxNG at {base} did not return a results page: it may be behind an anti-bot challenge, or the URL is not a SearxNG instance."
            ));
        }
        Output::ok(format_results(query, &results))
    }

    async fn tinyfish(&self, key: &str, query: &str, max: usize) -> Output {
        let url = url::Url::parse_with_params(TINYFISH_URL, [("query", query)]).expect("static URL");
        let response = match self.client.get(url).header("X-API-Key", key).header(reqwest::header::ACCEPT, "application/json").send().await {
            Ok(r) => r,
            Err(e) => return Output::err(format!("Failed to reach Tinyfish search: {e}")),
        };
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        if !status.is_success() {
            let reason = match status.as_u16() {
                401 => "the API key was rejected; check it in Settings.".to_string(),
                402 => "the free daily allowance is used up and the wallet is empty.".to_string(),
                429 => "too many searches in the last minute; wait a minute before searching again.".to_string(),
                _ => truncate_at_boundary(body.trim(), 1000).to_string(),
            };
            return Output::err(format!("Tinyfish search failed (HTTP {}): {reason}", status.as_u16()));
        }
        let parsed: TinyfishResponse = match serde_json::from_str(&body) {
            Ok(p) => p,
            Err(e) => return Output::err(format!("Tinyfish returned an unreadable answer: {e}")),
        };
        let results: Vec<SearchResult> = parsed
            .results
            .into_iter()
            .take(max)
            .map(|r| SearchResult {
                title: r.title,
                url: r.url,
                // The date leads: a model judging whether a page is current has nothing else.
                snippet: match r.date.as_deref().map(str::trim).filter(|d| !d.is_empty()) {
                    Some(date) => format!("[{date}] {}", r.snippet),
                    None => r.snippet,
                },
            })
            .collect();
        Output::ok(format_results(query, &results))
    }
}

struct SearchResult {
    title: String,
    url: String,
    snippet: String,
}

fn format_results(query: &str, results: &[SearchResult]) -> String {
    if results.is_empty() {
        return format!("No search results found for query: '{query}'");
    }
    let body = results
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{}. {}\n   URL: {}\n   {}\n", i + 1, r.title, if r.url.is_empty() { "N/A" } else { &r.url }, r.snippet))
        .collect::<Vec<_>>()
        .join("\n");
    format!("Search results for '{query}' ({} results):\n\n{body}", results.len())
}

/// web_fetch's second half: the chat's own model reads the page and answers the prompt, so
/// only the answer lands in the conversation's context.
async fn extract(setup: &Setup, final_url: &str, text: &str, prompt: &str) -> Output {
    let mut body = setup.base.clone();
    body["messages"] = json!([
        {
            "role": "system",
            "content": "You are a helpful assistant that extracts specific information from web page content. Be concise and focus only on answering the user's query based on the provided content.",
        },
        { "role": "user", "content": format!("Web page URL: {final_url}\n\nContent:\n{text}\n\n---\n\nTask: {prompt}") },
    ]);
    body["stream"] = json!(false);
    match setup.client.complete(body).await {
        Ok(answer) => {
            let (_, answer) = markdown::split_think(&answer);
            let answer = answer.trim();
            if answer.is_empty() {
                return Output::err(format!("The model extracted nothing from {final_url}."));
            }
            Output::ok(format!("URL: {final_url}\n\n=== Extracted Information ===\n\n{answer}"))
        }
        Err(e) => Output::err(format!("Failed to extract information from {final_url}: {e:#}")),
    }
}

fn parse_duckduckgo(html: &str, max: usize) -> Vec<SearchResult> {
    use scraper::{Html, Selector};
    let document = Html::parse_document(html);
    let result_sel = Selector::parse(".result").unwrap();
    let title_sel = Selector::parse(".result__a").unwrap();
    let snippet_sel = Selector::parse(".result__snippet").unwrap();
    let url_sel = Selector::parse(".result__url").unwrap();
    let text = |e: scraper::ElementRef| e.text().collect::<String>().trim().to_string();

    let mut results = Vec::new();
    for result in document.select(&result_sel).take(max) {
        let title = result.select(&title_sel).next().map(text).unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let snippet = result.select(&snippet_sel).next().map(text).unwrap_or_default();
        let url = result
            .select(&url_sel)
            .next()
            .map(|e| resolve_result_url(e.value().attr("href"), &e.text().collect::<String>()))
            .filter(|u| !u.is_empty())
            // Some layouts only carry the target on the title link.
            .or_else(|| result.select(&title_sel).next().map(|e| resolve_result_url(e.value().attr("href"), "")))
            .unwrap_or_default();
        results.push(SearchResult { title, url, snippet });
    }
    results
}

/// SearxNG's "simple" theme: `<article class="result">`, the target on the `<h3>` link and
/// repeated on the `a.url_header` wrapper (`a.url_wrapper` on older versions).
fn parse_searxng_html(html: &str, max: usize) -> Vec<SearchResult> {
    use scraper::{Html, Selector};
    let document = Html::parse_document(html);
    let result_sel = Selector::parse(".result").unwrap();
    let title_sel = Selector::parse("h3 a").unwrap();
    let url_sel = Selector::parse("a.url_header, a.url_wrapper").unwrap();
    let snippet_sel = Selector::parse("p.content").unwrap();

    let mut results = Vec::new();
    for result in document.select(&result_sel) {
        if results.len() >= max {
            break;
        }
        let title_el = result.select(&title_sel).next();
        let title = title_el.map(|e| e.text().collect::<String>()).unwrap_or_default().trim().to_string();
        if title.is_empty() {
            continue;
        }
        let url = title_el
            .map(|e| resolve_result_url(e.value().attr("href"), ""))
            .filter(|u| !u.is_empty())
            .or_else(|| result.select(&url_sel).next().map(|e| resolve_result_url(e.value().attr("href"), "")))
            .unwrap_or_default();
        let snippet = result
            .select(&snippet_sel)
            .next()
            .map(|e| e.text().collect::<String>())
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        results.push(SearchResult { title, url, snippet });
    }
    results
}

/// A result's URL made absolute. DuckDuckGo prints it without a scheme and wraps the target in
/// a protocol-relative redirect (`//duckduckgo.com/l/?uddg=<target>`); the decoded target wins,
/// then the display text with https:// put in front.
fn resolve_result_url(href: Option<&str>, display_text: &str) -> String {
    if let Some(href) = href {
        let absolute = if href.starts_with("//") { format!("https:{href}") } else { href.to_string() };
        if let Ok(parsed) = url::Url::parse(&absolute) {
            if let Some((_, target)) = parsed.query_pairs().find(|(key, _)| key == "uddg") {
                return target.into_owned();
            }
            if parsed.scheme() == "http" || parsed.scheme() == "https" {
                return absolute;
            }
        }
    }
    let text = display_text.trim();
    if text.is_empty() || text.starts_with("http://") || text.starts_with("https://") {
        text.to_string()
    } else {
        format!("https://{text}")
    }
}

#[derive(Deserialize)]
struct SearxngResponse {
    #[serde(default)]
    results: Vec<SearxngResult>,
}

#[derive(Deserialize)]
struct SearxngResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    content: String,
}

#[derive(Deserialize)]
struct TinyfishResponse {
    #[serde(default)]
    results: Vec<TinyfishResult>,
}

#[derive(Deserialize)]
struct TinyfishResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    snippet: String,
    #[serde(default)]
    date: Option<String>,
}

/// Why a fetched page is not the page: a failing status, or Cloudflare's challenge marker
/// (which it also sends with a 200). Read before the body, because a challenge page is still
/// valid HTML and would otherwise be reported as a successful read.
fn blocked_reason(status: reqwest::StatusCode, headers: &reqwest::header::HeaderMap) -> Option<String> {
    let challenged = headers
        .get("cf-mitigated")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("challenge"));
    if challenged {
        return Some(format!(
            "blocked by a bot-detection challenge (HTTP {}). The page was not served; its content is not available",
            status.as_u16()
        ));
    }
    (!status.is_success()).then(|| format!("the server answered HTTP {status}"))
}

pub fn truncate_at_boundary(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// The header set a desktop Firefox sends for a top-level page load: many sites challenge or
/// reject requests that look like a bare HTTP library. Only the headers are disguised; the TLS
/// fingerprint is still reqwest's.
fn browser_client() -> reqwest::Client {
    use reqwest::header::{ACCEPT, ACCEPT_ENCODING, ACCEPT_LANGUAGE, HeaderMap, UPGRADE_INSECURE_REQUESTS};
    let mut headers = HeaderMap::new();
    headers.insert(
        ACCEPT,
        HeaderValue::from_static("text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/png,image/svg+xml,*/*;q=0.8"),
    );
    headers.insert(ACCEPT_LANGUAGE, HeaderValue::from_static("en-US,en;q=0.5"));
    headers.insert(ACCEPT_ENCODING, HeaderValue::from_static("gzip, deflate, br, zstd"));
    headers.insert(UPGRADE_INSECURE_REQUESTS, HeaderValue::from_static("1"));
    headers.insert("Sec-Fetch-Dest", HeaderValue::from_static("document"));
    headers.insert("Sec-Fetch-Mode", HeaderValue::from_static("navigate"));
    headers.insert("Sec-Fetch-Site", HeaderValue::from_static("none"));
    headers.insert("Sec-Fetch-User", HeaderValue::from_static("?1"));
    headers.insert("Priority", HeaderValue::from_static("u=0, i"));
    reqwest::Client::builder()
        .user_agent(format!("Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:{v}.0) Gecko/20100101 Firefox/{v}.0", v = FIREFOX_VERSION))
        .default_headers(headers)
        .cookie_provider(Arc::new(ShortLivedJar::new(COOKIE_LIFETIME)))
        .timeout(FETCH_TIMEOUT)
        .build()
        .expect("HTTP client")
}

/// A cookie jar emptied once its first cookie is `COOKIE_LIFETIME` old. Per jar rather than per
/// cookie, because reqwest's `Jar` already does domain and path matching right.
struct ShortLivedJar {
    state: Mutex<(reqwest::cookie::Jar, Option<Instant>)>,
    lifetime: Duration,
}

impl ShortLivedJar {
    fn new(lifetime: Duration) -> Self {
        ShortLivedJar { state: Mutex::new((reqwest::cookie::Jar::default(), None)), lifetime }
    }

    fn expire(&self, state: &mut (reqwest::cookie::Jar, Option<Instant>)) {
        if state.1.is_some_and(|first| first.elapsed() >= self.lifetime) {
            *state = (reqwest::cookie::Jar::default(), None);
        }
    }
}

impl reqwest::cookie::CookieStore for ShortLivedJar {
    fn set_cookies(&self, headers: &mut dyn Iterator<Item = &HeaderValue>, url: &url::Url) {
        let mut headers = headers.peekable();
        if headers.peek().is_none() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        self.expire(&mut state);
        state.1.get_or_insert_with(Instant::now);
        reqwest::cookie::CookieStore::set_cookies(&state.0, &mut headers, url);
    }

    fn cookies(&self, url: &url::Url) -> Option<HeaderValue> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        self.expire(&mut state);
        reqwest::cookie::CookieStore::cookies(&state.0, url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_duckduckgo_redirect() {
        assert_eq!(
            resolve_result_url(
                Some("//duckduckgo.com/l/?uddg=https%3A%2F%2Frust%2Dlang.org%2Ftools%2Finstall%2F&rut=ae4a"),
                "rust-lang.org/tools/install",
            ),
            "https://rust-lang.org/tools/install/"
        );
        assert_eq!(resolve_result_url(None, "example.com/page"), "https://example.com/page");
    }

    #[test]
    fn names_a_cloudflare_challenge_even_on_a_200() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("cf-mitigated", HeaderValue::from_static("challenge"));
        assert!(blocked_reason(reqwest::StatusCode::OK, &headers).unwrap().contains("challenge"));
        assert!(blocked_reason(reqwest::StatusCode::OK, &Default::default()).is_none());
        assert!(blocked_reason(reqwest::StatusCode::NOT_FOUND, &Default::default()).unwrap().contains("404"));
    }

    #[test]
    fn labels_show_the_query_or_url() {
        assert_eq!(label("web_search", r#"{"query":"rust"}"#), "rust");
        assert_eq!(label("web_get", r#"{"url":"https://a.b/"}"#), "https://a.b/");
        assert_eq!(label("web_fetch", r#"{"url":"https://a.b/","prompt":"x"}"#), "https://a.b/");
        assert_eq!(label("edit_file", r#"{"path":"src/main.rs","old_string":"a"}"#), "src/main.rs");
        assert_eq!(label("list_dir", "{}"), "the project folder");
        assert_eq!(label("grep", r#"{"pattern":"fn main","path":"src"}"#), "fn main");
    }

    #[test]
    fn a_label_shows_once_its_string_is_complete() {
        assert_eq!(partial_label("write_file", r#"{"path": "src\\main.rs", "content": "fn ma"#).as_deref(), Some("src\\main.rs"));
        assert_eq!(partial_label("write_file", r#"{"path":"src/ma"#), None);
        assert_eq!(partial_label("write_file", r#"{"content":"x"#), None);
        assert_eq!(partial_label("web_search", r#"{"query":"say \"hi\"","#).as_deref(), Some(r#"say "hi""#));
        assert_eq!(partial_label("grep", ""), None);
    }

    #[test]
    fn offers_only_enabled_tools_and_mentions_only_them() {
        let names = |defs: &Value| -> Vec<String> {
            defs.as_array().unwrap().iter().map(|d| d["function"]["name"].as_str().unwrap().to_string()).collect()
        };
        let shell = Ok(Shell::Cmd);
        let search_fetch = definitions(&["web_search".into(), "web_fetch".into()], &shell);
        assert_eq!(names(&search_fetch), ["web_search", "web_fetch"]);
        assert!(!search_fetch.to_string().contains("web_get"));
        let get_only = definitions(&["web_get".into()], &shell);
        assert_eq!(names(&get_only), ["web_get"]);
        assert!(!get_only.to_string().contains("web_fetch"));
        assert_eq!(names(&definitions(&[], &shell)), Vec::<String>::new());
        // run_command names the shell it runs in.
        let command = definitions(&["read_file".into(), "run_command".into()], &shell);
        assert_eq!(names(&command), ["read_file", "run_command"]);
        assert!(command.to_string().contains("The shell is cmd"));
    }
}
