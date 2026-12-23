//! A scripted model server for tests: answers each chat request with the next line of the
//! script, and keeps what it was asked.

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What the server answers one request with.
pub enum Say {
    Text(&'static str),
    /// Tool calls, as (name, arguments).
    Calls(Vec<(&'static str, Value)>),
    /// The answer that follows, after this thinking.
    Thinks(&'static str, Box<Say>),
    /// The answer that follows, after a while.
    Late(Duration, Box<Say>),
    /// An error the client doesn't retry.
    Refuse(&'static str),
}

pub struct Served {
    pub url: String,
    /// The body of every request so far.
    pub asked: Arc<Mutex<Vec<Value>>>,
}

impl Served {
    /// The messages of request `n`, as "role: content" with a call shown by its name.
    pub fn messages(&self, n: usize) -> Vec<String> {
        let asked = self.asked.lock().unwrap();
        let messages = asked[n]["messages"].as_array().unwrap();
        messages
            .iter()
            .map(|m| {
                let calls = m["tool_calls"].as_array().into_iter().flatten();
                let calls: String = calls.map(|c| format!("[{}]", c["function"]["name"].as_str().unwrap())).collect();
                format!("{}: {}{calls}", m["role"].as_str().unwrap(), m["content"].as_str().unwrap_or_default())
            })
            .collect()
    }

    pub fn count(&self) -> usize {
        self.asked.lock().unwrap().len()
    }
}

pub fn serve(script: Vec<Say>) -> Served {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = asked.clone();
    std::thread::spawn(move || {
        for say in script {
            let (mut stream, body) = loop {
                let Ok((mut stream, _)) = listener.accept() else { return };
                let body = request_body(&mut stream);
                // Asked on the side once a new chat's first answer is in: no line of the script.
                if !body["messages"][0]["content"].as_str().is_some_and(|c| c.starts_with("Write a title")) {
                    break (stream, body);
                }
                answer(&mut stream, Say::Text("A title"), false, 1);
            };
            let streamed = body["stream"] == true;
            let tokens = body["messages"].to_string().len() / 4;
            log.lock().unwrap().push(body);
            answer(&mut stream, say, streamed, tokens);
        }
    });
    Served { url, asked }
}

/// Answers one request with this, and gives the whole request as text.
pub fn serve_http(status: &'static str, body: &'static str) -> (String, Arc<Mutex<String>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/hook", listener.local_addr().unwrap());
    let got = Arc::new(Mutex::new(String::new()));
    let sink = got.clone();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else { return };
        *sink.lock().unwrap() = String::from_utf8_lossy(&request(&mut stream)).into_owned();
        let _ = write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    });
    (url, got)
}

/// The command line of a hook that says this and exits with `code`. The texts are in files, or the
/// shell would take the quotes out of JSON.
pub fn hook_script(dir: &std::path::Path, name: &str, stdout: &str, stderr: &str, code: i32) -> String {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(format!("{name}.out")), stdout).unwrap();
    std::fs::write(dir.join(format!("{name}.err")), stderr).unwrap();
    let (file, run, text) = if cfg!(windows) {
        let text = format!("@echo off\r\ntype \"%~dp0{name}.out\"\r\ntype \"%~dp0{name}.err\" 1>&2\r\nexit /b {code}\r\n");
        (dir.join(format!("{name}.cmd")), "", text)
    } else {
        let text = format!("d=$(dirname \"$0\")\ncat \"$d/{name}.out\"\ncat \"$d/{name}.err\" >&2\nexit {code}\n");
        (dir.join(format!("{name}.sh")), "sh ", text)
    };
    std::fs::write(&file, text).unwrap();
    format!("{run}\"{}\"", file.display())
}

/// The body of a request, as JSON.
fn request_body(stream: &mut TcpStream) -> Value {
    let request = request(stream);
    let head = request.windows(4).position(|w| w == b"\r\n\r\n").map_or(request.len(), |head| head + 4);
    serde_json::from_slice(&request[head..]).unwrap_or(Value::Null)
}

/// Reads a request up to the end of its body, by its Content-Length.
fn request(stream: &mut TcpStream) -> Vec<u8> {
    let mut request = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = stream.read(&mut buf).unwrap_or(0);
        request.extend_from_slice(&buf[..n]);
        if let Some(head) = request.windows(4).position(|w| w == b"\r\n\r\n") {
            let length: usize = String::from_utf8_lossy(&request[..head])
                .lines()
                .find_map(|l| l.to_lowercase().strip_prefix("content-length:").and_then(|v| v.trim().parse().ok()))
                .unwrap_or(0);
            if request.len() >= head + 4 + length {
                return request;
            }
        }
        if n == 0 {
            return Vec::new();
        }
    }
}

fn answer(stream: &mut TcpStream, say: Say, streamed: bool, tokens: usize) {
    let (thinking, say) = match say {
        Say::Thinks(thinking, say) => (Some(thinking), *say),
        say => (None, say),
    };
    let (mut message, finish) = match say {
        Say::Thinks(..) => unreachable!("a reply thinks once"),
        Say::Late(delay, say) => {
            std::thread::sleep(delay);
            return answer(stream, *say, streamed, tokens);
        }
        Say::Refuse(why) => {
            let body = json!({ "error": { "message": why } }).to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            return;
        }
        Say::Text(text) => (json!({ "role": "assistant", "content": text }), "stop"),
        Say::Calls(calls) => {
            let calls: Vec<Value> = calls
                .into_iter()
                .enumerate()
                .map(|(i, (name, args))| {
                    json!({ "index": i, "id": format!("c{i}"), "function": { "name": name, "arguments": args.to_string() } })
                })
                .collect();
            (json!({ "role": "assistant", "content": "", "tool_calls": calls }), "tool_calls")
        }
    };
    if let Some(thinking) = thinking {
        message["reasoning_content"] = json!(thinking);
    }
    let usage = json!({ "prompt_tokens": tokens, "completion_tokens": 10, "total_tokens": tokens + 10 });
    let (kind, body) = if streamed {
        let event = json!({ "choices": [{ "delta": message, "finish_reason": finish }], "usage": usage });
        ("text/event-stream", format!("data: {event}\n\ndata: [DONE]\n\n"))
    } else {
        let whole = json!({ "choices": [{ "message": message, "finish_reason": finish }], "usage": usage });
        ("application/json", whole.to_string())
    };
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

/// A server that answers each request by what it asks, all at the same time, for turns whose
/// requests come in no fixed order. `most` gets the most requests it ever had at once.
pub fn serve_by(answers: impl Fn(&Value) -> Say + Send + Sync + 'static) -> (Served, Arc<Mutex<usize>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let (now, most) = (Arc::new(Mutex::new(0usize)), Arc::new(Mutex::new(0usize)));
    let (log, answers, highest) = (asked.clone(), Arc::new(answers), most.clone());
    std::thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            let (log, answers, now, highest) = (log.clone(), answers.clone(), now.clone(), highest.clone());
            std::thread::spawn(move || {
                let body = request_body(&mut stream);
                {
                    let mut now = now.lock().unwrap();
                    *now += 1;
                    let mut highest = highest.lock().unwrap();
                    *highest = (*highest).max(*now);
                }
                let (say, streamed) = (answers(&body), body["stream"] == true);
                let tokens = body["messages"].to_string().len() / 4;
                log.lock().unwrap().push(body);
                // Counted out before the answer is sent: the client's next request can come before
                // this thread runs again.
                let say = match say {
                    Say::Late(delay, say) => {
                        std::thread::sleep(delay);
                        *say
                    }
                    say => say,
                };
                *now.lock().unwrap() -= 1;
                answer(&mut stream, say, streamed, tokens);
            });
        }
    });
    (Served { url, asked }, most)
}

/// An MCP server at a URL with these tools, which answers a call with what `answer` gives for the
/// tool's name and arguments. `asked` gets every message it is sent.
pub fn serve_mcp(tools: Value, answer: impl Fn(&str, &Value) -> Value + Send + 'static) -> Served {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = asked.clone();
    std::thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            let body = request_body(&mut stream);
            let result = match body["method"].as_str() {
                Some("initialize") => json!({
                    "protocolVersion": body["params"]["protocolVersion"],
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "test", "version": "1" },
                }),
                Some("tools/list") => json!({ "tools": tools }),
                Some("tools/call") => {
                    answer(body["params"]["name"].as_str().unwrap_or_default(), &body["params"]["arguments"])
                }
                _ => Value::Null,
            };
            let (status, text) = match (body.is_null(), &body["id"]) {
                // The stream it could send messages of its own on, which it has none of.
                (true, _) => ("405 Method Not Allowed", String::new()),
                (_, Value::Null) => ("202 Accepted", String::new()),
                (_, id) => ("200 OK", json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string()),
            };
            if !body.is_null() {
                log.lock().unwrap().push(body);
            }
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                text.len()
            );
        }
    });
    Served { url, asked }
}
