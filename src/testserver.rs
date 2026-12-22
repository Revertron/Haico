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

/// Reads a request up to the end of its body, by its Content-Length.
fn request_body(stream: &mut TcpStream) -> Value {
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
                return serde_json::from_slice(&request[head + 4..]).unwrap_or(Value::Null);
            }
        }
        if n == 0 {
            return Value::Null;
        }
    }
}

fn answer(stream: &mut TcpStream, say: Say, streamed: bool, tokens: usize) {
    let (message, finish) = match say {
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
