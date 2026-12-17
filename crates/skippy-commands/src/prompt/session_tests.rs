//! Whole prompt sessions: a script on the piped side of the prompt, run against
//! a local endpoint that keeps every request the prompt made.

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::Result;
use reqwest::blocking::Client;
use serde_json::{Value, json};

use super::{PromptCommand, PromptInput, run_session};

/// One request the endpoint received: its method and path, and the JSON it
/// carried, or null.
#[derive(Debug, PartialEq)]
struct Request {
    route: String,
    body: Value,
}

impl Request {
    fn models() -> Self {
        Self {
            route: "GET /v1/models".into(),
            body: Value::Null,
        }
    }

    fn chat(model: &str, messages: Value) -> Self {
        Self {
            route: "POST /v1/chat/completions".into(),
            body: json!({
                "model": model,
                "messages": messages,
                "stream": true,
                "stream_options": {"include_usage": true},
            }),
        }
    }

    fn decision(model: &str, input: &str, question: Value) -> Self {
        Self {
            route: "POST /v1/decisions".into(),
            body: json!({"model": model, "input": input, "questions": [question]}),
        }
    }
}

fn user(content: &str) -> Value {
    json!({"role": "user", "content": content})
}

fn assistant(content: &str) -> Value {
    json!({"role": "assistant", "content": content})
}

struct Reply {
    status: &'static str,
    content_type: &'static str,
    body: String,
}

impl Reply {
    fn json(body: Value) -> Self {
        Self {
            status: "200 OK",
            content_type: "application/json",
            body: body.to_string(),
        }
    }

    fn error(status: &'static str, message: &str) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: json!({"error": {"message": message}}).to_string(),
        }
    }

    /// A chat completion stream that says `text` and then finishes.
    fn chat(text: &str) -> Self {
        let delta = json!({"choices": [{"delta": {"content": text}}]});
        Self {
            status: "200 OK",
            content_type: "text/event-stream",
            body: format!("data: {delta}\n\ndata: [DONE]\n\n"),
        }
    }
}

/// A local endpoint that answers each request with `respond` and keeps the
/// requests in the order they arrived.
struct Endpoint {
    url: String,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<Vec<Request>>>,
}

impl Endpoint {
    fn answering(respond: impl Fn(&Request) -> Reply + Send + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut requests = Vec::new();
            // Keep accepting after the expected requests so an unwanted one is kept too.
            while !stopped.load(Ordering::Acquire) && Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        stream
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        stream
                            .set_write_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        let request = read_request(&mut stream);
                        let reply = respond(&request);
                        requests.push(request);
                        write!(
                            stream,
                            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n\
                             Connection: close\r\n\r\n{}",
                            reply.status,
                            reply.content_type,
                            reply.body.len(),
                            reply.body
                        )
                        .unwrap();
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(error) => panic!("fixture accept: {error}"),
                }
            }
            requests
        });
        Self {
            url,
            stop,
            thread: Some(thread),
        }
    }

    fn finish(mut self) -> Vec<Request> {
        self.stop.store(true, Ordering::Release);
        self.thread.take().unwrap().join().unwrap()
    }
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn read_request(stream: &mut TcpStream) -> Request {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 1024];
    let header_end = loop {
        let count = stream
            .read(&mut chunk)
            .expect("bounded fixture header read");
        assert!(count > 0, "request ended before headers");
        bytes.extend_from_slice(&chunk[..count]);
        assert!(bytes.len() <= 32 * 1024, "fixture request cap");
        if let Some(position) = bytes.windows(4).position(|value| value == b"\r\n\r\n") {
            break position + 4;
        }
    };
    let headers = std::str::from_utf8(&bytes[..header_end]).unwrap();
    let route = headers
        .lines()
        .next()
        .and_then(|line| line.strip_suffix(" HTTP/1.1"))
        .expect("an HTTP/1.1 request line")
        .to_owned();
    let length = headers
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    assert!(header_end + length <= 32 * 1024, "fixture request cap");
    while bytes.len() < header_end + length {
        let count = stream.read(&mut chunk).expect("bounded fixture body read");
        assert!(count > 0, "request ended before body");
        bytes.extend_from_slice(&chunk[..count]);
    }
    let body = match &bytes[header_end..header_end + length] {
        [] => Value::Null,
        body => serde_json::from_slice(body).unwrap(),
    };
    Request { route, body }
}

/// Two language models and a decision model: the endpoint lists them, answers
/// a chat with `re: ` and its last message, and answers a decision as
/// `POST /v1/decisions` does.
fn serving(request: &Request) -> Reply {
    match request.route.as_str() {
        "GET /v1/models" => Reply::json(json!({
            "data": [{"id": "clef"}, {"id": "gemma"}, {"id": "qwen"}],
        })),
        "POST /v1/chat/completions" => Reply::chat(&format!("re: {}", last_message(&request.body))),
        "POST /v1/decisions" => Reply::json(decisions(&request.body)),
        route => Reply::error("404 Not Found", &format!("no route {route}")),
    }
}

fn last_message(chat: &Value) -> &str {
    chat["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .and_then(|message| message["content"].as_str())
        .unwrap_or_default()
}

/// The body `POST /v1/decisions` returns for one question, with every field
/// the server sends.
fn decisions(request: &Value) -> Value {
    let answer = match request["questions"][0]["choices"].as_array() {
        None => json!({"type": "predicate", "name": null, "probability": 0.875}),
        Some(choices) => {
            let share = 1.0 / choices.len() as f64;
            let probabilities = choices
                .iter()
                .map(|choice| json!({"value": choice["value"], "probability": share}))
                .collect::<Vec<_>>();
            json!({
                "type": "choice",
                "name": null,
                "choice": choices[0]["value"],
                "probabilities": probabilities,
                "confidence": share,
            })
        }
    };
    json!({
        "model": request["model"],
        "answers": [answer],
        "usage": {
            "input_tokens": 12,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 12,
        },
    })
}

/// Runs the session a pipe would: `lines` is what standard input holds.
fn session(endpoint: &Endpoint, model: &str, lines: &[&str]) -> Result<()> {
    // Plain HTTP on loopback: no trusted roots to load and no proxy to go through.
    let client = Client::builder()
        .tls_certs_only([])
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()?;
    let args = PromptCommand {
        endpoint: endpoint.url.clone(),
        model: None,
        max_new_tokens: None,
        raw: false,
        no_think: false,
        history_path: None,
    };
    let script = lines.join("\n");
    let mut input = PromptInput::Pipe(Box::new(script.as_bytes()));
    run_session(&mut input, &client, &endpoint.url, model.to_owned(), &args)
}

/// The error a session stopped with, causes included.
fn failure(session: Result<()>) -> String {
    format!("{:#}", session.expect_err("the session must stop"))
}

fn needs_action_today() -> Value {
    json!({"type": "predicate", "instructions": "Does this need action today?"})
}

#[test]
fn each_model_keeps_its_own_chat_and_reset_clears_only_the_selected_one() {
    let endpoint = Endpoint::answering(serving);
    let lines = [
        "one",
        ":model gemma",
        "two",
        ":model qwen",
        "three",
        ":reset",
        "four",
        ":model gemma",
        "five",
    ];
    session(&endpoint, "qwen", &lines).unwrap();
    assert_eq!(
        endpoint.finish(),
        [
            Request::chat("qwen", json!([user("one")])),
            Request::models(),
            Request::chat("gemma", json!([user("two")])),
            Request::models(),
            Request::chat(
                "qwen",
                json!([user("one"), assistant("re: one"), user("three")])
            ),
            Request::chat("qwen", json!([user("four")])),
            Request::models(),
            Request::chat(
                "gemma",
                json!([user("two"), assistant("re: two"), user("five")])
            ),
        ]
    );
}

#[test]
fn decision_mode_sends_each_example_with_the_current_question() {
    let endpoint = Endpoint::answering(serving);
    let lines = [
        ":model clef",
        ":decide",
        "Which team should handle this?",
        "billing, technical",
        "I was charged twice.",
        ":decide",
        "Does this need action today?",
        "",
        "The site is down.",
        ":chat",
        ":model qwen",
        "hello",
    ];
    session(&endpoint, "qwen", &lines).unwrap();
    let team = json!({
        "type": "choice",
        "instructions": "Which team should handle this?",
        "choices": [{"value": "billing"}, {"value": "technical"}],
    });
    assert_eq!(
        endpoint.finish(),
        [
            Request::models(),
            Request::decision("clef", "I was charged twice.", team),
            Request::decision("clef", "The site is down.", needs_action_today()),
            Request::models(),
            Request::chat("qwen", json!([user("hello")])),
        ]
    );
}

#[test]
fn a_piped_session_stops_when_a_chat_request_fails() {
    let endpoint = Endpoint::answering(|request| match request.route.as_str() {
        "POST /v1/chat/completions" => Reply::error("500 Internal Server Error", "no slot"),
        _ => serving(request),
    });
    let error = failure(session(&endpoint, "qwen", &["one", "two"]));
    assert!(error.contains("chat/completions returned 500"), "{error}");
    assert_eq!(
        endpoint.finish(),
        [Request::chat("qwen", json!([user("one")]))]
    );
}

#[test]
fn a_piped_session_stops_when_a_decision_is_refused() {
    let endpoint = Endpoint::answering(|request| match request.route.as_str() {
        "POST /v1/decisions" => Reply::error("501 Not Implemented", "qwen answers no decisions"),
        _ => serving(request),
    });
    let lines = [
        ":decide",
        "Does this need action today?",
        "",
        "The site is down.",
        "hello",
    ];
    let error = failure(session(&endpoint, "qwen", &lines));
    assert!(
        error.contains("/decisions returned 501 Not Implemented: qwen answers no decisions"),
        "{error}"
    );
    assert_eq!(
        endpoint.finish(),
        [Request::decision(
            "qwen",
            "The site is down.",
            needs_action_today()
        )]
    );
}

#[test]
fn a_piped_session_stops_at_an_unknown_model() {
    let endpoint = Endpoint::answering(serving);
    let error = failure(session(&endpoint, "qwen", &[":model llama", "hello"]));
    assert!(error.contains("no served model named \"llama\""), "{error}");
    assert_eq!(endpoint.finish(), [Request::models()]);
}

#[test]
fn a_piped_session_stops_when_the_models_cannot_be_listed() {
    let endpoint = Endpoint::answering(|request| match request.route.as_str() {
        "GET /v1/models" => Reply::error("503 Service Unavailable", "still loading"),
        _ => serving(request),
    });
    let error = failure(session(&endpoint, "qwen", &[":model gemma", "hello"]));
    assert!(error.contains("list models"), "{error}");
    assert_eq!(endpoint.finish(), [Request::models()]);
}
