//! Interactive client for a running OpenAI-compatible Skippy endpoint.

use std::{
    collections::BTreeMap,
    io::{self, BufRead, BufReader, IsTerminal},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::Client;
use rustyline::{DefaultEditor, error::ReadlineError};
use serde_json::{Value, json};

use crate::console;

mod decision;
mod metrics;
mod models;
#[cfg(test)]
mod session_tests;

use decision::{DecisionQuestion, DecisionSetup};
use metrics::PromptMetrics;

pub struct PromptCommand {
    pub endpoint: String,
    pub model: Option<String>,
    pub max_new_tokens: Option<u32>,
    pub raw: bool,
    pub no_think: bool,
    pub history_path: Option<PathBuf>,
}

pub fn run(args: PromptCommand) -> Result<()> {
    if args.max_new_tokens == Some(0) {
        bail!("--max-new-tokens must be greater than zero");
    }
    let endpoint = args.endpoint.trim_end_matches('/');
    let client = Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .context("build prompt HTTP client")?;
    let model = match args.model.as_deref() {
        Some(model) if !model.trim().is_empty() => model.to_string(),
        Some(_) => bail!("--model cannot be empty"),
        None => models::first(&client, endpoint)?,
    };
    let stdin = io::stdin();
    let mut input = PromptInput::open(&stdin, args.history_path.as_deref())?;
    run_session(&mut input, &client, endpoint, model, &args)?;
    input.save_history(args.history_path.as_deref())
}

fn run_session(
    input: &mut PromptInput<'_>,
    client: &Client,
    endpoint: &str,
    mut model: String,
    args: &PromptCommand,
) -> Result<()> {
    let mut conversations = BTreeMap::new();
    let mut entered = Vec::new();
    let mut question = None;
    console::write_status(&format!(
        "Connected to {endpoint} as {model}. Type :model to list models, :decide to try a decision, or :help for commands."
    ))?;
    loop {
        let label = if question.is_some() {
            "decision> "
        } else {
            "> "
        };
        let line = match input.read_line(label)? {
            PromptLine::Text(line) => line,
            PromptLine::Interrupted => continue,
            PromptLine::Eof => break,
        };
        let text = line.trim();
        if let Some(target) = models::selection(text) {
            let selected = models::select(client, endpoint, &mut model, target);
            report_request(input, ":model", selected)?;
            continue;
        }
        match text {
            "" => continue,
            ":quit" | ":q" | ":exit" => break,
            ":help" => write_help()?,
            ":decide" => match DecisionQuestion::configure(input)? {
                DecisionSetup::Ready(new_question) => {
                    question = Some(new_question);
                    console::write_status(
                        "Enter an example, or type :decide to change the question.",
                    )?;
                }
                DecisionSetup::Cancelled => {}
                DecisionSetup::Eof => break,
            },
            ":chat" => {
                question = None;
                let mode = if args.raw { "Raw prompt" } else { "Chat" };
                console::write_status(&format!("{mode} mode."))?;
            }
            ":reset" => {
                conversations.remove(&model);
                console::write_status("Chat reset.")?;
            }
            ":history" => {
                for (index, prompt) in entered.iter().enumerate() {
                    console::write_line(&format!("{}: {prompt}", index + 1))?;
                }
            }
            _ => {
                input.remember(text)?;
                entered.push(text.to_string());
                if let Some(question) = &question {
                    match question.evaluate(client, endpoint, &model, text) {
                        Ok(answer) => console::write_line(&format!("  {answer}"))?,
                        Err(error) => report_request(input, "Decision request", Err(error))?,
                    }
                } else {
                    let messages = conversations.entry(model.clone()).or_default();
                    let result = complete(client, endpoint, &model, text, messages, args);
                    report_request(input, "Request", result)?;
                }
            }
        }
    }
    Ok(())
}

fn complete(
    client: &Client,
    endpoint: &str,
    model: &str,
    text: &str,
    messages: &mut Vec<Value>,
    args: &PromptCommand,
) -> Result<()> {
    if args.raw {
        let body = request_body(model, text, &[], args);
        stream_completion(client, endpoint, "completions", body, true)?;
    } else {
        messages.push(json!({"role": "user", "content": text}));
        let body = request_body(model, text, messages, args);
        let assistant = match stream_completion(client, endpoint, "chat/completions", body, false) {
            Ok(assistant) => assistant,
            Err(error) => {
                messages.pop();
                return Err(error);
            }
        };
        messages.push(json!({"role": "assistant", "content": assistant}));
    }
    Ok(())
}

fn report_request(input: &PromptInput<'_>, label: &str, result: Result<()>) -> Result<()> {
    match result {
        Err(error) if matches!(input, PromptInput::Terminal(_)) => {
            console::write_status(&format!("{label} failed. {error:#}"))?;
            Ok(())
        }
        result => result,
    }
}

fn write_help() -> Result<()> {
    console::write_status(
        ":model [ID]  List served models or select one\n\
         :decide      Set a question and score examples\n\
         :chat        Return to chat or raw prompts\n\
         :reset       Clear chat context for the selected model\n\
         :history     Show inputs from this session\n\
         :quit        Exit the prompt",
    )?;
    Ok(())
}

enum PromptLine {
    Text(String),
    Interrupted,
    Eof,
}

enum PromptInput<'a> {
    Terminal(Box<DefaultEditor>),
    /// Lines from anything that is not a terminal: piped standard input, or a
    /// script in a test.
    Pipe(Box<dyn BufRead + 'a>),
}

impl<'a> PromptInput<'a> {
    fn open(stdin: &'a io::Stdin, history_path: Option<&Path>) -> Result<Self> {
        if !stdin.is_terminal() {
            return Ok(Self::Pipe(Box::new(stdin.lock())));
        }
        let mut editor = DefaultEditor::new().context("initialize prompt history")?;
        if let Some(path) = history_path.filter(|path| path.exists()) {
            editor.load_history(path).context("load prompt history")?;
        }
        Ok(Self::Terminal(Box::new(editor)))
    }

    fn read_line(&mut self, label: &str) -> Result<PromptLine> {
        match self {
            Self::Terminal(editor) => match editor.readline(label) {
                Ok(line) => Ok(PromptLine::Text(line)),
                Err(ReadlineError::Eof) => Ok(PromptLine::Eof),
                Err(ReadlineError::Interrupted) => {
                    console::write_status("^C")?;
                    Ok(PromptLine::Interrupted)
                }
                Err(error) => Err(error).context("read prompt"),
            },
            Self::Pipe(reader) => {
                let mut line = String::new();
                if reader.read_line(&mut line).context("read prompt")? == 0 {
                    Ok(PromptLine::Eof)
                } else {
                    Ok(PromptLine::Text(line))
                }
            }
        }
    }

    fn remember(&mut self, text: &str) -> Result<()> {
        if let Self::Terminal(editor) = self {
            editor.add_history_entry(text)?;
        }
        Ok(())
    }

    fn save_history(&mut self, path: Option<&Path>) -> Result<()> {
        if let (Self::Terminal(editor), Some(path)) = (self, path) {
            editor.save_history(path).context("save prompt history")?;
        }
        Ok(())
    }
}

fn request_body(model: &str, input: &str, messages: &[Value], args: &PromptCommand) -> Value {
    let mut body = if args.raw {
        json!({"model": model, "prompt": input, "stream": true})
    } else {
        json!({"model": model, "messages": messages, "stream": true})
    };
    if let Some(tokens) = args.max_new_tokens {
        body["max_tokens"] = json!(tokens);
    }
    if args.no_think {
        body["reasoning_effort"] = json!("none");
    }
    body["stream_options"] = json!({"include_usage": true});
    body
}

fn stream_completion(
    client: &Client,
    endpoint: &str,
    route: &str,
    body: Value,
    raw: bool,
) -> Result<String> {
    let started = Instant::now();
    let response = client
        .post(format!("{endpoint}/{route}"))
        .json(&body)
        .send()
        .with_context(|| format!("request {route}"))?;
    if !response.status().is_success() {
        let status = response.status();
        let detail = response.text().unwrap_or_default();
        bail!("{route} returned {status}: {detail}");
    }
    print_stream(BufReader::new(response), raw, started)
}

fn print_stream(reader: impl BufRead, raw: bool, started: Instant) -> Result<String> {
    let mut metrics = PromptMetrics::default();
    let result = read_stream(reader, raw, started, &mut metrics, |text| {
        console::write_text(text).context("write completion")
    });
    console::write_line("")?;
    console::write_prompt_stats(&metrics.footer(started.elapsed(), result.is_err()))?;
    result
}

fn read_stream(
    reader: impl BufRead,
    raw: bool,
    started: Instant,
    metrics: &mut PromptMetrics,
    mut write_text: impl FnMut(&str) -> Result<()>,
) -> Result<String> {
    let mut output = String::new();
    let mut done = false;
    for line in reader.lines() {
        let line = line.context("read completion stream")?;
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            done = true;
            break;
        }
        let chunk: Value = serde_json::from_str(data).context("parse completion event")?;
        if let Some(error) = chunk.get("error") {
            bail!("completion stream failed: {error}");
        }
        metrics.observe(&chunk, raw, started.elapsed());
        let text = if raw {
            chunk["choices"][0]["text"].as_str()
        } else {
            chunk["choices"][0]["delta"]["content"].as_str()
        };
        if let Some(text) = text {
            write_text(text)?;
            output.push_str(text);
        }
    }
    ensure!(done, "completion stream ended before [DONE]");
    Ok(output)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn collect_stream(body: &[u8], raw: bool) -> Result<String> {
        read_stream(
            Cursor::new(body),
            raw,
            Instant::now(),
            &mut PromptMetrics::default(),
            |_| Ok(()),
        )
    }

    #[test]
    fn prompt_requests_inherit_server_defaults_unless_explicitly_overridden() {
        for raw in [false, true] {
            for max_new_tokens in [None, Some(4096)] {
                let args = PromptCommand {
                    endpoint: String::new(),
                    model: None,
                    max_new_tokens,
                    raw,
                    no_think: false,
                    history_path: None,
                };
                let body = request_body("model", "hello", &[], &args);
                assert_eq!(
                    body.get("max_tokens").and_then(Value::as_u64),
                    max_new_tokens.map(u64::from)
                );
                assert!(body.get("temperature").is_none());
                assert!(body.get("reasoning_effort").is_none());
            }
        }
    }

    #[test]
    fn chat_stream_requires_done_after_content() {
        let complete =
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: [DONE]\n";
        assert_eq!(collect_stream(complete, false).unwrap(), "hello");
        let truncated = b"data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n";
        assert!(
            collect_stream(truncated, false)
                .unwrap_err()
                .to_string()
                .contains("before [DONE]")
        );
    }

    #[test]
    fn raw_stream_reads_completion_text() {
        let body = b"data: {\"choices\":[{\"text\":\"answer\"}]}\n\ndata: [DONE]\n";
        assert_eq!(collect_stream(body, true).unwrap(), "answer");
    }

    #[test]
    fn both_request_modes_ask_for_final_usage() {
        for raw in [false, true] {
            let args = PromptCommand {
                endpoint: String::new(),
                model: None,
                max_new_tokens: Default::default(),
                raw,
                no_think: false,
                history_path: None,
            };
            assert_eq!(
                request_body("model", "hello", &[], &args)["stream_options"],
                json!({"include_usage": true})
            );
        }
    }

    #[test]
    fn stream_writes_deltas_and_collects_usage_before_done() {
        let body = b"data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\ndata: [DONE]\n";
        let mut metrics = PromptMetrics::default();
        let mut deltas = Vec::new();
        let output = read_stream(
            Cursor::new(body),
            false,
            Instant::now(),
            &mut metrics,
            |text| {
                deltas.push(text.to_owned());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(deltas, ["hel", "lo"]);
        assert_eq!(output, "hello");
        assert!(
            metrics
                .footer(Duration::from_secs(1), false)
                .contains("10 in / 2 out · ♻️ Cached 8 (80%)")
        );
    }
}
