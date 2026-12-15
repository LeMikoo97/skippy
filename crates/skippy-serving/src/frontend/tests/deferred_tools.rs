use super::support::*;
use super::*;
use skippy_inference_api::chat::ChatCompletionRequest;

const INKLING_DEFERRED_TEMPLATE: &str =
    include_str!("../../../examples/chat-templates/inkling-2-mini-deferred.jinja");

/// The field's contract through the real template engine: the template is told the
/// deferred tool's name in `deferred_tool_names` and never sees `defer_loading`, beside
/// whatever kwargs the request sent; a template that ignores `deferred_tool_names` renders
/// a deferred request exactly as it rendered the same request before the field existed.
#[test]
fn a_deferred_tool_is_declared_where_the_template_puts_it_when_a_native_fixture_is_set()
-> Result<()> {
    let Some(model_path) = env::var_os("SKIPPY_CHAT_PARSER_TEST_MODEL") else {
        eprintln!(
            "set SKIPPY_CHAT_PARSER_TEST_MODEL to a native fixture to exercise template rendering"
        );
        return Ok(());
    };
    let backend = local_openai_backend(
        StageConfig {
            model_path: Some(model_path.to_string_lossy().into_owned()),
            model_id: "deferred-tool-loading-fixture".into(),
            layer_start: 0,
            layer_end: 2,
            lane_count: 1,
            ctx_size: 128,
            n_gpu_layers: 0,
            native_mtp_enabled: false,
            ..prefix_cache_test_config()
        },
        "deferred-tool-loading-fixture",
    )?;
    let reader = crate::runtime_state::panic_recovery::lock_runtime(&backend.runtime)
        .model
        .reader();
    let request = |deferred: bool| {
        let mut search = json!({"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}});
        if deferred {
            search["defer_loading"] = json!(true);
        }
        serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "find my notes"}
            ],
            "tools": [
                {"type": "function", "function": {"name": "lookup"}},
                search
            ]
        }))
        .unwrap()
        .into()
    };
    let render = |request: &GenerationRequest, template: &str| -> Result<String> {
        let options = skippy_runtime::ChatTemplateOptions {
            chat_template_kwargs: Some(r#"{"reasoning_effort":"low"}"#.to_string()),
            ..skippy_runtime::ChatTemplateOptions::default()
        };
        let (tools_json, chat_template_kwargs) =
            crate::frontend::tool_declaration::template_inputs(request, &options)?;
        let rendered = reader.apply_chat_template_json(
            r#"[{"role":"system","content":"You are helpful."},{"role":"user","content":"find my notes"}]"#,
            skippy_runtime::ChatTemplateJsonOptions {
                chat_template_kwargs,
                tools_json,
                chat_template: Some(template.to_string()),
                ..skippy_runtime::ChatTemplateJsonOptions::default()
            },
        )?;
        Ok(rendered.prompt)
    };
    let declaring_deferred = concat!(
        "tools=[{% for tool in tools %}{% if 'defer_loading' in tool %}FIELD {% endif %}{{ tool['function']['name'] }} {% endfor %}]",
        " deferred=[{% for name in deferred_tool_names | default([]) %}{{ name }} {% endfor %}]",
        " effort={{ reasoning_effort | default('unset') }}",
        "{% for message in messages %} {{ message['role'] }}:{{ message['content'] }}{% endfor %}"
    );
    let ignoring_deferred = concat!(
        "{% for tool in tools %}{% if 'defer_loading' in tool %}FIELD {% endif %}{{ tool['function']['name'] }} {% endfor %}",
        "{% for message in messages %} {{ message['role'] }}:{{ message['content'] }}{% endfor %}"
    );

    let deferred = render(&request(true), declaring_deferred)?;
    assert_eq!(
        deferred,
        "tools=[lookup search ] deferred=[search ] effort=low system:You are helpful. user:find my notes"
    );
    assert_eq!(
        render(&request(false), declaring_deferred)?,
        "tools=[lookup search ] deferred=[] effort=low system:You are helpful. user:find my notes"
    );
    assert_eq!(
        render(&request(true), ignoring_deferred)?,
        render(&request(false), ignoring_deferred)?,
        "a template that ignores deferred_tool_names must render what it always did"
    );
    Ok(())
}

#[test]
fn bound_discoveries_append_to_the_inkling_prompt_when_a_native_fixture_is_set() -> Result<()> {
    let Some(model_path) = env::var_os("SKIPPY_CHAT_PARSER_TEST_MODEL") else {
        eprintln!("set SKIPPY_CHAT_PARSER_TEST_MODEL to an Inkling 2 Mini fixture");
        return Ok(());
    };
    let backend = local_openai_backend(
        StageConfig {
            model_path: Some(model_path.to_string_lossy().into_owned()),
            model_id: "inkling-deferred-discovery-fixture".into(),
            layer_start: 0,
            layer_end: 2,
            lane_count: 1,
            ctx_size: 128,
            n_gpu_layers: 0,
            native_mtp_enabled: false,
            ..prefix_cache_test_config()
        },
        "inkling-deferred-discovery-fixture",
    )?;
    let reader = crate::runtime_state::panic_recovery::lock_runtime(&backend.runtime)
        .model
        .reader();
    let mut messages = vec![json!({"role": "user", "content": "Find and update a note."})];
    let mut tools = vec![json!({"type": "function", "function": {"name": "tool_search"}})];
    let render = |messages: &[Value], tools: &[Value]| -> Result<String> {
        let request: GenerationRequest = serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "inkling", "messages": messages, "tools": tools
        }))?
        .into();
        let options = skippy_runtime::ChatTemplateOptions::default();
        let (tools_json, chat_template_kwargs) =
            crate::frontend::tool_declaration::template_inputs(&request, &options)?;
        let rendered = reader.apply_chat_template_json(
            &serde_json::to_string(messages)?,
            skippy_runtime::ChatTemplateJsonOptions {
                add_assistant: false,
                chat_template: Some(INKLING_DEFERRED_TEMPLATE.to_owned()),
                tools_json,
                chat_template_kwargs,
                ..Default::default()
            },
        )?;
        Ok(rendered.prompt)
    };

    let initial = render(&messages, &tools)?;
    messages.extend(discovery("c1", "find the note", "first result"));
    tools.push(bound_tool("lookup_note", "c1"));
    let first = render(&messages, &tools)?;
    messages.push(json!({"role":"assistant","content":"I found the note."}));
    let before_second = render(&messages, &tools)?;
    messages.extend(discovery("c2", "update the note", "second result"));
    tools.insert(0, bound_tool("append_to_note", "c2"));
    let second = render(&messages, &tools)?;

    let first_tail = first
        .strip_prefix(&initial)
        .expect("first discovery is append-only");
    let second_tail = second
        .strip_prefix(&before_second)
        .expect("second discovery is append-only");
    assert!(first_tail.find("first result").unwrap() < first_tail.find("\"lookup_note\"").unwrap());
    assert!(
        second_tail.find("second result").unwrap()
            < second_tail.find("\"append_to_note\"").unwrap()
    );
    assert!(!second_tail.contains("\"lookup_note\""));
    Ok(())
}

fn discovery(id: &str, query: &str, result: &str) -> [Value; 2] {
    [
        json!({
            "role": "assistant",
            "tool_calls": [{
                "id": id, "type": "function",
                "function": {"name": "tool_search", "arguments": {"query": query}}
            }]
        }),
        json!({"role": "tool", "tool_call_id": id, "content": result}),
    ]
}

fn bound_tool(name: &str, id: &str) -> Value {
    json!({
        "type": "function",
        "function": {"name": name},
        "defer_loading": true,
        "deferred_tool_call_id": id
    })
}
