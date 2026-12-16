use super::support::*;
use super::*;
use skippy_inference_api::chat::ChatCompletionRequest;

const INKLING_DEFERRED_TEMPLATE: &str =
    include_str!("../../../examples/chat-templates/inkling-2-mini-deferred.jinja");

fn fixture_model_path() -> Result<String> {
    env::var_os("SKIPPY_CHAT_PARSER_TEST_MODEL")
        .context("SKIPPY_CHAT_PARSER_TEST_MODEL is required")
        .map(|path| path.to_string_lossy().into_owned())
}

/// The field's contract through the real template engine, for a field on the entry and for
/// one beside the function's fields: the template is told the deferred tool's name in
/// `deferred_tool_names` and also sees `defer_loading` where the client put it, so a template
/// that reads the field keeps its own placement, and both placements render one prompt.
#[test]
#[ignore = "requires SKIPPY_CHAT_PARSER_TEST_MODEL: a native fixture"]
fn a_deferred_tool_is_declared_where_the_template_puts_it() -> Result<()> {
    let backend = local_openai_backend(
        StageConfig {
            model_path: Some(fixture_model_path()?),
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
    let request = |defer_on_fn: Option<bool>, defer_on_entry: Option<bool>| {
        let mut search = json!({
            "type": "function",
            "function": {"name": "search", "parameters": {"type": "object"}}
        });
        if let Some(flag) = defer_on_fn {
            search["function"]["defer_loading"] = json!(flag);
        }
        if let Some(flag) = defer_on_entry {
            search["defer_loading"] = json!(flag);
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
    let reading_the_field = concat!(
        "top=[{% for tool in tools %}",
        "{% set fn = tool.function if tool.function is defined else tool %}",
        "{% set deferred = (fn.defer_loading is defined and fn.defer_loading) or (tool.defer_loading is defined and tool.defer_loading) %}",
        "{% if not deferred %}{{ fn.name }} {% endif %}",
        "{% if 'deferred_tool_call_id' in tool or 'deferred_tool_call_id' in fn %}BINDING {% endif %}",
        "{% if fn.defer_loading is defined %}FN_DEFER={{ fn.defer_loading }} {% endif %}",
        "{% endfor %}]",
        " deferred=[{% for name in deferred_tool_names | default([]) %}{{ name }} {% endfor %}]",
        " effort={{ reasoning_effort | default('unset') }}",
        "{% for message in messages %} {{ message['role'] }}:{{ message['content'] }}{% endfor %}"
    );

    let deferred = "top=[lookup FN_DEFER=True ] deferred=[search ] effort=low system:You are helpful. user:find my notes";
    assert_eq!(
        render(&request(None, Some(true)), reading_the_field)?,
        deferred
    );
    assert_eq!(
        render(&request(Some(true), None), reading_the_field)?,
        deferred,
        "the field beside the function's fields places the tool like the one on the entry"
    );
    let standing =
        "top=[lookup search ] deferred=[] effort=low system:You are helpful. user:find my notes";
    assert_eq!(
        render(&request(Some(false), None), reading_the_field)?,
        standing
    );
    assert_eq!(
        render(&request(Some(false), Some(true)), reading_the_field)?,
        standing,
        "function-level false overrides entry-level true through llama.cpp normalization"
    );
    Ok(())
}

#[test]
#[ignore = "requires SKIPPY_CHAT_PARSER_TEST_MODEL: an Inkling 2 Mini fixture"]
fn bound_discoveries_append_to_the_inkling_prompt() -> Result<()> {
    let backend = local_openai_backend(
        StageConfig {
            model_path: Some(fixture_model_path()?),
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
    let mut tools = vec![
        json!({"type": "function", "function": {"name": "tool_search"}}),
        json!({"type": "function", "function": {"name": "get"}}),
    ];
    let render_with =
        |messages: &[Value], tools: &[Value], kwargs: Option<&str>| -> Result<String> {
            let request: GenerationRequest =
                serde_json::from_value::<ChatCompletionRequest>(json!({
                    "model": "inkling", "messages": messages, "tools": tools
                }))?
                .into();
            let options = skippy_runtime::ChatTemplateOptions {
                chat_template_kwargs: kwargs.map(str::to_owned),
                ..Default::default()
            };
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
    let render = |messages: &[Value], tools: &[Value]| render_with(messages, tools, None);

    let initial = render(&messages, &tools)?;
    assert!(initial.contains("\"name\":\"get\""));
    messages.extend(discovery("c1", "find the note", "first result"));
    tools.push(bound_tool("lookup_note", "", "c1"));
    tools.push(bound_tool(
        "lookup_note",
        "the second entry under the name",
        "c1",
    ));
    let first = render(&messages, &tools)?;
    messages.push(json!({"role":"assistant","content":"I found the note."}));
    let before_second = render(&messages, &tools)?;
    messages.extend(discovery("c2", "update the note", "second result"));
    tools.insert(0, bound_tool("append_to_note", "", "c2"));
    let second = render(&messages, &tools)?;

    let first_tail = first
        .strip_prefix(&initial)
        .expect("first discovery is append-only");
    let second_tail = second
        .strip_prefix(&before_second)
        .expect("second discovery is append-only");
    assert!(first_tail.contains("<|message_tool|>tool_search<|content_text|>first result"));
    let result_end = first_tail.find("first result").unwrap();
    let first_entry = first_tail.find("\"lookup_note\"").unwrap();
    let second_entry = first_tail.find("the second entry under the name").unwrap();
    assert!(result_end < first_entry && first_entry < second_entry);
    assert_eq!(first_tail.matches("\"lookup_note\"").count(), 2);
    assert!(second_tail.contains("<|message_tool|>tool_search<|content_text|>second result"));
    assert!(
        second_tail.find("second result").unwrap()
            < second_tail.find("\"append_to_note\"").unwrap()
    );
    assert!(!second_tail.contains("\"lookup_note\""));

    let direct_tools = vec![
        json!({"type": "function", "function": {"name": "tool_search"}}),
        json!({"type": "function", "function": {"name": "lookup_note"}}),
    ];
    let direct_kwargs =
        r#"{"deferred_tool_names":[],"deferred_tools_by_call_id":{"c1":["lookup_note"]}}"#;
    let direct = render_with(&messages[..3], &direct_tools, Some(direct_kwargs))?;
    let (standing_head, rest) = direct.split_once("<|message_user|>").unwrap();
    assert!(standing_head.contains("\"lookup_note\""));
    assert!(!rest.contains("\"lookup_note\""));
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

fn bound_tool(name: &str, description: &str, id: &str) -> Value {
    json!({
        "type": "function",
        "function": {"name": name, "description": description},
        "defer_loading": true,
        "deferred_tool_call_id": id
    })
}
