//! Where the prompt declares a tool, apart from whether the sampler allows it.
//!
//! `tools` is the sampler's contract: every tool in it may be called, and
//! `request_tool_names` reads them all. Most chat templates declare every tool at the top
//! of the prompt, so a client that discovers tools mid-conversation rewrites the first
//! message on every discovery, and the prefix it cached for the earlier turns covers
//! nothing of the new prompt.
//!
//! A tool entry may carry `"defer_loading": true`, the field OpenAI's and Anthropic's tool
//! search use for the same purpose: the tool stays in `tools`, is sent in full on every
//! request and stays callable, but it is kept out of the prompt's initial tool declaration
//! and declared where the discovery that found it happened, so the earlier prompt stays
//! byte-identical and its cached prefix is reused. Those APIs expand the definition
//! server-side; Skippy renders the prompt with a chat template, so the server names the
//! deferred tools for the template in `deferred_tool_names`, and the template declares
//! them where it puts deferred tools, typically right after the tool result that found
//! them.
//!
//! The field never reaches the template: it is removed from the tools the template is
//! given, so a template that serialises a whole tool renders what it always did, and
//! `false` renders exactly like an absent field.

use serde_json::{Map, Value};
use skippy_inference_api::generation::GenerationRequest;
use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_runtime::ChatTemplateOptions;

use super::generation::effective_tools_for_choice;

/// The field on a tool entry that keeps it out of the prompt's initial declaration.
const DEFER_LOADING: &str = "defer_loading";
/// The template variable holding the names of the deferred tools.
const DEFERRED_TOOL_NAMES: &str = "deferred_tool_names";

/// What the template is given for a request's tools: the tools in force for the chosen
/// `tool_choice`, and the template kwargs. A tool with `defer_loading: true` is gone from
/// the tools and named in the kwargs' `deferred_tool_names`; nothing deferred leaves both
/// as they were. Without tools, both are left as they were.
pub(in crate::frontend) fn template_inputs(
    request: &GenerationRequest,
    options: &ChatTemplateOptions,
) -> InferenceResult<(Option<String>, Option<String>)> {
    // Validate every entry before `tool_choice` narrows the list, so a malformed field is a
    // 400 whichever tool the request keeps in force.
    if let Some(all) = request.tools.as_ref() {
        deferred_tool_names(all)?;
    }
    let Some(effective) =
        effective_tools_for_choice(request.tools.as_ref(), request.tool_choice.as_ref())
    else {
        return Ok((None, options.chat_template_kwargs.clone()));
    };
    let deferred = deferred_tool_names(&effective)?;
    let tools = without_field(effective);
    let kwargs = match deferred {
        Some(names) => Some(with_deferred_names(
            options.chat_template_kwargs.as_deref(),
            &names,
        )?),
        None => options.chat_template_kwargs.clone(),
    };
    let tools = serde_json::to_string(&tools)
        .map_err(|error| InferenceError::invalid_request(format!("serialize tools: {error}")))?;
    Ok((Some(tools), kwargs))
}

/// The names of the tools with `defer_loading: true`, in order and without repeats; `None`
/// when no tool defers its loading.
fn deferred_tool_names(tools: &Value) -> InferenceResult<Option<Vec<String>>> {
    let Some(entries) = tools.as_array() else {
        return Ok(None);
    };
    let mut names = Vec::<String>::new();
    for entry in entries {
        let Some(flag) = entry.get(DEFER_LOADING) else {
            continue;
        };
        let Some(deferred) = flag.as_bool() else {
            return Err(InferenceError::invalid_request(format!(
                "{DEFER_LOADING} on a tool must be true or false"
            )));
        };
        if !deferred {
            continue;
        }
        let name = entry
            .get("function")
            .and_then(|function| function.get("name"))
            .or_else(|| entry.get("name"))
            .and_then(Value::as_str);
        let Some(name) = name else {
            return Err(InferenceError::invalid_request(format!(
                "a tool with {DEFER_LOADING}: true has no name"
            )));
        };
        if !names.iter().any(|known| known == name) {
            names.push(name.to_owned());
        }
    }
    Ok((!names.is_empty()).then_some(names))
}

/// `tools` without `defer_loading`, whatever its value.
fn without_field(tools: Value) -> Value {
    match tools {
        Value::Array(entries) => Value::Array(
            entries
                .into_iter()
                .map(|entry| match entry {
                    Value::Object(mut fields) => {
                        fields.remove(DEFER_LOADING);
                        Value::Object(fields)
                    }
                    other => other,
                })
                .collect(),
        ),
        other => other,
    }
}

/// The template kwargs with `deferred_tool_names` added beside the request's own. A request
/// that names them itself while deferring tools could disagree with the field, so that is
/// refused; the kwargs-only route stays open to requests that defer nothing.
fn with_deferred_names(kwargs: Option<&str>, names: &[String]) -> InferenceResult<String> {
    let mut fields = match kwargs {
        Some(json) => serde_json::from_str::<Value>(json)
            .map_err(|_| InferenceError::invalid_request("chat_template_kwargs must be an object"))?
            .as_object()
            .cloned()
            .ok_or_else(|| {
                InferenceError::invalid_request("chat_template_kwargs must be an object")
            })?,
        None => Map::new(),
    };
    // `null` means unset: a client that fills every optional field with a default sends it.
    if fields
        .get(DEFERRED_TOOL_NAMES)
        .is_some_and(|value| !value.is_null())
    {
        return Err(InferenceError::invalid_request(format!(
            "{DEFERRED_TOOL_NAMES} is set from tools with {DEFER_LOADING}: true; remove it from chat_template_kwargs"
        )));
    }
    fields.insert(
        DEFERRED_TOOL_NAMES.to_owned(),
        Value::Array(names.iter().cloned().map(Value::String).collect()),
    );
    serde_json::to_string(&Value::Object(fields)).map_err(|error| {
        InferenceError::invalid_request(format!("serialize chat_template_kwargs: {error}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use skippy_inference_api::chat::ChatCompletionRequest;

    fn chat_request(tools: Value, extra: Value) -> GenerationRequest {
        let mut payload = json!({"model": "test", "messages": [{"role": "user", "content": "hi"}], "tools": tools});
        for (key, value) in extra.as_object().expect("extra fields") {
            payload[key] = value.clone();
        }
        serde_json::from_value::<ChatCompletionRequest>(payload)
            .expect("request")
            .into()
    }

    fn search_tool(defer_loading: Option<Value>) -> Value {
        let mut tool = json!({"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}});
        if let Some(defer_loading) = defer_loading {
            tool[DEFER_LOADING] = defer_loading;
        }
        tool
    }

    fn template_options(kwargs: Option<&str>) -> ChatTemplateOptions {
        ChatTemplateOptions {
            chat_template_kwargs: kwargs.map(str::to_owned),
            ..ChatTemplateOptions::default()
        }
    }

    fn parsed(json: &Option<String>) -> Value {
        serde_json::from_str(json.as_deref().unwrap_or("null")).expect("json")
    }

    #[test]
    fn without_tools_the_kwargs_pass_through() {
        let options = template_options(Some(r#"{"reasoning_effort":"low"}"#));
        let (tools, kwargs) =
            template_inputs(&chat_request(Value::Null, json!({})), &options).expect("inputs");
        assert_eq!(tools, None);
        assert_eq!(kwargs.as_deref(), Some(r#"{"reasoning_effort":"low"}"#));
    }

    #[test]
    fn unmarked_tools_reach_the_template_as_they_came() {
        let tools =
            json!([search_tool(None), {"type": "function", "function": {"name": "lookup"}}]);
        let options = template_options(Some(r#"{"custom_mode":7}"#));
        let (given, kwargs) =
            template_inputs(&chat_request(tools.clone(), json!({})), &options).expect("inputs");
        assert_eq!(parsed(&given), tools);
        assert_eq!(parsed(&kwargs), json!({"custom_mode": 7}));
    }

    #[test]
    fn a_deferred_tool_is_named_for_the_template_and_stays_allowed_for_the_sampler() {
        let tools = json!([
            {"type": "function", "function": {"name": "lookup"}},
            search_tool(Some(json!(true))),
            {"defer_loading": true, "name": "append_note", "parameters": {"type": "object"}}
        ]);
        let options = template_options(Some(r#"{"reasoning_effort":"low"}"#));
        let request = chat_request(tools, json!({}));
        let (given, kwargs) = template_inputs(&request, &options).expect("inputs");

        assert_eq!(
            parsed(&given),
            json!([
                {"type": "function", "function": {"name": "lookup"}},
                {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}},
                {"name": "append_note", "parameters": {"type": "object"}}
            ])
        );
        assert_eq!(
            parsed(&kwargs),
            json!({"reasoning_effort": "low", "deferred_tool_names": ["search", "append_note"]})
        );
        assert_eq!(
            super::super::generation::request_tool_names(&request),
            ["lookup", "search", "append_note"]
        );
    }

    #[test]
    fn without_kwargs_the_deferred_names_stand_alone() {
        let (given, kwargs) = template_inputs(
            &chat_request(json!([search_tool(Some(json!(true)))]), json!({})),
            &template_options(None),
        )
        .expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(None)]));
        assert_eq!(
            kwargs.as_deref(),
            Some(r#"{"deferred_tool_names":["search"]}"#)
        );
    }

    #[test]
    fn a_named_choice_keeps_only_the_chosen_tool_and_its_deferral() {
        let tools = json!([{"type": "function", "function": {"name": "lookup"}}, search_tool(Some(json!(true)))]);
        let request = chat_request(
            tools,
            json!({"tool_choice": {"type": "function", "function": {"name": "search"}}}),
        );
        let (given, kwargs) = template_inputs(&request, &template_options(None)).expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(None)]));
        assert_eq!(
            kwargs.as_deref(),
            Some(r#"{"deferred_tool_names":["search"]}"#)
        );

        let request = chat_request(
            json!([{"type": "function", "function": {"name": "lookup"}}, search_tool(Some(json!(true)))]),
            json!({"tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
        );
        let (given, kwargs) = template_inputs(&request, &template_options(None)).expect("inputs");
        assert_eq!(
            parsed(&given),
            json!([{"type": "function", "function": {"name": "lookup"}}])
        );
        assert_eq!(kwargs, None);
    }

    #[test]
    fn the_flag_is_a_boolean() {
        for not_a_boolean in [json!("late"), json!("first"), json!(1), json!(null)] {
            let error = template_inputs(
                &chat_request(json!([search_tool(Some(not_a_boolean))]), json!({})),
                &template_options(None),
            )
            .expect_err("not a boolean");
            assert_eq!(
                error.to_string(),
                "defer_loading on a tool must be true or false"
            );
        }

        // false defers nothing and renders like an absent field.
        let (given, kwargs) = template_inputs(
            &chat_request(json!([search_tool(Some(json!(false)))]), json!({})),
            &template_options(None),
        )
        .expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(None)]));
        assert_eq!(kwargs, None);
    }

    #[test]
    fn a_deferred_tool_needs_a_name() {
        let error = template_inputs(
            &chat_request(
                json!([{"type": "function", "function": {"parameters": {"type": "object"}}, "defer_loading": true}]),
                json!({}),
            ),
            &template_options(None),
        )
        .expect_err("no name");
        assert_eq!(
            error.to_string(),
            "a tool with defer_loading: true has no name"
        );
    }

    #[test]
    fn the_request_cannot_name_deferred_tools_and_defer_them() {
        let error = template_inputs(
            &chat_request(json!([search_tool(Some(json!(true)))]), json!({})),
            &template_options(Some(r#"{"deferred_tool_names":["search"]}"#)),
        )
        .expect_err("two sources");
        assert_eq!(
            error.to_string(),
            "deferred_tool_names is set from tools with defer_loading: true; remove it from chat_template_kwargs"
        );

        // The kwargs-only route is unchanged for a request that defers nothing.
        let (given, kwargs) = template_inputs(
            &chat_request(json!([search_tool(None)]), json!({})),
            &template_options(Some(r#"{"deferred_tool_names":["search"]}"#)),
        )
        .expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(None)]));
        assert_eq!(
            kwargs.as_deref(),
            Some(r#"{"deferred_tool_names":["search"]}"#)
        );
    }

    #[test]
    fn a_null_list_in_the_kwargs_means_unset() {
        let (given, kwargs) = template_inputs(
            &chat_request(json!([search_tool(Some(json!(true)))]), json!({})),
            &template_options(Some(r#"{"deferred_tool_names":null}"#)),
        )
        .expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(None)]));
        assert_eq!(
            kwargs.as_deref(),
            Some(r#"{"deferred_tool_names":["search"]}"#)
        );
    }

    #[test]
    fn a_malformed_flag_is_refused_whatever_tool_choice_keeps_in_force() {
        let error = template_inputs(
            &chat_request(
                json!([
                    {"type": "function", "function": {"name": "lookup"}},
                    search_tool(Some(json!("late")))
                ]),
                json!({"tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
            ),
            &template_options(None),
        )
        .expect_err("validated before narrowing");
        assert_eq!(
            error.to_string(),
            "defer_loading on a tool must be true or false"
        );
    }

    #[test]
    fn kwargs_that_are_not_an_object_are_refused_when_a_tool_is_deferred() {
        let error = template_inputs(
            &chat_request(json!([search_tool(Some(json!(true)))]), json!({})),
            &template_options(Some(r#"[1,2]"#)),
        )
        .expect_err("not an object");
        assert_eq!(error.to_string(), "chat_template_kwargs must be an object");
    }
}
