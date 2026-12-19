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
//! deferred tools in `deferred_tool_names` and groups bound tools by the tool result
//! that discovered them in `deferred_tools_by_call_id`.
//!
//! `defer_loading` is validated both on the tool entry and beside `function`'s fields (the
//! latter wins when both carry valid booleans) and left in `tools_json`. `llama.cpp`'s tool
//! parser normalises effective `defer_loading: true` onto `tool.function.defer_loading` and
//! omits `false` before the template runs, so templates that read the field keep their own
//! placement while templates that serialise `tool | tojson` without filtering `"defer_loading"`
//! emit it. `deferred_tool_call_id` is Skippy's own binding, validated in both places, and
//! stripped before serialising `tools_json`.

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value};
use skippy_inference_api::generation::{GenerationMessage, GenerationRequest};
use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_runtime::ChatTemplateOptions;

use super::generation::effective_tools_for_choice_cow;

/// The field on a tool entry that keeps it out of the prompt's initial declaration.
const DEFER_LOADING: &str = "defer_loading";
const DEFERRED_TOOL_CALL_ID: &str = "deferred_tool_call_id";
/// The template variable holding the names of the deferred tools.
const DEFERRED_TOOL_NAMES: &str = "deferred_tool_names";
const DEFERRED_TOOLS_BY_CALL_ID: &str = "deferred_tools_by_call_id";

/// What the template is given for a request's tools: the tools in force for the chosen
/// `tool_choice`, and the template kwargs. Tools with `defer_loading: true` are
/// named in `deferred_tool_names` and grouped by discovery result when bound.
pub(in crate::frontend) fn template_inputs(
    request: &GenerationRequest,
    options: &ChatTemplateOptions,
) -> InferenceResult<(Option<String>, Option<String>)> {
    let Some(all) = request.tools.as_ref() else {
        return Ok((None, options.chat_template_kwargs.clone()));
    };
    // Check the whole request before choice narrows the tools. Otherwise
    // caller-supplied placement arguments could take over after filtering.
    let all_deferred = collect_deferred_tools(all)?;
    all_deferred.validate_results(&request.messages)?;
    let fields = (!all_deferred.names.is_empty())
        .then(|| validate_deferred_kwargs(options.chat_template_kwargs.as_deref()))
        .transpose()?;

    match effective_tools_for_choice_cow(all, request.tool_choice.as_ref()) {
        Cow::Borrowed(tools) => {
            let kwargs = match fields {
                Some(fields) => Some(with_deferred_tools(fields, &all_deferred)?),
                None => options.chat_template_kwargs.clone(),
            };
            let tools = if all_deferred.has_binding_key {
                let mut owned = tools.clone();
                strip_bindings_in_place(&mut owned);
                serde_json::to_string(&owned)
            } else {
                serde_json::to_string(tools)
            }
            .map_err(|error| {
                InferenceError::invalid_request(format!("serialize tools: {error}"))
            })?;
            Ok((Some(tools), kwargs))
        }
        Cow::Owned(mut effective) => {
            let effective_deferred = collect_deferred_tools(&effective)?;
            let kwargs = match fields {
                Some(fields) if !effective_deferred.names.is_empty() => {
                    Some(with_deferred_tools(fields, &effective_deferred)?)
                }
                _ => options.chat_template_kwargs.clone(),
            };
            if effective_deferred.has_binding_key {
                strip_bindings_in_place(&mut effective);
            }
            let tools = serde_json::to_string(&effective).map_err(|error| {
                InferenceError::invalid_request(format!("serialize tools: {error}"))
            })?;
            Ok((Some(tools), kwargs))
        }
    }
}

#[derive(Default)]
struct DeferredTools<'a> {
    names: Vec<&'a str>,
    call_ids: BTreeMap<&'a str, &'a str>,
    has_binding_key: bool,
}

impl DeferredTools<'_> {
    fn validate_results(&self, messages: &[GenerationMessage]) -> InferenceResult<()> {
        if self.call_ids.is_empty() {
            return Ok(());
        }
        let mut results = BTreeMap::new();
        for message in messages.iter().filter(|message| message.role == "tool") {
            if let Some(id) = message.extra.get("tool_call_id").and_then(Value::as_str) {
                *results.entry(id).or_insert(0usize) += 1;
            }
        }
        for (name, id) in &self.call_ids {
            if results.get(id) != Some(&1) {
                return Err(InferenceError::invalid_request(format!(
                    "{DEFERRED_TOOL_CALL_ID} for {name:?} must identify exactly one tool result"
                )));
            }
        }
        Ok(())
    }

    fn by_call_id(&self) -> BTreeMap<&str, Vec<&str>> {
        let mut results = BTreeMap::<_, Vec<_>>::new();
        for (&name, &id) in &self.call_ids {
            results.entry(id).or_default().push(name);
        }
        results
    }
}

#[derive(Clone, Copy)]
enum ToolDeferralState<'a> {
    Standing,
    Deferred(Option<&'a str>),
}

fn parse_defer_loading(value: Option<&Value>) -> InferenceResult<Option<bool>> {
    value
        .map(|flag| {
            flag.as_bool().ok_or_else(|| {
                InferenceError::invalid_request(format!(
                    "{DEFER_LOADING} on a tool must be true or false"
                ))
            })
        })
        .transpose()
}

fn parse_call_id(value: Option<&Value>) -> InferenceResult<Option<&str>> {
    value
        .map(|id| {
            id.as_str()
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| {
                    InferenceError::invalid_request(format!(
                        "{DEFERRED_TOOL_CALL_ID} must be a non-empty string"
                    ))
                })
        })
        .transpose()
}

fn resolve_entry_call_id<'a>(
    name: &str,
    fn_id: Option<&'a Value>,
    entry_id: Option<&'a Value>,
) -> InferenceResult<Option<&'a str>> {
    let fn_id = parse_call_id(fn_id)?;
    let entry_id = parse_call_id(entry_id)?;
    if fn_id
        .zip(entry_id)
        .is_some_and(|(function_id, outer_id)| function_id != outer_id)
    {
        return Err(InferenceError::invalid_request(format!(
            "conflicting {DEFERRED_TOOL_CALL_ID} values for {name:?}"
        )));
    }
    Ok(fn_id.or(entry_id))
}

/// Validate deferral metadata and keep names in request order.
fn collect_deferred_tools(tools: &Value) -> InferenceResult<DeferredTools<'_>> {
    let mut deferred = DeferredTools::default();
    let Some(entries) = tools.as_array() else {
        return Ok(deferred);
    };
    let mut seen: HashMap<&str, ToolDeferralState<'_>> = HashMap::new();
    for entry in entries {
        let fn_flag = parse_defer_loading(beside_function(entry, DEFER_LOADING))?;
        let entry_flag = parse_defer_loading(entry.get(DEFER_LOADING))?;
        let flag = fn_flag.or(entry_flag).unwrap_or(false);

        let raw_fn_id = beside_function(entry, DEFERRED_TOOL_CALL_ID);
        let raw_entry_id = entry.get(DEFERRED_TOOL_CALL_ID);
        if raw_fn_id.is_some() || raw_entry_id.is_some() {
            deferred.has_binding_key = true;
        }
        // A binding is optional in both places; filter `null` before fallback so a nested `null`
        // does not shadow an entry-level binding.
        let present_fn_id = raw_fn_id.filter(|value| !value.is_null());
        let present_entry_id = raw_entry_id.filter(|value| !value.is_null());

        let raw_name = entry
            .get("function")
            .and_then(|function| function.get("name"))
            .or_else(|| entry.get("name"))
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty());

        if !flag {
            if present_fn_id.is_some() || present_entry_id.is_some() {
                return Err(InferenceError::invalid_request(format!(
                    "{DEFERRED_TOOL_CALL_ID} requires {DEFER_LOADING}: true"
                )));
            }
            if let Some(name) = raw_name {
                match seen.entry(name) {
                    Entry::Occupied(existing)
                        if matches!(existing.get(), ToolDeferralState::Deferred(_)) =>
                    {
                        return Err(InferenceError::invalid_request(format!(
                            "conflicting {DEFER_LOADING} values for {name:?}"
                        )));
                    }
                    Entry::Vacant(slot) => {
                        slot.insert(ToolDeferralState::Standing);
                    }
                    Entry::Occupied(_) => {}
                }
            }
            continue;
        }

        let name = raw_name.ok_or_else(|| {
            InferenceError::invalid_request(format!(
                "a tool with {DEFER_LOADING}: true has no name"
            ))
        })?;
        let call_id = resolve_entry_call_id(name, present_fn_id, present_entry_id)?;

        match seen.entry(name) {
            Entry::Vacant(slot) => {
                slot.insert(ToolDeferralState::Deferred(call_id));
                deferred.names.push(name);
                if let Some(id) = call_id {
                    deferred.call_ids.insert(name, id);
                }
            }
            Entry::Occupied(existing) => match *existing.get() {
                ToolDeferralState::Standing => {
                    return Err(InferenceError::invalid_request(format!(
                        "conflicting {DEFER_LOADING} values for {name:?}"
                    )));
                }
                ToolDeferralState::Deferred(previous) if previous != call_id => {
                    return Err(InferenceError::invalid_request(format!(
                        "conflicting {DEFERRED_TOOL_CALL_ID} values for {name:?}"
                    )));
                }
                ToolDeferralState::Deferred(_) => {}
            },
        }
    }
    Ok(deferred)
}

/// A placement field beside the function's fields wins over the one on the entry, as in
/// llama.cpp's tool parser.
fn beside_function<'a>(entry: &'a Value, key: &str) -> Option<&'a Value> {
    entry.get("function").and_then(|function| function.get(key))
}

/// Strip the result binding before serializing tools for the template: it is consumed into
/// `deferred_tools_by_call_id` and is no template's to render.
fn strip_bindings_in_place(tools: &mut Value) {
    let Some(entries) = tools.as_array_mut() else {
        return;
    };
    for entry in entries {
        if let Some(fields) = entry.as_object_mut() {
            if let Some(Value::Object(function)) = fields.get_mut("function") {
                function.remove(DEFERRED_TOOL_CALL_ID);
            }
            fields.remove(DEFERRED_TOOL_CALL_ID);
        }
    }
}

/// Reserve the placement arguments when any tool opts into deferral.
fn validate_deferred_kwargs(kwargs: Option<&str>) -> InferenceResult<Map<String, Value>> {
    let fields: Map<String, Value> = match kwargs {
        Some(json) => serde_json::from_str(json).map_err(|_| {
            InferenceError::invalid_request("chat_template_kwargs must be an object")
        })?,
        None => Map::new(),
    };
    for key in [DEFERRED_TOOL_NAMES, DEFERRED_TOOLS_BY_CALL_ID] {
        if fields.get(key).is_some_and(|value| !value.is_null()) {
            return Err(InferenceError::invalid_request(format!(
                "{key} is set from tools with {DEFER_LOADING}: true; remove it from chat_template_kwargs"
            )));
        }
    }
    Ok(fields)
}

fn with_deferred_tools(
    mut fields: Map<String, Value>,
    deferred: &DeferredTools<'_>,
) -> InferenceResult<String> {
    fields.insert(
        DEFERRED_TOOL_NAMES.to_owned(),
        serde_json::json!(deferred.names),
    );
    if !deferred.call_ids.is_empty() {
        fields.insert(
            DEFERRED_TOOLS_BY_CALL_ID.to_owned(),
            serde_json::json!(deferred.by_call_id()),
        );
    }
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
        let request = chat_request(tools.clone(), json!({}));
        let (given, kwargs) = template_inputs(&request, &options).expect("inputs");

        assert_eq!(
            parsed(&given),
            tools,
            "the field reaches the template as sent"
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
    fn result_bindings_are_grouped_and_their_ids_never_reach_the_template() {
        let tools = json!([
            {"defer_loading": true, "deferred_tool_call_id": "c2", "name": "append"},
            {"defer_loading": true, "deferred_tool_call_id": "c1", "name": "lookup"},
            {"defer_loading": true, "deferred_tool_call_id": "c1", "name": "fetch"}
        ]);
        let input = json!({"messages": [
            {"role": "tool", "tool_call_id": "c1", "content": "found lookup and fetch"},
            {"role": "tool", "tool_call_id": "c2", "content": "found append"}
        ]});
        let (given, kwargs) = template_inputs(
            &chat_request(tools, input),
            &template_options(Some(r#"{"deferred_tools_by_call_id":null}"#)),
        )
        .expect("template inputs");
        assert_eq!(
            parsed(&given),
            json!([
                {"defer_loading": true, "name": "append"},
                {"defer_loading": true, "name": "lookup"},
                {"defer_loading": true, "name": "fetch"}
            ])
        );
        assert_eq!(
            parsed(&kwargs),
            json!({
                "deferred_tool_names": ["append", "lookup", "fetch"],
                "deferred_tools_by_call_id": {"c1": ["fetch", "lookup"], "c2": ["append"]}
            })
        );
    }

    #[test]
    fn invalid_result_bindings_are_rejected_before_choice_narrows_tools() {
        for (tools, expected) in [
            (
                json!([{"name": "search", "defer_loading": false, "deferred_tool_call_id": "c1"}]),
                "requires",
            ),
            (
                json!([{"name": "search", "defer_loading": true, "deferred_tool_call_id": 7}]),
                "non-empty string",
            ),
            (
                json!([{"name": "search", "defer_loading": true, "deferred_tool_call_id": "missing"}]),
                "exactly one tool result",
            ),
            (
                json!([{"name": "search", "defer_loading": true, "deferred_tool_call_id": "ambiguous"}]),
                "exactly one tool result",
            ),
            (
                json!([
                    {"name": "search", "defer_loading": true, "deferred_tool_call_id": "c1"},
                    {"name": "search", "defer_loading": true, "deferred_tool_call_id": "c2"}
                ]),
                "conflicting",
            ),
        ] {
            let request = chat_request(
                tools,
                json!({
                    "tool_choice": "none",
                    "messages": [
                        {"role": "tool", "tool_call_id": "c1", "content": "first"},
                        {"role": "tool", "tool_call_id": "c2", "content": "second"},
                        {"role": "tool", "tool_call_id": "ambiguous", "content": "third"},
                        {"role": "tool", "tool_call_id": "ambiguous", "content": "fourth"}
                    ]
                }),
            );
            let error =
                template_inputs(&request, &template_options(None)).expect_err("malformed binding");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn without_kwargs_the_deferred_names_stand_alone() {
        let (given, kwargs) = template_inputs(
            &chat_request(json!([search_tool(Some(json!(true)))]), json!({})),
            &template_options(None),
        )
        .expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(Some(json!(true)))]));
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
        assert_eq!(parsed(&given), json!([search_tool(Some(json!(true)))]));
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

        // false defers nothing; the field reaches the template as sent.
        let (given, kwargs) = template_inputs(
            &chat_request(json!([search_tool(Some(json!(false)))]), json!({})),
            &template_options(None),
        )
        .expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(Some(json!(false)))]));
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
    fn the_field_beside_the_function_fields_wins_over_the_one_on_the_entry() {
        let beside = json!({
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {"type": "object"},
                "defer_loading": true,
                "deferred_tool_call_id": "c1"
            }
        });
        let input = json!({"messages": [{"role": "tool", "tool_call_id": "c1", "content": "found search"}]});
        let (given, kwargs) = template_inputs(
            &chat_request(json!([beside]), input),
            &template_options(None),
        )
        .expect("inputs");
        assert_eq!(
            parsed(&kwargs),
            json!({
                "deferred_tool_names": ["search"],
                "deferred_tools_by_call_id": {"c1": ["search"]}
            })
        );
        assert_eq!(
            parsed(&given),
            json!([{
                "type": "function",
                "function": {"name": "search", "parameters": {"type": "object"}, "defer_loading": true}
            }])
        );

        // Where both carry the field, the one beside the function's fields decides.
        let both = json!([{
            "type": "function",
            "function": {"name": "search", "defer_loading": false},
            "defer_loading": true
        }]);
        let (_, kwargs) = template_inputs(&chat_request(both, json!({})), &template_options(None))
            .expect("inputs");
        assert_eq!(kwargs, None);

        // `null` is not a boolean in either place, and the one beside the function's fields
        // decides where both carry the field.
        for tool in [
            json!([{"type": "function", "function": {"name": "search", "defer_loading": "late"}}]),
            json!([{"type": "function", "function": {"name": "search", "defer_loading": null}}]),
            json!([{
                "type": "function",
                "function": {"name": "search", "defer_loading": null},
                "defer_loading": true
            }]),
        ] {
            let error = template_inputs(&chat_request(tool, json!({})), &template_options(None))
                .expect_err("not a boolean");
            assert_eq!(
                error.to_string(),
                "defer_loading on a tool must be true or false"
            );
        }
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
    fn a_named_choice_cannot_bypass_reserved_template_arguments() {
        let request = chat_request(
            json!([
                {"type": "function", "function": {"name": "lookup"}},
                search_tool(Some(json!(true)))
            ]),
            json!({"tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
        );
        for (key, value) in [
            (DEFERRED_TOOL_NAMES, json!(["lookup"])),
            (DEFERRED_TOOLS_BY_CALL_ID, json!({"call_1": ["lookup"]})),
        ] {
            let kwargs = json!({(key): value}).to_string();
            let error =
                template_inputs(&request, &template_options(Some(&kwargs))).expect_err("reserved");
            assert_eq!(
                error.to_string(),
                format!(
                    "{key} is set from tools with defer_loading: true; remove it from chat_template_kwargs"
                )
            );
        }
    }

    #[test]
    fn deferred_names_are_unique_in_first_seen_order() {
        let tools = json!([
            {"name": "zebra", "defer_loading": true},
            {"name": "apple", "defer_loading": true},
            {"name": "zebra", "defer_loading": true},
            {"name": "fig", "defer_loading": true},
            {"name": "apple", "defer_loading": true}
        ]);
        let (_, kwargs) = template_inputs(&chat_request(tools, json!({})), &template_options(None))
            .expect("inputs");
        assert_eq!(
            parsed(&kwargs),
            json!({"deferred_tool_names": ["zebra", "apple", "fig"]})
        );
    }

    #[test]
    fn a_null_list_in_the_kwargs_means_unset() {
        let (given, kwargs) = template_inputs(
            &chat_request(json!([search_tool(Some(json!(true)))]), json!({})),
            &template_options(Some(r#"{"deferred_tool_names":null}"#)),
        )
        .expect("inputs");
        assert_eq!(parsed(&given), json!([search_tool(Some(json!(true)))]));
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

    #[test]
    fn nested_null_binding_does_not_shadow_entry_binding_and_is_stripped() {
        let messages = json!({
            "messages": [{"role": "tool", "tool_call_id": "c1", "content": "found search"}]
        });
        let deferred = json!([{
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {"type": "object"},
                "defer_loading": true,
                "deferred_tool_call_id": null
            },
            "deferred_tool_call_id": "c1"
        }]);
        let (given, kwargs) = template_inputs(
            &chat_request(deferred, messages.clone()),
            &template_options(None),
        )
        .expect("inputs");
        assert_eq!(
            parsed(&kwargs),
            json!({
                "deferred_tool_names": ["search"],
                "deferred_tools_by_call_id": {"c1": ["search"]}
            })
        );
        assert_eq!(
            parsed(&given),
            json!([{
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object"},
                    "defer_loading": true
                }
            }])
        );

        // Nested null must not mask an entry-level binding on a non-deferred tool.
        for tool in [
            json!([{
                "type": "function",
                "function": {"name": "search", "defer_loading": false, "deferred_tool_call_id": null},
                "deferred_tool_call_id": "c1"
            }]),
            json!([{
                "type": "function",
                "function": {"name": "search", "deferred_tool_call_id": null},
                "deferred_tool_call_id": "c1"
            }]),
        ] {
            let error = template_inputs(
                &chat_request(tool, messages.clone()),
                &template_options(None),
            )
            .expect_err("binding requires defer_loading: true");
            assert!(error.to_string().contains("requires"), "{error}");
        }

        // Explicit null binding keys on non-deferred tools are still stripped.
        let (given, kwargs) = template_inputs(
            &chat_request(
                json!([{
                    "type": "function",
                    "function": {"name": "search", "deferred_tool_call_id": null},
                    "deferred_tool_call_id": null
                }]),
                json!({}),
            ),
            &template_options(None),
        )
        .expect("inputs");
        assert_eq!(
            parsed(&given),
            json!([{"type": "function", "function": {"name": "search"}}])
        );
        assert_eq!(kwargs, None);
    }

    #[test]
    fn shadowed_entry_flags_and_same_entry_bindings_are_validated() {
        for tool in [
            json!([{
                "type": "function",
                "function": {"name": "search", "defer_loading": true},
                "defer_loading": "late"
            }]),
            json!([{
                "type": "function",
                "function": {"name": "search", "defer_loading": false},
                "defer_loading": null
            }]),
        ] {
            let error = template_inputs(&chat_request(tool, json!({})), &template_options(None))
                .expect_err("invalid shadowed flag");
            assert_eq!(
                error.to_string(),
                "defer_loading on a tool must be true or false"
            );
        }

        let messages = json!({
            "messages": [
                {"role": "tool", "tool_call_id": "c1", "content": "one"},
                {"role": "tool", "tool_call_id": "c2", "content": "two"}
            ]
        });
        let conflict = json!([{
            "type": "function",
            "function": {"name": "search", "defer_loading": true, "deferred_tool_call_id": "c1"},
            "deferred_tool_call_id": "c2"
        }]);
        let error = template_inputs(
            &chat_request(conflict, messages.clone()),
            &template_options(None),
        )
        .expect_err("conflicting same-entry bindings");
        assert!(error.to_string().contains("conflicting"), "{error}");

        let invalid_outer = json!([{
            "type": "function",
            "function": {"name": "search", "defer_loading": true, "deferred_tool_call_id": "c1"},
            "deferred_tool_call_id": 7
        }]);
        let error = template_inputs(
            &chat_request(invalid_outer, messages.clone()),
            &template_options(None),
        )
        .expect_err("invalid shadowed binding");
        assert!(error.to_string().contains("non-empty string"), "{error}");

        let identical = json!([{
            "type": "function",
            "function": {"name": "search", "defer_loading": true, "deferred_tool_call_id": "c1"},
            "deferred_tool_call_id": "c1"
        }]);
        let (given, kwargs) =
            template_inputs(&chat_request(identical, messages), &template_options(None))
                .expect("identical bindings");
        assert_eq!(
            parsed(&given),
            json!([{"type": "function", "function": {"name": "search", "defer_loading": true}}])
        );
        assert_eq!(
            parsed(&kwargs),
            json!({
                "deferred_tool_names": ["search"],
                "deferred_tools_by_call_id": {"c1": ["search"]}
            })
        );
    }

    #[test]
    fn empty_and_whitespace_deferred_tool_names_are_rejected() {
        for name in ["", "   "] {
            let error = template_inputs(
                &chat_request(
                    json!([{"type": "function", "function": {"name": name}, "defer_loading": true}]),
                    json!({}),
                ),
                &template_options(None),
            )
            .expect_err("blank name");
            assert_eq!(
                error.to_string(),
                "a tool with defer_loading: true has no name"
            );
        }
    }

    #[test]
    fn duplicate_tool_names_must_agree_on_deferral_and_binding() {
        let messages = json!({
            "messages": [{"role": "tool", "tool_call_id": "c1", "content": "one"}]
        });
        for tools in [
            json!([
                {"type": "function", "function": {"name": "search"}},
                {"type": "function", "function": {"name": "search"}, "defer_loading": true}
            ]),
            json!([
                {"type": "function", "function": {"name": "search"}, "defer_loading": true},
                {"type": "function", "function": {"name": "search", "defer_loading": false}}
            ]),
            json!([
                {"type": "function", "function": {"name": "search"}, "defer_loading": true, "deferred_tool_call_id": "c1"},
                {"type": "function", "function": {"name": "search"}, "defer_loading": true}
            ]),
            json!([
                {"type": "function", "function": {"name": "search"}, "defer_loading": true},
                {"type": "function", "function": {"name": "search"}, "defer_loading": true, "deferred_tool_call_id": "c1"}
            ]),
        ] {
            let error = template_inputs(
                &chat_request(tools, messages.clone()),
                &template_options(None),
            )
            .expect_err("conflicting duplicate tool");
            assert!(error.to_string().contains("conflicting"), "{error}");
        }

        let matching = json!([
            {"type": "function", "function": {"name": "search", "description": "a"}, "defer_loading": true, "deferred_tool_call_id": "c1"},
            {"type": "function", "function": {"name": "search", "description": "b"}, "defer_loading": true, "deferred_tool_call_id": "c1"}
        ]);
        let (_, kwargs) =
            template_inputs(&chat_request(matching, messages), &template_options(None))
                .expect("matching duplicate tools");
        assert_eq!(
            parsed(&kwargs),
            json!({
                "deferred_tool_names": ["search"],
                "deferred_tools_by_call_id": {"c1": ["search"]}
            })
        );
    }
}
