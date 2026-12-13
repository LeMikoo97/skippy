//! The OpenAI Chat adapter onto the protocol-neutral generation boundary.
use std::convert::Infallible;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use super::*;
use crate::{
    chat::ChatCompletionResponse,
    common::{completion_id, now_unix_secs},
    generation::{GenerationChoice, GenerationRequest},
    responses::pad_to_profile,
};

const SSE_SERIALIZE_FALLBACK: &str = r#"{"error":{"message":"failed to serialize SSE event","type":"server_error","param":null,"code":"internal_server_error"}}"#;

pub(super) async fn chat_completions(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Response, InferenceError> {
    let Json(request) = json_payload(payload)?;
    crate::chat::validate_chat_thinking(request.extra.get("thinking"))?;
    // Wire-level validation sees whether `messages` was present at all; the
    // owned generation request cannot distinguish absent from empty.
    request.validate()?;
    let mut request = GenerationRequest::from(request);
    let class = crate::InferenceRequestClass::from_headers(&headers);
    let header_session = agent_session_from_header(&state.config, &headers)?;
    let trusted_agent_session = header_session.is_some();
    request.set_agent_session(header_session);
    request.validate()?;
    let choices = request.n.unwrap_or(1).max(1) as usize;
    if request.stream {
        if choices > 1 {
            fan_out_stream(
                &state,
                &context,
                class,
                trusted_agent_session,
                request,
                choices,
            )
            .await
        } else {
            single_choice_stream(&state, &context, class, trusted_agent_session, request).await
        }
    } else if choices > 1 {
        fan_out_chat(
            &state,
            &context,
            class,
            trusted_agent_session,
            request,
            choices,
        )
        .await
    } else {
        single_choice_chat(&state, &context, class, trusted_agent_session, request).await
    }
}

/// Serialize one chat chunk as an SSE `data:` event, padded to OpenAI's coarse
/// 256-byte compact-JSON profile unless the caller disabled
/// `stream_options.include_obfuscation`. A serialization or padding failure
/// falls back to the unpadded event rather than failing the stream.
fn json_chunk_event(chunk: &ChatCompletionChunk, obfuscate: bool) -> Result<Event, Infallible> {
    if obfuscate
        && let Ok(mut value) = serde_json::to_value(chunk)
        && pad_to_profile(&mut value)
    {
        return Ok(Event::default()
            .json_data(&value)
            .unwrap_or_else(|_| Event::default().data(SSE_SERIALIZE_FALLBACK)));
    }
    json_event(chunk)
}

/// One response identity for the whole stream: OpenAI reuses one `id`/`created`
/// pair on every chunk, while each [`crate::generation::GenerationEvent`]
/// mints its own.
struct StreamIdentity {
    id: String,
    created: u64,
    obfuscate: bool,
    include_usage: bool,
}

impl StreamIdentity {
    fn new(request: &GenerationRequest) -> Self {
        Self {
            id: completion_id("chatcmpl"),
            created: now_unix_secs(),
            obfuscate: request
                .stream_options
                .as_ref()
                .map(|options| options.include_obfuscation())
                .unwrap_or(true),
            include_usage: request.include_usage(),
        }
    }

    fn stamp(&self, chunk: &mut ChatCompletionChunk) {
        chunk.id = self.id.clone();
        chunk.created = self.created;
    }
}

async fn single_choice_stream(
    state: &FrontendState,
    context: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    request: GenerationRequest,
) -> Result<Response, InferenceError> {
    let identity = Arc::new(StreamIdentity::new(&request));
    let model = request.model.clone();
    let backend_context = request_context(context, class, trusted_agent_session, true);
    let cancellation = backend_context.cancellation_token();
    let stream = call_backend_with_context(
        state.config.lifecycle_observer.clone(),
        context,
        InferenceBackendOperation::ChatCompletionStream,
        "chat_completion_stream",
        state.config.backend_timeout,
        &backend_context,
        state
            .backend
            .chat_completion_stream(request, backend_context.clone()),
    )
    .await?;
    let lifecycle = state.stream_lifecycle(
        context.clone(),
        InferenceBackendOperation::ChatCompletionStream,
    );
    let exchange_id = backend_context.exchange_id();
    if let Some(exchange_id) = exchange_id.clone() {
        lifecycle.record_exchange_id(exchange_id);
    }
    let stream = observe_backend_stream(stream, lifecycle.clone());
    let prelude_identity = identity.clone();
    let prelude_model = model;
    let prelude = stream::once(async move {
        let mut chunk = ChatCompletionChunk::role(prelude_model);
        prelude_identity.stamp(&mut chunk);
        // OpenAI carries "usage": null on the role chunk too when include_usage.
        chunk.emit_usage = prelude_identity.include_usage;
        json_chunk_event(&chunk, prelude_identity.obfuscate)
    });
    let usage_lifecycle = lifecycle.clone();
    let completion_lifecycle = lifecycle.clone();
    let chunk_identity = identity.clone();
    let events = prelude
        .chain(stream.filter_map(move |item| {
            let identity = chunk_identity.clone();
            let usage_lifecycle = usage_lifecycle.clone();
            async move {
                match item {
                    Ok(chunk) => {
                        let mut chunk = ChatCompletionChunk::from(chunk);
                        identity.stamp(&mut chunk);
                        if let Some(usage) = chunk.usage.as_mut() {
                            usage_lifecycle.capture_usage(usage);
                            *usage = usage.clone().with_chat_details();
                        }
                        if !identity.include_usage && chunk.usage.is_some() {
                            None
                        } else {
                            chunk.emit_usage = identity.include_usage;
                            Some(json_chunk_event(&chunk, identity.obfuscate))
                        }
                    }
                    Err(error) => Some(json_event(&error.body())),
                }
            }
        }))
        .chain(stream::once(async move {
            completion_lifecycle.mark_protocol_complete();
            done_event()
        }));
    let mut response = sse_response(events, cancellation, lifecycle);
    if let Some(exchange_id) = exchange_id {
        response
            .extensions_mut()
            .insert(ExchangeIdExtension(exchange_id));
    }
    Ok(response)
}

/// `n > 1` streaming fan-out. The backend generates one choice at a time, so
/// choices stream sequentially under one shared response identity: OpenAI's
/// role-chunk prelude repeats per choice index, every chunk carries its
/// choice index, and one aggregated usage chunk follows the last finish chunk
/// when the caller asked for usage.
#[allow(clippy::too_many_lines)]
async fn fan_out_stream(
    state: &FrontendState,
    context: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    request: GenerationRequest,
    choices: usize,
) -> Result<Response, InferenceError> {
    let identity = Arc::new(StreamIdentity::new(&request));
    let model = request.model.clone();
    let backend_context = request_context(context, class, trusted_agent_session, true);
    let cancellation = backend_context.cancellation_token();
    let lifecycle = state.stream_lifecycle(
        context.clone(),
        InferenceBackendOperation::ChatCompletionStream,
    );
    if let Some(exchange_id) = backend_context.exchange_id() {
        lifecycle.record_exchange_id(exchange_id);
    }

    let aggregate: Arc<Mutex<Option<Usage>>> = Arc::new(Mutex::new(None));
    let aborted = Arc::new(AtomicBool::new(false));

    // OpenAI repeats the role chunk once per choice before the deltas, and
    // with include_usage even the role chunk carries "usage": null.
    let prelude_chunks: Vec<ChatCompletionChunk> = (0..choices)
        .map(|index| {
            let mut chunk = ChatCompletionChunk::role(model.clone());
            identity.stamp(&mut chunk);
            chunk.emit_usage = identity.include_usage;
            for choice in &mut chunk.choices {
                choice.index = index as u32;
            }
            chunk
        })
        .collect();
    let prelude_obfuscate = identity.obfuscate;
    let prelude =
        stream::iter(prelude_chunks).map(move |chunk| json_chunk_event(&chunk, prelude_obfuscate));

    // Owned clones for the closures below: streams must be 'static, so they
    // capture these values, never `state` or the request-local references.
    let choice_backend = state.backend.clone();
    let choice_observer = state.config.lifecycle_observer.clone();
    let choice_timeout = state.config.backend_timeout;
    let choice_context = context.clone();
    let choice_lifecycle = lifecycle.clone();
    let choice_aborted = aborted.clone();
    let choice_request_base = request;
    let choice_index_events = stream::iter(0..choices)
        .then(move |choice_index| {
            let backend = choice_backend.clone();
            let observer = choice_observer.clone();
            let lifecycle = choice_lifecycle.clone();
            let aborted = choice_aborted.clone();
            let context = choice_context.clone();
            let mut choice_request = choice_request_base.clone();
            choice_request.seed = choice_request
                .seed
                .map(|seed| seed.wrapping_add(choice_index as u64));
            async move {
                let result = if aborted.load(Ordering::Acquire) {
                    Ok(Box::pin(stream::empty()) as crate::generation::GenerationEventStream)
                } else {
                    let backend_context =
                        request_context(&context, class, trusted_agent_session, true);
                    call_backend_with_context(
                        observer,
                        &context,
                        InferenceBackendOperation::ChatCompletionStream,
                        "chat_completion_stream",
                        choice_timeout,
                        &backend_context,
                        backend.chat_completion_stream(choice_request, backend_context.clone()),
                    )
                    .await
                    .map(|stream| {
                        Box::pin(observe_backend_stream(stream, lifecycle))
                            as crate::generation::GenerationEventStream
                    })
                };
                (choice_index, result)
            }
        })
        .flat_map(|(index, result)| match result {
            Ok(stream) => futures_util::future::Either::Left(stream.map(move |item| (index, item))),
            Err(error) => {
                futures_util::future::Either::Right(stream::once(
                    async move { (index, Err(error)) },
                ))
            }
        });

    let usage_lifecycle = lifecycle.clone();
    let convert_identity = identity.clone();
    let convert_aggregate = aggregate.clone();
    let convert_aborted = aborted;
    let converted = choice_index_events.filter_map(move |item| {
        let identity = convert_identity.clone();
        let aggregate = convert_aggregate.clone();
        let usage_lifecycle = usage_lifecycle.clone();
        let aborted = convert_aborted.clone();
        async move {
            match item {
                (index, Ok(chunk)) => {
                    let mut chunk = ChatCompletionChunk::from(chunk);
                    identity.stamp(&mut chunk);
                    if let Some(usage) = chunk.usage.as_mut() {
                        usage_lifecycle.capture_usage(usage);
                        let mut aggregate = aggregate.lock().expect("fan-out usage lock");
                        match aggregate.as_mut() {
                            Some(existing) => existing.merge_choice_usage(usage),
                            None => *aggregate = Some(usage.clone()),
                        }
                        // Backend usage chunks are suppressed; one aggregated
                        // usage chunk follows the last finish chunk.
                        return None;
                    }
                    chunk.emit_usage = identity.include_usage;
                    for choice in &mut chunk.choices {
                        choice.index = index as u32;
                    }
                    Some(json_chunk_event(&chunk, identity.obfuscate))
                }
                (_, Err(error)) => {
                    aborted.store(true, Ordering::Release);
                    Some(json_event(&error.body()))
                }
            }
        }
    });

    let final_identity = identity;
    let final_aggregate = aggregate;
    let completion_lifecycle = lifecycle.clone();
    let finalize = stream::once(async move {
        if !final_identity.include_usage {
            return None;
        }
        let usage = final_aggregate.lock().expect("fan-out usage lock").clone();
        let mut chunk = ChatCompletionChunk {
            id: String::new(),
            object: "chat.completion.chunk",
            created: 0,
            model: model.clone(),
            service_tier: "default",
            choices: Vec::new(),
            usage: usage.map(|usage| usage.with_chat_details()),
            emit_usage: true,
            timings: None,
            receipt: None,
        };
        final_identity.stamp(&mut chunk);
        Some(json_chunk_event(&chunk, final_identity.obfuscate))
    })
    .filter_map(|option| async move { option });

    let events = prelude
        .chain(converted)
        .chain(finalize)
        .chain(stream::once(async move {
            completion_lifecycle.mark_protocol_complete();
            done_event()
        }));
    let mut response = sse_response(events, cancellation, lifecycle);
    if let Some(exchange_id) = backend_context.exchange_id() {
        response
            .extensions_mut()
            .insert(ExchangeIdExtension(exchange_id));
    }
    Ok(response)
}

async fn single_choice_chat(
    state: &FrontendState,
    context: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    request: GenerationRequest,
) -> Result<Response, InferenceError> {
    let backend_context = request_context(context, class, trusted_agent_session, false);
    let response = call_backend_with_context(
        state.config.lifecycle_observer.clone(),
        context,
        InferenceBackendOperation::ChatCompletion,
        "chat_completion",
        state.config.backend_timeout,
        &backend_context,
        state
            .backend
            .chat_completion_with_context(request, backend_context.clone()),
    )
    .await?;
    state.response_completed(
        context,
        InferenceBackendOperation::ChatCompletion,
        &response.usage,
    );
    let usage = response.usage.clone();
    let capsule_marker = response.capsule_marker.clone();
    let exchange_id = response.exchange_id.clone();
    let mut http_response =
        json_response_with_usage(ChatCompletionResponse::from(response), &usage);
    if let Some(marker) = capsule_marker {
        http_response
            .extensions_mut()
            .insert(CapsuleMarkerExtension(marker));
    }
    if let Some(exchange_id) = exchange_id {
        http_response
            .extensions_mut()
            .insert(ExchangeIdExtension(exchange_id));
    }
    Ok(http_response)
}

/// `n > 1` non-streaming fan-out: the backend is called once per choice with
/// a shifted seed, and the responses merge into one envelope whose choices
/// are indexed `0..n`. Usage follows OpenAI: the prompt is counted once and
/// completion tokens sum across choices.
async fn fan_out_chat(
    state: &FrontendState,
    context: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    request: GenerationRequest,
    choices: usize,
) -> Result<Response, InferenceError> {
    let mut responses = Vec::with_capacity(choices);
    for choice_index in 0..choices {
        let mut choice_request = request.clone();
        choice_request.seed = choice_request
            .seed
            .map(|seed| seed.wrapping_add(choice_index as u64));
        let backend_context = request_context(context, class, trusted_agent_session, false);
        let response = call_backend_with_context(
            state.config.lifecycle_observer.clone(),
            context,
            InferenceBackendOperation::ChatCompletion,
            "chat_completion",
            state.config.backend_timeout,
            &backend_context,
            state
                .backend
                .chat_completion_with_context(choice_request, backend_context.clone()),
        )
        .await?;
        responses.push(response);
    }

    let mut first = responses.remove(0);
    let mut usage = first.usage.clone();
    let mut merged_choices: Vec<GenerationChoice> = Vec::with_capacity(choices);
    let mut next_index = 0u32;
    for mut choice in std::mem::take(&mut first.choices) {
        choice.index = next_index;
        next_index += 1;
        merged_choices.push(choice);
    }
    for mut response in responses {
        usage.merge_choice_usage(&response.usage);
        for mut choice in std::mem::take(&mut response.choices) {
            choice.index = next_index;
            next_index += 1;
            merged_choices.push(choice);
        }
    }
    first.choices = merged_choices;
    first.usage = usage.clone();
    state.response_completed(context, InferenceBackendOperation::ChatCompletion, &usage);
    let capsule_marker = first.capsule_marker.clone();
    let exchange_id = first.exchange_id.clone();
    let mut http_response = json_response_with_usage(ChatCompletionResponse::from(first), &usage);
    if let Some(marker) = capsule_marker {
        http_response
            .extensions_mut()
            .insert(CapsuleMarkerExtension(marker));
    }
    if let Some(exchange_id) = exchange_id {
        http_response
            .extensions_mut()
            .insert(ExchangeIdExtension(exchange_id));
    }
    Ok(http_response)
}
