use super::*;
use crate::runtime_state::panic_recovery::lock_runtime;
use skippy_inference_api::{
    MAX_EMBEDDING_INPUT_TOKENS, MAX_EMBEDDING_REQUEST_TOKENS, embedding_input_error,
};

/// Refuse token ids the native vocabulary lookup cannot index, and bound the
/// whole request, before any decode runs.
///
/// Callers may supply token ids directly, so this is the only place that
/// separates a client mistake (400) from a backend fault (502). The native
/// decoder is only reached once every id is inside the vocabulary.
pub(super) fn validate_embedding_tokens(
    inputs: &[Vec<i32>],
    vocabulary_size: usize,
    batched: bool,
) -> InferenceResult<()> {
    let mut total = 0usize;
    for (index, tokens) in inputs.iter().enumerate() {
        let member = batched.then_some(index);
        if tokens.is_empty() {
            return Err(embedding_input_error(
                member,
                "array tokens cannot be empty",
            ));
        }
        if let Some(token) = tokens
            .iter()
            .copied()
            .find(|token| usize::try_from(*token).map_or(true, |token| token >= vocabulary_size))
        {
            return Err(embedding_input_error(
                member,
                format!("token id {token} is outside the vocabulary of {vocabulary_size} tokens"),
            ));
        }
        total = total.saturating_add(tokens.len());
    }
    if total > MAX_EMBEDDING_REQUEST_TOKENS {
        return Err(InferenceError::invalid_request(format!(
            "Requested {total} tokens, max {MAX_EMBEDDING_REQUEST_TOKENS} tokens per request"
        ))
        .with_code("max_tokens_per_request")
        .with_param("input"));
    }
    Ok(())
}

/// Refuse an input longer than the batch the model can decode in one pass or
/// OpenAI's documented per-input length, and state whichever limit applies so
/// the client need not probe for it.
pub(super) fn validate_embedding_token_capacity(
    inputs: &[Vec<i32>],
    input_limit: usize,
    batched: bool,
) -> InferenceResult<()> {
    // Text is measured here, after tokenization. A model whose decode batch is
    // shorter than OpenAI's documented limit bounds the request itself; the
    // documented limit bounds a request whose model could take more.
    let limit = input_limit.min(MAX_EMBEDDING_INPUT_TOKENS);
    for (index, tokens) in inputs.iter().enumerate() {
        if tokens.len() > limit {
            return Err(embedding_input_error(
                batched.then_some(index),
                format!(
                    "maximum input length is {limit} tokens; this input has {}",
                    tokens.len()
                ),
            ));
        }
    }
    Ok(())
}

/// Reject an invalid model descriptor before allocating any embedding sessions.
pub(super) fn embedding_output_dimensions(dimensions: u32) -> InferenceResult<usize> {
    if dimensions == 0 {
        return Err(InferenceError::backend(
            "model did not report an embedding output dimension",
        ));
    }
    usize::try_from(dimensions)
        .map_err(|_| InferenceError::backend("embedding dimensions exceed usize"))
}

/// Validate the same documents that execution consumes before estimating admission.
pub(super) fn rerank_prompt_tokens_estimate(request: &RerankRequest) -> InferenceResult<usize> {
    request.validate()?;
    request
        .documents
        .iter()
        .map(|document| {
            document
                .text()
                .map(|text| request.query.len().saturating_add(text.len()).div_ceil(3))
        })
        .try_fold(1, |estimate, next| next.map(|tokens| estimate.max(tokens)))
}

/// Stop a native batch between items when its owning HTTP request is cancelled.
pub(super) fn collect_workload_batch<I, T, F>(
    items: I,
    cancellation: &skippy_inference_api::CancellationToken,
    mut run_item: F,
) -> anyhow::Result<Vec<T>>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> anyhow::Result<T>,
{
    let mut results = Vec::new();
    for item in items {
        // Native calls cannot be interrupted mid-item; stop before the next
        // one so a disconnected client does not hold the runtime for a batch.
        if cancellation.is_cancelled() {
            return Err(request_cancelled_error().into());
        }
        results.push(run_item(item)?);
    }
    Ok(results)
}

/// One unit of embedding work handed to the runner.
pub(super) enum EmbeddingRun<'a> {
    /// Inputs decoded together under one native packed decode.
    Pack(&'a [&'a [i32]]),
    /// One input too long for the pack budget, decoded on its own.
    Single(&'a [i32]),
}

/// Decode embedding inputs in packed batches, stopping between decodes when the
/// request is cancelled.
///
/// A pack carries at most `max_inputs` inputs and `pack_tokens` tokens, which is
/// what one native packed decode admits. An input longer than that decodes on
/// its own, because a batch cannot share its mask. Inputs keep their request
/// index, so the response order does not depend on how the batches fell. One
/// runner closure handles both shapes, so the caller keeps a single mutable
/// borrow of the runtime across the whole request.
pub(super) fn collect_packed_embeddings(
    inputs: &[Vec<i32>],
    max_inputs: usize,
    pack_tokens: usize,
    cancellation: &skippy_inference_api::CancellationToken,
    run: &mut dyn FnMut(EmbeddingRun<'_>) -> anyhow::Result<Vec<Vec<f32>>>,
) -> anyhow::Result<Vec<Embedding>> {
    let mut embeddings = Vec::with_capacity(inputs.len());
    let mut at = 0usize;
    while at < inputs.len() {
        // Native calls cannot be interrupted mid-decode; stop before the next
        // one so a disconnected client does not hold the runtime for a batch.
        if cancellation.is_cancelled() {
            return Err(request_cancelled_error().into());
        }
        let end;
        let vectors = if inputs[at].len() > pack_tokens {
            // The pack budget trades attention work for fewer native decodes;
            // it is not a capacity limit, so a longer input decodes alone and
            // is bounded only by what the lane itself admits.
            end = at + 1;
            run(EmbeddingRun::Single(&inputs[at]))?
        } else {
            let mut stop = at;
            let mut tokens = 0usize;
            while stop < inputs.len() && stop - at < max_inputs {
                let next = tokens + inputs[stop].len();
                if next > pack_tokens {
                    break;
                }
                tokens = next;
                stop += 1;
            }
            end = stop;
            let pack: Vec<&[i32]> = inputs[at..end].iter().map(Vec::as_slice).collect();
            run(EmbeddingRun::Pack(&pack))?
        };
        if vectors.len() != end - at {
            anyhow::bail!(
                "native embedding decode returned {} vectors for {} inputs",
                vectors.len(),
                end - at
            );
        }
        for (offset, values) in vectors.into_iter().enumerate() {
            embeddings.push(Embedding {
                values,
                index: at + offset,
            });
        }
        at = end;
    }
    Ok(embeddings)
}

/// Preserve structured frontend errors while adding context to native failures.
fn workload_error(error: anyhow::Error) -> InferenceError {
    if let Some(openai_error) = error.downcast_ref::<InferenceError>() {
        return openai_error.clone();
    }
    InferenceError::backend(format!("workload execution failed: {error:#}"))
}

/// Accept only the implemented default speaker; do not reinterpret voice as language.
pub(super) fn validate_speech_voice(voice: &str) -> InferenceResult<()> {
    if voice == "default" {
        Ok(())
    } else {
        Err(InferenceError::unsupported(
            "native speech synthesis currently supports only voice 'default'; speaker selection is not implemented",
        )
        .with_param("voice"))
    }
}

impl StageOpenAiBackend {
    /// Recognize complete local models in both standalone and embedded serving modes.
    pub(in crate::frontend) fn has_unsplit_full_model_topology(&self) -> bool {
        /// Accept full-model execution only when the topology has no remote stage boundaries.
        fn is_unsplit(config: &skippy_protocol::StageConfig) -> bool {
            config.stage_index == 0
                && config.layer_start == 0
                && config.layer_end > 0
                && config.resident_tensor_names.is_empty()
                && config.upstream.is_none()
                && config.downstream.is_none()
        }

        // The mesh serves a complete local GGUF through EmbeddedStageZero as
        // well as through LocalRuntime. The mode name alone cannot tell us
        // whether model execution is distributed.
        is_unsplit(&self.config)
            && match &self.mode {
                InferenceBackendMode::LocalRuntime => true,
                InferenceBackendMode::EmbeddedStageZero { config, .. } => is_unsplit(config),
            }
    }

    /// Run audio transcription or English translation through a full-model projector.
    pub(super) async fn audio_to_text(
        &self,
        request: AudioTranscriptionRequest,
        translate_to_english: bool,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        self.ensure_model(&request.model)?;
        // Generation models with an audio encoder return plain text; refuse
        // timed formats before spending the transcription.
        if request.needs_segment_timing() {
            return Err(InferenceError::unsupported(format!(
                "response_format '{}' needs a model that reports segment timing",
                request.response_format
            )));
        }
        if !self.has_unsplit_full_model_topology() {
            return Err(InferenceError::unsupported(
                "audio transcription currently requires an unsplit local runtime",
            ));
        }
        {
            let runtime = lock_runtime(&self.runtime);
            if runtime.input_activation_boundary().is_some()
                || runtime.output_activation_boundary().is_some()
                || !runtime.has_media_projector()
            {
                return Err(InferenceError::unsupported(
                    "model does not expose full-model multimodal audio input",
                ));
            }
        }

        let instruction = audio_text_instruction(&request, translate_to_english);
        let mut chat_request = GenerationRequest {
            model: request.model.clone(),
            messages: vec![audio_text_user_message(instruction)],
            temperature: request.temperature,
            ..Default::default()
        };
        let request_defaults = self.request_defaults.snapshot();
        apply_chat_request_defaults(&mut chat_request, &request_defaults)?;
        let template_options = chat_template_options(&chat_request, &request_defaults)?;
        let mut prompt = self
            .prepare_chat_prompt_offloaded(&chat_request, template_options, context.clone())
            .await?;
        prompt.media = vec![MediaInput {
            bytes: request.file,
        }];
        let sampling = sampling_config(
            chat_request.temperature,
            chat_request.top_p,
            chat_request.presence_penalty,
            chat_request.frequency_penalty,
            chat_request.seed,
            chat_request.logit_bias.as_ref(),
            &chat_request.extra,
        )?
        .with_penalty_windows_within(self.ctx_size);
        let ids = generation_ids(InferenceCacheHints::default(), None, &context);
        let output = self
            .run_generation(
                prompt,
                GenerationTokenLimit::from_request(None, self.default_max_tokens),
                None,
                sampling,
                None,
                context,
                ids,
            )
            .await?;
        Ok(AudioTranscriptionResponse::text(audio_transcript_text(
            &output.text,
        )))
    }

    /// Reject split execution and mismatched native workload descriptors before work.
    pub(in crate::frontend) fn ensure_local_workload(
        &self,
        expected: ModelWorkload,
    ) -> InferenceResult<WorkloadInfo> {
        if !self.has_unsplit_full_model_topology() {
            return Err(InferenceError::unsupported(
                "non-chat workloads currently require an unsplit local runtime",
            ));
        }
        let runtime = lock_runtime(&self.runtime);
        if runtime.input_activation_boundary().is_some()
            || runtime.output_activation_boundary().is_some()
        {
            return Err(InferenceError::unsupported(
                "non-chat workloads currently require an unsplit full model",
            ));
        }
        let info = runtime
            .workload_info()
            .map_err(|error| InferenceError::backend(format!("read model workload: {error:#}")))?;
        if info.kind != expected {
            return Err(InferenceError::unsupported(format!(
                "model workload is {:?}; endpoint requires {:?}",
                info.kind, expected
            )));
        }
        Ok(info)
    }

    /// Tokenize text batches with the loaded vocabulary, preserving supplied
    /// token IDs. Returns the inputs and whether they came from a batch, so a
    /// refusal can name the member only when there is more than one.
    pub(super) fn prepare_embedding_inputs(
        &self,
        request: EmbeddingsRequest,
    ) -> InferenceResult<(Vec<Vec<i32>>, bool)> {
        let reader = lock_runtime(&self.runtime).model.reader();
        let (inputs, batched) = match request.input {
            EmbeddingInput::Text(text) => (
                vec![reader.tokenize(&text, true).map_err(|error| {
                    InferenceError::backend(format!("tokenize embedding: {error:#}"))
                })?],
                false,
            ),
            EmbeddingInput::Texts(texts) => (
                texts
                    .into_iter()
                    .map(|text| {
                        reader.tokenize(&text, true).map_err(|error| {
                            InferenceError::backend(format!("tokenize embedding: {error:#}"))
                        })
                    })
                    .collect::<InferenceResult<Vec<_>>>()?,
                true,
            ),
            EmbeddingInput::Tokens(tokens) => (vec![tokens], false),
            EmbeddingInput::TokenArrays(tokens) => (tokens, true),
        };
        let vocabulary_size = reader.vocabulary_size().map_err(|error| {
            InferenceError::backend(format!("read embedding vocabulary: {error:#}"))
        })?;
        validate_embedding_tokens(&inputs, vocabulary_size, batched)?;
        Ok((inputs, batched))
    }

    /// Execute admitted blocking work with cancellation, slot ownership, and cleanup.
    pub(super) async fn run_local_workload<T, F>(
        &self,
        context: InferenceRequestContext,
        ids: InferenceGenerationIds,
        prompt_tokens: usize,
        work: F,
    ) -> InferenceResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut crate::runtime_state::RuntimeState, &str) -> anyhow::Result<T>
            + Send
            + 'static,
    {
        let cancellation = context.cancellation_token();
        let (permit, session_permit) = self
            .acquire_generation_admission(
                &ids,
                &cancellation,
                GenerationAdmissionWork::new(prompt_tokens.max(1), 0),
                GenerationAdmissionScheduling::default(),
            )
            .await?;
        let runtime = Arc::clone(&self.runtime);
        let session_id = ids.session_id_string();
        let worker_context = context.clone();
        let result = run_blocking_generation_worker(permit, context, move |token| {
            let _session_permit = session_permit;
            if token.is_cancelled() {
                return Err(request_cancelled_error());
            }
            let mut runtime = lock_runtime(&runtime);
            let result = work(&mut runtime, &session_id).map_err(workload_error);
            let cleanup = runtime.drop_session_timed(&session_id).map_err(|error| {
                InferenceError::backend(format!("workload session cleanup failed: {error:#}"))
            });
            match (result, cleanup) {
                (Ok(value), Ok(_)) => Ok(value),
                (Err(error), _) => Err(error),
                (Ok(_), Err(error)) => Err(error),
            }
        })
        .await
        .map_err(|error| InferenceError::backend(format!("workload task failed: {error}")))?;
        if worker_context.is_cancelled() {
            Err(request_cancelled_error())
        } else {
            result
        }
    }
}

/// Remove only recognized model-generated transcript wrappers.
fn audio_transcript_text(raw: &str) -> String {
    let text = raw.trim();
    for prefix in ["The text is:", "The audio is:"] {
        if let Some(quoted) = text.strip_prefix(prefix).map(str::trim)
            && let Some(inner) = quoted
                .strip_prefix('"')
                .and_then(|value| value.strip_suffix('"'))
        {
            return inner.to_string();
        }
    }
    text.to_string()
}

/// Choose the transcription or translation instruction without changing supplied context.
fn audio_text_instruction(
    request: &AudioTranscriptionRequest,
    translate_to_english: bool,
) -> String {
    let mut instruction = if translate_to_english {
        "Translate the supplied audio into English. Return only the English translation."
            .to_string()
    } else {
        let language = request
            .language
            .as_deref()
            .filter(|language| !language.trim().is_empty())
            .map_or_else(String::new, |language| format!(" (language: {language})"));
        format!("Transcribe audio to text{language}")
    };
    if let Some(prompt) = request
        .prompt
        .as_deref()
        .filter(|prompt| !prompt.trim().is_empty())
    {
        instruction.push_str(" Use this context when resolving names or terminology: ");
        instruction.push_str(prompt);
    }
    instruction
}

/// Place the audio marker after the task instruction and optional prompt.
fn audio_text_user_message(
    instruction: String,
) -> skippy_inference_api::generation::GenerationMessage {
    skippy_inference_api::generation::GenerationMessage {
        role: "user".to_string(),
        // The audio marker must follow the instruction. Upstream llama.cpp's
        // transcription route appends the media marker to the user prompt;
        // reversing these parts can make Ultravox ignore the supplied audio.
        content: Some(skippy_inference_api::MessageContent::Parts(vec![
            skippy_inference_api::MessageContentPart {
                content_type: "text".to_string(),
                text: Some(instruction),
                extra: BTreeMap::new(),
            },
            skippy_inference_api::MessageContentPart {
                content_type: "input_audio".to_string(),
                text: None,
                extra: BTreeMap::from([(
                    "input_audio".to_string(),
                    json!({"data": "AA==", "format": "wav"}),
                )]),
            },
        ])),
        extra: BTreeMap::new(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    /// Reject zero output width before reserving a native embedding session.
    fn invalid_embedding_dimensions_are_rejected_at_admission() {
        assert!(
            super::embedding_output_dimensions(0)
                .unwrap_err()
                .body()
                .error
                .message
                .contains("did not report")
        );
        assert_eq!(super::embedding_output_dimensions(768).unwrap(), 768);
    }

    #[test]
    /// Cost estimation must validate every document, including entries after valid ones.
    fn rerank_estimate_rejects_invalid_documents_before_workload_admission() {
        let mut request: skippy_inference_api::RerankRequest =
            serde_json::from_value(serde_json::json!({
                "model": "rank", "query": "query", "documents": ["text", {"title": "no text"}]
            }))
            .unwrap();
        assert!(super::rerank_prompt_tokens_estimate(&request).is_err());
        request.documents.pop();
        assert_eq!(super::rerank_prompt_tokens_estimate(&request).unwrap(), 3);
    }

    use super::{
        EmbeddingRun, audio_text_instruction, audio_text_user_message, audio_transcript_text,
        collect_packed_embeddings, collect_workload_batch, validate_speech_voice, workload_error,
    };
    use skippy_inference_api::{AudioTranscriptionRequest, CancellationToken, MessageContent};

    #[test]
    /// A request longer than one packed decode splits into packs that respect
    /// both limits and keeps every input at its request index.
    fn packed_embeddings_respect_both_limits_and_keep_request_order() {
        let inputs = vec![vec![1_i32, 2, 3], vec![4, 5, 6], vec![7, 8], vec![9]];
        let mut packs = Vec::new();
        let embeddings =
            collect_packed_embeddings(&inputs, 2, 6, &CancellationToken::new(), &mut |work| {
                let EmbeddingRun::Pack(pack) = work else {
                    unreachable!("no input exceeds the pack budget")
                };
                packs.push(pack.iter().map(|input| input.to_vec()).collect::<Vec<_>>());
                Ok(pack.iter().map(|input| vec![input.len() as f32]).collect())
            })
            .unwrap();
        assert_eq!(
            packs,
            vec![
                vec![vec![1, 2, 3], vec![4, 5, 6]],
                vec![vec![7, 8], vec![9]],
            ]
        );
        let indexes: Vec<usize> = embeddings.iter().map(|embedding| embedding.index).collect();
        assert_eq!(indexes, vec![0, 1, 2, 3]);
        assert_eq!(embeddings[3].values, vec![1.0]);
    }

    #[test]
    /// A cancelled request must not decode another pack.
    fn packed_embeddings_stop_between_packs_when_cancelled() {
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let calls = std::cell::Cell::new(0_usize);
        let error = collect_packed_embeddings(&[vec![1_i32]], 1, 4, &cancellation, &mut |_| {
            calls.set(calls.get() + 1);
            Ok(vec![vec![1.0]])
        })
        .unwrap_err();
        assert_eq!(calls.get(), 0);
        assert!(error.to_string().contains("cancelled"));
    }

    #[test]
    /// An input longer than a pack decodes alone and keeps its request index.
    fn packed_embeddings_decode_an_input_over_the_pack_budget_alone() {
        let inputs = vec![vec![1_i32, 2, 3], vec![4, 5], vec![6, 7]];
        let mut singles = Vec::new();
        let embeddings =
            collect_packed_embeddings(&inputs, 4, 2, &CancellationToken::new(), &mut |work| {
                match work {
                    EmbeddingRun::Pack(pack) => {
                        Ok(pack.iter().map(|input| vec![input.len() as f32]).collect())
                    }
                    EmbeddingRun::Single(tokens) => {
                        singles.push(tokens.to_vec());
                        Ok(vec![vec![99.0]])
                    }
                }
            })
            .unwrap();
        assert_eq!(singles, vec![vec![1, 2, 3]]);
        let indexes: Vec<usize> = embeddings.iter().map(|embedding| embedding.index).collect();
        assert_eq!(indexes, vec![0, 1, 2]);
        assert_eq!(embeddings[0].values, vec![99.0]);
        assert_eq!(embeddings[2].values, vec![2.0]);
    }

    #[test]
    /// A native decode that answers the wrong number of vectors is a hard error.
    fn packed_embeddings_reject_a_short_native_result() {
        let error = collect_packed_embeddings(
            &[vec![1_i32], vec![2]],
            4,
            8,
            &CancellationToken::new(),
            &mut |_| Ok(Vec::new()),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("0 vectors for 2 inputs"),
            "{error}"
        );
    }

    /// Construct a bounded transcription request for prompt and normalization tests.
    fn audio_request() -> AudioTranscriptionRequest {
        AudioTranscriptionRequest {
            model: "ultravox".to_string(),
            file: vec![1],
            filename: Some("sample.wav".to_string()),
            language: None,
            prompt: None,
            response_format: "json".to_string(),
            temperature: Some(0.0),
        }
    }

    #[test]
    /// Default transcription uses the reference prompt with its audio marker last.
    fn transcription_uses_upstream_default_prompt_before_audio_marker() {
        let instruction = audio_text_instruction(&audio_request(), false);
        assert_eq!(instruction, "Transcribe audio to text");

        let message = audio_text_user_message(instruction);
        let Some(MessageContent::Parts(parts)) = message.content else {
            panic!("audio request must use multipart chat content");
        };
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].content_type, "text");
        assert_eq!(parts[0].text.as_deref(), Some("Transcribe audio to text"));
        assert_eq!(parts[1].content_type, "input_audio");
        assert!(parts[1].extra.contains_key("input_audio"));
    }

    #[test]
    /// Normalize confirmed decoration without deleting ordinary transcript content.
    fn transcription_removes_only_confirmed_quoted_ultravox_wrappers() {
        assert_eq!(
            audio_transcript_text("The text is: \"The mesh is ready\""),
            "The mesh is ready"
        );
        assert_eq!(
            audio_transcript_text("The audio is: \"The mesh is ready\""),
            "The mesh is ready"
        );
        assert_eq!(
            audio_transcript_text("  The mesh is ready  "),
            "The mesh is ready"
        );
        assert_eq!(
            audio_transcript_text("The text is: The mesh is ready"),
            "The text is: The mesh is ready"
        );
        assert_eq!(
            audio_transcript_text("I heard: \"The mesh is ready\""),
            "I heard: \"The mesh is ready\""
        );
    }

    #[test]
    /// Empty native output remains empty rather than becoming fabricated transcript text.
    fn transcription_preserves_empty_text_without_an_artificial_wrapper() {
        assert_eq!(audio_transcript_text("   "), "");
        assert_eq!(audio_transcript_text("The text is: \"\""), "");
        assert_eq!(audio_transcript_text("The audio is: \"\""), "");
    }

    #[test]
    /// Task selection and user context must not move the media marker ahead of instructions.
    fn translation_and_explicit_context_keep_audio_marker_last() {
        let mut request = audio_request();
        request.language = Some("German".to_string());
        request.prompt = Some("Skippy".to_string());
        assert_eq!(
            audio_text_instruction(&request, false),
            "Transcribe audio to text (language: German) Use this context when resolving names or terminology: Skippy"
        );

        let instruction = audio_text_instruction(&request, true);
        assert!(instruction.starts_with("Translate the supplied audio into English."));
        let message = audio_text_user_message(instruction);
        let Some(MessageContent::Parts(parts)) = message.content else {
            panic!("audio translation must use multipart chat content");
        };
        assert_eq!(parts[0].content_type, "text");
        assert_eq!(parts[1].content_type, "input_audio");
    }

    #[test]
    /// Voice selection must not be silently repurposed as a language selector.
    fn speech_voice_rejects_unsupported_speakers_without_reinterpreting_language() {
        validate_speech_voice("default").expect("the default native speaker is supported");

        for voice in ["alloy", "english", ""] {
            let error = validate_speech_voice(voice).expect_err("speaker selection is unsupported");
            assert_eq!(
                error.body().error.code.as_deref(),
                Some("unsupported_model_feature")
            );
            assert_eq!(error.body().error.param.as_deref(), Some("voice"));
            assert!(error.body().error.message.contains("voice 'default'"));
        }
    }

    #[test]
    /// Cancellation between batch items prevents any further native execution.
    fn workload_batch_stops_before_the_next_native_call_after_cancellation() {
        let cancellation = skippy_inference_api::CancellationToken::new();
        let mut calls = 0;
        let result = collect_workload_batch(0..3, &cancellation, |item| {
            calls += 1;
            cancellation.cancel();
            Ok(item)
        });
        let error = result.expect_err("the remaining batch must stop after cancellation");
        assert_eq!(calls, 1);
        assert_eq!(
            workload_error(error).body().error.code.as_deref(),
            Some("request_cancelled")
        );
    }

    #[test]
    /// Refuse an id the native lookup cannot index, naming the member.
    fn embedding_tokens_are_validated_against_the_vocabulary_before_decode() {
        super::validate_embedding_tokens(&[vec![0, 31], vec![31]], 32, true)
            .expect("ids below the vocabulary size are valid");
        for (inputs, location) in [
            (vec![vec![1], vec![0, 32]], "input[1]"),
            (vec![vec![-1]], "input[0]"),
        ] {
            let error = super::validate_embedding_tokens(&inputs, 32, true)
                .expect_err("out-of-vocabulary ids must be refused");
            assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
            assert!(error.body().error.message.contains(location));
            assert_eq!(error.body().error.param.as_deref(), Some(location));
        }
    }

    #[test]
    /// Refuse a request whose inputs sum past OpenAI's per-request token cap.
    fn embedding_request_rejects_more_than_the_total_token_cap() {
        let tokens = vec![0; 300_001];
        let error = super::validate_embedding_tokens(&[tokens], 32, false)
            .expect_err("oversized request must be refused");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(
            error.body().error.code.as_deref(),
            Some("max_tokens_per_request")
        );
    }

    #[test]
    /// Refuse an input longer than the decode capacity, and state the limit.
    fn embedding_token_capacity_names_the_input_and_the_limit() {
        super::validate_embedding_token_capacity(&[vec![0; 8]], 8, false)
            .expect("an input at the limit is admitted");
        let error = super::validate_embedding_token_capacity(&[vec![0; 9]], 8, false)
            .expect_err("an input over the limit must be refused");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(
            error
                .body()
                .error
                .message
                .contains("maximum input length is 8")
        );
        assert_eq!(error.body().error.param.as_deref(), Some("input"));
        let batched = super::validate_embedding_token_capacity(&[vec![0; 8], vec![0; 9]], 8, true)
            .expect_err("the second member exceeds the limit");
        assert!(batched.body().error.message.contains("input[1]"));
    }

    #[test]
    /// A model whose batch could take more than OpenAI documents still stops at
    /// the documented per-input length, and says so.
    fn embedding_token_capacity_stops_at_the_documented_input_limit() {
        use skippy_inference_api::MAX_EMBEDDING_INPUT_TOKENS;
        super::validate_embedding_token_capacity(
            &[vec![0; MAX_EMBEDDING_INPUT_TOKENS]],
            MAX_EMBEDDING_INPUT_TOKENS * 2,
            false,
        )
        .expect("an input at the documented limit is admitted");
        let error = super::validate_embedding_token_capacity(
            &[vec![0; MAX_EMBEDDING_INPUT_TOKENS + 1]],
            MAX_EMBEDDING_INPUT_TOKENS * 2,
            false,
        )
        .expect_err("an input over the documented limit must be refused");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(
            error.body().error.message,
            format!(
                "Invalid 'input': maximum input length is {MAX_EMBEDDING_INPUT_TOKENS} tokens; this input has {}",
                MAX_EMBEDDING_INPUT_TOKENS + 1
            )
        );
    }

    #[test]
    /// Preserve cancellation classification through workload error translation.
    fn workload_error_keeps_structured_cancellation() {
        let error = workload_error(anyhow::Error::new(super::request_cancelled_error()));
        assert_eq!(
            error.body().error.code.as_deref(),
            Some("request_cancelled")
        );
    }
}
