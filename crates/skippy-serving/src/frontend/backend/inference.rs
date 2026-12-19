//! Generation and other typed operations exposed by the serving backend.
use super::*;

#[async_trait]
impl InferenceBackend for StageOpenAiBackend {
    fn served_model_id(&self) -> Option<&str> {
        Some(&self.model_id)
    }

    fn http_exchange_policy(
        &self,
    ) -> Option<Arc<dyn skippy_inference_api::http_exchange::HttpExchangePolicy>> {
        self.hook_policy
            .as_ref()
            .and_then(|hooks| hooks.http_exchange_policy())
    }
    async fn count_chat_tokens(&self, request: GenerationRequest) -> InferenceResult<u32> {
        self.count_prompt_tokens(request).await
    }

    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        let mut model = ModelObject::new(self.model_id.clone())
            .with_thinking(self.thinking.clone())
            .with_context_window_tokens(self.context_window_tokens());
        if let Some(metadata) = embedding_model_metadata(self) {
            model = model.with_metadata(metadata);
        }
        Ok(vec![model])
    }

    fn context_window_tokens(&self) -> Option<std::num::NonZeroUsize> {
        std::num::NonZeroUsize::new(self.ctx_size)
    }

    /// Serve System One requests through the backend's selected execution path.
    async fn system_one(&self, request: SystemOneRequest) -> InferenceResult<SystemOneResponse> {
        self.system_one_with_context(request, InferenceRequestContext::new())
            .await
    }

    /// Serve System One at the request's tier and in its cache partition.
    async fn system_one_with_context(
        &self,
        request: SystemOneRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<SystemOneResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            self.serve_system_one(request, &context).await
        })
        .await
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        self.chat_completion_with_context(request, InferenceRequestContext::new())
            .await
    }

    /// Validate and prepare a generation with its trusted execution context.
    /// Keep the scope through prompt preparation, native request IDs and cache selection.
    async fn chat_completion_with_context(
        &self,
        mut request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            request.request_class = context.request_class();
            let ids = generation_ids(
                InferenceCacheHints::from_chat_request(&request),
                request.agent_session(),
                &context,
            );
            let request_timer = PhaseTimer::start();
            let _request = self.enter_openai_summary_task(&request_timer);
            let exchange_context = context.clone();
            self.chat_completion_with_prepared_hooks(
                request,
                &exchange_context,
                move |mut request, admission| async move {
                    self.ensure_model(&request.model)?;
                    let (request_defaults, defaults_diagnostics) =
                        resolve_chat_request_defaults(&request, &self.request_defaults.snapshot())?;
                    let body_seed = request.seed;
                    apply_chat_request_defaults(&mut request, &request_defaults)?;
                    ensure_chat_runtime_features_supported(&request)?;
                    let sampling = crate::receipts::prefer_receipt_seed(
                        chat_sampling_config(&request, &request_defaults)?
                            .with_penalty_windows_within(self.ctx_size),
                        body_seed,
                        ids.receipt.as_ref().and_then(|receipt| receipt.seed),
                    );
                    let template_options = chat_template_options(&request, &request_defaults)?;
                    let parse_chat_output =
                        chat_output_parser_required(&request, &template_options);
                    let template_timer = PhaseTimer::start();
                    let templating = self.enter_openai_phase_task(&template_timer);
                    let prompt = self
                        .prepare_chat_prompt_offloaded(
                            &request,
                            template_options.clone(),
                            context.clone(),
                        )
                        .await?;
                    drop(templating);
                    let mut template_attrs = self.openai_attrs(&ids);
                    template_attrs.insert(
                        "llama_stage.openai_operation".to_string(),
                        json!("chat_completion"),
                    );
                    template_attrs.insert(
                        "llama_stage.chat_message_count".to_string(),
                        json!(request.messages.len()),
                    );
                    template_attrs.insert(
                        "llama_stage.prompt_chars".to_string(),
                        json!(prompt.text.len()),
                    );
                    template_attrs.insert(
                        "llama_stage.media_item_count".to_string(),
                        json!(prompt.media.len()),
                    );
                    template_attrs.insert(
                        "llama_stage.generation_profile".to_string(),
                        json!(defaults_diagnostics.selected_package_profile),
                    );
                    template_attrs.insert(
                        "llama_stage.max_tokens_source".to_string(),
                        json!(defaults_diagnostics.max_tokens_source),
                    );
                    template_attrs.insert(
                        "llama_stage.reasoning_budget_source".to_string(),
                        json!(defaults_diagnostics.reasoning_budget_source),
                    );
                    template_attrs.insert(
                        "llama_stage.generation_default_sources".to_string(),
                        json!(defaults_diagnostics.field_sources),
                    );
                    self.emit_openai_phase(
                        "stage.openai_chat_template",
                        template_timer,
                        template_attrs,
                    );
                    let max_tokens = GenerationTokenLimit::from_request(
                        request.effective_max_tokens(),
                        self.default_max_tokens,
                    );
                    let chat_parse_metadata = prompt.chat_parse_metadata.clone();
                    admission.admit(&request).await?;
                    let output = self
                        .run_generation(
                            prompt,
                            max_tokens,
                            request.stop.clone(),
                            sampling,
                            Some(request.clone()),
                            context,
                            ids.clone(),
                        )
                        .await?;
                    let response_timer = PhaseTimer::start();
                    let parsed_message = if parse_chat_output {
                        self.parse_chat_output(
                            &output.text,
                            &request,
                            chat_parse_metadata.as_deref(),
                            false,
                        )?
                    } else {
                        None
                    };
                    crate::frontend::generation::tool_output_validation::validate(
                        &request,
                        output.finish_reason,
                        parsed_message.as_ref(),
                    )?;
                    let parsed_message =
                        apply_reasoning_visibility(parsed_message, &template_options);
                    let response = generation_response_from_generated_text(
                        request.model.clone(),
                        &output,
                        parsed_message,
                    );
                    let mut response_attrs = self.openai_attrs(&ids);
                    response_attrs.insert(
                        "llama_stage.openai_operation".to_string(),
                        json!("chat_completion"),
                    );
                    response_attrs.insert(
                        "llama_stage.prompt_token_count".to_string(),
                        json!(output.prompt_tokens),
                    );
                    response_attrs.insert(
                        "llama_stage.completion_token_count".to_string(),
                        json!(output.completion_tokens),
                    );
                    self.emit_openai_phase(
                        "stage.openai_response_build",
                        response_timer,
                        response_attrs,
                    );
                    let mut summary_attrs = self.openai_attrs(&ids);
                    summary_attrs.insert(
                        "llama_stage.openai_operation".to_string(),
                        json!("chat_completion"),
                    );
                    summary_attrs.insert("llama_stage.status".to_string(), json!("ok"));
                    summary_attrs.insert(
                        "llama_stage.prompt_token_count".to_string(),
                        json!(output.prompt_tokens),
                    );
                    summary_attrs.insert(
                        "llama_stage.completion_token_count".to_string(),
                        json!(output.completion_tokens),
                    );
                    self.emit_openai_summary(
                        "stage.openai_request_summary",
                        request_timer,
                        summary_attrs,
                    );
                    Ok(response)
                },
            )
            .await
        })
        .await
    }

    /// Prepare a generation stream with the caller's cancellation and execution scope.
    /// Retain the context in the native worker while producing bounded response events.
    async fn chat_completion_stream(
        &self,
        mut request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let remote = context_trace(&context);
        stream_with_direct_trace(&self.telemetry, remote, async move {
            request.request_class = context.request_class();
            let ids = generation_ids(
                InferenceCacheHints::from_chat_request(&request),
                request.agent_session(),
                &context,
            );
            let exchange_context = context.clone();
            self.chat_completion_stream_with_prepared_hooks(
                request,
                &exchange_context,
                move |mut request, admission| async move {
                    self.ensure_model(&request.model)?;
                    let (request_defaults, defaults_diagnostics) =
                        resolve_chat_request_defaults(&request, &self.request_defaults.snapshot())?;
                    let body_seed = request.seed;
                    apply_chat_request_defaults(&mut request, &request_defaults)?;
                    ensure_chat_runtime_features_supported(&request)?;
                    let sampling = crate::receipts::prefer_receipt_seed(
                        chat_sampling_config(&request, &request_defaults)?
                            .with_penalty_windows_within(self.ctx_size),
                        body_seed,
                        ids.receipt.as_ref().and_then(|receipt| receipt.seed),
                    );
                    let include_usage = request.include_usage();
                    let template_options = chat_template_options(&request, &request_defaults)?;
                    let parse_chat_output =
                        chat_output_parser_required(&request, &template_options);
                    let emit_reasoning = template_exposes_reasoning(&template_options);
                    let template_timer = PhaseTimer::start();
                    let templating = self.enter_openai_phase_task(&template_timer);
                    let prompt = self
                        .prepare_chat_prompt_offloaded(&request, template_options, context.clone())
                        .await?;
                    drop(templating);
                    let mut template_attrs = self.openai_attrs(&ids);
                    template_attrs.insert(
                        "llama_stage.openai_operation".to_string(),
                        json!("chat_completion_stream"),
                    );
                    template_attrs.insert(
                        "llama_stage.chat_message_count".to_string(),
                        json!(request.messages.len()),
                    );
                    template_attrs.insert(
                        "llama_stage.prompt_chars".to_string(),
                        json!(prompt.text.len()),
                    );
                    template_attrs.insert(
                        "llama_stage.media_item_count".to_string(),
                        json!(prompt.media.len()),
                    );
                    template_attrs.insert(
                        "llama_stage.generation_profile".to_string(),
                        json!(defaults_diagnostics.selected_package_profile),
                    );
                    template_attrs.insert(
                        "llama_stage.max_tokens_source".to_string(),
                        json!(defaults_diagnostics.max_tokens_source),
                    );
                    template_attrs.insert(
                        "llama_stage.reasoning_budget_source".to_string(),
                        json!(defaults_diagnostics.reasoning_budget_source),
                    );
                    template_attrs.insert(
                        "llama_stage.generation_default_sources".to_string(),
                        json!(defaults_diagnostics.field_sources),
                    );
                    self.emit_openai_phase(
                        "stage.openai_chat_template",
                        template_timer,
                        template_attrs,
                    );
                    let max_tokens = GenerationTokenLimit::from_request(
                        request.effective_max_tokens(),
                        self.default_max_tokens,
                    );
                    let model = request.model.clone();
                    admission.admit(&request).await?;
                    let stream = self
                        .run_generation_stream(
                            prompt,
                            max_tokens,
                            request.stop.clone(),
                            sampling,
                            include_usage,
                            Some(request),
                            parse_chat_output,
                            emit_reasoning,
                            context,
                            ids,
                        )
                        .await?;
                    let stream: GenerationEventStream = Box::pin(
                        stream.map(move |event| generation_event_to_inference_event(event, &model)),
                    );
                    Ok(stream)
                },
            )
            .await
        })
        .await
    }

    async fn completion(&self, request: CompletionRequest) -> InferenceResult<CompletionResponse> {
        self.completion_with_context(request, InferenceRequestContext::new())
            .await
    }

    async fn completion_with_context(
        &self,
        mut request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            let ids = generation_ids(
                InferenceCacheHints::from_completion_request(&request),
                request.agent_session(),
                &context,
            );
            let request_timer = PhaseTimer::start();
            let _request = self.enter_openai_summary_task(&request_timer);
            self.ensure_model(&request.model)?;
            let (request_defaults, defaults_diagnostics) =
                resolve_completion_request_defaults(&request, &self.request_defaults.snapshot());
            let body_seed = request.seed;
            apply_completion_request_defaults(&mut request, &request_defaults);
            ensure_completion_runtime_features_supported(&request)?;
            let sampling = crate::receipts::prefer_receipt_seed(
                completion_sampling_config(&request)?.with_penalty_windows_within(self.ctx_size),
                body_seed,
                ids.receipt.as_ref().and_then(|receipt| receipt.seed),
            );
            let max_tokens =
                GenerationTokenLimit::from_request(request.max_tokens, self.default_max_tokens);
            let prompt_timer = PhaseTimer::start();
            let prompt = PreparedGenerationPrompt::text(request.prompt.text_lossy());
            let mut prompt_attrs = self.openai_attrs(&ids);
            prompt_attrs.insert(
                "llama_stage.openai_operation".to_string(),
                json!("completion"),
            );
            prompt_attrs.insert(
                "llama_stage.prompt_chars".to_string(),
                json!(prompt.text.len()),
            );
            prompt_attrs.insert(
                "llama_stage.generation_profile".to_string(),
                json!(defaults_diagnostics.selected_package_profile),
            );
            prompt_attrs.insert(
                "llama_stage.max_tokens_source".to_string(),
                json!(defaults_diagnostics.max_tokens_source),
            );
            prompt_attrs.insert(
                "llama_stage.generation_default_sources".to_string(),
                json!(defaults_diagnostics.field_sources),
            );
            self.emit_openai_phase("stage.openai_prompt_prepare", prompt_timer, prompt_attrs);
            let mut completion_guard = self.admit_prepared_completion(&request, &context).await?;
            let output = self
                .run_generation(
                    prompt,
                    max_tokens,
                    request.stop.clone(),
                    sampling,
                    None,
                    context,
                    ids.clone(),
                )
                .await
                .inspect_err(|error| {
                    if let Some(guard) = completion_guard.as_mut() {
                        guard.finish(completion_exchange::error_outcome(error));
                    }
                })?;
            if let Some(guard) = completion_guard.as_mut() {
                guard.finish("completed");
            }
            let response_timer = PhaseTimer::start();
            let response = completion_response_from_generated_text(request.model, &output);
            let mut response_attrs = self.openai_attrs(&ids);
            response_attrs.insert(
                "llama_stage.openai_operation".to_string(),
                json!("completion"),
            );
            response_attrs.insert(
                "llama_stage.prompt_token_count".to_string(),
                json!(output.prompt_tokens),
            );
            response_attrs.insert(
                "llama_stage.completion_token_count".to_string(),
                json!(output.completion_tokens),
            );
            self.emit_openai_phase(
                "stage.openai_response_build",
                response_timer,
                response_attrs,
            );
            let mut summary_attrs = self.openai_attrs(&ids);
            summary_attrs.insert(
                "llama_stage.openai_operation".to_string(),
                json!("completion"),
            );
            summary_attrs.insert("llama_stage.status".to_string(), json!("ok"));
            summary_attrs.insert(
                "llama_stage.prompt_token_count".to_string(),
                json!(output.prompt_tokens),
            );
            summary_attrs.insert(
                "llama_stage.completion_token_count".to_string(),
                json!(output.completion_tokens),
            );
            self.emit_openai_summary("stage.openai_request_summary", request_timer, summary_attrs);
            Ok(response)
        })
        .await
    }

    async fn completion_stream(
        &self,
        mut request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream> {
        let remote = context_trace(&context);
        stream_with_direct_trace(&self.telemetry, remote, async move {
            let ids = generation_ids(
                InferenceCacheHints::from_completion_request(&request),
                request.agent_session(),
                &context,
            );
            self.ensure_model(&request.model)?;
            let (request_defaults, defaults_diagnostics) =
                resolve_completion_request_defaults(&request, &self.request_defaults.snapshot());
            let body_seed = request.seed;
            apply_completion_request_defaults(&mut request, &request_defaults);
            ensure_completion_runtime_features_supported(&request)?;
            let sampling = crate::receipts::prefer_receipt_seed(
                completion_sampling_config(&request)?.with_penalty_windows_within(self.ctx_size),
                body_seed,
                ids.receipt.as_ref().and_then(|receipt| receipt.seed),
            );
            let include_usage = request.include_usage();
            let max_tokens =
                GenerationTokenLimit::from_request(request.max_tokens, self.default_max_tokens);
            let model = request.model.clone();
            let prompt_timer = PhaseTimer::start();
            let prompt = PreparedGenerationPrompt::text(request.prompt.text_lossy());
            let mut prompt_attrs = self.openai_attrs(&ids);
            prompt_attrs.insert(
                "llama_stage.openai_operation".to_string(),
                json!("completion_stream"),
            );
            prompt_attrs.insert(
                "llama_stage.prompt_chars".to_string(),
                json!(prompt.text.len()),
            );
            prompt_attrs.insert(
                "llama_stage.generation_profile".to_string(),
                json!(defaults_diagnostics.selected_package_profile),
            );
            prompt_attrs.insert(
                "llama_stage.max_tokens_source".to_string(),
                json!(defaults_diagnostics.max_tokens_source),
            );
            prompt_attrs.insert(
                "llama_stage.generation_default_sources".to_string(),
                json!(defaults_diagnostics.field_sources),
            );
            self.emit_openai_phase("stage.openai_prompt_prepare", prompt_timer, prompt_attrs);
            let mut completion_guard = self.admit_prepared_completion(&request, &context).await?;
            let stream = self
                .run_generation_stream(
                    prompt,
                    max_tokens,
                    request.stop.clone(),
                    sampling,
                    include_usage,
                    None,
                    false,
                    false,
                    context,
                    ids,
                )
                .await
                .inspect_err(|error| {
                    if let Some(guard) = completion_guard.as_mut() {
                        guard.finish(completion_exchange::error_outcome(error));
                    }
                })?;
            Ok(completion_exchange::guarded(
                Box::pin(
                    stream.map(move |event| generation_event_to_completion_chunk(event, &model)),
                ),
                completion_guard,
            ))
        })
        .await
    }

    /// Execute embeddings only through an admitted local full-model workload.
    async fn embeddings(
        &self,
        request: EmbeddingsRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<EmbeddingResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            self.ensure_model(&request.model)?;
            let info = self.ensure_local_workload(ModelWorkload::Embedding)?;
            let native_width = non_chat::embedding_output_dimensions(info.output_dimensions)?;
            let supports_mrl = lock_runtime(&self.runtime)
                .model
                .reader()
                .embedding_supports_mrl();
            let output_dimensions = skippy_inference_api::resolve_embedding_dimensions(
                request.dimensions,
                native_width,
                supports_mrl,
            )?;

            let model = request.model.clone();
            let encoding_format = request.encoding_format.clone();
            let backend = self.clone();
            let (token_inputs, batched) =
                run_blocking_generation_worker((), context.clone(), move |_| {
                    backend.prepare_embedding_inputs(request)
                })
                .await
                .map_err(|error| {
                    InferenceError::backend(format!("embedding tokenization task failed: {error}"))
                })??;
            let prompt_tokens = token_inputs.iter().map(Vec::len).sum::<usize>();
            let max_input_tokens = token_inputs.iter().map(Vec::len).max().unwrap_or_default();
            let ids = generation_ids(InferenceCacheHints::default(), None, &context);
            let cancellation = context.cancellation_token();
            let embeddings = self
                .run_local_workload(
                    context,
                    ids,
                    max_input_tokens,
                    move |runtime, session_id| {
                        // Validate the whole batch against the session's packed
                        // decode capacity before the first decode, so a request
                        // that will be refused never embeds and then discards
                        // earlier inputs.
                        let input_limit =
                            runtime
                                .admit_session_batch_size(session_id)
                                .map_err(|error| {
                                    InferenceError::backend(format!(
                                        "read embedding batch capacity: {error:#}"
                                    ))
                                })?;
                        non_chat::validate_embedding_token_capacity(
                            &token_inputs,
                            input_limit,
                            batched,
                        )?;
                        let (max_inputs, pack_tokens) =
                            runtime.embed_batch_limits(session_id).map_err(|error| {
                                InferenceError::backend(format!(
                                    "read packed embedding capacity: {error:#}"
                                ))
                            })?;
                        non_chat::collect_packed_embeddings(
                            &token_inputs,
                            max_inputs,
                            pack_tokens,
                            &cancellation,
                            &mut |work| {
                                // Decode natively at the model width, then shorten
                                // each vector the way an MRL model does, so a packed
                                // batch and a lone input answer identically.
                                let values = match work {
                                    non_chat::EmbeddingRun::Pack(pack) => {
                                        runtime.embed_batch(session_id, pack, native_width)?
                                    }
                                    non_chat::EmbeddingRun::Single(tokens) => {
                                        vec![runtime.embed(session_id, tokens, native_width)?]
                                    }
                                };
                                Ok(values
                                    .into_iter()
                                    .map(|values| {
                                        skippy_inference_api::truncate_and_renormalize(
                                            values,
                                            output_dimensions,
                                        )
                                    })
                                    .collect())
                            },
                        )
                    },
                )
                .await?;
            Ok(EmbeddingResponse::from_embeddings(
                model,
                embeddings,
                u32::try_from(prompt_tokens).unwrap_or(u32::MAX),
                &encoding_format,
            ))
        })
        .await
    }

    /// Execute reranking only through an admitted local full-model workload.
    async fn rerank(
        &self,
        request: RerankRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<RerankResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            self.ensure_model(&request.model)?;
            self.ensure_local_workload(ModelWorkload::Rerank)?;
            let prompt_tokens_estimate = non_chat::rerank_prompt_tokens_estimate(&request)?;
            let ids = generation_ids(InferenceCacheHints::default(), None, &context);
            let cancellation = context.cancellation_token();
            let query = request.query.clone();
            let documents = request.documents.clone();
            let mut scored = self
                .run_local_workload(
                    context,
                    ids,
                    prompt_tokens_estimate,
                    move |runtime, session_id| {
                        non_chat::collect_workload_batch(
                            documents.iter().enumerate(),
                            &cancellation,
                            |(index, document)| {
                                let (relevance_score, token_count) =
                                    runtime.rerank(session_id, &query, document.text()?)?;
                                Ok((index, relevance_score, token_count))
                            },
                        )
                    },
                )
                .await?;
            let prompt_tokens = scored.iter().map(|(_, _, count)| count).sum::<usize>();
            scored.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
            scored.truncate(request.top_n.unwrap_or(scored.len()).min(scored.len()));
            let results = scored
                .into_iter()
                .map(|(index, relevance_score, _)| RerankResult {
                    index,
                    relevance_score,
                    document: request
                        .return_documents
                        .then(|| request.documents[index].clone()),
                })
                .collect();
            Ok(RerankResponse {
                id: format!("rerank-{}", uuid::Uuid::new_v4().simple()),
                results,
                usage: skippy_inference_api::Usage {
                    prompt_tokens: u32::try_from(prompt_tokens).unwrap_or(u32::MAX),
                    completion_tokens: 0,
                    total_tokens: u32::try_from(prompt_tokens).unwrap_or(u32::MAX),
                    ..skippy_inference_api::Usage::default()
                },
            })
        })
        .await
    }

    /// Execute native speech synthesis with the configured local projector.
    async fn audio_speech(
        &self,
        request: AudioSpeechRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            self.ensure_model(&request.model)?;
            if !self.has_unsplit_full_model_topology() {
                return Err(InferenceError::unsupported(
                    "speech synthesis currently requires an unsplit local runtime",
                ));
            }
            if (request.speed - 1.0).abs() > f32::EPSILON {
                return Err(InferenceError::unsupported(
                    "speech speed control is not supported by the native model",
                ));
            }
            non_chat::validate_speech_voice(&request.voice)?;
            let output_format = match request.response_format {
                AudioFormat::Wav => SpeechOutputFormat::Wav,
                AudioFormat::Pcm => SpeechOutputFormat::PcmS16Le,
                _ => {
                    return Err(InferenceError::unsupported(
                        "native speech synthesis currently supports wav and pcm output",
                    ));
                }
            };
            {
                let runtime = lock_runtime(&self.runtime);
                if runtime.input_activation_boundary().is_some()
                    || runtime.output_activation_boundary().is_some()
                    || !runtime.supports_speech_synthesis()
                {
                    return Err(InferenceError::unsupported(
                        "model does not expose full-model speech synthesis",
                    ));
                }
            }
            let content_type = request.response_format.content_type().to_string();
            let prompt_tokens_estimate = request.input.len().div_ceil(3).max(1);
            let ids = generation_ids(InferenceCacheHints::default(), None, &context);
            let cancellation = context.clone();
            let config = SpeechSynthesisConfig {
                prompt: request.input,
                language: None,
                top_k: 20,
                top_p: 0.8,
                seed: u32::MAX,
                output_format,
                max_frames: 512,
            };
            let audio = self
                .run_local_workload(
                    context,
                    ids,
                    prompt_tokens_estimate,
                    move |runtime, session_id| {
                        runtime
                            .synthesize_speech(session_id, &config, || cancellation.is_cancelled())
                    },
                )
                .await?;
            AudioResponse::new(audio.bytes, content_type)
        })
        .await
    }

    /// Decode uploaded audio using the local speech-recognition runtime.
    async fn audio_transcription(
        &self,
        request: AudioTranscriptionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            self.audio_to_text(request, false, context).await
        })
        .await
    }

    /// Translate uploaded audio using the local speech-recognition runtime.
    async fn audio_translation(
        &self,
        request: AudioTranscriptionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        let remote = context_trace(&context);
        run_with_direct_trace(&self.telemetry, remote, async move {
            self.audio_to_text(request, true, context).await
        })
        .await
    }
}

/// Advertise the embedding width and whether it can be shortened, so a client
/// need not discover either by sending a request that may be refused.
fn embedding_model_metadata(
    backend: &StageOpenAiBackend,
) -> Option<skippy_inference_api::ModelMetadata> {
    let runtime = lock_runtime(&backend.runtime);
    let info = runtime.workload_info().ok()?;
    if info.kind != ModelWorkload::Embedding {
        return None;
    }
    Some(skippy_inference_api::ModelMetadata {
        workload_class: Some("embedding".to_string()),
        embedding_dimensions: Some(info.output_dimensions),
        supports_embedding_dimensions: runtime.model.reader().embedding_supports_mrl(),
        ..skippy_inference_api::ModelMetadata::default()
    })
}

fn context_trace(
    context: &InferenceRequestContext,
) -> Option<crate::telemetry::trace_context::SpanContext> {
    #[cfg(feature = "trace")]
    {
        context.trace_context().cloned()
    }
    #[cfg(not(feature = "trace"))]
    {
        let _ = context;
        None
    }
}

#[cfg(feature = "trace")]
struct TracedStream<S> {
    inner: S,
    span: crate::telemetry::active_span::ActiveSpan,
}

#[cfg(feature = "trace")]
impl<S, Item> futures_util::Stream for TracedStream<S>
where
    S: futures_util::Stream<Item = InferenceResult<Item>> + Unpin,
{
    type Item = InferenceResult<Item>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let _entered = self.span.frame().enter();
        let poll = std::pin::Pin::new(&mut self.inner).poll_next(cx);
        if let std::task::Poll::Ready(Some(Err(ref error))) = poll {
            self.span.fail(&error.to_string());
        }
        poll
    }
}

#[cfg(feature = "trace")]
fn direct_request_span(
    telemetry: &Telemetry,
    remote: Option<crate::telemetry::trace_context::SpanContext>,
) -> Option<crate::telemetry::active_span::ActiveSpan> {
    if !telemetry.is_enabled()
        || crate::telemetry::trace_context::current_frame().is_some()
        || remote.is_none()
    {
        return None;
    }
    Some(
        crate::telemetry::active_span::ActiveSpan::start_request(
            Some(telemetry),
            remote,
            "stage.openai_request",
            crate::telemetry::active_span::SpanLevel::Summary,
        )
        .with_metrics(),
    )
}

async fn run_with_direct_trace<T, Fut>(
    telemetry: &Telemetry,
    remote: Option<crate::telemetry::trace_context::SpanContext>,
    fut: Fut,
) -> InferenceResult<T>
where
    Fut: std::future::Future<Output = InferenceResult<T>>,
{
    #[cfg(feature = "trace")]
    {
        let Some(mut span) = direct_request_span(telemetry, remote) else {
            return fut.await;
        };
        let result = crate::telemetry::trace_context::in_task(span.frame().clone(), fut).await;
        if let Err(ref error) = result {
            span.fail(&error.to_string());
        }
        span.end();
        result
    }
    #[cfg(not(feature = "trace"))]
    {
        let _ = (telemetry, remote);
        fut.await
    }
}

async fn stream_with_direct_trace<Item, Fut>(
    telemetry: &Telemetry,
    remote: Option<crate::telemetry::trace_context::SpanContext>,
    fut: Fut,
) -> InferenceResult<
    std::pin::Pin<Box<dyn futures_util::Stream<Item = InferenceResult<Item>> + Send + 'static>>,
>
where
    Item: 'static,
    Fut: std::future::Future<
            Output = InferenceResult<
                std::pin::Pin<
                    Box<dyn futures_util::Stream<Item = InferenceResult<Item>> + Send + 'static>,
                >,
            >,
        >,
{
    #[cfg(feature = "trace")]
    {
        let Some(mut span) = direct_request_span(telemetry, remote) else {
            return fut.await;
        };
        let result = crate::telemetry::trace_context::in_task(span.frame().clone(), fut).await;
        match result {
            Ok(inner) => Ok(Box::pin(TracedStream { inner, span })),
            Err(error) => {
                span.fail(&error.to_string());
                span.end();
                Err(error)
            }
        }
    }
    #[cfg(not(feature = "trace"))]
    {
        let _ = (telemetry, remote);
        fut.await
    }
}

#[cfg(all(test, feature = "trace"))]
mod tests {
    use super::*;
    use crate::telemetry::{
        TelemetryLevel, active_span, capture_stage_config,
        sink::{SpanKind, SpanStatus},
        trace_context::{self, SpanContext},
    };
    use futures_util::StreamExt;

    fn sample_remote() -> SpanContext {
        SpanContext::from_traceparent(
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            None,
        )
        .expect("valid traceparent")
    }

    #[tokio::test]
    async fn direct_trace_creates_request_span_only_when_unparented_and_enabled() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let remote = sample_remote();

        let res = run_with_direct_trace(&telemetry, Some(remote.clone()), async {
            active_span::ActiveSpan::start(
                Some(&telemetry),
                "stage.child",
                active_span::SpanLevel::Summary,
            )
            .end();
            Ok::<_, InferenceError>(42)
        })
        .await
        .expect("ok");
        assert_eq!(res, 42);

        let first = rx.try_recv().expect("child");
        let second = rx.try_recv().expect("direct request span");
        let (child, root) = if first.event == "stage.child" {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(root.event, "stage.openai_request");
        assert_eq!(root.kind, SpanKind::Server);
        let (root_ctx, root_parent) = root.span.expect("root span");
        assert_eq!(root_ctx.trace_id, remote.trace_id);
        assert_eq!(root_parent, Some(remote.span_id));
        let (child_ctx, child_parent) = child.span.expect("child span");
        assert_eq!(child_ctx.trace_id, remote.trace_id);
        assert_eq!(child_parent, Some(root_ctx.span_id));

        // Already inside HTTP middleware frame -> does not create a duplicate request span.
        let http_frame = trace_context::Frame::from_remote_parent(remote.clone());
        let nested_res = trace_context::in_task(http_frame, async {
            run_with_direct_trace(&telemetry, Some(remote), async {
                Ok::<_, InferenceError>(7)
            })
            .await
        })
        .await
        .expect("ok");
        assert_eq!(nested_res, 7);
        assert!(
            rx.try_recv().is_err(),
            "must not duplicate request span under active frame"
        );
    }

    #[tokio::test]
    async fn direct_trace_stream_stays_open_across_stream_and_records_errors() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let remote = sample_remote();

        let mut stream =
            stream_with_direct_trace::<i32, _>(&telemetry, Some(remote.clone()), async {
                let s: std::pin::Pin<
                    Box<dyn futures_util::Stream<Item = InferenceResult<i32>> + Send + 'static>,
                > = Box::pin(futures_util::stream::iter([
                    Ok(1),
                    Err(InferenceError::backend("boom")),
                ]));
                Ok(s)
            })
            .await
            .expect("stream");

        assert!(
            rx.try_recv().is_err(),
            "span must stay open while stream is live"
        );
        assert_eq!(stream.next().await.expect("item").expect("ok"), 1);
        assert!(stream.next().await.expect("item").is_err());
        drop(stream);

        let span = rx.try_recv().expect("span ends when stream drops");
        assert_eq!(span.event, "stage.openai_request");
        assert_eq!(span.status, SpanStatus::Error);
        let (ctx, _) = span.span.expect("span ctx");
        assert_eq!(ctx.trace_id, remote.trace_id);
    }
}
