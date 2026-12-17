//! Adapt loaded ONNX models to Skippy's shared inference API.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
#[cfg(feature = "live-transcription")]
use skippy_inference_api::realtime::{RealtimeTranscriptionConfig, RealtimeTranscriptionSession};
use skippy_inference_api::{
    AudioTranscriptionRequest, AudioTranscriptionResponse, EmbeddingResponse, EmbeddingsRequest,
    InferenceBackend, InferenceError, InferenceRequestContext, InferenceResult, ModelMetadata,
    ModelObject, ModelTask,
    embeddings::{Embedding, EmbeddingInput},
    generation::{GenerationEventStream, GenerationRequest, GenerationResponse},
    model_dispatch::BackendLease,
};

use crate::{
    adapters::{InvalidRequest, whisper::validate_wav},
    model::{Model as Engine, OnnxTask},
    registry::Model,
    requests::{self, RequestOptions},
    server::CancelOnDrop,
};

pub struct Backend {
    model: Arc<Model>,
    #[cfg(feature = "live-transcription")]
    live: Option<skippy_serving::frontend::LiveSpeechBackend>,
}

impl Backend {
    pub fn entry(model: Arc<Model>) -> (ModelObject, BackendLease) {
        let object = Self::model_object(&model);
        let backend = Arc::new(Self {
            model: model.clone(),
            #[cfg(feature = "live-transcription")]
            live: (model.task() == OnnxTask::Transcription)
                .then(|| crate::live_transcription::backend(model.clone())),
        });
        (
            object,
            BackendLease::new(backend, model.clone()).with_extension(model),
        )
    }

    pub(crate) fn model_object(model: &Model) -> ModelObject {
        let (task, metadata) = discovery_metadata(model.task());
        let mut object = ModelObject::new(model.id())
            .with_task(task)
            .with_metadata(metadata);
        object.owned_by = "skippy-onnx".into();
        object
    }

    fn validate_route(&self, id: &str, task: OnnxTask) -> InferenceResult<()> {
        if id != self.model.id() {
            return Err(InferenceError::model_not_found(id));
        }
        if self.model.task() != task {
            return Err(InferenceError::unsupported(
                "the selected ONNX model does not support this operation",
            ));
        }
        Ok(())
    }

    async fn run<T: Send + 'static>(
        &self,
        context: InferenceRequestContext,
        work: impl FnOnce(&mut Engine, &AtomicBool) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<T> {
        let token = context.cancellation_token();
        if token.is_cancelled() {
            return Err(InferenceError::cancelled("ONNX request cancelled"));
        }
        let cancellation = CancelOnDrop::new(None);
        let flag = cancellation.0.clone();
        let run = async {
            let mut lease = self
                .model
                .acquire()
                .await
                .map_err(|error| InferenceError::backend(error.to_string()))?;
            tokio::task::spawn_blocking(move || {
                let _request = context;
                let engine = lease
                    .engine()
                    .as_mut()
                    .ok_or_else(|| InferenceError::internal("ONNX engine is unavailable"))?;
                work(engine, &flag)
            })
            .await
            .map_err(|error| InferenceError::internal(error.to_string()))?
        };
        tokio::select! {
            biased;
            _ = token.cancelled() => Err(InferenceError::cancelled("ONNX request cancelled")),
            result = tokio::time::timeout(Duration::from_secs(120), run) =>
                result.map_err(|_| InferenceError::timeout("ONNX request deadline exceeded"))?,
        }
    }
}

fn discovery_metadata(task: OnnxTask) -> (ModelTask, ModelMetadata) {
    let live = cfg!(feature = "live-transcription") && task == OnnxTask::Transcription;
    let (task, workload_class, operation, inputs, outputs) = match task {
        OnnxTask::DocumentOcr => (
            ModelTask::DocumentOcr,
            "document_ocr",
            "document_ocr",
            &["image"][..],
            &["text"][..],
        ),
        OnnxTask::ImageTextSimilarity => (
            ModelTask::ImageTextSimilarity,
            "image_text_similarity",
            "image_text_similarity",
            &["image", "text"][..],
            &["similarity_scores"][..],
        ),
        OnnxTask::Transcription => (
            ModelTask::Transcription,
            "transcription",
            "transcription",
            &["audio"][..],
            &["text"][..],
        ),
        OnnxTask::DepthEstimation => (
            ModelTask::DepthEstimation,
            "depth_estimation",
            "depth_estimation",
            &["image"][..],
            &["depth_map"][..],
        ),
        OnnxTask::TextEmbedding => (
            ModelTask::TextEmbedding,
            "embedding",
            "embedding",
            &["text"][..],
            &["embedding"][..],
        ),
        OnnxTask::ImageClassification => (
            ModelTask::ImageClassification,
            "image_classification",
            "image_classification",
            &["image"][..],
            &["labels"][..],
        ),
    };
    (
        task,
        ModelMetadata {
            workload_class: Some(workload_class.to_owned()),
            artifact_format: Some("onnx".to_owned()),
            operations: if live {
                vec![operation.to_owned(), "live_transcription".to_owned()]
            } else {
                vec![operation.to_owned()]
            },
            input_modalities: inputs.iter().map(|value| (*value).to_owned()).collect(),
            output_modalities: outputs.iter().map(|value| (*value).to_owned()).collect(),
            ..ModelMetadata::default()
        },
    )
}

#[async_trait]
impl InferenceBackend for Backend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![Self::model_object(&self.model)])
    }

    async fn chat_completion(&self, _: GenerationRequest) -> InferenceResult<GenerationResponse> {
        Err(InferenceError::unsupported(
            "chat is unavailable for the selected ONNX task",
        ))
    }

    async fn chat_completion_stream(
        &self,
        _: GenerationRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        Err(InferenceError::unsupported(
            "chat streaming is unavailable for the selected ONNX task",
        ))
    }

    async fn audio_transcription(
        &self,
        request: AudioTranscriptionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        request.validate()?;
        self.validate_route(&request.model, OnnxTask::Transcription)?;
        if request.needs_segment_timing()
            || request
                .prompt
                .as_ref()
                .is_some_and(|prompt| !prompt.is_empty())
            || request
                .temperature
                .is_some_and(|temperature| temperature != 0.0)
        {
            return Err(InferenceError::unsupported(
                "ONNX transcription supports JSON and text, without prompts or nonzero temperature",
            ));
        }
        let fields = request
            .language
            .filter(|language| !language.trim().is_empty())
            .map(|language| BTreeMap::from([("language".into(), language)]))
            .unwrap_or_default();
        let RequestOptions::Whisper(options) = requests::merge(
            OnnxTask::Transcription,
            &self.model.config.request_defaults,
            fields,
        )
        .map_err(|error| InferenceError::invalid_request(error.to_string()))?
        else {
            return Err(InferenceError::internal(
                "inconsistent ONNX transcription configuration",
            ));
        };
        self.run(context, move |engine, cancel| {
            let Engine::Adapter(engine) = engine else {
                return Err(InferenceError::internal(
                    "inconsistent ONNX transcription engine",
                ));
            };
            validate_wav(&request.file)
                .map_err(|error| InferenceError::invalid_request(error.to_string()))?;
            let transcript = engine
                .transcribe_wav(
                    &request.file,
                    &options.language,
                    options.max_output_tokens,
                    cancel,
                )
                .map_err(|error| process_error(error, cancel))?;
            Ok(AudioTranscriptionResponse::text(transcript.text))
        })
        .await
    }

    #[cfg(feature = "live-transcription")]
    async fn realtime_transcription(
        &self,
        config: RealtimeTranscriptionConfig,
        context: InferenceRequestContext,
    ) -> InferenceResult<RealtimeTranscriptionSession> {
        self.validate_route(&config.model, OnnxTask::Transcription)?;
        crate::live_transcription::validate_prompt(config.prompt.as_deref())?;
        let live = self.live.as_ref().ok_or_else(|| {
            InferenceError::unsupported(
                "the selected ONNX model does not support live transcription",
            )
        })?;
        Ok(live.start(config, context))
    }

    async fn embeddings(
        &self,
        request: EmbeddingsRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<EmbeddingResponse> {
        request.validate()?;
        self.validate_route(&request.model, OnnxTask::TextEmbedding)?;
        self.run(context, move |engine, cancel| {
            let Engine::Embedding(engine) = engine else {
                return Err(InferenceError::internal(
                    "inconsistent ONNX embedding engine",
                ));
            };
            let output = match request.input {
                EmbeddingInput::Text(text) => engine.embed_texts(&[text]),
                EmbeddingInput::Texts(texts) => engine.embed_texts(&texts),
                EmbeddingInput::Tokens(ids) => engine.embed_tokens(&[token_ids(ids)]),
                EmbeddingInput::TokenArrays(inputs) => {
                    let inputs = inputs.into_iter().map(token_ids).collect::<Vec<_>>();
                    engine.embed_tokens(&inputs)
                }
            }
            .map_err(|error| process_error(error, cancel))?;
            // The ONNX bundle carries no MRL declaration, so it keeps its
            // graph width. Asking for a smaller width is refused with the same
            // message the GGUF path uses for an undeclared model.
            let native_width = output.vectors.first().map(Vec::len).unwrap_or_default();
            let output_dimensions = skippy_inference_api::resolve_embedding_dimensions(
                request.dimensions,
                native_width,
                false,
            )?;
            let values = output
                .vectors
                .into_iter()
                .enumerate()
                .map(|(index, values)| Embedding {
                    values: skippy_inference_api::truncate_and_renormalize(
                        values,
                        output_dimensions,
                    ),
                    index,
                })
                .collect();
            Ok(EmbeddingResponse::from_embeddings(
                request.model,
                values,
                output.token_count,
                &request.encoding_format,
            ))
        })
        .await
    }
}

fn token_ids(ids: Vec<i32>) -> Vec<u32> {
    // EmbeddingsRequest::validate rejects negative token IDs.
    ids.into_iter().map(|id| id as u32).collect()
}

fn process_error(error: anyhow::Error, cancel: &AtomicBool) -> InferenceError {
    if cancel.load(Ordering::Relaxed) {
        InferenceError::cancelled("ONNX request cancelled")
    } else if error.is::<InvalidRequest>() {
        InferenceError::invalid_request(error.to_string())
    } else {
        InferenceError::backend(error.to_string())
    }
}
