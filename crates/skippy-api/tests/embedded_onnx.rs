#![cfg(feature = "onnx")]

use std::path::Path;

use skippy_api::serving::{managed::ManagedModels, onnx};
use skippy_inference_api::{
    AudioTranscriptionRequest, InferenceRequestContext, ModelTask,
    embeddings::{EmbeddingInput, EmbeddingOutput, EmbeddingsRequest},
};

#[tokio::test]
#[ignore = "requires local MiniLM and Whisper bundles in SKIPPY_TEST_ONNX_MODELS"]
async fn embedder_can_run_onnx_and_whisper_with_typed_requests() {
    let fixtures = std::env::var("SKIPPY_TEST_ONNX_MODELS").expect("fixture directory");
    let models = ManagedModels::new(None);
    for id in ["minilm", "whisper"] {
        let bundle = onnx::ModelBundle::from_path(&Path::new(&fixtures).join(id)).unwrap();
        models
            .load(
                id.into(),
                onnx::loader(onnx::ModelConfig {
                    model: id.into(),
                    bundle,
                    options: onnx::SessionOptions::cpu(4),
                    math: false,
                    idle_timeout: None,
                    request_defaults: Default::default(),
                }),
            )
            .await
            .unwrap();
    }
    let backend = models.backend();
    let available = backend.models().await.unwrap();
    assert_eq!(available[0].task, Some(ModelTask::TextEmbedding));
    assert_eq!(available[1].task, Some(ModelTask::Transcription));

    let response = backend
        .embeddings(
            EmbeddingsRequest {
                model: "minilm".into(),
                input: EmbeddingInput::Text("A quick brown fox.".into()),
                encoding_format: "float".into(),
                dimensions: None,
                user: None,
            },
            InferenceRequestContext::new(),
        )
        .await
        .unwrap();
    let EmbeddingOutput::Float(vector) = &response.data[0].embedding else {
        panic!("expected a float vector");
    };
    assert_eq!(vector.len(), 384);
    assert!(vector.iter().all(|value| value.is_finite()));

    let response = backend
        .audio_transcription(
            AudioTranscriptionRequest {
                model: "whisper".into(),
                file: include_bytes!("../../skippy-onnx/tests/fixtures/speech.wav").to_vec(),
                filename: Some("speech.wav".into()),
                language: Some("en".into()),
                prompt: None,
                response_format: "json".into(),
                temperature: None,
            },
            InferenceRequestContext::new(),
        )
        .await
        .unwrap();
    assert!(response.text.to_lowercase().contains("quick brown fox"));
}
