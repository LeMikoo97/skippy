use super::{Path, SessionOptions, audio};

#[tokio::test]
#[ignore = "requires ONNX Whisper Tiny weights in ONNX_WHISPER_INT8_MODEL_DIR"]
async fn whisper_streams_pcm_from_the_native_backend() {
    use skippy_inference_api::InferenceRequestContext;
    use skippy_inference_api::realtime::{
        RealtimeInput, RealtimeOutput, RealtimeTranscriptionConfig,
    };

    let directory = std::env::var("ONNX_WHISPER_INT8_MODEL_DIR").unwrap();
    let bundle = crate::model::ModelBundle::from_path(Path::new(&directory)).unwrap();
    let registry = crate::registry::Registry::new(vec![crate::registry::ModelConfig {
        model: "whisper-tiny".into(),
        bundle,
        options: SessionOptions::cpu(2),
        math: false,
        idle_timeout: None,
        request_defaults: Default::default(),
    }])
    .unwrap();
    let (model, lease) = crate::backend::Backend::entry(registry.get("whisper-tiny").unwrap());
    assert!(
        model
            .metadata
            .unwrap()
            .operations
            .iter()
            .any(|op| op == "live_transcription")
    );

    let mut config = RealtimeTranscriptionConfig::new("whisper-tiny");
    config.input_sample_rate = 16_000;
    config.turn_detection = None;
    let mut session = lease
        .backend()
        .realtime_transcription(config, InferenceRequestContext::default())
        .await
        .unwrap();
    let wav = include_bytes!("../../../tests/fixtures/speech.wav");
    let pcm = audio::decode_wav(wav)
        .unwrap()
        .into_iter()
        .map(|sample| (sample * 32_768.0) as i16)
        .collect();
    session.input.send(RealtimeInput::Audio(pcm)).await.unwrap();
    session.input.send(RealtimeInput::Commit).await.unwrap();

    let mut deltas = String::new();
    let transcript = tokio::time::timeout(std::time::Duration::from_secs(90), async {
        loop {
            match session.output.recv().await.unwrap() {
                RealtimeOutput::Delta { text, .. } => deltas.push_str(&text),
                RealtimeOutput::Completed { transcript, .. } => break transcript,
                RealtimeOutput::Failed { message } => panic!("{message}"),
                _ => {}
            }
        }
    })
    .await
    .expect("ONNX Whisper did not complete the turn");
    assert_eq!(deltas, transcript);
    assert!(
        transcript.to_lowercase().contains("the quick brown fox"),
        "{transcript}"
    );
}
