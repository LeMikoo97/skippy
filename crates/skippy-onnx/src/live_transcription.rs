//! Live speech over the same ONNX engine and residency used by uploaded audio.

use std::{collections::BTreeMap, sync::Arc};

use skippy_inference_api::{CancellationToken, InferenceError, InferenceResult};
use skippy_runtime::{SPEECH_SAMPLE_RATE, TranscriptSegment, Transcription, TranscriptionOptions};
use skippy_serving::frontend::LiveSpeechBackend;

use crate::{
    model::{Model as Engine, OnnxTask},
    registry::Model,
    requests::{self, RequestOptions},
    server::CancelOnDrop,
};

pub(crate) fn backend(model: Arc<Model>) -> LiveSpeechBackend {
    LiveSpeechBackend::without_segment_times(1, move |samples, options, cancellation| {
        transcribe(&model, samples, options, cancellation)
    })
}

pub(crate) fn validate_prompt(prompt: Option<&str>) -> InferenceResult<()> {
    if prompt.is_some_and(|prompt| !prompt.is_empty()) {
        return Err(InferenceError::unsupported(
            "ONNX Whisper does not support transcription prompts",
        ));
    }
    Ok(())
}

fn transcribe(
    model: &Model,
    samples: &[f32],
    options: &TranscriptionOptions,
    cancellation: &CancellationToken,
) -> anyhow::Result<Transcription> {
    validate_prompt(options.prompt.as_deref())?;
    let fields = options
        .language
        .as_ref()
        .filter(|language| !language.trim().is_empty())
        .map(|language| BTreeMap::from([("language".into(), language.clone())]))
        .unwrap_or_default();
    let RequestOptions::Whisper(options) = requests::merge(
        OnnxTask::Transcription,
        &model.config.request_defaults,
        fields,
    )?
    else {
        anyhow::bail!("inconsistent ONNX transcription configuration");
    };
    let cancel = CancelOnDrop::new(Some(cancellation.clone()));
    let mut lease = tokio::runtime::Handle::current().block_on(async {
        tokio::select! {
            biased;
            () = cancellation.cancelled() => Err(anyhow::anyhow!("live transcription cancelled")),
            result = model.acquire() => result,
        }
    })?;
    let Some(Engine::Adapter(engine)) = lease.engine().as_mut() else {
        anyhow::bail!("inconsistent ONNX transcription engine");
    };
    let transcript = engine.transcribe_pcm(
        samples,
        &options.language,
        options.max_output_tokens,
        &cancel.0,
    )?;
    Ok(Transcription {
        // The text-only stream does not use segment timing for audio ownership.
        segments: vec![TranscriptSegment {
            start_ms: 0,
            end_ms: 0,
            text: transcript.text,
            no_speech_prob: 0.0,
        }],
        language: transcript.language,
        duration_seconds: samples.len() as f64 / f64::from(SPEECH_SAMPLE_RATE),
    })
}
