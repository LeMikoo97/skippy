//! Exercises the full stack against real GGUF files. The C++ side has no
//! llama-dependent tests by design; this is where that coverage lives.
//!
//!   SKIPPY_TEST_MODEL     a BERT-family embedder GGUF (e.g. all-MiniLM-L6-v2;
//!                         end_to_end asserts the Bert family, so nomic/e5
//!                         GGUFs fail there and are not supported fixtures)
//!   SKIPPY_TEST_RERANKER  optional; a reranker with one classifier output
//!   SKIPPY_ASR_TEST_MODEL  optional; a whisper.cpp `ggml-*.bin` model, with
//!   SKIPPY_ASR_TEST_AUDIO  a WAV, MP3 or FLAC clip of speech, and optionally
//!   SKIPPY_ASR_TEST_DEVICE a ggml device name; the three gate one transcription test
//!
//! Tests that need a file skip when their variable is unset or empty. The ASR
//! tests that need no file skip only on a build without speech recognition,
//! and fail instead when SKIPPY_TEST_REQUIRE_MODELS is set.

mod common;

use common::model_env;
use skippy::{
    ASR_MAX_SAMPLES, ASR_SAMPLE_RATE, AsrErrorKind, AsrModel, BorrowedWorkloadErrorKind, LogprobError,
    MAX_TOP_LOGPROBS, ModelPackageInfo, PackageErrorKind, PackageTensorInfo, Pooling, RUNTIME_EVENT_CATEGORY_DEVICE,
    RUNTIME_EVENT_CATEGORY_DIAGNOSTIC, RUNTIME_EVENT_CATEGORY_KV, RUNTIME_EVENT_CATEGORY_MODEL_OPEN,
    RUNTIME_EVENT_CATEGORY_UNLOAD, RUNTIME_EVENT_EMITTER_OPEN_THREAD, RUNTIME_EVENT_FAILURE_IO_ERROR,
    RUNTIME_EVENT_FAILURE_NONE, RUNTIME_EVENT_KIND_DEVICE_READY, RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_RAISED,
    RUNTIME_EVENT_KIND_KV_INITIALIZED, RUNTIME_EVENT_KIND_MODEL_LOAD_PHASE_CHANGED,
    RUNTIME_EVENT_KIND_UNLOAD_COMPLETED, RUNTIME_EVENT_PROGRESS_UNIT_STEPS, RUNTIME_EVENT_V1_ABI_VERSION, Runtime,
    RuntimeError, RuntimeEventInput, RuntimeEventV1, SessionConfig, SessionState, SessionStateError, SignalError,
    StageLayerRange, StagePlannerConfig, StagePlannerErrorKind, StagePlannerProfile, StagePlannerTensor,
    SystemOneErrorKind, SystemOneSlot, TensorRole, Token, TokenLogprob, TokenLogprobs, TokenSignal, TranscribeOptions,
    VerifyRollbackCounts, VocabError, VocabErrorKind, WorkloadError, WorkloadKind, clear_runtime_event_callback,
    compute_context_token_logprobs, compute_context_token_signal, compute_token_signal, emit_runtime_event,
    model_supports_causal_readout, plan_gguf_stages, runtime_events_supported, set_runtime_event_callback,
    summarize_signal_window, system_one_canvas_length, system_one_read, system_one_supported, write_gguf_from_parts,
    write_gguf_from_parts_consuming, write_gguf_metadata_from_parts,
};

fn model_path(variable: &str) -> Option<String> {
    let path = model_env(variable);
    if path.is_none() {
        // Skipping keeps local runs green on a machine without GGUFs; CI sets
        // this so a missing model fails instead of silently reducing coverage.
        if model_env("SKIPPY_TEST_REQUIRE_MODELS").is_some() {
            panic!("{variable} is required when SKIPPY_TEST_REQUIRE_MODELS is set");
        }
        eprintln!("{variable} unset; skipping");
    }
    path
}

fn norm(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn missing_file_is_load_failed() {
    let runtime = Runtime::new().unwrap();
    let error = runtime.load_model("/nonexistent/model.gguf").err();
    // The payload is readable through the public Result: a native load
    // failure names the file it could not load, and a file the parser
    // rejects carries the parser's reason in this same field.
    match error {
        Some(RuntimeError::LoadFailed { message }) => {
            assert!(message.contains("/nonexistent/model.gguf"), "message was: {message}");
        }
        other => panic!("expected LoadFailed, got {other:?}"),
    }
}

#[test]
fn zero_max_tokens_is_unsupported_configuration() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();

    let error = model.create_session(SessionConfig { max_tokens: 0, ..Default::default() }).err();

    assert_eq!(error, Some(RuntimeError::UnsupportedConfiguration));
}

#[test]
fn embedding_model_is_classified_and_embeds_to_unit_length() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();

    let info = *session.workload();
    assert_eq!(info.kind, WorkloadKind::Embedding);
    assert!(info.embedding_pooling.is_some(), "{info:?}");
    assert!(info.output_dimensions > 0, "{info:?}");

    let tokens = session.tokenize("The quick brown fox jumps over the lazy dog.").unwrap();
    assert!(!tokens.is_empty());

    let embedding = session.embed(&tokens).unwrap();
    assert_eq!(embedding.len(), info.output_dimensions);
    assert!((norm(&embedding) - 1.0).abs() < 1e-3, "norm {}", norm(&embedding));
}

#[test]
fn embedding_is_deterministic_and_text_sensitive() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();

    let first = session.tokenize("a cat sat on the mat").unwrap();
    let second = session.tokenize("quarterly revenue projections").unwrap();

    let a = session.embed(&first).unwrap();
    let b = session.embed(&first).unwrap();
    let c = session.embed(&second).unwrap();

    assert_eq!(a, b);
    assert!(dot(&a, &c) < 0.999, "unrelated texts should not coincide: {}", dot(&a, &c));
}

#[test]
fn tokenize_reuses_the_callers_allocation() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();

    let mut tokens: Vec<Token> = Vec::with_capacity(1024);
    let before = tokens.as_ptr();
    session.tokenize_into("short", &mut tokens).unwrap();
    session.tokenize_into("a somewhat longer piece of text", &mut tokens).unwrap();

    assert_eq!(tokens.as_ptr(), before);
    assert!(tokens.capacity() >= 1024);
}

#[test]
fn empty_input_is_rejected_before_the_backend() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();

    assert_eq!(session.embed(&[]).err(), Some(WorkloadError::EmptyInput));
    assert_eq!(session.encode(&[]).err(), Some(WorkloadError::EmptyInput));
}

#[test]
fn input_longer_than_max_tokens_is_rejected() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig { max_tokens: 8, ..Default::default() }).unwrap();

    let tokens = session.tokenize("one two three four five six seven eight nine ten eleven twelve").unwrap();
    assert!(tokens.len() > 8, "need more than 8 tokens, got {}", tokens.len());

    assert_eq!(session.embed(&tokens).err(), Some(WorkloadError::TooManyTokens));
}

#[test]
fn output_too_small_reports_the_required_width() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();
    let width = session.workload().output_dimensions;

    let tokens = session.tokenize("hello").unwrap();
    let mut output = [0.0f32; 1];

    assert_eq!(session.embed_into(&tokens, &mut output).err(), Some(WorkloadError::OutputTooSmall { required: width }));
}

#[test]
fn embedding_model_rejects_other_workloads() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();
    let tokens = session.tokenize("hello").unwrap();

    assert_eq!(session.rerank("q", "d").err(), Some(WorkloadError::UnsupportedWorkload));
    assert_eq!(session.encode(&tokens).err(), Some(WorkloadError::UnsupportedWorkload));
}

#[test]
fn several_sessions_share_a_model_and_release_in_any_order() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();

    let mut first = model.create_session(SessionConfig::default()).unwrap();
    let mut second = model.create_session(SessionConfig::default()).unwrap();
    let tokens = first.tokenize("shared").unwrap();
    let a = first.embed(&tokens).unwrap();
    drop(first);
    let b = second.embed(&tokens).unwrap();

    assert_eq!(a, b);
}

#[test]
fn sessions_are_usable_from_another_thread() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();
    let tokens = session.tokenize("threads").unwrap();
    let here = session.embed(&tokens).unwrap();

    let there = std::thread::scope(|scope| scope.spawn(|| session.embed(&tokens).unwrap()).join().unwrap());

    assert_eq!(here, there);
}

#[test]
fn batched_embeddings_match_single_embeddings() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();

    let texts = ["the quick brown fox", "quarterly revenue projections", "a cat sat on the mat"];
    let mut session = model.create_session(SessionConfig { max_tokens: 512, sequences: 4 }).unwrap();

    let groups: Vec<Vec<Token>> = texts.iter().map(|text| session.tokenize(text).unwrap().to_vec()).collect();
    let batched = session.embed_batch(&groups.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    assert_eq!(batched.len(), texts.len());
    assert_eq!(batched[0].len(), session.workload().output_dimensions);

    // Batched and single decodes take different kernel paths, so agreement is
    // numerical rather than bit-exact (measured ~1e-4 on a unit vector). A
    // pooling mistake would be orders of magnitude larger.
    for (index, group) in groups.iter().enumerate() {
        let single = session.embed(group).unwrap();
        let max = batched[index].iter().zip(&single).map(|(left, right)| (left - right).abs()).fold(0.0f32, f32::max);
        assert!(max < 5e-4, "row {index}: max difference {max}");
    }
}

#[test]
fn batched_rerank_matches_single_scores() {
    let Some(path) = model_path("SKIPPY_TEST_RERANKER") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig { max_tokens: 512, sequences: 2 }).unwrap();

    let query = "What is the capital of France?";
    let documents =
        ["Paris is the capital and largest city of France.", "Photosynthesis converts light into chemical energy."];

    let batched = session.rerank_batch(query, &documents).unwrap();
    assert_eq!(batched.len(), documents.len());
    for (index, document) in documents.iter().enumerate() {
        let single = session.rerank(query, document).unwrap().score;
        assert!((batched[index] - single).abs() < 5e-3, "doc {index}: {} vs {single}", batched[index]);
    }
    assert!(batched[0] > batched[1], "{batched:?}");
}

#[test]
fn batch_beyond_the_session_sequence_budget_is_rejected() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig { max_tokens: 512, sequences: 1 }).unwrap();

    let tokens = session.tokenize("hello").unwrap().to_vec();
    let groups = [tokens.as_slice(), tokens.as_slice()];

    assert_eq!(session.embed_batch(&groups).err(), Some(WorkloadError::TooManySequences));
}

#[test]
fn a_native_failure_in_a_batch_carries_the_backend_text() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();

    // No vocabulary holds this id, so the backend refuses the input itself: the
    // cheapest native failure there is, and its text is the evidence of whose
    // failure it was. A batch owes the caller the same evidence a single embed
    // gives.
    let single = session.embed(&[Token(i32::MAX)]).unwrap_err();
    let batched = session.embed_batch(&[&[Token(i32::MAX)]]).unwrap_err();

    match (single, batched) {
        (WorkloadError::DecodeFailed { message: single }, WorkloadError::DecodeFailed { message: batched }) => {
            assert!(!single.is_empty(), "the backend's reason was empty");
            assert_eq!(single, batched, "the batch dropped the backend's reason");
        }
        (single, batched) => panic!("expected DecodeFailed from both, got {single:?} and {batched:?}"),
    }
}

#[test]
fn released_sessions_do_not_leak_previous_state() {
    let Some(path) = model_path("SKIPPY_TEST_MODEL") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();

    let (first_text, second_text) = ("alpha beta gamma", "quarterly revenue projections");
    let (first, second) = {
        let mut session = model.create_session(SessionConfig::default()).unwrap();
        let a_tokens = session.tokenize(first_text).unwrap().to_vec();
        let a = session.embed(&a_tokens).unwrap();
        let b_tokens = session.tokenize(second_text).unwrap().to_vec();
        let b = session.embed(&b_tokens).unwrap();
        (a, b)
    };

    // A released session's context is retained and handed to the next session.
    // Neither the previous prompt nor its output may survive that handover.
    for _ in 0..8 {
        let mut session = model.create_session(SessionConfig::default()).unwrap();
        let a_tokens = session.tokenize(first_text).unwrap().to_vec();
        let a = session.embed(&a_tokens).unwrap();
        let b_tokens = session.tokenize(second_text).unwrap().to_vec();
        let b = session.embed(&b_tokens).unwrap();
        assert_eq!(a, first, "reused context changed the first text's embedding");
        assert_eq!(b, second, "reused context changed the second text's embedding");
    }
}

#[test]
fn reranker_scores_relevant_document_higher() {
    let Some(path) = model_path("SKIPPY_TEST_RERANKER") else { return };
    let runtime = Runtime::new().unwrap();
    let model = runtime.load_model(&path).unwrap();
    let mut session = model.create_session(SessionConfig::default()).unwrap();

    let info = *session.workload();
    assert_eq!(info.kind, WorkloadKind::Rerank);
    assert_eq!(info.classifier_outputs, 1);
    assert_eq!(info.embedding_pooling, None::<Pooling>);

    let query = "What is the capital of France?";
    let relevant = session.rerank(query, "Paris is the capital and largest city of France.").unwrap();
    let irrelevant = session.rerank(query, "Photosynthesis converts light into chemical energy.").unwrap();

    assert!(relevant.token_count > 0);
    assert!(relevant.score > irrelevant.score, "{relevant:?} vs {irrelevant:?}");
    assert_eq!(session.embed(&[Token(1)]).err(), Some(WorkloadError::UnsupportedWorkload));
}

// ---- Speech recognition ----

/// Speech recognition is built from the whisper.cpp checkout beside llama.cpp.
/// A build without it skips the ASR tests that need no file, like a missing
/// GGUF, and fails instead when `SKIPPY_TEST_REQUIRE_MODELS` demands fixtures.
fn asr_available() -> bool {
    if skippy::asr_supported() {
        return true;
    }
    if model_env("SKIPPY_TEST_REQUIRE_MODELS").is_some() {
        panic!("SKIPPY_TEST_REQUIRE_MODELS is set, but this build has no speech recognition");
    }
    eprintln!("speech recognition unsupported in this build; skipping");
    false
}

/// A 16-bit mono PCM WAV file: RIFF header, `fmt ` and `data` chunks, samples.
fn pcm_wav(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = u32::try_from(size_of_val(samples)).unwrap();
    let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
    let u16_at = |bytes: &mut Vec<u8>, value: u16| bytes.extend_from_slice(&value.to_le_bytes());
    let u32_at = |bytes: &mut Vec<u8>, value: u32| bytes.extend_from_slice(&value.to_le_bytes());
    bytes.extend_from_slice(b"RIFF");
    u32_at(&mut bytes, 36 + data_bytes);
    bytes.extend_from_slice(b"WAVEfmt ");
    u32_at(&mut bytes, 16);
    u16_at(&mut bytes, 1); // PCM
    u16_at(&mut bytes, 1); // mono
    u32_at(&mut bytes, sample_rate);
    u32_at(&mut bytes, sample_rate * 2); // byte rate
    u16_at(&mut bytes, 2); // block align
    u16_at(&mut bytes, 16); // bits per sample
    bytes.extend_from_slice(b"data");
    u32_at(&mut bytes, data_bytes);
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

/// A 90% full-scale sine of `frequency` Hz, sampled at `sample_rate` for
/// `seconds` and quantised to 16 bits.
fn sine(frequency: f64, sample_rate: u32, seconds: f64) -> Vec<i16> {
    let frames = (seconds * f64::from(sample_rate)) as usize;
    (0..frames)
        .map(|frame| {
            let t = frame as f64 / f64::from(sample_rate);
            let angle = 2.0 * std::f64::consts::PI * frequency * t;
            (f64::from(i16::MAX) * 0.9 * angle.sin()).round() as i16
        })
        .collect()
}

/// How far the decoded samples drift from `expected`, as a fraction of full
/// scale, after the decoder's filter has warmed up.
fn max_drift(decoded: &[f32], expected: &[f32]) -> f32 {
    decoded[64..].iter().zip(&expected[64..]).map(|(value, want)| (value - want).abs()).fold(0.0, f32::max)
}

/// How far `decoded` departs from a `frequency` sine sampled at `sample_rate`,
/// as a fraction of full scale: any three consecutive samples of such a sine
/// satisfy `y[n] = 2 cos(w) y[n-1] - y[n-2]`, whatever its phase, so a decoder
/// that shifts or resamples the tone still has to land on the same curve.
fn sine_residual(decoded: &[f32], frequency: f64, sample_rate: u32) -> f32 {
    let w = 2.0 * std::f64::consts::PI * frequency / f64::from(sample_rate);
    let twice_cosine = (2.0 * w.cos()) as f32;
    decoded[64..].windows(3).map(|y| (y[2] - twice_cosine * y[1] + y[0]).abs()).fold(0.0, f32::max)
}

#[test]
fn asr_decode_returns_the_upload_as_16khz_mono_floats() {
    if !asr_available() {
        return;
    }
    // Already 16 kHz: the decoder resamples by one, and every frame survives.
    let input = sine(220.0, ASR_SAMPLE_RATE, 0.25);
    let decoded = skippy::asr_decode_audio(&pcm_wav(&input, ASR_SAMPLE_RATE)).unwrap();
    assert_eq!(decoded.len(), input.len());
    let expected: Vec<f32> = input.iter().map(|sample| f32::from(*sample) / 32768.0).collect();
    assert!(max_drift(&decoded, &expected) < 1e-3, "{decoded:?}");

    // 8 kHz in: one second becomes ASR_SAMPLE_RATE frames, and a 110 Hz tone
    // comes through as the same tone at the same level, whatever delay the
    // resampler's filter adds.
    let input = sine(110.0, 8000, 1.0);
    let decoded = skippy::asr_decode_audio(&pcm_wav(&input, 8000)).unwrap();
    assert!(decoded.len().abs_diff(ASR_SAMPLE_RATE as usize) <= 2, "{}", decoded.len());
    let residual = sine_residual(&decoded, 110.0, ASR_SAMPLE_RATE);
    assert!(residual < 2e-3, "residual {residual}");
    let peak = decoded[64..].iter().fold(0.0f32, |peak, value| peak.max(value.abs()));
    assert!((peak - 0.9).abs() < 5e-3, "peak {peak}");

    // A header without samples is refused rather than decoded to nothing.
    let error = skippy::asr_decode_audio(&pcm_wav(&[], ASR_SAMPLE_RATE)).unwrap_err();
    assert_eq!(error.kind, AsrErrorKind::InvalidArgument);
    assert!(!error.message.is_empty(), "{error:?}");
}

#[test]
fn asr_decode_rejects_other_containers_with_the_native_reason() {
    if !asr_available() {
        return;
    }
    let ogg = [b"OggS".as_slice(), &[0x5a; 60]].concat();
    let error = skippy::asr_decode_audio(&ogg).unwrap_err();
    assert_eq!(error.kind, AsrErrorKind::InvalidArgument);
    // The reason is decoder-side text; it must survive the boundary intact.
    assert_eq!(error.message, "unsupported audio format; send WAV, MP3, or FLAC");
    assert_eq!(error.to_string(), error.message);

    for short in [&b"RIFF"[..], &b"fLaC\0\0"[..]] {
        let error = skippy::asr_decode_audio(short).unwrap_err();
        assert_eq!(error.kind, AsrErrorKind::InvalidArgument, "{short:?}");
    }
}

#[test]
fn asr_open_names_the_missing_model_file_and_an_unknown_device() {
    if !asr_available() {
        return;
    }
    let path = "/nonexistent/ggml-tiny.en.bin";
    let error = AsrModel::open(path, None).unwrap_err();
    assert_eq!(error.kind, AsrErrorKind::ModelError);
    assert!(error.message.contains(path), "{error:?}");

    // The device is checked before the file is touched.
    let error = AsrModel::open(path, Some("No such device 7")).unwrap_err();
    assert_eq!(error.kind, AsrErrorKind::InvalidArgument);
    assert!(error.message.contains("No such device 7"), "{error:?}");
}

#[test]
fn asr_transcribes_a_clip_when_a_model_is_supplied() {
    let (Some(model_path), Some(audio_path)) = (model_env("SKIPPY_ASR_TEST_MODEL"), model_env("SKIPPY_ASR_TEST_AUDIO"))
    else {
        eprintln!("SKIPPY_ASR_TEST_MODEL / SKIPPY_ASR_TEST_AUDIO unset; skipping");
        return;
    };
    let device = model_env("SKIPPY_ASR_TEST_DEVICE");
    let model = AsrModel::open(&model_path, device.as_deref()).unwrap();
    let info = model.info();
    assert!(info.vocab_size > 0 && info.audio_layer_count > 0 && info.mel_count > 0, "{info:?}");

    let samples = skippy::asr_decode_audio(&std::fs::read(&audio_path).unwrap()).unwrap();
    let transcription = model.transcribe(&samples, &TranscribeOptions::default(), || false).unwrap();
    assert!(!transcription.text().is_empty(), "{transcription:?}");
    assert!(transcription.duration_seconds > 0.0);
    assert!(transcription.segments.iter().all(|segment| segment.end_ms > segment.start_ms));

    // The poll is honoured: a caller that cancels gets Cancelled, and so does one that panics.
    let cancelled = model.transcribe(&samples, &TranscribeOptions::default(), || true).unwrap_err();
    assert_eq!(cancelled.kind, AsrErrorKind::Cancelled);
    let panicking = model.transcribe(&samples, &TranscribeOptions::default(), || panic!("poll")).unwrap_err();
    assert_eq!(panicking.kind, AsrErrorKind::Cancelled);

    // Sample bounds are checked before the decoder is asked.
    let error = model.transcribe(&[], &TranscribeOptions::default(), || false).unwrap_err();
    assert_eq!(error.kind, AsrErrorKind::InvalidArgument);
    let error = model.transcribe(&vec![0.0; ASR_MAX_SAMPLES + 1], &TranscribeOptions::default(), || false).unwrap_err();
    assert_eq!(error.kind, AsrErrorKind::InvalidArgument);

    // An English-only model takes neither translation nor another language.
    if !info.multilingual {
        let translate = TranscribeOptions { translate: true, ..TranscribeOptions::default() };
        let error = model.transcribe(&samples, &translate, || false).unwrap_err();
        assert_eq!(error.kind, AsrErrorKind::InvalidArgument);
        let german = TranscribeOptions { language: "de".to_owned(), ..TranscribeOptions::default() };
        let error = model.transcribe(&samples, &german, || false).unwrap_err();
        assert_eq!(error.kind, AsrErrorKind::InvalidArgument);
    }
}

#[test]
fn borrowed_vocab_rejects_null_model_without_crashing() {
    let err: VocabError = unsafe { skippy::vocab_tokenize_bounded(std::ptr::null(), "hello", true, 16) }.unwrap_err();
    assert_eq!(err.kind, VocabErrorKind::InvalidArgument);
    assert!(!err.message.is_empty());
    assert!(!err.to_string().is_empty());

    let err: VocabError = unsafe { skippy::vocab_detokenize_bytes(std::ptr::null(), &[1, 2, 3]) }.unwrap_err();
    assert_eq!(err.kind, VocabErrorKind::InvalidArgument);
    assert!(!err.message.is_empty());

    let err: VocabError = unsafe { skippy::vocab_token_is_eog(std::ptr::null(), 0) }.unwrap_err();
    assert_eq!(err.kind, VocabErrorKind::InvalidArgument);
    assert!(!err.message.is_empty());
}

#[test]
fn compute_token_signal_and_window_match_expected_values() {
    assert_eq!(compute_token_signal(&[]), Err(SignalError::EmptyLogits));
    assert_eq!(compute_token_signal(&[0.0f32, f32::NAN]), Err(SignalError::NonFiniteLogits));
    assert_eq!(compute_token_signal(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), Err(SignalError::NonFiniteLogits));

    let single = compute_token_signal(&[2.5f32]).unwrap();
    assert_eq!(single.entropy, 0.0);
    assert_eq!(single.top_logprob, 0.0);
    assert_eq!(single.second_logprob, f32::NEG_INFINITY);
    assert_eq!(single.margin, f32::INFINITY);
    assert_eq!(single.top_token, 0);
    assert_eq!(single.second_token, 0);

    let logits = [1.0f32, 3.0, 3.0, 2.0];
    let sig = compute_token_signal(&logits).unwrap();
    let max = 3.0f64;
    let lse = max + logits.iter().map(|&x| (f64::from(x) - max).exp()).sum::<f64>().ln();
    let expected_top = (3.0f64 - lse) as f32;
    assert_eq!(sig.top_token, 1);
    assert_eq!(sig.second_token, 2);
    assert!((sig.top_logprob - expected_top).abs() < 1e-5);
    assert!((sig.second_logprob - expected_top).abs() < 1e-5);
    assert_eq!(sig.margin, 0.0);
    assert!(sig.entropy > 0.0);

    assert_eq!(summarize_signal_window(&[], &[], 4), Err(SignalError::EmptyHistory));
    assert_eq!(summarize_signal_window(&[sig], &[], 0), Err(SignalError::ZeroWindowSize));

    let history = [
        TokenSignal { entropy: 5.0, margin: 0.2, ..TokenSignal::default() },
        TokenSignal { entropy: 4.0, margin: 1.0, ..TokenSignal::default() },
        TokenSignal { entropy: 4.1, margin: 2.0, ..TokenSignal::default() },
    ];
    let summary = summarize_signal_window(&history, &[10, 10, 20, 20, 20], 2).unwrap();
    assert_eq!(summary.token_count, 2);
    assert!((summary.mean_entropy - 4.05).abs() < 1e-5);
    assert_eq!(summary.max_entropy, 4.1);
    assert!((summary.mean_margin - 1.5).abs() < 1e-5);
    assert_eq!(summary.min_margin, 1.0);
    assert_eq!(summary.high_entropy_count, 1);
    assert_eq!(summary.repetition_count, 1);
}

#[test]
fn compute_context_token_signal_rejects_null_pointers_without_crashing() {
    let err = unsafe { compute_context_token_signal(std::ptr::null(), std::ptr::null_mut(), -1) }.unwrap_err();
    assert_eq!(err, SignalError::EmptyLogits);
}

#[test]
fn system_one_and_causal_readout_reject_null_pointers_without_crashing() {
    let expected =
        if system_one_supported() { SystemOneErrorKind::InvalidArgument } else { SystemOneErrorKind::Unsupported };
    let canvas_err = unsafe { system_one_canvas_length(std::ptr::null()) }.unwrap_err();
    assert_eq!(canvas_err.kind, expected);
    let slot = SystemOneSlot { canvas_position: 0, label_token_offset: 0, label_token_count: 1 };
    let read_err = unsafe { system_one_read(std::ptr::null_mut(), std::ptr::null_mut(), 0, &[1], &[2], &[3], &[slot]) }
        .unwrap_err();
    assert_eq!(read_err.kind, expected);
    assert!(!unsafe { model_supports_causal_readout(std::ptr::null()) });
}

#[test]
fn borrowed_workloads_reject_null_pointers_without_crashing() {
    let info_err = unsafe { skippy::borrowed_model_workload_info(std::ptr::null(), std::ptr::null()) }.unwrap_err();
    let embed_err =
        unsafe { skippy::borrowed_session_embed(std::ptr::null(), std::ptr::null_mut(), 0, &[1, 2], 4) }.unwrap_err();
    let rerank_err =
        unsafe { skippy::borrowed_session_rerank(std::ptr::null(), std::ptr::null_mut(), 0, "query", "doc") }
            .unwrap_err();
    let encode_err =
        unsafe { skippy::borrowed_session_encode_prompt(std::ptr::null(), std::ptr::null_mut(), &[1, 2]) }.unwrap_err();

    for err in [info_err, embed_err, rerank_err, encode_err] {
        assert_eq!(err.kind, BorrowedWorkloadErrorKind::InvalidArgument);
        assert!(!err.message.is_empty());
        assert!(!err.to_string().is_empty());
    }
}

// ---- Model package ----

struct TempPackageDir {
    path: std::path::PathBuf,
}

impl TempPackageDir {
    fn new(label: &str) -> Self {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("skippy-pkg-test-{label}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempPackageDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

enum GgufTestKv<'a> {
    U16(&'a str, u16),
    Str(&'a str, &'a str),
}

struct GgufTestTensor<'a> {
    name: &'a str,
    dims: &'a [i64],
    fill: u8,
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn align_up_32(n: usize) -> usize {
    (n + 31) & !31
}

fn write_minimal_gguf_v3(path: &std::path::Path, kvs: &[GgufTestKv<'_>], tensors: &[GgufTestTensor<'_>]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for kv in kvs {
        match kv {
            GgufTestKv::U16(k, v) => {
                push_gguf_str(&mut out, k);
                out.extend_from_slice(&2u32.to_le_bytes()); // GGUF_TYPE_UINT16
                out.extend_from_slice(&v.to_le_bytes());
            }
            GgufTestKv::Str(k, v) => {
                push_gguf_str(&mut out, k);
                out.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
                push_gguf_str(&mut out, v);
            }
        }
    }

    let mut data_offset = 0usize;
    let mut tensor_blobs = Vec::with_capacity(tensors.len());
    for t in tensors {
        push_gguf_str(&mut out, t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        out.extend_from_slice(&(data_offset as u64).to_le_bytes());

        let elem_count: usize = t.dims.iter().map(|&d| usize::try_from(d).unwrap()).product();
        let byte_size = elem_count * 4;
        tensor_blobs.push(vec![t.fill; byte_size]);
        data_offset += align_up_32(byte_size);
    }

    out.resize(align_up_32(out.len()), 0);
    for blob in tensor_blobs {
        let padded = align_up_32(blob.len());
        out.extend_from_slice(&blob);
        out.resize(out.len() + (padded - blob.len()), 0);
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn model_package_open_missing_file_returns_model_error() {
    let missing = "/nonexistent/model-package.gguf";
    let err = ModelPackageInfo::open(missing).unwrap_err();
    assert_eq!(err.kind, PackageErrorKind::ModelError);
    assert!(err.message.contains(missing), "message was: {}", err.message);
}

#[test]
fn model_package_open_inspects_tensors_roles_and_layer_indices() {
    let dir = TempPackageDir::new("inspect");
    let model_path = dir.path.join("fixture.gguf");
    write_minimal_gguf_v3(
        &model_path,
        &[GgufTestKv::Str("general.architecture", "llama")],
        &[
            GgufTestTensor { name: "token_embd.weight", dims: &[4, 2], fill: 0x11 },
            GgufTestTensor { name: "blk.3.attn_q.weight", dims: &[2, 2], fill: 0x22 },
            GgufTestTensor { name: "cache_k_l7", dims: &[4], fill: 0x33 },
            GgufTestTensor { name: "output_norm.weight", dims: &[4], fill: 0x44 },
            GgufTestTensor { name: "output.weight", dims: &[4, 2], fill: 0x55 },
            GgufTestTensor { name: "rope_freqs.weight", dims: &[2], fill: 0x66 },
        ],
    );

    let info = ModelPackageInfo::open(&model_path).unwrap();
    assert_eq!(info.tensor_count(), 6);
    assert_eq!(
        info.tensors().unwrap(),
        vec![
            PackageTensorInfo {
                name: "token_embd.weight".to_owned(),
                layer_index: None,
                role: TensorRole::Embedding,
                ggml_type: 0,
                byte_size: 32,
                element_count: 8,
            },
            PackageTensorInfo {
                name: "blk.3.attn_q.weight".to_owned(),
                layer_index: Some(3),
                role: TensorRole::Layer,
                ggml_type: 0,
                byte_size: 16,
                element_count: 4,
            },
            PackageTensorInfo {
                name: "cache_k_l7".to_owned(),
                layer_index: Some(7),
                role: TensorRole::Layer,
                ggml_type: 0,
                byte_size: 16,
                element_count: 4,
            },
            PackageTensorInfo {
                name: "output_norm.weight".to_owned(),
                layer_index: None,
                role: TensorRole::FinalNorm,
                ggml_type: 0,
                byte_size: 16,
                element_count: 4,
            },
            PackageTensorInfo {
                name: "output.weight".to_owned(),
                layer_index: None,
                role: TensorRole::Output,
                ggml_type: 0,
                byte_size: 32,
                element_count: 8,
            },
            PackageTensorInfo {
                name: "rope_freqs.weight".to_owned(),
                layer_index: None,
                role: TensorRole::Metadata,
                ggml_type: 0,
                byte_size: 8,
                element_count: 2,
            },
        ]
    );
    assert_eq!(info.tensor_at(1).unwrap().layer_index, Some(3));
    assert_eq!(info.tensor_at(6).unwrap_err().kind, PackageErrorKind::InvalidArgument);
}

#[test]
fn model_package_writes_metadata_and_materializes_parts_with_consuming() {
    let dir = TempPackageDir::new("parts");
    let part0 = dir.path.join("part-0.gguf");
    let part1 = dir.path.join("part-1.gguf");
    write_minimal_gguf_v3(
        &part0,
        &[GgufTestKv::U16("split.no", 0), GgufTestKv::U16("split.count", 2)],
        &[
            GgufTestTensor { name: "token_embd.weight", dims: &[4], fill: 0xaa },
            GgufTestTensor { name: "blk.0.attn_q.weight", dims: &[4], fill: 0xbb },
        ],
    );
    write_minimal_gguf_v3(
        &part1,
        &[GgufTestKv::U16("split.no", 1), GgufTestKv::U16("split.count", 2)],
        &[
            GgufTestTensor { name: "blk.0.attn_q.weight", dims: &[4], fill: 0xff },
            GgufTestTensor { name: "output.weight", dims: &[8], fill: 0xcc },
        ],
    );

    // Out-of-order split metadata is rejected for metadata-only packages.
    let bad_meta = dir.path.join("bad-meta.gguf");
    let err = write_gguf_metadata_from_parts(&[&part1, &part0], &bad_meta).unwrap_err();
    assert_eq!(err.kind, PackageErrorKind::InvalidArgument);

    let meta_out = dir.path.join("package.meta.gguf");
    write_gguf_metadata_from_parts(&[&part0, &part1], &meta_out).unwrap();
    let meta_info = ModelPackageInfo::open(&meta_out).unwrap();
    let names: Vec<String> = meta_info.tensors().unwrap().into_iter().map(|t| t.name).collect();
    assert_eq!(names, ["token_embd.weight", "blk.0.attn_q.weight", "output.weight"]);

    let materialized_out = dir.path.join("materialized.gguf");
    write_gguf_from_parts(&[&part0, &part1], &materialized_out).unwrap();
    assert!(part0.exists());
    assert!(part1.exists());
    let materialized_info = ModelPackageInfo::open(&materialized_out).unwrap();
    assert_eq!(materialized_info.tensor_count(), 3);
    let materialized_bytes = std::fs::read(&materialized_out).unwrap();
    assert!(materialized_bytes.windows(16).any(|w| w == [0xaa; 16]));
    assert!(materialized_bytes.windows(16).any(|w| w == [0xbb; 16]));
    assert!(materialized_bytes.windows(32).any(|w| w == [0xcc; 32]));
    assert!(!materialized_bytes.windows(16).any(|w| w == [0xff; 16]));

    let consumed_out = dir.path.join("consumed.gguf");
    write_gguf_from_parts_consuming(&[&part0, &part1], &consumed_out).unwrap();
    assert!(!part0.exists(), "part-0.gguf should have been unlinked");
    assert!(!part1.exists(), "part-1.gguf should have been unlinked");
    assert_eq!(std::fs::read(&consumed_out).unwrap(), materialized_bytes);
}

#[test]
fn plan_gguf_stages_rejects_empty_and_missing_shard_configs_without_crashing() {
    let range = [StageLayerRange { start: 0, end: 1 }];

    let empty_err = plan_gguf_stages(&StagePlannerConfig::default(), &range, true).unwrap_err();
    assert_eq!(empty_err.kind, StagePlannerErrorKind::Rejected);
    assert!(!empty_err.message.is_empty());

    let missing_shard_config = StagePlannerConfig {
        package_id: "sha256:0000000000000000000000000000000000000000000000000000000000000000".to_owned(),
        shard_paths: vec!["/nonexistent/missing-stage-shard.gguf".to_owned()],
        tensors: vec![StagePlannerTensor {
            tensor_id: "token_embd.weight".to_owned(),
            native_name: "token_embd.weight".to_owned(),
            ggml_type: 0,
            dimensions: vec![4, 2],
            split_no: 0,
            data_offset: 0,
            stored_length: 32,
        }],
        profiles: vec![StagePlannerProfile {
            profile_id: "decode".to_owned(),
            n_tokens: 1,
            n_sequences: 1,
            n_outputs: 1,
            n_recurrent_rollback_sequences: 0,
        }],
        graph_configuration_id: "test-graph-config".to_owned(),
        backend_id: "cpu".to_owned(),
    };
    let missing_err = plan_gguf_stages(&missing_shard_config, &range, true).unwrap_err();
    assert!(
        matches!(missing_err.kind, StagePlannerErrorKind::BackendFailed | StagePlannerErrorKind::Rejected),
        "unexpected error: {missing_err:?}"
    );
    assert!(!missing_err.message.is_empty());

    let mut bad_rank = missing_shard_config.clone();
    bad_rank.tensors[0].dimensions = vec![1, 2, 3, 4, 5];
    let rank_err = plan_gguf_stages(&bad_rank, &range, false).unwrap_err();
    assert_eq!(rank_err.kind, StagePlannerErrorKind::Rejected);
    assert!(!rank_err.message.is_empty());

    let empty_ranges_err = plan_gguf_stages(&missing_shard_config, &[], true).unwrap_err();
    assert_eq!(empty_ranges_err.kind, StagePlannerErrorKind::Rejected);
    assert!(!empty_ranges_err.message.is_empty());
}

#[test]
fn trace_collector_records_drains_and_validates_tags_across_threads() {
    use skippy::{
        GPU_COMMAND_TIMING_ABI_VERSION, GpuCommandTimingRecord, GpuOpClass, NATIVE_SPAN_ABI_VERSION,
        NATIVE_SPAN_ID_BIT, NativeSpanRecord, SpanId, TraceCollector, TraceTag, TracingErrorKind,
    };

    assert_eq!(TraceTag::new(NATIVE_SPAN_ID_BIT).unwrap_err().kind, TracingErrorKind::InvalidTag);
    let tag = TraceTag::new(9001).unwrap();

    let mut collector = TraceCollector::new().unwrap();
    assert!(!collector.backend_tracing_enabled());

    collector.enable_backend_tracing().unwrap();
    assert!(collector.backend_tracing_enabled());
    collector.set_trace_tag(tag).unwrap();

    let long_detail = "x".repeat(200);
    let span_id = collector.next_span_id();
    assert!(SpanId::parse(span_id.raw()).is_some());
    assert!(
        collector
            .record_span(&NativeSpanRecord {
                abi_version: NATIVE_SPAN_ABI_VERSION,
                id: span_id.raw(),
                parent: tag.raw(),
                name: "rust.integration.span".to_owned(),
                detail: long_detail,
                start_unix_ns: 100,
                end_unix_ns: 250,
                value_name: "bytes".to_owned(),
                value: 4096,
                name_truncated: false,
                detail_truncated: false,
                value_name_truncated: false,
            })
            .unwrap()
    );

    assert!(
        collector
            .record_gpu_timing(&GpuCommandTimingRecord {
                abi_version: GPU_COMMAND_TIMING_ABI_VERSION,
                tag: tag.raw(),
                backend_name: "MTL".to_owned(),
                context_id: 1,
                compute_index: 2,
                command_index: 0,
                command_count: 1,
                node_count: 8,
                status: 0,
                encode_start_unix_ns: 10,
                encode_end_unix_ns: 20,
                execute_start_unix_ns: 30,
                execute_end_unix_ns: 90,
                op_class: GpuOpClass::Attention,
                layer: 3,
                split_by_class: true,
                attention_kv_cells: 128,
                attention_queries: 4,
                attention_row_list_nodes: 2,
                attention_flash_nodes: 2,
                attention_nodes: 2,
                matmul_nodes: 4,
                recurrent_nodes: 0,
                kv_write_nodes: 1,
                other_nodes: 1,
                attention_bytes: 1024,
                matmul_bytes: 2048,
                recurrent_bytes: 0,
                kv_write_bytes: 512,
                other_bytes: 64,
                recurrent_states: 0,
                recurrent_states_carried: 0,
            })
            .unwrap()
    );

    let drained_spans = collector.drain_spans(64).unwrap();
    assert_eq!(drained_spans.dropped, 0);
    let recorded_span = drained_spans.spans.iter().find(|s| s.id == span_id.raw()).expect("recorded span present");
    assert_eq!(recorded_span.name, "rust.integration.span");
    assert_eq!(recorded_span.detail.len(), 128);
    assert!(recorded_span.detail_truncated);
    assert!(!recorded_span.name_truncated);
    assert_eq!(recorded_span.value, 4096);

    let drained_timings = collector.drain_gpu_timings(64).unwrap();
    assert_eq!(drained_timings.dropped, 0);
    assert_eq!(drained_timings.timings.len(), 1);
    assert_eq!(drained_timings.timings[0].op_class, GpuOpClass::Attention);
    assert_eq!(drained_timings.timings[0].backend_name, "MTL");
    assert_eq!(drained_timings.timings[0].tag, tag.raw());

    // Concurrent lock-free sharing across threads (`Sync`) without any mutex.
    std::thread::scope(|scope| {
        for worker in 0..4u64 {
            let collector_ref = &collector;
            scope.spawn(move || {
                let worker_tag = TraceTag::new(worker + 1).unwrap();
                collector_ref.set_trace_tag(worker_tag).unwrap();
                for seq in 0..50 {
                    let id = collector_ref.next_span_id();
                    collector_ref
                        .record_span(&NativeSpanRecord {
                            abi_version: NATIVE_SPAN_ABI_VERSION,
                            id: id.raw(),
                            parent: worker_tag.raw(),
                            name: "rust.thread.span".to_owned(),
                            detail: String::new(),
                            start_unix_ns: seq,
                            end_unix_ns: seq + 1,
                            value_name: String::new(),
                            value: seq,
                            name_truncated: false,
                            detail_truncated: false,
                            value_name_truncated: false,
                        })
                        .unwrap();
                }
            });
        }
    });

    let thread_spans = collector.drain_spans(512).unwrap();
    let thread_span_count = thread_spans.spans.iter().filter(|span| span.name == "rust.thread.span").count();
    assert_eq!(thread_span_count, 200);
    assert_eq!(collector.dropped_spans(), 0);
    assert_eq!(collector.dropped_gpu_timings(), 0);

    collector.clear_trace_tag().unwrap();
    collector.disable_backend_tracing().unwrap();
    assert!(!collector.backend_tracing_enabled());
}

// --- Context Logprobs & SessionState ---

#[test]
fn compute_context_token_logprobs_rejects_null_pointers_and_excess_top_count() {
    let err =
        unsafe { compute_context_token_logprobs(std::ptr::null(), std::ptr::null_mut(), -1, Token(0), 0) }.unwrap_err();
    assert_eq!(err, LogprobError::EmptyLogits);

    let err_top = unsafe {
        compute_context_token_logprobs(std::ptr::null(), std::ptr::null_mut(), -1, Token(0), MAX_TOP_LOGPROBS + 1)
    }
    .unwrap_err();
    assert_eq!(err_top, LogprobError::TopCountTooLarge);
}

#[test]
fn session_state_construction_borrowed_prefix_and_negative_rejection() {
    let plain = SessionState::new().unwrap();
    assert_eq!(plain.position(), 0);
    assert!(!plain.has_borrowed_prefix());
    assert_eq!(plain.borrowed_prefix_tokens(), None);
    assert!(!plain.reset_required());
    assert_eq!(plain.verify_rollbacks(), VerifyRollbackCounts { in_place: 0, checkpointed: 0 });
    assert_eq!(plain.token_history().unwrap(), Vec::<i32>::new());
    assert_eq!(plain.signal_history().unwrap(), Vec::<TokenSignal>::new());
    assert_eq!(plain.pending_logprobs_count(), 0);

    assert_eq!(SessionState::from_borrowed_prefix(-1).unwrap_err(), SessionStateError::NegativePosition);
    assert_eq!(SessionState::from_borrowed_prefix(i32::MIN).unwrap_err(), SessionStateError::NegativePosition);

    let zero_borrowed = SessionState::from_borrowed_prefix(0).unwrap();
    assert_eq!(zero_borrowed.position(), 0);
    assert!(zero_borrowed.has_borrowed_prefix());
    assert_eq!(zero_borrowed.borrowed_prefix_tokens(), Some(0));

    let borrowed = SessionState::from_borrowed_prefix(3).unwrap();
    assert_eq!(borrowed.position(), 3);
    assert!(borrowed.has_borrowed_prefix());
    assert_eq!(borrowed.borrowed_prefix_tokens(), Some(3));
}

#[test]
fn session_state_record_trim_overflow_and_history_mismatch() {
    let mut state = SessionState::new().unwrap();
    state.record_decoded_tokens(&[]).unwrap();
    state.record_decoded_tokens(&[10, 20, 30, 40]).unwrap();
    assert_eq!(state.position(), 4);
    assert_eq!(state.token_history().unwrap(), vec![10, 20, 30, 40]);

    for i in 1..=4 {
        state
            .record_token_signal(TokenSignal {
                entropy: i as f32,
                top_logprob: -0.2,
                second_logprob: -1.5,
                margin: 1.3,
                top_token: i,
                second_token: i + 10,
            })
            .unwrap();
    }
    state.record_token_logprobs(&TokenLogprobs { token: Token(40), logprob: -0.4, top: Vec::new() }).unwrap();
    assert_eq!(state.pending_logprobs_count(), 1);

    assert_eq!(state.trim(-1).unwrap_err(), SessionStateError::NegativePosition);
    assert_eq!(state.trim(5).unwrap_err(), SessionStateError::PositionExceedsHistory);
    assert_eq!(state.position(), 4);

    // Trimming to current position preserves pending logprobs and histories.
    state.trim(4).unwrap();
    assert_eq!(state.pending_logprobs_count(), 1);

    // Trimming strictly backwards truncates histories and clears pending logprobs.
    state.trim(2).unwrap();
    assert_eq!(state.position(), 2);
    assert_eq!(state.token_history().unwrap(), vec![10, 20]);
    let sigs = state.signal_history().unwrap();
    assert_eq!(sigs.len(), 2);
    assert_eq!(sigs[0].top_token, 1);
    assert_eq!(sigs[1].top_token, 2);
    assert_eq!(state.pending_logprobs_count(), 0);

    // set_position rejects negatives and truncates when shrinking.
    assert_eq!(state.set_position(-1).unwrap_err(), SessionStateError::NegativePosition);
    state.set_position(1).unwrap();
    assert_eq!(state.position(), 1);
    assert_eq!(state.token_history().unwrap(), vec![10]);
    assert_eq!(state.signal_history().unwrap().len(), 1);

    // restore_token_history enforces exact length match with position.
    assert_eq!(state.restore_token_history(&[1, 2]).unwrap_err(), SessionStateError::HistoryLengthMismatch);
    state.restore_token_history(&[99]).unwrap();
    assert_eq!(state.token_history().unwrap(), vec![99]);
    state.clear_signals();
    assert!(state.signal_history().unwrap().is_empty());
    assert_eq!(state.token_history().unwrap(), vec![99]);

    // restore_prefix replaces position and history and clears signals/logprobs.
    state.restore_prefix(&[100, 200, 300]).unwrap();
    assert_eq!(state.position(), 3);
    assert_eq!(state.token_history().unwrap(), vec![100, 200, 300]);
    assert!(state.signal_history().unwrap().is_empty());
    assert_eq!(state.pending_logprobs_count(), 0);

    // mark_reset_required blocks further decoded token recording until reset.
    state.mark_reset_required();
    assert!(state.reset_required());
    assert_eq!(state.record_decoded_tokens(&[400]).unwrap_err(), SessionStateError::ResetRequired);
    assert_eq!(state.position(), 3);

    // Position overflow near i32::MAX is rejected without mutating state.
    let mut near_max = SessionState::from_borrowed_prefix(i32::MAX - 1).unwrap();
    assert_eq!(near_max.record_decoded_tokens(&[1, 2]).unwrap_err(), SessionStateError::PositionOverflow);
    assert_eq!(near_max.position(), i32::MAX - 1);
    assert!(near_max.token_history().unwrap().is_empty());
    near_max.record_decoded_tokens(&[7]).unwrap();
    assert_eq!(near_max.position(), i32::MAX);
    assert_eq!(near_max.record_decoded_tokens(&[8]).unwrap_err(), SessionStateError::PositionOverflow);
}

#[test]
fn session_state_logprobs_fifo_rollbacks_reset_and_non_chat_clear() {
    let mut state = SessionState::from_borrowed_prefix(2).unwrap();
    state.restore_token_history(&[5, 6]).unwrap();
    state.record_decoded_tokens(&[7, 8]).unwrap();
    state
        .record_token_signal(TokenSignal {
            entropy: 1.0,
            top_logprob: -0.1,
            second_logprob: -2.0,
            margin: 1.9,
            top_token: 7,
            second_token: 9,
        })
        .unwrap();

    let too_many_top = TokenLogprobs {
        token: Token(7),
        logprob: -0.1,
        top: (0..=MAX_TOP_LOGPROBS as i32).map(|id| TokenLogprob { token: Token(id), logprob: -0.5 }).collect(),
    };
    assert_eq!(state.record_token_logprobs(&too_many_top).unwrap_err(), SessionStateError::TopCountTooLarge);
    assert_eq!(state.pending_logprobs_count(), 0);

    let first = TokenLogprobs {
        token: Token(7),
        logprob: -0.25,
        top: vec![TokenLogprob { token: Token(7), logprob: -0.25 }, TokenLogprob { token: Token(9), logprob: -1.5 }],
    };
    let second = TokenLogprobs { token: Token(8), logprob: -0.5, top: Vec::new() };
    let third = TokenLogprobs { token: Token(9), logprob: -0.75, top: Vec::new() };
    state.record_token_logprobs(&first).unwrap();
    state.record_token_logprobs(&second).unwrap();
    state.record_token_logprobs(&third).unwrap();
    assert_eq!(state.pending_logprobs_count(), 3);

    assert!(state.take_token_logprobs(0).unwrap().is_empty());
    assert_eq!(state.take_token_logprobs(2).unwrap(), vec![first, second]);
    assert_eq!(state.pending_logprobs_count(), 1);
    assert_eq!(state.take_token_logprobs(8).unwrap(), vec![third]);
    assert_eq!(state.pending_logprobs_count(), 0);

    state.record_verify_in_place();
    state.record_verify_checkpointed();
    state.record_verify_checkpointed();
    assert_eq!(state.verify_rollbacks(), VerifyRollbackCounts { in_place: 1, checkpointed: 2 });

    // Re-queue one entry and mark reset required before verifying reset().
    state.record_token_logprobs(&TokenLogprobs { token: Token(11), logprob: -0.1, top: Vec::new() }).unwrap();
    state.mark_reset_required();
    state.reset();
    assert_eq!(state.position(), 2);
    assert_eq!(state.borrowed_prefix_tokens(), Some(2));
    assert_eq!(state.token_history().unwrap(), vec![5, 6]);
    assert!(state.signal_history().unwrap().is_empty());
    assert_eq!(state.pending_logprobs_count(), 0);
    assert!(!state.reset_required());
    assert_eq!(state.verify_rollbacks(), VerifyRollbackCounts { in_place: 0, checkpointed: 0 });

    // Non-chat workload clear resets position/histories while keeping borrowed_prefix_tokens and verify_rollbacks.
    state.record_decoded_tokens(&[12]).unwrap();
    state.record_verify_in_place();
    state.clear_for_non_chat_workload();
    assert_eq!(state.position(), 0);
    assert_eq!(state.borrowed_prefix_tokens(), Some(2));
    assert!(state.token_history().unwrap().is_empty());
    assert_eq!(state.verify_rollbacks(), VerifyRollbackCounts { in_place: 1, checkpointed: 0 });

    // SessionState is Send and usable after moving to another thread.
    let moved_pos = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                state.record_decoded_tokens(&[42]).unwrap();
                state.position()
            })
            .join()
            .unwrap()
    });
    assert_eq!(moved_pos, 1);
}

#[test]
fn receipts_runtime_source_and_stored_row_error_work_and_null_ctx_is_rejected() {
    use skippy::receipts::{
        RECEIPT_REPLAY_SEQ_RM, RECEIPT_STRUCT_ABI_VERSION, RECEIPT_TENSOR_MATMUL_OUTPUT, ReceiptAnchor,
        ReceiptErrorKind, ReceiptGlueRequest, ReceiptGlueValue, ReceiptMemoryEvent, ReceiptReplayStep, ReceiptScratch,
        ReceiptStageInput, arm_state, eval_entry, eval_glue, eval_region, flush_recorder, kv_streams, pin_cells,
        read_rows, receipt_runtime_source, receipt_stored_row_error, replay, replay_anchored, replay_committed,
        seed_replay, seed_state, set_recorder, set_state_observer,
    };

    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ReceiptScratch>();
    assert_eq!(std::mem::size_of::<ReceiptMemoryEvent>(), 28);

    let source = receipt_runtime_source();
    assert!(!source.is_empty());
    assert_ne!(source, "unknown");
    assert!(source.starts_with("llama.cpp "), "unexpected source: {source}");

    let computed = [3.0f32, -4.0, 0.0, 0.0];
    let mut stored = [0u8; 16];
    for (dst, val) in stored.as_chunks_mut::<4>().0.iter_mut().zip(computed.iter()) {
        *dst = val.to_le_bytes();
    }
    let exact = receipt_stored_row_error(0, &stored, &computed).unwrap();
    assert_eq!(exact.stored_error, 0.0);
    assert_eq!(exact.rounding_error, 0.0);
    assert!((exact.norm - 5.0).abs() < 1e-12);

    let bad_type = receipt_stored_row_error(-1, &stored, &computed).unwrap_err();
    assert_eq!(bad_type.kind, ReceiptErrorKind::InvalidArgument);
    assert!(!bad_type.message.is_empty());

    let bad_len = receipt_stored_row_error(0, &stored[..8], &computed).unwrap_err();
    assert_eq!(bad_len.kind, ReceiptErrorKind::InvalidArgument);
    assert!(bad_len.message.contains("16 bytes, not 8"), "{}", bad_len.message);

    let scratch = ReceiptScratch::new().unwrap();
    scratch.release().unwrap();

    for err in [
        unsafe { set_recorder(std::ptr::null_mut(), None, None, std::ptr::null_mut()) }.unwrap_err(),
        unsafe { set_state_observer(std::ptr::null_mut(), None, std::ptr::null_mut()) }.unwrap_err(),
        unsafe { flush_recorder(std::ptr::null_mut()) }.unwrap_err(),
        unsafe { arm_state(std::ptr::null_mut(), 0) }.unwrap_err(),
        unsafe {
            replay(
                std::ptr::null_mut(),
                &scratch,
                None,
                0,
                &[],
                &[] as &[ReceiptReplayStep],
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe {
            replay_committed(
                std::ptr::null_mut(),
                &scratch,
                None,
                0,
                &[],
                &[] as &[ReceiptReplayStep],
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe {
            replay_anchored(
                std::ptr::null_mut(),
                &scratch,
                None,
                0,
                &[],
                &[] as &[ReceiptReplayStep],
                &[],
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe { seed_replay(std::ptr::null_mut(), &scratch, 0, &[], &[], 4) }.unwrap_err(),
        unsafe { seed_state(std::ptr::null_mut(), &scratch, 0, &[1, 2, 3]) }.unwrap_err(),
        unsafe { read_rows(std::ptr::null_mut(), 0, 0, &[], None, std::ptr::null_mut()) }.unwrap_err(),
        unsafe { pin_cells(std::ptr::null_mut(), &[], &[]) }.unwrap_err(),
        unsafe { kv_streams(std::ptr::null_mut()) }.unwrap_err(),
        unsafe {
            eval_glue(
                std::ptr::null_mut(),
                &scratch,
                None,
                &ReceiptGlueRequest {
                    abi_version: RECEIPT_STRUCT_ABI_VERSION,
                    struct_size: std::mem::size_of::<ReceiptGlueRequest>() as u32,
                    layer: 0,
                    n_cols: 0,
                    pos: std::ptr::null(),
                    residual: std::ptr::null(),
                    residual_len: 0,
                    n_values: 0,
                    values: std::ptr::null(),
                },
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe {
            eval_region(
                std::ptr::null_mut(),
                &scratch,
                None,
                &ReceiptGlueRequest {
                    abi_version: RECEIPT_STRUCT_ABI_VERSION,
                    struct_size: std::mem::size_of::<ReceiptGlueRequest>() as u32,
                    layer: 0,
                    n_cols: 0,
                    pos: std::ptr::null(),
                    residual: std::ptr::null(),
                    residual_len: 0,
                    n_values: 0,
                    values: std::ptr::null(),
                },
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe { eval_entry(std::ptr::null_mut(), &scratch, &[1], &[0], None, std::ptr::null_mut()) }.unwrap_err(),
    ] {
        assert_eq!(err.kind, ReceiptErrorKind::InvalidArgument);
        assert!(!err.message.is_empty());
    }

    let valid_stage_input = ReceiptStageInput {
        abi_version: RECEIPT_STRUCT_ABI_VERSION,
        struct_size: std::mem::size_of::<ReceiptStageInput>() as u32,
        ggml_type: 0,
        width: 16,
    };
    let bad_ver_stage_input = ReceiptStageInput { abi_version: RECEIPT_STRUCT_ABI_VERSION + 1, ..valid_stage_input };
    let bad_size_stage_input = ReceiptStageInput { struct_size: 4, ..valid_stage_input };

    let valid_step = ReceiptReplayStep {
        abi_version: RECEIPT_STRUCT_ABI_VERSION,
        struct_size: std::mem::size_of::<ReceiptReplayStep>() as u32,
        kind: RECEIPT_REPLAY_SEQ_RM,
        n_tokens: 0,
        token: std::ptr::null(),
        seq: std::ptr::null(),
        pos: std::ptr::null(),
        output: std::ptr::null(),
        cell: std::ptr::null(),
        n_kv: 0,
        input: std::ptr::null(),
        input_row_bytes: 0,
        input_type: 0,
        p0: 0,
        p1: -1,
        capture: 0,
    };
    let bad_ver_step = ReceiptReplayStep { abi_version: 0, ..valid_step };
    let bad_size_step = ReceiptReplayStep { struct_size: 8, ..valid_step };

    let valid_anchor = ReceiptAnchor {
        abi_version: RECEIPT_STRUCT_ABI_VERSION,
        struct_size: std::mem::size_of::<ReceiptAnchor>() as u32,
        step: 0,
        seq: 0,
        pos: 0,
        layer: 0,
        kind: 0,
        index: 0,
        len: 0,
        values: std::ptr::null(),
    };
    let bad_ver_anchor = ReceiptAnchor { abi_version: 99, ..valid_anchor };
    let bad_size_anchor = ReceiptAnchor { struct_size: 8, ..valid_anchor };

    let valid_val = ReceiptGlueValue {
        abi_version: RECEIPT_STRUCT_ABI_VERSION,
        struct_size: std::mem::size_of::<ReceiptGlueValue>() as u32,
        kind: RECEIPT_TENSOR_MATMUL_OUTPUT,
        index: 0,
        ggml_type: 0,
        len: 0,
        values: std::ptr::null(),
    };
    let bad_ver_val = ReceiptGlueValue { abi_version: 0, ..valid_val };
    let bad_size_val = ReceiptGlueValue { struct_size: 4, ..valid_val };

    let valid_req = ReceiptGlueRequest {
        abi_version: RECEIPT_STRUCT_ABI_VERSION,
        struct_size: std::mem::size_of::<ReceiptGlueRequest>() as u32,
        layer: 0,
        n_cols: 0,
        pos: std::ptr::null(),
        residual: std::ptr::null(),
        residual_len: 0,
        n_values: 0,
        values: std::ptr::null(),
    };
    let bad_ver_req = ReceiptGlueRequest { abi_version: 0, ..valid_req };
    let bad_size_req = ReceiptGlueRequest { struct_size: 4, ..valid_req };
    let bad_val_ver_req = ReceiptGlueRequest { n_values: 1, values: &bad_ver_val, ..valid_req };
    let bad_val_size_req = ReceiptGlueRequest { n_values: 1, values: &bad_size_val, ..valid_req };

    for err in [
        unsafe {
            replay(std::ptr::null_mut(), &scratch, Some(bad_ver_stage_input), 0, &[], &[], None, std::ptr::null_mut())
        }
        .unwrap_err(),
        unsafe {
            replay_committed(
                std::ptr::null_mut(),
                &scratch,
                Some(bad_size_stage_input),
                0,
                &[],
                &[],
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe {
            replay(
                std::ptr::null_mut(),
                &scratch,
                Some(valid_stage_input),
                0,
                &[],
                &[bad_ver_step],
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe {
            replay_committed(std::ptr::null_mut(), &scratch, None, 0, &[], &[bad_size_step], None, std::ptr::null_mut())
        }
        .unwrap_err(),
        unsafe {
            replay_anchored(
                std::ptr::null_mut(),
                &scratch,
                None,
                0,
                &[],
                &[valid_step],
                &[bad_ver_anchor],
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe {
            replay_anchored(
                std::ptr::null_mut(),
                &scratch,
                None,
                0,
                &[],
                &[valid_step],
                &[bad_size_anchor],
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe {
            eval_glue(std::ptr::null_mut(), &scratch, Some(bad_ver_stage_input), &valid_req, None, std::ptr::null_mut())
        }
        .unwrap_err(),
        unsafe {
            eval_region(
                std::ptr::null_mut(),
                &scratch,
                Some(bad_size_stage_input),
                &valid_req,
                None,
                std::ptr::null_mut(),
            )
        }
        .unwrap_err(),
        unsafe { eval_glue(std::ptr::null_mut(), &scratch, None, &bad_ver_req, None, std::ptr::null_mut()) }
            .unwrap_err(),
        unsafe { eval_region(std::ptr::null_mut(), &scratch, None, &bad_size_req, None, std::ptr::null_mut()) }
            .unwrap_err(),
        unsafe { eval_glue(std::ptr::null_mut(), &scratch, None, &bad_val_ver_req, None, std::ptr::null_mut()) }
            .unwrap_err(),
        unsafe { eval_region(std::ptr::null_mut(), &scratch, None, &bad_val_size_req, None, std::ptr::null_mut()) }
            .unwrap_err(),
    ] {
        assert_eq!(err.kind, ReceiptErrorKind::InvalidArgument);
        assert!(err.message.contains("ABI"), "unexpected error: {}", err.message);
    }
}

#[test]
fn runtime_events_install_emit_all_five_families_and_clear() {
    use std::ffi::c_void;
    use std::sync::Mutex;

    if !runtime_events_supported() {
        eprintln!("runtime events unsupported in this loader mode; skipping");
        return;
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedEvent {
        user_data_addr: usize,
        category: u32,
        kind: u32,
        model_id: u64,
        stage_id: u64,
        session_id: u64,
        sequence: u64,
        timestamp_mono_ns: u64,
        failure_code: u32,
        status: i32,
        detail: String,
        summaries: [u64; 4],
    }

    struct Capture {
        records: Mutex<Vec<RecordedEvent>>,
    }

    unsafe extern "C" fn capture_cb(user_data: *mut c_void, event: *const RuntimeEventV1) {
        if user_data.is_null() || event.is_null() {
            return;
        }
        // SAFETY: `user_data` points to `capture` for the duration of registration and
        // `event` points to the synchronous `RuntimeEventV1` struct on the emitter stack.
        let capture = unsafe { &*(user_data as *const Capture) };
        let ev = unsafe { &*event };
        let detail = if ev.detail_ptr.is_null() || ev.detail_len == 0 {
            String::new()
        } else {
            let bytes = unsafe { std::slice::from_raw_parts(ev.detail_ptr.cast::<u8>(), ev.detail_len as usize) };
            String::from_utf8_lossy(bytes).into_owned()
        };
        capture.records.lock().unwrap().push(RecordedEvent {
            user_data_addr: user_data as usize,
            category: ev.category,
            kind: ev.kind,
            model_id: ev.model_id,
            stage_id: ev.stage_id,
            session_id: ev.session_id,
            sequence: ev.sequence,
            timestamp_mono_ns: ev.timestamp_mono_ns,
            failure_code: ev.failure_code,
            status: ev.status,
            detail,
            summaries: [ev.numeric_summary_0, ev.numeric_summary_1, ev.numeric_summary_2, ev.numeric_summary_3],
        });
    }

    let capture = Capture { records: Mutex::new(Vec::new()) };
    let expected_user_data = std::ptr::from_ref(&capture).cast_mut().cast::<c_void>();
    let expected_addr = expected_user_data as usize;

    // SAFETY: `capture_cb` reads `capture` synchronously before `clear_runtime_event_callback` returns.
    unsafe { set_runtime_event_callback(Some(capture_cb), expected_user_data) };

    let cases = [
        (
            RUNTIME_EVENT_CATEGORY_MODEL_OPEN,
            RUNTIME_EVENT_KIND_MODEL_LOAD_PHASE_CHANGED,
            "model-load-v2",
            RUNTIME_EVENT_FAILURE_NONE,
            [11, 12, 13, 14],
        ),
        (
            RUNTIME_EVENT_CATEGORY_KV,
            RUNTIME_EVENT_KIND_KV_INITIALIZED,
            "kv-init",
            RUNTIME_EVENT_FAILURE_NONE,
            [21, 22, 23, 24],
        ),
        (
            RUNTIME_EVENT_CATEGORY_DEVICE,
            RUNTIME_EVENT_KIND_DEVICE_READY,
            "device-ready",
            RUNTIME_EVENT_FAILURE_NONE,
            [31, 32, 33, 34],
        ),
        (
            RUNTIME_EVENT_CATEGORY_DIAGNOSTIC,
            RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_RAISED,
            "diag-warn",
            RUNTIME_EVENT_FAILURE_IO_ERROR,
            [41, 42, 43, 44],
        ),
        (
            RUNTIME_EVENT_CATEGORY_UNLOAD,
            RUNTIME_EVENT_KIND_UNLOAD_COMPLETED,
            "unload-done",
            RUNTIME_EVENT_FAILURE_NONE,
            [51, 52, 53, 54],
        ),
    ];

    for (idx, (category, kind, detail, failure_code, summaries)) in cases.iter().enumerate() {
        emit_runtime_event(&RuntimeEventInput {
            category: *category,
            kind: *kind,
            emitter: RUNTIME_EVENT_EMITTER_OPEN_THREAD,
            model_id: 100 + idx as u64,
            stage_id: 200 + idx as u64,
            session_id: 300 + idx as u64,
            progress_current: idx as u64 + 1,
            progress_total: cases.len() as u64,
            progress_unit: RUNTIME_EVENT_PROGRESS_UNIT_STEPS,
            failure_code: *failure_code,
            status: -(idx as i32),
            detail,
            numeric_summary_0: summaries[0],
            numeric_summary_1: summaries[1],
            numeric_summary_2: summaries[2],
            numeric_summary_3: summaries[3],
            ..Default::default()
        });
    }

    clear_runtime_event_callback();

    // Events emitted after clearing must not reach the old callback.
    emit_runtime_event(&RuntimeEventInput {
        category: RUNTIME_EVENT_CATEGORY_UNLOAD,
        kind: RUNTIME_EVENT_KIND_UNLOAD_COMPLETED,
        detail: "after-clear",
        ..Default::default()
    });

    let records = capture.records.lock().unwrap();
    assert_eq!(records.len(), cases.len());
    for (idx, ((category, kind, detail, failure_code, summaries), rec)) in cases.iter().zip(records.iter()).enumerate()
    {
        assert_eq!(rec.user_data_addr, expected_addr);
        assert_eq!(rec.category, *category);
        assert_eq!(rec.kind, *kind);
        assert_eq!(rec.model_id, 100 + idx as u64);
        assert_eq!(rec.stage_id, 200 + idx as u64);
        assert_eq!(rec.session_id, 300 + idx as u64);
        assert!(rec.sequence > 0);
        assert!(rec.timestamp_mono_ns > 0);
        assert_eq!(rec.failure_code, *failure_code);
        assert_eq!(rec.status, -(idx as i32));
        assert_eq!(rec.detail, *detail);
        assert_eq!(rec.summaries, *summaries);
    }
    let _ = RUNTIME_EVENT_V1_ABI_VERSION;
}

#[test]
fn stage_contract_validation_enforces_profiles_and_core_only_safety() {
    let contract = skippy::StageExecutionContract {
        version: skippy::STAGE_EXECUTION_CONTRACT_VERSION,
        range: StageLayerRange { start: 2, end: 6 },
        decoder: &["blk.2.attn_q.weight", "blk.3.attn_q.weight"],
        decoder_embeddings: Some(&["token_embd.weight"]),
        auxiliary: &[skippy::StageContractAuxiliarySpec { offset: 0, parameters: &["mtp.head.weight"] }],
        borrowed: Some(&["output_norm.weight"]),
    };

    skippy::validate_stage_contract(&skippy::StageDependencyCheckInputs {
        stage_range: StageLayerRange { start: 2, end: 6 },
        contract: Some(&contract),
        profile: skippy::ExecutionProfileSelection {
            kind: skippy::ExecutionProfileKind::Auxiliary,
            auxiliary_offset: 0,
        },
        resident_tensor_names: &[
            "blk.2.attn_q.weight",
            "blk.3.attn_q.weight",
            "mtp.head.weight",
            "output_norm.weight",
            "token_embd.weight",
        ],
        realized_parameters: &["mtp.head.weight"],
    })
    .expect("pure stage contract validation must succeed in both native and core-only builds");

    let missing_aux = skippy::validate_stage_contract(&skippy::StageDependencyCheckInputs {
        stage_range: StageLayerRange { start: 2, end: 6 },
        contract: Some(&contract),
        profile: skippy::ExecutionProfileSelection {
            kind: skippy::ExecutionProfileKind::Auxiliary,
            auxiliary_offset: 1,
        },
        resident_tensor_names: &[
            "blk.2.attn_q.weight",
            "blk.3.attn_q.weight",
            "mtp.head.weight",
            "output_norm.weight",
            "token_embd.weight",
        ],
        realized_parameters: &[],
    })
    .unwrap_err();
    assert_eq!(missing_aux.kind, skippy::ExecutionErrorKind::ContractValidationFailed);
    assert_eq!(missing_aux.plan_error, Some(skippy::StageExecutionError::MissingAuxiliaryProfile));

    let missing_realized = skippy::validate_stage_contract(&skippy::StageDependencyCheckInputs {
        stage_range: StageLayerRange { start: 2, end: 6 },
        contract: Some(&contract),
        profile: skippy::ExecutionProfileSelection {
            kind: skippy::ExecutionProfileKind::DecoderEmbeddings,
            auxiliary_offset: 0,
        },
        resident_tensor_names: &[
            "blk.2.attn_q.weight",
            "blk.3.attn_q.weight",
            "mtp.head.weight",
            "output_norm.weight",
            "token_embd.weight",
        ],
        realized_parameters: &["blk.2.attn_q.weight", "blk.3.attn_q.weight"],
    })
    .unwrap_err();
    assert_eq!(missing_realized.kind, skippy::ExecutionErrorKind::ContractValidationFailed);
    assert_eq!(missing_realized.plan_error, Some(skippy::StageExecutionError::RealizedDependencyMismatch));
}

#[test]
fn native_batch_scratch_lifecycle_reuse_and_send() {
    let mut scratch = match skippy::NativeBatchScratch::new() {
        Ok(s) => s,
        Err(err) => {
            assert_eq!(err.kind, skippy::ExecutionErrorKind::Unsupported);
            return;
        }
    };

    assert_eq!(scratch.token_count(), 0);
    assert!(scratch.tokens().is_empty());
    assert!(scratch.positions().is_empty());
    assert!(scratch.logits_flags().is_empty());

    let empty_err = scratch
        .prepare_single(
            &skippy::SingleBatchSpec {
                pos_per_embd: 1,
                sequence_id: 0,
                session_n_past: 0,
                request_logits: true,
                logits_all: false,
            },
            &[],
            &[],
        )
        .unwrap_err();
    assert_eq!(empty_err.kind, skippy::ExecutionErrorKind::InvalidArgument);
    assert_eq!(empty_err.plan_error, None);

    let sideband_err = scratch
        .prepare_single(
            &skippy::SingleBatchSpec {
                pos_per_embd: 1,
                sequence_id: 0,
                session_n_past: 0,
                request_logits: false,
                logits_all: false,
            },
            &[Token(1), Token(2), Token(3)],
            &[0, 1],
        )
        .unwrap_err();
    assert_eq!(sideband_err.kind, skippy::ExecutionErrorKind::PlanRejected);
    assert_eq!(sideband_err.plan_error, Some(skippy::StageExecutionError::InvalidPositionSideband));

    scratch
        .prepare_single(
            &skippy::SingleBatchSpec {
                pos_per_embd: 1,
                sequence_id: 7,
                session_n_past: 10,
                request_logits: true,
                logits_all: false,
            },
            &[Token(11), Token(12), Token(13)],
            &[],
        )
        .expect("valid single batch prepare should succeed");
    assert_eq!(scratch.token_count(), 3);
    assert_eq!(scratch.tokens(), &[Token(11), Token(12), Token(13)]);
    assert_eq!(scratch.positions(), &[10, 11, 12]);
    assert_eq!(scratch.logits_flags(), &[0, 0, 1]);

    // Reusing the same handle on a smaller batch clears trailing state without stale values.
    let scratch = std::thread::spawn(move || {
        scratch
            .prepare_single(
                &skippy::SingleBatchSpec {
                    pos_per_embd: 1,
                    sequence_id: 7,
                    session_n_past: 0,
                    request_logits: true,
                    logits_all: true,
                },
                &[Token(21), Token(22)],
                &[4, 8],
            )
            .expect("reused scratch should prepare new batch");
        assert_eq!(scratch.token_count(), 2);
        assert_eq!(scratch.tokens(), &[Token(21), Token(22)]);
        assert_eq!(scratch.positions(), &[4, 8]);
        assert_eq!(scratch.logits_flags(), &[1, 1]);
        scratch
    })
    .join()
    .expect("NativeBatchScratch should move across threads cleanly");
    assert_eq!(scratch.token_count(), 2);
}

#[test]
fn chat_sampler_and_stage_execution_reject_null_and_invalid_inputs() {
    let sampler_err =
        match unsafe { skippy::ChatSampler::create(std::ptr::null(), &skippy::ChatSamplerConfig::default()) } {
            Ok(_) => panic!("null model pointer must fail ChatSampler::create"),
            Err(err) => err,
        };
    assert!(matches!(
        sampler_err.kind,
        skippy::ChatSamplerErrorKind::InvalidArgument | skippy::ChatSamplerErrorKind::Unsupported
    ));
    assert!(!sampler_err.to_string().is_empty());

    let caps_err = unsafe { skippy::inspect_stage_capabilities(std::ptr::null(), std::ptr::null()) }.unwrap_err();
    assert!(matches!(
        caps_err.kind,
        skippy::ExecutionErrorKind::InvalidArgument | skippy::ExecutionErrorKind::Unsupported
    ));

    let env_err = unsafe {
        skippy::build_batch_stage_environment(
            std::ptr::null(),
            std::ptr::null(),
            &skippy::StageEnvironmentSpec::default(),
        )
    }
    .unwrap_err();
    assert!(matches!(
        env_err.kind,
        skippy::ExecutionErrorKind::InvalidArgument | skippy::ExecutionErrorKind::Unsupported
    ));

    let mut export_buf = [0_u8; 64];
    let export_err = unsafe {
        skippy::copy_batched_export_tensor(
            std::ptr::null(),
            &skippy::BatchedExportSliceTarget {
                destination_part: skippy::ActivationPartDescriptor {
                    identity: [1_u8; skippy::ACTIVATION_IDENTITY_BYTES],
                    block_spec: skippy::ActivationBlockSpec { ggml_type_id: 0, block_size: 1, type_bytes: 4 },
                    rank: 2,
                    token_axis: 1,
                    optional: false,
                    dimensions: [4, 2, 1, 1],
                    byte_strides: [4, 16, 32, 32],
                    payload_offset: 0,
                    payload_bytes: 32,
                },
                batch_total_tokens: 4,
                request_token_offset: 0,
                request_token_count: 2,
            },
            &mut export_buf,
        )
    }
    .unwrap_err();
    assert!(matches!(
        export_err.kind,
        skippy::ExecutionErrorKind::InvalidArgument
            | skippy::ExecutionErrorKind::ExportCopyFailed
            | skippy::ExecutionErrorKind::Unsupported
    ));

    let Ok(mut scratch) = skippy::NativeBatchScratch::new() else {
        return;
    };

    let mut state = SessionState::new().expect("new SessionState");
    let step_err = unsafe {
        skippy::execute_single_step(
            &skippy::SingleStepExecutionContext {
                model: std::ptr::null(),
                ctx: std::ptr::null_mut(),
                sequence_id: 0,
                role: skippy::StageExecutionRole {
                    stage_range: StageLayerRange { start: 0, end: 1 },
                    is_filtered_stage: false,
                    is_terminal_stage: true,
                    emits_activation_frame: false,
                },
                contract: None,
                profile: skippy::ExecutionProfileSelection::default(),
                resident_tensor_names: &[],
                realized_parameters: &[],
            },
            &mut skippy::SingleStepExecutionRequest {
                kind: skippy::SingleStepKind::Prefill,
                tokens: &[Token(1)],
                positions: &[0],
                request_logits: false,
                want_predicted_token: false,
                requested_mtp_draft_tokens: 0,
                top_logprobs: None,
                record_signal: false,
                activation_input: None,
                activation_output: None,
                sampler: None,
            },
            &mut state,
            &mut scratch,
        )
    }
    .unwrap_err();
    assert_eq!(step_err.kind, skippy::ExecutionErrorKind::InvalidArgument);

    let mut legacy_out = Vec::new();
    let empty_legacy_err = unsafe {
        skippy::execute_legacy_decode_batch_into(
            &skippy::LegacyBatchExecutionTarget {
                model: std::ptr::null(),
                ctx: std::ptr::null_mut(),
                role: skippy::StageExecutionRole::default(),
                expected_context_id: 1,
                expected_stage_model_id: 1,
                sample_threads: skippy::SampleThreadCap::from_raw(0),
            },
            &mut [],
            &mut scratch,
            &mut legacy_out,
        )
    }
    .unwrap_err();
    assert!(matches!(
        empty_legacy_err.kind,
        skippy::ExecutionErrorKind::PlanRejected | skippy::ExecutionErrorKind::InvalidArgument
    ));

    let empty_iter_err = unsafe {
        skippy::execute_batch_iteration(
            &skippy::BatchExecutionTarget {
                model: std::ptr::null(),
                ctx: std::ptr::null_mut(),
                role: skippy::StageExecutionRole::default(),
                context_id: 1,
                stage_model_id: 1,
                kv_unified: true,
                sample_threads: skippy::SampleThreadCap::from_raw(0),
                input_boundary: None,
                output_boundary: None,
            },
            &mut [],
            &mut scratch,
        )
    }
    .unwrap_err();
    assert!(matches!(
        empty_iter_err.kind,
        skippy::ExecutionErrorKind::PlanRejected | skippy::ExecutionErrorKind::InvalidArgument
    ));
}

#[test]
fn verify_checkpoint_pool_retire_exact_capacity_and_ledger() {
    assert_eq!(skippy::VerifyWindowBounds::make(0, 0).unwrap_err(), skippy::VerifyWindowError::EmptyWindow);
    assert_eq!(skippy::VerifyWindowBounds::make(-1, 2).unwrap_err(), skippy::VerifyWindowError::PositionOverflow);

    let invalid_cfg = skippy::VerifyCheckpointPool::with_config(skippy::VerifyCheckpointPoolConfig {
        max_active: 0,
        max_pool_depth: 1,
    })
    .unwrap_err();
    assert_eq!(invalid_cfg, skippy::VerifyWindowError::DepthExceeded);

    let mut pool = skippy::VerifyCheckpointPool::with_config(skippy::VerifyCheckpointPoolConfig {
        max_active: 2,
        max_pool_depth: 1,
    })
    .expect("valid pool config should succeed");
    assert_eq!((pool.active_limit(), pool.pool_depth_limit()), (2, 1));

    let b0 = skippy::VerifyWindowBounds::make(0, 2).unwrap();
    let b1 = skippy::VerifyWindowBounds::make(2, 3).unwrap();
    let b2 = skippy::VerifyWindowBounds::make(5, 2).unwrap();

    // Acquire, populate, record, retire exact, and confirm buffer capacity reuse via pool.
    let mut cp0 = pool.acquire().unwrap();
    let initial_state = vec![0xAAu8; 256];
    cp0.record_inputs(&skippy::VerifyCheckpointInputSpec {
        bounds: b0,
        has_activation_input: true,
        tokens: &[Token(10), Token(11)],
        desc_bytes: b"desc0",
        payload: b"pay0",
    })
    .unwrap();
    cp0.assign_state(&initial_state).unwrap();
    let cap_before = cp0.state_capacity();
    assert!(cap_before >= 256);
    pool.record(cp0).unwrap();

    pool.record_parts(&skippy::VerifyCheckpointRecordSpec {
        bounds: b1,
        tokens: &[Token(20), Token(21), Token(22)],
        state: &[1, 2, 3, 4],
        state_offset: 1,
        has_activation_input: false,
        desc_bytes: &[],
        payload: &[],
    })
    .unwrap();
    assert_eq!(pool.active_count(), 2);

    // Borrowed slot view inspects active state and token replay suffix with zero copies.
    let slot = pool.find_restore(3).unwrap().expect("target 3 covered by b1");
    assert_eq!(slot.bounds(), Some(b1));
    assert_eq!(slot.state(), &[1, 2, 3, 4]);
    assert_eq!(slot.state_offset(), 1);
    assert_eq!(slot.token_ids(), &[Token(20), Token(21), Token(22)]);
    assert_eq!(slot.replay_tokens(3).unwrap(), &[]);
    assert_eq!(slot.replay_tokens(4).unwrap(), &[Token(21)]);
    assert_eq!(slot.replay_tokens(2).unwrap_err(), skippy::VerifyWindowError::RollbackPastStart);
    assert_eq!(pool.active_slots().count(), 2);

    // Pool capacity bound is strictly enforced cleanly using an acquired checkpoint.
    let mut cp_overflow = pool.acquire().unwrap();
    cp_overflow
        .record_inputs(&skippy::VerifyCheckpointInputSpec {
            bounds: b2,
            has_activation_input: false,
            tokens: &[Token(30), Token(31)],
            desc_bytes: &[],
            payload: &[],
        })
        .unwrap();
    cp_overflow.assign_state(&[9]).unwrap();
    assert_eq!(pool.record(cp_overflow).unwrap_err(), skippy::VerifyWindowError::DepthExceeded);
    assert_eq!(pool.pooled_count(), 1);
    let _drop_pooled = pool.acquire().unwrap();
    assert_eq!(pool.pooled_count(), 0);

    // Retire requires exact window bounds match; retiring b0 moves its 256-byte buffer to the pool.
    let bad_bounds = skippy::VerifyWindowBounds::make(2, 2).unwrap();
    assert_eq!(pool.retire_exact(bad_bounds).unwrap_err(), skippy::VerifyWindowError::CheckpointNotFound);
    pool.retire_exact(b0).unwrap();
    assert_eq!(pool.active_count(), 1);
    assert_eq!(pool.pooled_count(), 1);

    // Acquiring reuses the retired checkpoint's preallocated capacity.
    let reused = pool.acquire().unwrap();
    assert_eq!(reused.state_capacity(), cap_before);
    pool.recycle(reused).unwrap();
    pool.clear();
    assert_eq!(pool.active_count(), 0);
    assert_eq!(pool.pooled_count(), 1);

    // VerifyWindowLedger tracks in-place windows, settle transitions, and trim guards.
    let mut ledger = skippy::VerifyWindowLedger::new().unwrap();
    let eligible =
        skippy::VerifyRollbackEligibility { is_hybrid_iswa: false, arch_supports_rollback: true, n_rs_seq: 4 };
    let plan0 = ledger.begin_window(0, b0, eligible).unwrap();
    assert_eq!(plan0.mode, skippy::VerifyWindowMode::InPlace);
    assert_eq!(plan0.settle_inplace_window, None);
    ledger
        .record_inplace(&skippy::VerifyCheckpointInputSpec {
            bounds: b0,
            has_activation_input: false,
            tokens: &[Token(1), Token(2)],
            desc_bytes: &[],
            payload: &[],
        })
        .unwrap();
    assert!(ledger.has_inplace_window());
    assert_eq!(ledger.can_trim_to(b0.token_end, 0).unwrap_err(), skippy::VerifyWindowError::TrimPastInPlaceAnchor);
    assert!(!ledger.should_settle_inplace(b0.token_start + 1).unwrap());
    assert!(ledger.should_settle_inplace(b0.token_end).unwrap());
    let plan1 = ledger.begin_window(b0.token_end, b1, eligible).unwrap();
    assert_eq!(plan1.settle_inplace_window, Some(b0));
    ledger.settle_inplace_with_state(&[7, 8]).unwrap();
    assert!(!ledger.has_inplace_window());
    assert_eq!(ledger.active_checkpoint_count(), 1);
    ledger.retire_exact(b0, eligible).unwrap();
    assert_eq!(ledger.active_checkpoint_count(), 0);
    ledger.clear();
}

#[test]
fn mtp_prefix_state_retention_planning_and_activation_slice() {
    assert_eq!(skippy::MtpPrefixState::new(0, 0).unwrap_err(), skippy::MtpDraftError::HiddenWidthMismatch);
    assert_eq!(skippy::MtpPrefixState::new(4, -1).unwrap_err(), skippy::MtpDraftError::InvalidPosition);

    let mut state = skippy::MtpPrefixState::new(3, 0).unwrap();
    assert_eq!(state.hidden_width(), 3);
    assert_eq!(state.next_pos(), 0);
    assert!(state.prefix_valid());

    // Recent hidden sliding window keeps only the newest MTP_RECENT_HIDDEN_ROW_LIMIT rows.
    let total_rows = skippy::MTP_RECENT_HIDDEN_ROW_LIMIT + 3;
    let first_write = state.begin_remember_recent_hidden(0, total_rows).unwrap();
    assert_eq!(first_write, 3);
    for idx in first_write..total_rows {
        let row = [idx as f32, idx as f32 + 0.5, idx as f32 + 1.0];
        state.append_recent_hidden_row(&row).unwrap();
    }
    assert_eq!(state.recent_hidden_rows(), skippy::MTP_RECENT_HIDDEN_ROW_LIMIT);
    assert_eq!(state.recent_hidden_start(), 3);
    assert_eq!(state.recent_hidden_at(2).unwrap(), None);
    assert_eq!(state.recent_hidden_at(3).unwrap(), Some(&[3.0, 3.5, 4.0][..]));

    let last_pos = i32::try_from(total_rows).unwrap();
    state.set_pending_hidden(&[9.0, 8.0, 7.0]).unwrap();
    assert_eq!(state.pending_hidden(), &[9.0, 8.0, 7.0]);
    state
        .record_pending_draft(skippy::MtpPendingDraft { pos: last_pos, token: Token(42), end_pos: last_pos + 1 })
        .unwrap();
    state.complete_sync(last_pos, true).unwrap();
    assert!(state.prefix_valid());

    // Trimming to a covered single-head prefix retains prefix state cleanly.
    let keep = state.apply_trim(last_pos - 1, true, false).unwrap();
    assert_eq!(keep, skippy::MtpTrimDecision::KeepPrefix);
    assert_eq!(state.next_pos(), last_pos - 1);
    assert!(state.prefix_valid());

    // Trimming when sidecar shares target KV memory forces a full clear.
    let clear_all = state.apply_trim(4, true, true).unwrap();
    assert_eq!(clear_all, skippy::MtpTrimDecision::ClearAll);
    assert!(!state.prefix_valid());
    assert!(!state.has_pending_hidden());

    // Pure sync & propose plans + buffer reuse.
    let caps = skippy::MtpRuntimeCapabilities {
        has_mtp_context: true,
        is_terminal_stage: true,
        depth: 1,
        is_inkling_arch: false,
        ctx_other_matches_target: false,
        target_hidden_width: Some(3),
        mtp_hidden_width: Some(3),
        target_input_width: Some(3),
    };
    let mut plan = skippy::MtpSyncPlan::default();
    plan.decode_rows.reserve(8);
    let cap = plan.decode_rows.capacity();
    skippy::plan_mtp_sync_into(
        &skippy::MtpSyncSpec {
            capabilities: caps,
            token_start: 0,
            token_ids: &[Token(5), Token(6)],
            has_input_embeddings: false,
            token_count: 2,
            prefix_valid: false,
            has_pending_hidden: false,
            next_pos: 0,
            pending_draft: None,
        },
        &mut plan,
    )
    .unwrap();
    assert_eq!(plan.action, skippy::MtpSyncAction::PrimePendingHidden);
    assert_eq!(plan.decode_rows.capacity(), cap);

    let propose = skippy::plan_mtp_propose(&skippy::MtpProposeSpec {
        capabilities: caps,
        prefix_valid: true,
        has_pending_hidden: true,
        pending_hidden_size: 3,
        predicted_token: Token(7),
        max_draft_tokens: 4,
        resume_pos: 5,
    })
    .unwrap();
    assert_eq!(propose.mode, skippy::MtpProposeMode::SingleRowIterative);
    assert_eq!(propose.draft_limit, 4);

    let after_row = skippy::plan_mtp_propose_after_row(&skippy::MtpProposeAfterRowSpec {
        base: skippy::MtpProposeSpec {
            capabilities: caps,
            prefix_valid: true,
            has_pending_hidden: true,
            pending_hidden_size: 3,
            predicted_token: Token(8),
            max_draft_tokens: 4,
            resume_pos: 6,
        },
        token_start: 4,
        anchor_row: 1,
        verified_end: 6,
    })
    .unwrap();
    assert_eq!(after_row.mode, skippy::MtpProposeMode::SingleRowIterative);

    // Zero-copy activation payload slice matching MTP input embedding identity.
    let emb_id = skippy::mtp_input_embedding_identity();
    let payload = [0x11u8; 24];
    let frame = skippy::ActivationFrameDescriptor {
        version: skippy::ACTIVATION_FRAME_VERSION,
        producer_stage_index: 0,
        layer_start: 0,
        layer_end: 1,
        token_count: 2,
        sequence_count: 1,
        frontier_identity: [1u8; 32],
        parts: vec![skippy::ActivationPartDescriptor {
            identity: emb_id,
            block_spec: skippy::ActivationBlockSpec { ggml_type_id: 0, block_size: 1, type_bytes: 4 },
            rank: 2,
            token_axis: 1,
            optional: false,
            dimensions: [3, 2, 1, 1],
            byte_strides: [4, 12, 24, 24],
            payload_offset: 0,
            payload_bytes: 24,
        }],
        payload_bytes: 24,
    };
    let slice = skippy::find_mtp_input_embedding_slice(&frame, &payload, 2).expect("matching MTP slice");
    assert_eq!(slice.as_ptr(), payload.as_ptr());
    assert_eq!(slice.len(), 24);
    assert!(skippy::find_mtp_input_embedding_slice(&frame, &payload, 3).is_none());
}

#[test]
fn native_mtp_and_borrowed_trim_reject_null_and_handle_core_only() {
    let null_trim = unsafe { skippy::borrowed_trim_sequence(std::ptr::null_mut(), 0, 0) }.unwrap_err();
    assert!(matches!(null_trim.kind, skippy::StateErrorKind::InvalidArgument | skippy::StateErrorKind::Unsupported));

    let null_handles = skippy::MtpTargetHandles {
        target_ctx: std::ptr::null_mut(),
        mtp_ctx: std::ptr::null_mut(),
        sequence_id: 0,
        is_terminal_stage: true,
    };
    let caps_err = unsafe { skippy::inspect_mtp_capabilities(null_handles) }.unwrap_err();
    assert!(matches!(caps_err.kind, skippy::MtpErrorKind::InvalidArgument | skippy::MtpErrorKind::Unsupported));

    let emb_cfg_err =
        unsafe { skippy::configure_nextn_embeddings(std::ptr::null_mut(), true, skippy::MtpNextnMaskMode::Unmasked) }
            .unwrap_err();
    assert!(matches!(emb_cfg_err.kind, skippy::MtpErrorKind::InvalidArgument | skippy::MtpErrorKind::Unsupported));

    let xfer_err = unsafe {
        skippy::configure_nextn_device_transfer(skippy::MtpDeviceTransferConfig {
            target_ctx: std::ptr::null_mut(),
            mtp_ctx: std::ptr::null_mut(),
            enabled: true,
        })
    }
    .unwrap_err();
    assert!(matches!(xfer_err.kind, skippy::MtpErrorKind::InvalidArgument | skippy::MtpErrorKind::Unsupported));

    let mut read_buf = [0.0f32; 4];
    let read_err = unsafe {
        skippy::read_nextn_embeddings_rows(
            std::ptr::null_mut(),
            skippy::MtpNextnRowSlice { row0: 0, n_rows: 1 },
            &mut read_buf,
        )
    }
    .unwrap_err();
    assert!(matches!(read_err.kind, skippy::MtpErrorKind::InvalidArgument | skippy::MtpErrorKind::Unsupported));

    let write_err = unsafe {
        skippy::write_nextn_embeddings_rows(
            std::ptr::null_mut(),
            skippy::MtpNextnRowSlice { row0: 0, n_rows: 1 },
            &[1.0f32; 4],
        )
    }
    .unwrap_err();
    assert!(matches!(write_err.kind, skippy::MtpErrorKind::InvalidArgument | skippy::MtpErrorKind::Unsupported));

    let sample_err = unsafe { skippy::greedy_sample_context(std::ptr::null(), std::ptr::null_mut(), 0) }.unwrap_err();
    assert!(matches!(sample_err.kind, skippy::MtpErrorKind::InvalidArgument | skippy::MtpErrorKind::Unsupported));

    let scratch_res = skippy::MtpScratch::new();
    let drafter_res = skippy::MtpDrafter::new(4, 0);
    match (scratch_res, drafter_res) {
        (Err(err), Err(d_err)) => {
            assert_eq!(err.kind, skippy::MtpErrorKind::Unsupported);
            assert_eq!(d_err.kind, skippy::MtpErrorKind::Unsupported);
        }
        (Ok(mut scratch), Ok(mut drafter)) => {
            let mut state = skippy::MtpPrefixState::new(4, 0).unwrap();
            let sync_err = unsafe {
                skippy::sync_mtp_target_inputs(
                    null_handles,
                    &skippy::MtpSyncInput {
                        token_ids: &[Token(1)],
                        input_embeddings: &[],
                        token_count: 1,
                        token_start: 0,
                        target_row_offset: 0,
                    },
                    &mut state,
                    &mut scratch,
                )
            }
            .unwrap_err();
            assert_eq!(sync_err.kind, skippy::MtpErrorKind::InvalidArgument);

            let prop_err = unsafe {
                drafter.propose(
                    null_handles,
                    skippy::MtpProposeRequest { predicted_token: Token(2), max_draft_tokens: 2, session_pos: 1 },
                )
            }
            .unwrap_err();
            assert_eq!(prop_err.kind, skippy::MtpErrorKind::InvalidArgument);

            let after_err = unsafe {
                drafter.propose_after_row(
                    null_handles,
                    skippy::MtpProposeAfterRowRequest {
                        token_start: 0,
                        anchor_row: 0,
                        predicted_token: Token(2),
                        max_draft_tokens: 2,
                        verified_end: 1,
                    },
                )
            }
            .unwrap_err();
            assert_eq!(after_err.kind, skippy::MtpErrorKind::InvalidArgument);
            scratch.clear();
        }
        _ => panic!("MtpScratch and MtpDrafter core-only vs native support must match"),
    }
}
