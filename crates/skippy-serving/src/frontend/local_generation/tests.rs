use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::{thread, time::Duration};

use super::token_generation::capture_trace;
use super::token_generation::ensure_readable_logprobs;
use crate::frontend::SpeculativeDecodeConfig;
use crate::frontend::admission::GenerationTokenBudget;
use crate::frontend::generation::{
    GenerationConcurrencyController, InferenceBackendMode, InferenceCacheHints,
    InferenceGenerationIds, LoadedModel, LocalGeneration, StageOpenAiBackend, TokenControl,
};
use crate::frontend::iteration_scheduler::IterationScheduler;
use crate::frontend::local_generation::{
    include_undelivered_samples, linear_proposal_allowed, native_mtp_dispatch_counts_for_test,
    post_decode_checkpoint_tokens,
};
use crate::frontend::{
    EmbeddedOpenAiRequestDefaults, GenerationAbort, GenerationCommit, GenerationReceipt,
    GenerationReceiptConfig, GenerationReceiptSink, GenerationStart, GenerationTermination,
};
use crate::kv_integration::KvStageIntegration;
use crate::runtime_state::{RuntimeState, load_runtime};
use crate::telemetry::{Telemetry, TelemetryLevel};
use anyhow::{Result, bail};
use skippy_inference_api::{InferenceBackend, generation::GenerationRequest};
use skippy_protocol::{LoadMode, StageConfig, StageKvCacheConfig, StageKvCacheMode};
use skippy_runtime::SamplingConfig;

#[path = "tests/durable_prefix.rs"]
mod durable_prefix;
#[path = "tests/recurrent_fixture.rs"]
mod recurrent_fixture;
use recurrent_fixture::recurrent_test_backend;
#[path = "tests/cold_offload_concurrency.rs"]
mod cold_offload_concurrency;
#[path = "tests/cooperative_prefill.rs"]
mod cooperative_prefill;

// The real-model tests below are deliberately ignored by default. The
// fixture contract is explicit: run them with both model-path variables set;
// optionally set SKIPPY_RECURRENT_CACHE_TEST_MODEL_ID to override the model id
// and SKIPPY_RECURRENT_CACHE_TEST_GPU_LAYERS=99 to validate the GPU backend.
// For example:
//
// SKIPPY_RECURRENT_CACHE_TEST_MODEL=/path/model.gguf \
// SKIPPY_RECURRENT_CACHE_TEST_MODEL_LAYERS=40 \
// just with-lld cargo test -p skippy-serving recurrent_ --lib -- --ignored --nocapture

#[derive(Default)]
struct RecordingReceiptSink {
    receipts: Mutex<Vec<GenerationReceipt>>,
    commits: Mutex<Vec<GenerationCommit>>,
    fail: AtomicBool,
}

impl GenerationReceiptSink for RecordingReceiptSink {
    fn begin(&self, _start: &GenerationStart) -> Result<()> {
        Ok(())
    }

    fn committed(&self, commit: &GenerationCommit) -> Result<()> {
        self.commits.lock().unwrap().push(commit.clone());
        Ok(())
    }

    fn abort(&self, _abort: &GenerationAbort) -> Result<()> {
        Ok(())
    }

    fn record(&self, receipt: &GenerationReceipt) -> Result<()> {
        self.receipts.lock().unwrap().push(receipt.clone());
        if self.fail.load(Ordering::Relaxed) {
            bail!("synthetic generation receipt sink failure");
        }
        Ok(())
    }
}

/// Compare RETAINED record identities (stored by the recorder, then verified
/// against the radix after the drain) against the second request's restore
/// lookup candidates, and name the FIRST divergence: not retained, missing
/// candidate namespace, token-prefix divergence, or a matched candidate the
/// radix did not find. Evidence only — the hit/parity assertions stay the
/// pass/fail proof.
fn first_identity_divergence(
    stored: &[capture_trace::IdentityDiag],
    candidates: &[capture_trace::IdentityDiag],
) -> String {
    if stored.is_empty() {
        return "no record identity was enqueued by the first request".to_string();
    }
    if candidates.is_empty() {
        return "the cached request attempted no exact-state lookup candidates".to_string();
    }
    stored
        .iter()
        .find_map(|record| classify_stored_identity(record, candidates))
        .unwrap_or_else(|| {
            format!(
                "no divergence: all {} retained identities matched a lookup candidate and were found",
                stored.len()
            )
        })
}

/// Classify one stored identity against the lookup candidates: `None` when it
/// was retained, matched a candidate exactly, and the radix found it;
/// otherwise `Some` with the first divergence.
fn classify_stored_identity(
    record: &capture_trace::IdentityDiag,
    candidates: &[capture_trace::IdentityDiag],
) -> Option<String> {
    if record.retained != Some(true) {
        return Some(format!(
            "stored identity was NOT retained after the drain (namespace {}, {} tokens)",
            record.namespace,
            record.tokens.len()
        ));
    }
    let matching: Vec<&capture_trace::IdentityDiag> = candidates
        .iter()
        .filter(|candidate| candidate.namespace == record.namespace)
        .collect();
    if matching.is_empty() {
        let seen: Vec<&str> = candidates
            .iter()
            .map(|candidate| candidate.namespace.as_str())
            .collect();
        return Some(format!(
            "stored namespace {} was never among the lookup candidates (candidate namespaces: {seen:?})",
            record.namespace
        ));
    }
    let exact = matching
        .iter()
        .copied()
        .find(|candidate| candidate.tokens == record.tokens);
    let Some(candidate) = exact else {
        let candidate = matching[0];
        let diverged_at = record
            .tokens
            .iter()
            .zip(candidate.tokens.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(record.tokens.len().min(candidate.tokens.len()));
        return Some(format!(
            "token divergence at index {diverged_at} (namespace {}, stored_len={} candidate_len={} stored[..diverged_at]={:?})",
            record.namespace,
            record.tokens.len(),
            candidate.tokens.len(),
            &record.tokens[..diverged_at.min(record.tokens.len())]
        ));
    };
    if candidate.found != Some(true) {
        return Some(format!(
            "stored identity matched candidate tokens exactly but the radix did not find it (namespace {}, stored_token_count={:?})",
            record.namespace, candidate.stored_token_count
        ));
    }
    None
}

fn wait_for_receipts(sink: &RecordingReceiptSink, expected: usize) {
    for _ in 0..100 {
        if sink.receipts.lock().unwrap().len() >= expected {
            return;
        }
        thread::sleep(Duration::from_millis(1));
    }
    panic!("timed out waiting for {expected} generation receipts");
}

/// A one-lane backend over a modelless runtime and a real scheduler worker.
fn modelless_backend(config: StageConfig) -> StageOpenAiBackend {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let iteration_scheduler =
        IterationScheduler::new(runtime.clone(), &config, 1, true, None, telemetry.clone())
            .unwrap();
    let runtime_lane_admission = runtime.lock().unwrap().lane_admission();
    let model = LoadedModel::from_runtime(&runtime);
    let model_id = config.model_id.clone();
    StageOpenAiBackend {
        runtime,
        model,
        runtime_lane_admission,
        workload: Default::default(),
        config,
        telemetry,
        model_id,
        default_max_tokens: 1,
        request_defaults: EmbeddedOpenAiRequestDefaults::default().into(),
        thinking: None,
        ctx_size: 4096,
        mode: InferenceBackendMode::LocalRuntime,
        draft: None,
        speculative_window: 0,
        adaptive_speculative_window: false,
        ngram_max: 0,
        speculative: SpeculativeDecodeConfig::default(),
        speculation_governor: None,
        runahead_governor: None,
        generation_limit: Arc::new(GenerationConcurrencyController::fixed(1)),
        generation_queue_depth: Arc::new(AtomicUsize::new(0)),
        generation_queue_limit: 1,
        generation_admission_timeout: std::time::Duration::from_secs(10),
        generation_service_estimator: Arc::new(crate::frontend::GenerationServiceEstimator::new(1)),
        generation_session_locks: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
        generation_token_budget: Arc::new(GenerationTokenBudget::new(4096)),
        hook_policy: None,
        generation_receipt: None,
        generation_lifecycle: None,
        linear_proposal_ingress: None,
        kv: None,
        iteration_scheduler,
        speculative_block_policy: Arc::new(Mutex::new(
            skippy_scheduler::SpeculativeBlockPolicy::new(),
        )),
        decision_calibration: None,
    }
}

#[test]
fn local_generation_signal_window_uses_configured_value() {
    let backend = modelless_backend(StageConfig {
        run_id: "signal-window-test".to_string(),
        topology_id: "signal-window-test".to_string(),
        model_id: "signal-window-test".to_string(),
        generation_signal_window: Some(37),
        ..StageConfig::default()
    });

    assert_eq!(backend.generation_signal_window_tokens(), 37);
}

#[test]
fn a_session_is_given_back_when_its_request_ends_behind_a_full_command_queue() {
    let backend = modelless_backend(StageConfig {
        run_id: "full-queue-cleanup".to_string(),
        topology_id: "full-queue-cleanup".to_string(),
        model_id: "full-queue-cleanup".to_string(),
        ..StageConfig::default()
    });
    backend
        .runtime
        .lock()
        .unwrap()
        .track_session_tokens_for_test("ended", 16);
    let ids = InferenceGenerationIds::new_with_trust(
        InferenceCacheHints::default(),
        Some("ended"),
        true,
        None,
    );
    // Hold the worker inside one runtime operation and fill the command queue
    // behind it, as prompts that finish prefill together do.
    let (started_tx, started) = std::sync::mpsc::channel();
    let (release_tx, release) = std::sync::mpsc::channel::<()>();
    backend
        .iteration_scheduler
        .execute_runtime_detached("hold-worker", move |_| {
            started_tx.send(()).unwrap();
            let _ = release.recv();
        })
        .unwrap();
    started.recv().unwrap();
    while backend
        .iteration_scheduler
        .execute_runtime_detached("fill-queue", |_| {})
        .is_ok()
    {}

    let cleanup = {
        let backend = backend.clone();
        thread::spawn(move || backend.cleanup_local_generation_session("ended", &ids))
    };
    thread::sleep(Duration::from_millis(50));
    assert!(!cleanup.is_finished(), "cleanup gave up on a full queue");
    release_tx.send(()).unwrap();
    cleanup.join().unwrap();
    assert_eq!(
        backend
            .runtime
            .lock()
            .unwrap()
            .session_stats()
            .tracked_token_counts,
        0
    );
}

#[test]
fn the_scheduler_worker_is_refused_rather_than_waiting_on_its_own_full_queue() {
    let backend = modelless_backend(StageConfig {
        run_id: "worker-full-queue".to_string(),
        topology_id: "worker-full-queue".to_string(),
        model_id: "worker-full-queue".to_string(),
        ..StageConfig::default()
    });
    let scheduler = backend.iteration_scheduler.clone();
    let (started_tx, started) = std::sync::mpsc::channel();
    let (release_tx, release) = std::sync::mpsc::channel::<()>();
    let (outcome_tx, outcome) = std::sync::mpsc::channel();
    // Only the worker takes commands off the queue, so work it queues behind a
    // full queue could never get room.
    backend
        .iteration_scheduler
        .execute_runtime_detached("worker-queues-work", move |_| {
            started_tx.send(()).unwrap();
            let _ = release.recv();
            let queued = scheduler
                .execute_runtime("queued-from-the-worker", |_| Ok(()))
                .map(|_| ())
                .map_err(|error| error.to_string());
            outcome_tx.send(queued).unwrap();
        })
        .unwrap();
    started.recv().unwrap();
    while backend
        .iteration_scheduler
        .execute_runtime_detached("fill-queue", |_| {})
        .is_ok()
    {}
    release_tx.send(()).unwrap();
    let Ok(queued) = outcome.recv_timeout(Duration::from_secs(5)) else {
        // The worker is stuck waiting on itself; dropping the backend would
        // wait for it too.
        std::mem::forget(backend);
        panic!("the worker waited for room only it can make");
    };
    let error = queued.unwrap_err();
    assert!(error.contains("generation queue is full"), "{error}");
}

#[test]
fn local_native_mtp_decode_uses_non_frame_runtime_api() {
    let (sampled_calls, frame_calls) = native_mtp_dispatch_counts_for_test();
    assert_eq!(sampled_calls, 1);
    assert_eq!(frame_calls, 0);
}

#[test]
fn post_decode_checkpoint_names_only_tokens_consumed_by_runtime() {
    let prompt = [10, 11, 12];

    // One decode consumes the final prompt token and returns token 20. The
    // recurrent state is therefore exactly at the full-prompt boundary; token
    // 20 has been emitted but has not yet been fed back into the model.
    assert_eq!(
        post_decode_checkpoint_tokens(&prompt, &[20]),
        Some(vec![10, 11, 12])
    );

    // Later decodes consume every generated token except the newest one.
    assert_eq!(
        post_decode_checkpoint_tokens(&prompt, &[20, 21, 22]),
        Some(vec![10, 11, 12, 20, 21])
    );
    assert_eq!(post_decode_checkpoint_tokens(&prompt, &[]), None);
}

#[test]
fn resumed_checkpoint_keeps_the_stop_token_and_omits_the_queued_sample() {
    let prompt = [10, 11, 12];
    // A resumed decode delivered 20, then the stop token 21. Before the
    // worker read the Stop, it fed 21 to the session and sampled 22, which
    // was never delivered.
    let mut decoded_tokens = 2;
    let mut generated = vec![20, 21];

    include_undelivered_samples(&mut decoded_tokens, &mut generated, &[22]);

    // The worker decoded three samples. The session consumed the stop token
    // but not the queued sample, so dropping 22 here would leave the
    // checkpoint one token short of the session and the recorder would skip
    // it.
    assert_eq!(decoded_tokens, 3);
    assert_eq!(
        post_decode_checkpoint_tokens(&prompt, &generated),
        Some(vec![10, 11, 12, 20, 21])
    );
}

#[test]
fn recurrent_cache_gates_initial_linear_proposal_until_checkpoint() {
    // An initial proposal can commit multiple tokens, so its post-proposal
    // boundary cannot name the original full prompt. The first proposal must
    // wait for the serial checkpoint instead.
    assert!(!linear_proposal_allowed(true, false));
    assert!(linear_proposal_allowed(true, true));

    // Non-recurrent paths keep their existing proposal scheduling.
    assert!(linear_proposal_allowed(false, false));
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn recurrent_post_decode_checkpoint_reuses_a_growing_prompt() -> Result<()> {
    let (backend, speculative) = recurrent_test_backend(
        "recurrent-cache-test",
        "recurrent-cache-test",
        128,
        32,
        2,
        128,
    )?;
    let sampling = SamplingConfig::default();
    let first_prompt = [1, 2, 3];
    let first_ids = InferenceGenerationIds::new_with_trust(
        InferenceCacheHints::default(),
        Some("recurrent-cache-test"),
        true,
        None,
    );
    let mut first_output = Vec::new();
    // Deterministic branch counters (telemetry is lossy): reset so the
    // post-request deltas below are exact for THIS request.
    capture_trace::reset();
    let first_stats = backend.generate_local_tokens(
        LocalGeneration {
            prompt_token_ids: &first_prompt,
            recurrent_cache_prefix_token_ids: None,
            shared_system_prefix_tokens: None,
            max_tokens: 2,
            sampling: &sampling,
            chat_sampling_metadata: None,
            speculative: &speculative,
            native_mtp_enabled: false,
            hook_request: None,
            hook_runtime: None,
            cancellation: None,
            ids: &first_ids,
            stop_contract: crate::frontend::linear_proposal::VerifyStopContract::conservative_for(
                &sampling,
            ),
        },
        |token_id| {
            first_output.push(token_id);
            Ok(TokenControl::Continue)
        },
    )?;
    assert_eq!(first_stats.cached_prompt_tokens, 0);
    assert_eq!(first_output.len(), 2);

    // The first request's exact-state checkpoints are captured on detached
    // scheduler tasks and stored by the recorder worker asynchronously. The
    // second request must not race that pipeline: establish the completion
    // boundary (every scheduled capture task reached a terminal outcome),
    // then drain the recorder, or fail naming the stage that did not finish.
    let kv = backend
        .kv
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("recurrent cache test had no KV integration"))?;
    kv.wait_for_exact_state_captures_idle(std::time::Duration::from_secs(30))
        .map_err(anyhow::Error::msg)?;
    kv.wait_for_exact_state_recording(std::time::Duration::from_secs(30))
        .map_err(anyhow::Error::msg)?;
    // Branch-exact evidence (telemetry is lossy): the post-decode capture
    // must have been scheduled, executed, and recorded without a skip; the
    // counters name the exact branch otherwise.
    let trace = capture_trace::render();
    let recorded = capture_trace::POST_DECODE_RECORDED.load(std::sync::atomic::Ordering::Acquire);
    assert!(
        recorded >= 1,
        "post-decode capture did not complete: recorded={recorded}; {trace}"
    );

    // The next prompt extends the exact state captured after the first
    // generated token was consumed. The final token is deliberately new so
    // the second request is a growing prompt rather than an exact replay.
    let second_prompt = [
        first_prompt[0],
        first_prompt[1],
        first_prompt[2],
        first_output[0],
        4,
    ];
    let second_ids = InferenceGenerationIds::new_with_trust(
        InferenceCacheHints::default(),
        Some("recurrent-cache-test"),
        true,
        None,
    );
    let second_stats = backend.generate_local_tokens(
        LocalGeneration {
            prompt_token_ids: &second_prompt,
            recurrent_cache_prefix_token_ids: None,
            shared_system_prefix_tokens: None,
            max_tokens: 1,
            sampling: &sampling,
            chat_sampling_metadata: None,
            speculative: &speculative,
            native_mtp_enabled: false,
            hook_request: None,
            hook_runtime: None,
            cancellation: None,
            ids: &second_ids,
            stop_contract: crate::frontend::linear_proposal::VerifyStopContract::conservative_for(
                &sampling,
            ),
        },
        |_| Ok(TokenControl::Continue),
    )?;
    assert_eq!(second_stats.status, "hit");
    assert_eq!(second_stats.cached_prompt_tokens, 4);
    assert_eq!(second_stats.matched_prefix_tokens, 4);
    Ok(())
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn recurrent_chat_checkpoint_preserves_cached_output_parity() -> Result<()> {
    let (backend, _speculative) = recurrent_test_backend(
        "recurrent-chat-cache-test",
        "recurrent-chat-cache-test",
        512,
        64,
        8,
        512,
    )?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let first_request: GenerationRequest = serde_json::from_value::<
            skippy_inference_api::chat::ChatCompletionRequest,
        >(serde_json::json!({
            "model": "recurrent-chat-cache-test",
            "messages": [
                {"role": "system", "content": "You are a deterministic cache test."},
                {"role": "user", "content": "Reply with a short plain answer: CACHE_SEED"}
            ],
            "max_tokens": 8,
            "temperature": 0,
            "reasoning_effort": "none",
            "prompt_cache_key": "recurrent-chat-cache"
        }))?
        .into();
        let first_prompt = backend.prepare_chat_prompt(
            &first_request,
            crate::frontend::request::chat_template_options(
                &first_request,
                &backend.request_defaults.snapshot(),
            )?,
        )?;
        let first_prompt_tokens = backend.tokenize(&first_prompt.text)?;
        let first_boundary_tokens = backend.tokenize(
            first_prompt
                .recurrent_cache_prefix_text
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("first chat prompt had no cache boundary"))?,
        )?;
        assert!(!first_boundary_tokens.is_empty());
        assert!(first_boundary_tokens.len() < first_prompt_tokens.len());
        assert_eq!(
            &first_prompt_tokens[..first_boundary_tokens.len()],
            first_boundary_tokens.as_slice(),
            "first rendered prompt boundary was not an exact token prefix"
        );

        // Deterministic branch counters (telemetry is lossy): reset so the
        // post-request deltas below are exact for THIS request.
        capture_trace::reset();
        let first_response = backend.chat_completion(first_request).await?;
        let first_content = first_response
            .choices
            .first()
            .and_then(|choice| choice.message.content.clone())
            .ok_or_else(|| anyhow::anyhow!("first chat response had no assistant content"))?;
        if first_content.is_empty() {
            return Err(anyhow::anyhow!(
                "first chat response had empty assistant content"
            ));
        }

        // The first request's exact-state checkpoints follow the same two-stage
        // async recording pipeline; establish the completion boundary for the
        // detached capture tasks and drain the recorder before the cached
        // second request, or fail naming the stage that did not finish.
        let kv = backend
            .kv
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("recurrent chat cache test had no KV integration"))?;
        kv.wait_for_exact_state_captures_idle(std::time::Duration::from_secs(30))
            .map_err(anyhow::Error::msg)?;
        kv.wait_for_exact_state_recording(std::time::Duration::from_secs(30))
            .map_err(anyhow::Error::msg)?;
        // Branch-exact evidence (telemetry is lossy): the post-decode capture
        // must have been scheduled, executed, and recorded without a skip; the
        // counters name the exact branch otherwise. POST_DECODE_RECORDED means
        // ENQUEUED (stored=false); the stored-identity snapshot below plus the
        // recorder drain are what tie the record to storage.
        let trace = capture_trace::render();
        let recorded =
            capture_trace::POST_DECODE_RECORDED.load(std::sync::atomic::Ordering::Acquire);
        assert!(
            recorded >= 1,
            "post-decode capture did not complete: recorded={recorded}; {trace}"
        );
        // Stored identities (storage-completion observations from the
        // recorder), each verified against the radix for RETENTION after the
        // drain; also discard the first request's own lookup attempts so the
        // post-second-request snapshot covers exactly the cached request's
        // restore candidates.
        let stored_identities = capture_trace::drain_stored_identities();
        let stored_identities: Vec<capture_trace::IdentityDiag> = stored_identities
            .into_iter()
            .map(|diag| capture_trace::IdentityDiag {
                retained: Some(kv.retained_exact_identity(&diag.namespace, &diag.tokens)),
                ..diag
            })
            .collect();
        // Capture accounting for EVERY decision prefix of the first request,
        // including the prefill-ladder boundary checkpoint.
        let capture_decisions = capture_trace::drain_capture_decisions();
        let decisions_report: Vec<String> = capture_decisions
            .iter()
            .map(|decision| {
                format!(
                    "{}: {} at checkpoint={} runtime_position={:?} namespace={:?}",
                    decision.decision_prefix,
                    decision.outcome,
                    decision.checkpoint_token_count,
                    decision.runtime_position,
                    decision.namespace
                )
            })
            .collect();
        // The common-prefix boundary the assertions already prove is an exact
        // token prefix of BOTH prompts: what did the ladder plan for it, and
        // is any retained identity at that boundary? The capture path sizes
        // the shared checkpoint from prefill_tokens = prompt minus its last
        // token, so the expectation uses the same basis.
        let expected_shared_checkpoint = kv.exact_shared_checkpoint_token_count(
            (first_prompt_tokens.len().saturating_sub(1)) as u64,
        );
        let boundary_retained = stored_identities
            .iter()
            .filter(|diag| diag.retained == Some(true))
            .map(|diag| diag.tokens.len())
            .collect::<Vec<_>>();
        capture_trace::drain_lookup_candidates();

        let second_messages = serde_json::json!([
            {"role": "system", "content": "You are a deterministic cache test."},
            {"role": "user", "content": "Reply with a short plain answer: CACHE_SEED"},
            {"role": "assistant", "content": first_content},
            {"role": "user", "content": "Now reply with a short plain answer: CACHE_TAIL"}
        ]);
        let cached_request: GenerationRequest = serde_json::from_value::<
            skippy_inference_api::chat::ChatCompletionRequest,
        >(serde_json::json!({
            "model": "recurrent-chat-cache-test",
            "messages": second_messages.clone(),
            "max_tokens": 4,
            "temperature": 0,
            "reasoning_effort": "none",
            "prompt_cache_key": "recurrent-chat-cache"
        }))?
        .into();
        let second_prompt = backend.prepare_chat_prompt(
            &cached_request,
            crate::frontend::request::chat_template_options(
                &cached_request,
                &backend.request_defaults.snapshot(),
            )?,
        )?;
        let second_prompt_tokens = backend.tokenize(&second_prompt.text)?;
        assert!(second_prompt_tokens.len() > first_boundary_tokens.len());
        assert_eq!(
            &second_prompt_tokens[..first_boundary_tokens.len()],
            first_boundary_tokens.as_slice(),
            "first message-history boundary was not a prefix of growing chat prompt"
        );
        // Restore eligibility: for every retained namespace, how many tokens
        // of the SECOND prompt the retained state would serve (read-only
        // peek). The boundary prefix assertion above says a retained
        // boundary-length checkpoint would be eligible; this measures it.
        let eligibility: Vec<String> = stored_identities
            .iter()
            .filter(|diag| diag.retained == Some(true))
            .map(|diag| {
                let served = kv.eligible_exact_match_tokens(&diag.namespace, &second_prompt_tokens);
                format!(
                    "stored {} tokens -> would serve {served:?} of the second prompt's {} tokens",
                    diag.tokens.len(),
                    second_prompt_tokens.len()
                )
            })
            .collect();
        let cached_response = backend.chat_completion(cached_request).await?;
        let cached_content = cached_response
            .choices
            .first()
            .and_then(|choice| choice.message.content.clone())
            .ok_or_else(|| anyhow::anyhow!("cached chat response had no assistant content"))?;
        let cached_tokens = cached_response
            .usage
            .prompt_tokens_details
            .as_ref()
            .map(|details| details.cached_tokens)
            .unwrap_or(0);
        // Restore-outcome evidence: what the cached request actually tried to
        // look up, vs what the first request stored and retained.
        let lookup_candidates = capture_trace::drain_lookup_candidates();
        let divergence = first_identity_divergence(&stored_identities, &lookup_candidates);

        let uncached_request: GenerationRequest = serde_json::from_value::<
            skippy_inference_api::chat::ChatCompletionRequest,
        >(serde_json::json!({
            "model": "recurrent-chat-cache-test",
            "messages": second_messages,
            "max_tokens": 4,
            "temperature": 0,
            "reasoning_effort": "none",
            "prompt_cache_key": "recurrent-chat-cache-control"
        }))?
        .into();
        let uncached_response = backend.chat_completion(uncached_request).await?;
        let uncached_content = uncached_response
            .choices
            .first()
            .and_then(|choice| choice.message.content.clone())
            .ok_or_else(|| anyhow::anyhow!("uncached chat response had no assistant content"))?;
        let uncached_tokens = uncached_response
            .usage
            .prompt_tokens_details
            .as_ref()
            .map(|details| details.cached_tokens)
            .unwrap_or(0);

        assert!(
            cached_tokens > 0,
            "growing chat request did not hit KV cache (cached_tokens={cached_tokens}); \
             first divergence: {divergence}; \
             boundary_tokens={} expected_shared_checkpoint={expected_shared_checkpoint:?}; \
             retained_token_counts={boundary_retained:?}; \
             capture_decisions={decisions_report:?}; \
             eligibility={eligibility:?}; \
             stored identities: {:?}; lookup candidates: {:?}",
            first_boundary_tokens.len(),
            stored_identities,
            lookup_candidates
        );
        assert_eq!(uncached_tokens, 0);
        assert_eq!(cached_content, uncached_content);
        Ok::<(), anyhow::Error>(())
    })
}

#[test]
#[ignore = "requires SKIPPY_GENERATION_RECEIPT_MODEL and _LAYERS; run explicitly with --ignored"]
fn local_generation_eventually_delivers_receipts_and_cleanup_survives_sink_errors() -> Result<()> {
    let model_path = std::env::var_os("SKIPPY_GENERATION_RECEIPT_MODEL").ok_or_else(|| {
        anyhow::anyhow!("SKIPPY_GENERATION_RECEIPT_MODEL is required for this ignored test")
    })?;
    let layer_count =
        std::env::var_os("SKIPPY_GENERATION_RECEIPT_MODEL_LAYERS").ok_or_else(|| {
            anyhow::anyhow!(
                "SKIPPY_GENERATION_RECEIPT_MODEL_LAYERS is required for this ignored test"
            )
        })?;
    let layer_count = layer_count
        .to_string_lossy()
        .parse::<u32>()
        .map_err(|error| anyhow::anyhow!("invalid receipt test layer count: {error}"))?;
    let config = StageConfig {
        run_id: "generation-receipt-test".to_string(),
        topology_id: "generation-receipt-test".to_string(),
        model_id: "generation-receipt-test".to_string(),
        package_ref: None,
        manifest_sha256: None,
        source_model_path: None,
        source_model_sha256: None,
        source_model_bytes: None,
        materialized_path: None,
        materialized_pinned: false,
        model_path: Some(model_path.to_string_lossy().into_owned()),
        projector_path: None,
        stage_id: "stage-0".to_string(),
        stage_index: 0,
        layer_start: 0,
        layer_end: layer_count,
        ctx_size: 128,
        lane_count: 1,
        n_batch: Some(32),
        n_ubatch: Some(32),
        n_gpu_layers: 0,
        mmap: Some(true),
        mlock: false,
        repack: false,
        op_offload: None,
        no_host_buffer: false,
        check_tensors: false,
        direct_io: false,
        main_gpu: None,
        split_mode: skippy_protocol::SplitMode::Auto,
        host_expert_layers: None,
        cache_type_k: "f16".to_string(),
        cache_type_v: "f16".to_string(),
        flash_attn_type: Default::default(),
        kv_offload: None,
        kv_unified: None,
        swa_full: None,
        cache_idle_slots: None,
        resident_tensor_names: Vec::new(),
        selected_device: None,
        kv_cache: None,
        native_mtp_enabled: false,
        load_mode: LoadMode::RuntimeSlice,
        bind_addr: "127.0.0.1:0".to_string(),
        upstream: None,
        downstream: None,
        ..StageConfig::default()
    };
    let runtime = load_runtime(&config)?
        .ok_or_else(|| anyhow::anyhow!("receipt test runtime was not loaded"))?;
    let sink = Arc::new(RecordingReceiptSink::default());
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let speculative = SpeculativeDecodeConfig::default();
    let iteration_scheduler =
        IterationScheduler::new(runtime.clone(), &config, 1, true, None, telemetry.clone())?;
    let runtime_lane_admission = runtime.lock().unwrap().lane_admission();
    let backend = StageOpenAiBackend {
        runtime: runtime.clone(),
        model: LoadedModel::from_runtime(&runtime),
        runtime_lane_admission,
        workload: Default::default(),
        config,
        telemetry,
        model_id: "generation-receipt-test".to_string(),
        default_max_tokens: 1,
        request_defaults: EmbeddedOpenAiRequestDefaults::default().into(),
        thinking: None,
        ctx_size: 128,
        mode: InferenceBackendMode::LocalRuntime,
        draft: None,
        speculative_window: 0,
        adaptive_speculative_window: false,
        ngram_max: 0,
        speculative: speculative.clone(),
        speculation_governor: None,
        runahead_governor: None,
        generation_limit: Arc::new(GenerationConcurrencyController::fixed(1)),
        generation_queue_depth: Arc::new(AtomicUsize::new(0)),
        generation_queue_limit: 1,
        generation_admission_timeout: std::time::Duration::from_secs(10),
        generation_service_estimator: Arc::new(crate::frontend::GenerationServiceEstimator::new(1)),
        generation_session_locks: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
        generation_token_budget: Arc::new(GenerationTokenBudget::new(128)),
        hook_policy: None,
        generation_receipt: Some(GenerationReceiptConfig::new(sink.clone())),
        generation_lifecycle: None,
        linear_proposal_ingress: None,
        kv: None,
        iteration_scheduler,
        speculative_block_policy: Arc::new(Mutex::new(
            skippy_scheduler::SpeculativeBlockPolicy::new(),
        )),
        decision_calibration: None,
    };
    let sampling = SamplingConfig::default();
    // A multi-token prompt takes the whole-prompt prefill path. Keep this
    // above one token so the test exercises a fresh runtime session before
    // its batch size is queried.
    let prompt_token_ids = [1, 2];
    let ids =
        InferenceGenerationIds::new_with_trust(InferenceCacheHints::default(), None, false, None);
    let mut emitted = Vec::new();
    backend.generate_local_tokens(
        LocalGeneration {
            prompt_token_ids: &prompt_token_ids,
            recurrent_cache_prefix_token_ids: None,
            shared_system_prefix_tokens: None,
            max_tokens: 1,
            sampling: &sampling,
            chat_sampling_metadata: None,
            speculative: &speculative,
            native_mtp_enabled: false,
            hook_request: None,
            hook_runtime: None,
            cancellation: None,
            ids: &ids,
            stop_contract: crate::frontend::linear_proposal::VerifyStopContract::conservative_for(
                &sampling,
            ),
        },
        |token_id| {
            emitted.push(token_id);
            Ok(TokenControl::Continue)
        },
    )?;

    wait_for_receipts(&sink, 1);
    let commits = sink.commits.lock().unwrap();
    assert_eq!(commits.len(), emitted.len());
    let mut committed_tokens = Vec::new();
    for (index, commit) in commits.iter().enumerate() {
        assert_eq!(commit.request_id, ids.request_id);
        assert_eq!(commit.session_id, ids.session_id);
        assert_eq!(commit.generated_token_count, index + 1);
        assert_eq!(commit.token_ids.len(), 1);
        committed_tokens.extend_from_slice(&commit.token_ids);
    }
    assert_eq!(committed_tokens, emitted);
    drop(commits);
    let receipts = sink.receipts.lock().unwrap();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].request_id, ids.request_id);
    assert_eq!(receipts[0].session_id, ids.session_id);
    assert_eq!(receipts[0].prompt_token_count, prompt_token_ids.len());
    assert_eq!(receipts[0].generated_token_ids.as_ref(), emitted.as_slice());
    assert_eq!(receipts[0].termination, GenerationTermination::MaxTokens);
    assert!(receipts[0].final_session_position >= prompt_token_ids.len() as u64);
    drop(receipts);
    assert!(
        runtime
            .lock()
            .unwrap()
            .session_stats()
            .lanes
            .iter()
            .all(|lane| lane.session_id.as_deref() != Some(&ids.session_label))
    );

    sink.fail.store(true, Ordering::Relaxed);
    let failing_ids =
        InferenceGenerationIds::new_with_trust(InferenceCacheHints::default(), None, false, None);
    backend.generate_local_tokens(
        LocalGeneration {
            prompt_token_ids: &prompt_token_ids,
            recurrent_cache_prefix_token_ids: None,
            shared_system_prefix_tokens: None,
            max_tokens: 1,
            sampling: &sampling,
            chat_sampling_metadata: None,
            speculative: &speculative,
            native_mtp_enabled: false,
            hook_request: None,
            hook_runtime: None,
            cancellation: None,
            ids: &failing_ids,
            stop_contract: crate::frontend::linear_proposal::VerifyStopContract::conservative_for(
                &sampling,
            ),
        },
        |_| Ok(TokenControl::Continue),
    )?;
    wait_for_receipts(&sink, 2);
    assert!(
        runtime
            .lock()
            .unwrap()
            .session_stats()
            .lanes
            .iter()
            .all(|lane| lane.session_id.as_deref() != Some(&failing_ids.session_label))
    );

    Ok(())
}

#[test]
fn unreadable_logprobs_fail_the_request() {
    let readable = skippy_runtime::TokenLogprobs {
        token: 7,
        logprob: -0.25,
        top: vec![(7, -0.25), (9, -1.5)],
    };
    assert!(ensure_readable_logprobs(std::slice::from_ref(&readable)).is_ok());

    let unreadable_token = skippy_runtime::TokenLogprobs {
        logprob: f32::NAN,
        top: Vec::new(),
        ..readable.clone()
    };
    assert!(ensure_readable_logprobs(&[readable.clone(), unreadable_token]).is_err());

    let unreadable_alternative = skippy_runtime::TokenLogprobs {
        top: vec![(7, -0.25), (9, f32::NAN)],
        ..readable
    };
    assert!(ensure_readable_logprobs(&[unreadable_alternative]).is_err());
}

#[test]
fn decode_headroom_evicts_idle_prefixes_without_recording_prompt_end_checkpoint() {
    use crate::frontend::local_generation::token_generation::KvRecordResult;
    use crate::kv_integration::RadixResidentEntry;
    use skippy_runtime::{MemoryCacheCapabilities, ModelStateKind};

    let config = StageConfig {
        run_id: "tight-pool-headroom-only".to_string(),
        topology_id: "tight-pool-headroom-only".to_string(),
        model_id: "tight-pool-headroom-only".to_string(),
        ctx_size: 512,
        lane_count: 1,
        layer_end: 2,
        n_batch: Some(64),
        n_ubatch: Some(64),
        kv_cache: Some(StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 32,
            max_bytes: 0,
            l2_max_bytes: 0,
            l1_checkpoint_max_bytes: None,
            min_tokens: 1,
            shared_prefix_stride_tokens: 32,
            shared_prefix_record_limit: 32,
            exact_max_bytes: None,
            codec: skippy_protocol::StageKvCacheCodec::Native,
            prefill_admission: Default::default(),
            retention: Default::default(),
            persistence: Default::default(),
        }),
        ..StageConfig::default()
    };
    let kv = Arc::new(
        KvStageIntegration::from_loaded_model(
            &config,
            Some(ModelStateKind::Hybrid),
            Some(MemoryCacheCapabilities {
                resident: true,
                resident_checkpoint: true,
                resident_attention: true,
                kv_recurrent: true,
                full_state: true,
            }),
            None,
        )
        .unwrap()
        .expect("hybrid resident prefix cache enabled"),
    );
    let seq_id = kv.resident_sequences.lock().unwrap().allocate().unwrap();
    kv.radix
        .lock()
        .unwrap()
        .insert_resident(
            "stage",
            &[1; 480],
            480,
            RadixResidentEntry {
                page_id: "idle-prefix".into(),
                seq_id,
                token_count: 480,
                recompute_cost: 480,
                retention_priority: 0,
            },
        )
        .unwrap();

    let mut runtime_state = RuntimeState::new_modelless_with_capacity_for_test(1, 512);
    runtime_state.modelless_batch_size_for_test = Some(64);
    let runtime = Arc::new(Mutex::new(runtime_state));
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let iteration_scheduler =
        IterationScheduler::new(runtime.clone(), &config, 1, true, None, telemetry.clone())
            .unwrap();
    let runtime_lane_admission = runtime.lock().unwrap().lane_admission();
    let model = LoadedModel::from_runtime(&runtime);
    let backend = StageOpenAiBackend {
        runtime,
        model,
        runtime_lane_admission,
        workload: Default::default(),
        config,
        telemetry,
        model_id: "tight-pool-headroom-only".to_string(),
        default_max_tokens: 16,
        request_defaults: EmbeddedOpenAiRequestDefaults::default().into(),
        thinking: None,
        ctx_size: 512,
        mode: InferenceBackendMode::LocalRuntime,
        draft: None,
        speculative_window: 0,
        adaptive_speculative_window: false,
        ngram_max: 0,
        speculative: SpeculativeDecodeConfig::default(),
        speculation_governor: None,
        runahead_governor: None,
        generation_limit: Arc::new(GenerationConcurrencyController::fixed(1)),
        generation_queue_depth: Arc::new(AtomicUsize::new(0)),
        generation_queue_limit: 1,
        generation_admission_timeout: Duration::from_secs(10),
        generation_service_estimator: Arc::new(crate::frontend::GenerationServiceEstimator::new(1)),
        generation_session_locks: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
        generation_token_budget: Arc::new(GenerationTokenBudget::new(512)),
        hook_policy: None,
        generation_receipt: None,
        generation_lifecycle: None,
        linear_proposal_ingress: None,
        kv: Some(kv.clone()),
        iteration_scheduler,
        decision_calibration: None,
        speculative_block_policy: Arc::default(),
    };

    let mut record = KvRecordResult::default();
    let decode_headroom_pending = backend.enqueue_decode_headroom("tight-session", &mut record);
    assert!(!decode_headroom_pending);
    assert_eq!(record.resident_enqueued_checkpoints, 0);
    assert_eq!(record.proactive_eviction_status, "enqueued");
    backend
        .iteration_scheduler
        .execute_runtime("drain-headroom", |_| Ok(()))
        .unwrap();
    assert_eq!(kv.radix.lock().unwrap().stats().resident_entries, 0);
}

#[test]
fn saturated_command_queue_defers_decode_headroom_eviction_to_first_decode_on_tight_pool() {
    use crate::frontend::iteration_scheduler::iteration_work::IterationWork;
    use crate::frontend::local_generation::token_generation::{DecodeState, KvRecordResult};
    use crate::kv_integration::RadixResidentEntry;
    use skippy_runtime::{MemoryCacheCapabilities, ModelStateKind};

    let config = StageConfig {
        run_id: "tight-pool-headroom".to_string(),
        topology_id: "tight-pool-headroom".to_string(),
        model_id: "tight-pool-headroom".to_string(),
        ctx_size: 512,
        lane_count: 1,
        layer_end: 2,
        n_batch: Some(64),
        n_ubatch: Some(64),
        kv_cache: Some(StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 32,
            max_bytes: 0,
            l2_max_bytes: 0,
            l1_checkpoint_max_bytes: None,
            min_tokens: 1,
            shared_prefix_stride_tokens: 32,
            shared_prefix_record_limit: 32,
            exact_max_bytes: None,
            codec: skippy_protocol::StageKvCacheCodec::Native,
            prefill_admission: Default::default(),
            retention: Default::default(),
            persistence: None,
        }),
        ..StageConfig::default()
    };
    let kv = Arc::new(
        KvStageIntegration::from_loaded_model(
            &config,
            Some(ModelStateKind::Hybrid),
            Some(MemoryCacheCapabilities {
                resident: true,
                resident_checkpoint: true,
                resident_attention: true,
                kv_recurrent: true,
                full_state: true,
            }),
            None,
        )
        .unwrap()
        .expect("hybrid resident prefix cache enabled"),
    );
    // Populate an idle resident prefix occupying 480 of the 512 cells so a
    // 64-token decode batch requires eviction before native decode starts.
    let seq_id = kv.resident_sequences.lock().unwrap().allocate().unwrap();
    kv.radix
        .lock()
        .unwrap()
        .insert_resident(
            "stage",
            &[1; 480],
            480,
            RadixResidentEntry {
                page_id: "idle-prefix".into(),
                seq_id,
                token_count: 480,
                recompute_cost: 480,
                retention_priority: 0,
            },
        )
        .unwrap();
    let stats_before = kv.radix.lock().unwrap().stats();
    assert_eq!(stats_before.resident_entries, 1);
    assert_eq!(stats_before.resident_tokens, 480);

    let mut runtime_state = RuntimeState::new_modelless_with_capacity_for_test(1, 512);
    runtime_state.modelless_batch_size_for_test = Some(64);
    let runtime = Arc::new(Mutex::new(runtime_state));
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let iteration_scheduler =
        IterationScheduler::new(runtime.clone(), &config, 1, true, None, telemetry.clone())
            .unwrap();
    let runtime_lane_admission = runtime.lock().unwrap().lane_admission();
    let model = LoadedModel::from_runtime(&runtime);
    let backend = StageOpenAiBackend {
        runtime,
        model,
        runtime_lane_admission,
        workload: Default::default(),
        config,
        telemetry,
        model_id: "tight-pool-headroom".to_string(),
        default_max_tokens: 16,
        request_defaults: EmbeddedOpenAiRequestDefaults::default().into(),
        thinking: None,
        ctx_size: 512,
        mode: InferenceBackendMode::LocalRuntime,
        draft: None,
        speculative_window: 0,
        adaptive_speculative_window: false,
        ngram_max: 0,
        speculative: SpeculativeDecodeConfig::default(),
        speculation_governor: None,
        runahead_governor: None,
        generation_limit: Arc::new(GenerationConcurrencyController::fixed(1)),
        generation_queue_depth: Arc::new(AtomicUsize::new(0)),
        generation_queue_limit: 1,
        generation_admission_timeout: Duration::from_secs(10),
        generation_service_estimator: Arc::new(crate::frontend::GenerationServiceEstimator::new(1)),
        generation_session_locks: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
        generation_token_budget: Arc::new(GenerationTokenBudget::new(512)),
        hook_policy: None,
        generation_receipt: None,
        generation_lifecycle: None,
        linear_proposal_ingress: None,
        kv: Some(kv.clone()),
        iteration_scheduler,
        speculative_block_policy: Arc::new(Mutex::new(
            skippy_scheduler::SpeculativeBlockPolicy::new(),
        )),
        decision_calibration: None,
    };

    // Hold the scheduler worker and fill its command queue completely.
    let (started_tx, started) = std::sync::mpsc::channel();
    let (release_tx, release) = std::sync::mpsc::channel::<()>();
    backend
        .iteration_scheduler
        .execute_runtime_detached("hold-worker", move |_| {
            started_tx.send(()).unwrap();
            let _ = release.recv();
        })
        .unwrap();
    started.recv().unwrap();
    while backend
        .iteration_scheduler
        .execute_runtime_detached("fill-queue", |_| {})
        .is_ok()
    {}

    let ids = InferenceGenerationIds::new_with_trust(
        InferenceCacheHints::default(),
        Some("tight-session"),
        true,
        None,
    );
    let mut record = KvRecordResult::default();
    let decode_headroom_pending = backend.enqueue_final_exact_state_and_headroom(
        "tight-session",
        &ids,
        vec![2; 32],
        &mut record,
    );
    assert!(
        decode_headroom_pending,
        "full command queue must defer decode headroom instead of dropping it"
    );
    assert_eq!(record.resident_enqueued_checkpoints, 0);
    assert_eq!(record.proactive_eviction_status, "deferred_to_decode");
    assert_eq!(
        kv.radix.lock().unwrap().stats().resident_entries,
        1,
        "eviction has not run while the queue is blocked"
    );

    // Drain the command queue, simulating a slot freeing before first decode.
    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while backend
        .iteration_scheduler
        .execute_runtime("drain-after-saturation", |_| Ok(()))
        .is_err()
    {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for scheduler worker to drain saturated queue"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        kv.radix.lock().unwrap().stats().resident_entries,
        1,
        "detached prompt-end operation was skipped so idle prefix is still resident"
    );

    // Attach the pending headroom operation to the first decode command.
    let mut state = DecodeState {
        decoded_tokens: 1,
        current: 42,
        generated_token_ids: vec![42],
        stopped: false,
        runtime_lock_wait_ms: 0.0,
        runtime_lock_wait_max_ms: 0.0,
        runtime_lock_hold_ms: 0.0,
        runtime_lock_hold_max_ms: 0.0,
        runtime_lock_acquires: 0,
        runtime_sessions_before: None,
        runtime_sessions_after: None,
        hook_request: None,
        hook_runtime: None,
        generation_hooks_active: false,
        linear_proposal_max_tokens: 0,
        linear_context_tokens: None,
        pending_linear_proposal_tokens: Vec::new(),
        emit_token_debug: false,
        native_mtp_options: crate::frontend::NativeMtpDecodeOptions::from_config(
            &SpeculativeDecodeConfig::default(),
        ),
        native_mtp: crate::frontend::NativeMtpVerifier::default(),
        native_mtp_span_admitted: false,
        post_prefill_hook_checked: false,
        last_mid_generation_hook_at: None,
        direct_iteration_channel: None,
        decode_headroom_pending,
        dflash: None,
    };
    let before_decode = backend
        .take_pending_decode_headroom("tight-session", &mut state)
        .expect("pending decode headroom must be attached to the first decode step");
    assert!(
        !state.decode_headroom_pending,
        "taking pending headroom clears the flag so later steps do not re-run it"
    );

    // On a modelless runtime, `before_execute` runs under the worker's runtime
    // lock before `iteration_batch_scored` attempts native session lookup.
    // A second hook verifies eviction already freed the tight pool before any
    // native decode work begins.
    let freed_before_decode = Arc::new(AtomicBool::new(false));
    let freed_check = Arc::clone(&freed_before_decode);
    let kv_check = Arc::clone(&kv);
    let channel = backend.iteration_scheduler.direct_iteration_channel();
    let _ = backend
        .iteration_scheduler
        .execute_iteration_on_with_before_execute(
            &channel,
            "tight-session",
            &[42],
            &[],
            None,
            true,
            IterationWork::Generation,
            None,
            None,
            Some(Box::new(move |runtime| {
                before_decode(runtime)?;
                if kv_check.radix.lock().unwrap().stats().resident_entries == 0 {
                    freed_check.store(true, Ordering::Release);
                }
                Ok(())
            })),
        );
    assert!(
        freed_before_decode.load(Ordering::Acquire),
        "first decode operation must evict idle resident prefixes on a tight KV pool"
    );
    assert_eq!(kv.radix.lock().unwrap().stats().resident_entries, 0);
}

#[test]
fn resumed_scheduler_decode_does_not_count_as_direct_generating_session() {
    let config = StageConfig {
        run_id: "resumed-generating".to_string(),
        topology_id: "resumed-generating".to_string(),
        model_id: "resumed-generating".to_string(),
        ctx_size: 256,
        lane_count: 1,
        layer_end: 2,
        n_batch: Some(64),
        n_ubatch: Some(64),
        ..StageConfig::default()
    };
    let runtime = Arc::new(Mutex::new(
        RuntimeState::new_modelless_with_capacity_for_test(1, 256),
    ));
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let iteration_scheduler =
        IterationScheduler::new(runtime.clone(), &config, 4, true, None, telemetry.clone())
            .unwrap();
    let runtime_lane_admission = runtime.lock().unwrap().lane_admission();
    let model = LoadedModel::from_runtime(&runtime);
    let backend = Arc::new(StageOpenAiBackend {
        runtime,
        model,
        runtime_lane_admission,
        workload: Default::default(),
        config,
        telemetry,
        model_id: "resumed-generating".to_string(),
        default_max_tokens: 4,
        request_defaults: EmbeddedOpenAiRequestDefaults::default().into(),
        thinking: None,
        ctx_size: 256,
        mode: InferenceBackendMode::LocalRuntime,
        draft: None,
        speculative_window: 0,
        adaptive_speculative_window: false,
        ngram_max: 0,
        speculative: SpeculativeDecodeConfig::default(),
        speculation_governor: None,
        runahead_governor: None,
        generation_limit: Arc::new(GenerationConcurrencyController::fixed(1)),
        generation_queue_depth: Arc::new(AtomicUsize::new(0)),
        generation_queue_limit: 1,
        generation_admission_timeout: Duration::from_secs(10),
        generation_service_estimator: Arc::new(crate::frontend::GenerationServiceEstimator::new(1)),
        generation_session_locks: Arc::new(Mutex::new(std::collections::BTreeMap::new())),
        generation_token_budget: Arc::new(GenerationTokenBudget::new(256)),
        hook_policy: None,
        generation_receipt: None,
        generation_lifecycle: None,
        linear_proposal_ingress: None,
        kv: None,
        iteration_scheduler,
        decision_calibration: None,
        speculative_block_policy: Arc::default(),
    });

    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    backend
        .iteration_scheduler
        .execute_runtime_detached("hold-worker", move |_| {
            started_tx.send(()).unwrap();
            let _ = release_rx.recv();
        })
        .unwrap();
    started_rx.recv().unwrap();

    let (emitted_tx, emitted_rx) = std::sync::mpsc::channel();
    let backend_thread = Arc::clone(&backend);
    let handle = thread::spawn(move || {
        let prompt_tokens = [1, 2, 3, 4];
        let sampling = SamplingConfig::default();
        let speculative = SpeculativeDecodeConfig::default();
        let ids = InferenceGenerationIds::new_with_trust(
            InferenceCacheHints::default(),
            Some("resumed-session"),
            true,
            None,
        );
        let mut request = LocalGeneration {
            prompt_token_ids: &prompt_tokens,
            recurrent_cache_prefix_token_ids: None,
            shared_system_prefix_tokens: None,
            max_tokens: 4,
            sampling: &sampling,
            chat_sampling_metadata: None,
            speculative: &speculative,
            native_mtp_enabled: false,
            hook_request: None,
            hook_runtime: None,
            cancellation: None,
            ids: &ids,
            stop_contract: crate::frontend::linear_proposal::VerifyStopContract::conservative_for(
                &sampling,
            ),
        };
        let mut cache_stats = crate::frontend::generation::GenerationCacheStats::default();
        let mut receipt_cancelled = false;
        let _ = backend_thread.run_scheduler_feature_loop(
            &mut request,
            "resumed-session",
            Some(7),
            false,
            &mut cache_stats,
            &mut receipt_cancelled,
            &mut |token| {
                emitted_tx
                    .send((
                        token,
                        backend_thread.iteration_scheduler.generating_sessions(),
                    ))
                    .unwrap();
                Ok(TokenControl::Continue)
            },
        );
    });

    let (emitted_token, generating_at_emit) = emitted_rx.recv().unwrap();
    assert_eq!(emitted_token, 7);
    assert_eq!(generating_at_emit, 0);
    assert_eq!(backend.iteration_scheduler.generating_sessions(), 0);
    release_tx.send(()).unwrap();
    handle.join().unwrap();
}

#[test]
fn warm_session_non_dflash_turn_resets_paused_capture_mode_to_active() {
    let backend = modelless_backend(StageConfig {
        run_id: "warm-turn-capture-reset".to_string(),
        topology_id: "warm-turn-capture-reset".to_string(),
        model_id: "warm-turn-capture-reset".to_string(),
        ..StageConfig::default()
    });
    let session_id = "warm-turn-session";

    // Drive a real AdaptiveBlockSession into paused state to obtain a valid
    // borrowed AdaptivePauseToken without touching the disallowed seal.
    let mut policy = skippy_scheduler::SpeculativeBlockPolicy::new();
    let load = skippy_scheduler::SpeculativeLoad::new(std::num::NonZeroUsize::MIN, 0);
    let mut adaptive = policy.start_session_for_domain(
        skippy_scheduler::SpeculativeModelKey::new(std::path::PathBuf::from("/test/warm.gguf")),
        skippy_scheduler::SpeculativeCostDomain::LocalSerial,
        load,
        skippy_scheduler::WindowAlignment::Independent,
    );
    for rows in [3, 5, 3, 5] {
        adaptive.record_verify(
            &mut policy,
            skippy_scheduler::VerifyObservation::new(
                load,
                skippy_scheduler::DraftOutcome::new(
                    std::num::NonZeroUsize::new(rows - 1).unwrap(),
                    0,
                )
                .unwrap(),
                90_000.0,
                2_000.0,
                skippy_scheduler::SpeculativeCycleCosts::ZERO,
            )
            .unwrap(),
        );
    }
    for _ in 0..4 {
        adaptive.record_serial_compute(&mut policy, load, 1_000.0);
    }
    assert_eq!(
        adaptive.next_drafts(&mut policy, 4),
        skippy_scheduler::BlockChoice::SerialDecode
    );
    let token = adaptive.pause_token().expect("adaptive session paused");

    // Seed Turn 1's warm session in SuspendedClearDraftKv state.
    {
        let mut session = skippy_runtime::StageSession::detached_dflash_for_test();
        session.dflash_set_capture_mode(skippy_runtime::DFlashCaptureMode::SuspendedClearDraftKv(
            token,
        ));
        assert_eq!(
            session.dflash_capture_mode(),
            Some(skippy_runtime::DFlashCaptureState::SuspendedClearDraftKv)
        );
        backend
            .runtime
            .lock()
            .unwrap()
            .insert_active_session_for_test(session_id, session);
    }

    // Turn 2 disables DFlash (`speculative.dflash == None`, `speculation_admitted == false`).
    let prompt_tokens = vec![1, 2, 3];
    let sampling = SamplingConfig::default();
    let speculative = SpeculativeDecodeConfig::default();
    let ids = InferenceGenerationIds::new_with_trust(
        InferenceCacheHints::default(),
        Some(session_id),
        true,
        None,
    );
    let request = LocalGeneration {
        prompt_token_ids: &prompt_tokens,
        recurrent_cache_prefix_token_ids: None,
        shared_system_prefix_tokens: None,
        max_tokens: 4,
        sampling: &sampling,
        chat_sampling_metadata: None,
        speculative: &speculative,
        native_mtp_enabled: false,
        hook_request: None,
        hook_runtime: None,
        cancellation: None,
        ids: &ids,
        stop_contract: crate::frontend::linear_proposal::VerifyStopContract::conservative_for(
            &sampling,
        ),
    };

    let admitted = backend
        .admit_dflash(&request, session_id, false, false)
        .unwrap();
    assert!(admitted.is_none());
    assert_eq!(
        backend
            .runtime
            .lock()
            .unwrap()
            .dflash_capture_mode_for_test(session_id),
        Some(skippy_runtime::DFlashCaptureState::Active)
    );
}
