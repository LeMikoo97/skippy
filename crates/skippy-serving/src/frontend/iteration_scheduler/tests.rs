use super::*;
use crate::frontend::local_generation::CaptureTaskOutstandingGuard;

/// A direct iteration on this session panics inside the worker's batch run.
pub(super) const PANICKING_DIRECT_SESSION: &str = "panicking-direct-iteration";

/// Construct a direct-iteration request for scheduler unit tests.
pub(super) fn direct_iteration(session_id: &str, token_count: usize) -> DirectIteration {
    let (reply, _result) = std_mpsc::sync_channel(1);
    DirectIteration {
        session_id: session_id.to_string(),
        target_token_count: None,
        token_ids: vec![1; token_count],
        positions: Vec::new(),
        sampling: None,
        input: None,
        sample_last: true,
        selected_tokens: None,
        work: IterationWork::unchunked(IterationBatchPhase::Prefill),
        step_meta: StepRequestMeta::default(),
        deadline: None,
        cancellation: None,
        before_execute: None,
        reservation: None,
        enqueued_at: Instant::now(),
        reply: reply.into(),
    }
}

/// An exporting stage must fit one native microbatch, while a stage that
/// exports nothing (terminal or unsplit) keeps its whole-iteration budget.
#[test]
fn activation_export_stages_cap_iteration_tokens_at_the_native_microbatch() {
    assert_eq!(
        iteration_token_budget(true, 2048, None),
        usize::try_from(skippy_runtime::LLAMA_SERVER_DEFAULT_N_UBATCH).unwrap(),
        "an exporting stage without an explicit n_ubatch caps at the default microbatch"
    );
    assert_eq!(
        iteration_token_budget(true, 2048, Some(512)),
        512,
        "an exporting stage caps at its configured microbatch"
    );
    assert_eq!(
        iteration_token_budget(true, 128, Some(512)),
        128,
        "the microbatch cap never raises the stage budget"
    );
    assert_eq!(
        iteration_token_budget(false, 2048, Some(512)),
        2048,
        "a stage that exports nothing keeps the full iteration budget"
    );
}

#[test]
fn an_adaptive_shared_budget_larger_than_a_step_is_refused() {
    let adaptive = |shared| BatchConfig {
        prefill_chunk: Some(PrefillChunk::Adaptive {
            shared_tokens: std::num::NonZeroU32::new(shared),
        }),
        ..BatchConfig::default()
    };
    assert!(validate_prefill_shared_tokens(&BatchConfig::default(), 512).is_ok());
    assert!(validate_prefill_shared_tokens(&adaptive(0), 512).is_ok());
    assert!(validate_prefill_shared_tokens(&adaptive(512), 512).is_ok());
    let error = validate_prefill_shared_tokens(&adaptive(513), 512).unwrap_err();
    assert!(error.to_string().contains("513"), "{error}");
}

#[test]
fn planned_prefills_share_the_export_microbatch_budget() {
    for (exports, expected_tokens) in [(true, 512), (false, 1024)] {
        let config = build_scheduler_config(4, 4096, 0, Some(2048), Some(512), 8, exports);
        let mut scheduler = Scheduler::new(config);
        for index in 0..4 {
            scheduler
                .submit(Sequence::new(
                    format!("request-{index}"),
                    vec![1; 256],
                    1,
                    None,
                    0,
                ))
                .unwrap();
        }
        let plan = scheduler.plan_iteration();
        assert_eq!(
            plan.work
                .iter()
                .map(|work| work.tokens.len())
                .sum::<usize>(),
            expected_tokens
        );
        assert_eq!(plan.work.len(), expected_tokens / 256);
    }
}

#[test]
fn expired_direct_iteration_behind_blocked_worker_never_reaches_native_runtime() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: std::sync::Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
        .run();
    });
    let (worker_blocked, worker_blocked_rx) = std_mpsc::sync_channel(0);
    let (release_worker, release_worker_rx) = std_mpsc::sync_channel(0);
    commands
        .send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "deadline-test-gate",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                worker_blocked.send(()).unwrap();
                release_worker_rx.recv().unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        }))
        .unwrap();
    worker_blocked_rx.recv().unwrap();

    let deadline = Instant::now() + Duration::from_millis(10);
    let (reply, result) = std_mpsc::sync_channel(1);
    let mut request = direct_iteration("expired-deferred-suffix", 1);
    request.deadline = Some(deadline);
    request.reply = reply.into();
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(request)))
        .unwrap();
    thread::sleep(
        deadline
            .saturating_duration_since(Instant::now())
            .saturating_add(Duration::from_millis(1)),
    );
    release_worker.send(()).unwrap();

    let error = result
        .recv_timeout(Duration::from_secs(1))
        .expect("blocked direct iteration returned")
        .unwrap_err();
    assert!(error.to_string().contains("deadline exceeded"));
    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
}

#[test]
fn direct_iteration_rechecks_deadline_after_worker_reply() {
    let (commands, receiver) = std_mpsc::sync_channel(1);
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(None),
            step_cost: None,
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
        }),
    };
    // The caller checks the deadline before it enqueues, so a short deadline can
    // expire while its thread starts on a busy machine, and nothing is sent.
    let deadline = Instant::now() + Duration::from_secs(1);
    let caller = thread::spawn(move || {
        let channel = scheduler.direct_iteration_channel();
        scheduler.execute_iteration_on(
            &channel,
            "late-worker-reply",
            &[1],
            &[],
            None,
            false,
            IterationWork::unchunked(IterationBatchPhase::Prefill),
            Some(deadline),
            None,
        )
    });

    let SchedulerCommand::ExecuteIteration(request) = receiver.recv().unwrap() else {
        panic!("expected direct iteration command");
    };
    thread::sleep(
        deadline
            .saturating_duration_since(Instant::now())
            .saturating_add(Duration::from_millis(1)),
    );
    request
        .reply
        .send(Err(InferenceError::backend("late worker result")));

    let error = caller.join().unwrap().unwrap_err();
    assert!(error.to_string().contains("deadline exceeded"));
}

#[test]
fn queued_direct_iteration_carries_cancellation_state() {
    let cancellation = skippy_inference_api::CancellationToken::new();
    let mut request = direct_iteration("cancelled-deferred-suffix", 1);
    request.cancellation = Some(cancellation.clone());
    cancellation.cancel();

    let error = request.ensure_active().unwrap_err();
    assert!(error.to_string().contains("request cancelled"));
}

#[test]
fn continuous_batching_controls_multi_request_direct_iterations() {
    let mut enabled = VecDeque::from([
        direct_iteration("session-a", 1),
        direct_iteration("session-b", 1),
    ]);
    let mut disabled = VecDeque::from([
        direct_iteration("session-a", 1),
        direct_iteration("session-b", 1),
    ]);

    let enabled_batch = take_direct_iteration_batch(
        &mut enabled,
        effective_scheduler_lane_count(2, false, true),
        2,
    );
    let disabled_batch = take_direct_iteration_batch(
        &mut disabled,
        effective_scheduler_lane_count(2, false, false),
        2,
    );

    assert_eq!(enabled_batch.len(), 2);
    assert_eq!(disabled_batch.len(), 1);
    assert_eq!(disabled.len(), 1);
}

#[test]
fn direct_coalescing_tracks_active_sessions_without_penalizing_singletons() {
    assert_eq!(direct_coalesce_target(1, 1, 16), 1);
    assert_eq!(direct_coalesce_target(16, 1, 16), 16);
    assert_eq!(direct_coalesce_target(32, 4, 16), 16);
    assert_eq!(direct_coalesce_target(0, 4, 16), 4);
}

#[test]
fn server_scheduler_config_uses_runtime_lanes_and_native_batch_limits() {
    let config = build_scheduler_config(32, 131_072, 1024, Some(4096), Some(128), 64, false);
    assert_eq!(config.max_active_sequences, 32);
    assert_eq!(config.max_waiting_sequences, 64);
    assert_eq!(config.max_tokens_per_iteration, 2048);
    assert_eq!(config.prefill_chunk_tokens, 128);
    assert_eq!(config.max_consecutive_prefill_iterations, 1);
    assert!(!config.mixed_prefill_decode);
    assert_eq!(config.memory_components[0].capacity_bytes, 131_072);
    assert_eq!(config.memory_components[1].bytes_per_sequence, 1024);
    assert_eq!(config.memory_components[1].capacity_bytes, 65_536);

    let non_recurrent = build_scheduler_config(32, 131_072, 0, Some(4096), Some(128), 64, false);
    assert!(non_recurrent.mixed_prefill_decode);
}

#[test]
fn server_scheduler_worker_batches_and_completes_default_generations() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(2)));
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = SchedulerWorker {
        compute_meter: std::sync::Arc::default(),
        runtime,
        scheduler: Scheduler::new(build_scheduler_config(2, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: 512,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 2,
        direct_group_batch_size: 2,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        max_commands_per_turn: 8,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 0,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 0,
        direct_wave_full: false,
        telemetry: None,
        last_served_direct: false,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
        projection_scratch: Vec::new(),
        projection_tokens_scratch: Vec::new(),
        shutdown_flush: Arc::default(),
        shutdown_deadline: Arc::default(),
        stopping: false,
    };
    let (reply_a, events_a) = std_mpsc::channel();
    let (reply_b, events_b) = std_mpsc::channel();
    worker.submit(ScheduledRequest {
        id: "a".into(),
        priority: 0,
        prompt_tokens: vec![1, 2],
        max_tokens: 1,
        sampling: None,
        chat_sampling_metadata: None,
        generated_tokens: Vec::new(),
        runtime_configured: false,
        retain_runtime: false,
        reply: reply_a,
    });
    worker.submit(ScheduledRequest {
        id: "b".into(),
        priority: 0,
        prompt_tokens: vec![3, 4],
        max_tokens: 1,
        sampling: None,
        chat_sampling_metadata: None,
        generated_tokens: Vec::new(),
        runtime_configured: false,
        retain_runtime: false,
        reply: reply_b,
    });

    let receive = |events: std_mpsc::Receiver<SchedulerEvent>| {
        thread::spawn(move || {
            let mut tokens = Vec::new();
            loop {
                match events.recv().unwrap() {
                    SchedulerEvent::Token { token, ack } => {
                        tokens.push(token);
                        // The terminal token is followed by Complete and
                        // may close its request before this consumer runs.
                        // A late terminal acknowledgement is therefore a
                        // valid disconnect, not a scheduler failure.
                        let _ = ack.send(TokenControl::Continue);
                    }
                    SchedulerEvent::Complete => return tokens,
                    SchedulerEvent::Error(error) => panic!("scheduler failed: {error}"),
                }
            }
        })
    };
    let consumer_a = receive(events_a);
    let consumer_b = receive(events_b);
    let plan = worker.scheduler.plan_iteration();
    assert_eq!(plan.work.len(), 2);
    assert!(plan.work.iter().all(|work| work.sample_last));

    let predictions = [
        IterationPrediction {
            work_index: 0,
            token: 10,
        },
        IterationPrediction {
            work_index: 1,
            token: 20,
        },
    ];
    let step = worker.scheduler.complete_iteration(&plan, &predictions);
    worker.finish_iteration(&plan, &predictions);
    assert_eq!(step.admitted, 2);

    assert_eq!(consumer_a.join().unwrap(), vec![10]);
    assert_eq!(consumer_b.join().unwrap(), vec![20]);
    assert!(worker.requests.is_empty());
    assert_eq!(worker.scheduler.metrics().finished, 2);
}

#[test]
fn feature_driver_iterations_enforce_the_native_batch_shape() {
    assert!(validate_direct_iteration(&[1], &[], 512).is_ok());
    assert!(validate_direct_iteration(&[1, 2], &[0, 1], 512).is_ok());
    assert!(validate_direct_iteration(&[], &[], 512).is_err());
    assert!(validate_direct_iteration(&[1, 2], &[0, 1, 2], 512).is_err());
    assert!(validate_direct_iteration(&vec![1; 513], &[], 512).is_err());
    assert!(
        validate_direct_iteration(&vec![1; MAX_NATIVE_ITERATION_TOKENS + 1], &[], usize::MAX)
            .is_err()
    );
}

#[test]
fn token_control_is_applied_without_blocking_the_scheduler_iteration() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = SchedulerWorker {
        compute_meter: std::sync::Arc::default(),
        runtime,
        scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: 512,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 1,
        direct_group_batch_size: 1,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        max_commands_per_turn: 8,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 0,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 0,
        direct_wave_full: false,
        telemetry: None,
        last_served_direct: false,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
        projection_scratch: Vec::new(),
        projection_tokens_scratch: Vec::new(),
        shutdown_flush: Arc::default(),
        shutdown_deadline: Arc::default(),
        stopping: false,
    };
    let (reply, events) = std_mpsc::channel();
    worker.submit(ScheduledRequest {
        id: "slow-consumer".into(),
        priority: 0,
        prompt_tokens: vec![1],
        max_tokens: 2,
        sampling: None,
        chat_sampling_metadata: None,
        generated_tokens: Vec::new(),
        runtime_configured: false,
        retain_runtime: false,
        reply,
    });
    let plan = worker.scheduler.plan_iteration();
    let predictions = [IterationPrediction {
        work_index: 0,
        token: 10,
    }];
    worker.scheduler.complete_iteration(&plan, &predictions);

    worker.finish_iteration(&plan, &predictions);

    let SchedulerEvent::Token { ack, .. } = events.recv().unwrap() else {
        panic!("expected token event");
    };
    assert!(worker.requests.contains_key("slow-consumer"));
    ack.send(TokenControl::Stop).unwrap();
    worker.apply_pending_controls();
    assert!(!worker.requests.contains_key("slow-consumer"));
}

/// The worker decodes ahead of acknowledgements, so a token can already be
/// queued when the caller says Stop. That token is acknowledged with Stop,
/// never reaches the caller's token callback, and is reported as undelivered.
#[test]
fn tokens_queued_after_a_stop_are_not_delivered() {
    let (commands, _commands_rx) = std_mpsc::sync_channel(8);
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(None),
            step_cost: None,
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
        }),
    };
    let (reply, events) = std_mpsc::channel();
    let (stop_ack, stop_control) = std_mpsc::sync_channel(1);
    let (late_ack, late_control) = std_mpsc::sync_channel(1);
    reply
        .send(SchedulerEvent::Token {
            token: 10,
            ack: stop_ack,
        })
        .unwrap();
    reply
        .send(SchedulerEvent::Token {
            token: 11,
            ack: late_ack,
        })
        .unwrap();
    reply.send(SchedulerEvent::Complete).unwrap();

    let mut delivered = Vec::new();
    let stats = scheduler
        .drive_generation_events(
            "stopped",
            None,
            events,
            &mut |token| {
                delivered.push(token);
                Ok(TokenControl::Stop)
            },
            Instant::now(),
            false,
        )
        .unwrap();

    assert_eq!(delivered, vec![10]);
    assert_eq!(stats.undelivered_tokens, vec![11]);
    assert_eq!(stop_control.try_recv(), Ok(TokenControl::Stop));
    assert_eq!(late_control.try_recv(), Ok(TokenControl::Stop));
}

#[test]
fn resumed_request_cancellation_leaves_runtime_for_caller_cleanup() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    runtime
        .lock()
        .unwrap()
        .track_session_tokens_for_test("resumed", 1);
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = SchedulerWorker {
        compute_meter: std::sync::Arc::default(),
        runtime: Arc::clone(&runtime),
        scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: 512,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 1,
        direct_group_batch_size: 1,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        max_commands_per_turn: 8,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 0,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 0,
        direct_wave_full: false,
        telemetry: None,
        last_served_direct: false,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
        projection_scratch: Vec::new(),
        projection_tokens_scratch: Vec::new(),
        shutdown_flush: Arc::default(),
        shutdown_deadline: Arc::default(),
        stopping: false,
    };
    worker
        .scheduler
        .submit(
            Sequence::new("resumed".to_string(), vec![1], 2, None, 0)
                .with_prefilled_generation(vec![7]),
        )
        .unwrap();
    let (reply, _events) = std_mpsc::channel();
    worker.requests.insert(
        "resumed".to_string(),
        RequestState {
            reply,
            pending_controls: VecDeque::new(),
            sampling: None,
            chat_sampling_metadata: None,
            prompt_token_count: 1,
            runtime_configured: true,
            retain_runtime: true,
        },
    );

    worker.cancel("resumed");

    assert_eq!(
        runtime.lock().unwrap().session_stats().tracked_token_counts,
        1
    );
    assert!(!worker.requests.contains_key("resumed"));
    assert!(worker.scheduler.sequence("resumed").is_none());
}

#[test]
fn feature_runtime_operations_execute_on_the_scheduler_worker() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(3)));
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let shutdown_deadline = Arc::new(ShutdownSync::default());
    let worker_shutdown = Arc::clone(&shutdown_deadline);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: std::sync::Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(3, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 3,
            direct_group_batch_size: 3,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: worker_shutdown,
            stopping: false,
        }
        .run();
    });
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(Some(worker)),
            shutdown_flush: Arc::default(),
            shutdown_deadline,
            drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
            step_cost: None,
        }),
    };

    let outcome = scheduler
        .execute_runtime_timed("test-feature-runtime", |runtime| Ok(runtime.lane_count()))
        .unwrap();
    assert_eq!(outcome.value, 3);
    assert!(outcome.queue_wait_ms >= 0.0);
    assert!(outcome.runtime_lock_wait_ms >= 0.0);
    assert!(outcome.runtime_lock_hold_ms >= 0.0);
}

#[test]
fn detached_runtime_operation_returns_before_work_completes() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(3)));
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let shutdown_deadline = Arc::new(ShutdownSync::default());
    let worker_shutdown = Arc::clone(&shutdown_deadline);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: std::sync::Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(3, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 3,
            direct_group_batch_size: 3,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: worker_shutdown,
            stopping: false,
        }
        .run();
    });
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(Some(worker)),
            shutdown_flush: Arc::default(),
            shutdown_deadline,
            drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
            step_cost: None,
        }),
    };
    let (started_tx, started_rx) = std_mpsc::sync_channel(1);
    let (release_tx, release_rx) = std_mpsc::sync_channel(1);

    scheduler
        .execute_runtime_detached("detached-test", move |_| {
            started_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        })
        .unwrap();

    started_rx.recv_timeout(Duration::from_secs(1)).unwrap();
    release_tx.send(()).unwrap();
    scheduler
        .execute_runtime("detached-test-barrier", |_| Ok(()))
        .unwrap();
}

#[test]
fn cancelled_cache_runtime_is_rejected_before_runtime_or_user_work() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let cancellation = skippy_inference_api::CancellationToken::new();
    let executions = Arc::new(AtomicUsize::new(0));
    let worker_executions = executions.clone();
    let (operation, result, _) = cache_runtime_operation(
        "cancelled-cache",
        "request-7".to_string(),
        Instant::now() + Duration::from_secs(1),
        Some(&cancellation),
        move |_, _| {
            worker_executions.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
    );

    cancellation.cancel();
    (operation.run)(&runtime);

    let error = result.recv().unwrap().unwrap_err();
    assert!(error.to_string().contains("request-7 was cancelled"));
    assert_eq!(executions.load(Ordering::Relaxed), 0);
    assert_eq!(runtime.lock().unwrap().active_session_count(), 0);
}

#[test]
fn expired_cache_runtime_is_rejected_before_runtime_or_user_work() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let executions = Arc::new(AtomicUsize::new(0));
    let worker_executions = executions.clone();
    let (operation, result, _) = cache_runtime_operation(
        "expired-cache",
        "request-8".to_string(),
        Instant::now(),
        None,
        move |_, _| {
            worker_executions.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
    );

    (operation.run)(&runtime);

    let error = result.recv().unwrap().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("request-8 exceeded its deadline")
    );
    assert_eq!(executions.load(Ordering::Relaxed), 0);
    assert_eq!(runtime.lock().unwrap().active_session_count(), 0);
}

#[test]
fn in_flight_cache_runtime_observes_cancellation_at_checkpoint() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let cancellation = skippy_inference_api::CancellationToken::new();
    let executions = Arc::new(AtomicUsize::new(0));
    let worker_executions = executions.clone();
    let (started, started_rx) = std_mpsc::sync_channel(0);
    let (cancelled, cancelled_rx) = std_mpsc::sync_channel(0);
    let (operation, result, _) = cache_runtime_operation(
        "in-flight-cancelled-cache",
        "request-9".to_string(),
        Instant::now() + Duration::from_secs(1),
        Some(&cancellation),
        move |_, control| {
            worker_executions.fetch_add(1, Ordering::Relaxed);
            started.send(()).unwrap();
            cancelled_rx.recv().unwrap();
            control.ensure_active()?;
            worker_executions.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
    );
    let canceller = thread::spawn(move || {
        started_rx.recv().unwrap();
        cancellation.cancel();
        cancelled.send(()).unwrap();
    });

    (operation.run)(&runtime);
    canceller.join().unwrap();

    let error = result.recv().unwrap().unwrap_err();
    assert!(error.to_string().contains("request-9 was cancelled"));
    assert_eq!(executions.load(Ordering::Relaxed), 1);
}

#[test]
fn full_direct_wave_suppresses_cache_runtime_while_direct_queue_is_temporarily_empty() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (_commands, receiver) = std_mpsc::channel();
    let (selected, selected_rx) = std_mpsc::channel();
    let mut worker = SchedulerWorker {
        compute_meter: std::sync::Arc::default(),
        runtime,
        scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: 512,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 1,
        direct_group_batch_size: 1,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        max_commands_per_turn: 8,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 1,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 1,
        direct_wave_full: true,
        telemetry: None,
        last_served_direct: true,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
        projection_scratch: Vec::new(),
        projection_tokens_scratch: Vec::new(),
        shutdown_flush: Arc::default(),
        shutdown_deadline: Arc::default(),
        stopping: false,
    };
    worker.cache_runtime_queue.enqueue_with_policy(
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "full-wave-cache",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                selected.send(()).unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        },
        skippy_scheduler::CacheAffinity::default(),
        Arc::from([1]),
        0,
        CacheSchedulingPolicy::Cooperative,
        None,
    );

    worker.run_work_turn();

    assert!(selected_rx.try_recv().is_err());
    assert!(!worker.cache_runtime_queue.is_empty());
}

#[test]
fn resident_kv_does_not_engage_direct_wave_gate() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (_commands, receiver) = std_mpsc::channel();
    let (selected, selected_rx) = std_mpsc::channel();
    let mut worker = SchedulerWorker {
        compute_meter: std::sync::Arc::default(),
        runtime,
        scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: 512,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 1,
        direct_group_batch_size: 1,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        max_commands_per_turn: 8,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 1,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 1,
        direct_wave_full: true,
        telemetry: None,
        last_served_direct: true,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
        projection_scratch: Vec::new(),
        projection_tokens_scratch: Vec::new(),
        shutdown_flush: Arc::default(),
        shutdown_deadline: Arc::default(),
        stopping: false,
    };
    worker.cache_runtime_queue.enqueue(
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "resident-cache",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                selected.send(()).unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        },
        skippy_scheduler::CacheAffinity::default(),
        Arc::from([1]),
        0,
        None,
    );

    worker.run_work_turn();

    assert!(selected_rx.try_recv().is_ok());
    assert!(worker.cache_runtime_queue.is_empty());
}

#[test]
fn safe_mode_parser_is_explicit_and_case_insensitive() {
    for enabled in ["1", "true", "TRUE", "yes", "on"] {
        assert!(scheduler_safe_mode_from_value(Some(enabled)));
    }
    for disabled in ["0", "false", "off", "", "invalid"] {
        assert!(!scheduler_safe_mode_from_value(Some(disabled)));
    }
    assert!(!scheduler_safe_mode_from_value(None));
}

#[test]
fn direct_and_planned_work_alternate_without_starvation() {
    assert!(should_serve_direct(true, true, false));
    assert!(!should_serve_direct(true, true, true));
    assert!(should_serve_direct(true, false, true));
    assert!(!should_serve_direct(false, true, false));
    assert!(!should_serve_direct(false, false, false));
}

/// A scheduler with no worker whose one-command queue is already full. Take
/// the occupying command off the receiver before dropping the scheduler,
/// whose drop sends a shutdown and would otherwise wait for room.
fn scheduler_with_full_queue() -> (IterationScheduler, std_mpsc::Receiver<SchedulerCommand>) {
    let (commands, receiver) = std_mpsc::sync_channel(1);
    commands
        .send(SchedulerCommand::Cancel("occupy-queue".into()))
        .unwrap();
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(None),
            step_cost: None,
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
        }),
    };
    (scheduler, receiver)
}

#[test]
fn bounded_command_queue_fails_closed_with_overload() {
    let (scheduler, receiver) = scheduler_with_full_queue();

    let error = scheduler
        .enqueue_command(
            SchedulerCommand::Cancel("rejected".into()),
            WhenQueueFull::Refuse,
        )
        .unwrap_err();
    assert!(error.to_string().contains("generation queue is full"));
    let error = scheduler
        .generate(
            ScheduledGenerationRequest {
                id: "new-generation",
                priority: 0,
                prompt_tokens: &[1],
                max_tokens: 1,
                sampling: None,
                chat_sampling_metadata: None,
                cancellation: None,
            },
            |_| Ok(TokenControl::Continue),
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("generation queue is full"),
        "a new generation is still refused on a full queue: {error}"
    );

    receiver.try_recv().unwrap();
    drop(scheduler);
    assert!(matches!(
        receiver.try_recv(),
        Ok(SchedulerCommand::Shutdown)
    ));
}

#[test]
fn admitted_work_waits_for_room_in_a_full_command_queue() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (scheduler, receiver) = scheduler_with_full_queue();

    thread::scope(|scope| {
        let waiting = scope.spawn(|| scheduler.execute_runtime("waits-for-room", |_| Ok(7)));
        thread::sleep(Duration::from_millis(50));
        assert!(
            !waiting.is_finished(),
            "admitted work gave up on a full queue instead of waiting for room"
        );
        assert!(matches!(receiver.recv(), Ok(SchedulerCommand::Cancel(_))));
        let Ok(SchedulerCommand::ExecuteRuntime(operation)) =
            receiver.recv_timeout(Duration::from_secs(1))
        else {
            panic!("the waiting operation never reached the queue");
        };
        (operation.run)(&runtime);
        assert_eq!(waiting.join().unwrap().unwrap(), 7);
    });
}

#[test]
fn waiting_for_room_ends_at_the_deadline_or_on_cancellation() {
    let (scheduler, receiver) = scheduler_with_full_queue();

    let error = scheduler
        .execute_runtime_timed_bounded(
            "waits-until-deadline",
            "request-1".to_string(),
            Instant::now() + Duration::from_millis(20),
            None,
            |_| Ok(()),
        )
        .unwrap_err();
    assert!(error.to_string().contains("deadline exceeded"), "{error}");

    let cancellation = skippy_inference_api::CancellationToken::new();
    let error = thread::scope(|scope| {
        let waiting = scope.spawn(|| {
            let channel = scheduler.direct_iteration_channel();
            scheduler.execute_iteration_on(
                &channel,
                "decoding-session",
                &[1],
                &[],
                None,
                true,
                IterationWork::Generation,
                None,
                Some(&cancellation),
            )
        });
        thread::sleep(Duration::from_millis(20));
        cancellation.cancel();
        waiting.join().unwrap().unwrap_err()
    });
    assert!(error.to_string().contains("cancelled"), "{error}");

    receiver.try_recv().unwrap();
}

#[test]
fn worker_panic_is_contained_and_fails_active_requests() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: std::sync::Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
        .run();
    });
    let (worker_blocked, worker_blocked_rx) = std_mpsc::sync_channel(0);
    let (release_worker, release_worker_rx) = std_mpsc::sync_channel(0);
    commands
        .send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "panic-test-gate",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                worker_blocked.send(()).unwrap();
                release_worker_rx.recv().unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        }))
        .unwrap();
    worker_blocked_rx.recv().unwrap();

    let (reply, events) = std_mpsc::channel();
    commands
        .send(SchedulerCommand::Submit(ScheduledRequest {
            id: "panic-contained".into(),
            priority: 0,
            prompt_tokens: vec![1],
            max_tokens: 1,
            sampling: None,
            chat_sampling_metadata: None,
            generated_tokens: Vec::new(),
            runtime_configured: false,
            retain_runtime: false,
            reply,
        }))
        .unwrap();
    commands
        .send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "panic-test",
            control: None,
            fail: None,
            run: Box::new(|_| -> RuntimeOperationMetrics {
                panic!("injected scheduler worker panic")
            }),
        }))
        .unwrap();
    release_worker.send(()).unwrap();

    let SchedulerEvent::Error(error) = events.recv().unwrap() else {
        panic!("expected contained worker panic to fail the request");
    };
    assert!(error.to_string().contains("worker panicked"));
    // The worker survives the panic, so it stops only when told to.
    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
}

/// Exercises the REAL test-only CaptureTaskOutstandingGuard through the real
/// channel/command types: the unit is accounted at guard construction —
/// before submission — and released exactly once by its Drop, whether the
/// detached operation runs, is rejected on a full queue, or sits queued and
/// is dropped unexecuted at shutdown.
#[test]
fn detached_capture_unit_releases_on_completion_rejection_and_shutdown_drop() {
    let counter = Arc::new(AtomicUsize::new(0));

    // Rejection on a full queue: try_send returns the command inside the
    // error, and dropping that error drops the owned operation and its guard.
    let (commands, _receiver) = std_mpsc::sync_channel(1);
    commands
        .send(SchedulerCommand::ExecuteRuntime(capture_operation(
            &counter,
            "capture-unit-queued",
        )))
        .unwrap();
    let rejected = commands.try_send(SchedulerCommand::ExecuteRuntime(capture_operation(
        &counter,
        "capture-unit-rejected",
    )));
    match rejected {
        Err(std_mpsc::TrySendError::Full(command)) => drop(command),
        Err(std_mpsc::TrySendError::Disconnected(_)) => {
            panic!("scheduler queue disconnected unexpectedly")
        }
        Ok(()) => panic!("second command was unexpectedly accepted on a full queue"),
    }
    assert_eq!(
        counter.load(Ordering::Acquire),
        1,
        "only the queued operation holds a unit; the rejected one was released by its drop"
    );

    // Shutdown with the queued operation never executed: dropping the queue
    // (as fail_queued/queue teardown does) drops the operation and its guard.
    drop(commands);
    drop(_receiver);
    assert_eq!(
        counter.load(Ordering::Acquire),
        0,
        "drop-before-run releases the unit exactly once"
    );

    // Run path: executing the operation releases the unit at completion.
    let counter = Arc::new(AtomicUsize::new(0));
    let (commands, receiver) = std_mpsc::sync_channel(1);
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let worker = thread::spawn(move || {
        SchedulerWorker {
            runtime,
            compute_meter: std::sync::Arc::default(),
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
        .run();
    });
    let (ran, ran_rx) = std_mpsc::sync_channel(0);
    let run_counter = counter.clone();
    let run_guard = CaptureTaskOutstandingGuard::new(run_counter);
    commands
        .send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "capture-unit-run",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                let _guard = run_guard;
                ran.send(()).unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        }))
        .unwrap();
    ran_rx.recv().unwrap();
    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
    assert_eq!(
        counter.load(Ordering::Acquire),
        0,
        "run path releases the unit at completion"
    );
}

fn capture_operation(counter: &Arc<AtomicUsize>, label: &'static str) -> RuntimeOperation {
    let guard = CaptureTaskOutstandingGuard::new(counter.clone());
    RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label,
        control: None,
        fail: None,
        run: Box::new(move |_| {
            let _guard = guard;
            RuntimeOperationMetrics::from_compute(Duration::ZERO)
        }),
    }
}

#[test]
fn runtime_operation_succeeds_after_a_panic_poisons_the_runtime_lock() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let poisoner = Arc::clone(&runtime);
    let _ = thread::spawn(move || {
        let mut runtime = poisoner.lock().unwrap();
        runtime.track_session_tokens_for_test("panicked", 3);
        panic!("request panicked while holding the runtime lock");
    })
    .join();
    assert!(runtime.is_poisoned(), "precondition: runtime is poisoned");

    let (operation, result) = runtime_operation("after-panic", |runtime| {
        Ok(runtime.session_stats().tracked_token_counts)
    });
    (operation.run)(&runtime);
    let outcome = result
        .recv()
        .unwrap()
        .expect("the next request must not fail on a poisoned lock");
    assert_eq!(
        outcome.value, 0,
        "the panicked request's lane state is reset"
    );
    assert!(!runtime.is_poisoned());
}

#[test]
fn scheduler_worker_keeps_serving_after_an_operation_panics() {
    // A panic inside a runtime operation must not end the worker; otherwise
    // every later request finds a disconnected command channel and never
    // reaches the runtime lock's recovery.
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: std::sync::Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
        .run();
    });

    let (panicking, panicking_result) = runtime_operation("panics", |runtime| {
        if runtime.lane_count() > 0 {
            panic!("runtime operation panicked");
        }
        Ok(0usize)
    });
    commands
        .send(SchedulerCommand::ExecuteRuntime(panicking))
        .unwrap();
    assert!(
        panicking_result
            .recv_timeout(Duration::from_secs(5))
            .map_or(true, |outcome| outcome.is_err()),
        "the panicking operation must not report success"
    );

    let (next, next_result) =
        runtime_operation("after-panic", |runtime| Ok(runtime.active_session_count()));
    commands
        .send(SchedulerCommand::ExecuteRuntime(next))
        .expect("the worker must still accept commands after a panic");
    let outcome = next_result
        .recv_timeout(Duration::from_secs(5))
        .expect("the worker must still run operations after a panic")
        .expect("the operation after the panic succeeds");
    assert_eq!(outcome.value, 0);

    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
}

#[test]
fn direct_iterations_in_a_panicking_batch_get_an_error() {
    // The waiter keeps its own reply sender, so a batch dropped by a panic
    // must still answer each request; otherwise its waiter blocks forever.
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: std::sync::Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
        .run();
    });

    let mut request = direct_iteration(PANICKING_DIRECT_SESSION, 1);
    let session = Arc::new(crate::stage_session::StageSession::new(1));
    request.reservation = Some(
        session
            .reserve(crate::stage_session::StageWork::Prefill(1))
            .unwrap(),
    );
    let (reply, result) = std_mpsc::sync_channel(1);
    let waiter_reply = reply.clone();
    request.reply = reply.into();
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(request)))
        .unwrap();
    let outcome = result
        .recv_timeout(Duration::from_secs(5))
        .expect("a request in a panicking batch must get an answer");
    assert!(outcome.is_err());
    assert_eq!(session.close(), crate::stage_session::StageUsage::default());
    drop(waiter_reply);

    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
}

#[test]
fn execute_decode_stream_preserves_stop_completion_when_cancelled_during_drain() {
    let (commands, receiver) = std_mpsc::sync_channel(4);
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: 8,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(None),
            step_cost: None,
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
        }),
    };
    let cancellation = skippy_inference_api::CancellationToken::new();
    let (queued_next2_tx, queued_next2_rx) = std_mpsc::channel();
    let (stopped_tx, stopped_rx) = std_mpsc::channel();
    let driver = thread::spawn(move || {
        let SchedulerCommand::ExecuteIteration(req) = receiver.recv().unwrap() else {
            panic!("expected ExecuteIteration");
        };
        let outcome = |predicted| SchedulerIterationOutcome {
            predicted,
            consumed_tokens: 1,
            log_probabilities: Vec::new(),
            output: ActivationFrame {
                desc: skippy_runtime::ActivationDesc {
                    version: 0,
                    producer_stage_index: 0,
                    layer_start: 0,
                    layer_end: 0,
                    token_count: 1,
                    sequence_count: 1,
                    part_count: 0,
                    payload_bytes: 0,
                    frontier_identity: Default::default(),
                    parts: Default::default(),
                },
                payload: Vec::new(),
            },
            batch_size: 1,
            batch_wait_ms: 0.0,
            elapsed_ms: 0.0,
            runtime_lock_wait_ms: 0.0,
            runtime_lock_hold_ms: 0.0,
            session_alignment: None,
        };
        let next_1 = req
            .reply
            .send_and_advance(
                req.session_id,
                req.sampling,
                req.step_meta,
                req.deadline,
                req.cancellation,
                outcome(11),
                false,
            )
            .expect("first step should advance");
        let next_2 = next_1
            .reply
            .send_and_advance(
                next_1.session_id,
                next_1.sampling,
                next_1.step_meta,
                next_1.deadline,
                next_1.cancellation,
                outcome(12),
                false,
            )
            .expect("in-flight second step should advance");
        queued_next2_tx.send(()).unwrap();
        stopped_rx.recv().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !next_2.reply.is_stopped() {
            assert!(Instant::now() < deadline, "stream stop flag was never set");
            thread::yield_now();
        }
        let mut queue = VecDeque::from([next_2]);
        direct_execution::drop_inactive(&mut queue);
        assert!(queue.is_empty());
    });

    let mut delivered = Vec::new();
    let undelivered = scheduler
        .execute_decode_stream(
            DirectDecodeStreamRequest {
                session_id: "stop-then-cancel",
                initial_token: 10,
                max_steps: 4,
                sampling: None,
                ignore_eos: false,
                step_meta: StepRequestMeta::default(),
                cancellation: Some(&cancellation),
                before_execute: None,
            },
            |outcome| {
                delivered.push(outcome.predicted);
                queued_next2_rx.recv().unwrap();
                cancellation.cancel();
                stopped_tx.send(()).unwrap();
                Ok(TokenControl::Stop)
            },
        )
        .expect("cancellation after Stop during drain must not turn completion into an error");

    assert_eq!(delivered, vec![11]);
    assert_eq!(undelivered, vec![12]);
    driver.join().unwrap();
}

#[test]
fn execute_decode_stream_preserves_stop_on_lookahead_error_and_propagates_earlier_error() {
    let outcome = |predicted| SchedulerIterationOutcome {
        predicted,
        consumed_tokens: 1,
        log_probabilities: Vec::new(),
        output: ActivationFrame {
            desc: skippy_runtime::ActivationDesc {
                version: 0,
                producer_stage_index: 0,
                layer_start: 0,
                layer_end: 0,
                token_count: 1,
                sequence_count: 1,
                part_count: 0,
                payload_bytes: 0,
                frontier_identity: Default::default(),
                parts: Default::default(),
            },
            payload: Vec::new(),
        },
        batch_size: 1,
        batch_wait_ms: 0.0,
        elapsed_ms: 0.0,
        runtime_lock_wait_ms: 0.0,
        runtime_lock_hold_ms: 0.0,
        session_alignment: None,
    };

    // Case 1: lookahead continuation fails after the collector returned Stop.
    let (commands, receiver) = std_mpsc::sync_channel(4);
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: 8,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(None),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
            step_cost: None,
        }),
    };
    let (queued_next2_tx, queued_next2_rx) = std_mpsc::channel();
    let driver = thread::spawn(move || {
        let SchedulerCommand::ExecuteIteration(req) = receiver.recv().unwrap() else {
            panic!("expected ExecuteIteration");
        };
        let next_1 = req
            .reply
            .send_and_advance(
                req.session_id,
                req.sampling,
                req.step_meta,
                req.deadline,
                req.cancellation,
                outcome(11),
                false,
            )
            .expect("first step should advance");
        let next_2 = next_1
            .reply
            .send_and_advance(
                next_1.session_id,
                next_1.sampling,
                next_1.step_meta,
                next_1.deadline,
                next_1.cancellation,
                outcome(12),
                false,
            )
            .expect("second step should advance");
        queued_next2_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !next_2.reply.is_stopped() {
            assert!(Instant::now() < deadline, "stream stop flag was never set");
            thread::yield_now();
        }
        next_2
            .reply
            .send(Err(InferenceError::backend("lookahead failure after stop")));
    });

    let mut delivered = Vec::new();
    let undelivered = scheduler
        .execute_decode_stream(
            DirectDecodeStreamRequest {
                session_id: "stop-then-lookahead-error",
                initial_token: 10,
                max_steps: 4,
                sampling: None,
                ignore_eos: false,
                step_meta: StepRequestMeta::default(),
                cancellation: None,
                before_execute: None,
            },
            |step| {
                delivered.push(step.predicted);
                queued_next2_rx.recv().unwrap();
                Ok(TokenControl::Stop)
            },
        )
        .expect("lookahead failure after accepted Stop must not fail the completed response");
    assert_eq!(delivered, vec![11]);
    assert_eq!(undelivered, vec![12]);
    driver.join().unwrap();

    // Before Stop, a live cancellation takes precedence over the worker error.
    for cancel in [false, true] {
        let (commands, receiver) = std_mpsc::sync_channel(4);
        let scheduler = IterationScheduler {
            shared: Arc::new(IterationSchedulerShared {
                commands,
                max_direct_iteration_tokens: 8,
                uses_step_planner: false,
                shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
                shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
                adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
                direct_sessions: Arc::default(),
                off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
                owner_count: AtomicUsize::new(1),
                worker: Mutex::new(None),
                shutdown_flush: Arc::default(),
                shutdown_deadline: Arc::default(),
                drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
                step_cost: None,
            }),
        };
        let cancellation = skippy_inference_api::CancellationToken::new();
        let worker_cancellation = cancellation.clone();
        let driver = thread::spawn(move || {
            let SchedulerCommand::ExecuteIteration(req) = receiver.recv().unwrap() else {
                panic!("expected ExecuteIteration");
            };
            let next_1 = req
                .reply
                .send_and_advance(
                    req.session_id,
                    req.sampling,
                    req.step_meta,
                    req.deadline,
                    req.cancellation,
                    outcome(21),
                    false,
                )
                .expect("first step should advance");
            if cancel {
                worker_cancellation.cancel();
            }
            next_1
                .reply
                .send(Err(InferenceError::backend("error before stop")));
        });
        let err = scheduler
            .execute_decode_stream(
                DirectDecodeStreamRequest {
                    session_id: "error-before-stop",
                    initial_token: 20,
                    max_steps: 4,
                    sampling: None,
                    ignore_eos: false,
                    step_meta: StepRequestMeta::default(),
                    cancellation: Some(&cancellation),
                    before_execute: None,
                },
                |_| Ok(TokenControl::Continue),
            )
            .expect_err("error before Stop must propagate");
        if cancel {
            assert_eq!(
                err.kind(),
                skippy_inference_api::InferenceErrorKind::Cancelled
            );
        } else {
            assert!(err.to_string().contains("error before stop"));
        }
        driver.join().unwrap();
    }
}
#[derive(Default)]
struct RecordingFlushObserver(Mutex<Vec<crate::kv_integration::KvLifecycleEvent>>);

impl crate::kv_integration::KvLifecycleObserver for RecordingFlushObserver {
    fn observe(&self, event: crate::kv_integration::KvLifecycleEvent) {
        self.0.lock().unwrap().push(event);
    }
}

fn bounded_shutdown_flush(
    budget_bytes: u64,
    timeout_ms: u64,
) -> skippy_protocol::ShutdownFlushPolicy {
    skippy_protocol::ShutdownFlushPolicy::Bounded {
        budget_bytes: std::num::NonZeroU64::new(budget_bytes).unwrap(),
        timeout_ms: std::num::NonZeroU64::new(timeout_ms).unwrap(),
    }
}

/// A resident-prefix stage over a temporary durable tier, with every
/// condition the shutdown flush needs met and no prefix recorded yet.
fn flush_integration(
    root: &std::path::Path,
    observer: Arc<RecordingFlushObserver>,
) -> Option<Arc<KvStageIntegration>> {
    use skippy_protocol::{StageKvCacheConfig, StageKvCacheMode};
    let manager =
        skippy_cache::L3CacheManager::acquire(root, skippy_cache::StoreLimits::new(1 << 30, 0))
            .unwrap();
    let config = StageConfig {
        source_model_sha256: Some("0".repeat(64)),
        kv_cache: Some(StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 64,
            max_bytes: 0,
            l2_max_bytes: 128,
            l1_checkpoint_max_bytes: None,
            exact_max_bytes: None,
            codec: Default::default(),
            min_tokens: 1,
            shared_prefix_stride_tokens: 128,
            shared_prefix_record_limit: 2,
            prefill_admission: Default::default(),
            retention: Default::default(),
            persistence: Some(skippy_protocol::CachePersistencePolicy {
                shutdown_flush: bounded_shutdown_flush(1 << 30, 5_000),
                ..Default::default()
            }),
        }),
        ..StageConfig::default()
    };
    KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(skippy_runtime::ModelStateKind::Hybrid),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident: true,
            resident_attention: true,
            resident_checkpoint: true,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager),
        Some(observer),
    )
    .unwrap()
    .map(Arc::new)
}

fn shutdown_flush_events(
    observer: &RecordingFlushObserver,
) -> Vec<crate::kv_integration::KvLifecycleEvent> {
    observer
        .0
        .lock()
        .unwrap()
        .iter()
        .filter(|event| {
            matches!(
                event,
                crate::kv_integration::KvLifecycleEvent::ShutdownFlush { .. }
            )
        })
        .copied()
        .collect()
}

#[test]
fn shutdown_runs_the_prefix_flush_once_and_reports_it() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingFlushObserver::default());
    let Some(kv) = flush_integration(root.path(), observer.clone()) else {
        panic!("a resident-prefix stage over an L3 manager enables the shutdown flush");
    };
    assert!(kv.shutdown_flush_limits().is_some());
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: Arc::default(),
            runtime: Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1))),
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::new(Mutex::new(Some(kv))),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
        .run();
    });
    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
    let events = shutdown_flush_events(&observer);
    assert_eq!(events.len(), 1, "one flush per shutdown: {events:?}");
    assert!(matches!(
        events[0],
        crate::kv_integration::KvLifecycleEvent::ShutdownFlush {
            captured: 0,
            skipped_durable: 0,
            skipped_min_tokens: 0,
            skipped_budget: 0,
            failed: 0,
            bytes: 0,
            ..
        }
    ));

    // The stop is idempotent: a second begin on the same worker keeps nothing
    // to flush and emits nothing more.
    let observer = Arc::new(RecordingFlushObserver::default());
    let root = tempfile::tempdir().unwrap();
    let kv = flush_integration(root.path(), observer.clone()).unwrap();
    let (_commands, receiver) = std_mpsc::sync_channel(8);
    let mut worker = SchedulerWorker {
        compute_meter: Arc::default(),
        runtime: Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1))),
        scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 1,
        direct_group_batch_size: 1,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        max_commands_per_turn: 8,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 0,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 0,
        direct_wave_full: false,
        telemetry: None,
        last_served_direct: false,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
        projection_scratch: Vec::new(),
        projection_tokens_scratch: Vec::new(),
        shutdown_flush: Arc::new(Mutex::new(Some(kv))),
        shutdown_deadline: Arc::default(),
        stopping: false,
    };
    worker.begin_shutdown();
    worker.begin_shutdown();
    assert_eq!(shutdown_flush_events(&observer).len(), 1);
    assert!(worker.stopping);
}

/// A stop publishes one deadline before it does any work: the scheduler
/// handle's waits and the integration's durable-writer drain are both bounded
/// by what remains of that deadline.
#[test]
fn a_stop_publishes_one_deadline_for_the_flush_the_drain_and_the_join() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingFlushObserver::default());
    let Some(kv) = flush_integration(root.path(), observer.clone()) else {
        panic!("a resident-prefix stage over an L3 manager enables the shutdown flush");
    };
    let deadline: Arc<ShutdownSync> = Arc::default();
    let worker_deadline = Arc::clone(&deadline);
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let began = Instant::now();
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: Arc::default(),
            runtime: Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1))),
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::new(Mutex::new(Some(kv))),
            shutdown_deadline: worker_deadline,
            stopping: false,
        }
        .run();
    });
    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
    let timeout = Duration::from_millis(5_000);
    let published = deadline
        .deadline()
        .expect("a stop with a flush publishes its deadline");
    assert!(
        published >= began + timeout && published <= Instant::now() + timeout,
        "the deadline is the flush's timeout from the moment the stop began: {published:?}"
    );
    assert_eq!(shutdown_flush_events(&observer).len(), 1);
}

#[test]
fn the_join_ends_at_the_published_deadline_when_it_is_sooner() {
    let config = StageConfig::default();
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let telemetry = Telemetry::new(
        None,
        1,
        config.clone(),
        crate::telemetry::TelemetryLevel::Off,
    );
    let scheduler = IterationScheduler::new(runtime, &config, 8, true, None, telemetry).unwrap();
    let outer = Instant::now() + Duration::from_secs(30);
    assert_eq!(
        scheduler.stop_deadline(outer),
        outer,
        "without a published deadline the caller's bound stands"
    );
    let published = Instant::now() + Duration::from_secs(5);
    scheduler
        .shared
        .shutdown_deadline
        .publish_deadline(published);
    assert_eq!(
        scheduler.stop_deadline(outer),
        published,
        "the flush's deadline ends the wait when it is sooner"
    );
    let tighter = published - Duration::from_secs(1);
    assert_eq!(
        scheduler.stop_deadline(tighter),
        tighter,
        "a tighter caller's bound still wins"
    );
    assert!(scheduler.shutdown_and_join(Duration::from_secs(5)));
}

#[test]
fn a_stage_without_the_flush_configured_stops_without_a_flush_event() {
    let observer = Arc::new(RecordingFlushObserver::default());
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let worker_commands = commands.clone();
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: Arc::default(),
            runtime: Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1))),
            scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 1,
            direct_group_batch_size: 1,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
        .run();
    });
    commands.send(SchedulerCommand::Shutdown).unwrap();
    drop(commands);
    drop(worker_commands);
    worker.join().unwrap();
    assert!(shutdown_flush_events(&observer).is_empty());
}

#[test]
fn drop_with_stalled_worker_and_full_command_queue_detaches_within_deadline() {
    let (commands, _receiver) = std_mpsc::sync_channel(1);
    commands.send(SchedulerCommand::Shutdown).unwrap();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let worker_release = Arc::clone(&release);
    let exited = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_exited = Arc::clone(&exited);
    let shutdown_deadline = Arc::new(ShutdownSync::default());
    let worker_shutdown = Arc::clone(&shutdown_deadline);
    let worker = thread::spawn(move || {
        let _exit_guard = WorkerExitGuard(worker_shutdown);
        let (lock, cvar) = &*worker_release;
        let guard = lock.lock().unwrap();
        let _guard = cvar.wait_while(guard, |done| !*done).unwrap();
        worker_exited.store(true, Ordering::Release);
    });
    let scheduler = IterationScheduler {
        shared: Arc::new(IterationSchedulerShared {
            commands,
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            uses_step_planner: false,
            shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
            shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
            adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
            direct_sessions: Arc::default(),
            off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
            owner_count: AtomicUsize::new(1),
            worker: Mutex::new(Some(worker)),
            shutdown_flush: Arc::default(),
            shutdown_deadline,
            drop_shutdown_timeout: Duration::from_millis(50),
            step_cost: None,
        }),
    };

    let started = Instant::now();
    drop(scheduler);
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "Drop must detach after its finite timeout instead of blocking on a full queue or missing shutdown_deadline: {elapsed:?}"
    );

    let (lock, cvar) = &*release;
    *lock.lock().unwrap() = true;
    cvar.notify_all();
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while !exited.load(Ordering::Acquire) {
        assert!(
            Instant::now() < wait_deadline,
            "detached worker did not exit"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn begin_shutdown_bounds_runtime_lock_wait_to_deadline() {
    use skippy_protocol::{StageKvCacheConfig, StageKvCacheMode};
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingFlushObserver::default());
    let manager = skippy_cache::L3CacheManager::acquire(
        root.path(),
        skippy_cache::StoreLimits::new(1 << 30, 0),
    )
    .unwrap();
    let config = StageConfig {
        source_model_sha256: Some("0".repeat(64)),
        kv_cache: Some(StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 64,
            max_bytes: 0,
            l2_max_bytes: 128,
            l1_checkpoint_max_bytes: None,
            exact_max_bytes: None,
            codec: Default::default(),
            min_tokens: 1,
            shared_prefix_stride_tokens: 128,
            shared_prefix_record_limit: 2,
            prefill_admission: Default::default(),
            retention: Default::default(),
            persistence: Some(skippy_protocol::CachePersistencePolicy {
                shutdown_flush: bounded_shutdown_flush(1 << 20, 30),
                ..Default::default()
            }),
        }),
        ..StageConfig::default()
    };
    let kv = Arc::new(
        KvStageIntegration::from_loaded_model_with_l3_manager(
            &config,
            Some(skippy_runtime::ModelStateKind::Hybrid),
            Some(skippy_runtime::MemoryCacheCapabilities {
                resident: true,
                resident_attention: true,
                resident_checkpoint: true,
                kv_recurrent: true,
                full_state: true,
            }),
            Some(manager),
            Some(observer.clone()),
        )
        .unwrap()
        .expect("resident hybrid stage with L3 builds integration"),
    );
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let _held = runtime.lock().unwrap();
    let (_commands, receiver) = std_mpsc::sync_channel(8);
    let mut worker = SchedulerWorker {
        compute_meter: Arc::default(),
        runtime: Arc::clone(&runtime),
        scheduler: Scheduler::new(build_scheduler_config(1, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::with_moe_saturation_rows(0),
        max_verify_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 1,
        direct_group_batch_size: 1,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        max_commands_per_turn: 8,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 0,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 0,
        direct_wave_full: false,
        telemetry: None,
        last_served_direct: false,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
        projection_scratch: Vec::new(),
        projection_tokens_scratch: Vec::new(),
        shutdown_flush: Arc::new(Mutex::new(Some(kv))),
        shutdown_deadline: Arc::default(),
        stopping: false,
    };

    let started = Instant::now();
    worker.begin_shutdown();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "begin_shutdown must not block indefinitely on runtime lock past deadline: {elapsed:?}"
    );
    assert_eq!(shutdown_flush_events(&observer).len(), 1);
}
