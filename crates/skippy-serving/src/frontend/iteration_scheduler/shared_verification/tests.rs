use super::*;

#[test]
fn sharing_is_default_and_explicit_zero_retains_independent_verification() {
    for setting in [None, Some(""), Some("1")] {
        assert!(enabled_by(setting));
    }
    assert!(!enabled_by(Some("0")));
}

pub(in crate::frontend::iteration_scheduler) fn operation(
    id: &str,
    width: usize,
) -> VerificationOperation {
    VerificationOperation {
        request: RuntimeVerificationRequest {
            session_id: id.to_string(),
            token_ids: vec![1; width],
            sampling: None,
            base_position: 0,
        },
        pending_projection: None,
        wave_lease: None,
        cancellation: None,
        complete: Box::new(|_, _, _, _| Box::new(|| {})),
    }
}

pub(in crate::frontend::iteration_scheduler) fn worker() -> SchedulerWorker {
    let (_commands, receiver) = std_mpsc::channel();
    SchedulerWorker {
        compute_meter: Arc::default(),
        runtime: Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4))),
        scheduler: Scheduler::new(build_scheduler_config(4, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VecDeque::new(),
        drafts: VecDeque::new(),
        deferred_commands: VecDeque::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: 512,
        skipped_singleton_verify: false,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands: receiver,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 4,
        direct_group_batch_size: 4,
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
}

#[test]
fn equal_width_selection_respects_budget_and_handles_empty_head() {
    let mut queue = VecDeque::from([operation("a", 7), operation("b", 7), operation("c", 7)]);
    let (batch, skipped) = take_batch(&mut queue, 4, 14, true);
    assert!(!skipped);
    assert_eq!(batch.len(), 2);
    assert_eq!(queue.front().unwrap().request.session_id, "c");

    let mut queue = VecDeque::from([operation("empty", 0), operation("a", 7)]);
    let (batch, skipped) = take_batch(&mut queue, 4, 14, true);
    assert!(!skipped);
    assert_eq!(batch.len(), 1);
}

#[test]
fn singleton_head_skips_once_for_matching_width_batch_without_starvation() {
    let mut queue = VecDeque::from([
        operation("head", 3),
        operation("b", 5),
        operation("head", 5),
        operation("c", 5),
    ]);
    let (first_batch, skipped) = take_batch(&mut queue, 4, 32, true);
    assert!(skipped);
    assert_eq!(
        first_batch
            .iter()
            .map(|op| op.request.session_id.as_str())
            .collect::<Vec<_>>(),
        ["b", "c"]
    );
    assert_eq!(
        queue
            .iter()
            .map(|op| (op.request.session_id.as_str(), op.request.token_ids.len()))
            .collect::<Vec<_>>(),
        [("head", 3), ("head", 5)]
    );

    let (second_batch, skipped_again) = take_batch(&mut queue, 4, 32, !skipped);
    assert!(!skipped_again);
    assert_eq!(second_batch.len(), 1);
    assert_eq!(second_batch[0].request.session_id, "head");
    assert_eq!(second_batch[0].request.token_ids.len(), 3);
}

#[test]
fn cancelled_and_stale_windows_never_activate_a_runtime_lane() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    let mut cancelled = operation("cancelled", 4);
    let cancellation = skippy_inference_api::CancellationToken::new();
    cancellation.cancel();
    cancelled.cancellation = Some(cancellation);
    let sender = send.clone();
    cancelled.complete = Box::new(move |_, result, _, _| {
        let failed = result.is_err();
        Box::new(move || sender.send(failed).unwrap())
    });
    let mut stale = operation("stale", 4);
    stale.complete = Box::new(move |_, result, _, _| {
        let is_none = matches!(result, Ok(None));
        Box::new(move || send.send(is_none).unwrap())
    });
    worker.verifications.extend([cancelled, stale]);
    worker.run_verification_batch();
    assert!(receive.recv().unwrap());
    assert!(receive.recv().unwrap());
    assert_eq!(lock_runtime(&worker.runtime).active_session_count(), 0);
}

#[test]
fn runtime_mutation_is_a_barrier_after_queued_verification() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    let mut stale = operation("stale", 4);
    let sender = send.clone();
    stale.complete = Box::new(move |_, _, _, _| Box::new(move || sender.send("verify").unwrap()));
    worker.verifications.push_back(stale);
    worker.handle_command(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label: "dflash-propose",
        control: None,
        fail: None,
        run: Box::new(move |_| {
            send.send("repair").unwrap();
            RuntimeOperationMetrics::from_compute(Duration::ZERO)
        }),
    }));
    assert_eq!(
        [receive.recv().unwrap(), receive.recv().unwrap()],
        ["verify", "repair"]
    );
}

#[test]
fn shutdown_completes_waiting_verification_with_an_error() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    let mut operation = operation("waiting", 4);
    operation.complete = Box::new(move |_, result, _, _| {
        let failed = result.is_err();
        Box::new(move || send.send(failed).unwrap())
    });
    worker.verifications.push_back(operation);
    worker.fail_all(InferenceError::backend("stopped"));
    assert!(receive.recv().unwrap());
    assert!(worker.verifications.is_empty());
}

#[test]
fn verify_gather_plan_uses_two_wave_cohorts_and_eta_for_off_primary_drafts() {
    let mut worker = worker();
    let _s1 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s2 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s3 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s4 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    worker.verifications.push_back(operation("lane-1", 3));

    let in_band = worker.verify_gather_plan();
    assert_eq!(in_band.verify_target.get(), 4);
    assert_eq!(in_band.overlap_waves.get(), 1);

    let _op1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op2 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _d1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimaryDrafting);
    worker.direct_sessions.set_off_primary_telemetry(Some(
        skippy_runtime::OffPrimaryTelemetry::new(Arc::new(|| {
            Some(skippy_scheduler::OffPrimaryQueueEta {
                earliest_remaining: Some(Duration::from_millis(2)),
                ..Default::default()
            })
        })),
    ));

    let off_primary_waiting = worker.verify_gather_plan();
    assert_eq!(off_primary_waiting.verify_target.get(), 2);
    assert_eq!(off_primary_waiting.overlap_waves.get(), 2);
    assert!(off_primary_waiting.gather_window >= Duration::from_millis(2));
    assert!(off_primary_waiting.gather_window <= DEFAULT_OFF_PRIMARY_GATHER_CAP);

    worker.verifications.push_back(operation("lane-2", 3));
    let off_primary_ready = worker.verify_gather_plan();
    assert_eq!(off_primary_ready.verify_target.get(), 2);
    assert_eq!(off_primary_ready.gather_window, Duration::ZERO);
}

#[test]
fn repairs_on_other_lanes_do_not_flush_waiting_verification() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    let mut waiting = operation("a", 4);
    let sender = send.clone();
    waiting.complete =
        Box::new(move |_, _, _, _| Box::new(move || sender.send("verify-a").unwrap()));
    worker.verifications.push_back(waiting);
    let sender = send.clone();
    worker.handle_command(SchedulerCommand::ExecuteLaneRuntime(
        "b".to_string(),
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "repair-b",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                sender.send("repair-b").unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        },
    ));
    assert_eq!(receive.recv().unwrap(), "repair-b");
    assert_eq!(worker.verifications.len(), 1);
    worker.handle_command(SchedulerCommand::ExecuteLaneRuntime(
        "a".to_string(),
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "repair-a",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                send.send("repair-a").unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        },
    ));
    assert_eq!(
        [receive.recv().unwrap(), receive.recv().unwrap()],
        ["verify-a", "repair-a"]
    );
}

#[test]
fn drained_verification_queue_does_not_consume_the_next_command() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    let _guards = [
        DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating),
        DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating),
    ];
    let cancellation = skippy_inference_api::CancellationToken::new();
    let mut stale = operation("stale", 4);
    stale.cancellation = Some(cancellation.clone());
    worker.verifications.push_back(stale);
    send.send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Draft,
        label: "cancel-stale",
        control: None,
        fail: None,
        run: Box::new(move |_| {
            cancellation.cancel();
            RuntimeOperationMetrics::from_compute(Duration::ZERO)
        }),
    }))
    .unwrap();
    send.send(SchedulerCommand::Shutdown).unwrap();
    assert!(worker.coalesce_verifications());
    assert!(worker.verifications.is_empty());
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::Shutdown)
    ));
}

#[test]
fn draft_kind_does_not_depend_on_the_diagnostic_label() {
    let mut worker = worker();
    worker.verifications.push_back(operation("pending", 4));
    let (mut draft, _result) = runtime_operation("renamed-diagnostic", |_| Ok(()));
    draft.kind = RuntimeOperationKind::Draft;
    worker.handle_command(SchedulerCommand::ExecuteRuntime(draft));
    assert_eq!(worker.verifications.len(), 1);
}

#[test]
fn verification_coalesce_ignores_non_speculative_active_runtime_sessions() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    worker.active_runtime_sessions = 4;
    let _single_spec = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    worker.verifications.push_back(operation("only-spec", 4));
    send.send(SchedulerCommand::Shutdown).unwrap();
    assert!(worker.coalesce_verifications());
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::Shutdown)
    ));
}

#[test]
fn shared_verification_timing_isolates_each_lanes_finish_duration() {
    let now = Instant::now();
    let timing = VerificationTiming {
        lock_started: now,
        hold_started: now,
        verify_share_ms: 2.5,
        head_project_share_ms: 0.0,
        overlap_waves: None,
    };
    let (reply_fast, rx_fast) = std_mpsc::sync_channel(1);
    let (reply_slow, rx_slow) = std_mpsc::sync_channel(1);
    let make_op =
        |reply: std_mpsc::SyncSender<SchedulerRuntimeOutcome<()>>, sleep: Duration| -> Completion {
            Box::new(
                move |_runtime: Option<&mut RuntimeState>,
                      _verified: Verified,
                      timing: VerificationTiming,
                      _lease: Option<super::direct_sessions::ConsumedWaveLease>| {
                    let finish_started = Instant::now();
                    if !sleep.is_zero() {
                        std::thread::sleep(sleep);
                    }
                    let own_finish_ms = finish_started.elapsed().as_secs_f64() * 1000.0;
                    let outcome = SchedulerRuntimeOutcome {
                        value: (),
                        queue_wait_ms: 0.0,
                        runtime_lock_wait_ms: 0.0,
                        runtime_lock_hold_ms: timing.verify_share_ms + own_finish_ms,
                    };
                    Box::new(move || {
                        let _ = reply.send(outcome);
                    })
                },
            )
        };
    let slow = make_op(reply_slow, Duration::from_millis(8));
    let fast = make_op(reply_fast, Duration::ZERO);
    slow(None, Ok(None), timing, None)();
    fast(None, Ok(None), timing, None)();
    let slow_outcome = rx_slow.recv().unwrap();
    let fast_outcome = rx_fast.recv().unwrap();
    assert!(slow_outcome.runtime_lock_hold_ms >= 9.0);
    assert!(fast_outcome.runtime_lock_hold_ms < 6.0);
}

#[test]
fn shared_verification_telemetry_is_not_emitted_when_batch_does_not_succeed() {
    let config = StageConfig {
        run_id: "verify-telemetry-test".to_string(),
        topology_id: "verify-telemetry-test".to_string(),
        model_id: "verify-telemetry-test".to_string(),
        ..StageConfig::default()
    };
    let (telemetry, events) = Telemetry::captured(config, crate::telemetry::TelemetryLevel::Debug);
    let mut worker = worker();
    worker.telemetry = Some(telemetry);
    worker
        .verifications
        .extend([operation("a", 4), operation("b", 4)]);
    worker.run_verification_batch();
    let emitted: Vec<_> = events.try_iter().collect();
    assert!(
        !emitted
            .iter()
            .any(|event| event.event == "stage.shared_verification"),
        "shared verification telemetry must not be emitted without a successful shared forward"
    );
}

#[test]
fn coalesce_verifications_expands_wait_when_eta_transitions_none_to_some() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    let _s1 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s2 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s3 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s4 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _op1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op2 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op3 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op4 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _d1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimaryDrafting);
    let eta_ready = Arc::new(AtomicBool::new(false));
    let eta_probe = Arc::clone(&eta_ready);
    worker.direct_sessions.set_off_primary_telemetry(Some(
        skippy_runtime::OffPrimaryTelemetry::new(Arc::new(move || {
            eta_probe
                .load(Ordering::Acquire)
                .then(|| skippy_scheduler::OffPrimaryQueueEta {
                    earliest_remaining: Some(Duration::from_millis(4)),
                    ..Default::default()
                })
        })),
    ));
    worker.verifications.push_back(operation("lane-1", 4));
    let initial_plan = worker.verify_gather_plan();
    assert!(initial_plan.verify_target.get() >= 2);
    assert!(
        !initial_plan.gather_window.is_zero()
            && initial_plan.gather_window <= Duration::from_millis(1)
    );
    let eta_flip = Arc::clone(&eta_ready);
    send.send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Draft,
        label: "flip-off-primary-eta",
        control: None,
        fail: None,
        run: Box::new(move |_| {
            eta_flip.store(true, Ordering::Release);
            RuntimeOperationMetrics::from_compute(Duration::ZERO)
        }),
    }))
    .unwrap();

    let started = Instant::now();
    assert!(worker.coalesce_verifications());
    let elapsed = started.elapsed();

    assert!(eta_ready.load(Ordering::Acquire));
    assert!(worker.verify_gather_plan().gather_window >= Duration::from_millis(4));
    assert!(
        elapsed >= Duration::from_millis(3),
        "expected coalesce wait to expand after ETA transitioned to 4ms, elapsed={elapsed:?}"
    );
}

#[test]
fn yield_to_direct_predicate_triggers_for_cache_runtime_or_requests_under_verifications() {
    let mut worker = worker();
    let _op = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    worker.verifications.push_back(operation("lane-1", 4));

    assert!(!worker.should_yield_speculative_to_work_turn(false));
    assert!(!worker.should_yield_speculative_to_work_turn(true));

    worker.cache_runtime_queue.enqueue_with_policy(
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "cache-restore",
            control: None,
            fail: None,
            run: Box::new(|_| RuntimeOperationMetrics::from_compute(Duration::ZERO)),
        },
        skippy_scheduler::CacheAffinity::default(),
        Arc::from([1, 2, 3]),
        0,
        CacheSchedulingPolicy::Cooperative,
        None,
    );
    assert!(!worker.should_yield_speculative_to_work_turn(false));
    assert!(worker.should_yield_speculative_to_work_turn(true));

    worker.direct_wave_full = true;
    worker.cache_wave_sessions = worker.max_direct_batch_size;
    assert!(worker.should_defer_cache_runtime());
    assert!(!worker.should_yield_speculative_to_work_turn(true));

    worker.cache_runtime_queue.clear();
    let (reply, _events) = std_mpsc::channel();
    worker.requests.insert(
        "req-1".to_string(),
        RequestState {
            reply,
            pending_controls: VecDeque::new(),
            sampling: None,
            chat_sampling_metadata: None,
            prompt_token_count: 8,
            runtime_configured: false,
            retain_runtime: false,
        },
    );
    assert!(!worker.should_yield_speculative_to_work_turn(false));
    assert!(worker.should_yield_speculative_to_work_turn(true));
}

#[test]
fn width_aware_gather_excludes_queued_incompatible_lanes_from_cohort_target() {
    let mut worker = worker();
    let _s1 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s2 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _op1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op2 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    worker.verifications.push_back(operation("lane-w3", 3));
    worker.verifications.push_back(operation("lane-w5", 5));

    let (plan, ready) = worker.verify_gather_plan_with_ready();
    assert_eq!(ready, 1);
    assert_eq!(plan.verify_target.get(), 1);
    assert_eq!(plan.gather_window, Duration::ZERO);
}

#[test]
fn off_primary_peer_exited_wakes_parked_gather_before_timeout() {
    use crate::frontend::iteration_scheduler::direct_sessions::OffPrimaryWaveLease;
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut worker = worker();
    let (send, receive) = std_mpsc::sync_channel(4);
    worker.commands = receive;
    let _s1 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s2 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s3 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s4 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _op1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op2 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op3 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op4 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    worker.direct_sessions.set_off_primary_telemetry(Some(
        skippy_runtime::OffPrimaryTelemetry::new(Arc::new(|| {
            Some(skippy_scheduler::OffPrimaryQueueEta {
                earliest_remaining: Some(Duration::from_millis(8)),
                ..Default::default()
            })
        })),
    ));
    let lease = OffPrimaryWaveLease::mint(&worker.direct_sessions, send);
    worker.verifications.push_back(operation("lane-1", 3));
    assert_eq!(worker.verify_gather_plan().verify_target.get(), 2);

    let sessions = Arc::clone(&worker.direct_sessions);
    let exited = Arc::new(AtomicBool::new(false));
    let exited_flag = Arc::clone(&exited);
    let peer = std::thread::spawn(move || {
        let park_deadline = Instant::now() + Duration::from_secs(1);
        while !sessions.is_gather_parked() && Instant::now() < park_deadline {
            std::thread::yield_now();
        }
        assert!(sessions.is_gather_parked(), "gather should have parked");
        drop(lease);
        exited_flag.store(true, Ordering::Release);
    });

    let started = Instant::now();
    assert!(worker.coalesce_verifications());
    let elapsed = started.elapsed();
    peer.join().unwrap();

    assert!(exited.load(Ordering::Acquire));
    assert!(!worker.direct_sessions.is_gather_parked());
    assert!(
        elapsed < Duration::from_millis(6),
        "expected OffPrimaryPeerExited to wake gather before 8ms timeout, elapsed={elapsed:?}"
    );
}

#[test]
fn deferred_execute_runtime_runs_after_prior_verify_and_before_later_verify() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    let _s1 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s2 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s3 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _s4 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _op1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op2 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op3 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _op4 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let _d1 = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimaryDrafting);
    worker.direct_sessions.set_off_primary_telemetry(Some(
        skippy_runtime::OffPrimaryTelemetry::new(Arc::new(|| {
            Some(skippy_scheduler::OffPrimaryQueueEta {
                earliest_remaining: Some(Duration::from_millis(5)),
                ..Default::default()
            })
        })),
    ));
    worker.verifications.push_back(operation("lane-1", 4));

    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let order_m = Arc::clone(&order);
    let order_l = Arc::clone(&order);
    let order_v2 = Arc::clone(&order);

    send.send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label: "control-query",
        control: None,
        fail: None,
        run: Box::new(move |_| {
            order_m.lock().unwrap().push("mutation");
            RuntimeOperationMetrics::from_compute(Duration::ZERO)
        }),
    }))
    .unwrap();
    send.send(SchedulerCommand::ExecuteLaneRuntime(
        "lane-1".to_string(),
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "lane-control",
            control: None,
            fail: None,
            run: Box::new(move |_| {
                order_l.lock().unwrap().push("lane-mutation");
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        },
    ))
    .unwrap();
    let mut v2 = operation("lane-2", 4);
    v2.complete = Box::new(move |_, _, _, _| {
        Box::new(move || {
            order_v2.lock().unwrap().push("verify-2");
        })
    });
    send.send(SchedulerCommand::Verify(v2)).unwrap();

    assert!(worker.coalesce_verifications());
    assert_eq!(worker.verifications.len(), 1);
    assert_eq!(worker.deferred_commands.len(), 3);
    assert!(order.lock().unwrap().is_empty());

    worker.run_verification_batch();
    assert!(worker.verifications.is_empty());
    worker.drain_deferred_commands();
    assert!(worker.deferred_commands.is_empty());
    assert_eq!(
        order.lock().unwrap().as_slice(),
        &["mutation", "lane-mutation"]
    );
    assert_eq!(worker.verifications.len(), 1);
    worker.run_verification_batch();
    assert_eq!(
        order.lock().unwrap().as_slice(),
        &["mutation", "lane-mutation", "verify-2"]
    );
}

#[test]
fn verification_reply_runs_after_runtime_state_unlock() {
    let mut worker = worker();
    let runtime = Arc::clone(&worker.runtime);
    let (tx, rx) = std_mpsc::channel();
    let mut op = operation("lane-1", 4);
    op.complete = Box::new(move |_, _, _, _| {
        let rt = Arc::clone(&runtime);
        Box::new(move || {
            let unlocked = rt.try_lock().is_ok();
            tx.send(unlocked).unwrap();
        })
    });
    worker.verifications.push_back(op);
    worker.run_verification_batch();
    assert!(
        rx.recv().unwrap(),
        "verification reply must execute after RuntimeState mutex is dropped"
    );
}

#[test]
fn coalesce_verifications_does_not_reorder_commands_past_deferred_mutations_and_fail_all_replies() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    let _g1 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    let _g2 = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    worker.verifications.push_back(operation("lane-1", 4));

    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let order_m = Arc::clone(&order);
    send.send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label: "deferred-mutation",
        control: None,
        fail: None,
        run: Box::new(move |_| {
            order_m.lock().unwrap().push("mutation");
            RuntimeOperationMetrics::from_compute(Duration::ZERO)
        }),
    }))
    .unwrap();
    let order_d = Arc::clone(&order);
    send.send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Draft,
        label: "following-command",
        control: None,
        fail: None,
        run: Box::new(move |_| {
            order_d.lock().unwrap().push("draft-op");
            RuntimeOperationMetrics::from_compute(Duration::ZERO)
        }),
    }))
    .unwrap();

    // Ordering-sensitive command behind a deferred mutation breaks coalescing
    // instead of executing ahead of the deferred mutation.
    assert!(worker.coalesce_verifications());
    assert_eq!(worker.deferred_commands.len(), 2);
    assert!(order.lock().unwrap().is_empty());

    worker.run_verification_batch();
    worker.drain_deferred_commands();
    assert_eq!(order.lock().unwrap().as_slice(), &["mutation", "draft-op"]);

    // fail_all fails every deferred command instead of silently dropping them.
    let (op, rx) = runtime_operation("deferred-fail", |_| Ok(()));
    worker
        .deferred_commands
        .push_back(SchedulerCommand::ExecuteRuntime(op));
    let (lane_op, lane_rx) = runtime_operation("deferred-lane-fail", |_| Ok(()));
    worker
        .deferred_commands
        .push_back(SchedulerCommand::ExecuteLaneRuntime(
            "lane-1".to_string(),
            lane_op,
        ));
    worker.fail_all(InferenceError::backend("worker failed"));
    assert!(worker.deferred_commands.is_empty());
    let err1 = rx.recv().expect("deferred mutation must receive error");
    assert!(err1.is_err());
    assert!(err1.unwrap_err().to_string().contains("worker failed"));
    let err2 = lane_rx
        .recv()
        .expect("deferred lane mutation must receive error");
    assert!(err2.is_err());
    assert!(err2.unwrap_err().to_string().contains("worker failed"));
}

#[test]
fn capture_engine_facts_populates_off_primary_eta_when_idle_between_waves() {
    let mut worker = worker();
    let runtime = worker.runtime.lock().unwrap();
    worker.direct_sessions.set_off_primary_telemetry(Some(
        skippy_runtime::OffPrimaryTelemetry::new(Arc::new(|| {
            Some(skippy_scheduler::OffPrimaryQueueEta {
                earliest_remaining: Some(Duration::from_millis(7)),
                ewma_service_time: Some(Duration::from_millis(5)),
                ..Default::default()
            })
        })),
    ));

    let idle_facts = worker.capture_engine_facts(&runtime);
    assert!(!idle_facts.off_primary_cycling);
    assert_eq!(idle_facts.next_verify_wave_eta, None);

    let _cycling = DirectSession::enter(&worker.direct_sessions, DirectRole::OffPrimarySpeculating);
    let cycling_facts = worker.capture_engine_facts(&runtime);
    assert!(cycling_facts.off_primary_cycling);
    assert_eq!(
        cycling_facts.next_verify_wave_eta,
        Some(Duration::from_millis(7))
    );

    worker.verifications.push_back(operation("lane-1", 4));
    let waiting_facts = worker.capture_engine_facts(&runtime);
    assert!(waiting_facts.off_primary_cycling);
    assert_eq!(waiting_facts.next_verify_wave_eta, Some(Duration::ZERO));
}

#[test]
fn off_primary_wave_lease_never_dips_across_verify_commit_to_next_prepare() {
    use super::super::direct_sessions::OffPrimaryWaveLease;

    let mut worker = worker();
    let (send, _receive) = std_mpsc::sync_channel(4);
    let initial_lease = OffPrimaryWaveLease::mint(&worker.direct_sessions, send);
    assert_eq!(worker.direct_sessions.off_primary_cycling(), 1);

    let consumed = initial_lease.into_verify_submission();
    assert_eq!(worker.direct_sessions.off_primary_cycling(), 1);

    let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
    let sessions = Arc::clone(&worker.direct_sessions);
    let mut op = operation("lane-1", 4);
    op.wave_lease = Some(consumed);
    op.complete = Box::new(move |_runtime, _verified, _timing, lease| {
        assert_eq!(
            sessions.off_primary_cycling(),
            1,
            "cycling count must stay elevated inside verify completion"
        );
        let next_lease = lease.expect("consumed lease").into_next_wave();
        assert_eq!(
            sessions.off_primary_cycling(),
            1,
            "cycling count must stay elevated across into_next_wave"
        );
        Box::new(move || {
            let _ = reply_tx.send(next_lease);
        })
    });
    worker.verifications.push_back(op);
    worker.run_verification_batch();
    assert_eq!(worker.direct_sessions.off_primary_cycling(), 1);

    let next_lease = reply_rx.recv().unwrap();
    assert_eq!(worker.direct_sessions.off_primary_cycling(), 1);
    drop(next_lease);
    assert_eq!(worker.direct_sessions.off_primary_cycling(), 0);
}

#[test]
fn speculative_session_channel_reuses_single_channel_across_verify_windows() {
    let mut worker = worker();
    let channel = SpeculativeSessionChannel::<usize>::new();

    for window in 1..=3usize {
        let reply = channel.reply.clone();
        let generation = window as u64;
        let mut op = operation("lane-1", 4);
        op.complete = Box::new(move |_runtime, _verified, _timing, _lease| {
            Box::new(move || {
                let _ = reply.send((
                    generation,
                    Ok(SchedulerRuntimeOutcome {
                        value: Some(window),
                        queue_wait_ms: 0.0,
                        runtime_lock_wait_ms: 0.0,
                        runtime_lock_hold_ms: 0.0,
                    }),
                ));
            })
        });
        worker.verifications.push_back(op);
        worker.run_verification_batch();
        let (reply_generation, outcome) = channel.result.recv().unwrap();
        assert_eq!(reply_generation, generation);
        assert_eq!(outcome.unwrap().value, Some(window));
    }
}
