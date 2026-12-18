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
        cancellation: None,
        complete: Box::new(|_, _, _| {}),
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
    cancelled.complete = Box::new(move |_, result, _| sender.send(result.is_err()).unwrap());
    let mut stale = operation("stale", 4);
    stale.complete = Box::new(move |_, result, _| send.send(matches!(result, Ok(None))).unwrap());
    worker.verifications.extend([cancelled, stale]);
    worker.run_verification_batch();
    assert!(receive.recv().unwrap());
    assert!(receive.recv().unwrap());
    assert_eq!(lock_runtime(&worker.runtime).active_session_count(), 0);
}

#[test]
fn serial_verification_checks_cancellation_before_each_lane() {
    let mut worker = worker();
    for id in ["first", "second"] {
        lock_runtime(&worker.runtime).track_session_tokens_for_test(id, 0);
    }
    let cancellation = skippy_inference_api::CancellationToken::new();
    let first_cancellation = cancellation.clone();
    let mut first = operation("first", 4);
    first.complete = Box::new(move |runtime, _, _| {
        assert!(runtime.is_some());
        first_cancellation.cancel();
    });
    let mut second = operation("second", 4);
    second.cancellation = Some(cancellation);
    let (send, receive) = std_mpsc::channel();
    second.complete = Box::new(move |runtime, result, timing| {
        assert!(runtime.is_none());
        let Err(error) = result else {
            panic!("a cancelled lane must return an error");
        };
        assert_eq!(
            error.kind(),
            skippy_inference_api::InferenceErrorKind::Cancelled
        );
        assert_eq!(timing.verify_share_ms, 0.0);
        send.send(()).unwrap();
    });
    worker.verifications.extend([first, second]);
    worker.run_verification_batch();
    receive.try_recv().unwrap();
}

#[test]
fn runtime_mutation_is_a_barrier_after_queued_verification() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    let mut stale = operation("stale", 4);
    let sender = send.clone();
    stale.complete = Box::new(move |_, _, _| sender.send("verify").unwrap());
    worker.verifications.push_back(stale);
    worker.handle_command(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label: "dflash-propose",
        control: None,
        run: Box::new(move |_| {
            send.send("repair").unwrap();
            Duration::ZERO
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
    operation.complete = Box::new(move |_, result, _| send.send(result.is_err()).unwrap());
    worker.verifications.push_back(operation);
    worker.fail_all(InferenceError::backend("stopped"));
    assert!(receive.recv().unwrap());
    assert!(worker.verifications.is_empty());
}

#[test]
fn repairs_on_other_lanes_do_not_flush_waiting_verification() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    let mut waiting = operation("a", 4);
    let sender = send.clone();
    waiting.complete = Box::new(move |_, _, _| sender.send("verify-a").unwrap());
    worker.verifications.push_back(waiting);
    let sender = send.clone();
    worker.handle_command(SchedulerCommand::ExecuteLaneRuntime(
        "b".to_string(),
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "repair-b",
            control: None,
            run: Box::new(move |_| {
                sender.send("repair-b").unwrap();
                Duration::ZERO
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
            run: Box::new(move |_| {
                send.send("repair-a").unwrap();
                Duration::ZERO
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
    worker.verifications.push_back(operation("stale", 4));
    let (mutation, _result) = runtime_operation("drain", |_| Ok(()));
    send.send(SchedulerCommand::ExecuteRuntime(mutation))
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
    let mut runtime = RuntimeState::new_modelless_for_test(4);
    let now = Instant::now();
    let (send, receive) = std_mpsc::channel();
    let lane = |id, finish| {
        let mut op = operation(id, 3);
        let reply = send.clone();
        op.complete =
            Box::new(move |_, _, timing| reply.send(timing.lane_hold_ms(finish)).unwrap());
        op
    };
    let batch_size = complete_shared_verification_batch(
        &mut runtime,
        vec![
            lane("slow", Duration::from_millis(8)),
            lane("fast", Duration::ZERO),
        ],
        Ok(vec![Ok(vec![1]), Ok(vec![2])]),
        now,
        now,
        2.5,
    );
    assert_eq!(batch_size, 2);
    assert_eq!(
        [receive.try_recv().unwrap(), receive.try_recv().unwrap()],
        [10.5, 2.5]
    );
}

// Telemetry capture exists only in the tracing build; the disabled build has no events to assert on.
#[cfg(feature = "trace")]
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
fn shared_verification_isolates_per_lane_sampling_failure() {
    use std::sync::atomic::{AtomicBool, Ordering};

    for fail_first in [false, true] {
        let mut runtime = RuntimeState::new_modelless_for_test(4);
        let healthy_finished = Arc::new(AtomicBool::new(false));
        let failing_finished = Arc::new(AtomicBool::new(false));
        let (send_healthy, rx_healthy) = std_mpsc::sync_channel(1);
        let (send_failing, rx_failing) = std_mpsc::sync_channel(1);

        let mut healthy = operation("healthy", 3);
        let healthy_flag = Arc::clone(&healthy_finished);
        healthy.complete = Box::new(move |runtime, verified, _timing| {
            let outcome = verified.map(|window| {
                let window = window.expect("healthy lane receives verified window");
                let _runtime = runtime.expect("healthy lane completion requires runtime");
                healthy_flag.store(true, Ordering::SeqCst);
                (window.predictions, window.batch_size)
            });
            send_healthy.send(outcome).unwrap();
        });

        let mut failing = operation("failing", 3);
        let failing_flag = Arc::clone(&failing_finished);
        failing.complete = Box::new(move |_runtime, verified, _timing| {
            let outcome = verified.map(|window| {
                let window = window.expect("failing lane should not receive a window");
                failing_flag.store(true, Ordering::SeqCst);
                (window.predictions, window.batch_size)
            });
            send_failing.send(outcome).unwrap();
        });

        let now = Instant::now();
        let (ops, outcomes) = if fail_first {
            (
                vec![failing, healthy],
                vec![
                    Err(anyhow::anyhow!("sampling produced no allowed token")),
                    Ok(vec![42, 43]),
                ],
            )
        } else {
            (
                vec![healthy, failing],
                vec![
                    Ok(vec![42, 43]),
                    Err(anyhow::anyhow!("sampling produced no allowed token")),
                ],
            )
        };
        let batch_size =
            complete_shared_verification_batch(&mut runtime, ops, Ok(outcomes), now, now, 1.5);
        assert_eq!(batch_size, 2);
        assert!(healthy_finished.load(Ordering::SeqCst));
        assert!(!failing_finished.load(Ordering::SeqCst));
        assert_eq!(rx_healthy.recv().unwrap().unwrap(), (vec![42, 43], 2));
        let err = rx_failing.recv().unwrap().unwrap_err();
        assert!(
            err.to_string()
                .contains("sampling produced no allowed token"),
            "unexpected failing-lane error: {err}"
        );
    }
}
