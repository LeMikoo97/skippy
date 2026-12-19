use super::super::*;
use crate::frontend::iteration_scheduler::command_waits::CoalesceWork;

fn worker(commands: std_mpsc::Receiver<SchedulerCommand>) -> SchedulerWorker {
    SchedulerWorker {
        compute_meter: Arc::default(),
        // Zero native lanes make planned runtime admission fail in Rust,
        // before the modelless fixture could dereference a native handle.
        runtime: Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(0))),
        scheduler: Scheduler::new(build_scheduler_config(4, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VerificationQueue::new(),
        drafts: VecDeque::new(),
        deferred_commands: DeferredCommandQueue::new(),
        verify_cost_estimator: VerifyCostEstimator::default(),
        max_verify_iteration_tokens: 512,
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 4,
        direct_group_batch_size: 4,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
        step_planner: None,
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        // Leave the sentinel command for coalescing or the next idle turn.
        max_commands_per_turn: 0,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 4,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 0,
        direct_wave_full: false,
        telemetry: None,
        last_served_direct: true,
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
fn active_sessions_do_not_start_an_empty_direct_batch() {
    for active in [0, 1, 4, 16, 32] {
        for limit in [0, 1, 4, 16] {
            assert_eq!(direct_coalesce_target(active, 0, limit), 0);
        }
    }
}

#[test]
fn nonempty_coalescing_still_tracks_sessions_queue_and_group_limit() {
    for (active, queued, limit, expected) in [
        (1, 1, 16, 1),
        (16, 1, 16, 16),
        (32, 4, 16, 16),
        (0, 4, 16, 4),
        (4, 1, 2, 2),
    ] {
        assert_eq!(direct_coalesce_target(active, queued, limit), expected);
    }
}

#[test]
fn direct_waits_count_only_the_sessions_handing_in_steps() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    assert_eq!(worker.awaited_sessions(), 4);
    let config = skippy_protocol::BatchConfig {
        wait_sessions: Some(skippy_protocol::WaitSessions::Direct),
        ..Default::default()
    };
    worker.batch_policy = batch_policy(
        skippy_protocol::BatchPolicyKind::default(),
        BatchTuning::resolve(BatchPlatform::Other, &config, None),
    );
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    assert_eq!(worker.awaited_sessions(), 1);
}

#[test]
fn nonempty_direct_batch_collects_queued_commands_to_its_target() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    worker.active_runtime_sessions = 2;
    worker
        .direct_iterations
        .push_back(tests::direct_iteration("first", 1));
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(
            tests::direct_iteration("second", 1),
        )))
        .unwrap();

    assert!(worker.coalesce_direct_iterations());
    assert_eq!(worker.direct_iterations.len(), 2);
    assert_eq!(worker.direct_iterations[1].session_id, "second");
}

#[test]
fn coalesce_uses_active_prefill_wait_while_scheduled_request_runs() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    worker.active_runtime_sessions = 1;
    let (reply, _events) = std_mpsc::channel();
    worker.submit(ScheduledRequest {
        id: "scheduled".into(),
        priority: 0,
        prompt_tokens: vec![1, 2],
        max_tokens: 4,
        sampling: None,
        chat_sampling_metadata: None,
        generated_tokens: vec![3],
        runtime_configured: true,
        retain_runtime: true,
        reply,
    });
    worker
        .direct_iterations
        .push_back(tests::direct_iteration("prompt-1", 64));
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(
            tests::direct_iteration("prompt-2", 64),
        )))
        .unwrap();

    assert!(worker.coalesce_direct_iterations());
    assert_eq!(worker.direct_iterations.len(), 1);
    assert_eq!(worker.direct_iterations[0].session_id, "prompt-1");
}

#[test]
fn planned_work_reaches_runtime_admission_without_coalescing_an_empty_direct_queue() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    let (reply, events) = std_mpsc::channel();
    worker.submit(ScheduledRequest {
        id: "planned".into(),
        priority: 0,
        prompt_tokens: vec![1, 2],
        max_tokens: 1,
        sampling: None,
        chat_sampling_metadata: None,
        generated_tokens: Vec::new(),
        runtime_configured: false,
        retain_runtime: false,
        reply,
    });
    // An erroneous empty-queue coalesce would consume Shutdown and fail the
    // planned request. Correct scheduling leaves it for the next idle turn.
    commands.send(SchedulerCommand::Shutdown).unwrap();

    worker.run_loop();

    let SchedulerEvent::Error(error) = events.try_recv().unwrap() else {
        panic!("planned work must reach the fixture's runtime admission guard");
    };
    assert!(
        error
            .to_string()
            .contains("prepare scheduler session planned: all execution lanes are busy")
    );
    assert!(worker.requests.is_empty());
    assert!(worker.direct_iterations.is_empty());
    assert!(!worker.last_served_direct);
}

#[test]
fn verification_interrupts_direct_gather_without_waiting_for_its_target() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    worker
        .direct_iterations
        .push_back(tests::direct_iteration("direct", 1));
    commands
        .send(SchedulerCommand::Verify(
            shared_verification::tests::operation("verify", 4),
        ))
        .unwrap();
    commands.send(SchedulerCommand::Shutdown).unwrap();
    assert!(worker.coalesce_direct_iterations());
    assert_eq!(worker.verifications.len(), 1);
    assert_eq!(worker.direct_iterations.len(), 1);
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::Shutdown)
    ));
    worker.iteration_interval = Duration::from_secs(1);
    assert!(worker.wait_iteration_interval());
}

#[test]
fn coalesce_preserves_cold_wave_while_scheduled_request_is_prefilling() {
    for kind in [
        skippy_protocol::BatchPolicyKind::ArrivalOrder,
        skippy_protocol::BatchPolicyKind::PromptOrder,
    ] {
        let (commands, receiver) = std_mpsc::channel();
        let mut worker = worker(receiver);
        worker.active_runtime_sessions = 1;
        let config = skippy_protocol::BatchConfig {
            policy: Some(kind),
            ..Default::default()
        };
        worker.batch_policy = batch_policy(
            kind,
            BatchTuning::resolve(BatchPlatform::Other, &config, None),
        );
        let (reply, _events) = std_mpsc::channel();
        worker.submit(ScheduledRequest {
            id: "scheduled-prefill".into(),
            priority: 0,
            prompt_tokens: vec![1, 2],
            max_tokens: 4,
            sampling: None,
            chat_sampling_metadata: None,
            generated_tokens: Vec::new(),
            runtime_configured: false,
            retain_runtime: false,
            reply,
        });
        worker
            .direct_iterations
            .push_back(tests::direct_iteration("prompt-1", 64));
        commands
            .send(SchedulerCommand::ExecuteIteration(Box::new(
                tests::direct_iteration("prompt-2", 64),
            )))
            .unwrap();

        assert!(worker.coalesce_direct_iterations_with(
            |rx, _| {
                (
                    rx.try_recv()
                        .map_err(|_| std_mpsc::RecvTimeoutError::Timeout),
                    Duration::ZERO,
                )
            },
            |worker, command| {
                worker.handle_command(command);
                CoalesceWork::default()
            },
        ));
        assert_eq!(worker.direct_iterations.len(), 2);
        assert_eq!(worker.direct_iterations[1].session_id, "prompt-2");
    }
}

#[test]
fn coalesce_excludes_single_inline_runtime_work_and_bounds_additional_work() {
    // A single inline runtime operation exceeding the 2 ms coalesce window
    // must not exhaust the remaining idle budget before the follower arrives.
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    worker.active_runtime_sessions = 2;
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    let mut first = tests::direct_iteration("first", 1);
    first.work = IterationWork::Generation;
    worker.direct_iterations.push_back(first);
    let (op1, res1) = runtime_operation("save-prefix-1", |_| Ok(()));
    commands
        .send(SchedulerCommand::ExecuteRuntime(op1))
        .unwrap();
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(
            tests::direct_iteration("second", 7),
        )))
        .unwrap();

    assert!(worker.coalesce_direct_iterations_with(
        |rx, _| {
            (
                rx.try_recv()
                    .map_err(|_| std_mpsc::RecvTimeoutError::Timeout),
                Duration::from_micros(100),
            )
        },
        |worker, command| {
            let is_runtime = matches!(command, SchedulerCommand::ExecuteRuntime(_));
            worker.handle_command(command);
            let runtime_time = is_runtime.then(|| Duration::from_millis(6));
            CoalesceWork {
                elapsed: runtime_time.unwrap_or_default(),
                first_runtime_operation: runtime_time,
            }
        },
    ));
    res1.recv().unwrap().unwrap();
    assert_eq!(worker.direct_iterations.len(), 2);
    assert_eq!(worker.direct_iterations[1].session_id, "second");

    // Additional inline runtime operations beyond the first are charged to the
    // remaining budget so a burst cannot extend the wait without limit.
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = self::worker(receiver);
    worker.active_runtime_sessions = 2;
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    let mut first = tests::direct_iteration("first", 1);
    first.work = IterationWork::Generation;
    worker.direct_iterations.push_back(first);

    let (op1, res1) = runtime_operation("save-prefix-1", |_| Ok(()));
    let (op2, res2) = runtime_operation("save-prefix-2", |_| Ok(()));
    let (op3, _res3) = runtime_operation("save-prefix-3", |_| Ok(()));
    commands
        .send(SchedulerCommand::ExecuteRuntime(op1))
        .unwrap();
    commands
        .send(SchedulerCommand::ExecuteRuntime(op2))
        .unwrap();
    commands
        .send(SchedulerCommand::ExecuteRuntime(op3))
        .unwrap();
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(
            tests::direct_iteration("late", 7),
        )))
        .unwrap();

    assert!(worker.coalesce_direct_iterations_with(
        |rx, _| {
            (
                rx.try_recv()
                    .map_err(|_| std_mpsc::RecvTimeoutError::Timeout),
                Duration::ZERO,
            )
        },
        |worker, command| {
            let is_runtime = matches!(command, SchedulerCommand::ExecuteRuntime(_));
            worker.handle_command(command);
            let runtime_time = is_runtime.then(|| Duration::from_millis(3));
            CoalesceWork {
                elapsed: runtime_time.unwrap_or_default(),
                first_runtime_operation: runtime_time,
            }
        },
    ));
    res1.recv().unwrap().unwrap();
    res2.recv().unwrap().unwrap();
    assert_eq!(worker.direct_iterations.len(), 1);
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::ExecuteRuntime(op)) if op.label == "save-prefix-3"
    ));
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::ExecuteIteration(iteration)) if iteration.session_id == "late"
    ));
}

#[test]
fn coalesce_charges_handler_time_outside_the_first_runtime_operation() {
    for exempt in [None, Some(Duration::from_millis(3))] {
        let (commands, receiver) = std_mpsc::channel();
        let mut worker = self::worker(receiver);
        worker.active_runtime_sessions = 2;
        let mut first = tests::direct_iteration("first", 1);
        first.work = IterationWork::Generation;
        worker.direct_iterations.push_back(first);
        commands
            .send(SchedulerCommand::Cancel("gone".into()))
            .unwrap();
        commands
            .send(SchedulerCommand::ExecuteIteration(Box::new(
                tests::direct_iteration("late", 7),
            )))
            .unwrap();

        assert!(worker.coalesce_direct_iterations_with(
            |rx, _| {
                (
                    rx.try_recv()
                        .map_err(|_| std_mpsc::RecvTimeoutError::Timeout),
                    Duration::ZERO,
                )
            },
            |_, command| {
                assert!(matches!(command, SchedulerCommand::Cancel(_)));
                CoalesceWork {
                    elapsed: Duration::from_millis(3) + exempt.unwrap_or_default(),
                    first_runtime_operation: exempt,
                }
            },
        ));
        assert!(matches!(
            worker.commands.try_recv(),
            Ok(SchedulerCommand::ExecuteIteration(iteration)) if iteration.session_id == "late"
        ));
    }
}
