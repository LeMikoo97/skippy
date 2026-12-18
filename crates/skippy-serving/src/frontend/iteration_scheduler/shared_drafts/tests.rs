use super::super::shared_verification::tests::worker;
use super::*;

#[test]
fn sharing_is_default_and_explicit_zero_retains_independent_drafts() {
    for setting in [None, Some(""), Some("1")] {
        assert!(enabled_by(setting));
    }
    assert!(!enabled_by(Some("0")));
}

fn operation_with_kind(
    id: &str,
    width: usize,
    kind: DraftKind,
) -> (DraftOperation, std_mpsc::Receiver<DraftResult>) {
    let (reply, result) = std_mpsc::sync_channel(1);
    (
        DraftOperation {
            request: RuntimeDraftRequest::new(id.to_string(), 1, width, 0, kind),
            cancellation: None,
            enqueued_at: Instant::now(),
            reply,
        },
        result,
    )
}

pub(in crate::frontend::iteration_scheduler) fn operation(
    id: &str,
    width: usize,
) -> (DraftOperation, std_mpsc::Receiver<DraftResult>) {
    operation_with_kind(id, width, DraftKind::DFlash)
}

#[test]
fn ragged_drafts_join_without_reordering_one_sessions_work() {
    let (a, _) = operation("a", 6);
    let (b, _) = operation("b", 3);
    let (again, _) = operation("a", 2);
    let (c, _) = operation("c", 4);
    let mut queue = VecDeque::from([a, again, b, c]);
    let (kind, batch) = take_drafts(&mut queue, 3);
    assert_eq!(kind, Some(DraftKind::DFlash));
    assert_eq!(
        batch
            .iter()
            .map(|op| (op.request.session_id.as_str(), op.request.max_tokens))
            .collect::<Vec<_>>(),
        [("a", 6), ("b", 3), ("c", 4)]
    );
    assert_eq!(queue.front().unwrap().request.max_tokens, 2);
}

#[test]
fn draft_batches_separate_kinds_while_preserving_per_session_fifo() {
    let (a_dflash, _) = operation_with_kind("a", 6, DraftKind::DFlash);
    let (b_ext, _) = operation_with_kind("b", 4, DraftKind::External);
    let (b_dflash_later, _) = operation_with_kind("b", 3, DraftKind::DFlash);
    let (c_dflash, _) = operation_with_kind("c", 5, DraftKind::DFlash);
    let mut queue = VecDeque::from([a_dflash, b_ext, b_dflash_later, c_dflash]);
    let (kind, batch) = take_drafts(&mut queue, 4);
    assert_eq!(kind, Some(DraftKind::DFlash));
    assert_eq!(
        batch
            .iter()
            .map(|op| op.request.session_id.as_str())
            .collect::<Vec<_>>(),
        ["a", "c"]
    );
    assert_eq!(
        queue
            .iter()
            .map(|op| (op.request.session_id.as_str(), op.request.kind))
            .collect::<Vec<_>>(),
        [("b", DraftKind::External), ("b", DraftKind::DFlash)]
    );
}

#[test]
fn runtime_propose_draft_batch_rejects_mixed_kinds_and_duplicates() {
    let mut runtime = RuntimeState::new_modelless_for_test(4);
    let a = RuntimeDraftRequest::new("a".to_string(), 1, 4, 0, DraftKind::DFlash);
    let b = RuntimeDraftRequest::new("b".to_string(), 1, 4, 0, DraftKind::External);
    assert!(runtime.propose_draft_batch(&[&a, &b]).is_err());

    let ext_a = RuntimeDraftRequest::new("a".to_string(), 1, 4, 0, DraftKind::External);
    let ext_b = RuntimeDraftRequest::new("b".to_string(), 1, 4, 0, DraftKind::External);
    let output = runtime.propose_draft_batch(&[&ext_a, &ext_b]).unwrap();
    assert_eq!(output.proposals, vec![None, None]);
    assert_eq!(output.shared_lanes, 0);

    let mut proposer = skippy_runtime::AttachedDFlashProposer;
    assert!(
        runtime
            .propose_draft_batch_with(&mut proposer, &[&ext_a])
            .is_err()
    );
    assert!(
        runtime
            .propose_draft_batch_with(&mut proposer, &[&a, &a])
            .is_err()
    );
}

#[test]
fn cancelled_and_stale_drafts_do_not_activate_a_native_lane() {
    let mut worker = worker();
    let (mut cancelled, error) = operation("cancelled", 6);
    let token = skippy_inference_api::CancellationToken::new();
    token.cancel();
    cancelled.cancellation = Some(token);
    let (stale, empty) = operation("stale", 3);
    worker.drafts.extend([cancelled, stale]);
    worker.run_draft_batch();
    assert!(error.recv().unwrap().is_err());
    assert!(empty.recv().unwrap().unwrap().value.is_none());
    assert_eq!(lock_runtime(&worker.runtime).active_session_count(), 0);
}

#[test]
fn cancelled_drafts_are_pruned_before_coalescing_and_do_not_consume_batch_cap() {
    let mut worker = worker();
    worker.max_direct_batch_size = 1;
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    let (mut cancelled, cancelled_rx) = operation("cancelled", 6);
    let token = skippy_inference_api::CancellationToken::new();
    token.cancel();
    cancelled.cancellation = Some(token);
    let (stale_live, stale_rx) = operation("live-behind-cancelled", 4);
    worker.drafts.extend([cancelled, stale_live]);
    send.send(SchedulerCommand::Shutdown).unwrap();
    assert!(worker.coalesce_drafts());
    assert!(cancelled_rx.recv().unwrap().is_err());
    assert_eq!(worker.drafts.len(), 1);
    assert_eq!(
        worker.drafts.front().unwrap().request.session_id,
        "live-behind-cancelled"
    );
    worker.run_draft_batch();
    assert!(stale_rx.recv().unwrap().unwrap().value.is_none());
    assert!(worker.drafts.is_empty());
}

#[test]
fn mutations_respect_draft_session_barriers_and_shutdown_returns_errors() {
    let mut worker = worker();
    let (waiting, result) = operation("a", 6);
    worker.drafts.push_back(waiting);
    let (send, receive) = std_mpsc::channel();
    let sender = send.clone();
    worker.handle_command(SchedulerCommand::ExecuteLaneRuntime(
        "b".to_string(),
        RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "repair-b",
            control: None,
            run: Box::new(move |_| {
                sender.send("b").unwrap();
                Duration::ZERO
            }),
        },
    ));
    assert_eq!(receive.recv().unwrap(), "b");
    assert_eq!(worker.drafts.len(), 1);
    worker.handle_command(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label: "mutation",
        control: None,
        run: Box::new(move |_| {
            send.send("global").unwrap();
            Duration::ZERO
        }),
    }));
    assert_eq!(receive.recv().unwrap(), "global");
    assert!(result.recv().unwrap().unwrap().value.is_none());
    assert!(worker.drafts.is_empty());
    let (waiting, result) = operation("waiting", 4);
    worker.drafts.push_back(waiting);
    worker.fail_all(InferenceError::backend("stopped"));
    assert!(result.recv().unwrap().is_err());
}

#[test]
fn overlapping_speculative_sessions_give_direct_work_a_bounded_turn() {
    let mut worker = worker();
    worker.max_direct_batch_size = 1;
    let (commands, receiver) = std_mpsc::channel();
    worker.commands = receiver;
    let mut replies = Vec::new();
    for index in 0..MAX_SPECULATIVE_PASSES + 2 {
        let id = if index % 2 == 0 { "a" } else { "b" };
        lock_runtime(&worker.runtime).track_session_tokens_for_test(id, 0);
        let (op, result) = operation_with_kind(id, 4, DraftKind::External);
        worker.drafts.push_back(op);
        replies.push(result);
    }
    let (report, observed) = std_mpsc::channel();
    let mut direct = super::super::tests::direct_iteration("direct", 1);
    direct.before_execute = Some(Box::new(move |_| {
        let completed = replies.iter().filter(|rx| rx.try_recv().is_ok()).count();
        report.send(completed).unwrap();
        commands.send(SchedulerCommand::Shutdown).unwrap();
        // Stop at the execution boundary of the modelless runtime.
        Err(InferenceError::backend(
            "direct iteration reached execution",
        ))
    }));
    worker.direct_iterations.push_back(direct);
    worker.run_loop();
    let completed = observed.try_recv().unwrap();
    assert!(
        (1..=MAX_SPECULATIVE_PASSES).contains(&completed),
        "{completed} drafts ran before direct work"
    );
}

#[test]
fn ready_verification_prevents_another_draft_gather_wait() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    let _guards = [
        DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating),
        DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating),
    ];
    worker.drafts.push_back(operation("draft", 4).0);
    worker
        .verifications
        .push_back(super::super::shared_verification::tests::operation(
            "verify", 4,
        ));
    send.send(SchedulerCommand::Shutdown).unwrap();
    assert!(worker.coalesce_drafts());
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::Shutdown)
    ));
}

#[test]
fn draft_coalesce_ignores_non_speculative_active_runtime_sessions() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    worker.active_runtime_sessions = 4;
    let _single_spec = DirectSession::enter(&worker.direct_sessions, DirectRole::Speculating);
    worker.drafts.push_back(operation("only-spec", 4).0);
    send.send(SchedulerCommand::Shutdown).unwrap();
    assert!(worker.coalesce_drafts());
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::Shutdown)
    ));
}

#[test]
fn draft_completion_charges_precomputed_share_instead_of_loop_elapsed() {
    let now = Instant::now();
    let (op, rx) = operation("lane", 4);
    std::thread::sleep(Duration::from_millis(5));
    op.complete(Ok(None), now, now, 1.25);
    let outcome = rx.recv().unwrap().unwrap();
    assert!((outcome.runtime_lock_hold_ms - 1.25).abs() < f64::EPSILON);
}

#[test]
fn speculative_run_loop_exits_cleanly_after_prefix_capture_check() {
    let mut worker = worker();
    let (send, receive) = std_mpsc::channel();
    worker.commands = receive;
    worker.max_commands_per_turn = 0;
    let (draft, draft_rx) = operation("stale-draft", 4);
    send.send(SchedulerCommand::Draft(draft)).unwrap();
    send.send(SchedulerCommand::Shutdown).unwrap();
    worker.run_loop();
    assert!(draft_rx.recv().unwrap().unwrap().value.is_none());
    assert!(worker.drafts.is_empty());
}
