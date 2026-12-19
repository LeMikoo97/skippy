//! A lookup and the record worker meet on a record queued but not yet
//! published: the lookup waits for it, and a dropped record releases it.

use std::sync::atomic::Ordering;
use std::time::Duration;

use skippy_protocol::PendingRecordWait;

use super::reserved_admission_harness::{WAIT, acquire, harness, identity, record};
use crate::kv_integration::ExactStateRecordAdmission;
use crate::kv_integration::exact_state::CaptureAdmission;
use crate::kv_integration::pending_records::PendingRecordWaitEnd;

const PROMPT_END: [i32; 6] = [1, 2, 3, 4, 5, 6];
const NEXT_PROMPT: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// Queue the prompt-end record and hold it in the paused worker.
fn queue_paused_prompt_end(
    kv: &crate::kv_integration::KvStageIntegration,
    config: &skippy_protocol::StageConfig,
) {
    kv.exact_state_worker_pause.store(true, Ordering::Release);
    let prompt_end = identity(kv, config, &PROMPT_END);
    let mut pending = record(
        &prompt_end.page_id,
        PROMPT_END.to_vec(),
        acquire(kv, CaptureAdmission::BestEffort).expect("admitted"),
    );
    pending.namespace = prompt_end.namespace;
    assert_eq!(
        kv.enqueue_exact_state_record(pending),
        ExactStateRecordAdmission::Queued
    );
    kv.wait_for_exact_state_worker_received(1, WAIT)
        .expect("the worker holds the prompt-end record");
}

fn published_tokens(
    kv: &crate::kv_integration::KvStageIntegration,
    config: &skippy_protocol::StageConfig,
) -> usize {
    let next = identity(kv, config, &NEXT_PROMPT);
    kv.radix
        .lock()
        .unwrap()
        .peek_recurrent(&next.namespace, &next.token_ids)
        .map_or(0, |hit| hit.matched_tokens)
}

#[test]
fn the_next_prompt_waits_until_the_prompt_end_record_is_published() {
    let (kv, config) = harness();
    queue_paused_prompt_end(&kv, &config);
    assert_eq!(published_tokens(&kv, &config), 0);
    // The worker resumes only once the lookup entered its wait: the budget
    // callback runs after the pending record was found, so settlement cannot
    // race the lookup's entry.
    let (entered, entered_rx) = std::sync::mpsc::channel::<()>();
    let worker = {
        let kv = std::sync::Arc::clone(&kv);
        std::thread::spawn(move || {
            entered_rx.recv().expect("the lookup entered its wait");
            std::thread::sleep(Duration::from_millis(100));
            kv.exact_state_worker_pause.store(false, Ordering::Release);
        })
    };

    let outcome = kv
        .wait_for_pending_exact_record(
            &identity(&kv, &config, &NEXT_PROMPT),
            |saved| {
                assert_eq!(saved, PROMPT_END.len());
                let _ = entered.send(());
                Some(WAIT)
            },
            || false,
        )
        .expect("the prompt-end record was pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Settled);
    assert!(outcome.waited < WAIT);
    assert_eq!(
        published_tokens(&kv, &config),
        PROMPT_END.len(),
        "the record is in L1 by the time the lookup proceeds"
    );
    worker.join().unwrap();
}

#[test]
fn a_dropped_record_releases_the_waiting_lookup() {
    let (kv, config) = harness();
    queue_paused_prompt_end(&kv, &config);
    // The worker drops the held record once it resumes, which it does only
    // after the lookup entered its wait: the budget callback runs after the
    // pending record was found, so settlement cannot race the entry.
    kv.exact_state_record_worker_healthy
        .store(false, Ordering::Release);
    let (entered, entered_rx) = std::sync::mpsc::channel::<()>();
    let worker = {
        let kv = std::sync::Arc::clone(&kv);
        std::thread::spawn(move || {
            entered_rx.recv().expect("the lookup entered its wait");
            std::thread::sleep(Duration::from_millis(100));
            kv.exact_state_worker_pause.store(false, Ordering::Release);
        })
    };

    let outcome = kv
        .wait_for_pending_exact_record(
            &identity(&kv, &config, &NEXT_PROMPT),
            |_| {
                let _ = entered.send(());
                Some(WAIT)
            },
            || false,
        )
        .expect("the prompt-end record was pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Settled);
    assert!(outcome.waited < WAIT);
    assert_eq!(published_tokens(&kv, &config), 0);
    worker.join().unwrap();
}

#[test]
fn the_off_policy_never_waits() {
    let (kv, config) = harness();
    let mut kv = std::sync::Arc::into_inner(kv).expect("sole owner");
    kv.pending_record_wait = PendingRecordWait::Off;
    queue_paused_prompt_end(&kv, &config);

    assert!(
        kv.wait_for_pending_exact_record(
            &identity(&kv, &config, &NEXT_PROMPT),
            |_| Some(WAIT),
            || false,
        )
        .is_none()
    );
    kv.exact_state_worker_pause.store(false, Ordering::Release);
}

#[test]
fn a_record_off_the_prompts_path_is_not_waited_for() {
    let (kv, config) = harness();
    queue_paused_prompt_end(&kv, &config);

    assert!(
        kv.wait_for_pending_exact_record(
            &identity(&kv, &config, &[1, 2, 3, 9, 9, 9, 9, 9]),
            |_| Some(WAIT),
            || false,
        )
        .is_none()
    );
    kv.exact_state_worker_pause.store(false, Ordering::Release);
}
