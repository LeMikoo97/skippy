use std::sync::Arc;
use std::time::Duration;

use super::*;

const LONG: Duration = Duration::from_secs(10);

fn tokens(count: i32) -> Vec<i32> {
    (0..count).collect()
}

#[test]
fn only_longer_records_on_the_path_are_pending() {
    let records = PendingRecords::default();
    records.register("grid", "ns", &tokens(64));
    records.register("prompt-end", "ns", &tokens(96));
    records.register("other-namespace", "other", &tokens(120));
    let mut branch = tokens(80);
    branch.extend([7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]);
    records.register("other-branch", "ns", &branch);

    let prompt = tokens(110);
    assert_eq!(records.longest_on_path("ns", &prompt, 32), Some(96));
    assert_eq!(records.longest_on_path("ns", &prompt, 96), None);
    assert_eq!(records.longest_on_path("ns", &tokens(90), 32), Some(64));
    assert_eq!(records.longest_on_path("absent", &prompt, 0), None);
}

#[test]
fn a_lookup_waits_for_the_record_on_its_path_to_settle() {
    let records = Arc::new(PendingRecords::default());
    records.register("prompt-end", "ns", &tokens(96));
    // Settlement must not race the lookup's entry into its wait: the worker
    // starts its delay only once the budget callback ran, which happens
    // after the pending record was found.
    let (entered, entered_rx) = std::sync::mpsc::channel::<()>();
    let worker = {
        let records = Arc::clone(&records);
        std::thread::spawn(move || {
            entered_rx.recv().expect("the lookup entered its wait");
            std::thread::sleep(Duration::from_millis(100));
            records.settle("prompt-end")
        })
    };

    let outcome = records
        .wait_for_path(
            "ns",
            &tokens(110),
            32,
            |_| {
                let _ = entered.send(());
                Some(LONG)
            },
            || false,
        )
        .expect("a longer record is pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Settled);
    assert_eq!(outcome.pending_tokens, 96);
    assert!(outcome.waited >= Duration::from_millis(50));
    assert!(outcome.waited < LONG);
    assert!(worker.join().unwrap().is_some());
    assert_eq!(records.longest_on_path("ns", &tokens(110), 32), None);
}

#[test]
fn the_wait_is_bounded_by_the_prefill_it_would_save() {
    let records = PendingRecords::default();
    records.register("prompt-end", "ns", &tokens(96));
    let mut saved = None;

    let outcome = records
        .wait_for_path(
            "ns",
            &tokens(110),
            32,
            |tokens| {
                saved = Some(tokens);
                Some(Duration::from_millis(30))
            },
            || false,
        )
        .expect("a longer record is pending");

    assert_eq!(saved, Some(64));
    assert_eq!(outcome.end, PendingRecordWaitEnd::TimedOut);
    assert!(outcome.waited >= Duration::from_millis(30));
    assert!(outcome.waited < LONG);
}

#[test]
fn nothing_pending_or_no_budget_does_not_wait() {
    let records = PendingRecords::default();
    assert!(
        records
            .wait_for_path("ns", &tokens(110), 0, |_| Some(LONG), || false)
            .is_none()
    );
    records.register("prompt-end", "ns", &tokens(96));
    assert!(
        records
            .wait_for_path("ns", &tokens(110), 0, |_| None, || false)
            .is_none()
    );
    assert!(
        records
            .wait_for_path("ns", &tokens(110), 0, |_| Some(Duration::ZERO), || false)
            .is_none()
    );
}

#[test]
fn a_cancelled_lookup_stops_waiting() {
    let records = PendingRecords::default();
    records.register("prompt-end", "ns", &tokens(96));

    let outcome = records
        .wait_for_path("ns", &tokens(110), 0, |_| Some(LONG), || true)
        .expect("a longer record is pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Cancelled);
    assert!(outcome.waited < LONG);
}

#[test]
fn settling_an_unknown_record_is_a_no_op() {
    let records = PendingRecords::default();
    records.register("prompt-end", "ns", &tokens(96));
    assert_eq!(records.settle("unknown"), None);
    assert!(records.settle("prompt-end").is_some());
    assert_eq!(records.settle("prompt-end"), None);
}

#[test]
fn the_environment_overrides_the_configured_policy() {
    assert_eq!(
        resolve_pending_record_wait(Some(" Off "), PendingRecordWait::Bounded),
        PendingRecordWait::Off
    );
    assert_eq!(
        resolve_pending_record_wait(Some("bounded"), PendingRecordWait::Off),
        PendingRecordWait::Bounded
    );
    assert_eq!(
        resolve_pending_record_wait(Some("sometimes"), PendingRecordWait::Off),
        PendingRecordWait::Off
    );
    assert_eq!(
        resolve_pending_record_wait(None, PendingRecordWait::Bounded),
        PendingRecordWait::Bounded
    );
}
