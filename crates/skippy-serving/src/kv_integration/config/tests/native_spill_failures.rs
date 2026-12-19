//! Native cold-export credits and identity claims follow the queued payload.
use super::*;
use crate::kv_integration::resident_offload::NativeOffloadClaim;
use std::sync::atomic::Ordering;

fn pending(token: i32, bytes: usize) -> PendingDurableSpill {
    PendingDurableSpill {
        page_id: format!("native-{token}"),
        payload: skippy_cache::ExactStatePayload::kv_recurrent(
            vec![7; bytes / 2],
            vec![9; bytes - bytes / 2],
        )
        .into(),
        extra: super::super::super::ExactStateExtra::default(),
        namespace: "native-test".into(),
        token_ids: vec![token],
        native_raw: true,
        chain: None,
        l3_cost: None,
    }
}

#[test]
fn native_spill_queue_full_and_disconnect_release_bytes_and_claims() {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let sender = DurableSpillSender::new(tx, 64);
    let claims = Arc::new(Mutex::new(BTreeSet::new()));
    for (token, queued) in [(1, true), (2, false)] {
        let claim = NativeOffloadClaim::acquire(&claims, "native-test", &[token]).unwrap();
        let offer = sender.send_reserved(
            pending(token, 16),
            sender.try_reserve(16).unwrap(),
            Some(claim),
        );
        if queued {
            assert!(matches!(offer, SpillOffer::Queued), "{offer:?}");
        } else {
            // A full queue hands the copy back with its credits; a caller with
            // nowhere to retry from drops them here.
            assert!(matches!(offer, SpillOffer::Full { .. }), "{offer:?}");
        }
        drop(offer);
        assert_eq!(sender.held_bytes.load(Ordering::Acquire), 16);
        assert_eq!(claims.lock().unwrap().len(), 1);
    }
    let active = rx.recv().unwrap();
    assert!(NativeOffloadClaim::acquire(&claims, "native-test", &[1]).is_none());
    assert_eq!(sender.held_bytes.load(Ordering::Acquire), 16);
    drop(active);
    drop(rx);
    let claim = NativeOffloadClaim::acquire(&claims, "native-test", &[1]).unwrap();
    assert!(matches!(
        sender.send_reserved(pending(1, 16), sender.try_reserve(16).unwrap(), Some(claim)),
        SpillOffer::Refused
    ));
    assert_eq!(sender.held_bytes.load(Ordering::Acquire), 0);
    assert!(claims.lock().unwrap().is_empty());
    assert!(sender.try_reserve(64).is_some());
}

#[test]
fn a_full_queue_hands_the_copy_back_without_sleeping_or_losing_its_credits() {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let sender = DurableSpillSender::new(tx, 64);
    let claims = Arc::new(Mutex::new(BTreeSet::new()));
    let claim = NativeOffloadClaim::acquire(&claims, "native-test", &[1]).unwrap();
    assert!(matches!(
        sender.send_reserved(pending(1, 16), sender.try_reserve(16).unwrap(), Some(claim)),
        SpillOffer::Queued
    ));
    let claim = NativeOffloadClaim::acquire(&claims, "native-test", &[2]).unwrap();
    let started = std::time::Instant::now();
    let held = sender.send_reserved(pending(2, 16), sender.try_reserve(16).unwrap(), Some(claim));
    assert!(
        started.elapsed() < std::time::Duration::from_millis(500),
        "the attempt never waits for room"
    );
    let SpillOffer::Full(refused) = held else {
        panic!("a full queue returns the copy: {held:?}");
    };
    let RefusedSpill {
        pending,
        reservation,
        claim,
    } = *refused;
    // The returned copy still holds its credits until the caller decides.
    assert_eq!(sender.held_bytes.load(Ordering::Acquire), 32);
    assert_eq!(claims.lock().unwrap().len(), 2);
    // Room appears as the writer takes the first copy; the second then
    // queues with the same credits, which travel with it into the queue.
    drop(rx.recv().unwrap());
    assert_eq!(sender.held_bytes.load(Ordering::Acquire), 16);
    assert!(matches!(
        sender.send_reserved(pending, reservation, claim),
        SpillOffer::Queued
    ));
    assert_eq!(sender.held_bytes.load(Ordering::Acquire), 16);
    assert_eq!(claims.lock().unwrap().len(), 1);
}

#[test]
fn native_spill_underestimated_payload_releases_reservation_and_claim() {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let sender = DurableSpillSender::new(tx, 64);
    let claims = Arc::new(Mutex::new(BTreeSet::new()));
    let claim = NativeOffloadClaim::acquire(&claims, "native-test", &[1]).unwrap();
    assert!(matches!(
        sender.send_reserved(pending(1, 17), sender.try_reserve(16).unwrap(), Some(claim)),
        SpillOffer::Refused
    ));
    assert_eq!(sender.held_bytes.load(Ordering::Acquire), 0);
    assert!(claims.lock().unwrap().is_empty());
    assert!(matches!(
        rx.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
}

#[test]
fn native_spill_blocked_and_refused_write_retains_then_releases_credits() {
    let root = tempfile::tempdir().unwrap();
    let tier = Arc::new(L3Tier::open(root.path(), 1, "native-spill-refusal".into(), 4096).unwrap());
    let received = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let pause = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let (sender, worker) = start_durable_spill_worker(
        Some(tier.clone()),
        false,
        64,
        "native-spill-test",
        None,
        received.clone(),
        pause.clone(),
    )
    .unwrap();
    let sender = sender.unwrap();
    let claims = Arc::new(Mutex::new(BTreeSet::new()));
    let claim = NativeOffloadClaim::acquire(&claims, "native-test", &[1]).unwrap();
    assert!(matches!(
        sender.send_reserved(pending(1, 64), sender.try_reserve(64).unwrap(), Some(claim)),
        SpillOffer::Queued
    ));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while received.load(Ordering::Acquire) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let writing = received.load(Ordering::Acquire) == 1;
    let held = sender.held_bytes.load(Ordering::Acquire);
    let refused = sender.try_reserve(1).is_none();
    let claimed = NativeOffloadClaim::acquire(&claims, "native-test", &[1]).is_none();
    let held_bytes = sender.held_bytes.clone();
    // Always release and join before asserting, including on a failed admission.
    pause.store(false, Ordering::Release);
    drop(sender);
    worker.unwrap().join().unwrap();
    assert!(writing);
    assert_eq!(held, 64);
    assert!(refused && claimed);
    assert_eq!(held_bytes.load(Ordering::Acquire), 0);
    assert!(claims.lock().unwrap().is_empty());
    assert!(
        tier.locate_longest("native-test", &[1], 1)
            .unwrap()
            .is_none()
    );
}

#[test]
fn native_spill_whose_chain_and_payload_disagree_writes_nothing() {
    let root = std::env::temp_dir()
        .join("skippy-server-l3-tests")
        .join(format!("chained-native-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let tier = L3Tier::open(&root, 16 << 20, "blake3:test-tier".to_string(), 4096).unwrap();
    let mut chained = pending(1, 64);
    chained.chain = Some(skippy_cache::ChainRef {
        parent_payload_digest: "0".repeat(64),
        parent_token_count: 1,
        parent_version: skippy_cache::MANIFEST_VERSION,
    });
    assert!(matches!(
        spill_exact_record_to_l3(&tier, false, chained),
        SpillOutcome::SkippedOrFailed
    ));
    assert!(
        tier.locate_longest("native-test", &[1], 1)
            .unwrap()
            .is_none(),
        "no record is published for a chain the payload does not extend"
    );
    let _ = std::fs::remove_dir_all(root);
}
