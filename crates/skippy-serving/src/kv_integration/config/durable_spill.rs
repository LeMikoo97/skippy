use super::super::resident_offload::NativeCapturePayload;
use super::*;
use std::collections::VecDeque;

#[derive(Clone, Copy)]
pub(in crate::kv_integration) struct DurableRecordTarget<'a> {
    pub(in crate::kv_integration) l3: Option<&'a L3Tier>,
    pub(in crate::kv_integration) cachegen_enabled: bool,
    #[cfg(test)]
    pub(in crate::kv_integration) before_l3_spill: Option<&'a dyn Fn()>,
}

/// Exact-state payload handed from the serving worker to durable storage.
#[derive(Debug)]
pub(in crate::kv_integration) struct PendingDurableSpill {
    pub(in crate::kv_integration) page_id: String,
    pub(in crate::kv_integration) payload: DurableSpillPayload,
    pub(in crate::kv_integration) extra: super::super::ExactStateExtra,
    pub(in crate::kv_integration) namespace: String,
    pub(in crate::kv_integration) token_ids: Vec<i32>,
    pub(in crate::kv_integration) native_raw: bool,
    /// The durable record a delta payload extends, when the payload holds only
    /// the tokens beyond it.
    pub(in crate::kv_integration) chain: Option<skippy_cache::ChainRef>,
    pub(in crate::kv_integration) l3_cost: Option<skippy_cache::policy::CostSample>,
}

#[derive(Debug)]
pub(in crate::kv_integration) enum DurableSpillPayload {
    Assembled(skippy_cache::ExactStatePayload),
    Native(NativeCapturePayload),
}

impl From<skippy_cache::ExactStatePayload> for DurableSpillPayload {
    fn from(payload: skippy_cache::ExactStatePayload) -> Self {
        Self::Assembled(payload)
    }
}

impl DurableSpillPayload {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Assembled(payload) => payload.byte_len(),
            Self::Native(payload) => payload.byte_len(),
        }
    }

    fn assemble(self) -> Result<skippy_cache::ExactStatePayload> {
        match self {
            Self::Assembled(payload) => Ok(payload),
            Self::Native(payload) => payload.assemble(),
        }
    }
}

#[derive(Debug)]
struct NativeCheckpoint {
    namespace: String,
    tokens: Vec<i32>,
    location: skippy_cache::L3Location,
}

#[derive(Debug)]
pub(in crate::kv_integration) struct DurableSpillReservation {
    bytes: u64,
    held_bytes: Arc<std::sync::atomic::AtomicU64>,
}

impl Drop for DurableSpillReservation {
    fn drop(&mut self) {
        self.held_bytes
            .fetch_sub(self.bytes, std::sync::atomic::Ordering::Release);
    }
}

struct QueuedDurableSpill {
    pending: PendingDurableSpill,
    _reservation: DurableSpillReservation,
    _native_claim: Option<super::super::resident_offload::NativeOffloadClaim>,
}

/// What became of a copy offered to the durable writer's queue in one attempt.
#[derive(Debug)]
pub(in crate::kv_integration) enum SpillOffer {
    /// The copy is queued; the writer owns its reservation and claim.
    Queued,
    /// The queue is full. The copy comes back with the reservation and claim
    /// it travelled with: dropping them releases both, keeping them lets a
    /// later step offer the copy again.
    Full(Box<RefusedSpill>),
    /// Nothing will take the copy: the writer is gone, or the payload
    /// outgrew its reservation. Both credits are released here.
    Refused,
}

/// A finished copy the writer's queue had no room for, with the credits it
/// still holds.
#[derive(Debug)]
pub(in crate::kv_integration) struct RefusedSpill {
    pub(in crate::kv_integration) pending: PendingDurableSpill,
    pub(in crate::kv_integration) reservation: DurableSpillReservation,
    pub(in crate::kv_integration) claim: Option<super::super::resident_offload::NativeOffloadClaim>,
}

#[derive(Debug, Clone)]
pub(in crate::kv_integration) struct DurableSpillSender {
    tx: std::sync::mpsc::SyncSender<QueuedDurableSpill>,
    held_bytes: Arc<std::sync::atomic::AtomicU64>,
    byte_cap: u64,
    recent_checkpoints: Arc<Mutex<VecDeque<NativeCheckpoint>>>,
}

impl DurableSpillSender {
    pub(in crate::kv_integration) fn has_native_checkpoint(
        &self,
        namespace: &str,
        tokens: &[i32],
    ) -> bool {
        self.recent_checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|entry| entry.namespace == namespace && entry.tokens == tokens)
    }

    fn new(tx: std::sync::mpsc::SyncSender<QueuedDurableSpill>, byte_cap: u64) -> Self {
        Self {
            tx,
            held_bytes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            byte_cap,
            recent_checkpoints: Arc::default(),
        }
    }

    fn remember_native_checkpoint(
        recent: &Mutex<VecDeque<NativeCheckpoint>>,
        checkpoint: NativeCheckpoint,
    ) {
        const RECENT_NATIVE_CHECKPOINTS: usize = 16;
        let mut recent = recent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recent.retain(|entry| entry.location.manifest_key != checkpoint.location.manifest_key);
        if recent.len() >= RECENT_NATIVE_CHECKPOINTS {
            recent.pop_front();
        }
        recent.push_back(checkpoint);
    }

    /// Reserve bounded host bytes before materializing a native cold prefix.
    /// Unlike the legacy recorder, native offload never admits an oversized exception.
    pub(in crate::kv_integration) fn try_reserve(
        &self,
        bytes: u64,
    ) -> Option<DurableSpillReservation> {
        let mut held = self.held_bytes.load(std::sync::atomic::Ordering::Acquire);
        loop {
            if bytes > self.byte_cap.saturating_sub(held) {
                return None;
            }
            match self.held_bytes.compare_exchange_weak(
                held,
                held + bytes,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(DurableSpillReservation {
                        bytes,
                        held_bytes: Arc::clone(&self.held_bytes),
                    });
                }
                Err(actual) => held = actual,
            }
        }
    }

    /// Queue a reserved copy for the durable writer to write.
    ///
    /// One attempt, never a wait: the caller holds the runtime lock, and a
    /// full queue comes back as [`SpillOffer::Full`] with everything it handed
    /// over, for the caller to try again from its next step or to drop.
    pub(in crate::kv_integration) fn send_reserved(
        &self,
        pending: PendingDurableSpill,
        reservation: DurableSpillReservation,
        claim: Option<super::super::resident_offload::NativeOffloadClaim>,
    ) -> SpillOffer {
        if pending.payload.byte_len() > reservation.bytes {
            return SpillOffer::Refused;
        }
        let queued = QueuedDurableSpill {
            pending,
            _reservation: reservation,
            _native_claim: claim,
        };
        match self.tx.try_send(queued) {
            Ok(()) => SpillOffer::Queued,
            Err(std::sync::mpsc::TrySendError::Full(back)) => {
                let QueuedDurableSpill {
                    pending,
                    _reservation: reservation,
                    _native_claim: claim,
                } = back;
                SpillOffer::Full(Box::new(RefusedSpill {
                    pending,
                    reservation,
                    claim,
                }))
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => SpillOffer::Refused,
        }
    }

    /// Queue one spill without ever blocking the serving worker.
    ///
    /// The reservation remains live while the spill is queued and while the
    /// durable worker is writing it. A single oversized spill is admitted only
    /// when no other spill bytes are outstanding, matching record admission.
    pub(in crate::kv_integration) fn try_send(&self, pending: PendingDurableSpill) -> bool {
        let bytes = pending.payload.byte_len();
        let held = self
            .held_bytes
            .fetch_add(bytes, std::sync::atomic::Ordering::AcqRel);
        if !super::super::record_fits_queue(held, bytes, self.byte_cap) {
            self.held_bytes
                .fetch_sub(bytes, std::sync::atomic::Ordering::Release);
            return false;
        }
        let queued = QueuedDurableSpill {
            pending,
            _native_claim: None,
            _reservation: DurableSpillReservation {
                bytes,
                held_bytes: Arc::clone(&self.held_bytes),
            },
        };
        self.tx.try_send(queued).is_ok()
    }
}

type DurableSpillWorker = (
    Option<DurableSpillSender>,
    Option<std::thread::JoinHandle<()>>,
);

/// Starts the optional bounded worker that isolates durable I/O from L1 publication.
pub(in crate::kv_integration) fn start_durable_spill_worker(
    l3: Option<Arc<L3Tier>>,
    cachegen_enabled: bool,
    byte_cap: u64,
    stage_id: &str,
    #[cfg(test)] received: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)] pause: Arc<std::sync::atomic::AtomicBool>,
) -> Result<DurableSpillWorker> {
    let Some(l3) = l3 else {
        return Ok((None, None));
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<QueuedDurableSpill>(EXACT_STATE_RECORD_CAPACITY);
    let sender = DurableSpillSender::new(tx, byte_cap);
    let recent_checkpoints = Arc::clone(&sender.recent_checkpoints);
    let task = std::thread::Builder::new()
        .name(format!("skippy-l3-spill-{stage_id}"))
        .spawn(move || {
            while let Ok(queued) = rx.recv() {
                let QueuedDurableSpill {
                    pending,
                    _reservation,
                    _native_claim,
                } = queued;
                #[cfg(test)]
                received.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                #[cfg(test)]
                while pause.load(std::sync::atomic::Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                let prefix = pending.native_raw.then(|| {
                    (
                        pending.namespace.clone(),
                        pending.token_ids.clone(),
                        pending.extra.kv_desc.is_some(),
                    )
                });
                let outcome = spill_exact_record_to_l3(&l3, cachegen_enabled, pending);
                if let Some((namespace, tokens, expects_native_kv)) = prefix {
                    let location = match outcome {
                        SpillOutcome::AlreadyPresent(location) => Some(location),
                        SpillOutcome::Spilled => l3
                            .locate_longest(&namespace, &tokens, 1)
                            .ok()
                            .flatten()
                            .filter(|loc| {
                                loc.token_count == tokens.len() as u64
                                    && (!expects_native_kv || loc.native_kv_passthrough)
                            }),
                        SpillOutcome::SkippedOrFailed => None,
                    };
                    if let Some(location) = location {
                        DurableSpillSender::remember_native_checkpoint(
                            &recent_checkpoints,
                            NativeCheckpoint {
                                namespace,
                                tokens,
                                location,
                            },
                        );
                    }
                }
            }
        })?;
    Ok((Some(sender), Some(task)))
}

/// Outcome of a durable spill attempt.
pub(in crate::kv_integration) enum SpillOutcome {
    AlreadyPresent(skippy_cache::L3Location),
    Spilled,
    SkippedOrFailed,
}

/// Persists one exact-state payload without affecting its already-published L1 entry.
pub(in crate::kv_integration) fn spill_exact_record_to_l3(
    l3: &L3Tier,
    cachegen_enabled: bool,
    pending: PendingDurableSpill,
) -> SpillOutcome {
    let PendingDurableSpill {
        page_id,
        payload,
        extra,
        namespace,
        token_ids,
        l3_cost,
        native_raw,
        chain,
    } = pending;
    // Native eviction already owns the runtime and resident index. Resolve
    // committed disk entries here on the durable worker, never under either
    // scheduler lock. The in-flight claim remains held across this lookup.
    if native_raw
        && let Some(entry) =
            existing_native_spill(l3, &namespace, &token_ids, extra.kv_desc.is_some())
    {
        return SpillOutcome::AlreadyPresent(entry);
    }
    let Ok(payload) = payload.assemble() else {
        tracing::debug!(%page_id, "durable checkpoint assembly failed");
        return SpillOutcome::SkippedOrFailed;
    };
    let kv_desc_json = extra
        .kv_desc
        .as_ref()
        .and_then(|desc| serde_json::to_string(desc).ok());
    let geometry = extra
        .kv_desc
        .as_ref()
        .and_then(|desc| kv_page_geometry(desc, payload.byte_len()));
    let cachegen_spill = if cachegen_enabled && !native_raw {
        encode_cachegen_spill(&page_id, extra.kv_desc.as_ref(), &payload).map(|encoded| {
            l3.spill_cachegen_with_cost(
                &namespace,
                &token_ids,
                &payload,
                kv_desc_json.clone().unwrap_or_default(),
                encoded,
                l3_cost,
            )
        })
    } else {
        None
    };
    // A payload captured beyond an ancestor is written only onto that ancestor:
    // the tier inherits the parent's segments and cuts just the delta. The
    // manifest still describes the whole prefix, which is what the assembled
    // record holds and what a restore imports.
    let spill = match (chain.as_ref(), payload.capture_from_token()) {
        (Some(parent), Some(from_token)) => {
            let Some(delta) =
                chained_spill_geometry(&page_id, extra.kv_desc.as_ref(), from_token, &payload)
            else {
                return SpillOutcome::SkippedOrFailed;
            };
            l3.spill_chained_with_cost(
                &namespace,
                &token_ids,
                &payload,
                kv_desc_json.clone().unwrap_or_default(),
                skippy_cache::ChainedDelta {
                    delta: &delta,
                    parent,
                },
                l3_cost,
            )
        }
        (None, None) => cachegen_spill.unwrap_or_else(|| {
            l3.spill_with_cost(
                &namespace,
                &token_ids,
                &payload,
                kv_desc_json,
                geometry.as_ref(),
                l3_cost,
            )
        }),
        _ => {
            tracing::debug!(%page_id, "chained checkpoint and delta payload do not agree");
            return SpillOutcome::SkippedOrFailed;
        }
    };
    finish_spill(l3, &page_id, spill)
}

fn existing_native_spill(
    l3: &L3Tier,
    namespace: &str,
    token_ids: &[i32],
    expects_native_kv: bool,
) -> Option<skippy_cache::L3Location> {
    l3.locate_longest(namespace, token_ids, 1)
        .ok()
        .flatten()
        .filter(|entry| {
            entry.token_count == token_ids.len() as u64
                && (!expects_native_kv || entry.native_kv_passthrough)
        })
}

fn chained_spill_geometry(
    page_id: &str,
    descriptor: Option<&skippy_runtime::RuntimeKvPageDesc>,
    from_token: u64,
    payload: &skippy_cache::ExactStatePayload,
) -> Option<skippy_cache::PayloadGeometry> {
    let Some(range_desc) = descriptor.and_then(|desc| kv_range_descriptor(desc, from_token)) else {
        tracing::debug!(%page_id, "chained checkpoint has no page descriptor for its range");
        return None;
    };
    let geometry = kv_page_geometry(&range_desc, payload.byte_len());
    if geometry.is_none() {
        tracing::debug!(%page_id, "chained checkpoint range has no row geometry");
    }
    geometry
}

fn finish_spill(l3: &L3Tier, page_id: &str, spill: Result<Option<String>>) -> SpillOutcome {
    emit_l3_state_transitions(l3);
    if let Err(error) = spill {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::AcqRel) {
            let _ = skippy_events::diagnostics::emit(
                skippy_events::diagnostics::ServingDiagnostic::Warning {
                    message: "Skippy L3 disk cache write refused; see kv-cache status".to_string(),
                    context: Some(format!("page_id={page_id} reason={error:#}")),
                },
            );
        }
        return SpillOutcome::SkippedOrFailed;
    }
    SpillOutcome::Spilled
}

fn encode_cachegen_spill(
    page_id: &str,
    desc: Option<&skippy_runtime::RuntimeKvPageDesc>,
    payload: &skippy_cache::ExactStatePayload,
) -> Option<skippy_cache::CacheGenKvPayload> {
    let desc = desc?;
    let kv = payload.kv_bytes().ok().flatten()?;
    if kv.is_empty() || !cachegen_descriptor_is_qualified(desc) {
        return None;
    }
    match skippy_runtime::encode_cachegen_kv_page(desc, kv.as_ref()) {
        Ok(archive) if archive.bytes.len() < kv.len() => Some(skippy_cache::CacheGenKvPayload {
            calibration_digest: skippy_cache::segment_digest(&archive.bytes),
            archive: archive.bytes,
            decoded_len: desc.payload_bytes,
        }),
        Ok(_) => None,
        Err(error) => {
            static WARNED_CACHEGEN: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED_CACHEGEN.swap(true, std::sync::atomic::Ordering::AcqRel) {
                let _ = skippy_events::diagnostics::emit(
                    skippy_events::diagnostics::ServingDiagnostic::Warning {
                        message: "CacheGen encode declined; storing native KV page".to_string(),
                        context: Some(format!("page_id={page_id} reason={error:#}")),
                    },
                );
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pending(bytes: usize) -> PendingDurableSpill {
        PendingDurableSpill {
            page_id: format!("spill-{bytes}"),
            payload: skippy_cache::ExactStatePayload::full_state(vec![7; bytes]).into(),
            extra: super::super::super::ExactStateExtra::default(),
            namespace: "model".to_string(),
            token_ids: vec![1, 2],
            l3_cost: None,
            native_raw: false,
            chain: None,
        }
    }

    #[test]
    fn spill_byte_reservation_covers_queued_and_active_payloads() {
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        let sender = DurableSpillSender::new(tx, 10);

        assert!(sender.try_send(pending(8)));
        assert!(!sender.try_send(pending(8)));
        assert_eq!(
            sender.held_bytes.load(std::sync::atomic::Ordering::Acquire),
            8
        );

        let active = rx.recv().unwrap();
        assert_eq!(
            sender.held_bytes.load(std::sync::atomic::Ordering::Acquire),
            8
        );
        drop(active);
        assert_eq!(
            sender.held_bytes.load(std::sync::atomic::Ordering::Acquire),
            0
        );

        assert!(sender.try_send(pending(8)));
    }
}

#[cfg(test)]
mod native_reservation_tests {
    use super::*;

    #[test]
    fn native_export_reservation_is_strict_and_released_without_materialization() {
        let (tx, _rx) = std::sync::mpsc::sync_channel(2);
        let sender = DurableSpillSender::new(tx, 10);
        let held = sender.try_reserve(8).unwrap();
        assert!(sender.try_reserve(3).is_none());
        assert!(sender.try_reserve(11).is_none());
        drop(held);
        assert!(sender.try_reserve(10).is_some());
        assert_eq!(
            sender.held_bytes.load(std::sync::atomic::Ordering::Acquire),
            0
        );
    }

    const RECURRENT_BYTES: usize = 256;

    fn kv_page(token_count: u64) -> skippy_runtime::RuntimeKvPageDesc {
        skippy_runtime::RuntimeKvPageDesc {
            version: 1,
            layer_start: 0,
            layer_end: 1,
            token_start: 0,
            token_count,
            layer_count: 1,
            k_type: skippy_runtime::GGML_TYPE_F32,
            v_type: skippy_runtime::GGML_TYPE_F32,
            k_row_bytes: 16,
            v_row_bytes: 16,
            v_element_bytes: 4,
            k_idx_row_bytes: 0,
            payload_bytes: token_count * 32,
            flags: 0,
            codec: 0,
            component_count: 0,
            components: Default::default(),
        }
    }

    /// A byte stream that does not repeat within a segment, so equal-looking
    /// windows never dedupe: each position mixes its index.
    fn byte_at(index: u64) -> u8 {
        let mixed = index
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x5DEE_CE66_D1CE_4E5B);
        (mixed ^ (mixed >> 29)) as u8 ^ (mixed >> 47) as u8
    }

    fn unique_bytes(len: usize, seed: u64) -> Vec<u8> {
        (0..len as u64).map(|i| byte_at(i + seed * 7919)).collect()
    }

    /// Native rows `from..to` of a page: the key run, then the value run,
    /// 16 bytes per row each, drawn from one stream so a row has the same
    /// bytes in every record that holds it.
    fn kv_runs(from: u64, to: u64) -> Vec<u8> {
        let row =
            |run: u64, token: u64| (0..16).map(move |b| byte_at(run * 1_000_003 + token * 16 + b));
        let mut kv = Vec::new();
        for run in 0..2 {
            for token in from..to {
                kv.extend(row(run, token));
            }
        }
        kv
    }

    fn whole_native_pending(name: &str, token_ids: Vec<i32>) -> PendingDurableSpill {
        let tokens = token_ids.len() as u64;
        PendingDurableSpill {
            page_id: name.to_string(),
            payload: skippy_cache::ExactStatePayload::kv_recurrent(
                kv_runs(0, tokens),
                unique_bytes(RECURRENT_BYTES, 11),
            )
            .into(),
            extra: crate::kv_integration::ExactStateExtra {
                kv_desc: Some(kv_page(tokens)),
            },
            namespace: "model".to_string(),
            token_ids,
            native_raw: true,
            chain: None,
            l3_cost: None,
        }
    }

    /// A capture of `token_ids` beyond its parent's last whole window, which
    /// a 100-token parent cut on 64-row windows leaves at token 64.
    fn chained_native_pending(
        token_ids: Vec<i32>,
        parent: Option<skippy_cache::ChainRef>,
    ) -> PendingDurableSpill {
        let tokens = token_ids.len() as u64;
        let from_token = u64::from(parent.is_some()) * 64;
        PendingDurableSpill {
            page_id: format!("chained-{tokens}"),
            payload: skippy_cache::ExactStatePayload::kv_recurrent_range(
                from_token,
                kv_runs(from_token, tokens),
                unique_bytes(RECURRENT_BYTES, 11),
            )
            .into(),
            extra: crate::kv_integration::ExactStateExtra {
                kv_desc: Some(kv_page(tokens)),
            },
            namespace: "model".to_string(),
            token_ids,
            native_raw: true,
            chain: parent,
            l3_cost: None,
        }
    }

    /// Bytes held by the segment packs under `root`, leaving manifests out.
    fn segment_bytes_on_disk(root: &std::path::Path) -> u64 {
        let Ok(entries) = std::fs::read_dir(root) else {
            return 0;
        };
        entries
            .flatten()
            .map(|entry| {
                let path = entry.path();
                if path.is_dir() {
                    segment_bytes_on_disk(&path)
                } else if path.extension().is_some_and(|ext| ext == "pack") {
                    entry.metadata().map_or(0, |meta| meta.len())
                } else {
                    0
                }
            })
            .sum()
    }

    fn tokens(count: i32) -> Vec<i32> {
        (1..=count).collect()
    }

    fn chained_tier(name: &str) -> (L3Tier, std::path::PathBuf) {
        let root = std::env::temp_dir()
            .join("skippy-server-l3-tests")
            .join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let tier = L3Tier::open(&root, 16 << 20, "blake3:test-tier".to_string(), 4096).unwrap();
        (tier, root)
    }

    #[test]
    fn chained_checkpoint_writes_only_its_delta_and_restores_whole() {
        let (tier, root) = chained_tier("chained-delta");
        assert!(matches!(
            spill_exact_record_to_l3(&tier, false, whole_native_pending("parent", tokens(100))),
            SpillOutcome::Spilled
        ));
        let ancestor = tier
            .locate_longest("model", &tokens(200), 4)
            .unwrap()
            .expect("the parent is the longest durable ancestor");
        assert_eq!(ancestor.token_count, 100);
        let geometry = kv_page_geometry(&kv_page(200), 200 * 32 + RECURRENT_BYTES as u64).unwrap();
        let from = tier
            .delta_capture_start(&ancestor, geometry.window_rows, geometry.blocks.len())
            .unwrap()
            .expect("the ancestor extends");
        assert_eq!(from, 64);

        let before = segment_bytes_on_disk(&root);
        let pending = chained_native_pending(
            tokens(200),
            Some(skippy_cache::ChainRef::for_ancestor(&ancestor)),
        );
        assert!(matches!(
            spill_exact_record_to_l3(&tier, false, pending),
            SpillOutcome::Spilled
        ));
        // Only the delta's rows are written; its recurrent checkpoint, which
        // repeats the parent's byte for byte, dedupes against the parent's.
        let grown = segment_bytes_on_disk(&root) - before;
        let delta_bytes = (200 - 64) * 32;
        let whole_bytes = 200 * 32 + RECURRENT_BYTES as u64;
        assert!(
            grown >= delta_bytes && grown < whole_bytes,
            "the store grew by {grown} bytes for a {delta_bytes}-byte delta of a {whole_bytes}-byte prefix"
        );

        let child = tier
            .locate_longest("model", &tokens(200), 4)
            .unwrap()
            .expect("the chained record is located");
        assert_eq!(child.token_count, 200);
        assert!(child.native_kv_passthrough);
        let fill = tier.load(&child).unwrap();
        assert!(fill.chained);
        assert_eq!(
            fill.kv_desc_json,
            Some(serde_json::to_string(&kv_page(200)).unwrap())
        );
        let mut expected = kv_runs(0, 200);
        expected.extend_from_slice(&unique_bytes(RECURRENT_BYTES, 11));
        assert_eq!(fill.payload.byte_len(), expected.len() as u64);
        assert_eq!(
            fill.payload.kv_bytes().unwrap().unwrap().as_ref(),
            &expected[..200 * 32]
        );
        assert_eq!(
            fill.payload.recurrent_state_bytes().unwrap().as_ref(),
            &expected[200 * 32..]
        );

        // A record already durable in full short-circuits before any chain is
        // followed, exactly as a whole capture does.
        let again = spill_exact_record_to_l3(
            &tier,
            false,
            chained_native_pending(
                tokens(200),
                Some(skippy_cache::ChainRef::for_ancestor(&ancestor)),
            ),
        );
        let SpillOutcome::AlreadyPresent(entry) = again else {
            panic!("a durable chained record must be already present");
        };
        assert_eq!(entry.token_count, 200);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn chained_spill_fails_closed_without_a_parent_or_a_delta() {
        let (tier, root) = chained_tier("chained-refused");
        assert!(matches!(
            spill_exact_record_to_l3(&tier, false, whole_native_pending("parent", tokens(100))),
            SpillOutcome::Spilled
        ));
        let ancestor = tier
            .locate_longest("model", &tokens(200), 4)
            .unwrap()
            .expect("the parent is located");
        let missing_parent = skippy_cache::ChainRef {
            parent_payload_digest: "0".repeat(64),
            parent_token_count: 100,
            parent_version: skippy_cache::MANIFEST_VERSION,
        };
        let mut whole_with_chain = whole_native_pending("whole-with-chain", tokens(200));
        whole_with_chain.chain = Some(skippy_cache::ChainRef::for_ancestor(&ancestor));
        let mut delta_without_chain = chained_native_pending(
            tokens(200),
            Some(skippy_cache::ChainRef::for_ancestor(&ancestor)),
        );
        delta_without_chain.chain = None;
        for (label, pending) in [
            (
                "missing parent",
                chained_native_pending(tokens(200), Some(missing_parent)),
            ),
            ("whole payload under a chain", whole_with_chain),
            ("delta without a chain", delta_without_chain),
        ] {
            let outcome = spill_exact_record_to_l3(&tier, false, pending);
            assert!(matches!(outcome, SpillOutcome::SkippedOrFailed), "{label}");
        }
        let longest = tier
            .locate_longest("model", &tokens(200), 4)
            .unwrap()
            .expect("the parent remains");
        assert_eq!(longest.token_count, 100, "no refused delta was published");
        let _ = std::fs::remove_dir_all(root);
    }
}

#[cfg(test)]
#[path = "tests/native_spill_failures.rs"]
mod native_spill_failures;
