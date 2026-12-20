//! A durable capture owns the host bytes it has copied. A resident entry can
//! leave L1 between steps. Its eviction cancels the unfinished copy and never
//! runs or waits for the exporter.

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::ControlFlow;
use std::time::Instant;

use anyhow::{Context, bail, ensure};
use skippy_cache::{ChainRef, L3Location, L3Tier};
use skippy_protocol::L3RecordFormat;

use crate::runtime_state::PrefixCaptureShape;

use super::kv_chunks::AttentionCapture;
use super::*;
use crate::kv_integration::config::durable_spill::{
    DurableSpillPayload, DurableSpillReservation, DurableSpillSender, PendingDurableSpill,
    SpillOffer,
};
use crate::kv_integration::config::{kv_page_geometry, kv_range_descriptor};

const CAPTURE_STEP_BYTES: usize = 8 * 1024 * 1024;
pub(super) const MAX_CAPTURE_BYTES: u64 = 1024 * 1024 * 1024;

pub(super) struct NativePrefixCapture {
    entry: RadixResidentEntry,
    full_desc: Option<RuntimeKvPageDesc>,
    /// The durable record whose tokens the capture leaves out.
    chain: Option<ChainRef>,
    payload: NativeCapturePayload,
    reservation: DurableSpillReservation,
    claim: NativeOffloadClaim,
}

#[derive(Debug)]
pub(in crate::kv_integration) struct NativeCapturePayload {
    attention: Option<AttentionCapture>,
    /// The first token the attention bytes hold; `None` for the whole page.
    capture_from: Option<u64>,
    recurrent_bytes: usize,
    recurrent_copied: usize,
    recurrent_chunks: Vec<Vec<u8>>,
}

impl NativeCapturePayload {
    fn step(&mut self, runtime: &mut RuntimeState, session: &str, sequence: i32) -> Result<bool> {
        if let Some(attention) = self.attention.as_mut()
            && attention.step(runtime, session, sequence)?
        {
            return Ok(true);
        }
        if self.recurrent_copied == self.recurrent_bytes {
            return Ok(false);
        }
        let bytes = (self.recurrent_bytes - self.recurrent_copied).min(CAPTURE_STEP_BYTES);
        let mut chunk = vec![0; bytes];
        runtime.copy_resident_recurrent_range(
            session,
            sequence,
            self.recurrent_copied,
            &mut chunk,
        )?;
        self.recurrent_copied += bytes;
        self.recurrent_chunks.push(chunk);
        Ok(true)
    }

    pub(in crate::kv_integration) fn byte_len(&self) -> u64 {
        self.attention
            .as_ref()
            .map_or(0, AttentionCapture::byte_len)
            + self.recurrent_bytes as u64
    }

    fn copied_bytes(&self) -> u64 {
        self.attention
            .as_ref()
            .map_or(0, AttentionCapture::copied_bytes)
            + self.recurrent_copied as u64
    }

    /// The bytes `step` copies next: the attention range it is on, or the
    /// recurrent state once the attention bytes are complete.
    fn step_bytes(&self) -> u64 {
        if let Some(bytes) = self
            .attention
            .as_ref()
            .and_then(AttentionCapture::next_step_bytes)
        {
            return bytes;
        }
        (self.recurrent_bytes - self.recurrent_copied).min(CAPTURE_STEP_BYTES) as u64
    }

    pub(in crate::kv_integration) fn assemble(mut self) -> Result<ExactStatePayload> {
        ensure!(
            self.recurrent_copied == self.recurrent_bytes,
            "resident recurrent copy is incomplete"
        );
        let recurrent = if self.recurrent_chunks.len() == 1 {
            self.recurrent_chunks.pop().unwrap_or_default()
        } else {
            let mut recurrent = Vec::with_capacity(self.recurrent_bytes);
            for chunk in self.recurrent_chunks {
                recurrent.extend(chunk);
            }
            recurrent
        };
        match (self.attention, self.capture_from) {
            (Some(attention), Some(from_token)) => Ok(ExactStatePayload::kv_recurrent_range(
                from_token,
                attention.assemble()?,
                recurrent,
            )),
            (Some(attention), None) => Ok(ExactStatePayload::kv_recurrent(
                attention.assemble()?,
                recurrent,
            )),
            (None, _) => Ok(ExactStatePayload::recurrent_only(recurrent)),
        }
    }
}
impl KvStageIntegration {
    /// One capture step. `wait_until` is the capture's deadline: an expired
    /// one ends a probe as readily as a copy, and a finished copy whose queue
    /// is full is kept for the next step while time remains. Without a
    /// deadline the copy is dropped when the queue is full, as the idle path
    /// wants: it never waits for the writer.
    pub(super) fn advance_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        namespace: &str,
        token_ids: &[i32],
        state: &mut Option<PrefixCapture>,
        shutdown: Option<ShutdownCaptureSizing>,
    ) -> Result<ControlFlow<CaptureBreak, CaptureProgress>> {
        let wait_until = shutdown.map(|limit| limit.deadline);
        let measured_bytes = shutdown.and_then(|limit| limit.measured_bytes);
        if wait_until.is_some_and(|deadline| Instant::now() >= deadline) {
            *state = None;
            return Ok(ControlFlow::Break(CaptureBreak::skipped()));
        }
        if matches!(state, Some(PrefixCapture::Pending(_))) {
            let Some(PrefixCapture::Pending(finished)) = state.take() else {
                unreachable!("matched Pending variant above");
            };
            return Ok(self.offer_finished_capture(*finished, state, wait_until, 0));
        }
        let entry = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_exact(namespace, token_ids)
            .map(|entry| entry.value);
        let Some(entry) = entry else {
            *state = None;
            return Ok(ControlFlow::Break(CaptureBreak::skipped()));
        };
        match state.as_mut() {
            None => {
                if self.durable_payload == Some(StagePrefixCachePayload::FullState) {
                    let Some((capabilities, claim)) =
                        self.prepare_native_offload_target(namespace, token_ids)
                    else {
                        return Ok(ControlFlow::Break(CaptureBreak::skipped()));
                    };
                    if let Some(result) = self.spawn_ancestor_probe(
                        namespace,
                        token_ids,
                        capabilities.resident_attention,
                        None,
                    ) {
                        *state = Some(PrefixCapture::Probing(Box::new(AncestorProbe {
                            entry,
                            full_desc: None,
                            recurrent_bytes: 0,
                            claim,
                            result,
                        })));
                        return Ok(nothing_copied());
                    }
                    return self.prepare_full_state_capture(
                        runtime,
                        entry,
                        claim,
                        token_ids,
                        measured_bytes,
                        state,
                    );
                }
                return Ok(
                    match self
                        .describe_prefix_capture(runtime, session, namespace, token_ids, entry)?
                    {
                        CaptureStart::Probing(probe) => {
                            *state = Some(PrefixCapture::Probing(probe));
                            nothing_copied()
                        }
                        CaptureStart::Running(capture) => {
                            // The setup step itself stays unpriced, but its
                            // first data copy is offered like any later one:
                            // storing the capture without an offer would run
                            // that copy outside the step policy and the cost
                            // model.
                            let next = capture.offer(token_ids.len());
                            *state = Some(PrefixCapture::Running(capture));
                            ControlFlow::Continue(CaptureProgress { copied: 0, next })
                        }
                        CaptureStart::Durable => {
                            ControlFlow::Break(CaptureBreak::completed(true, 0))
                        }
                        CaptureStart::Stopped => ControlFlow::Break(CaptureBreak::skipped()),
                    },
                );
            }
            Some(PrefixCapture::FullState(_)) => {
                let Some(PrefixCapture::FullState(pending)) = state.take() else {
                    unreachable!("matched FullState variant above");
                };
                if pending.entry.seq_id != entry.seq_id || pending.entry.page_id != entry.page_id {
                    return Ok(ControlFlow::Break(CaptureBreak::skipped()));
                }
                let Some((finished, copied)) =
                    self.export_resident_full_state(runtime, namespace, token_ids, *pending)?
                else {
                    return Ok(ControlFlow::Break(CaptureBreak::skipped()));
                };
                return Ok(self.offer_finished_capture(finished, state, wait_until, copied));
            }
            Some(PrefixCapture::Pending(_)) => {
                unreachable!("pending capture handled before resident lookup");
            }
            Some(PrefixCapture::Probing(probe)) => {
                if probe.entry.seq_id != entry.seq_id || probe.entry.page_id != entry.page_id {
                    *state = None;
                    return Ok(ControlFlow::Break(CaptureBreak::skipped()));
                }
                let ancestor_answer = match probe.result.try_recv() {
                    Ok(answer) => answer,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        return Ok(nothing_copied());
                    }
                    // The probe thread ended without an answer: capture whole.
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => AncestorProbeAnswer {
                        covered: false,
                        ancestor: Ancestor::None,
                    },
                };
                let Some(PrefixCapture::Probing(probe)) = state.take() else {
                    bail!("probing capture vanished");
                };
                // The probe confirmed the checkpoint hint: the tier still
                // holds the prefix, so there is nothing left to record.
                if ancestor_answer.covered {
                    return Ok(ControlFlow::Break(CaptureBreak::skipped()));
                }
                if self.durable_payload == Some(StagePrefixCachePayload::FullState) {
                    let AncestorProbe { entry, claim, .. } = *probe;
                    return self.prepare_full_state_capture(
                        runtime,
                        entry,
                        claim,
                        token_ids,
                        measured_bytes,
                        state,
                    );
                }
                return Ok(
                    match self.launch_prefix_capture(
                        runtime,
                        session,
                        namespace,
                        token_ids,
                        probe.into(),
                        ancestor_answer.ancestor,
                    )? {
                        // The capture was described with its ancestor unknown only
                        // to wait for the probe; a launched capture never probes again.
                        CaptureStart::Probing(_) => ControlFlow::Break(CaptureBreak::skipped()),
                        CaptureStart::Running(capture) => {
                            // As in the setup arm: the first data copy is
                            // offered so the step policy prices it too.
                            let next = capture.offer(token_ids.len());
                            *state = Some(PrefixCapture::Running(capture));
                            ControlFlow::Continue(CaptureProgress { copied: 0, next })
                        }
                        CaptureStart::Durable => {
                            ControlFlow::Break(CaptureBreak::completed(true, 0))
                        }
                        CaptureStart::Stopped => ControlFlow::Break(CaptureBreak::skipped()),
                    },
                );
            }
            Some(PrefixCapture::Running(capture)) => {
                if capture.entry.seq_id != entry.seq_id || capture.entry.page_id != entry.page_id {
                    *state = None;
                    return Ok(ControlFlow::Break(CaptureBreak::skipped()));
                }
                let copied_before = capture.payload.copied_bytes();
                if capture.payload.step(runtime, session, entry.seq_id)? {
                    return Ok(ControlFlow::Continue(CaptureProgress {
                        copied: capture.payload.copied_bytes() - copied_before,
                        next: capture.offer(token_ids.len()),
                    }));
                }
            }
        }
        let Some(PrefixCapture::Running(capture)) = state.take() else {
            bail!("missing durable prefix capture");
        };
        Ok(self.offer_finished_capture(
            FinishedCapture {
                pending: PendingDurableSpill {
                    page_id: entry.page_id,
                    payload: DurableSpillPayload::Native(capture.payload),
                    extra: ExactStateExtra {
                        kv_desc: capture.full_desc,
                    },
                    namespace: namespace.to_owned(),
                    token_ids: token_ids.to_vec(),
                    l3_cost: None,
                    native_raw: true,
                    chain: capture.chain,
                },
                reservation: capture.reservation,
                claim: Some(capture.claim),
            },
            state,
            wait_until,
            0,
        ))
    }

    fn prepare_full_state_capture(
        &self,
        runtime: &mut RuntimeState,
        entry: RadixResidentEntry,
        claim: NativeOffloadClaim,
        token_ids: &[i32],
        measured_bytes: Option<NonZeroU64>,
        state: &mut Option<PrefixCapture>,
    ) -> Result<ControlFlow<CaptureBreak, CaptureProgress>> {
        if self.durable_spill_sender().is_none() {
            return Ok(ControlFlow::Break(CaptureBreak::skipped()));
        }
        let bytes = if let Some(measured) = measured_bytes {
            measured.get()
        } else if skippy_runtime::supports_resident_full_state_export() {
            let Some(bytes) = runtime.resident_full_state_export_bytes(entry.seq_id, token_ids)?
            else {
                return Ok(ControlFlow::Break(CaptureBreak::skipped()));
            };
            bytes
        } else {
            // A legacy bundle must restore the prefix to learn its size. Offer
            // an upper bound so it restores once, only after admission.
            MAX_CAPTURE_BYTES
        };
        if bytes == 0 || bytes > MAX_CAPTURE_BYTES {
            return Ok(ControlFlow::Break(CaptureBreak::skipped()));
        }
        let (Some(tokens), Some(bytes)) =
            (NonZeroUsize::new(token_ids.len()), NonZeroU64::new(bytes))
        else {
            return Ok(ControlFlow::Break(CaptureBreak::skipped()));
        };
        *state = Some(PrefixCapture::FullState(Box::new(
            PendingFullStateCapture {
                entry,
                claim,
                offered_bytes: bytes,
            },
        )));
        Ok(ControlFlow::Continue(CaptureProgress {
            copied: 0,
            next: Some(PrefixCaptureShape {
                tokens,
                bytes,
                parent_tokens: None,
            }),
        }))
    }

    /// Offer a finished copy to the durable writer once. The runtime lock is
    /// held here, so a full queue is never waited for: with a deadline that
    /// still has time the copy is kept as the capture's next step, otherwise
    /// it is dropped and its reservation and claim released. The sender is
    /// taken afresh and dropped at the end of the attempt: a paused capture
    /// must not keep the spill channel open, because the cache can lose its
    /// last owner on this scheduler thread and its drop joins the spill
    /// worker before the paused captures are dropped.
    fn offer_finished_capture(
        &self,
        finished: FinishedCapture,
        state: &mut Option<PrefixCapture>,
        wait_until: Option<Instant>,
        copied: u64,
    ) -> ControlFlow<CaptureBreak, CaptureProgress> {
        let FinishedCapture {
            pending,
            reservation,
            claim,
        } = finished;
        let offer = self
            .durable_spill_sender()
            .map_or(SpillOffer::Refused, |sender| {
                sender.send_reserved(pending, reservation, claim)
            });
        match offer {
            SpillOffer::Queued => ControlFlow::Break(CaptureBreak::completed(true, copied)),
            SpillOffer::Refused => ControlFlow::Break(CaptureBreak::completed(false, copied)),
            SpillOffer::Full(refused) => match wait_until {
                None => ControlFlow::Break(CaptureBreak::completed(false, copied)),
                Some(deadline) if Instant::now() < deadline => {
                    *state = Some(PrefixCapture::Pending(Box::new(FinishedCapture {
                        pending: refused.pending,
                        reservation: refused.reservation,
                        claim: refused.claim,
                    })));
                    ControlFlow::Continue(CaptureProgress { copied, next: None })
                }
                Some(_) => ControlFlow::Break(CaptureBreak::completed(false, copied)),
            },
        }
    }

    /// The capture's target, prepared under the runtime lock: capabilities,
    /// the record writer's presence, the tier, and the offload claim.
    fn prepare_native_offload_target(
        &self,
        namespace: &str,
        token_ids: &[i32],
    ) -> Option<(MemoryCacheCapabilities, NativeOffloadClaim)> {
        let capabilities = self.loaded_memory_cache?;
        let _sender = self.durable_spill_sender()?;
        self.l3.as_ref()?;
        let claim = NativeOffloadClaim::acquire(&self.inflight_records, namespace, token_ids)?;
        Some((capabilities, claim))
    }

    /// The record writer's durable-spill sender, for the step that reserves
    /// or sends with it. A paused capture keeps no clone: the cache can lose
    /// its last owner on this scheduler thread, and its drop joins the spill
    /// worker before the paused captures are dropped.
    fn durable_spill_sender(&self) -> Option<DurableSpillSender> {
        self.exact_state_record_worker
            .durable_sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Length of the longest durable record covering `token_ids`, verified
    /// against the L3 index. A record only covers the prefix when its payload
    /// restores the representation the caller expects: a native-KV consumer
    /// needs a native passthrough or cachegen page, not a recurrent-only one.
    pub(super) fn durable_covering_len(
        &self,
        namespace: &str,
        token_ids: &[i32],
        expects_native_kv: bool,
    ) -> Option<u64> {
        durable_covering_len(self.l3.as_ref()?, namespace, token_ids, expects_native_kv)
    }

    /// Export a prefix's whole state in one copy, ready to offer to the
    /// writer. Nothing is exported without the writer's reservation. The
    /// offload claim comes prepared, so the checkpoint revalidation the
    /// caller probed has already answered off the runtime lock.
    fn export_resident_full_state(
        &self,
        runtime: &mut RuntimeState,
        namespace: &str,
        token_ids: &[i32],
        pending: PendingFullStateCapture,
    ) -> Result<Option<(FinishedCapture, u64)>> {
        let PendingFullStateCapture {
            entry,
            claim,
            offered_bytes,
        } = pending;
        let Some(sender) = self.durable_spill_sender() else {
            return Ok(None);
        };
        // A page leaves out cell tiers beside the attention cells, so whole state is
        // the one complete export: a lane that borrows the prefix reads it.
        let Some((state, reservation)) =
            runtime.export_resident_full_state(entry.seq_id, token_ids, |bytes| {
                (bytes <= offered_bytes.get())
                    .then(|| sender.try_reserve(bytes))
                    .flatten()
            })?
        else {
            return Ok(None);
        };
        let payload = ExactStatePayload::full_state(state);
        let copied = payload.byte_len();
        Ok(Some((
            FinishedCapture {
                pending: PendingDurableSpill {
                    page_id: entry.page_id,
                    payload: payload.into(),
                    extra: ExactStateExtra::default(),
                    namespace: namespace.to_owned(),
                    token_ids: token_ids.to_vec(),
                    l3_cost: None,
                    native_raw: true,
                    chain: None,
                },
                reservation,
                claim: Some(claim),
            },
            copied,
        )))
    }

    /// Describe the prefix under the runtime lock and hand the off-lock
    /// questions to the probe thread: the checkpoint revalidation whenever
    /// the hint fired, and the durable ancestor when the record format lets
    /// the capture chain. The disk tier's index and manifest reads never
    /// run while the runtime is locked.
    fn describe_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        namespace: &str,
        token_ids: &[i32],
        entry: RadixResidentEntry,
    ) -> Result<CaptureStart> {
        let Some((capabilities, claim)) = self.prepare_native_offload_target(namespace, token_ids)
        else {
            return Ok(CaptureStart::Stopped);
        };
        let sequence = entry.seq_id;
        let tokens = entry.token_count;
        let full_desc = capabilities
            .resident_attention
            .then(|| runtime.resident_kv_page_desc(session, sequence, 0..tokens))
            .transpose()?;
        let recurrent_bytes = if capabilities.resident_checkpoint {
            runtime.resident_recurrent_state_bytes(session, sequence)?
        } else {
            0
        };
        // Only a single-component page chains: a composite page reuses rows
        // as they fall out of the window, so a range of it is not a suffix
        // of an earlier record. The durable coverage probe runs whatever the
        // page or record format, including after a restart.
        let delta = if let Some(desc) = full_desc.as_ref()
            && self.record_format == L3RecordFormat::AppendOnlyDelta
            && !desc.has_sliding_window_component()
            && let Some((_, geometry)) = self
                .l3
                .as_ref()
                .zip(kv_page_geometry(desc, desc.payload_bytes))
        {
            Some(DeltaChain {
                desc: desc.clone(),
                min_tokens: self.checkpoint_policy.min_tokens,
                window_rows: geometry.window_rows,
                runs: geometry.blocks.len(),
            })
        } else {
            None
        };
        if let Some(result) =
            self.spawn_ancestor_probe(namespace, token_ids, capabilities.resident_attention, delta)
        {
            return Ok(CaptureStart::Probing(Box::new(AncestorProbe {
                entry,
                full_desc,
                recurrent_bytes,
                claim,
                result,
            })));
        }
        self.launch_prefix_capture(
            runtime,
            session,
            namespace,
            token_ids,
            DescribedPrefix {
                entry,
                full_desc,
                recurrent_bytes,
                claim,
            },
            Ancestor::None,
        )
    }

    /// Start the probe thread that checks whether L3 already covers the prefix
    /// and, when the capture can chain, locates a durable ancestor. `None`
    /// when the thread could not start: the caller captures whole.
    fn spawn_ancestor_probe(
        &self,
        namespace: &str,
        token_ids: &[i32],
        expects_native_kv: bool,
        delta: Option<DeltaChain>,
    ) -> Option<std::sync::mpsc::Receiver<AncestorProbeAnswer>> {
        let job = AncestorProbeJob {
            l3: self.l3.clone()?,
            namespace: namespace.to_owned(),
            token_ids: token_ids.to_vec(),
            expects_native_kv,
            delta,
        };
        let (result, receiver) = std::sync::mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("l3-ancestor-probe".into())
            .spawn(move || {
                let _ = result.send(job.run());
            });
        spawned.ok().map(|_| receiver)
    }

    /// Finish preparing a described prefix once its ancestor is known: the
    /// range the capture takes is described under the lock, and the copy
    /// is queued with the record writer's reservation.
    fn launch_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        namespace: &str,
        token_ids: &[i32],
        prefix: DescribedPrefix,
        ancestor: Ancestor,
    ) -> Result<CaptureStart> {
        let sequence = prefix.entry.seq_id;
        let tokens = token_ids.len() as u64;
        let plan = match (ancestor, prefix.full_desc.as_ref()) {
            (Ancestor::Durable, _) => return Ok(CaptureStart::Durable),
            (Ancestor::None, _) => None,
            (
                Ancestor::Extend {
                    location,
                    from_token,
                },
                Some(desc),
            ) => {
                let range_desc = match runtime.resident_kv_page_desc(
                    session,
                    sequence,
                    from_token..tokens,
                ) {
                    Ok(range_desc) => range_desc,
                    Err(error) => {
                        tracing::debug!(%error, "durable capture range is not resident; capturing the whole prefix");
                        return self
                            .launch_whole_prefix(runtime, session, namespace, token_ids, prefix);
                    }
                };
                let expected = kv_range_descriptor(desc, from_token);
                if expected.as_ref() != Some(&range_desc) {
                    tracing::debug!(
                        "native KV layout changed during capture; capturing the whole prefix"
                    );
                    return self
                        .launch_whole_prefix(runtime, session, namespace, token_ids, prefix);
                }
                Some(DeltaCapturePlan {
                    from_token,
                    range_desc,
                    parent: ChainRef::for_ancestor(&location),
                })
            }
            (Ancestor::Extend { .. }, None) => None,
        };
        self.launch_with_plan(runtime, session, namespace, token_ids, prefix, plan)
    }

    fn launch_whole_prefix(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        namespace: &str,
        token_ids: &[i32],
        prefix: DescribedPrefix,
    ) -> Result<CaptureStart> {
        self.launch_with_plan(runtime, session, namespace, token_ids, prefix, None)
    }

    fn launch_with_plan(
        &self,
        _runtime: &mut RuntimeState,
        _session: &str,
        _namespace: &str,
        _token_ids: &[i32],
        prefix: DescribedPrefix,
        plan: Option<DeltaCapturePlan>,
    ) -> Result<CaptureStart> {
        let DescribedPrefix {
            entry,
            full_desc,
            recurrent_bytes,
            claim,
        } = prefix;
        // The bytes this capture holds: the rows beyond the ancestor, or the
        // whole page. The recurrent checkpoint rides along whole either way.
        let kv_bytes = plan.as_ref().map_or_else(
            || full_desc.as_ref().map_or(0, |desc| desc.payload_bytes),
            |plan| plan.range_desc.payload_bytes,
        );
        let bytes = kv_bytes
            .checked_add(recurrent_bytes as u64)
            .context("native offload size overflow")?;
        if bytes == 0 || bytes > MAX_CAPTURE_BYTES {
            return Ok(CaptureStart::Stopped);
        }
        let step_bytes = CAPTURE_STEP_BYTES as u64;
        let attention = match full_desc.clone() {
            Some(full) => {
                let attention = match plan.as_ref() {
                    Some(plan) => {
                        AttentionCapture::new_range(full, plan.range_desc.clone(), step_bytes)?
                    }
                    None => AttentionCapture::new(full, step_bytes)?,
                };
                let Some(attention) = attention else {
                    return Ok(CaptureStart::Stopped);
                };
                Some(attention)
            }
            None => None,
        };
        // Reserve room for simultaneous source slices and their assembled
        // payload. The serving scheduler never allocates the assembled copy.
        let reserved = 2 * bytes;
        let Some(reservation) = self
            .durable_spill_sender()
            .and_then(|sender| sender.try_reserve(reserved))
        else {
            return Ok(CaptureStart::Stopped);
        };
        let (capture_from, chain) = plan
            .map(|plan| (Some(plan.from_token), Some(plan.parent)))
            .unwrap_or_default();
        Ok(CaptureStart::Running(Box::new(NativePrefixCapture {
            entry,
            full_desc,
            chain,
            payload: NativeCapturePayload {
                attention,
                capture_from,
                recurrent_bytes,
                recurrent_copied: 0,
                recurrent_chunks: Vec::new(),
            },
            reservation,
            claim,
        })))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kv_integration) struct CaptureBreak {
    pub committed: bool,
    pub copied: u64,
}

impl CaptureBreak {
    const fn skipped() -> Self {
        Self {
            committed: false,
            copied: 0,
        }
    }

    const fn completed(committed: bool, copied: u64) -> Self {
        Self { committed, copied }
    }
}

/// What a capture step copied, and what its next step copies once the
/// capture knows it: the step planner's view of the capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kv_integration) struct CaptureProgress {
    pub copied: u64,
    pub next: Option<PrefixCaptureShape>,
}

fn nothing_copied() -> ControlFlow<CaptureBreak, CaptureProgress> {
    ControlFlow::Continue(CaptureProgress {
        copied: 0,
        next: None,
    })
}

#[derive(Clone, Copy)]
pub(super) struct ShutdownCaptureSizing {
    pub(super) deadline: Instant,
    pub(super) measured_bytes: Option<NonZeroU64>,
}

pub(super) struct PendingFullStateCapture {
    entry: RadixResidentEntry,
    claim: NativeOffloadClaim,
    offered_bytes: NonZeroU64,
}

/// A durable capture in progress: the ancestor being located off the runtime
/// lock, the prefix being copied step by step, a sized full-state export
/// awaiting admission, or the copy finished and waiting for room in the
/// writer's queue.
pub(super) enum PrefixCapture {
    Probing(Box<AncestorProbe>),
    Running(Box<NativePrefixCapture>),
    FullState(Box<PendingFullStateCapture>),
    Pending(Box<FinishedCapture>),
}

const _: () = assert!(std::mem::size_of::<PrefixCapture>() <= 32);

/// A copy the capture finished, with the credits it still holds. The writer
/// takes them with the copy once it is queued; until then the capture keeps
/// them so a later step can offer the copy again without exporting twice.
pub(super) struct FinishedCapture {
    pending: PendingDurableSpill,
    reservation: DurableSpillReservation,
    claim: Option<NativeOffloadClaim>,
}

impl NativePrefixCapture {
    /// What the next step copies. A capture extends the ancestor its chain
    /// names only while that record holds fewer tokens than this one.
    fn offer(&self, tokens: usize) -> Option<PrefixCaptureShape> {
        let tokens = NonZeroUsize::new(tokens)?;
        Some(PrefixCaptureShape {
            tokens,
            bytes: NonZeroU64::new(self.payload.step_bytes())?,
            parent_tokens: self
                .chain
                .as_ref()
                .map(|chain| chain.parent_token_count)
                .and_then(|parent_tokens| usize::try_from(parent_tokens).ok())
                .and_then(NonZeroUsize::new)
                .filter(|parent_tokens| parent_tokens.get() < tokens.get()),
        })
    }
}

/// A capture whose durable ancestor — or whose checkpoint revalidation — is
/// being answered on another thread. The offload claim is held across the
/// probe, so a second offer of the same prefix waits rather than racing it;
/// the spill sender is not, so a probe still pending when the cache drops
/// leaves the spill worker's channel closed.
pub(super) struct AncestorProbe {
    entry: RadixResidentEntry,
    full_desc: Option<RuntimeKvPageDesc>,
    recurrent_bytes: usize,
    claim: NativeOffloadClaim,
    result: std::sync::mpsc::Receiver<AncestorProbeAnswer>,
}

/// A prefix described under the runtime lock, waiting for its ancestor before
/// the copy is laid out.
struct DescribedPrefix {
    entry: RadixResidentEntry,
    full_desc: Option<RuntimeKvPageDesc>,
    recurrent_bytes: usize,
    claim: NativeOffloadClaim,
}

/// What the ancestor probe found.
enum Ancestor {
    /// Nothing to extend: the prefix is captured whole.
    None,
    /// A durable record already holds every token of the prefix.
    Durable,
    /// The record whose rows the capture follows, and the first token it takes.
    Extend {
        location: L3Location,
        from_token: u64,
    },
}

/// How a capture proceeds once its prefix is described.
enum CaptureStart {
    /// The ancestor is still being located.
    Probing(Box<AncestorProbe>),
    /// The capture copies the prefix step by step.
    Running(Box<NativePrefixCapture>),
    /// The prefix is already durable in full.
    Durable,
    /// Nothing is captured this time.
    Stopped,
}

impl From<Box<AncestorProbe>> for DescribedPrefix {
    fn from(probe: Box<AncestorProbe>) -> Self {
        let AncestorProbe {
            entry,
            full_desc,
            recurrent_bytes,
            claim,
            result: _,
        } = *probe;
        Self {
            entry,
            full_desc,
            recurrent_bytes,
            claim,
        }
    }
}

/// Length of the longest durable record covering `token_ids`, verified
/// against the L3 index. A record only covers the prefix when its payload
/// restores the representation the caller expects: a native-KV consumer
/// needs a native passthrough or cachegen page, not a recurrent-only one.
/// Free so the ancestor probe answers the same question off the runtime
/// lock.
fn durable_covering_len(
    l3: &L3Tier,
    namespace: &str,
    token_ids: &[i32],
    expects_native_kv: bool,
) -> Option<u64> {
    let location = l3.locate_longest(namespace, token_ids, 1).ok().flatten()?;
    let restorable = !expects_native_kv || location.native_kv_passthrough || location.cachegen_kv;
    (restorable && location.token_count >= token_ids.len() as u64).then_some(location.token_count)
}

/// Whether the tier already holds the whole prefix in a restorable form and,
/// when not, the durable ancestor a delta capture can extend. Runs on its own
/// thread: the tier's index and manifest reads never wait for the runtime lock.
struct AncestorProbeJob {
    l3: std::sync::Arc<L3Tier>,
    namespace: String,
    token_ids: Vec<i32>,
    expects_native_kv: bool,
    /// What the capture would chain on; `None` when this capture cannot
    /// extend an ancestor and the probe only checks coverage.
    delta: Option<DeltaChain>,
}

/// What the ancestor probe found.
struct AncestorProbeAnswer {
    /// The durable tier already holds the prefix in a restorable form: the
    /// capture has nothing left to record.
    covered: bool,
    ancestor: Ancestor,
}

/// The chaining inputs a delta capture probes with: the page it would cut,
/// and the window geometry its segments must continue.
struct DeltaChain {
    desc: RuntimeKvPageDesc,
    min_tokens: u64,
    window_rows: u64,
    runs: usize,
}

impl DeltaChain {
    /// Classify an already-located durable record: exact-length restorable
    /// records (native passthrough or cachegen) already cover the prefix,
    /// while shorter native passthrough records with matching layout may be
    /// extended as a delta.
    fn resolve_location(self, l3: &L3Tier, ancestor: L3Location, tokens: u64) -> Ancestor {
        let Self {
            desc,
            min_tokens,
            window_rows,
            runs,
        } = self;
        if ancestor.token_count == tokens
            && (ancestor.native_kv_passthrough || ancestor.cachegen_kv)
        {
            return Ancestor::Durable;
        }
        if !ancestor.native_kv_passthrough
            || ancestor.cachegen_kv
            || ancestor.token_count < min_tokens
            || ancestor.token_count > tokens
        {
            return Ancestor::None;
        }
        let ancestor_desc = ancestor
            .kv_desc_json
            .as_deref()
            .and_then(|json| serde_json::from_str::<RuntimeKvPageDesc>(json).ok());
        let Some(ancestor_desc) = ancestor_desc else {
            return Ancestor::None;
        };
        if !same_kv_layout(&ancestor_desc, &desc) {
            return Ancestor::None;
        }
        let from_token = l3
            .delta_capture_start(&ancestor, window_rows, runs)
            .ok()
            .flatten()
            .filter(|from| *from > 0);
        match from_token {
            Some(from_token) => Ancestor::Extend {
                location: ancestor,
                from_token,
            },
            None => Ancestor::None,
        }
    }
}

impl AncestorProbeJob {
    fn run(self) -> AncestorProbeAnswer {
        let Self {
            l3,
            namespace,
            token_ids,
            expects_native_kv,
            delta,
        } = self;
        let max_probes = if delta.is_some() { 4 } else { 1 };
        let location = match l3.locate_longest(&namespace, &token_ids, max_probes) {
            Ok(Some(location)) => location,
            Ok(None) => {
                return AncestorProbeAnswer {
                    covered: false,
                    ancestor: Ancestor::None,
                };
            }
            Err(error) => {
                tracing::debug!(%error, "durable ancestor lookup failed; capturing the whole prefix");
                return AncestorProbeAnswer {
                    covered: false,
                    ancestor: Ancestor::None,
                };
            }
        };
        let tokens = token_ids.len() as u64;
        let restorable =
            !expects_native_kv || location.native_kv_passthrough || location.cachegen_kv;
        if restorable && location.token_count >= tokens {
            return AncestorProbeAnswer {
                covered: true,
                ancestor: Ancestor::None,
            };
        }
        let ancestor = delta.map_or(Ancestor::None, |delta| {
            delta.resolve_location(&l3, location, tokens)
        });
        AncestorProbeAnswer {
            covered: false,
            ancestor,
        }
    }
}

/// A capture that extends a durable record: the attention rows from
/// `from_token` and the record whose rows they follow.
struct DeltaCapturePlan {
    from_token: u64,
    range_desc: RuntimeKvPageDesc,
    parent: ChainRef,
}

/// Whether `ancestor` describes the same KV layout as `current`: every field
/// but the rows each covers.
pub(super) fn same_kv_layout(ancestor: &RuntimeKvPageDesc, current: &RuntimeKvPageDesc) -> bool {
    let mut ancestor = ancestor.clone();
    ancestor.token_start = current.token_start;
    ancestor.token_count = current.token_count;
    ancestor.payload_bytes = current.payload_bytes;
    ancestor == *current
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_integration::config::durable_spill::{SpillOutcome, spill_exact_record_to_l3};

    fn test_kv_desc(token_count: u64) -> RuntimeKvPageDesc {
        RuntimeKvPageDesc {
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

    #[test]
    fn ancestor_probe_detects_post_restart_full_snapshot_coverage() {
        let root = tempfile::tempdir().unwrap();
        let tokens: Vec<i32> = (1..=32).collect();
        let tier =
            L3Tier::open(root.path(), 16 << 20, "blake3:probe-test".to_owned(), 4096).unwrap();
        let pending = PendingDurableSpill {
            page_id: "full-snapshot-32".to_owned(),
            payload: ExactStatePayload::kv_recurrent(vec![7_u8; 32 * 32], Vec::new()).into(),
            extra: ExactStateExtra {
                kv_desc: Some(test_kv_desc(32)),
            },
            namespace: "model".to_owned(),
            token_ids: tokens.clone(),
            native_raw: true,
            chain: None,
            l3_cost: None,
        };
        assert!(matches!(
            spill_exact_record_to_l3(&tier, false, pending),
            SpillOutcome::Spilled
        ));
        drop(tier);

        // Fresh L3Tier with no in-memory checkpoint hints and delta == None (FullSnapshot).
        let reopened = Arc::new(
            L3Tier::open(root.path(), 16 << 20, "blake3:probe-test".to_owned(), 4096).unwrap(),
        );
        let answer = AncestorProbeJob {
            l3: reopened,
            namespace: "model".to_owned(),
            token_ids: tokens,
            expects_native_kv: true,
            delta: None,
        }
        .run();
        assert!(
            answer.covered,
            "post-restart FullSnapshot probe must detect durable L3 coverage"
        );
    }

    #[test]
    fn delta_chain_treats_exact_cachegen_record_as_durable_and_shorter_as_none() {
        let root = tempfile::tempdir().unwrap();
        let tier = L3Tier::open(root.path(), 16 << 20, "blake3:cg-test".to_owned(), 4096).unwrap();
        let make_delta = |tokens: u64| DeltaChain {
            desc: test_kv_desc(tokens),
            min_tokens: 1,
            window_rows: 16,
            runs: 2,
        };
        let mut exact = L3Location {
            namespace_key: "ns".to_owned(),
            manifest_key: "m".to_owned(),
            prefix_key: "p".to_owned(),
            token_count: 32,
            manifest_version: 5,
            kv_bytes: 1024,
            kv_decoded_bytes: 1024,
            kv_desc_json: None,
            native_kv_passthrough: false,
            cachegen_kv: true,
        };
        assert!(matches!(
            make_delta(32).resolve_location(&tier, exact.clone(), 32),
            Ancestor::Durable
        ));
        exact.token_count = 16;
        assert!(matches!(
            make_delta(32).resolve_location(&tier, exact, 32),
            Ancestor::None
        ));
    }
}
