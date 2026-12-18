//! A durable capture owns the host bytes it has copied. A resident entry can
//! leave L1 between steps. Its eviction cancels the unfinished copy and never
//! runs or waits for the exporter.

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::ControlFlow;

use anyhow::{Context, bail, ensure};
use skippy_cache::{ChainRef, L3Location, L3Tier};
use skippy_protocol::L3RecordFormat;

use crate::runtime_state::PrefixCaptureShape;

use super::kv_chunks::AttentionCapture;
use super::*;
use crate::kv_integration::config::durable_spill::{
    DurableSpillPayload, DurableSpillReservation, DurableSpillSender, PendingDurableSpill,
};
use crate::kv_integration::config::{kv_page_geometry, kv_range_descriptor};

const CAPTURE_STEP_BYTES: usize = 8 * 1024 * 1024;
const MAX_CAPTURE_BYTES: u64 = 1024 * 1024 * 1024;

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
    pub(super) fn advance_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        identity: &PrefillKvIdentity,
        state: &mut Option<PrefixCapture>,
    ) -> Result<ControlFlow<bool, CaptureProgress>> {
        let entry = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_exact(&identity.namespace, &identity.token_ids)
            .map(|entry| entry.value);
        let Some(entry) = entry else {
            return Ok(ControlFlow::Break(false));
        };
        match state.as_mut() {
            None => {
                if self.durable_payload == Some(StagePrefixCachePayload::FullState) {
                    return Ok(ControlFlow::Break(
                        self.capture_resident_full_state(runtime, identity, entry)?,
                    ));
                }
                return Ok(
                    match self.describe_prefix_capture(runtime, session, identity, entry)? {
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
                            let next = capture.offer(identity.token_ids.len());
                            *state = Some(PrefixCapture::Running(capture));
                            ControlFlow::Continue(CaptureProgress { copied: 0, next })
                        }
                        CaptureStart::Durable => ControlFlow::Break(true),
                        CaptureStart::Stopped => ControlFlow::Break(false),
                    },
                );
            }
            Some(PrefixCapture::Probing(probe)) => {
                if probe.entry.seq_id != entry.seq_id || probe.entry.page_id != entry.page_id {
                    return Ok(ControlFlow::Break(false));
                }
                let ancestor = match probe.result.try_recv() {
                    Ok(ancestor) => ancestor,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        return Ok(nothing_copied());
                    }
                    // The probe thread ended without an answer: capture whole.
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => Ancestor::None,
                };
                let Some(PrefixCapture::Probing(probe)) = state.take() else {
                    bail!("probing capture vanished");
                };
                return Ok(
                    match self.launch_prefix_capture(
                        runtime,
                        session,
                        identity,
                        probe.into(),
                        ancestor,
                    )? {
                        // The capture was described with its ancestor unknown only
                        // to wait for the probe; a launched capture never probes again.
                        CaptureStart::Probing(_) => ControlFlow::Break(false),
                        CaptureStart::Running(capture) => {
                            // As in the setup arm: the first data copy is
                            // offered so the step policy prices it too.
                            let next = capture.offer(identity.token_ids.len());
                            *state = Some(PrefixCapture::Running(capture));
                            ControlFlow::Continue(CaptureProgress { copied: 0, next })
                        }
                        CaptureStart::Durable => ControlFlow::Break(true),
                        CaptureStart::Stopped => ControlFlow::Break(false),
                    },
                );
            }
            Some(PrefixCapture::Running(capture)) => {
                if capture.entry.seq_id != entry.seq_id || capture.entry.page_id != entry.page_id {
                    return Ok(ControlFlow::Break(false));
                }
                let copied_before = capture.payload.copied_bytes();
                if capture.payload.step(runtime, session, entry.seq_id)? {
                    return Ok(ControlFlow::Continue(CaptureProgress {
                        copied: capture.payload.copied_bytes() - copied_before,
                        next: capture.offer(identity.token_ids.len()),
                    }));
                }
            }
        }
        let Some(PrefixCapture::Running(capture)) = state.take() else {
            bail!("missing durable prefix capture");
        };
        // A paused capture must not keep the spill channel open. The cache
        // can lose its last owner on this scheduler thread, and its drop
        // joins the spill worker before the paused captures are dropped.
        let sender = self
            .exact_state_record_worker
            .durable_sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sender) = sender.as_ref() else {
            return Ok(ControlFlow::Break(false));
        };
        Ok(ControlFlow::Break(sender.send_reserved(
            PendingDurableSpill {
                page_id: entry.page_id,
                payload: DurableSpillPayload::Native(capture.payload),
                extra: ExactStateExtra {
                    kv_desc: capture.full_desc,
                },
                namespace: identity.namespace.clone(),
                token_ids: identity.token_ids.to_vec(),
                l3_cost: None,
                native_raw: true,
                chain: capture.chain,
            },
            capture.reservation,
            capture.claim,
        )))
    }

    fn prepare_native_offload_target(
        &self,
        identity: &PrefillKvIdentity,
    ) -> Option<(MemoryCacheCapabilities, NativeOffloadClaim)> {
        let capabilities = self.loaded_memory_cache?;
        let sender = self.durable_spill_sender()?;
        if self.l3.is_none()
            || sender.has_native_checkpoint(&identity.namespace, &identity.token_ids)
        {
            return None;
        }
        let claim = NativeOffloadClaim::acquire(
            &self.inflight_records,
            &identity.namespace,
            &identity.token_ids,
        )?;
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

    fn capture_resident_full_state(
        &self,
        runtime: &mut RuntimeState,
        identity: &PrefillKvIdentity,
        entry: RadixResidentEntry,
    ) -> Result<bool> {
        let Some(sender) = self.durable_spill_sender() else {
            return Ok(false);
        };
        let Some((_, claim)) = self.prepare_native_offload_target(identity) else {
            return Ok(false);
        };
        // A page leaves out cell tiers beside the attention cells, so whole state is
        // the one complete export: a lane that borrows the prefix reads it.
        let Some((state, reservation)) =
            runtime.export_resident_full_state(entry.seq_id, &identity.token_ids, |bytes| {
                sender.try_reserve(bytes)
            })?
        else {
            return Ok(false);
        };
        Ok(sender.send_reserved(
            PendingDurableSpill {
                page_id: entry.page_id,
                payload: ExactStatePayload::full_state(state).into(),
                extra: ExactStateExtra::default(),
                namespace: identity.namespace.clone(),
                token_ids: identity.token_ids.to_vec(),
                l3_cost: None,
                native_raw: true,
                chain: None,
            },
            reservation,
            claim,
        ))
    }

    /// Describe the prefix under the runtime lock and, when the record format
    /// lets the capture extend a durable ancestor, start locating that
    /// ancestor on its own thread: the disk tier's index and manifest reads
    /// never run while the runtime is locked.
    fn describe_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        identity: &PrefillKvIdentity,
        entry: RadixResidentEntry,
    ) -> Result<CaptureStart> {
        let Some((capabilities, claim)) = self.prepare_native_offload_target(identity) else {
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
        if let Some(desc) = full_desc.as_ref()
            && self.record_format == L3RecordFormat::AppendOnlyDelta
            && !desc.has_sliding_window_component()
            && let Some((l3, geometry)) = self
                .l3
                .as_ref()
                .zip(kv_page_geometry(desc, desc.payload_bytes))
        {
            let probe = AncestorProbeJob {
                l3: l3.clone(),
                namespace: identity.namespace.clone(),
                token_ids: identity.token_ids.to_vec(),
                desc: desc.clone(),
                min_tokens: self.checkpoint_policy.min_tokens,
                window_rows: geometry.window_rows,
                runs: geometry.blocks.len(),
            };
            let (result, receiver) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new()
                .name("l3-ancestor-probe".into())
                .spawn(move || {
                    let _ = result.send(probe.run());
                });
            if spawned.is_ok() {
                return Ok(CaptureStart::Probing(Box::new(AncestorProbe {
                    entry,
                    full_desc,
                    recurrent_bytes,
                    claim,
                    result: receiver,
                })));
            }
        }
        self.launch_prefix_capture(
            runtime,
            session,
            identity,
            DescribedPrefix {
                entry,
                full_desc,
                recurrent_bytes,
                claim,
            },
            Ancestor::None,
        )
    }

    /// Finish preparing a described prefix once its ancestor is known: the
    /// range the capture takes is described under the lock, and the copy
    /// is queued with the record writer's reservation.
    fn launch_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        identity: &PrefillKvIdentity,
        prefix: DescribedPrefix,
        ancestor: Ancestor,
    ) -> Result<CaptureStart> {
        let sequence = prefix.entry.seq_id;
        let tokens = identity.token_ids.len() as u64;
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
                        return self.launch_whole_prefix(runtime, session, identity, prefix);
                    }
                };
                let expected = kv_range_descriptor(desc, from_token);
                if expected.as_ref() != Some(&range_desc) {
                    tracing::debug!(
                        "native KV layout changed during capture; capturing the whole prefix"
                    );
                    return self.launch_whole_prefix(runtime, session, identity, prefix);
                }
                Some(DeltaCapturePlan {
                    from_token,
                    range_desc,
                    parent: ChainRef::for_ancestor(&location),
                })
            }
            (Ancestor::Extend { .. }, None) => None,
        };
        self.launch_with_plan(runtime, session, identity, prefix, plan)
    }

    fn launch_whole_prefix(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        identity: &PrefillKvIdentity,
        prefix: DescribedPrefix,
    ) -> Result<CaptureStart> {
        self.launch_with_plan(runtime, session, identity, prefix, None)
    }

    fn launch_with_plan(
        &self,
        _runtime: &mut RuntimeState,
        _session: &str,
        _identity: &PrefillKvIdentity,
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

/// What a capture step copied, and what its next step copies once the
/// capture knows it: the step planner's view of the capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kv_integration) struct CaptureProgress {
    pub copied: u64,
    pub next: Option<PrefixCaptureShape>,
}

fn nothing_copied() -> ControlFlow<bool, CaptureProgress> {
    ControlFlow::Continue(CaptureProgress {
        copied: 0,
        next: None,
    })
}

/// A durable capture in progress: the ancestor being located off the runtime
/// lock, or the prefix being copied step by step.
pub(super) enum PrefixCapture {
    Probing(Box<AncestorProbe>),
    Running(Box<NativePrefixCapture>),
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

/// A capture whose durable ancestor is being located on another thread. The
/// offload claim is held across the probe, so a second offer of the same
/// prefix waits rather than racing it; the spill sender is not, so a probe
/// still pending when the cache drops leaves the spill worker's channel
/// closed.
pub(super) struct AncestorProbe {
    entry: RadixResidentEntry,
    full_desc: Option<RuntimeKvPageDesc>,
    recurrent_bytes: usize,
    claim: NativeOffloadClaim,
    result: std::sync::mpsc::Receiver<Ancestor>,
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

/// The durable ancestor a capture of `desc` extends. Only a single-component
/// page is extended: its cells are position-stable, so the rows before the
/// capture start are the bytes the ancestor holds. A composite page carries a
/// sliding-window component that reuses rows as they fall out of the window,
/// so its rows below a position do not stay resident and a range of it is
/// not a suffix of an earlier record; that page is captured whole. So is any
/// prefix whose ancestor is shorter than the checkpoint minimum, is not a
/// native KV record of the same layout, or was cut on windows this page
/// cannot continue.
struct AncestorProbeJob {
    l3: std::sync::Arc<L3Tier>,
    namespace: String,
    token_ids: Vec<i32>,
    desc: RuntimeKvPageDesc,
    min_tokens: u64,
    window_rows: u64,
    runs: usize,
}

impl AncestorProbeJob {
    fn run(self) -> Ancestor {
        let Self {
            l3,
            namespace,
            token_ids,
            desc,
            min_tokens,
            window_rows,
            runs,
        } = self;
        let ancestor = match l3.locate_longest(&namespace, &token_ids, 4) {
            Ok(ancestor) => ancestor,
            Err(error) => {
                tracing::debug!(%error, "durable ancestor lookup failed; capturing the whole prefix");
                return Ancestor::None;
            }
        };
        let Some(ancestor) = ancestor else {
            return Ancestor::None;
        };
        let tokens = token_ids.len() as u64;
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
        if ancestor.token_count == tokens {
            return Ancestor::Durable;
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

/// A capture that extends a durable record: the attention rows from
/// `from_token` and the record whose rows they follow.
struct DeltaCapturePlan {
    from_token: u64,
    range_desc: RuntimeKvPageDesc,
    parent: ChainRef,
}

/// Whether `ancestor` describes the same KV layout as `current`: every field
/// but the rows each covers.
fn same_kv_layout(ancestor: &RuntimeKvPageDesc, current: &RuntimeKvPageDesc) -> bool {
    let mut ancestor = ancestor.clone();
    ancestor.token_start = current.token_start;
    ancestor.token_count = current.token_count;
    ancestor.payload_bytes = current.payload_bytes;
    ancestor == *current
}
