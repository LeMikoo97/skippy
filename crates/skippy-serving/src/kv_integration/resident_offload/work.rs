//! A durable capture owns the host bytes it has copied. A resident entry can
//! leave L1 between steps. Its eviction cancels the unfinished copy and never
//! runs or waits for the exporter.

use std::ops::ControlFlow;

use anyhow::{Context, ensure};
use skippy_cache::ChainRef;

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
        state: &mut Option<NativePrefixCapture>,
    ) -> Result<ControlFlow<bool>> {
        let entry = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_exact(&identity.namespace, &identity.token_ids)
            .map(|entry| entry.value);
        let Some(entry) = entry else {
            return Ok(ControlFlow::Break(false));
        };
        let Some(capture) = state.as_mut() else {
            if self.durable_payload == Some(StagePrefixCachePayload::FullState) {
                return Ok(ControlFlow::Break(
                    self.capture_resident_full_state(runtime, identity, entry)?,
                ));
            }
            return Ok(
                match self.prepare_prefix_capture(runtime, session, identity, entry)? {
                    PrefixCapture::Running(capture) => {
                        *state = Some(*capture);
                        ControlFlow::Continue(())
                    }
                    PrefixCapture::Durable => ControlFlow::Break(true),
                    PrefixCapture::Stopped => ControlFlow::Break(false),
                },
            );
        };
        if capture.entry.seq_id != entry.seq_id || capture.entry.page_id != entry.page_id {
            return Ok(ControlFlow::Break(false));
        }
        if capture.payload.step(runtime, session, entry.seq_id)? {
            return Ok(ControlFlow::Continue(()));
        }

        let capture = state.take().context("missing durable prefix capture")?;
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
    ) -> Option<(
        DurableSpillSender,
        MemoryCacheCapabilities,
        NativeOffloadClaim,
    )> {
        let sender = self
            .exact_state_record_worker
            .durable_sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()?;
        let capabilities = self.loaded_memory_cache?;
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
        Some((sender, capabilities, claim))
    }

    fn capture_resident_full_state(
        &self,
        runtime: &mut RuntimeState,
        identity: &PrefillKvIdentity,
        entry: RadixResidentEntry,
    ) -> Result<bool> {
        let Some((sender, _, claim)) = self.prepare_native_offload_target(identity) else {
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

    fn prepare_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        identity: &PrefillKvIdentity,
        entry: RadixResidentEntry,
    ) -> Result<PrefixCapture> {
        let Some((sender, capabilities, claim)) = self.prepare_native_offload_target(identity)
        else {
            return Ok(PrefixCapture::Stopped);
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
        let delta = match full_desc.as_ref() {
            Some(desc) => self.delta_capture_plan(runtime, session, sequence, identity, desc)?,
            None => DeltaCapture::Whole,
        };
        if matches!(delta, DeltaCapture::Durable) {
            return Ok(PrefixCapture::Durable);
        }
        let plan = match delta {
            DeltaCapture::Extend(plan) => Some(plan),
            _ => None,
        };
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
            return Ok(PrefixCapture::Stopped);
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
                    return Ok(PrefixCapture::Stopped);
                };
                Some(attention)
            }
            None => None,
        };
        // Reserve room for simultaneous source slices and their assembled
        // payload. The serving scheduler never allocates the assembled copy.
        let reserved = 2 * bytes;
        let Some(reservation) = sender.try_reserve(reserved) else {
            return Ok(PrefixCapture::Stopped);
        };
        let (capture_from, chain) = plan
            .map(|plan| (Some(plan.from_token), Some(plan.parent)))
            .unwrap_or_default();
        Ok(PrefixCapture::Running(Box::new(NativePrefixCapture {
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

    /// The durable ancestor a capture of `desc` extends. Only a
    /// single-component page is extended: its cells are position-stable, so
    /// the rows before the capture start are the bytes the ancestor holds. A
    /// composite page carries a sliding-window component that reuses rows as
    /// they fall out of the window, so its rows below a position do not stay
    /// resident and a range of it is not a suffix of an earlier record; that
    /// page is captured whole. So is any prefix whose ancestor is shorter
    /// than the checkpoint minimum, is not a native KV record of the same
    /// layout, or was cut on windows this page cannot continue.
    fn delta_capture_plan(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        sequence: i32,
        identity: &PrefillKvIdentity,
        desc: &RuntimeKvPageDesc,
    ) -> Result<DeltaCapture> {
        if !self.delta_capture || desc.has_sliding_window_component() {
            return Ok(DeltaCapture::Whole);
        }
        let Some(l3) = self.l3.as_ref() else {
            return Ok(DeltaCapture::Whole);
        };
        let ancestor = match l3.locate_longest(&identity.namespace, &identity.token_ids, 4) {
            Ok(ancestor) => ancestor,
            Err(error) => {
                tracing::debug!(%error, "durable ancestor lookup failed; capturing the whole prefix");
                return Ok(DeltaCapture::Whole);
            }
        };
        let Some(ancestor) = ancestor else {
            return Ok(DeltaCapture::Whole);
        };
        let tokens = identity.token_ids.len() as u64;
        if !ancestor.native_kv_passthrough
            || ancestor.cachegen_kv
            || ancestor.token_count < self.checkpoint_policy.min_tokens
            || ancestor.token_count > tokens
        {
            return Ok(DeltaCapture::Whole);
        }
        let ancestor_desc = ancestor
            .kv_desc_json
            .as_deref()
            .and_then(|json| serde_json::from_str::<RuntimeKvPageDesc>(json).ok());
        let Some(ancestor_desc) = ancestor_desc else {
            return Ok(DeltaCapture::Whole);
        };
        if !same_kv_layout(&ancestor_desc, desc) {
            return Ok(DeltaCapture::Whole);
        }
        if ancestor.token_count == tokens {
            return Ok(DeltaCapture::Durable);
        }
        let Some(geometry) = kv_page_geometry(desc, desc.payload_bytes) else {
            return Ok(DeltaCapture::Whole);
        };
        let from_token = l3
            .delta_capture_start(&ancestor, geometry.window_rows, geometry.blocks.len())
            .ok()
            .flatten();
        let Some(from_token) = from_token.filter(|from| *from > 0) else {
            return Ok(DeltaCapture::Whole);
        };
        let range_desc = match runtime.resident_kv_page_desc(session, sequence, from_token..tokens)
        {
            Ok(range_desc) => range_desc,
            Err(error) => {
                tracing::debug!(%error, "durable capture range is not resident; capturing the whole prefix");
                return Ok(DeltaCapture::Whole);
            }
        };
        let expected = kv_range_descriptor(desc, from_token);
        if expected.as_ref() != Some(&range_desc) {
            tracing::debug!("native KV layout changed during capture; capturing the whole prefix");
            return Ok(DeltaCapture::Whole);
        }
        Ok(DeltaCapture::Extend(DeltaCapturePlan {
            from_token,
            range_desc,
            parent: ChainRef::for_ancestor(&ancestor),
        }))
    }
}

/// How a durable capture of a resident prefix proceeds.
enum PrefixCapture {
    /// The capture copies the prefix step by step.
    Running(Box<NativePrefixCapture>),
    /// The prefix is already durable in full.
    Durable,
    /// Nothing is captured this time.
    Stopped,
}

enum DeltaCapture {
    /// Copy the whole prefix.
    Whole,
    /// Copy only the rows beyond the ancestor.
    Extend(DeltaCapturePlan),
    /// The ancestor already holds every token of the prefix.
    Durable,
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
