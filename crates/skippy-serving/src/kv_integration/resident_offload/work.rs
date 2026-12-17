//! A durable capture owns the host bytes it has copied. A resident entry can
//! leave L1 between steps. Its eviction cancels the unfinished copy and never
//! runs or waits for the exporter.

use std::ops::ControlFlow;

use anyhow::{Context, ensure};

use super::kv_chunks::AttentionCapture;
use super::*;
use crate::kv_integration::config::durable_spill::{
    DurableSpillPayload, DurableSpillReservation, DurableSpillSender, PendingDurableSpill,
};

const CAPTURE_STEP_BYTES: usize = 8 * 1024 * 1024;
const MAX_CAPTURE_BYTES: u64 = 1024 * 1024 * 1024;

pub(super) struct NativePrefixCapture {
    entry: RadixResidentEntry,
    full_desc: Option<RuntimeKvPageDesc>,
    payload: NativeCapturePayload,
    reservation: DurableSpillReservation,
    claim: NativeOffloadClaim,
}

#[derive(Debug)]
pub(in crate::kv_integration) struct NativeCapturePayload {
    attention: Option<AttentionCapture>,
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
        match self.attention {
            Some(attention) => Ok(ExactStatePayload::kv_recurrent(
                attention.assemble()?,
                recurrent,
            )),
            None => Ok(ExactStatePayload::recurrent_only(recurrent)),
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
            *state = self.prepare_prefix_capture(runtime, session, identity, entry)?;
            return Ok(if state.is_some() {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(false)
            });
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
    ) -> Result<Option<NativePrefixCapture>> {
        let Some((sender, capabilities, claim)) = self.prepare_native_offload_target(identity)
        else {
            return Ok(None);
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
        let capture_desc = full_desc.clone();
        let kv_bytes = capture_desc.as_ref().map_or(0, |desc| desc.payload_bytes);
        let bytes = kv_bytes
            .checked_add(recurrent_bytes as u64)
            .context("native offload size overflow")?;
        if bytes == 0 || bytes > MAX_CAPTURE_BYTES {
            return Ok(None);
        }
        let attention = match capture_desc {
            Some(desc) => {
                let Some(attention) = AttentionCapture::new(desc, CAPTURE_STEP_BYTES as u64)?
                else {
                    return Ok(None);
                };
                Some(attention)
            }
            None => None,
        };
        // Reserve room for simultaneous source slices and their assembled
        // payload. The serving scheduler never allocates the assembled copy.
        let reserved = 2 * bytes;
        let Some(reservation) = sender.try_reserve(reserved) else {
            return Ok(None);
        };
        Ok(Some(NativePrefixCapture {
            entry,
            full_desc,
            payload: NativeCapturePayload {
                attention,
                recurrent_bytes,
                recurrent_copied: 0,
                recurrent_chunks: Vec::new(),
            },
            reservation,
            claim,
        }))
    }
}
