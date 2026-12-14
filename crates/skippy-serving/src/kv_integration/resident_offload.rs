//! Capture resident prefixes for optional persistence between scheduler work turns.
use super::*;
use crate::runtime_state::RuntimeState;

mod kv_chunks;
mod work;

pub(in crate::kv_integration) use work::NativeCapturePayload;

#[derive(Debug)]
pub(super) struct NativeOffloadClaim {
    claims: Arc<Mutex<BTreeSet<String>>>,
    key: String,
}

impl NativeOffloadClaim {
    pub(in crate::kv_integration) fn acquire(
        claims: &Arc<Mutex<BTreeSet<String>>>,
        namespace: &str,
        tokens: &[i32],
    ) -> Option<Self> {
        let key = format!(
            "native-offload:{}",
            skippy_cache::l3_prefix_key(namespace, tokens)
        );
        if !claims
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.clone())
        {
            return None;
        }
        Some(Self {
            claims: Arc::clone(claims),
            key,
        })
    }
}

impl Drop for NativeOffloadClaim {
    fn drop(&mut self) {
        self.claims
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.key);
    }
}

impl KvStageIntegration {
    pub(super) fn rewarm_resident_prefix(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        tokens: &[i32],
    ) -> Result<()> {
        runtime.restore_token_history(session_id, tokens)?;
        let mut prefix = identity.clone();
        prefix.token_ids = tokens.to_vec();
        prefix.identity.token_count = tokens.len() as u64;
        let _ = self.record_resident_prefix(runtime, session_id, &prefix, tokens);
        Ok(())
    }

    pub(super) fn native_payload_is_complete(
        &self,
        kind: skippy_cache::ExactStatePayloadKind,
    ) -> bool {
        if !self.records_resident_prefixes() {
            return kind != skippy_cache::ExactStatePayloadKind::RecurrentOnly;
        }
        self.resident_checkpoint_shape()
            .is_some_and(|shape| shape.payload_kind() == kind)
    }

    /// The parts a resident prefix of this stage is checkpointed by.
    fn resident_checkpoint_shape(&self) -> Option<skippy_runtime::CheckpointShape> {
        self.loaded_memory_cache
            .and_then(skippy_runtime::CheckpointShape::of_resident)
    }

    pub(super) fn native_components_are_complete(
        &self,
        kv_bytes: u64,
        recurrent_bytes: u64,
        has_descriptor: bool,
    ) -> bool {
        self.resident_checkpoint_shape()
            .is_none_or(|shape| shape.is_covered_by(kv_bytes, recurrent_bytes, has_descriptor))
    }

    pub(super) fn release_native_prefix(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        victim: &skippy_cache::RadixEvictionCandidate<RadixResidentEntry>,
    ) -> Result<skippy_runtime::ResidentDropOutcome> {
        runtime.drop_resident_prefix_sequence(session, victim.value.seq_id)
    }

    pub(crate) fn offer_prefix_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: PrefillKvIdentity,
        preferred: bool,
    ) {
        let cache = Arc::downgrade(self);
        let mut capture = None;
        runtime.offer_prefix_capture(session_id, preferred, move |runtime, session| {
            let Some(cache) = cache.upgrade() else {
                return std::ops::ControlFlow::Break(());
            };
            match cache.advance_prefix_capture(runtime, session, &identity, &mut capture) {
                Ok(std::ops::ControlFlow::Continue(())) => std::ops::ControlFlow::Continue(()),
                Ok(std::ops::ControlFlow::Break(_)) => std::ops::ControlFlow::Break(()),
                Err(error) => {
                    tracing::debug!(%error, "durable prefix capture abandoned");
                    std::ops::ControlFlow::Break(())
                }
            }
        });
    }

    #[cfg(test)]
    pub(crate) fn capture_resident_prefix_for_l3(
        &self,
        runtime: &mut RuntimeState,
        identity: &PrefillKvIdentity,
    ) -> Result<bool> {
        let mut capture = None;
        const SESSION: &str = "test-durable-prefix-capture";
        runtime.ensure_session_active(SESSION)?;
        let result = loop {
            match self.advance_prefix_capture(runtime, SESSION, identity, &mut capture) {
                Ok(std::ops::ControlFlow::Continue(())) => {}
                Ok(std::ops::ControlFlow::Break(committed)) => break Ok(committed),
                Err(error) => break Err(error),
            }
        };
        runtime.drop_session_timed(SESSION)?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_offload_claim_is_token_keyed_and_released_on_every_drop() {
        let claims = Arc::new(Mutex::new(BTreeSet::new()));
        let claim = NativeOffloadClaim::acquire(&claims, "model", &[1, 2]).unwrap();
        assert!(NativeOffloadClaim::acquire(&claims, "model", &[1, 2]).is_none());
        assert!(NativeOffloadClaim::acquire(&claims, "model", &[1, 3]).is_some());
        assert!(NativeOffloadClaim::acquire(&claims, "other", &[1, 2]).is_some());
        drop(claim);
        assert!(NativeOffloadClaim::acquire(&claims, "model", &[1, 2]).is_some());
        assert!(claims.lock().unwrap().is_empty());
    }
}
