//! Capture resident prefixes for optional persistence between scheduler work turns.
use super::*;
use crate::runtime_state::{CaptureStep, RuntimeState};

mod flush;
mod kv_chunks;
mod work;

pub(crate) use flush::{FlushLimits, ShutdownFlush};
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

    /// Whether a durable record of `kind` holds every part of this stage's prefix.
    pub(super) fn native_payload_is_complete(
        &self,
        kind: skippy_cache::ExactStatePayloadKind,
    ) -> bool {
        if !self.records_resident_prefixes() {
            return kind != skippy_cache::ExactStatePayloadKind::RecurrentOnly;
        }
        if !self.page_is_complete() {
            return kind == skippy_cache::ExactStatePayloadKind::FullState;
        }
        self.resident_checkpoint_shape()
            .is_some_and(|shape| shape.payload_kind() == kind)
    }

    /// Whether a KV page with the recurrent state covers the stage: false
    /// while it keeps cell tiers a page leaves out, such as an indexer key
    /// cache, which only whole state carries.
    fn page_is_complete(&self) -> bool {
        self.loaded_memory_cache
            .is_none_or(|capabilities| capabilities.kv_recurrent)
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
    ) -> Result<()> {
        runtime.drop_resident_prefix_sequence(session, victim.value.seq_id)
    }

    /// Queue a capture of `identity` for the scheduler to run between work
    /// turns, returning whether the queue accepted it. `urgency` is what the
    /// step policy may hold the capture for: a request's prompt boundary or
    /// finished turn, or a grid boundary. Every offer a request or the idle
    /// runtime makes passes through here, so `turn_persistence` is enforced in
    /// one place: `off` refuses every offer (while restore from the disk tier
    /// is unchanged), `idle-only` clamps every offer to `Background` so
    /// captures wait until no session holds a lane, and `turn-end` keeps the
    /// requested urgency.
    pub(crate) fn offer_prefix_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: PrefillKvIdentity,
        urgency: CacheCaptureUrgency,
    ) -> bool {
        let effective_urgency = match self.turn_persistence {
            TurnPersistenceTrigger::Off => return false,
            TurnPersistenceTrigger::IdleOnly => CacheCaptureUrgency::Background,
            TurnPersistenceTrigger::TurnEnd => urgency,
        };
        let cache = Arc::downgrade(self);
        let mut capture = None;
        runtime.offer_prefix_capture(session_id, effective_urgency, move |runtime, session| {
            let Some(cache) = cache.upgrade() else {
                return CaptureStep::Break { copied: 0 };
            };
            match cache.advance_prefix_capture(
                runtime,
                session,
                &identity.namespace,
                &identity.token_ids,
                &mut capture,
                None,
            ) {
                Ok(std::ops::ControlFlow::Continue(progress)) => CaptureStep::Continue {
                    copied: progress.copied,
                    next: progress.next,
                },
                Ok(std::ops::ControlFlow::Break(done)) => CaptureStep::Break {
                    copied: done.copied,
                },
                Err(error) => {
                    tracing::debug!(%error, "durable prefix capture abandoned");
                    CaptureStep::Break { copied: 0 }
                }
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn capture_resident_prefix_for_l3(
        &self,
        runtime: &mut RuntimeState,
        identity: &PrefillKvIdentity,
    ) -> Result<bool> {
        let mut capture = None;
        const IDLE_SESSION: &str = "test-durable-prefix-capture";
        let active = runtime.active_session_id();
        let session = match active.as_deref() {
            Some(session) => session,
            None => {
                runtime.ensure_session_active(IDLE_SESSION)?;
                IDLE_SESSION
            }
        };
        let result = loop {
            match self.advance_prefix_capture(
                runtime,
                session,
                &identity.namespace,
                &identity.token_ids,
                &mut capture,
                None,
            ) {
                Ok(std::ops::ControlFlow::Continue(_)) => {}
                Ok(std::ops::ControlFlow::Break(done)) => break Ok(done.committed),
                Err(error) => break Err(error),
            }
        };
        if active.is_none() {
            runtime.drop_session_timed(IDLE_SESSION)?;
        }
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

    #[test]
    fn a_resident_prefix_is_durable_only_as_the_representation_its_page_covers() {
        use skippy_cache::ExactStatePayloadKind;
        use skippy_protocol::{StageConfig, StageKvCacheConfig, StageKvCacheMode};
        let config = StageConfig {
            kv_cache: Some(StageKvCacheConfig {
                mode: StageKvCacheMode::LookupRecord,
                max_entries: 64,
                max_bytes: 0,
                l2_max_bytes: 128,
                l1_checkpoint_max_bytes: None,
                exact_max_bytes: None,
                codec: Default::default(),
                min_tokens: 1,
                shared_prefix_stride_tokens: 128,
                shared_prefix_record_limit: 2,
                prefill_admission: Default::default(),
                retention: Default::default(),
                pending_record_wait: Default::default(),
                persistence: None,
            }),
            ..StageConfig::default()
        };
        for (kv_recurrent, durable) in [
            (true, ExactStatePayloadKind::KvRecurrent),
            (false, ExactStatePayloadKind::FullState),
        ] {
            let integration = KvStageIntegration::from_loaded_model_with_l3_manager(
                &config,
                Some(skippy_runtime::ModelStateKind::Hybrid),
                Some(MemoryCacheCapabilities {
                    resident: true,
                    resident_attention: true,
                    resident_checkpoint: true,
                    kv_recurrent,
                    full_state: true,
                }),
                None,
                None,
            )
            .unwrap()
            .unwrap();
            for kind in [
                ExactStatePayloadKind::KvRecurrent,
                ExactStatePayloadKind::FullState,
                ExactStatePayloadKind::RecurrentOnly,
            ] {
                assert_eq!(
                    integration.native_payload_is_complete(kind),
                    kind == durable,
                    "{kind:?}"
                );
            }
        }
    }
}
