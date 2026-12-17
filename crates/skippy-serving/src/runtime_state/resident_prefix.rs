//! Cold exports read cache owners, never modifying the lane serving a request
//! ([`RuntimeState::export_resident_full_state`]).
use super::*;

use std::ops::ControlFlow;

type CaptureStep = Box<dyn FnMut(&mut RuntimeState, &str) -> ControlFlow<()> + Send>;

pub(super) struct PrefixCaptureJob {
    session_id: String,
    preferred: bool,
    started: bool,
    advance: CaptureStep,
}

impl RuntimeState {
    pub(crate) fn offer_prefix_capture(
        &mut self,
        session_id: &str,
        preferred: bool,
        advance: impl FnMut(&mut Self, &str) -> ControlFlow<()> + Send + 'static,
    ) {
        let job = PrefixCaptureJob {
            session_id: session_id.to_owned(),
            preferred,
            started: false,
            advance: Box::new(advance),
        };
        match self.prefix_capture.as_ref() {
            None => self.prefix_capture = Some(job),
            Some(current)
                if (!current.preferred && preferred)
                    || (!current.started
                        && current.preferred == preferred
                        && current.session_id == session_id) =>
            {
                self.prefix_capture = Some(job);
            }
            Some(current)
                if current.preferred && !preferred && current.session_id == session_id => {}
            Some(_) => {
                // Do not let an extension or unrelated request overwrite the
                // seed in progress. Keep one later opportunity without
                // pinning either entry against eviction.
                if self.next_prefix_capture.as_ref().is_none_or(|next| {
                    !next.preferred || (preferred && next.session_id == session_id)
                }) {
                    self.next_prefix_capture = Some(job);
                }
            }
        }
    }

    pub(crate) fn has_prefix_capture_work(&self) -> bool {
        self.parked_session_ends.is_empty()
            && self.prefix_capture.as_ref().is_some_and(|job| {
                // A grid boundary is a fallback. Wait for its canonical
                // prompt boundary while requests are still using the runtime.
                job.preferred || self.sessions.is_empty()
            })
    }

    /// Attempt one copy or admission step using an execution view on the
    /// shared model. The saved sequence remains owned by the resident cache.
    pub(crate) fn run_prefix_capture_step(&mut self) -> bool {
        if !self.has_prefix_capture_work() {
            return false;
        }
        let Some(mut job) = self.prefix_capture.take() else {
            return false;
        };
        const IDLE_SESSION: &str = "native-prefix-durable-capture";
        let active = self.sessions.keys().next().cloned();
        let session = match active.as_deref() {
            Some(session) => session,
            None => {
                if let Err(error) = self.ensure_session_active(IDLE_SESSION) {
                    tracing::debug!(%error, "durable prefix capture could not acquire idle lane");
                    self.prefix_capture = self.next_prefix_capture.take();
                    return true;
                }
                IDLE_SESSION
            }
        };
        job.started = true;
        let outcome = (job.advance)(self, session);
        if active.is_none()
            && let Err(error) = self.drop_session_timed(IDLE_SESSION)
        {
            tracing::debug!(%error, "durable prefix capture could not release idle lane");
        }
        self.prefix_capture = match outcome {
            ControlFlow::Continue(()) => Some(job),
            ControlFlow::Break(()) => self.next_prefix_capture.take(),
        };
        true
    }
}

impl RuntimeState {
    pub(crate) fn resident_kv_page_desc(
        &mut self,
        session: &str,
        sequence: i32,
        tokens: std::ops::Range<u64>,
    ) -> Result<skippy_runtime::RuntimeKvPageDesc> {
        let layers = (
            i32::try_from(self.model_layer_start())?,
            i32::try_from(self.model_layer_end())?,
        );
        self.session(session)?
            .resident_kv_range_desc(sequence, layers, tokens)
    }

    pub(crate) fn export_resident_kv_page(
        &mut self,
        session: &str,
        sequence: i32,
        tokens: std::ops::Range<u64>,
        bytes: usize,
        component: Option<skippy_runtime::KvPageComponentRole>,
    ) -> Result<skippy_runtime::RuntimeKvPage> {
        let layers = (
            i32::try_from(self.model_layer_start())?,
            i32::try_from(self.model_layer_end())?,
        );
        self.session(session)?
            .export_resident_attention_range(sequence, layers, tokens, bytes, component)
    }

    pub(crate) fn resident_recurrent_state_bytes(
        &mut self,
        session: &str,
        sequence: i32,
    ) -> Result<usize> {
        self.session(session)?
            .resident_recurrent_state_bytes(sequence)
    }

    pub(crate) fn copy_resident_recurrent_range(
        &mut self,
        session: &str,
        sequence: i32,
        offset: usize,
        output: &mut [u8],
    ) -> Result<()> {
        self.session(session)?
            .copy_resident_recurrent_range(sequence, offset, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn runtime_with_active_lane() -> RuntimeState {
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        runtime.sessions.insert(
            "active".to_owned(),
            RuntimeLaneSession {
                index: 0,
                session: skippy_runtime::StageSession::detached_dflash_for_test(),
                resident_prefix: None,
            },
        );
        runtime
    }

    #[test]
    fn later_requests_cannot_replace_the_reusable_seed() {
        let mut runtime = runtime_with_active_lane();
        let steps = Arc::new(Mutex::new(Vec::new()));
        let seed = steps.clone();
        let mut advanced = false;
        runtime.offer_prefix_capture("seed", true, move |_, _| {
            seed.lock().unwrap().push("seed");
            if std::mem::replace(&mut advanced, true) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        let extension = steps.clone();
        runtime.offer_prefix_capture("extension", true, move |_, _| {
            extension.lock().unwrap().push("extension");
            ControlFlow::Break(())
        });

        assert!(runtime.run_prefix_capture_step());
        runtime.offer_prefix_capture("pressure", false, |_, _| {
            panic!("unrelated pressure replaced a reusable capture")
        });
        assert!(runtime.run_prefix_capture_step());
        assert!(runtime.run_prefix_capture_step());
        assert!(!runtime.run_prefix_capture_step());
        assert_eq!(*steps.lock().unwrap(), ["seed", "seed", "extension"]);
    }

    #[test]
    fn preferred_boundary_can_replace_an_unstarted_grid_capture_in_the_same_request() {
        let mut runtime = runtime_with_active_lane();
        let advanced = Arc::new(Mutex::new(false));
        runtime.offer_prefix_capture("seed", false, |_, _| panic!("obsolete checkpoint"));
        assert!(!runtime.run_prefix_capture_step());
        let completed = advanced.clone();
        runtime.offer_prefix_capture("seed", true, move |_, _| {
            *completed.lock().unwrap() = true;
            ControlFlow::Break(())
        });

        assert!(runtime.run_prefix_capture_step());
        assert!(*advanced.lock().unwrap());
        assert!(!runtime.run_prefix_capture_step());
    }
}
