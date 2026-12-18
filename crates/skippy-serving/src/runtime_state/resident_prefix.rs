//! Cold exports read cache owners, never modifying the lane serving a request
//! ([`RuntimeState::export_resident_full_state`]).
use super::*;

use skippy_scheduler::step_plan::{
    CacheCaptureKind, CacheCaptureOffer, CacheCaptureUrgency, CacheRestoreShape,
};
use std::num::{NonZeroU64, NonZeroUsize};
use std::time::Duration;

/// What the next step of a pending capture copies, once the capture knows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefixCaptureShape {
    /// Tokens of the prefix the record holds.
    pub tokens: NonZeroUsize,
    /// Bytes the next step copies: no more than one step's worth.
    pub bytes: NonZeroU64,
    /// Tokens a durable ancestor already holds. The record then extends that
    /// one instead of repeating the whole prefix.
    pub parent_tokens: Option<NonZeroUsize>,
}

/// How one step of a capture went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaptureStep {
    /// The capture has more steps. `copied` is what this step copied, and
    /// `next` what the following step copies once the capture knows it: none
    /// while its ancestor is still being located.
    Continue {
        copied: u64,
        next: Option<PrefixCaptureShape>,
    },
    /// The capture ended after this step copied `copied` bytes, whether its
    /// record was handed to the writer or it stopped.
    Break { copied: u64 },
}

type CaptureAdvance = Box<dyn FnMut(&mut RuntimeState, &str) -> CaptureStep + Send>;

/// The most restore timings kept for the step planner between its steps.
const RESTORE_SAMPLES: usize = 64;

/// How long one prefix restore took, for the step planner's cost model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RestoreSample {
    pub shape: CacheRestoreShape,
    pub took: Duration,
}

pub(super) struct PrefixCaptureJob {
    session_id: String,
    started: bool,
    /// What the step policy may hold the capture for: a request's prompt
    /// boundary, a grid boundary, or a shutdown flush nothing follows.
    urgency: CacheCaptureUrgency,
    /// The capture's place in the order captures were offered, which ranks
    /// it among the offers the step policy sees.
    order: u64,
    /// What the next step copies, once the capture knows.
    shape: Option<PrefixCaptureShape>,
    advance: CaptureAdvance,
}

impl RuntimeState {
    /// Queue a capture a request offered: `urgency` is what the step policy
    /// may hold it for. A request's prompt boundary is worth a turn's end and
    /// a grid boundary is background work; a shutdown flush offers its
    /// capture through [`Self::offer_shutdown_prefix_capture`].
    pub(crate) fn offer_prefix_capture(
        &mut self,
        session_id: &str,
        urgency: CacheCaptureUrgency,
        advance: impl FnMut(&mut Self, &str) -> CaptureStep + Send + 'static,
    ) {
        debug_assert_ne!(
            urgency,
            CacheCaptureUrgency::Shutdown,
            "a shutdown flush offers its capture through offer_shutdown_prefix_capture"
        );
        let order = self.prefix_capture_order;
        self.prefix_capture_order = order.wrapping_add(1);
        let job = PrefixCaptureJob {
            session_id: session_id.to_owned(),
            started: false,
            urgency,
            order,
            shape: None,
            advance: Box::new(advance),
        };
        match self.prefix_capture.as_ref() {
            // A flush in progress keeps the runtime until it ends: nothing
            // scheduled after it has a capture to offer.
            Some(current) if current.urgency == CacheCaptureUrgency::Shutdown => {}
            None => self.prefix_capture = Some(job),
            Some(current)
                if current.urgency < urgency
                    || (!current.started
                        && current.urgency == urgency
                        && current.session_id == session_id) =>
            {
                self.prefix_capture = Some(job);
            }
            Some(current) if current.urgency > urgency && current.session_id == session_id => {}
            Some(_) => {
                // Do not let an extension or unrelated request overwrite the
                // seed in progress. Keep one later opportunity without
                // pinning either entry against eviction.
                if self.next_prefix_capture.as_ref().is_none_or(|next| {
                    next.urgency < urgency
                        || (urgency == CacheCaptureUrgency::TurnEnd
                            && next.session_id == session_id)
                }) {
                    self.next_prefix_capture = Some(job);
                }
            }
        }
    }

    /// Offer the capture a shutdown flush runs. It outranks every capture a
    /// request offered and does not wait for the runtime to go idle: the
    /// stage has stopped scheduling, so this capture is the last work the
    /// runtime does. Each step picks the lane a session still holds, or the
    /// idle lane.
    pub(crate) fn offer_shutdown_prefix_capture(
        &mut self,
        advance: impl FnMut(&mut Self, &str) -> CaptureStep + Send + 'static,
    ) {
        let order = self.prefix_capture_order;
        self.prefix_capture_order = order.wrapping_add(1);
        self.next_prefix_capture = None;
        self.prefix_capture = Some(PrefixCaptureJob {
            session_id: String::new(),
            started: false,
            urgency: CacheCaptureUrgency::Shutdown,
            order,
            shape: None,
            advance: Box::new(advance),
        });
    }

    /// Whether a capture job is installed, laid out or not.
    pub(crate) fn has_prefix_capture(&self) -> bool {
        self.prefix_capture.is_some()
    }

    pub(crate) fn has_prefix_capture_work(&self) -> bool {
        self.prefix_capture.as_ref().is_some_and(|job| {
            if job.urgency == CacheCaptureUrgency::Shutdown {
                return true;
            }
            // A grid boundary is a fallback. Wait for its canonical
            // prompt boundary while requests are still using the runtime.
            self.parked_session_ends.is_empty()
                && (job.urgency == CacheCaptureUrgency::TurnEnd || self.sessions.is_empty())
        })
    }

    /// Drop every queued capture, started or not. A shutdown flush offers
    /// the same prefixes itself and must not run a half-finished copy after
    /// them.
    pub(crate) fn cancel_prefix_captures(&mut self) {
        self.prefix_capture = None;
        self.next_prefix_capture = None;
    }

    /// The pending capture as the step policy prices its next step: a request's
    /// prompt boundary is worth a turn's end, a grid boundary is background
    /// work, and a shutdown flush outranks the prompts still waiting. None
    /// while no capture may run or its next step is not laid out yet; those
    /// steps are bookkeeping and run unpriced.
    pub(crate) fn prefix_capture_offer(&self) -> Option<CacheCaptureOffer> {
        if !self.has_prefix_capture_work() {
            return None;
        }
        let job = self.prefix_capture.as_ref()?;
        let shape = job.shape?;
        Some(CacheCaptureOffer {
            order: job.order,
            bytes: shape.bytes,
            tokens: shape.tokens,
            urgency: job.urgency,
            // A delta the view would refuse is offered whole: the capture
            // must not wait forever on a plan the policy cannot validate.
            kind: shape
                .parent_tokens
                .filter(|parent_tokens| parent_tokens.get() < shape.tokens.get())
                .map_or(CacheCaptureKind::Full, |parent_tokens| {
                    CacheCaptureKind::Delta { parent_tokens }
                }),
        })
    }

    /// Attempt one copy or admission step using an execution view on the
    /// shared model. The saved sequence remains owned by the resident cache.
    /// Returns the bytes the step copied.
    pub(crate) fn run_prefix_capture_step(&mut self) -> Option<u64> {
        if !self.has_prefix_capture_work() {
            return None;
        }
        let mut job = self.prefix_capture.take()?;
        const IDLE_SESSION: &str = "native-prefix-durable-capture";
        let active = self.sessions.keys().next().cloned();
        let session = match active.as_deref() {
            Some(session) => session,
            None => {
                if let Err(error) = self.ensure_session_active(IDLE_SESSION) {
                    tracing::debug!(%error, "durable prefix capture could not acquire idle lane");
                    self.prefix_capture = self.next_prefix_capture.take();
                    return Some(0);
                }
                IDLE_SESSION
            }
        };
        job.started = true;
        let step = (job.advance)(self, session);
        if active.is_none()
            && let Err(error) = self.drop_session_timed(IDLE_SESSION)
        {
            tracing::debug!(%error, "durable prefix capture could not release idle lane");
        }
        match step {
            CaptureStep::Continue { copied, next } => {
                job.shape = next;
                self.prefix_capture = Some(job);
                Some(copied)
            }
            CaptureStep::Break { copied } => {
                self.prefix_capture = self.next_prefix_capture.take();
                Some(copied)
            }
        }
    }

    /// A lane no model serves, so a capture step has a session to run under.
    #[cfg(test)]
    pub(crate) fn insert_detached_lane_for_test(&mut self, session_id: &str) {
        self.sessions.insert(
            session_id.to_owned(),
            RuntimeLaneSession {
                index: 0,
                session: skippy_runtime::StageSession::detached_dflash_for_test(),
                resident_prefix: None,
            },
        );
    }

    /// Record how long a restore took, for the step planner's cost model.
    pub(crate) fn note_restore(&mut self, shape: CacheRestoreShape, took: Duration) {
        if self.restore_samples.len() >= RESTORE_SAMPLES {
            self.restore_samples.pop_front();
        }
        self.restore_samples
            .push_back(RestoreSample { shape, took });
    }

    /// The restores recorded since the step planner last asked.
    pub(crate) fn take_restore_samples(&mut self) -> Vec<RestoreSample> {
        std::mem::take(&mut self.restore_samples)
            .into_iter()
            .collect()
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
        runtime.offer_prefix_capture("seed", CacheCaptureUrgency::TurnEnd, move |_, _| {
            seed.lock().unwrap().push("seed");
            if std::mem::replace(&mut advanced, true) {
                CaptureStep::Break { copied: 0 }
            } else {
                CaptureStep::Continue {
                    copied: 0,
                    next: None,
                }
            }
        });
        let extension = steps.clone();
        runtime.offer_prefix_capture("extension", CacheCaptureUrgency::TurnEnd, move |_, _| {
            extension.lock().unwrap().push("extension");
            CaptureStep::Break { copied: 0 }
        });

        assert_eq!(runtime.run_prefix_capture_step(), Some(0));
        runtime.offer_prefix_capture("pressure", CacheCaptureUrgency::Background, |_, _| {
            panic!("unrelated pressure replaced a reusable capture")
        });
        assert_eq!(runtime.run_prefix_capture_step(), Some(0));
        assert_eq!(runtime.run_prefix_capture_step(), Some(0));
        assert_eq!(runtime.run_prefix_capture_step(), None);
        assert_eq!(*steps.lock().unwrap(), ["seed", "seed", "extension"]);
    }

    #[test]
    fn a_prompt_boundary_can_replace_an_unstarted_grid_capture_in_the_same_request() {
        let mut runtime = runtime_with_active_lane();
        let advanced = Arc::new(Mutex::new(false));
        runtime.offer_prefix_capture("seed", CacheCaptureUrgency::Background, |_, _| {
            panic!("obsolete checkpoint")
        });
        assert_eq!(runtime.run_prefix_capture_step(), None);
        let completed = advanced.clone();
        runtime.offer_prefix_capture("seed", CacheCaptureUrgency::TurnEnd, move |_, _| {
            *completed.lock().unwrap() = true;
            CaptureStep::Break { copied: 0 }
        });

        assert_eq!(runtime.run_prefix_capture_step(), Some(0));
        assert!(*advanced.lock().unwrap());
        assert_eq!(runtime.run_prefix_capture_step(), None);
    }

    fn shape(parent_tokens: Option<NonZeroUsize>) -> PrefixCaptureShape {
        PrefixCaptureShape {
            tokens: NonZeroUsize::new(512).unwrap(),
            bytes: NonZeroU64::new(1 << 20).unwrap(),
            parent_tokens,
        }
    }

    #[test]
    fn a_capture_is_offered_to_the_step_policy_once_its_next_step_is_laid_out() {
        let mut runtime = runtime_with_active_lane();
        let mut shapes = [shape(None), shape(Some(NonZeroUsize::new(256).unwrap()))].into_iter();
        runtime.offer_prefix_capture(
            "prompt-boundary",
            CacheCaptureUrgency::TurnEnd,
            move |_, _| {
                let next = shapes.next();
                match next {
                    Some(next) => CaptureStep::Continue {
                        copied: 1 << 20,
                        next: Some(next),
                    },
                    None => CaptureStep::Break { copied: 0 },
                }
            },
        );
        // The first steps only lay the capture out; there is nothing to price.
        assert_eq!(runtime.prefix_capture_offer(), None);
        assert_eq!(runtime.run_prefix_capture_step(), Some(1 << 20));
        let offer = runtime
            .prefix_capture_offer()
            .expect("a laid-out capture is offered");
        assert_eq!(offer.kind, CacheCaptureKind::Full);
        assert_eq!(
            offer.urgency,
            CacheCaptureUrgency::TurnEnd,
            "a request's prompt boundary runs while requests are active"
        );
        assert_eq!(offer.tokens.get(), 512);
        assert_eq!(offer.bytes.get(), 1 << 20);
        assert_eq!(runtime.run_prefix_capture_step(), Some(1 << 20));
        let delta = runtime
            .prefix_capture_offer()
            .expect("the capture continues");
        assert_eq!(
            delta.kind,
            CacheCaptureKind::Delta {
                parent_tokens: NonZeroUsize::new(256).unwrap()
            }
        );
        assert_eq!(delta.order, offer.order, "one capture keeps its place");
        assert_eq!(runtime.run_prefix_capture_step(), Some(0));
        assert_eq!(runtime.prefix_capture_offer(), None);

        // A grid boundary is background work, and waits for an idle runtime.
        runtime.sessions.clear();
        runtime.prefix_capture = Some(PrefixCaptureJob {
            session_id: "grid".to_owned(),
            started: false,
            urgency: CacheCaptureUrgency::Background,
            order: 7,
            shape: Some(shape(Some(NonZeroUsize::new(512).unwrap()))),
            advance: Box::new(|_, _| CaptureStep::Break { copied: 0 }),
        });
        let grid = runtime
            .prefix_capture_offer()
            .expect("a grid boundary is offered");
        assert_eq!(grid.urgency, CacheCaptureUrgency::Background);
        assert_eq!(
            grid.kind,
            CacheCaptureKind::Full,
            "an ancestor holding every token leaves nothing to extend"
        );
        assert_eq!(grid.order, 7);
    }

    #[test]
    fn a_shutdown_capture_runs_while_sessions_are_active() {
        let mut runtime = runtime_with_active_lane();
        let mut shapes = [shape(None), shape(None)].into_iter();
        runtime.offer_shutdown_prefix_capture(move |_, _| {
            let next = shapes.next();
            match next {
                Some(next) => CaptureStep::Continue {
                    copied: 1 << 20,
                    next: Some(next),
                },
                None => CaptureStep::Break { copied: 0 },
            }
        });
        assert!(
            runtime.has_prefix_capture_work(),
            "a shutdown capture does not wait for the runtime to go idle"
        );
        assert!(!runtime.sessions.is_empty());
        assert_eq!(runtime.run_prefix_capture_step(), Some(1 << 20));
        let offer = runtime
            .prefix_capture_offer()
            .expect("a laid-out shutdown capture is offered");
        assert_eq!(offer.urgency, CacheCaptureUrgency::Shutdown);
        // A request's capture offered afterwards never displaces the flush.
        runtime.offer_prefix_capture("late-request", CacheCaptureUrgency::TurnEnd, |_, _| {
            CaptureStep::Break { copied: 0 }
        });
        assert_eq!(
            runtime.prefix_capture_offer().map(|offer| offer.urgency),
            Some(CacheCaptureUrgency::Shutdown)
        );
        assert_eq!(runtime.run_prefix_capture_step(), Some(1 << 20));
        assert_eq!(runtime.run_prefix_capture_step(), Some(0));
        assert_eq!(runtime.prefix_capture_offer(), None);
    }

    #[test]
    fn restore_samples_are_handed_over_once_and_bounded() {
        let mut runtime = runtime_with_active_lane();
        let shape = CacheRestoreShape {
            bytes: 1 << 20,
            chain_depth: 2,
        };
        for _ in 0..RESTORE_SAMPLES + 3 {
            runtime.note_restore(shape, Duration::from_millis(3));
        }
        let samples = runtime.take_restore_samples();
        assert_eq!(samples.len(), RESTORE_SAMPLES);
        assert_eq!(
            samples[0],
            RestoreSample {
                shape,
                took: Duration::from_millis(3)
            }
        );
        assert!(runtime.take_restore_samples().is_empty());
    }
}
