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

/// Observable result of running one prefix capture step on [`RuntimeState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaptureStepOutcome {
    /// The capture copied bytes or laid out its next priced step and is ready
    /// to continue immediately.
    Progressed { copied: u64 },
    /// The capture copied nothing and has no laid-out next step yet (waiting
    /// on an off-lock probe or writer queue).
    Deferred,
    /// The capture ended after copying `copied` bytes; any queued follow-up
    /// capture was promoted.
    Finished { copied: u64 },
}

impl CaptureStepOutcome {
    pub(crate) fn copied(self) -> u64 {
        match self {
            Self::Progressed { copied } | Self::Finished { copied } => copied,
            Self::Deferred => 0,
        }
    }

    fn from_continue(copied: u64, has_next: bool) -> Self {
        if copied > 0 || has_next {
            Self::Progressed { copied }
        } else {
            Self::Deferred
        }
    }
}

type CaptureAdvance = Box<dyn FnMut(&mut RuntimeState, &str) -> CaptureStep + Send>;

/// The most restore timings kept for the step planner between its steps.
const RESTORE_SAMPLES: usize = 64;

/// Maximum queued prefix capture jobs before lower-urgency or excess offers are dropped.
const MAX_PENDING_PREFIX_CAPTURES: usize = 16;

/// How long one prefix restore took, for the step planner's cost model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RestoreSample {
    pub shape: CacheRestoreShape,
    pub took: Duration,
}

pub(super) struct PrefixCaptureJob {
    session_id: String,
    copied_any: bool,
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

impl PrefixCaptureJob {
    fn stage_allows(&self, parked_empty: bool, sessions_empty: bool) -> bool {
        if self.urgency == CacheCaptureUrgency::Shutdown {
            return true;
        }
        // A grid boundary is a fallback. Wait for its canonical
        // prompt boundary while requests are still using the runtime.
        parked_empty && (self.urgency == CacheCaptureUrgency::TurnEnd || sessions_empty)
    }

    fn offer(&self) -> Option<CacheCaptureOffer> {
        let shape = self.shape?;
        Some(CacheCaptureOffer {
            order: self.order,
            bytes: shape.bytes,
            tokens: shape.tokens,
            urgency: self.urgency,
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
    ) -> bool {
        debug_assert_ne!(
            urgency,
            CacheCaptureUrgency::Shutdown,
            "a shutdown flush offers its capture through offer_shutdown_prefix_capture"
        );
        // A flush in progress keeps the runtime until it ends: nothing
        // scheduled after it has a capture to offer.
        if self
            .prefix_captures
            .iter()
            .any(|job| job.urgency == CacheCaptureUrgency::Shutdown)
        {
            return false;
        }
        if let Some(idx) = self
            .prefix_captures
            .iter()
            .position(|existing| !existing.copied_any && existing.session_id == session_id)
        {
            if self.prefix_captures[idx].urgency > urgency {
                return false;
            }
            let order = self.prefix_capture_order;
            self.prefix_capture_order = order.saturating_add(1);
            let slot = &mut self.prefix_captures[idx];
            slot.urgency = urgency;
            slot.order = order;
            slot.shape = None;
            slot.advance = Box::new(advance);
            return true;
        }
        let evict_idx = if self.prefix_captures.len() >= MAX_PENDING_PREFIX_CAPTURES {
            let Some(evict_idx) = self
                .prefix_captures
                .iter()
                .enumerate()
                .filter(|(_, existing)| !existing.copied_any && existing.urgency < urgency)
                .min_by_key(|(_, existing)| existing.order)
                .map(|(idx, _)| idx)
            else {
                return false;
            };
            Some(evict_idx)
        } else {
            None
        };
        if let Some(evict_idx) = evict_idx {
            self.prefix_captures.remove(evict_idx);
        }
        let order = self.prefix_capture_order;
        self.prefix_capture_order = order.saturating_add(1);
        self.prefix_captures.push_back(PrefixCaptureJob {
            session_id: session_id.to_owned(),
            copied_any: false,
            urgency,
            order,
            shape: None,
            advance: Box::new(advance),
        });
        true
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
        self.prefix_capture_order = order.saturating_add(1);
        self.prefix_captures.clear();
        self.prefix_captures.push_back(PrefixCaptureJob {
            session_id: String::new(),
            copied_any: false,
            urgency: CacheCaptureUrgency::Shutdown,
            order,
            shape: None,
            advance: Box::new(advance),
        });
    }

    /// Whether any capture job is queued, laid out or not.
    pub(crate) fn has_prefix_capture(&self) -> bool {
        !self.prefix_captures.is_empty()
    }

    fn is_job_runnable(
        &self,
        job: &PrefixCaptureJob,
        parked_empty: bool,
        sessions_empty: bool,
    ) -> bool {
        if job.urgency == CacheCaptureUrgency::Shutdown {
            return true;
        }
        if !job.stage_allows(parked_empty, sessions_empty) {
            return false;
        }
        !self.prefix_captures.iter().any(|other| {
            other.session_id == job.session_id && other.copied_any && other.order < job.order
        })
    }

    pub(crate) fn has_prefix_capture_work(&self) -> bool {
        let parked_empty = self.parked_session_ends.is_empty();
        let sessions_empty = self.sessions.is_empty();
        self.prefix_captures
            .iter()
            .any(|job| self.is_job_runnable(job, parked_empty, sessions_empty))
    }

    /// Whether a shutdown capture whose next step is not laid out yet is queued.
    pub(crate) fn has_unshaped_shutdown_capture(&self) -> bool {
        self.prefix_captures
            .iter()
            .any(|job| job.urgency == CacheCaptureUrgency::Shutdown && job.shape.is_none())
    }

    /// Drop every queued capture, started or not. A shutdown flush offers
    /// the same prefixes itself and must not run a half-finished copy after
    /// them.
    pub(crate) fn cancel_prefix_captures(&mut self) {
        self.prefix_captures.clear();
    }

    /// Every runnable capture whose next step is laid out, in queue order.
    pub(crate) fn prefix_capture_offers_into(&self, out: &mut Vec<CacheCaptureOffer>) {
        out.clear();
        let parked_empty = self.parked_session_ends.is_empty();
        let sessions_empty = self.sessions.is_empty();
        out.extend(
            self.prefix_captures
                .iter()
                .filter(|job| self.is_job_runnable(job, parked_empty, sessions_empty))
                .filter_map(PrefixCaptureJob::offer),
        );
    }

    /// The highest-priority runnable capture, if its next step is laid out: a
    /// request's prompt boundary is worth a turn's end, a grid boundary is
    /// background work, and a shutdown flush outranks the prompts still
    /// waiting. None while no capture may run or its next step is not laid out
    /// yet; those steps are bookkeeping and run unpriced.
    #[cfg(test)]
    pub(crate) fn prefix_capture_offer(&self) -> Option<CacheCaptureOffer> {
        let parked_empty = self.parked_session_ends.is_empty();
        let sessions_empty = self.sessions.is_empty();
        self.prefix_captures
            .iter()
            .filter(|job| self.is_job_runnable(job, parked_empty, sessions_empty))
            .min_by_key(|job| (std::cmp::Reverse(job.urgency), !job.copied_any, job.order))
            .and_then(PrefixCaptureJob::offer)
    }

    fn run_prefix_capture_at(&mut self, index: usize) -> Option<CaptureStepOutcome> {
        let mut job = self.prefix_captures.remove(index)?;
        const IDLE_SESSION: &str = "native-prefix-durable-capture";
        let active = self.sessions.keys().next().cloned();
        let session = match active.as_deref() {
            Some(session) => session,
            None => {
                if let Err(error) = self.ensure_session_active(IDLE_SESSION) {
                    tracing::debug!(%error, "durable prefix capture could not acquire idle lane");
                    return Some(CaptureStepOutcome::Finished { copied: 0 });
                }
                IDLE_SESSION
            }
        };
        let step = (job.advance)(self, session);
        if active.is_none()
            && let Err(error) = self.drop_session_timed(IDLE_SESSION)
        {
            tracing::debug!(%error, "durable prefix capture could not release idle lane");
        }
        match step {
            CaptureStep::Continue { copied, next } => {
                let outcome = CaptureStepOutcome::from_continue(copied, next.is_some());
                if copied > 0 {
                    job.copied_any = true;
                }
                job.shape = next;
                let insert_at = index.min(self.prefix_captures.len());
                self.prefix_captures.insert(insert_at, job);
                Some(outcome)
            }
            CaptureStep::Break { copied } => Some(CaptureStepOutcome::Finished { copied }),
        }
    }

    /// Run one step of the exact runnable capture matching `order`.
    pub(crate) fn run_prefix_capture_step_for_order(
        &mut self,
        order: u64,
    ) -> Option<CaptureStepOutcome> {
        let parked_empty = self.parked_session_ends.is_empty();
        let sessions_empty = self.sessions.is_empty();
        let index = self.prefix_captures.iter().position(|job| {
            job.order == order && self.is_job_runnable(job, parked_empty, sessions_empty)
        })?;
        self.run_prefix_capture_at(index)
    }

    /// Run one setup/probe step for the highest-priority runnable capture whose
    /// next step is not laid out yet (`Shutdown` -> `TurnEnd` -> `Background`).
    pub(crate) fn run_unshaped_prefix_capture_step(&mut self) -> Option<CaptureStepOutcome> {
        let parked_empty = self.parked_session_ends.is_empty();
        let sessions_empty = self.sessions.is_empty();
        let index = self
            .prefix_captures
            .iter()
            .enumerate()
            .filter(|(_, job)| {
                self.is_job_runnable(job, parked_empty, sessions_empty) && job.shape.is_none()
            })
            .min_by_key(|(_, job)| (std::cmp::Reverse(job.urgency), !job.copied_any, job.order))
            .map(|(idx, _)| idx)?;
        self.run_prefix_capture_at(index)
    }

    /// Attempt one copy or admission step using an execution view on the
    /// shared model. The saved sequence remains owned by the resident cache.
    pub(crate) fn run_prefix_capture_step(&mut self) -> Option<CaptureStepOutcome> {
        let parked_empty = self.parked_session_ends.is_empty();
        let sessions_empty = self.sessions.is_empty();
        let index = self
            .prefix_captures
            .iter()
            .enumerate()
            .filter(|(_, job)| self.is_job_runnable(job, parked_empty, sessions_empty))
            .min_by_key(|(_, job)| (std::cmp::Reverse(job.urgency), !job.copied_any, job.order))
            .map(|(idx, _)| idx)?;
        self.run_prefix_capture_at(index)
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

        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Deferred)
        );
        assert!(runtime.offer_prefix_capture(
            "pressure",
            CacheCaptureUrgency::Background,
            |_, _| { panic!("unrelated pressure replaced a reusable capture") },
        ));
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert_eq!(runtime.run_prefix_capture_step(), None);
        assert_eq!(*steps.lock().unwrap(), ["seed", "seed", "extension"]);
    }

    #[test]
    fn a_prompt_boundary_can_replace_an_unstarted_grid_capture_in_the_same_request() {
        let mut runtime = runtime_with_active_lane();
        let advanced = Arc::new(Mutex::new(false));
        assert!(
            runtime.offer_prefix_capture("seed", CacheCaptureUrgency::Background, |_, _| {
                panic!("obsolete checkpoint")
            },)
        );
        assert_eq!(runtime.run_prefix_capture_step(), None);
        let completed = advanced.clone();
        assert!(
            runtime.offer_prefix_capture("seed", CacheCaptureUrgency::TurnEnd, move |_, _| {
                *completed.lock().unwrap() = true;
                CaptureStep::Break { copied: 0 }
            },)
        );

        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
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
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Progressed { copied: 1 << 20 })
        );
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
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Progressed { copied: 1 << 20 })
        );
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
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert_eq!(runtime.prefix_capture_offer(), None);

        // A grid boundary is background work, and waits for an idle runtime.
        runtime.sessions.clear();
        runtime.prefix_captures.clear();
        runtime.prefix_captures.push_back(PrefixCaptureJob {
            session_id: "grid".to_owned(),
            copied_any: false,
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
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Progressed { copied: 1 << 20 })
        );
        let offer = runtime
            .prefix_capture_offer()
            .expect("a laid-out shutdown capture is offered");
        assert_eq!(offer.urgency, CacheCaptureUrgency::Shutdown);
        // A request's capture offered afterwards never displaces the flush.
        assert!(!runtime.offer_prefix_capture(
            "late-request",
            CacheCaptureUrgency::TurnEnd,
            |_, _| { CaptureStep::Break { copied: 0 } },
        ));
        assert_eq!(
            runtime.prefix_capture_offer().map(|offer| offer.urgency),
            Some(CacheCaptureUrgency::Shutdown)
        );
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Progressed { copied: 1 << 20 })
        );
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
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

    #[test]
    fn multi_offer_queue_surfaces_runs_by_order_and_enforces_bound() {
        let mut runtime = runtime_with_active_lane();
        let ran = Arc::new(Mutex::new(Vec::new()));
        for idx in 0..4 {
            let log = ran.clone();
            let session = format!("req-{idx}");
            let mut stepped = false;
            assert!(runtime.offer_prefix_capture(
                &session,
                CacheCaptureUrgency::TurnEnd,
                move |_, _| {
                    if !std::mem::replace(&mut stepped, true) {
                        CaptureStep::Continue {
                            copied: 0,
                            next: Some(shape(None)),
                        }
                    } else {
                        log.lock().unwrap().push(idx);
                        CaptureStep::Break { copied: 1 << 20 }
                    }
                },
            ));
        }
        for _ in 0..4 {
            assert_eq!(
                runtime.run_unshaped_prefix_capture_step(),
                Some(CaptureStepOutcome::Progressed { copied: 0 })
            );
        }
        assert_eq!(runtime.run_unshaped_prefix_capture_step(), None);

        let mut offers = Vec::new();
        runtime.prefix_capture_offers_into(&mut offers);
        assert_eq!(offers.len(), 4);
        let chosen_order = offers[2].order;
        assert_eq!(
            runtime.run_prefix_capture_step_for_order(chosen_order),
            Some(CaptureStepOutcome::Finished { copied: 1 << 20 })
        );
        assert_eq!(*ran.lock().unwrap(), [chosen_order as usize]);
        runtime.prefix_capture_offers_into(&mut offers);
        assert_eq!(offers.len(), 3);
        assert!(offers.iter().all(|offer| offer.order != chosen_order));

        // Fill remaining slots with background jobs, then verify bound + TurnEnd eviction.
        for idx in 0..(MAX_PENDING_PREFIX_CAPTURES - 3) {
            assert!(runtime.offer_prefix_capture(
                &format!("bg-{idx}"),
                CacheCaptureUrgency::Background,
                |_, _| CaptureStep::Break { copied: 0 },
            ));
        }
        assert!(!runtime.offer_prefix_capture(
            "dropped-bg",
            CacheCaptureUrgency::Background,
            |_, _| CaptureStep::Break { copied: 0 },
        ));
        assert!(
            runtime.offer_prefix_capture("evicts-bg", CacheCaptureUrgency::TurnEnd, |_, _| {
                CaptureStep::Break { copied: 0 }
            },)
        );
        // Fill remaining slots with TurnEnd jobs until full; next TurnEnd is dropped.
        for idx in 0..(MAX_PENDING_PREFIX_CAPTURES - 4) {
            assert!(runtime.offer_prefix_capture(
                &format!("pref-{idx}"),
                CacheCaptureUrgency::TurnEnd,
                |_, _| CaptureStep::Break { copied: 0 },
            ));
        }
        assert!(!runtime.offer_prefix_capture(
            "dropped-pref",
            CacheCaptureUrgency::TurnEnd,
            |_, _| CaptureStep::Break { copied: 0 },
        ));
    }

    #[test]
    fn unshaped_steps_prioritize_urgency_and_track_shutdown_shape() {
        let mut runtime = runtime_with_active_lane();
        let order = Arc::new(Mutex::new(Vec::new()));

        let bg_log = order.clone();
        assert!(runtime.offer_prefix_capture(
            "bg",
            CacheCaptureUrgency::Background,
            move |_, _| {
                bg_log.lock().unwrap().push("bg");
                CaptureStep::Break { copied: 0 }
            },
        ));
        let turn_log = order.clone();
        assert!(
            runtime.offer_prefix_capture("turn", CacheCaptureUrgency::TurnEnd, move |_, _| {
                turn_log.lock().unwrap().push("turn");
                CaptureStep::Break { copied: 0 }
            },)
        );
        let shutdown_log = order.clone();
        runtime.prefix_captures.push_back(PrefixCaptureJob {
            session_id: String::new(),
            copied_any: false,
            urgency: CacheCaptureUrgency::Shutdown,
            order: 99,
            shape: None,
            advance: Box::new(move |_, _| {
                shutdown_log.lock().unwrap().push("shutdown");
                CaptureStep::Break { copied: 0 }
            }),
        });
        assert!(runtime.has_unshaped_shutdown_capture());
        assert_eq!(
            runtime.run_unshaped_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert!(!runtime.has_unshaped_shutdown_capture());
        assert_eq!(
            runtime.run_unshaped_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        // Background job stays queued but unrunnable while an active lane exists.
        assert_eq!(runtime.run_unshaped_prefix_capture_step(), None);
        assert_eq!(*order.lock().unwrap(), ["shutdown", "turn"]);

        let mut shaped = false;
        runtime.offer_shutdown_prefix_capture(move |_, _| {
            if !std::mem::replace(&mut shaped, true) {
                CaptureStep::Continue {
                    copied: 0,
                    next: Some(shape(None)),
                }
            } else {
                CaptureStep::Break { copied: 1 << 20 }
            }
        });
        assert!(runtime.has_unshaped_shutdown_capture());
        assert!(!runtime.offer_prefix_capture(
            "ignored-during-shutdown",
            CacheCaptureUrgency::TurnEnd,
            |_, _| CaptureStep::Break { copied: 0 },
        ));
        assert_eq!(
            runtime.run_unshaped_prefix_capture_step(),
            Some(CaptureStepOutcome::Progressed { copied: 0 })
        );
        assert!(!runtime.has_unshaped_shutdown_capture());
        let mut offers = Vec::new();
        runtime.prefix_capture_offers_into(&mut offers);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].urgency, CacheCaptureUrgency::Shutdown);
        assert_eq!(
            runtime.run_prefix_capture_step_for_order(offers[0].order),
            Some(CaptureStepOutcome::Finished { copied: 1 << 20 })
        );
        assert!(!runtime.has_prefix_capture());
    }

    #[test]
    fn probed_zero_byte_background_jobs_do_not_wedge_turn_end_or_coalescing() {
        let mut runtime = runtime_with_active_lane();
        for idx in 0..MAX_PENDING_PREFIX_CAPTURES {
            assert!(runtime.offer_prefix_capture(
                &format!("bg-{idx}"),
                CacheCaptureUrgency::Background,
                |_, _| CaptureStep::Break { copied: 0 },
            ));
        }
        // Simulate all 16 Background jobs having completed a 0-byte probe (shape=Some, copied_any=false).
        for job in &mut runtime.prefix_captures {
            job.shape = Some(shape(None));
        }
        assert!(
            runtime
                .prefix_captures
                .iter()
                .all(|j| j.shape.is_some() && !j.copied_any)
        );

        // A new TurnEnd offer still evicts the oldest uncopied Background job.
        assert!(runtime.offer_prefix_capture(
            "turn-evictor",
            CacheCaptureUrgency::TurnEnd,
            |_, _| CaptureStep::Break { copied: 0 },
        ));
        assert_eq!(runtime.prefix_captures.len(), MAX_PENDING_PREFIX_CAPTURES);

        // Rejected Background offer does not advance prefix_capture_order.
        let order_before_reject = runtime.prefix_capture_order;
        assert!(!runtime.offer_prefix_capture(
            "bg-rejected",
            CacheCaptureUrgency::Background,
            |_, _| CaptureStep::Break { copied: 0 },
        ));
        assert_eq!(runtime.prefix_capture_order, order_before_reject);

        // Chatty session with a probed 0-byte job coalesces in place without eviction.
        let replaced = Arc::new(Mutex::new(false));
        let replaced_flag = replaced.clone();
        assert!(
            runtime.offer_prefix_capture("bg-1", CacheCaptureUrgency::TurnEnd, move |_, _| {
                *replaced_flag.lock().unwrap() = true;
                CaptureStep::Break { copied: 0 }
            },)
        );
        assert_eq!(
            runtime
                .prefix_captures
                .iter()
                .filter(|j| j.session_id == "bg-1")
                .count(),
            1
        );
        // Lower-urgency offer for same session is rejected without advancing order.
        let order_before_downgrade = runtime.prefix_capture_order;
        assert!(
            !runtime.offer_prefix_capture("bg-1", CacheCaptureUrgency::Background, |_, _| {
                CaptureStep::Break { copied: 0 }
            },)
        );
        assert_eq!(runtime.prefix_capture_order, order_before_downgrade);
        // Both TurnEnd jobs run before any Background job.
        assert_eq!(
            runtime.run_unshaped_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert_eq!(
            runtime.run_unshaped_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert!(*replaced.lock().unwrap());
    }

    #[test]
    fn probing_preserves_fifo_order_and_urgency_beats_started_background() {
        let mut runtime = runtime_with_active_lane();
        for idx in 0..3 {
            let mut probed = false;
            assert!(runtime.offer_prefix_capture(
                &format!("turn-{idx}"),
                CacheCaptureUrgency::TurnEnd,
                move |_, _| {
                    if !std::mem::replace(&mut probed, true) {
                        CaptureStep::Continue {
                            copied: 0,
                            next: Some(shape(None)),
                        }
                    } else {
                        CaptureStep::Break { copied: 1 << 20 }
                    }
                },
            ));
        }
        // Probe all three unshaped jobs: offers surface in FIFO order.
        for _ in 0..3 {
            assert_eq!(
                runtime.run_unshaped_prefix_capture_step(),
                Some(CaptureStepOutcome::Progressed { copied: 0 })
            );
        }
        let mut offers = Vec::new();
        runtime.prefix_capture_offers_into(&mut offers);
        let orders: Vec<u64> = offers.iter().map(|o| o.order).collect();
        assert_eq!(orders, vec![0, 1, 2]);

        // Started/copied Background job never outranks an unstarted TurnEnd or Shutdown offer.
        let mut rt2 = RuntimeState::new_modelless_for_test(1);
        rt2.prefix_captures.push_back(PrefixCaptureJob {
            session_id: "bg".to_owned(),
            copied_any: true,
            urgency: CacheCaptureUrgency::Background,
            order: 0,
            shape: Some(shape(None)),
            advance: Box::new(|_, _| CaptureStep::Break { copied: 0 }),
        });
        rt2.prefix_captures.push_back(PrefixCaptureJob {
            session_id: "turn".to_owned(),
            copied_any: false,
            urgency: CacheCaptureUrgency::TurnEnd,
            order: 1,
            shape: None,
            advance: Box::new(|_, _| CaptureStep::Break { copied: 0 }),
        });
        assert_eq!(rt2.prefix_capture_offer(), None);
        rt2.prefix_captures[1].shape = Some(shape(None));
        assert_eq!(
            rt2.prefix_capture_offer().map(|o| o.urgency),
            Some(CacheCaptureUrgency::TurnEnd)
        );

        // Started/copied TurnEnd also does not outrank unstarted Shutdown during execution.
        let mut rt3 = runtime_with_active_lane();
        let events = Arc::new(Mutex::new(Vec::new()));
        let turn_log = events.clone();
        let mut turn_step = 0;
        assert!(
            rt3.offer_prefix_capture("turn", CacheCaptureUrgency::TurnEnd, move |_, _| {
                turn_step += 1;
                if turn_step == 1 {
                    turn_log.lock().unwrap().push("turn-copy");
                    CaptureStep::Continue {
                        copied: 1024,
                        next: Some(shape(None)),
                    }
                } else {
                    turn_log.lock().unwrap().push("turn-done");
                    CaptureStep::Break { copied: 0 }
                }
            },)
        );
        assert_eq!(
            rt3.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Progressed { copied: 1024 })
        );
        let shutdown_log = events.clone();
        rt3.prefix_captures.push_back(PrefixCaptureJob {
            session_id: String::new(),
            copied_any: false,
            urgency: CacheCaptureUrgency::Shutdown,
            order: 99,
            shape: None,
            advance: Box::new(move |_, _| {
                shutdown_log.lock().unwrap().push("shutdown");
                CaptureStep::Break { copied: 512 }
            }),
        });
        assert_eq!(
            rt3.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 512 })
        );
        assert_eq!(
            rt3.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert_eq!(
            *events.lock().unwrap(),
            vec!["turn-copy", "shutdown", "turn-done"]
        );
    }

    #[test]
    fn in_flight_copied_job_blocks_later_job_for_same_session() {
        let mut runtime = runtime_with_active_lane();
        let events = Arc::new(Mutex::new(Vec::new()));
        let log1 = events.clone();
        let mut step1 = 0;
        assert!(runtime.offer_prefix_capture(
            "same-sess",
            CacheCaptureUrgency::TurnEnd,
            move |_, _| {
                step1 += 1;
                if step1 == 1 {
                    log1.lock().unwrap().push("first-copy");
                    CaptureStep::Continue {
                        copied: 4096,
                        next: Some(shape(None)),
                    }
                } else {
                    log1.lock().unwrap().push("first-done");
                    CaptureStep::Break { copied: 0 }
                }
            },
        ));
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Progressed { copied: 4096 })
        );

        // Second offer for same session stays queued (not coalesced, because first has copied_any=true)
        // and cannot run until the first finishes.
        let log2 = events.clone();
        assert!(runtime.offer_prefix_capture(
            "same-sess",
            CacheCaptureUrgency::TurnEnd,
            move |_, _| {
                log2.lock().unwrap().push("second");
                CaptureStep::Break { copied: 2048 }
            },
        ));
        assert_eq!(runtime.run_unshaped_prefix_capture_step(), None);
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 0 })
        );
        assert_eq!(
            runtime.run_prefix_capture_step(),
            Some(CaptureStepOutcome::Finished { copied: 2048 })
        );
        assert_eq!(
            *events.lock().unwrap(),
            vec!["first-copy", "first-done", "second"]
        );
    }
}
