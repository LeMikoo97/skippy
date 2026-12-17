//! A two-stage test host with exact (unrounded) limits and independent usage.

use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use skippy_inference_api::{CancellationToken, InferenceErrorKind, InferenceResult};

use crate::frontend::generation::InferenceGenerationIds;
use crate::frontend::stage_execution::StageExecution;
use crate::serving_hooks::ModelServingHooks;
use crate::stage_coordinator::{CoordinatedAttempt, StageCoordinator, StageOutcome};
use crate::stage_session::{StageAttempt, StageSession, StageSessions, StageUsage, StageWork};

#[derive(Default)]
struct Trace {
    attempt: Option<StageAttempt>,
    frontend_request_id: Option<[u8; 16]>,
    authorizations: Vec<u64>,
    finished: Vec<(StageOutcome, StageUsage, StageUsage)>,
}

#[derive(Clone)]
pub(super) struct MeteredChain {
    local: Arc<StageSession>,
    worker: Arc<StageSession>,
    trace: Arc<Mutex<Trace>>,
    deny_call: Option<usize>,
    cancel_on_extension: Option<CancellationToken>,
}

impl MeteredChain {
    pub(super) fn new(deny_call: Option<usize>) -> Self {
        Self {
            local: Arc::new(StageSession::new(0)),
            worker: Arc::new(StageSession::new(0)),
            trace: Default::default(),
            deny_call,
            cancel_on_extension: None,
        }
    }

    pub(super) fn assert_completed(&self, expected: StageUsage) {
        let trace = self.trace.lock().unwrap();
        assert!(trace.frontend_request_id.is_some());
        assert_eq!(trace.authorizations.first(), Some(&0));
        assert!(trace.authorizations.len() >= 3);
        assert_eq!(
            trace.finished,
            [(StageOutcome::Completed, expected, expected)]
        );
    }

    pub(super) fn assert_denied_second_decode(&self) {
        let trace = self.trace.lock().unwrap();
        let prefill = trace.authorizations[1];
        assert!(prefill > 0);
        assert_eq!(trace.authorizations, [0, prefill, prefill + 1, prefill + 2]);
        let usage = StageUsage {
            prefill,
            decode: 1,
            ..Default::default()
        };
        assert_eq!(trace.finished, [(StageOutcome::Failed, usage, usage)]);
    }

    pub(super) fn assert_cancelled_after_decode(&self) {
        let trace = self.trace.lock().unwrap();
        let usage = StageUsage {
            prefill: trace.authorizations[1],
            decode: 1,
            ..Default::default()
        };
        assert_eq!(trace.finished, [(StageOutcome::Cancelled, usage, usage)]);
    }
}

impl StageCoordinator for MeteredChain {
    fn begin(
        &self,
        attempt: StageAttempt,
        frontend_request_id: Option<[u8; 16]>,
    ) -> Result<Box<dyn CoordinatedAttempt>> {
        let mut trace = self.trace.lock().unwrap();
        ensure!(trace.attempt.is_none(), "unexpected second attempt");
        trace.attempt = Some(attempt);
        trace.frontend_request_id = frontend_request_id;
        Ok(Box::new(self.clone()))
    }
}

impl CoordinatedAttempt for MeteredChain {
    fn authorize(&self, total_positions: u64) -> Result<Arc<StageSession>> {
        let mut trace = self.trace.lock().unwrap();
        trace.authorizations.push(total_positions);
        ensure!(
            self.deny_call != Some(trace.authorizations.len()),
            "private denial detail"
        );
        self.worker.extend(total_positions)?;
        self.local.extend(total_positions)?;
        if total_positions > 0
            && let Some(token) = &self.cancel_on_extension
        {
            token.cancel();
        }
        Ok(self.local.clone())
    }

    fn finish(&self, outcome: StageOutcome) {
        self.trace.lock().unwrap().finished.push((
            outcome,
            self.local.close(),
            self.worker.close(),
        ));
    }
}

impl StageSessions for MeteredChain {
    fn session(&self, attempt: StageAttempt) -> Result<Arc<StageSession>> {
        ensure!(
            self.trace.lock().unwrap().attempt == Some(attempt),
            "unknown attempt"
        );
        Ok(self.worker.clone())
    }
}

fn ids() -> InferenceGenerationIds {
    InferenceGenerationIds::new_with_trust(Default::default(), None, false, Some([7; 16]))
}

#[test]
fn cached_predictions_require_a_positive_open_grant() -> InferenceResult<()> {
    StageExecution::default().ensure_cached_admission()?;
    let chain = MeteredChain::new(None);
    let execution = StageExecution::begin(Some(&chain), &ids(), None)?;
    let denied = execution.ensure_cached_admission().unwrap_err();
    assert_eq!(denied.message(), "split stage authorization failed");
    chain.local.extend(1).unwrap();
    execution.ensure_cached_admission()?;
    assert_eq!(chain.local.close(), StageUsage::default());
    assert!(execution.ensure_cached_admission().is_err());
    drop(execution);
    let trace = chain.trace.lock().unwrap();
    assert_eq!(trace.authorizations, [0]);
    assert_eq!(
        trace.finished,
        [(
            StageOutcome::Failed,
            StageUsage::default(),
            StageUsage::default()
        )]
    );
    Ok(())
}

#[test]
fn cached_predictions_need_no_remaining_credit_or_extension() -> InferenceResult<()> {
    let chain = MeteredChain::new(None);
    let mut execution = StageExecution::begin(Some(&chain), &ids(), None)?;
    execution.reserve(StageWork::Decode(1))?.complete();
    execution.ensure_cached_admission()?;
    execution.record_result(&Ok(()));
    drop(execution);
    let trace = chain.trace.lock().unwrap();
    assert_eq!(trace.authorizations, [0, 1]);
    let usage = StageUsage {
        decode: 1,
        ..Default::default()
    };
    assert_eq!(
        trace.finished,
        [(StageOutcome::Completed, usage, StageUsage::default())]
    );
    Ok(())
}

#[test]
fn cached_frames_advance_limits_and_verify_counts_all_inputs() -> InferenceResult<()> {
    let chain = MeteredChain::new(None);
    let ids = ids();
    let mut execution = StageExecution::begin(Some(&chain), &ids, None)?;
    // Fused decode misses locally, so no work or frame is committed.
    drop(execution.reserve(StageWork::Decode(1))?);
    execution.reserve(StageWork::Prefill(7))?.forward_cached();
    execution.reserve(StageWork::Verify(3))?.complete();
    execution.reserve(StageWork::Decode(1))?.complete();
    execution.record_result(&Ok(()));
    drop(execution);
    let trace = chain.trace.lock().unwrap();
    assert_eq!(
        trace.attempt,
        Some(StageAttempt {
            request_id: ids.request_id,
            session_id: ids.session_id,
        })
    );
    assert_eq!(trace.frontend_request_id, Some([7; 16]));
    assert_eq!(trace.authorizations, [0, 1, 7, 10, 11]);
    let usage = StageUsage {
        decode: 1,
        verify: 3,
        ..Default::default()
    };
    assert_eq!(
        trace.finished,
        [(StageOutcome::Completed, usage, StageUsage::default())]
    );
    Ok(())
}

#[test]
fn initial_refusal_closes_the_partial_attempt_once() {
    let chain = MeteredChain::new(Some(1));
    let error = StageExecution::begin(Some(&chain), &ids(), None)
        .err()
        .unwrap();
    assert_eq!(error.message(), "split stage authorization failed");
    let trace = chain.trace.lock().unwrap();
    assert_eq!(trace.authorizations, [0]);
    assert_eq!(
        trace.finished,
        [(
            StageOutcome::Failed,
            StageUsage::default(),
            StageUsage::default()
        )]
    );
}

#[test]
fn denied_extension_preserves_only_completed_work_on_early_return() -> InferenceResult<()> {
    let chain = MeteredChain::new(Some(3));
    let execution = StageExecution::begin(Some(&chain), &ids(), None)?;
    execution.reserve(StageWork::Prefill(4))?.complete();
    assert!(execution.reserve(StageWork::Decode(1)).is_err());
    drop(execution);
    let trace = chain.trace.lock().unwrap();
    let usage = StageUsage {
        prefill: 4,
        ..Default::default()
    };
    assert_eq!(trace.authorizations, [0, 4, 5]);
    assert_eq!(
        trace.finished,
        [(StageOutcome::Failed, usage, StageUsage::default())]
    );
    Ok(())
}

#[test]
fn cancellation_during_extension_stops_before_enqueue() -> InferenceResult<()> {
    let token = CancellationToken::new();
    let mut chain = MeteredChain::new(None);
    chain.cancel_on_extension = Some(token.clone());
    let execution = StageExecution::begin(Some(&chain), &ids(), Some(&token))?;
    let error = execution.reserve(StageWork::Decode(1)).err().unwrap();
    assert_eq!(error.kind(), InferenceErrorKind::Cancelled);
    drop(execution);
    let trace = chain.trace.lock().unwrap();
    assert_eq!(
        trace.finished,
        [(
            StageOutcome::Cancelled,
            StageUsage::default(),
            StageUsage::default()
        )]
    );
    Ok(())
}

#[test]
fn a_stage_coordinator_cannot_be_silently_ignored_on_an_unsplit_model() {
    let hooks =
        ModelServingHooks::default().with_stage_coordinator(Arc::new(MeteredChain::new(None)));
    let args = super::enc_dec_lane_admission::modelless_stage_openai_args();
    assert!(
        args.into_backend_with_stage_coordinator(hooks.stage_coordinator().unwrap())
            .err()
            .unwrap()
            .to_string()
            .contains("stage coordination requires a split model")
    );
}
