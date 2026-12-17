//! Resolve an attempt before touching its runtime session, then reserve only
//! positions that remain after the local cache lookup.

use std::sync::Arc;

use anyhow::{Result, bail};
use skippy_protocol::binary::{StageWireMessage, WireMessageKind};

use crate::stage_session::{
    StageAttempt, StageReservation, StageSession, StageSessions, StageWork,
};

pub(super) enum FrameAdmission {
    Disabled,
    Control,
    Prefill(Arc<StageSession>),
    Decode(Arc<StageSession>),
    Verify(Arc<StageSession>),
}

impl FrameAdmission {
    pub(super) fn resolve(
        sessions: Option<&dyn StageSessions>,
        message: &StageWireMessage,
    ) -> Result<Self> {
        use WireMessageKind::*;
        let Some(sessions) = sessions else {
            return Ok(Self::Disabled);
        };
        let session = || -> Result<_> {
            let session = sessions.session(StageAttempt {
                request_id: message.request_id,
                session_id: message.session_id,
            })?;
            session.ensure_admitted()?;
            Ok(session)
        };
        // Exhaustive so a new execution path has to choose its accounting.
        Ok(match message.kind {
            PrefillEmbd | PrefillFinalEmbd | PrefillReadout => Self::Prefill(session()?),
            DecodeEmbd
            | DecodeReadout
            | DecodeLightCtx
            | DecodeReplayEmbd
            | DecodeReplayFinalEmbd
            | TryRestorePrefillDecode => Self::Decode(session()?),
            VerifyWindow => Self::Verify(session()?),
            // Stop also runs on cache fallback and after the host has closed
            // the attempt. It releases runtime state, not the work allowance.
            Stop | TrimSession | RetireVerifyWindow | DiscardStaleWindows | StateImport
            | StateExport | ConfigureGeneration | ProbePrefill | RestorePrefill
            | TryRestorePrefill | PredictionReturnOpen | Receipts => Self::Control,
        })
    }

    pub(super) fn reserve(&self, executable_tokens: usize) -> Result<Option<StageReservation>> {
        let (session, work) = match self {
            Self::Disabled => return Ok(None),
            Self::Control => bail!("control frame cannot submit stage work"),
            Self::Prefill(session) => (session, StageWork::Prefill(executable_tokens as u64)),
            // One stage step, even if the wire sideband carries history.
            Self::Decode(session) => (session, StageWork::Decode(1)),
            Self::Verify(session) => (session, StageWork::Verify(executable_tokens as u64)),
        };
        session.reserve(work).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage_session::StageUsage;
    use anyhow::Context;
    use std::collections::HashMap;

    struct Attempts(HashMap<StageAttempt, Arc<StageSession>>);

    impl StageSessions for Attempts {
        fn session(&self, attempt: StageAttempt) -> Result<Arc<StageSession>> {
            self.0.get(&attempt).cloned().context("unknown attempt")
        }
    }

    fn frame(attempt: StageAttempt, kind: WireMessageKind) -> StageWireMessage {
        let mut message =
            StageWireMessage::stop_with_identity(attempt.request_id, attempt.session_id);
        message.kind = kind;
        message
    }

    #[test]
    fn cached_prefill_requires_admission_even_when_no_work_is_reserved() -> Result<()> {
        let attempt = StageAttempt {
            request_id: 11,
            session_id: 13,
        };
        let session = Arc::new(StageSession::new(0));
        let attempts = Attempts(HashMap::from([(attempt, session.clone())]));
        let resolve = |kind| FrameAdmission::resolve(Some(&attempts), &frame(attempt, kind));
        assert!(resolve(WireMessageKind::PrefillEmbd).is_err());
        assert!(resolve(WireMessageKind::TryRestorePrefillDecode).is_err());
        assert!(resolve(WireMessageKind::ConfigureGeneration).is_ok());

        session.extend(1)?;
        let first = resolve(WireMessageKind::PrefillEmbd)?;
        assert_eq!(session.usage(), StageUsage::default());
        first.reserve(1)?.unwrap().complete();
        // A full hit is still valid with no remaining compute allowance.
        let cached = resolve(WireMessageKind::PrefillEmbd)?;
        assert!(cached.reserve(1).is_err());
        assert_eq!(session.close().prefill, 1);
        assert!(resolve(WireMessageKind::PrefillEmbd).is_err());
        assert!(resolve(WireMessageKind::Stop).is_ok());
        Ok(())
    }

    #[test]
    fn retries_sharing_runtime_state_cannot_spend_each_others_grants() -> Result<()> {
        let first = StageAttempt {
            request_id: 11,
            session_id: 13,
        };
        let retry = StageAttempt {
            request_id: 12,
            ..first
        };
        let attempts = Attempts(HashMap::from([
            (first, Arc::new(StageSession::new(6))),
            (retry, Arc::new(StageSession::new(1))),
        ]));
        let resolve =
            |attempt, kind| FrameAdmission::resolve(Some(&attempts), &frame(attempt, kind));
        let prefill = resolve(first, WireMessageKind::PrefillFinalEmbd)?;
        // Full hit skips submission. A partial hit submits only its suffix.
        assert_eq!(attempts.session(first)?.usage(), StageUsage::default());
        prefill.reserve(2)?.unwrap().complete();
        let verify = resolve(first, WireMessageKind::VerifyWindow)?;
        assert!(verify.reserve(5).is_err());
        verify.reserve(4)?.unwrap().complete();
        assert!(
            resolve(first, WireMessageKind::DecodeEmbd)?
                .reserve(1)
                .is_err()
        );
        resolve(retry, WireMessageKind::DecodeEmbd)?
            .reserve(1)?
            .unwrap()
            .complete();
        assert_eq!(
            attempts.session(first)?.close(),
            StageUsage {
                prefill: 2,
                verify: 4,
                ..Default::default()
            }
        );
        assert_eq!(
            attempts.session(retry)?.close(),
            StageUsage {
                decode: 1,
                ..Default::default()
            }
        );
        Ok(())
    }

    #[test]
    fn restore_hit_and_replay_each_execute_one_step_independent_of_history() -> Result<()> {
        let attempt = StageAttempt {
            request_id: 5,
            session_id: 7,
        };
        let session = Arc::new(StageSession::new(3));
        let attempts = Attempts(HashMap::from([(attempt, session.clone())]));
        for kind in [
            WireMessageKind::TryRestorePrefillDecode,
            WireMessageKind::DecodeReplayEmbd,
            WireMessageKind::DecodeReplayFinalEmbd,
        ] {
            let admission = FrameAdmission::resolve(Some(&attempts), &frame(attempt, kind))?;
            admission.reserve(4096)?.unwrap().complete();
        }
        assert_eq!(session.close().decode, 3);
        Ok(())
    }

    #[test]
    fn unknown_attempt_fails_closed_for_work_but_allows_cleanup() -> Result<()> {
        let attempts = Attempts(HashMap::new());
        let attempt = StageAttempt {
            request_id: 8,
            session_id: 9,
        };
        for kind in [
            WireMessageKind::PrefillEmbd,
            WireMessageKind::PrefillReadout,
            WireMessageKind::VerifyWindow,
            WireMessageKind::DecodeEmbd,
            WireMessageKind::TryRestorePrefillDecode,
        ] {
            let message = frame(attempt, kind);
            assert!(FrameAdmission::resolve(Some(&attempts), &message).is_err());
            assert!(
                FrameAdmission::resolve(None, &message)?
                    .reserve(1)?
                    .is_none()
            );
        }
        for kind in [
            WireMessageKind::Stop,
            WireMessageKind::TrimSession,
            WireMessageKind::DiscardStaleWindows,
            WireMessageKind::ProbePrefill,
        ] {
            let control = FrameAdmission::resolve(Some(&attempts), &frame(attempt, kind))?;
            assert!(control.reserve(1).is_err());
        }
        Ok(())
    }
}
