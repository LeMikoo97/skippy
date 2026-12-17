//! Exercise the real worker and its acknowledgment socket without a model.

use super::*;
use crate::runtime_state::RuntimeState;
use crate::stage_session::{StageAttempt, StageSession, StageSessions, StageUsage};
use crate::telemetry::TelemetryLevel;
use skippy_protocol::binary::{StageStateHeader, WireReplyKind, recv_reply};
use std::io::Read;

struct Admitted(Arc<StageSession>);

impl StageSessions for Admitted {
    fn session(&self, attempt: StageAttempt) -> Result<Arc<StageSession>> {
        assert_eq!((attempt.request_id, attempt.session_id), (11, 13));
        Ok(self.0.clone())
    }
}

#[test]
fn denied_work_and_failed_input_return_the_lane_without_ack_or_charge() -> Result<()> {
    let config = StageConfig {
        stage_index: 1,
        layer_start: 1,
        layer_end: 2,
        ctx_size: 512,
        lane_count: 1,
        ..StageConfig::default()
    };
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let runtime = RuntimeState::new_modelless_with_capacity_for_test(1, config.ctx_size);
    let scheduler = IterationScheduler::new(
        Arc::new(Mutex::new(runtime)),
        &config,
        1,
        true,
        None,
        telemetry.clone(),
    )?;
    let ownership = Arc::new(ConnectionSessionOwnership::with_capacity(1));
    let listener = TcpListener::bind("127.0.0.1:0")?;
    // An intentionally truncated activation guarantees that even when
    // granted a position the worker will stop before touching a model.
    for (kind, limit, count) in [
        (WireMessageKind::PrefillEmbd, Some(0), 1),
        (WireMessageKind::DecodeEmbd, Some(0), 1),
        (WireMessageKind::VerifyWindow, Some(0), 1),
        (WireMessageKind::PrefillReadout, Some(0), 1),
        (WireMessageKind::PrefillEmbd, Some(1), 2),
        (WireMessageKind::PrefillEmbd, Some(1), 1),
        (WireMessageKind::PrefillEmbd, None, 1),
    ] {
        let admitted = limit.map(|limit| Admitted(Arc::new(StageSession::new(limit))));
        let mut message = StageWireMessage::stop_with_identity(11, 13);
        message.kind = kind;
        message.state = StageStateHeader::new(kind);
        message.token_count = count;
        message.tokens = vec![1; count as usize];
        message.activation = vec![0];
        let mut peer = TcpStream::connect(listener.local_addr()?)?;
        peer.set_read_timeout(Some(Duration::from_secs(2)))?;
        let (mut upstream, _) = listener.accept()?;
        let error = handle_binary_connection(
            &config,
            admitted
                .as_ref()
                .map(|registry| registry as &dyn StageSessions),
            None,
            &scheduler,
            None,
            &telemetry,
            &mut upstream,
            None,
            1,
            0,
            1,
            None,
            false,
            WireCondition::new(0.0, None)?,
            1,
            false,
            None,
            &PredictionReturnSinks::default(),
            ownership.clone(),
            Arc::default(),
            message,
        )
        .expect_err("worker must reject the frame");
        let expected = if limit == Some(0) {
            "stage session is awaiting authorization"
        } else if count == 2 {
            "stage work limit exceeded"
        } else {
            "decode wire activation frame"
        };
        assert!(error.to_string().contains(expected), "{kind:?}: {error:#}");
        if let Some(admitted) = admitted {
            assert_eq!(admitted.0.usage(), StageUsage::default());
        } else {
            // Standalone workers retain the usual early prefill acknowledgment.
            assert_eq!(recv_reply(&mut peer)?.kind, WireReplyKind::Ack);
        }
        assert_eq!(peer.read(&mut [0])?, 0);
        drop(ownership.claim("13", u64::MAX)?);
    }
    Ok(())
}
