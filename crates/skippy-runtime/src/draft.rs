//! Strategy-agnostic draft proposal types and batched drafting interface.

use anyhow::Result;

use crate::dflash::proposal_batch::DFlashBatchRequest;
use crate::{DFlashProposal, StageSession};

/// Which draft mechanism produced or is targeted by a proposal request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DraftKind {
    /// Attached DFlash block draft reading target hidden states.
    DFlash,
    /// Standalone draft model running alongside the target.
    Standalone,
    /// External proposer supplying advisory draft tokens.
    External,
}

impl DraftKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DFlash => "dflash",
            Self::Standalone => "standalone",
            Self::External => "external",
        }
    }
}

/// Strategy-agnostic draft tokens proposed after a session's anchor token.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftProposal {
    pub tokens: Vec<i32>,
    /// Draft compute time in microseconds charged to this lane.
    /// In a shared forward pass, each participating lane receives an equal share.
    pub compute_us: u64,
}

impl DraftProposal {
    pub fn new(tokens: Vec<i32>, compute_us: u64) -> Self {
        Self { tokens, compute_us }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

impl From<DFlashProposal> for DraftProposal {
    fn from(proposal: DFlashProposal) -> Self {
        Self {
            tokens: proposal.tokens,
            compute_us: proposal.proposal_compute_us,
        }
    }
}

impl From<DraftProposal> for DFlashProposal {
    fn from(proposal: DraftProposal) -> Self {
        Self {
            tokens: proposal.tokens,
            proposal_compute_us: proposal.compute_us,
        }
    }
}

/// One session's request to propose up to `max_tokens` draft tokens after `anchor`.
pub struct DraftBatchRequest<'a> {
    pub session: &'a mut StageSession,
    pub anchor: i32,
    pub max_tokens: usize,
}

/// Outcome of a batched draft forward pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftBatchOutput {
    /// One optional proposal per input request, in input order.
    pub proposals: Vec<Option<DraftProposal>>,
    /// Number of lanes whose proposal ran in a shared forward pass (`> 1` when shared).
    pub shared_lanes: usize,
}

/// Trait for runtime draft backends that can propose for a batch of lanes.
///
/// The default `propose_batch` runs each lane independently; backends that
/// support multi-lane batched forwards (such as DFlash) override it to share
/// one forward pass across compatible lanes.
pub trait DraftProposer {
    fn kind(&self) -> DraftKind;

    fn propose_one(
        &mut self,
        session: &mut StageSession,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<DraftProposal>>;

    fn propose_batch(
        &mut self,
        requests: &mut [DraftBatchRequest<'_>],
    ) -> Result<DraftBatchOutput> {
        let mut proposals = Vec::with_capacity(requests.len());
        for request in requests.iter_mut() {
            proposals.push(self.propose_one(
                request.session,
                request.anchor,
                request.max_tokens,
            )?);
        }
        Ok(DraftBatchOutput {
            proposals,
            shared_lanes: 0,
        })
    }
}

/// Built-in [`DraftProposer`] backed by a target session's attached DFlash draft.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttachedDFlashProposer;

impl DraftProposer for AttachedDFlashProposer {
    fn kind(&self) -> DraftKind {
        DraftKind::DFlash
    }

    fn propose_one(
        &mut self,
        session: &mut StageSession,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<DraftProposal>> {
        session
            .dflash_propose(anchor, max_tokens)
            .map(|proposal| proposal.map(DraftProposal::from))
    }

    fn propose_batch(
        &mut self,
        requests: &mut [DraftBatchRequest<'_>],
    ) -> Result<DraftBatchOutput> {
        if requests.is_empty() {
            return Ok(DraftBatchOutput::default());
        }
        let before: Vec<u64> = requests
            .iter()
            .map(|request| {
                request
                    .session
                    .dflash_draft_stats()
                    .map_or(0, |stats| stats.shared_proposals)
            })
            .collect();
        let mut native: Vec<DFlashBatchRequest<'_>> = requests
            .iter_mut()
            .map(|request| DFlashBatchRequest {
                session: request.session,
                anchor: request.anchor,
                max_tokens: request.max_tokens,
            })
            .collect();
        let outputs = StageSession::dflash_propose_batch(&mut native)?;
        let shared_lanes = native
            .iter()
            .zip(before)
            .filter(|(request, before)| {
                request
                    .session
                    .dflash_draft_stats()
                    .is_some_and(|stats| stats.shared_proposals > *before)
            })
            .count();
        let proposals = outputs
            .into_iter()
            .map(|proposal| proposal.map(DraftProposal::from))
            .collect();
        Ok(DraftBatchOutput {
            proposals,
            shared_lanes,
        })
    }
}

impl StageSession {
    /// Proposes draft tokens across independent lanes using the attached draft
    /// backend, sharing one forward pass when supported.
    pub fn propose_draft_batch(requests: &mut [DraftBatchRequest<'_>]) -> Result<DraftBatchOutput> {
        AttachedDFlashProposer.propose_batch(requests)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoopExternalProposer {
        calls: usize,
    }

    impl DraftProposer for NoopExternalProposer {
        fn kind(&self) -> DraftKind {
            DraftKind::External
        }

        fn propose_one(
            &mut self,
            _session: &mut StageSession,
            anchor: i32,
            max_tokens: usize,
        ) -> Result<Option<DraftProposal>> {
            self.calls += 1;
            Ok(Some(DraftProposal::new(vec![anchor; max_tokens], 42)))
        }
    }

    #[test]
    fn draft_proposal_converts_losslessly_with_dflash_proposal() {
        let dflash = DFlashProposal {
            tokens: vec![10, 20, 30],
            proposal_compute_us: 1_234,
        };
        let generic = DraftProposal::from(dflash.clone());
        assert_eq!(generic.len(), 3);
        assert!(!generic.is_empty());
        assert_eq!(generic.tokens, [10, 20, 30]);
        assert_eq!(generic.compute_us, 1_234);
        assert_eq!(DFlashProposal::from(generic), dflash);
    }

    #[test]
    fn draft_kind_labels_are_stable() {
        assert_eq!(DraftKind::DFlash.as_str(), "dflash");
        assert_eq!(DraftKind::Standalone.as_str(), "standalone");
        assert_eq!(DraftKind::External.as_str(), "external");
    }

    #[test]
    fn empty_draft_batches_succeed_without_shared_lanes() {
        let output = StageSession::propose_draft_batch(&mut []).unwrap();
        assert!(output.proposals.is_empty());
        assert_eq!(output.shared_lanes, 0);

        let mut proposer = NoopExternalProposer { calls: 0 };
        let empty = proposer.propose_batch(&mut []).unwrap();
        assert!(empty.proposals.is_empty());
        assert_eq!(empty.shared_lanes, 0);
        assert_eq!(proposer.calls, 0);
    }
}
