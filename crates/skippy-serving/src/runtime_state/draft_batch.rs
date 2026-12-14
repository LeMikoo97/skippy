//! Independent lanes sharing one advisory draft-model forward.
use super::*;
use skippy_runtime::{
    AttachedDFlashProposer, DraftBatchOutput, DraftBatchRequest, DraftKind, DraftProposer,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeDraftRequest {
    pub session_id: String,
    pub anchor: i32,
    pub max_tokens: usize,
    pub base_position: u64,
    pub kind: DraftKind,
}

impl RuntimeDraftRequest {
    pub fn new(
        session_id: String,
        anchor: i32,
        max_tokens: usize,
        base_position: u64,
        kind: DraftKind,
    ) -> Self {
        Self {
            session_id,
            anchor,
            max_tokens,
            base_position,
            kind,
        }
    }

    pub fn dflash(session_id: String, anchor: i32, max_tokens: usize, base_position: u64) -> Self {
        Self::new(
            session_id,
            anchor,
            max_tokens,
            base_position,
            DraftKind::DFlash,
        )
    }
}

impl RuntimeState {
    pub fn propose_draft_batch_with(
        &mut self,
        proposer: &mut impl DraftProposer,
        requests: &[&RuntimeDraftRequest],
    ) -> Result<DraftBatchOutput> {
        self.complete_parked_session_ends();
        if requests.is_empty() {
            return Ok(DraftBatchOutput::default());
        }
        let expected_kind = proposer.kind();
        anyhow::ensure!(
            requests.iter().all(|request| request.kind == expected_kind),
            "mixed draft kinds in batch (expected {})",
            expected_kind.as_str()
        );
        let indexes: BTreeMap<_, _> = requests
            .iter()
            .enumerate()
            .map(|(index, request)| (request.session_id.as_str(), index))
            .collect();
        anyhow::ensure!(indexes.len() == requests.len(), "duplicate draft session");
        let mut order = Vec::with_capacity(requests.len());
        let mut native: Vec<DraftBatchRequest<'_>> = self
            .sessions
            .iter_mut()
            .filter_map(|(id, lane)| {
                let &index = indexes.get(id.as_str())?;
                let request = requests[index];
                order.push(index);
                Some(DraftBatchRequest {
                    session: &mut lane.session,
                    anchor: request.anchor,
                    max_tokens: request.max_tokens,
                })
            })
            .collect();
        anyhow::ensure!(
            native.len() == requests.len(),
            "draft session is not active"
        );
        let output = proposer.propose_batch(&mut native)?;
        let mut proposals = vec![None; requests.len()];
        for (index, proposal) in order.into_iter().zip(output.proposals) {
            proposals[index] = proposal;
        }
        Ok(DraftBatchOutput {
            proposals,
            shared_lanes: output.shared_lanes,
        })
    }

    pub fn propose_draft_batch(
        &mut self,
        requests: &[&RuntimeDraftRequest],
    ) -> Result<DraftBatchOutput> {
        let Some(first) = requests.first() else {
            return Ok(DraftBatchOutput::default());
        };
        let kind = first.kind;
        anyhow::ensure!(
            requests.iter().all(|request| request.kind == kind),
            "mixed draft kinds in batch"
        );
        match kind {
            DraftKind::DFlash => {
                self.propose_draft_batch_with(&mut AttachedDFlashProposer, requests)
            }
            DraftKind::Standalone | DraftKind::External => Ok(DraftBatchOutput {
                proposals: vec![None; requests.len()],
                shared_lanes: 0,
            }),
        }
    }
}
