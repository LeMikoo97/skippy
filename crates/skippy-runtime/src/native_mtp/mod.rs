#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeMtpDraft {
    pub token_ids: Vec<i32>,
    pub proposal_compute_us: i64,
}

impl NativeMtpDraft {
    /// Most draft tokens one native MTP proposal can return.
    pub const MAX_TOKENS: usize = skippy::MTP_MAX_DRAFT_TOKENS;

    pub(crate) fn from_proposal(proposal: &skippy::MtpDraftProposal) -> Option<Self> {
        if !proposal.available() {
            return None;
        }
        let tokens = proposal.tokens();
        let token_count = tokens.len().min(Self::MAX_TOKENS);
        if token_count == 0 {
            return None;
        }
        Some(Self {
            token_ids: tokens[..token_count].iter().map(|token| token.0).collect(),
            proposal_compute_us: proposal.proposal_compute_us(),
        })
    }
}
