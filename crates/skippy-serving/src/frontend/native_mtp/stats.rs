use std::collections::BTreeMap;

use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::frontend) enum NativeMtpVerification {
    #[default]
    NoPending,
    Accepted {
        draft: i32,
        target: i32,
    },
    Rejected {
        draft: i32,
        target: i32,
    },
}

impl NativeMtpVerification {
    pub(in crate::frontend) fn label(self) -> &'static str {
        match self {
            Self::NoPending => "none",
            Self::Accepted { .. } => "accepted",
            Self::Rejected { .. } => "rejected",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::frontend) struct NativeMtpStats {
    pub(in crate::frontend) drafted_tokens: u64,
    pub(in crate::frontend) accepted_tokens: u64,
    pub(in crate::frontend) rejected_tokens: u64,
    pub(in crate::frontend) pending_tokens: u64,
    pub(in crate::frontend) verification_count: u64,
    pub(in crate::frontend) proposal_compute_us: i64,
    pub(in crate::frontend) verification_compute_us: i64,
}

impl NativeMtpStats {
    pub(in crate::frontend) fn enabled(self) -> bool {
        self.drafted_tokens > 0 || self.verified_tokens() > 0
    }

    pub(in crate::frontend) fn verified_tokens(self) -> u64 {
        self.accepted_tokens.saturating_add(self.rejected_tokens)
    }

    /// Comparison accept rate: `accepted_tokens / (accepted_tokens + rejected_tokens)`.
    ///
    /// Unexamined suffix proposals dropped after the first mismatch are excluded
    /// from the denominator. Distinct from [`Self::draft_yield`] (`accepted / drafted`),
    /// the speculation-gate window acceptance threshold, and native sampler `p_min`.
    pub(in crate::frontend) fn accept_rate(self) -> f64 {
        let verified = self.verified_tokens();
        if verified == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / verified as f64
        }
    }

    /// Effective draft yield: `accepted_tokens / drafted_tokens` (`0.0` when `drafted_tokens == 0`).
    ///
    /// Includes unexamined suffix proposals dropped after an earlier mismatch in the denominator.
    pub(in crate::frontend) fn draft_yield(self) -> f64 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.drafted_tokens as f64
        }
    }

    pub(in crate::frontend) fn insert_attrs(self, attrs: &mut BTreeMap<String, Value>) {
        if !self.enabled() {
            attrs.insert("llama_stage.native_mtp.enabled".to_string(), json!(false));
            return;
        }

        attrs.insert("llama_stage.native_mtp.enabled".to_string(), json!(true));
        attrs.insert(
            "llama_stage.native_mtp.drafted".to_string(),
            json!(self.drafted_tokens),
        );
        attrs.insert(
            "llama_stage.native_mtp.accepted".to_string(),
            json!(self.accepted_tokens),
        );
        attrs.insert(
            "llama_stage.native_mtp.rejected".to_string(),
            json!(self.rejected_tokens),
        );
        attrs.insert(
            "llama_stage.native_mtp.pending".to_string(),
            json!(self.pending_tokens),
        );
        attrs.insert(
            "llama_stage.native_mtp.accept_rate".to_string(),
            json!(self.accept_rate()),
        );
        attrs.insert(
            "llama_stage.native_mtp.draft_yield".to_string(),
            json!(self.draft_yield()),
        );
        attrs.insert(
            "llama_stage.native_mtp.proposal_compute_us".to_string(),
            json!(self.proposal_compute_us),
        );
        attrs.insert(
            "llama_stage.native_mtp.verification_compute_us".to_string(),
            json!(self.verification_compute_us),
        );
        attrs.insert(
            "llama_stage.native_mtp.verifications".to_string(),
            json!(self.verification_count),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attrs_include_disabled_and_enabled_shapes() {
        let mut attrs = BTreeMap::new();
        NativeMtpStats::default().insert_attrs(&mut attrs);
        assert_eq!(
            attrs.get("llama_stage.native_mtp.enabled"),
            Some(&json!(false))
        );
        assert_eq!(attrs.get("llama_stage.native_mtp.draft_yield"), None);
        assert!(!NativeMtpStats::default().enabled());

        let stats = NativeMtpStats {
            drafted_tokens: 1,
            accepted_tokens: 1,
            verification_count: 1,
            proposal_compute_us: 7,
            verification_compute_us: 9,
            ..NativeMtpStats::default()
        };

        let mut attrs = BTreeMap::new();
        stats.insert_attrs(&mut attrs);
        assert_eq!(
            attrs.get("llama_stage.native_mtp.enabled"),
            Some(&json!(true))
        );
        assert_eq!(
            attrs.get("llama_stage.native_mtp.accept_rate"),
            Some(&json!(1.0))
        );
        assert_eq!(
            attrs.get("llama_stage.native_mtp.draft_yield"),
            Some(&json!(1.0))
        );
        assert!(stats.enabled());
    }

    #[test]
    fn accept_rate_and_draft_yield_separate_verified_and_drafted_denominators() {
        let empty = NativeMtpStats::default();
        assert_eq!(empty.accept_rate(), 0.0);
        assert_eq!(empty.draft_yield(), 0.0);

        let stats = NativeMtpStats {
            drafted_tokens: 232,
            accepted_tokens: 93,
            rejected_tokens: 50,
            verification_count: 143,
            ..NativeMtpStats::default()
        };
        let expected_accept_rate = 93.0 / 143.0;
        let expected_draft_yield = 93.0 / 232.0;
        assert!((stats.accept_rate() - expected_accept_rate).abs() < 1e-12);
        assert!((stats.draft_yield() - expected_draft_yield).abs() < 1e-12);

        let mut attrs = BTreeMap::new();
        stats.insert_attrs(&mut attrs);
        assert_eq!(
            attrs.get("llama_stage.native_mtp.drafted"),
            Some(&json!(232))
        );
        assert_eq!(
            attrs.get("llama_stage.native_mtp.accepted"),
            Some(&json!(93))
        );
        assert_eq!(
            attrs.get("llama_stage.native_mtp.rejected"),
            Some(&json!(50))
        );
        assert_eq!(
            attrs.get("llama_stage.native_mtp.accept_rate"),
            Some(&json!(expected_accept_rate))
        );
        assert_eq!(
            attrs.get("llama_stage.native_mtp.draft_yield"),
            Some(&json!(expected_draft_yield))
        );
    }

    #[test]
    fn verification_labels_match_telemetry_values() {
        assert_eq!(NativeMtpVerification::NoPending.label(), "none");
        assert_eq!(
            NativeMtpVerification::Accepted {
                draft: 1,
                target: 1
            }
            .label(),
            "accepted"
        );
        assert_eq!(
            NativeMtpVerification::Rejected {
                draft: 1,
                target: 2
            }
            .label(),
            "rejected"
        );
    }
}
