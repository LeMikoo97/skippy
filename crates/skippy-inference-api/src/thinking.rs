//! Client-facing summary of the reasoning controls a served model offers.
//!
//! The value is produced by Skippy's load-time, render-only probe of the
//! *selected* chat template (see `skippy_serving::thinking_probe`) and rides on
//! the model object served by `/v1/models`. It is a summary, not raw evidence:
//! the probe's prompt hashes, cases, and fingerprint stay in Skippy's
//! diagnostics and never appear on the wire.
//!
//! This records which effort values change the rendered prompt. The probe
//! never runs a forward pass.

use crate::ReasoningEffort;
use serde::{Deserialize, Serialize};

/// Reasoning controls a client can offer for one served model.
///
/// Absent from a model object that was never probed: an unprobed control is
/// unknown, not off.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ThinkingControls {
    /// Whether the native parser recognizes reasoning in the default render.
    /// This does not imply that reasoning can be disabled, or that it will occur.
    /// `None` means the renderer did not supply this evidence.
    pub reasoning_parser: Option<bool>,
    /// Open Responses effort values that produced a distinct render. For a
    /// binary model, the probe prefers `none` for Off and `high` for On.
    pub efforts: Vec<ReasoningEffort>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wire_shape_is_the_client_summary_and_nothing_else() {
        let controls = ThinkingControls {
            reasoning_parser: Some(true),
            efforts: vec![ReasoningEffort::None, ReasoningEffort::High],
        };
        let serialized = serde_json::to_value(&controls).expect("serialize thinking controls");
        assert_eq!(
            serialized,
            serde_json::json!({ "reasoning_parser": true, "efforts": ["none", "high"] })
        );
        let restored: ThinkingControls =
            serde_json::from_value(serialized).expect("deserialize thinking controls");
        assert_eq!(restored, controls);
    }

    #[test]
    fn a_model_without_controls_still_reports_the_summary_shape() {
        let serialized =
            serde_json::to_value(ThinkingControls::default()).expect("serialize thinking controls");
        assert_eq!(
            serialized,
            serde_json::json!({ "reasoning_parser": null, "efforts": [] })
        );
    }
}
