use std::{fs, path::Path};

use anyhow::{Context, Result};
use serde_json::Value;

use crate::report::NativeMtpOpenAiMetricsReport;

pub(super) fn read_metrics(
    stage0_log: &Path,
    stage1_log: &Path,
) -> Result<NativeMtpOpenAiMetricsReport> {
    let mut metrics = NativeMtpOpenAiMetricsReport::default();
    for path in [stage0_log, stage1_log] {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        metrics.fatal_error_events += count_fatal_log_lines(&text);
        for line in text.lines() {
            let Ok(event) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            apply_telemetry_event(&mut metrics, &event);
        }
    }
    Ok(metrics)
}

fn apply_telemetry_event(metrics: &mut NativeMtpOpenAiMetricsReport, event: &Value) {
    let Some(name) = event.get("event").and_then(Value::as_str) else {
        return;
    };
    let attrs = event.get("attributes").unwrap_or(&Value::Null);
    match name {
        "stage.openai_decode_token" => {
            metrics.decode_token_events += 1;
            apply_native_mtp_verification(metrics, attrs);
        }
        "stage.openai_native_mtp_verify" => {
            metrics.batched_verify_events += 1;
            match apply_native_mtp_verification(metrics, attrs) {
                Some("accepted") => metrics.batched_accepted_events += 1,
                Some("rejected") => metrics.batched_rejected_events += 1,
                _ => {}
            }
        }
        "stage.openai_decode" | "stage.openai_generation_summary" => {
            apply_generation_summary(metrics, attrs);
        }
        _ => {}
    }
}

fn apply_generation_summary(metrics: &mut NativeMtpOpenAiMetricsReport, attrs: &Value) {
    metrics.native_mtp_enabled |= attr_bool(attrs, "llama_stage.native_mtp.enabled");
    if let Some(drafted) = attr_u64(attrs, "llama_stage.native_mtp.drafted") {
        metrics.drafted_tokens = drafted;
    }
    if let Some(accepted) = attr_u64(attrs, "llama_stage.native_mtp.accepted") {
        metrics.accepted_tokens = accepted;
    }
    if let Some(rejected) = attr_u64(attrs, "llama_stage.native_mtp.rejected") {
        metrics.rejected_tokens = rejected;
    }
    if let Some(pending) = attr_u64(attrs, "llama_stage.native_mtp.pending") {
        metrics.pending_tokens = pending;
    }
    if let Some(verifications) = attr_u64(attrs, "llama_stage.native_mtp.verifications") {
        metrics.verification_count = verifications;
    }
    if let Some(proposal_compute_us) = attr_i64(attrs, "llama_stage.native_mtp.proposal_compute_us")
    {
        metrics.proposal_compute_us = proposal_compute_us;
    }
    if let Some(verification_compute_us) =
        attr_i64(attrs, "llama_stage.native_mtp.verification_compute_us")
    {
        metrics.verification_compute_us = verification_compute_us;
    }
    let updated_mtp_counts = attr_u64(attrs, "llama_stage.native_mtp.drafted").is_some()
        || attr_u64(attrs, "llama_stage.native_mtp.accepted").is_some()
        || attr_u64(attrs, "llama_stage.native_mtp.rejected").is_some();
    if let Some(accept_rate) = attr_f64(attrs, "llama_stage.native_mtp.accept_rate") {
        metrics.accept_rate = accept_rate;
    } else if updated_mtp_counts {
        let verified = metrics
            .accepted_tokens
            .saturating_add(metrics.rejected_tokens);
        metrics.accept_rate = if verified == 0 {
            0.0
        } else {
            metrics.accepted_tokens as f64 / verified as f64
        };
    }
    if let Some(draft_yield) = attr_f64(attrs, "llama_stage.native_mtp.draft_yield") {
        metrics.draft_yield = draft_yield;
    } else if updated_mtp_counts {
        metrics.draft_yield = if metrics.drafted_tokens == 0 {
            0.0
        } else {
            metrics.accepted_tokens as f64 / metrics.drafted_tokens as f64
        };
    }
    apply_batched_generation_summary(metrics, attrs);
}

fn apply_batched_generation_summary(metrics: &mut NativeMtpOpenAiMetricsReport, attrs: &Value) {
    if let Some(value) = attr_f64(
        attrs,
        "llama_stage.native_mtp.batched.accepted_verify_elapsed_ms",
    ) {
        metrics.batched_accepted_verify_elapsed_ms = value;
    }
    if let Some(value) = attr_f64(
        attrs,
        "llama_stage.native_mtp.batched.accepted_verify_elapsed_avg_ms",
    ) {
        metrics.batched_accepted_verify_avg_ms = value;
    }
    if let Some(value) = attr_f64(
        attrs,
        "llama_stage.native_mtp.batched.rejected_verify_elapsed_ms",
    ) {
        metrics.batched_rejected_verify_elapsed_ms = value;
    }
    if let Some(value) = attr_f64(
        attrs,
        "llama_stage.native_mtp.batched.rejected_verify_elapsed_avg_ms",
    ) {
        metrics.batched_rejected_verify_avg_ms = value;
    }
    if let Some(value) = attr_u64(attrs, "llama_stage.native_mtp.batched.consumed_positions") {
        metrics.batched_consumed_positions = value;
    }
    if let Some(value) = attr_u64(attrs, "llama_stage.native_mtp.batched.committed_positions") {
        metrics.batched_committed_positions = value;
    }
    if let Some(value) = attr_u64(attrs, "llama_stage.native_mtp.batched.trim_count") {
        metrics.batched_trim_count = value;
    }
    if let Some(value) = attr_f64(attrs, "llama_stage.native_mtp.batched.trim_elapsed_ms") {
        metrics.batched_trim_elapsed_ms = value;
    }
    if let Some(value) = attr_f64(attrs, "llama_stage.native_mtp.batched.trim_local_ms") {
        metrics.batched_trim_local_ms = value;
    }
    if let Some(value) = attr_f64(
        attrs,
        "llama_stage.native_mtp.batched.trim_downstream_write_ms",
    ) {
        metrics.batched_trim_downstream_write_ms = value;
    }
    if let Some(value) = attr_f64(
        attrs,
        "llama_stage.native_mtp.batched.trim_downstream_wait_ms",
    ) {
        metrics.batched_trim_downstream_wait_ms = value;
    }
}

fn apply_native_mtp_verification<'a>(
    metrics: &mut NativeMtpOpenAiMetricsReport,
    attrs: &'a Value,
) -> Option<&'a str> {
    let verification = attrs
        .get("llama_stage.native_mtp.verification")
        .and_then(Value::as_str)?;
    match verification {
        "accepted" => {
            metrics.native_mtp_enabled = true;
            metrics.accepted_tokens += 1;
            metrics.verification_count += 1;
        }
        "rejected" => {
            metrics.native_mtp_enabled = true;
            metrics.rejected_tokens += 1;
            metrics.verification_count += 1;
        }
        _ => {}
    }
    Some(verification)
}

fn count_fatal_log_lines(text: &str) -> u64 {
    text.lines()
        .filter(|line| {
            line.contains("panicked")
                || line.contains("service_unavailable")
                || line.contains("llama_decode failed for MTP sidecar sync")
        })
        .count() as u64
}

fn attr_bool(attrs: &Value, key: &str) -> bool {
    attrs.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn attr_u64(attrs: &Value, key: &str) -> Option<u64> {
    attrs.get(key).and_then(Value::as_u64)
}

fn attr_i64(attrs: &Value, key: &str) -> Option<i64> {
    attrs.get(key).and_then(Value::as_i64)
}

fn attr_f64(attrs: &Value, key: &str) -> Option<f64> {
    attrs
        .get(key)
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn telemetry_parser_extracts_native_mtp_counts() {
        let mut metrics = NativeMtpOpenAiMetricsReport::default();
        apply_telemetry_event(
            &mut metrics,
            &json!({
                "event": "stage.openai_native_mtp_verify",
                "attributes": {
                    "llama_stage.native_mtp.verification": "accepted",
                }
            }),
        );
        apply_telemetry_event(
            &mut metrics,
            &json!({
                "event": "stage.openai_decode_token",
                "attributes": {}
            }),
        );
        apply_telemetry_event(
            &mut metrics,
            &json!({
                "event": "stage.openai_decode",
                "attributes": {
                    "llama_stage.native_mtp.enabled": true,
                    "llama_stage.native_mtp.drafted": 4,
                    "llama_stage.native_mtp.accepted": 3,
                    "llama_stage.native_mtp.rejected": 1,
                    "llama_stage.native_mtp.pending": 0,
                    "llama_stage.native_mtp.verifications": 4,
                    "llama_stage.native_mtp.accept_rate": 0.75,
                    "llama_stage.native_mtp.draft_yield": 0.75,
                    "llama_stage.native_mtp.proposal_compute_us": 11,
                    "llama_stage.native_mtp.verification_compute_us": 22,
                    "llama_stage.native_mtp.batched.accepted_verify_elapsed_ms": 30.0,
                    "llama_stage.native_mtp.batched.accepted_verify_elapsed_avg_ms": 10.0,
                    "llama_stage.native_mtp.batched.rejected_verify_elapsed_ms": 12.0,
                    "llama_stage.native_mtp.batched.rejected_verify_elapsed_avg_ms": 12.0,
                    "llama_stage.native_mtp.batched.consumed_positions": 8,
                    "llama_stage.native_mtp.batched.committed_positions": 7,
                    "llama_stage.native_mtp.batched.trim_count": 1,
                    "llama_stage.native_mtp.batched.trim_elapsed_ms": 4.0,
                    "llama_stage.native_mtp.batched.trim_local_ms": 1.0,
                    "llama_stage.native_mtp.batched.trim_downstream_write_ms": 0.5,
                    "llama_stage.native_mtp.batched.trim_downstream_wait_ms": 2.5,
                }
            }),
        );

        assert!(metrics.native_mtp_enabled);
        assert_eq!(metrics.drafted_tokens, 4);
        assert_eq!(metrics.accepted_tokens, 3);
        assert_eq!(metrics.rejected_tokens, 1);
        assert_eq!(metrics.verification_count, 4);
        assert_eq!(metrics.accept_rate, 0.75);
        assert_eq!(metrics.draft_yield, 0.75);
        assert_eq!(metrics.proposal_compute_us, 11);
        assert_eq!(metrics.verification_compute_us, 22);
        assert_batched_mtp_metrics(&metrics);
    }

    fn assert_batched_mtp_metrics(metrics: &NativeMtpOpenAiMetricsReport) {
        assert_eq!(metrics.batched_accepted_verify_elapsed_ms, 30.0);
        assert_eq!(metrics.batched_accepted_verify_avg_ms, 10.0);
        assert_eq!(metrics.batched_rejected_verify_elapsed_ms, 12.0);
        assert_eq!(metrics.batched_rejected_verify_avg_ms, 12.0);
        assert_eq!(metrics.batched_consumed_positions, 8);
        assert_eq!(metrics.batched_committed_positions, 7);
        assert_eq!(metrics.batched_trim_count, 1);
        assert_eq!(metrics.batched_trim_elapsed_ms, 4.0);
        assert_eq!(metrics.batched_trim_local_ms, 1.0);
        assert_eq!(metrics.batched_trim_downstream_write_ms, 0.5);
        assert_eq!(metrics.batched_trim_downstream_wait_ms, 2.5);
        assert_eq!(metrics.batched_verify_events, 1);
        assert_eq!(metrics.batched_accepted_events, 1);
        assert_eq!(metrics.decode_token_events, 1);
    }

    #[test]
    fn telemetry_parser_counts_batched_rejections() {
        let mut metrics = NativeMtpOpenAiMetricsReport::default();

        apply_telemetry_event(
            &mut metrics,
            &json!({
                "event": "stage.openai_native_mtp_verify",
                "attributes": {
                    "llama_stage.native_mtp.verification": "rejected",
                }
            }),
        );

        assert!(metrics.native_mtp_enabled);
        assert_eq!(metrics.rejected_tokens, 1);
        assert_eq!(metrics.verification_count, 1);
        assert_eq!(metrics.batched_verify_events, 1);
        assert_eq!(metrics.batched_rejected_events, 1);
    }

    #[test]
    fn telemetry_parser_distinguishes_comparison_accept_rate_from_draft_yield() {
        let mut metrics = NativeMtpOpenAiMetricsReport::default();
        let expected_accept_rate = 93.0 / 143.0;
        let expected_draft_yield = 93.0 / 232.0;

        apply_telemetry_event(
            &mut metrics,
            &json!({
                "event": "stage.openai_generation_summary",
                "attributes": {
                    "llama_stage.native_mtp.enabled": true,
                    "llama_stage.native_mtp.drafted": 232,
                    "llama_stage.native_mtp.accepted": 93,
                    "llama_stage.native_mtp.rejected": 50,
                    "llama_stage.native_mtp.verifications": 143,
                    "llama_stage.native_mtp.accept_rate": expected_accept_rate,
                    "llama_stage.native_mtp.draft_yield": expected_draft_yield,
                }
            }),
        );

        assert_eq!(metrics.drafted_tokens, 232);
        assert_eq!(metrics.accepted_tokens, 93);
        assert_eq!(metrics.rejected_tokens, 50);
        assert!((metrics.accept_rate - expected_accept_rate).abs() < 1e-12);
        assert!((metrics.draft_yield - expected_draft_yield).abs() < 1e-12);

        let mut derived = NativeMtpOpenAiMetricsReport::default();
        apply_telemetry_event(
            &mut derived,
            &json!({
                "event": "stage.openai_generation_summary",
                "attributes": {
                    "llama_stage.native_mtp.enabled": true,
                    "llama_stage.native_mtp.drafted": 232,
                    "llama_stage.native_mtp.accepted": 93,
                    "llama_stage.native_mtp.rejected": 50,
                    "llama_stage.native_mtp.accept_rate": expected_accept_rate,
                }
            }),
        );
        assert!((derived.draft_yield - expected_draft_yield).abs() < 1e-12);

        apply_telemetry_event(
            &mut derived,
            &json!({
                "event": "stage.openai_decode_token",
                "attributes": {
                    "llama_stage.native_mtp.verification": "accepted",
                }
            }),
        );
        apply_telemetry_event(
            &mut derived,
            &json!({
                "event": "stage.openai_generation_summary",
                "attributes": {
                    "llama_stage.completion_token_count": 94,
                }
            }),
        );
        assert!((derived.accept_rate - expected_accept_rate).abs() < 1e-12);
        assert!((derived.draft_yield - expected_draft_yield).abs() < 1e-12);
    }

    #[test]
    fn fatal_counter_ignores_connection_retry_noise() {
        let text = "\
downstream connect retry: error=Connection refused (os error 61)
llama_decode failed for MTP sidecar sync
";
        assert_eq!(count_fatal_log_lines(text), 1);
    }
}
