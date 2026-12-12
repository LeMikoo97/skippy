//! Whether a ROCm stage's environment overrides keep hipBLAS accumulation
//! compatible with receipts.
//!
//! Receipts on ROCm ask `ggml-hip` for `GGML_PREC_F32` on matrix products so
//! that hipBLAS fallbacks (for example `Q6_K` at `batch > 256` on RDNA3/3.5)
//! accumulate in f32 instead of f16. In `ggml-cuda.cu`, setting
//! `GGML_CUDA_CUBLAS_COMPUTE_TYPE` overrides `GGML_PREC_F32`; any value other
//! than `auto`, `f32`, or `fp32` can push honest hipBLAS columns past the
//! audit tolerance.

/// Why a ROCm stage running with `GGML_CUDA_CUBLAS_COMPUTE_TYPE` set to
/// `compute_type` issues no receipts, when it issues none.
pub(super) fn unaudited_compute_type(compute_type: Option<&str>) -> Option<String> {
    let raw = compute_type?.trim();
    if raw.is_empty()
        || raw.eq_ignore_ascii_case("auto")
        || raw.eq_ignore_ascii_case("f32")
        || raw.eq_ignore_ascii_case("fp32")
    {
        return None;
    }
    Some(format!(
        "GGML_CUDA_CUBLAS_COMPUTE_TYPE is set to {raw:?}, which overrides ROCm receipt f32 \
         hipBLAS accumulation; unset it or set it to auto or f32"
    ))
}

/// Why a ROCm stage in the current process environment issues no receipts,
/// when it issues none.
pub(super) fn unaudited() -> Option<String> {
    let val = std::env::var("GGML_CUDA_CUBLAS_COMPUTE_TYPE").ok();
    unaudited_compute_type(val.as_deref())
}

#[cfg(test)]
mod tests {
    use super::unaudited_compute_type;

    #[test]
    fn unset_auto_and_f32_compute_types_are_allowed() {
        for value in [
            None,
            Some(""),
            Some("  "),
            Some("auto"),
            Some("AUTO"),
            Some("f32"),
            Some("FP32"),
        ] {
            assert_eq!(unaudited_compute_type(value), None, "{value:?}");
        }
    }

    #[test]
    fn reduced_precision_compute_type_overrides_stop_rocm_receipts() {
        for value in ["f16", "fp16", "F16", "bf16", "BF16", "bogus"] {
            let reason = unaudited_compute_type(Some(value)).expect(value);
            assert!(
                reason.contains("GGML_CUDA_CUBLAS_COMPUTE_TYPE"),
                "{value}: {reason}"
            );
        }
    }
}
