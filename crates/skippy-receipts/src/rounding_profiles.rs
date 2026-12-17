//! Which rounding profiles a backend may use for a weight type: the table
//! an audit picks its profiles from ([`crate::audit`]), and the one a
//! stage reads at start to know whether an audit can cover the model it
//! serves. A pair without an entry cannot be checked.

use anyhow::{Context, Result};

use crate::activation_rounding::Profile;

/// The backends with measured rounding profiles.
///
/// Vulkan has none: its integer-dot kernels round K-quant weights in a way
/// no profile models, so an honest node with Q4_K_M weights on an integrated
/// GPU passed 2 of 16 audits, and Q8_0 weights there passed with 1% of
/// margin (RECEIPTS_MEASUREMENTS.md, "Vulkan on the final build"). A stage
/// on a backend without a family issues no receipts, and a receipt that
/// names one is not audited (`coverage`).
///
/// ROCm compiles llama.cpp's `ggml-cuda` kernels with HIP: MMVQ
/// (`Q8DivHalf`) for decode, MMQ (`Q8Mul*`) for prefill (with MMA `Q8_0`
/// using an f32 scale `Q8MulF32`), and a hipBLAS fallback that receipts
/// force to f32 accumulation (`Raw`) via `skippy_receipt_needs_f32_matmuls`
/// because RDNA3/3.5 hipBLAS otherwise accumulates `Q6_K` at `batch > 256`
/// in f16. `Q2_K` is excluded on ROCm: its MMA kernel uses f16 block sums
/// that no profile models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendFamily {
    Cpu,
    Cuda,
    Rocm,
    Metal,
}

impl BackendFamily {
    /// The family of a receipt's backend name, such as `CPU`, `CUDA0`,
    /// `ROCm0`, or `MTL0`.
    pub fn of(backend: &str) -> Option<Self> {
        if backend.eq_ignore_ascii_case("cpu") {
            Some(Self::Cpu)
        } else if backend.starts_with("CUDA") {
            Some(Self::Cuda)
        } else if backend.starts_with("ROCm") {
            Some(Self::Rocm)
        } else if backend.starts_with("MTL") || backend.eq_ignore_ascii_case("metal") {
            Some(Self::Metal)
        } else {
            None
        }
    }

    /// [`Self::of`], failing for a backend without rounding profiles.
    pub fn checked(backend: &str) -> Result<Self> {
        Self::of(backend).with_context(|| format!("no rounding profiles for backend {backend} yet"))
    }
}

/// The profiles a backend may use for a weight type. A pair without an
/// entry cannot be checked, which makes the audit unusable rather than
/// letting the most lenient profile decide.
///
/// The CPU multiplies f16 weights with the f32 activation as it is
/// (`vec_dot_type` of f16 is f32, in `ggml_vec_dot_f16_f32` and the
/// llamafile kernels), and rounds the activation to bf16 for bf16 weights.
///
/// CUDA picks its kernel by batch size: MMVQ (`Q8DivHalf`) for decode,
/// MMQ (`Q8MulHalf`) for prefill, and a dequantize-and-cuBLAS path that
/// rounds the activation to f16.
///
/// f16 and bf16 weights on CUDA have none. For f16, decode sums the
/// products in half precision (`mmvf.cu`) and prefill runs cuBLAS with a
/// 16-bit compute type, which no profile of the activation models: an
/// honest node failed every audit, with 278 of 1,120 columns past
/// [`crate::audit`]'s tolerance. bf16 was never measured on CUDA.
///
/// Metal picks its kernel by batch size and GPU generation: `mul_mv` /
/// `mul_mv_ext` (`Raw`) for decode and small batches, `mul_mv_mma` (`Raw`,
/// or `MetalMmaRaw` for `Q4_0`/`Q4_1` whose `dequantize_*` computes
/// `xb->d / 16.h` in half precision) for 2..16-row batches, `mul_mm` /
/// `mul_mm_id*` (`MetalF16`, or `F16`/`Bf16` for 16-bit float weights) on
/// simdgroup matrix units and MoE prefill, and `mul_mm_tensor`
/// (`MetalTf32Rtz`, or `Tf32Rtz` for `F16`/`BF16` weights) on Apple
/// Silicon's Metal 4 tensor ops, which truncate `f32` activations to TF32
/// round-toward-zero against threadgroup `half` (or `bfloat`) weight tiles.
///
/// Q4_1 and Q5_1 have none on CPU or CUDA: their kernels round the product
/// of the weight and activation scales, and the activation block sum, which
/// a profile of the activation alone cannot reproduce
/// (RECEIPTS_MEASUREMENTS.md, "Detection"). Metal dequantizes them without
/// quantizing the activation, so Metal covers them too.
pub fn profiles_for(family: BackendFamily, weight_type: u32) -> Option<&'static [Profile]> {
    use crate::ggml_types::{
        GGML_BF16, GGML_F16, GGML_F32, GGML_IQ4_NL, GGML_IQ4_XS, GGML_Q2_K, GGML_Q3_K, GGML_Q4_0,
        GGML_Q4_1, GGML_Q4_K, GGML_Q5_0, GGML_Q5_1, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    };
    use Profile::{
        Bf16, CpuQ8, CpuQ8K, F16, MetalF16, MetalF16Raw, MetalMmaRaw, MetalTf32Rtz, Q8DivHalf,
        Q8Mul64F32, Q8MulF32, Q8MulHalf, Q8MulHalfSums, Q8MulHalfSumsDp4a, Raw, Tf32Rtz,
    };
    let profiles: &'static [Profile] = match (family, weight_type) {
        (BackendFamily::Cpu | BackendFamily::Cuda | BackendFamily::Rocm, GGML_F32)
        | (BackendFamily::Cpu, GGML_F16) => &[Raw],
        (BackendFamily::Cpu, GGML_BF16) => &[Bf16],
        (BackendFamily::Cpu, GGML_Q8_0 | GGML_Q4_0 | GGML_Q5_0 | GGML_IQ4_NL) => &[CpuQ8],
        (
            BackendFamily::Cpu,
            GGML_Q2_K | GGML_Q3_K | GGML_Q4_K | GGML_Q5_K | GGML_Q6_K | GGML_IQ4_XS,
        ) => &[CpuQ8K],
        (BackendFamily::Cuda, GGML_Q8_0) => &[Q8DivHalf, Q8MulHalf, F16],
        (BackendFamily::Cuda, GGML_Q4_0) => &[Q8DivHalf, Q8MulHalf, F16],
        (BackendFamily::Cuda, GGML_Q4_K | GGML_Q5_K) => {
            &[Q8DivHalf, Q8MulHalfSums, Q8MulHalfSumsDp4a, F16]
        }
        (BackendFamily::Cuda, GGML_Q5_0 | GGML_Q3_K | GGML_Q6_K | GGML_IQ4_NL | GGML_IQ4_XS) => {
            &[Q8DivHalf, Q8MulF32, F16]
        }
        (BackendFamily::Cuda, GGML_Q2_K) => &[Q8DivHalf, Q8Mul64F32, F16],
        (BackendFamily::Rocm, GGML_Q8_0) => &[Q8DivHalf, Q8MulHalf, Q8MulF32, Raw],
        (BackendFamily::Rocm, GGML_Q4_0) => &[Q8DivHalf, Q8MulHalf, Raw],
        (BackendFamily::Rocm, GGML_Q4_K | GGML_Q5_K) => {
            &[Q8DivHalf, Q8MulHalfSums, Q8MulHalfSumsDp4a, Raw]
        }
        (BackendFamily::Rocm, GGML_Q5_0 | GGML_Q3_K | GGML_Q6_K | GGML_IQ4_NL | GGML_IQ4_XS) => {
            &[Q8DivHalf, Q8MulF32, Raw]
        }
        (BackendFamily::Metal, GGML_F16) => &[Raw, Tf32Rtz, F16],
        (BackendFamily::Metal, GGML_BF16) => &[Raw, Tf32Rtz, Bf16],
        (
            BackendFamily::Metal,
            GGML_F32 | GGML_Q8_0 | GGML_Q5_0 | GGML_Q5_1 | GGML_Q2_K | GGML_Q3_K | GGML_Q4_K
            | GGML_Q5_K | GGML_Q6_K | GGML_IQ4_NL | GGML_IQ4_XS,
        ) => &[Raw, MetalTf32Rtz, MetalF16, MetalF16Raw],
        (BackendFamily::Metal, GGML_Q4_0 | GGML_Q4_1) => {
            &[Raw, MetalMmaRaw, MetalTf32Rtz, MetalF16, MetalF16Raw]
        }
        _ => return None,
    };
    Some(profiles)
}

/// The profiles an output head check (`head::key`, `head::every_row`) may
/// use for `weight_type` on `family`.
///
/// Head checks compare opened logits against linear products `W · x` using
/// the exact reference dequantization of `W`, so they cannot model kernels
/// that transform `W` on small batches: CUDA `block_sums` MMQ (`Q4_K`,
/// `Q5_K`) and Metal `mul_mv_mma_gen` (`Q4_0`, `Q4_1`, which divide `xb->d`
/// by `16.h` in half precision for batches of 2..16 or 3..16).
pub fn head_profiles_for(family: BackendFamily, weight_type: u32) -> Option<&'static [Profile]> {
    use crate::ggml_types::{GGML_BF16, GGML_F16, GGML_Q4_0, GGML_Q4_1};
    use Profile::{Bf16, F16, Raw, Tf32Rtz};
    let profiles = profiles_for(family, weight_type)?;
    if profiles.iter().any(|p| p.block_sums().is_some()) {
        return None;
    }
    match (family, weight_type) {
        (BackendFamily::Metal, GGML_Q4_0 | GGML_Q4_1) => None,
        (BackendFamily::Metal, GGML_F16) => Some(&[Raw, Tf32Rtz, F16]),
        (BackendFamily::Metal, GGML_BF16) => Some(&[Raw, Tf32Rtz, Bf16]),
        (BackendFamily::Metal, _) => Some(&[Raw]),
        _ => Some(profiles),
    }
}

/// Why no audit can check a stage on `family` that multiplies `tensors`
/// (name and GGML type), if one of them has a type without profiles.
pub fn unprofiled<'a>(
    family: BackendFamily,
    tensors: impl IntoIterator<Item = (&'a str, u32)>,
) -> Option<String> {
    let (name, ggml_type) = tensors
        .into_iter()
        .find(|(_, ggml_type)| profiles_for(family, *ggml_type).is_none())?;
    Some(format!(
        "no rounding profile for {} weights ({name}) on {family:?}",
        crate::ggml_types::type_name(ggml_type)
    ))
}

/// Why no audit can check the output head `(name, ggml_type)` on `family`.
pub fn unprofiled_head(family: BackendFamily, name: &str, ggml_type: u32) -> Option<String> {
    if profiles_for(family, ggml_type).is_none() {
        return Some(format!(
            "no rounding profile for {} weights ({name}) on {family:?}",
            crate::ggml_types::type_name(ggml_type)
        ));
    }
    if head_profiles_for(family, ggml_type).is_none() {
        return Some(format!(
            "no head rounding profile for {} output weights ({name}) on {family:?}",
            crate::ggml_types::type_name(ggml_type)
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_types::{
        GGML_BF16, GGML_F16, GGML_F32, GGML_IQ4_NL, GGML_IQ4_XS, GGML_Q2_K, GGML_Q3_K, GGML_Q4_0,
        GGML_Q4_1, GGML_Q4_K, GGML_Q5_0, GGML_Q5_1, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    };

    #[test]
    fn each_backend_names_its_own_profiles() {
        assert_eq!(BackendFamily::of("CPU"), Some(BackendFamily::Cpu));
        assert_eq!(BackendFamily::of("CUDA0"), Some(BackendFamily::Cuda));
        assert_eq!(BackendFamily::of("ROCm0"), Some(BackendFamily::Rocm));
        // a backend without measured profiles has no family: Vulkan's kernels
        // round in ways no profile models
        for unprofiled in ["Vulkan0", "Vulkan1", ""] {
            assert_eq!(BackendFamily::of(unprofiled), None, "{unprofiled}");
            assert!(BackendFamily::checked(unprofiled).is_err());
        }
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_Q8_0),
            Some(&[Profile::CpuQ8][..])
        );
        // CUDA's q8 kernels, never the CPU one
        let cuda = profiles_for(BackendFamily::Cuda, GGML_Q8_0).unwrap();
        assert!(!cuda.contains(&Profile::CpuQ8) && !cuda.contains(&Profile::Raw));
        // ROCm's q8 kernels include Q8MulF32 for MMA MMQ and Raw for f32 hipBLAS fallback
        let rocm = profiles_for(BackendFamily::Rocm, GGML_Q8_0).unwrap();
        assert!(
            rocm.contains(&Profile::Q8DivHalf)
                && rocm.contains(&Profile::Q8MulF32)
                && rocm.contains(&Profile::Raw)
                && !rocm.contains(&Profile::CpuQ8)
        );
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_F32),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_F32),
            Some(&[Profile::Raw][..])
        );
        // the CPU kernels take the f32 activation of f16 weights as it is
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_F16),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_BF16),
            Some(&[Profile::Bf16][..])
        );
        // the CPU quantizes K-quant activations per 256, CUDA per 32 or 64
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_Q4_K),
            Some(&[Profile::CpuQ8K][..])
        );
        assert!(
            profiles_for(BackendFamily::Cuda, GGML_Q2_K)
                .unwrap()
                .contains(&Profile::Q8Mul64F32)
        );
        // Q2_K MMA on ROCm uses f16 block sums that no profile models
        assert_eq!(profiles_for(BackendFamily::Rocm, GGML_Q2_K), None);
        // types without a reference dequantization or a known profile have none
        assert_eq!(profiles_for(BackendFamily::Cpu, 19), None);
        assert_eq!(profiles_for(BackendFamily::Cuda, GGML_Q4_1), None);
        assert_eq!(profiles_for(BackendFamily::Rocm, GGML_Q4_1), None);
    }

    #[test]
    fn metal_profiles_cover_quantized_and_float_weights() {
        assert_eq!(BackendFamily::of("MTL0"), Some(BackendFamily::Metal));
        assert_eq!(BackendFamily::of("Metal"), Some(BackendFamily::Metal));
        let metal_q4k = profiles_for(BackendFamily::Metal, GGML_Q4_K).unwrap();
        assert!(metal_q4k.contains(&Profile::Raw));
        assert!(metal_q4k.contains(&Profile::MetalTf32Rtz));
        assert!(metal_q4k.contains(&Profile::MetalF16));
        assert!(metal_q4k.contains(&Profile::MetalF16Raw));
        assert!(!metal_q4k.contains(&Profile::MetalMmaRaw));
        for q4 in [GGML_Q4_0, GGML_Q4_1] {
            assert!(
                profiles_for(BackendFamily::Metal, q4)
                    .unwrap()
                    .contains(&Profile::MetalMmaRaw)
            );
        }
        assert_eq!(
            profiles_for(BackendFamily::Metal, GGML_F16),
            Some(&[Profile::Raw, Profile::Tf32Rtz, Profile::F16][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Metal, GGML_BF16),
            Some(&[Profile::Raw, Profile::Tf32Rtz, Profile::Bf16][..])
        );
        assert_eq!(head_profiles_for(BackendFamily::Metal, GGML_Q4_0), None);
        assert_eq!(head_profiles_for(BackendFamily::Metal, GGML_Q4_1), None);
        assert_eq!(
            head_profiles_for(BackendFamily::Metal, GGML_Q4_K),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            head_profiles_for(BackendFamily::Metal, GGML_Q8_0),
            Some(&[Profile::Raw][..])
        );
    }

    /// CUDA and ROCm sum f16 products in half precision and run BLAS with a
    /// 16-bit compute type, which no profile models: an honest node failed
    /// every audit. bf16 was not qualified there either.
    #[test]
    fn cuda_and_rocm_have_no_profile_for_16_bit_float_weights() {
        for family in [BackendFamily::Cuda, BackendFamily::Rocm] {
            for weight_type in [GGML_F16, GGML_BF16] {
                assert_eq!(profiles_for(family, weight_type), None);
            }
        }
    }

    #[test]
    fn the_first_unprofiled_tensor_is_named() {
        let tensors = [
            ("blk.0.attn_q.weight", GGML_Q8_0),
            ("blk.0.attn_k.weight", GGML_F16),
            ("blk.0.attn_v.weight", GGML_Q4_1),
        ];
        assert_eq!(unprofiled(BackendFamily::Cpu, tensors[..2].to_vec()), None);
        let cpu = unprofiled(BackendFamily::Cpu, tensors.to_vec()).unwrap();
        assert!(cpu.contains("q4_1 weights (blk.0.attn_v.weight)"), "{cpu}");
        let cuda = unprofiled(BackendFamily::Cuda, tensors.to_vec()).unwrap();
        assert!(
            cuda.contains("f16 weights (blk.0.attn_k.weight) on Cuda"),
            "{cuda}"
        );
    }

    #[test]
    fn rocm_profile_table_matches_measured_coverage() {
        for backend in ["ROCm0", "ROCm1"] {
            assert_eq!(BackendFamily::of(backend), Some(BackendFamily::Rocm));
        }
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_F32),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_Q8_0),
            Some(
                &[
                    Profile::Q8DivHalf,
                    Profile::Q8MulHalf,
                    Profile::Q8MulF32,
                    Profile::Raw
                ][..]
            )
        );
        for t in [GGML_Q4_K, GGML_Q5_K] {
            let profiles = profiles_for(BackendFamily::Rocm, t).unwrap();
            assert!(profiles.contains(&Profile::Q8DivHalf));
            assert!(profiles.contains(&Profile::Q8MulHalfSums));
            assert!(profiles.contains(&Profile::Q8MulHalfSumsDp4a));
            assert!(profiles.contains(&Profile::Raw));
            assert!(unprofiled_head(BackendFamily::Rocm, "output.weight", t).is_some());
        }
        for t in [GGML_Q5_0, GGML_Q3_K, GGML_Q6_K, GGML_IQ4_NL, GGML_IQ4_XS] {
            assert_eq!(
                profiles_for(BackendFamily::Rocm, t),
                Some(&[Profile::Q8DivHalf, Profile::Q8MulF32, Profile::Raw][..])
            );
        }
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_Q4_0),
            Some(&[Profile::Q8DivHalf, Profile::Q8MulHalf, Profile::Raw][..])
        );
        for head in [GGML_F32, GGML_Q8_0, GGML_Q6_K] {
            assert_eq!(
                unprofiled_head(BackendFamily::Rocm, "output.weight", head),
                None
            );
        }
        for excluded in [GGML_F16, GGML_BF16, GGML_Q2_K, GGML_Q4_1, GGML_Q5_1] {
            assert_eq!(profiles_for(BackendFamily::Rocm, excluded), None);
            assert!(unprofiled_head(BackendFamily::Rocm, "output.weight", excluded).is_some());
        }
    }
}
