//! Scheduled FFN prefill runtime with Core ML ANE and portable CPU fallback.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneCostUnits, AneModelKey, AnePriority, AneRequest, AneScheduler, AneWorkload,
};

use crate::DispatchBackend;

use super::profile::{FfnLayerWeights, FfnPrefillProfile};

#[derive(Deserialize)]
struct FfnPackageManifest {
    format_version: u32,
    workload: String,
    weights_sha256: String,
    profile: FfnPrefillProfile,
}

/// Schedules and executes dense SwiGLU FFN tiles on ANE or CPU fallback.
pub struct AneFfnPrefill {
    profile: FfnPrefillProfile,
    weights: Arc<FfnLayerWeights>,
    scheduler: Arc<AneScheduler>,
    model_key: AneModelKey,
    cost_units: AneCostUnits,
    allow_cpu_fallback: bool,
    resident_warm: bool,
    #[cfg(target_os = "macos")]
    coreml: Option<macos::CoreMlFfn>,
    #[cfg(feature = "conversion")]
    _package_dir: Option<tempfile::TempDir>,
}

impl AneFfnPrefill {
    /// Load a compiled `.mlmodelc` FFN package and its sibling manifest/weights.
    pub fn open(compiled_model: &Path, scheduler: Arc<AneScheduler>) -> Result<Self> {
        let manifest_path = compiled_model.with_extension("json");
        let weights_path = compiled_model.with_extension("weights.f32");
        let manifest: FfnPackageManifest = serde_json::from_slice(
            &std::fs::read(&manifest_path)
                .with_context(|| format!("read FFN manifest {}", manifest_path.display()))?,
        )
        .with_context(|| format!("parse FFN manifest {}", manifest_path.display()))?;
        if manifest.format_version != 1 || manifest.workload != "ffn_prefill" {
            bail!("FFN prefill package metadata is incompatible with this runtime");
        }
        if crate::sha256_file(&weights_path)? != manifest.weights_sha256 {
            bail!("FFN prefill weights checksum mismatch");
        }
        let weights = FfnLayerWeights::read_f32_file(&weights_path, &manifest.profile)?;
        Self::open_with_weights(
            compiled_model,
            manifest.profile,
            Arc::new(weights),
            scheduler,
        )
    }

    /// Open a compiled `.mlmodelc` using already-loaded weights.
    pub fn open_with_weights(
        compiled_model: &Path,
        profile: FfnPrefillProfile,
        weights: Arc<FfnLayerWeights>,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let key_name = format!(
            "ffn-prefill-l{}-h{}-m{}-t{}",
            profile.layer_index,
            profile.hidden_size,
            profile.intermediate_size,
            profile.tile_tokens
        );
        let cost_units = ffn_tile_cost_units(&profile);
        #[cfg(target_os = "macos")]
        let coreml = Some(macos::CoreMlFfn::open(compiled_model, &profile)?);
        #[cfg(not(target_os = "macos"))]
        let _ = compiled_model;
        Ok(Self {
            profile,
            weights,
            scheduler,
            model_key: AneModelKey::from_name(&key_name),
            cost_units,
            allow_cpu_fallback: true,
            resident_warm: false,
            #[cfg(target_os = "macos")]
            coreml,
            #[cfg(feature = "conversion")]
            _package_dir: None,
        })
    }

    /// Convert weights into an isolated temporary `.mlmodelc` and attach it.
    #[cfg(feature = "conversion")]
    pub fn from_weights(
        profile: FfnPrefillProfile,
        weights: FfnLayerWeights,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let dir = tempfile::tempdir().context("create temporary FFN package directory")?;
        let mlpackage = dir.path().join("ffn_prefill.mlpackage");
        let artifacts = super::conversion::convert_ffn(&super::conversion::FfnConversionOptions {
            profile,
            weights,
            out: mlpackage,
            gguf_sha256: None,
        })?;
        let mut instance = Self::open(&artifacts.mlmodelc, scheduler)?;
        instance._package_dir = Some(dir);
        Ok(instance)
    }

    /// Construct a CPU-reference instance (useful on non-macOS hosts or tests).
    pub fn cpu_only(
        profile: FfnPrefillProfile,
        weights: Arc<FfnLayerWeights>,
        scheduler: Arc<AneScheduler>,
    ) -> Self {
        let key_name = format!(
            "ffn-prefill-cpu-l{}-h{}-m{}-t{}",
            profile.layer_index,
            profile.hidden_size,
            profile.intermediate_size,
            profile.tile_tokens
        );
        Self {
            cost_units: ffn_tile_cost_units(&profile),
            profile,
            weights,
            scheduler,
            model_key: AneModelKey::from_name(&key_name),
            allow_cpu_fallback: true,
            resident_warm: true,
            #[cfg(target_os = "macos")]
            coreml: None,
            #[cfg(feature = "conversion")]
            _package_dir: None,
        }
    }

    pub fn with_cpu_fallback(mut self, allow: bool) -> Self {
        self.allow_cpu_fallback = allow;
        self
    }

    pub fn profile(&self) -> &FfnPrefillProfile {
        &self.profile
    }

    pub fn cost_units(&self) -> AneCostUnits {
        self.cost_units
    }

    /// Execute one `[1, hidden_size, 1, tile_tokens]` channel-first prompt tile.
    pub fn forward_tile(&mut self, input: &[f32], output: &mut [f32]) -> Result<DispatchBackend> {
        let expected = self.profile.tile_elements();
        if input.len() != expected || output.len() != expected {
            bail!(
                "FFN prefill tile expects {expected} elements, got input={} output={}",
                input.len(),
                output.len()
            );
        }

        #[cfg(target_os = "macos")]
        if let Some(coreml) = &self.coreml {
            let resident_warm = &mut self.resident_warm;
            let profile = &self.profile;
            let weights = &self.weights;
            return dispatch_with_scheduler(
                &self.scheduler,
                self.model_key,
                self.cost_units,
                self.allow_cpu_fallback,
                *resident_warm,
                output,
                |out| {
                    coreml.run_tile(input, out)?;
                    *resident_warm = true;
                    Ok(())
                },
                |out| cpu_ffn_tile(profile, weights, input, out),
            );
        }

        cpu_ffn_tile(&self.profile, &self.weights, input, output)?;
        Ok(DispatchBackend::CpuFallback)
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_with_scheduler(
    scheduler: &AneScheduler,
    model_key: AneModelKey,
    cost_units: AneCostUnits,
    allow_cpu_fallback: bool,
    resident_warm: bool,
    output: &mut [f32],
    run_ane: impl FnOnce(&mut [f32]) -> Result<()>,
    run_cpu: impl FnOnce(&mut [f32]) -> Result<()>,
) -> Result<DispatchBackend> {
    let request = AneRequest::new(model_key, AneWorkload::CoreMlGraph)
        .with_priority(AnePriority::Interactive)
        .with_units(cost_units)
        .with_exclusive_model(true)
        .with_cpu_fallback(allow_cpu_fallback)
        .with_resident_warm(resident_warm);
    match scheduler.schedule_blocking(request, None)? {
        AneAssignment::Ane(grant) => {
            let outcome = run_ane(output);
            drop(grant);
            outcome?;
            Ok(DispatchBackend::Ane)
        }
        AneAssignment::CpuFallback => {
            run_cpu(output)?;
            Ok(DispatchBackend::CpuFallback)
        }
    }
}

/// Work estimate scaled to SwiGLU MAC count (`3 * T * H * M`).
pub fn ffn_tile_cost_units(profile: &FfnPrefillProfile) -> AneCostUnits {
    let macs = 3.0
        * (profile.tile_tokens as f64)
        * (profile.hidden_size as f64)
        * (profile.intermediate_size as f64);
    let units = (macs / 1.0e9).clamp(0.1, 1000.0);
    AneCostUnits::new(units).unwrap_or(AneCostUnits::ONE)
}

/// Portable FP32 reference SwiGLU FFN block over `[hidden_size, tile_tokens]` data.
pub fn cpu_ffn_tile(
    profile: &FfnPrefillProfile,
    weights: &FfnLayerWeights,
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    let h = profile.hidden_size;
    let m = profile.intermediate_size;
    let t = profile.tile_tokens;
    let expected = h * t;
    if input.len() != expected || output.len() != expected {
        bail!("CPU FFN reference tile length mismatch");
    }

    let mut norm = vec![0.0f32; h];
    let mut hidden_act = vec![0.0f32; m];
    for token in 0..t {
        let mut sum_sq = 0.0f32;
        for c in 0..h {
            let v = input[c * t + token];
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / (h as f32) + profile.rms_epsilon).sqrt();
        for c in 0..h {
            norm[c] = input[c * t + token] * inv_rms * weights.ffn_norm[c];
        }
        for ((slot, gate_row), up_row) in hidden_act
            .iter_mut()
            .zip(weights.gate_proj.chunks_exact(h))
            .zip(weights.up_proj.chunks_exact(h))
        {
            let (mut gate, mut up) = (0.0f32, 0.0f32);
            for ((&x, &gw), &uw) in norm.iter().zip(gate_row).zip(up_row) {
                gate += gw * x;
                up += uw * x;
            }
            let silu = gate / (1.0 + (-gate).exp());
            *slot = silu * up;
        }
        for (c, down_row) in weights.down_proj.chunks_exact(m).enumerate() {
            let down: f32 = down_row
                .iter()
                .zip(&hidden_act)
                .map(|(&w, &act)| w * act)
                .sum();
            output[c * t + token] = input[c * t + token] + down;
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
mod macos {
    use std::path::Path;

    use anyhow::{Result, anyhow};
    use objc2::rc::{Retained, autoreleasepool};
    use objc2_core_ml::{MLDictionaryFeatureProvider, MLModel, MLPredictionOptions};

    use crate::coreml_common::{
        ReusableArray, build_input_provider, build_output_options, load_ane_model, provider_ref,
        read_fp16_output_as_f32, validate_input_shapes,
    };

    use super::super::profile::FfnPrefillProfile;

    pub(super) struct CoreMlFfn {
        model: Retained<MLModel>,
        input_x: ReusableArray,
        _output_y: ReusableArray,
        provider: Retained<MLDictionaryFeatureProvider>,
        options: Retained<MLPredictionOptions>,
        out_shape: [usize; 4],
    }

    impl CoreMlFfn {
        pub(super) fn open(path: &Path, profile: &FfnPrefillProfile) -> Result<Self> {
            autoreleasepool(|_| {
                let model = load_ane_model(path, "ANE FFN prefill")?;
                let out_shape = [1, profile.hidden_size, 1, profile.tile_tokens];
                validate_input_shapes(&model, &[("x", &out_shape)], "ANE FFN prefill")?;
                let input_x = ReusableArray::new_fp16(&out_shape, "FFN prefill x")?;
                let output_y = ReusableArray::new_fp16(&out_shape, "FFN prefill y")?;
                let provider =
                    build_input_provider(&[("x", input_x.feature_value())], "ANE FFN prefill")?;
                let options = build_output_options(&[("y", output_y.array())]);
                Ok(Self {
                    model,
                    input_x,
                    _output_y: output_y,
                    provider,
                    options,
                    out_shape,
                })
            })
        }

        pub(super) fn run_tile(&self, input: &[f32], output: &mut [f32]) -> Result<()> {
            autoreleasepool(|_| {
                self.input_x.write_f32_as_fp16(input)?;
                let prediction = unsafe {
                    self.model.predictionFromFeatures_options_error(
                        provider_ref(&self.provider),
                        &self.options,
                    )
                }
                .map_err(|error| anyhow!("Core ML FFN prefill prediction failed: {error:?}"))?;
                read_fp16_output_as_f32(
                    &prediction,
                    "y",
                    &self.out_shape,
                    output,
                    "ANE FFN prefill",
                )
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use skippy_ane_scheduler::ane_plan::{
        AneLimits, AneSlots, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
        LatencyBoundedParams, MaxWait,
    };
    use skippy_ane_scheduler::ane_scheduler::{AneScheduler, AneSchedulerConfig};

    use super::*;

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn test_input(profile: &FfnPrefillProfile) -> Vec<f32> {
        (0..profile.tile_elements())
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.03)
            .collect()
    }

    #[test]
    fn cpu_fallback_triggers_when_scheduler_slots_are_saturated() {
        let profile = FfnPrefillProfile::new(1024, 2048, 32, 1e-6, 0).unwrap();
        let weights = FfnLayerWeights::synthetic(&profile, 42);
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
                ..AneLimits::default()
            },
            policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
                contention_cap: ContentionCap::DEFAULT,
                max_wait: MaxWait::DEFAULT,
                fallback_wait: FallbackWait::IMMEDIATE,
            })),
            ..AneSchedulerConfig::default()
        });
        let held = scheduler
            .schedule_blocking(
                AneRequest::new(AneModelKey::from_name("busy"), AneWorkload::CoreMlGraph),
                None,
            )
            .unwrap();
        let AneAssignment::Ane(grant) = held else {
            panic!("expected initial ANE grant");
        };

        let input = test_input(&profile);
        let mut expected = vec![0.0f32; input.len()];
        cpu_ffn_tile(&profile, &weights, &input, &mut expected).unwrap();

        let mut ffn = {
            #[cfg(all(target_os = "macos", feature = "conversion"))]
            {
                AneFfnPrefill::from_weights(profile.clone(), weights, Arc::clone(&scheduler))
                    .unwrap()
            }
            #[cfg(not(all(target_os = "macos", feature = "conversion")))]
            {
                AneFfnPrefill::cpu_only(profile.clone(), Arc::new(weights), Arc::clone(&scheduler))
            }
        };

        let mut actual = vec![0.0f32; input.len()];
        let backend = ffn.forward_tile(&input, &mut actual).unwrap();
        assert_eq!(backend, DispatchBackend::CpuFallback);
        assert!(cosine_similarity(&actual, &expected) >= 0.999999);
        assert_eq!(scheduler.snapshot().active, 1);

        drop(grant);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[cfg(all(target_os = "macos", feature = "conversion"))]
    #[test]
    fn ane_ffn_prefill_places_on_ane_matches_fp32_and_releases_grants() {
        let dir = tempfile::tempdir().unwrap();
        let profile = FfnPrefillProfile::new(1024, 2048, 32, 1e-6, 0).unwrap();
        let weights = FfnLayerWeights::synthetic(&profile, 123);
        let artifacts = super::super::conversion::convert_ffn(
            &super::super::conversion::FfnConversionOptions {
                profile: profile.clone(),
                weights: weights.clone(),
                out: dir.path().join("ffn.mlpackage"),
                gguf_sha256: None,
            },
        )
        .unwrap();
        assert!(artifacts.neural_operations > 0);
        assert_eq!(
            artifacts.neural_operations,
            artifacts.neural_operations_on_ane
        );

        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
                ..AneLimits::default()
            },
            ..AneSchedulerConfig::default()
        });
        let mut ffn = AneFfnPrefill::open(&artifacts.mlmodelc, Arc::clone(&scheduler)).unwrap();
        let input = test_input(&profile);
        let mut actual = vec![0.0f32; input.len()];
        let backend = ffn.forward_tile(&input, &mut actual).unwrap();
        assert_eq!(backend, DispatchBackend::Ane);
        assert_eq!(scheduler.snapshot().active, 0);

        let mut expected = vec![0.0f32; input.len()];
        cpu_ffn_tile(&profile, &weights, &input, &mut expected).unwrap();
        let cos = cosine_similarity(&actual, &expected);
        assert!(cos >= 0.999, "cosine similarity {cos} below 0.999");

        // Trigger an input length error after construction and confirm no grant leaks.
        let mut bad_output = vec![0.0f32; 1];
        assert!(ffn.forward_tile(&input, &mut bad_output).is_err());
        assert_eq!(scheduler.snapshot().active, 0);

        // Verify error inside scheduled ANE execution releases the grant without leaking slots.
        let err = dispatch_with_scheduler(
            &scheduler,
            AneModelKey::from_name("ffn-err-test"),
            AneCostUnits::ONE,
            false,
            true,
            &mut actual,
            |_| bail!("injected Core ML dispatch failure"),
            |_| unreachable!(),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("injected Core ML dispatch failure")
        );
        assert_eq!(scheduler.snapshot().active, 0);
    }
}
