//! Apple Neural Engine conversion and hybrid ANE/CPU runtime for Laya ModernBERT.

#[cfg(target_os = "macos")]
mod coreml;
pub mod gguf;
#[cfg(feature = "conversion")]
pub mod graph;
#[cfg(target_os = "macos")]
pub mod runtime;
#[cfg(feature = "conversion")]
pub mod weights;

use serde::{Deserialize, Serialize};

pub use gguf::{
    LAYA_DEFAULT_BUCKETS, LAYA_MAX_MARKERS, LAYA_MAX_SEQUENCE_TOKENS, LAYA_QTYPE_COUNT,
    LayaCpuWeights, LayaEmbeddingTable, LayaGguf, LayaPostHeadWeights, LayaProfile, LayaReadOutput,
    LayaTokenizer, SyntheticLayaConfig, build_attention_mask_f16, cpu_reference_forward,
    write_synthetic_laya_gguf,
};
#[cfg(target_os = "macos")]
pub use runtime::{LayaMemoryStats, LayaRuntime};

/// Per-bucket Core ML placement metadata persisted in `<model>.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayaBucketMeta {
    pub function: String,
    pub seq_len: usize,
    pub neural_operations: usize,
    pub neural_operations_on_ane: usize,
}

/// Package manifest written beside `<model>.mlmodelc`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayaPackageMetadata {
    pub format_version: u32,
    pub gguf_sha256: String,
    pub quant: crate::WeightQuant,
    pub buckets: Vec<LayaBucketMeta>,
    pub profile: LayaProfile,
    pub compiled_model: String,
}

#[cfg(feature = "conversion")]
pub struct LayaConversionOptions {
    pub model: std::path::PathBuf,
    pub out: std::path::PathBuf,
    pub buckets: Vec<usize>,
    pub quant: crate::WeightQuant,
    pub keep_package: bool,
}

#[cfg(feature = "conversion")]
#[derive(Clone, Debug)]
pub struct LayaConversionResult {
    pub compiled: std::path::PathBuf,
    pub metadata: std::path::PathBuf,
    pub package: Option<std::path::PathBuf>,
    pub manifest: LayaPackageMetadata,
}

/// Converts a Laya GGUF into a multi-function `.mlmodelc` + `.json` manifest.
/// Deletes the intermediate `.mlpackage` unless `options.keep_package` is `true`.
#[cfg(feature = "conversion")]
pub fn convert(options: &LayaConversionOptions) -> anyhow::Result<LayaConversionResult> {
    use anyhow::{Context, bail};

    let valid_ext = options
        .out
        .extension()
        .is_some_and(|ext| ext == "mlpackage" || ext == "mlmodelc");
    if !valid_ext {
        bail!("--out must end in .mlmodelc or .mlpackage");
    }

    let compiled = options.out.with_extension("mlmodelc");
    let metadata = options.out.with_extension("json");
    let package_out = options.out.with_extension("mlpackage");
    let mut destinations = vec![compiled.as_path(), metadata.as_path()];
    if options.keep_package {
        destinations.push(package_out.as_path());
    }
    crate::mil_common::validate_output_destinations(&destinations)?;

    let laya_gguf = LayaGguf::open(&options.model)?;
    let requested = if options.buckets.is_empty() {
        LAYA_DEFAULT_BUCKETS.as_slice()
    } else {
        options.buckets.as_slice()
    };
    let buckets = laya_gguf.profile.resolve_buckets(requested)?;

    let parent = crate::mil_common::output_parent(&options.out);
    let staging =
        tempfile::tempdir_in(parent).context("create ANE Laya conversion staging directory")?;
    let package = staging.path().join("laya.mlpackage");
    let weight_path = package.join("Data/com.apple.CoreML/weights/weight.bin");
    std::fs::create_dir_all(weight_path.parent().expect("weight path has parent"))?;

    let blob_weights =
        weights::LayaBlobWeights::write_from_gguf(&laya_gguf, &weight_path, options.quant)?;
    let (spec, bucket_specs) = graph::build(&blob_weights, &laya_gguf.profile, &buckets)?;
    mil_spec::write_mlpackage_stream(&package, &spec, Some(&weight_path))?;

    let compiled_temp = crate::mil_common::compile_package(&package)?;
    let multi_fn = bucket_specs.len() > 1;
    let mut bucket_meta = Vec::with_capacity(bucket_specs.len());
    for bucket in &bucket_specs {
        let fn_opt = multi_fn.then_some(bucket.function_name.as_str());
        #[cfg(target_os = "macos")]
        let report = crate::mil_common::inspect_function_ane_placement(
            &compiled_temp,
            fn_opt,
            &format!("laya {}", bucket.function_name),
        )?;
        #[cfg(not(target_os = "macos"))]
        let report = {
            let _ = fn_opt;
            crate::mil_common::PlacementReport {
                neural_operations: 0,
                neural_operations_on_ane: 0,
            }
        };
        bucket_meta.push(LayaBucketMeta {
            function: bucket.function_name.clone(),
            seq_len: bucket.seq_len,
            neural_operations: report.neural_operations,
            neural_operations_on_ane: report.neural_operations_on_ane,
        });
    }

    let manifest = LayaPackageMetadata {
        format_version: 1,
        gguf_sha256: crate::sha256_file(&options.model)?,
        quant: options.quant,
        buckets: bucket_meta,
        profile: laya_gguf.profile,
        compiled_model: compiled
            .file_name()
            .context("compiled model has no file name")?
            .to_string_lossy()
            .into_owned(),
    };

    let staged_metadata = staging.path().join("laya.json");
    std::fs::write(&staged_metadata, serde_json::to_vec_pretty(&manifest)?)?;

    let mut installs: Vec<(&std::path::Path, &std::path::Path)> =
        vec![(&compiled_temp, &compiled), (&staged_metadata, &metadata)];
    if options.keep_package {
        installs.push((&package, &package_out));
    }
    crate::mil_common::install_artifacts(&installs)?;

    Ok(LayaConversionResult {
        compiled,
        metadata,
        package: options.keep_package.then_some(package_out),
        manifest,
    })
}
