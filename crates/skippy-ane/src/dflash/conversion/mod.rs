//! Offline Rust conversion of a paired DFlash GGUF to Core ML.

mod gguf;
mod graph;
#[cfg(test)]
mod graph_tests;
mod normalization;
#[cfg(target_os = "macos")]
mod placement;
mod weights;

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use mil_spec::write_mlpackage_stream;
use serde_json::json;

use crate::dflash::{BucketRows, ContextSize};
use crate::mil_common::{
    compile_package, install_artifacts, output_parent, sha256_file, validate_output_destinations,
};
use crate::{DFlashHeadMode, WeightQuant};

use self::gguf::Pair;
use self::weights::Weights;

/// Inputs and output paths for paired DFlash Core ML conversion.
pub struct ConversionOptions {
    pub draft: PathBuf,
    pub target: PathBuf,
    pub out: PathBuf,
    pub embeddings_out: Option<PathBuf>,
    pub context: usize,
    pub rows: usize,
    pub extra_propose_rows: Vec<usize>,
    pub batch_lanes: Vec<usize>,
    pub head_mode: DFlashHeadMode,
    pub body_quant: WeightQuant,
    pub keep_package: bool,
}

/// Convert a paired draft and target GGUF into an ANE compiled model.
///
/// The manifest (and optional `.mlpackage` / embeddings dump) are installed beside `out`.
/// Existing output paths are rejected.
pub fn convert(args: &ConversionOptions) -> Result<()> {
    let valid_ext = args
        .out
        .extension()
        .is_some_and(|ext| ext == "mlpackage" || ext == "mlmodelc");
    if !valid_ext {
        bail!("--out must end in .mlmodelc or .mlpackage");
    }
    let context = ContextSize::new(args.context)?;
    let rows = BucketRows::new(args.rows)?;
    if context.get() < rows.get() {
        bail!("DFlash conversion requires context >= rows");
    }
    for &extra in &args.extra_propose_rows {
        let extra_rows = BucketRows::new(extra)?;
        if extra_rows <= rows || extra_rows.get() > context.get() {
            bail!(
                "extra propose rows ({extra}) must satisfy {} < rows <= {}",
                rows.get(),
                context.get()
            );
        }
    }
    for &lanes in &args.batch_lanes {
        if lanes < 2 {
            bail!("batch_lanes entries ({lanes}) must be at least 2 (B=1 is always exported)");
        }
    }
    let compiled = args.out.with_extension("mlmodelc");
    let metadata = args.out.with_extension("json");
    let package_out = args.out.with_extension("mlpackage");
    let mut destinations: Vec<&std::path::Path> = vec![compiled.as_path(), metadata.as_path()];
    if args.keep_package {
        destinations.push(package_out.as_path());
    }
    if let Some(embeddings_out) = &args.embeddings_out {
        destinations.push(embeddings_out.as_path());
    }
    validate_output_destinations(&destinations)?;
    let parent = output_parent(&args.out);
    let staging =
        tempfile::tempdir_in(parent).context("create ANE conversion staging directory")?;
    let package = staging.path().join("draft.mlpackage");
    let staged_embeddings = staging.path().join("embeddings.f16");
    let pair = Pair::open(&args.draft, &args.target, args.context)?;
    if args.rows > pair.profile.block_size {
        bail!("ANE proposal rows exceed the draft's trained block size");
    }
    for &extra in &args.extra_propose_rows {
        if extra > pair.profile.block_size {
            bail!("ANE extra proposal rows ({extra}) exceed the draft's trained block size");
        }
    }
    let (mask_embedding, embeddings_sha256) = if args.embeddings_out.is_some() {
        let mask = pair.target_embeddings(&staged_embeddings)?;
        (mask, Some(sha256_file(&staged_embeddings)?))
    } else {
        (pair.mask_embedding_row()?, None)
    };
    let weight_path = package.join("Data/com.apple.CoreML/weights/weight.bin");
    std::fs::create_dir_all(weight_path.parent().expect("weight path has parent"))?;
    let mut weights = Weights::create(&pair, &weight_path)?;
    let ingest_rows =
        (args.context > args.rows).then_some(args.context.min(graph::DEFAULT_INGEST_ROWS));
    let (spec, buckets) = graph::build(
        &mut weights,
        &mask_embedding,
        args.context,
        args.rows,
        &args.extra_propose_rows,
        &args.batch_lanes,
        ingest_rows,
        args.head_mode,
        args.body_quant,
        &pair.profile,
    )?;
    weights.finish()?;
    write_mlpackage_stream(&package, &spec, Some(&weight_path))?;
    let compiled_temp = compile_package(&package)?;
    #[cfg(target_os = "macos")]
    let bucket_placements: Vec<_> = buckets
        .iter()
        .map(|bucket| {
            let placement = placement::inspect_function(
                &compiled_temp,
                Some(bucket.function_name.as_str()),
                &format!("draft {}", bucket.function_name),
            )?;
            Ok((bucket, placement))
        })
        .collect::<Result<_>>()?;
    #[cfg(not(target_os = "macos"))]
    let bucket_placements: Vec<_> = buckets
        .iter()
        .map(|bucket| (bucket, crate::mil_common::PlacementReport::default()))
        .collect();
    #[cfg(target_os = "macos")]
    let ingest_placement = ingest_rows
        .map(|_| placement::inspect_function(&compiled_temp, Some("ingest"), "draft ingest"))
        .transpose()?;
    #[cfg(not(target_os = "macos"))]
    let ingest_placement: Option<crate::mil_common::PlacementReport> = None;
    let main_placement = bucket_placements
        .first()
        .map(|(_, report)| report.clone())
        .unwrap_or_default();
    let manifest = build_manifest(
        args,
        &pair.profile,
        compiled
            .file_name()
            .context("compiled model has no name")?
            .to_string_lossy()
            .as_ref(),
        embeddings_sha256.as_deref(),
        ingest_rows,
        &bucket_placements,
        &main_placement,
        ingest_placement.as_ref(),
    )?;
    let staged_metadata = staging.path().join("draft.json");
    std::fs::write(&staged_metadata, serde_json::to_vec_pretty(&manifest)?)?;
    let mut installs: Vec<(&std::path::Path, &std::path::Path)> =
        vec![(&compiled_temp, &compiled), (&staged_metadata, &metadata)];
    if args.keep_package {
        installs.push((&package, &package_out));
    }
    if let Some(embeddings_out) = &args.embeddings_out {
        installs.push((&staged_embeddings, embeddings_out));
    }
    install_artifacts(&installs)?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "manifest builder serialises conversion options, profile, and placement reports"
)]
fn build_manifest(
    args: &ConversionOptions,
    profile: &crate::dflash::profile::DFlashProfile,
    compiled_model: &str,
    embeddings_sha256: Option<&str>,
    ingest_rows: Option<usize>,
    bucket_placements: &[(
        &graph::ProposeBucketSpec,
        crate::mil_common::PlacementReport,
    )],
    main_placement: &crate::mil_common::PlacementReport,
    ingest_placement: Option<&crate::mil_common::PlacementReport>,
) -> Result<serde_json::Value> {
    build_manifest_with_hashes(
        sha256_file(&args.draft)?,
        crate::gguf_structural_fingerprint(&args.target)?,
        args,
        profile,
        compiled_model,
        embeddings_sha256,
        ingest_rows,
        bucket_placements,
        main_placement,
        ingest_placement,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "testable manifest assembly separated from file hashing"
)]
fn build_manifest_with_hashes(
    draft_sha256: String,
    target_fingerprint: String,
    args: &ConversionOptions,
    profile: &crate::dflash::profile::DFlashProfile,
    compiled_model: &str,
    embeddings_sha256: Option<&str>,
    ingest_rows: Option<usize>,
    bucket_placements: &[(
        &graph::ProposeBucketSpec,
        crate::mil_common::PlacementReport,
    )],
    main_placement: &crate::mil_common::PlacementReport,
    ingest_placement: Option<&crate::mil_common::PlacementReport>,
) -> Result<serde_json::Value> {
    let bucket_manifest: Vec<_> = bucket_placements
        .iter()
        .filter(|(bucket, _)| bucket.batch_lanes == 1)
        .map(|(bucket, report)| {
            json!({
                "function": bucket.function_name,
                "rows": bucket.rows,
                "neural_operations": report.neural_operations,
                "neural_operations_on_ane": report.neural_operations_on_ane,
            })
        })
        .collect();
    let batched_bucket_manifest: Vec<_> = bucket_placements
        .iter()
        .filter(|(bucket, _)| bucket.batch_lanes > 1)
        .map(|(bucket, report)| {
            json!({
                "function": bucket.function_name,
                "batch_lanes": bucket.batch_lanes,
                "rows": bucket.rows,
                "neural_operations": report.neural_operations,
                "neural_operations_on_ane": report.neural_operations_on_ane,
            })
        })
        .collect();
    let body_only = matches!(args.head_mode, DFlashHeadMode::BodyOnly);
    let head_quant = match args.head_mode {
        DFlashHeadMode::Baked(quant) => json!(quant),
        DFlashHeadMode::BodyOnly => serde_json::Value::Null,
    };
    let int8_all = args.head_mode == DFlashHeadMode::Baked(WeightQuant::Int8PerChannel)
        && args.body_quant == WeightQuant::Int8PerChannel;
    let mut manifest = json!({
        "format_version": 5,
        "features_layout": "tap_packed_width",
        "draft_sha256": draft_sha256,
        "target_fingerprint": target_fingerprint,
        "embeddings_source": if embeddings_sha256.is_some() { "f16" } else { "gguf" },
        "context": args.context,
        "rows": args.rows,
        "propose_buckets": bucket_manifest,
        "ingest_rows": ingest_rows,
        "ingest_function": ingest_rows.map(|_| "ingest"),
        "head_quant": head_quant,
        "body_quant": args.body_quant,
        "body_only": body_only,
        "int8": int8_all,
        "token_output": !body_only,
        "taps": profile.target_layers,
        "profile": profile,
        "compiled_model": compiled_model,
    });
    let fields = manifest.as_object_mut().expect("manifest is an object");
    if !batched_bucket_manifest.is_empty() {
        fields.insert("batched_buckets".into(), json!(batched_bucket_manifest));
    }
    if let Some(sha) = embeddings_sha256 {
        fields.insert("embeddings_sha256".into(), json!(sha));
    }
    #[cfg(target_os = "macos")]
    {
        fields.insert(
            "neural_operations".into(),
            json!(main_placement.neural_operations),
        );
        fields.insert(
            "neural_operations_on_ane".into(),
            json!(main_placement.neural_operations_on_ane),
        );
        if let Some(ingest) = ingest_placement {
            fields.insert(
                "ingest_neural_operations".into(),
                json!(ingest.neural_operations),
            );
            fields.insert(
                "ingest_neural_operations_on_ane".into(),
                json!(ingest.neural_operations_on_ane),
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (main_placement, ingest_placement);
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::{install_artifacts, validate_output_destinations};

    #[test]
    fn output_aliases_are_rejected_before_conversion() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("alias")).unwrap();
        let package = temp.path().join("draft.mlpackage");
        let metadata = temp.path().join("draft.json");
        let alias = temp.path().join("alias/../draft.json");
        let error = validate_output_destinations(&[&package, &metadata, &alias]).unwrap_err();
        assert!(error.to_string().contains("same path"));
    }

    #[test]
    fn missing_output_parent_is_rejected_before_conversion() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("missing/embeddings.f16");
        let error = validate_output_destinations(&[&output]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("output directory does not exist")
        );
    }

    #[test]
    fn failed_later_install_removes_only_outputs_this_attempt_installed() {
        let temp = tempfile::tempdir().unwrap();
        let package = temp.path().join("staged.mlpackage");
        std::fs::create_dir(&package).unwrap();
        let installed = temp.path().join("draft.mlpackage");
        let compiled = temp.path().join("staged.mlmodelc");
        std::fs::create_dir(&compiled).unwrap();
        let installed_compiled = temp.path().join("draft.mlmodelc");
        let existing = temp.path().join("embeddings.f16");
        std::fs::write(&existing, b"existing").unwrap();
        let error = install_artifacts(&[
            (&package, &installed),
            (&compiled, &installed_compiled),
            (&temp.path().join("missing"), &existing),
        ])
        .unwrap_err();
        assert!(error.to_string().contains("output already exists"));
        assert!(!installed.exists());
        assert!(!installed_compiled.exists());
        assert_eq!(std::fs::read(existing).unwrap(), b"existing");
    }
}
