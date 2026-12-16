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

use crate::mil_common::{
    compile_package, install_artifacts, output_parent, sha256_file, validate_output_destinations,
};

use self::gguf::Pair;
use self::weights::Weights;

/// Inputs and output paths for paired DFlash Core ML conversion.
pub struct ConversionOptions {
    pub draft: PathBuf,
    pub target: PathBuf,
    pub out: PathBuf,
    pub embeddings_out: PathBuf,
    pub context: usize,
    pub rows: usize,
}

/// Convert a paired draft and target GGUF into an ANE package and compiled model.
///
/// The compiled model, embeddings and manifest are installed beside `out`.
/// Existing output paths are rejected.
pub fn convert(args: &ConversionOptions) -> Result<()> {
    if args.out.extension().is_none_or(|ext| ext != "mlpackage") {
        bail!("--out must end in .mlpackage");
    }
    if args.rows < 2 || args.context < args.rows {
        bail!("DFlash conversion requires at least two rows and context >= rows");
    }
    let compiled = args.out.with_extension("mlmodelc");
    let metadata = args.out.with_extension("json");
    validate_output_destinations(&[&args.out, &compiled, &metadata, &args.embeddings_out])?;
    let parent = output_parent(&args.out);
    let staging =
        tempfile::tempdir_in(parent).context("create ANE conversion staging directory")?;
    let package = staging.path().join("draft.mlpackage");
    let embeddings = staging.path().join("embeddings.f16");
    let pair = Pair::open(&args.draft, &args.target, args.context)?;
    if args.rows > pair.profile.block_size {
        bail!("ANE proposal rows exceed the draft's trained block size");
    }
    let mask_embedding = pair.target_embeddings(&embeddings)?;
    let weight_path = package.join("Data/com.apple.CoreML/weights/weight.bin");
    std::fs::create_dir_all(weight_path.parent().expect("weight path has parent"))?;
    let mut weights = Weights::create(&pair, &weight_path)?;
    let ingest_rows =
        (args.context > args.rows).then_some(args.context.min(graph::DEFAULT_INGEST_ROWS));
    let spec = graph::build(
        &mut weights,
        &mask_embedding,
        args.context,
        args.rows,
        ingest_rows,
        &pair.profile,
    )?;
    weights.finish()?;
    write_mlpackage_stream(&package, &spec, Some(&weight_path))?;
    let compiled_temp = compile_package(&package)?;
    #[cfg(target_os = "macos")]
    let placement = placement::inspect_function(&compiled_temp, Some("main"), "draft")?;
    #[cfg(target_os = "macos")]
    let ingest_placement = ingest_rows
        .map(|_| placement::inspect_function(&compiled_temp, Some("ingest"), "draft ingest"))
        .transpose()?;
    #[cfg(not(target_os = "macos"))]
    let placement = crate::mil_common::PlacementReport {
        neural_operations: 0,
        neural_operations_on_ane: 0,
    };
    #[cfg(not(target_os = "macos"))]
    let ingest_placement: Option<placement::Placement> = None;
    let manifest = json!({
        "format_version": 3,
        "draft_sha256": sha256_file(&args.draft)?,
        "target_fingerprint": crate::gguf_structural_fingerprint(&args.target)?,
        "embeddings_sha256": sha256_file(&embeddings)?,
        "context": args.context,
        "rows": args.rows,
        "ingest_rows": ingest_rows,
        "ingest_function": ingest_rows.map(|_| "ingest"),
        "body_only": false,
        "int8": true,
        "token_output": true,
        "taps": pair.profile.target_layers,
        "profile": pair.profile,
        "compiled_model": compiled.file_name().context("compiled model has no name")?.to_string_lossy(),
    });
    #[cfg(target_os = "macos")]
    let manifest = {
        let mut manifest = manifest;
        let fields = manifest.as_object_mut().expect("manifest is an object");
        fields.insert(
            "neural_operations".into(),
            json!(placement.neural_operations),
        );
        fields.insert(
            "neural_operations_on_ane".into(),
            json!(placement.neural_operations_on_ane),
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
        manifest
    };
    let staged_metadata = staging.path().join("draft.json");
    std::fs::write(&staged_metadata, serde_json::to_vec_pretty(&manifest)?)?;
    install_artifacts(&[
        (&package, &args.out),
        (&compiled_temp, &compiled),
        (&embeddings, &args.embeddings_out),
        (&staged_metadata, &metadata),
    ])?;
    Ok(())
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
