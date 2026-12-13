use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use skippy_model_ref::split_gguf_shard_info;

use crate::{ModelInfo, RuntimeConfig};

struct TensorDescriptor {
    name: String,
    ggml_type: u32,
    dimensions: Vec<u64>,
    split_no: u32,
    data_offset: u64,
    stored_length: u64,
}

/// Native planner output required to load and execute one filtered stage.
///
/// The resident tensor names define the GGUF storage closure. The activation
/// identities and bindings define the live graph frontier used by the typed
/// activation transport. They must be carried together from the same plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GgufStageRuntimePlan {
    pub resident_tensor_names: Vec<String>,
    pub execution_contract: String,
    pub activation_import_identities: Vec<String>,
    pub activation_import_bindings: Vec<String>,
    pub activation_export_identities: Vec<String>,
    pub activation_export_bindings: Vec<String>,
}

impl GgufStageRuntimePlan {
    /// Install this planner result into the runtime configuration it describes.
    pub fn apply_to(self, config: &mut RuntimeConfig) {
        config.resident_tensor_names = self.resident_tensor_names;
        config.execution_contract = self.execution_contract;
        config.activation_import_identities = self.activation_import_identities;
        config.activation_import_bindings = self.activation_import_bindings;
        config.activation_export_identities = self.activation_export_identities;
        config.activation_export_bindings = self.activation_export_bindings;
    }
}

/// Derive each stage's exact resident tensor closure with the native graph
/// planner. This is the same source-of-truth planner used by production stage
/// admission; callers receive native GGUF names suitable for
/// [`crate::RuntimeConfig::resident_tensor_names`].
pub fn plan_gguf_stage_resident_tensor_names(
    model_path: &Path,
    ranges: &[(u32, u32)],
    ctx_size: u32,
    lane_count: u32,
) -> Result<Vec<Vec<String>>> {
    Ok(
        plan_gguf_stage_runtime_plans(model_path, ranges, ctx_size, lane_count)?
            .into_iter()
            .map(|plan| plan.resident_tensor_names)
            .collect(),
    )
}

/// Derive each stage's exact filtered-load closure and activation frontier.
///
/// All guarded execution profiles must expose the same frontier identities and
/// live tensor bindings. A disagreement fails planning before any model loads.
pub fn plan_gguf_stage_runtime_plans(
    model_path: &Path,
    ranges: &[(u32, u32)],
    ctx_size: u32,
    lane_count: u32,
) -> Result<Vec<GgufStageRuntimePlan>> {
    plan_gguf_stage_runtime_plans_impl(model_path, ranges, ctx_size, lane_count, true)
}

/// Derive the exact resident tensor closure for one independently loaded slice.
///
/// This does not require the requested range to form a complete model partition.
pub fn plan_gguf_stage_resident_tensor_names_for_range(
    model_path: &Path,
    range: (u32, u32),
    ctx_size: u32,
    lane_count: u32,
) -> Result<Vec<String>> {
    Ok(
        plan_gguf_stage_runtime_plan_for_range(model_path, range, ctx_size, lane_count)?
            .resident_tensor_names,
    )
}

/// Derive one independently loaded stage's filtered-load closure and frontier.
///
/// This does not require the requested range to form a complete model partition.
pub fn plan_gguf_stage_runtime_plan_for_range(
    model_path: &Path,
    range: (u32, u32),
    ctx_size: u32,
    lane_count: u32,
) -> Result<GgufStageRuntimePlan> {
    plan_gguf_stage_runtime_plans_impl(model_path, &[range], ctx_size, lane_count, false)?
        .into_iter()
        .next()
        .context("native stage planner returned no resident tensor closure")
}

fn plan_gguf_stage_runtime_plans_impl(
    model_path: &Path,
    ranges: &[(u32, u32)],
    ctx_size: u32,
    lane_count: u32,
    validate_chain: bool,
) -> Result<Vec<GgufStageRuntimePlan>> {
    anyhow::ensure!(!ranges.is_empty(), "stage plan chain is empty");
    anyhow::ensure!(ctx_size > 0, "stage planning context size must be positive");
    anyhow::ensure!(lane_count > 0, "stage planning lane count must be positive");

    let shard_paths = gguf_shard_paths(model_path)?;
    let tensors = tensor_descriptors(&shard_paths)?;
    anyhow::ensure!(!tensors.is_empty(), "GGUF tensor inventory is empty");

    let package_id = package_id(&shard_paths, &tensors);
    let shard_paths = shard_paths
        .iter()
        .map(|path| {
            let rendered = path.to_string_lossy().into_owned();
            anyhow::ensure!(
                !rendered.contains('\0'),
                "GGUF shard path contains an interior NUL: {}",
                path.display()
            );
            Ok(rendered)
        })
        .collect::<Result<Vec<_>>>()?;
    let planner_tensors = tensors
        .iter()
        .map(|tensor| {
            anyhow::ensure!(
                !tensor.name.contains('\0'),
                "tensor name contains an interior NUL"
            );
            let dimensions = tensor
                .dimensions
                .iter()
                .map(|dimension| {
                    let dim = i64::try_from(*dimension).with_context(|| {
                        format!("tensor {:?} dimension exceeds i64", tensor.name)
                    })?;
                    anyhow::ensure!(dim > 0, "tensor {:?} has an empty dimension", tensor.name);
                    Ok(dim)
                })
                .collect::<Result<Vec<_>>>()?;
            anyhow::ensure!(
                !dimensions.is_empty(),
                "tensor {:?} has unsupported rank {}",
                tensor.name,
                tensor.dimensions.len()
            );
            Ok(skippy::StagePlannerTensor {
                tensor_id: tensor.name.clone(),
                native_name: tensor.name.clone(),
                ggml_type: i32::try_from(tensor.ggml_type)
                    .context("GGML tensor type exceeds i32")?,
                dimensions,
                split_no: tensor.split_no,
                data_offset: tensor.data_offset,
                stored_length: tensor.stored_length,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let batched_tokens = lane_count
        .checked_mul(8)
        .context("batched stage planning token count overflow")?;
    let profiles = [
        ("batched", batched_tokens, lane_count, batched_tokens),
        ("decode", lane_count, lane_count, lane_count),
        ("prefill", 8, 1, 8),
    ]
    .into_iter()
    .map(
        |(profile_id, n_tokens, n_sequences, n_outputs)| skippy::StagePlannerProfile {
            profile_id: profile_id.to_owned(),
            n_tokens,
            n_sequences,
            n_outputs,
            n_recurrent_rollback_sequences: 0,
        },
    )
    .collect::<Vec<_>>();

    let mut graph_identity = Sha256::new();
    graph_identity.update(b"skippy-correctness-graph-configuration:v1\0");
    graph_identity.update(ctx_size.to_le_bytes());
    graph_identity.update(lane_count.to_le_bytes());
    let graph_configuration_id = format!(
        "skippy-graph-configuration:v1:{}",
        hex::encode(graph_identity.finalize())
    );
    let config = skippy::StagePlannerConfig {
        package_id,
        shard_paths,
        tensors: planner_tensors,
        profiles,
        graph_configuration_id,
        backend_id: "correctness".to_owned(),
    };
    let layer_ranges = ranges
        .iter()
        .map(|&(layer_start, layer_end)| {
            Ok(skippy::StageLayerRange {
                start: i32::try_from(layer_start).context("stage layer start exceeds i32")?,
                end: i32::try_from(layer_end).context("stage layer end exceeds i32")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let realized = skippy::plan_gguf_stages(&config, &layer_ranges, validate_chain)
        .map_err(|error| anyhow::anyhow!("{error}"))
        .context("plan native GGUF stages")?;

    realized
        .into_iter()
        .enumerate()
        .map(|(index, plan)| {
            materialize_runtime_plan(plan)
                .with_context(|| format!("read stage {index} runtime plan"))
        })
        .collect()
}

pub fn gguf_shard_paths(model_path: &Path) -> Result<Vec<PathBuf>> {
    let Some(file_name) = model_path.file_name().and_then(|name| name.to_str()) else {
        anyhow::bail!("GGUF path has no UTF-8 filename: {}", model_path.display());
    };
    let Some(shard) = split_gguf_shard_info(file_name) else {
        let canonical = model_path
            .canonicalize()
            .with_context(|| format!("canonicalize GGUF path {}", model_path.display()))?;
        return Ok(vec![canonical]);
    };
    anyhow::ensure!(
        shard.part == "00001",
        "split GGUF inputs must point at the first shard, got {}",
        model_path.display()
    );
    let total = shard
        .total
        .parse::<u32>()
        .context("parse split GGUF shard count")?;
    anyhow::ensure!(total > 0, "split GGUF shard count must be positive");
    // Resolve siblings in the referenced directory: HF caches expose snapshot
    // files as per-file symlinks into blobs/, so canonicalizing the input
    // first would erase the shard name pattern.
    let directory = model_path
        .parent()
        .map(|parent| parent.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    (1..=total)
        .map(|index| {
            directory
                .join(format!("{}-{index:05}-of-{:05}.gguf", shard.prefix, total))
                .canonicalize()
                .with_context(|| format!("resolve split GGUF shard {index}/{total}"))
        })
        .collect()
}

fn tensor_descriptors(shard_paths: &[PathBuf]) -> Result<Vec<TensorDescriptor>> {
    let mut tensors = BTreeMap::new();
    for (split_no, path) in shard_paths.iter().enumerate() {
        let catalog = skippy_model::gguf_catalog::read_gguf_tensor_catalog(path)
            .with_context(|| format!("read GGUF catalog {}", path.display()))?;
        let native = ModelInfo::open(path)
            .with_context(|| format!("open native GGUF inventory {}", path.display()))?
            .tensors()
            .with_context(|| format!("read native GGUF inventory {}", path.display()))?;
        let native = native
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect::<BTreeMap<_, _>>();
        anyhow::ensure!(
            native.len() == catalog.tensors.len(),
            "native and GGUF tensor inventories differ for {}",
            path.display()
        );
        for tensor in catalog.tensors {
            let info = native
                .get(&tensor.name)
                .with_context(|| format!("native inventory is missing tensor {:?}", tensor.name))?;
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1_u64, |count, dimension| count.checked_mul(*dimension))
                .context("GGUF tensor element count overflow")?;
            anyhow::ensure!(
                info.ggml_type == tensor.ggml_type && info.element_count == elements,
                "native and GGUF metadata disagree for {:?}",
                tensor.name
            );
            anyhow::ensure!(
                info.byte_size > 0,
                "tensor {:?} has empty storage",
                tensor.name
            );
            let end = tensor
                .data_offset
                .checked_add(info.byte_size)
                .context("GGUF tensor extent overflow")?;
            anyhow::ensure!(
                end <= catalog.artifact_bytes,
                "tensor {:?} storage exceeds its shard",
                tensor.name
            );
            let descriptor = TensorDescriptor {
                name: tensor.name.clone(),
                ggml_type: tensor.ggml_type,
                dimensions: tensor.dimensions,
                split_no: u32::try_from(split_no).context("GGUF shard index exceeds u32")?,
                data_offset: tensor.data_offset,
                stored_length: info.byte_size,
            };
            anyhow::ensure!(
                tensors.insert(tensor.name.clone(), descriptor).is_none(),
                "duplicate tensor {:?} across GGUF shards",
                tensor.name
            );
        }
    }
    Ok(tensors.into_values().collect())
}

fn package_id(shard_paths: &[PathBuf], tensors: &[TensorDescriptor]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"skippy-correctness-package:v1\0");
    for (index, path) in shard_paths.iter().enumerate() {
        hash.update((index as u64).to_le_bytes());
        let file_name = path.file_name().unwrap_or_default().to_string_lossy();
        hash_len_prefixed(&mut hash, file_name.as_bytes());
    }
    for tensor in tensors {
        hash_len_prefixed(&mut hash, tensor.name.as_bytes());
        hash.update(tensor.ggml_type.to_le_bytes());
        hash.update(tensor.split_no.to_le_bytes());
        hash.update(tensor.data_offset.to_le_bytes());
        hash.update(tensor.stored_length.to_le_bytes());
        hash.update((tensor.dimensions.len() as u64).to_le_bytes());
        for dimension in &tensor.dimensions {
            hash.update(dimension.to_le_bytes());
        }
    }
    format!("sha256:{}", hex::encode(hash.finalize()))
}

fn hash_len_prefixed(hash: &mut Sha256, value: &[u8]) {
    hash.update((value.len() as u64).to_le_bytes());
    hash.update(value);
}

type ActivationFrontier = (Vec<String>, Vec<String>, Vec<String>, Vec<String>);

fn materialize_runtime_plan(plan: skippy::RealizedStagePlan) -> Result<GgufStageRuntimePlan> {
    anyhow::ensure!(
        !plan.profiles.is_empty(),
        "native stage plan has no profiles"
    );
    anyhow::ensure!(
        !plan.resident_tensor_names.is_empty(),
        "native stage plan has no resident tensors"
    );
    anyhow::ensure!(
        plan.resident_tensor_names
            .windows(2)
            .all(|window| window[0] < window[1]),
        "native resident tensor names are not strictly sorted and unique"
    );
    anyhow::ensure!(
        !plan.execution_contract.is_empty(),
        "native stage-plan string is empty"
    );

    let mut frontier: Option<ActivationFrontier> = None;
    for (profile_index, profile) in plan.profiles.into_iter().enumerate() {
        let current = validate_profile_frontier(profile)
            .with_context(|| format!("validate native stage profile {profile_index}"))?;
        if let Some(expected) = &frontier {
            anyhow::ensure!(
                expected == &current,
                "native stage execution profile {profile_index} disagrees on activation frontier identities and bindings: expected {expected:?}, got {current:?}"
            );
        } else {
            frontier = Some(current);
        }
    }
    let (
        activation_import_identities,
        activation_import_bindings,
        activation_export_identities,
        activation_export_bindings,
    ) = frontier.expect("validated nonempty native stage profile set");

    Ok(GgufStageRuntimePlan {
        resident_tensor_names: plan.resident_tensor_names,
        execution_contract: plan.execution_contract,
        activation_import_identities,
        activation_import_bindings,
        activation_export_identities,
        activation_export_bindings,
    })
}

fn validate_profile_frontier(profile: skippy::StageProfileFrontier) -> Result<ActivationFrontier> {
    let (imports, import_bindings) = validate_frontier_values(profile.activation_imports)?;
    let (exports, export_bindings) = validate_frontier_values(profile.activation_exports)?;
    Ok((imports, import_bindings, exports, export_bindings))
}

fn validate_frontier_values(
    values: Vec<skippy::StageValueBinding>,
) -> Result<(Vec<String>, Vec<String>)> {
    let mut identities = Vec::with_capacity(values.len());
    let mut bindings = Vec::with_capacity(values.len());
    for value in values {
        identities.push(value.identity);
        bindings.push(value.binding);
    }
    anyhow::ensure!(
        identities.iter().all(|identity| !identity.is_empty())
            && bindings.iter().all(|binding| !binding.is_empty()),
        "native activation frontier contains an empty identity or binding"
    );
    let mut unique_identities = identities.clone();
    unique_identities.sort();
    unique_identities.dedup();
    let mut unique_bindings = bindings.clone();
    unique_bindings.sort();
    unique_bindings.dedup();
    anyhow::ensure!(
        unique_identities.len() == identities.len() && unique_bindings.len() == bindings.len(),
        "native activation frontier contains duplicate identities or bindings"
    );
    Ok((identities, bindings))
}
