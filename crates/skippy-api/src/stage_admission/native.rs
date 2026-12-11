//! Native stage-planner inputs and realized-descriptor validation over `skippy_runtime`.
use super::{
    RealizedStagePlan, RealizedStageProfile, RealizedStageStateEffect, StagePlannerProfile,
};
use anyhow::Context as _;
use skippy_package_format::{PackageManifest, Sidecar};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path, PathBuf},
};

const STAGE_PLAN_MAX_DIMS: usize = 4;

#[derive(Clone, Copy)]
pub(super) enum NativePlannerSource<'a> {
    Package(&'a Path),
    ExplicitShards(&'a [PathBuf]),
}

pub(super) fn realize_native_stage_chain_from_manifest(
    manifest: &PackageManifest,
    source: NativePlannerSource<'_>,
    ranges: &[(u32, u32)],
    profiles: &[StagePlannerProfile],
    graph_configuration_id: &str,
    backend_id: &str,
    sidecars_by_stage: &[Vec<Sidecar>],
) -> anyhow::Result<(PackageManifest, Vec<RealizedStagePlan>)> {
    crate::native_runtime::ensure_native_runtime_available()?;
    anyhow::ensure!(!ranges.is_empty(), "stage plan chain is empty");
    anyhow::ensure!(
        ranges.len() == sidecars_by_stage.len(),
        "stage ranges and sidecar selections differ in length"
    );
    manifest
        .validate()
        .map_err(|error| anyhow::anyhow!(error.to_string()))
        .context("validate stage-planning manifest")?;
    let computed_package_id = manifest
        .computed_package_id()
        .context("compute stage-planning identity")?;
    anyhow::ensure!(
        manifest.package_id == computed_package_id,
        "stage-planning package_id does not match its content"
    );

    let (package_dir, explicit_shard_paths) = match source {
        NativePlannerSource::Package(path) => (Some(path), None),
        NativePlannerSource::ExplicitShards(paths) => (None, Some(paths)),
    };
    let config = build_planner_config(
        package_dir,
        explicit_shard_paths,
        manifest,
        profiles,
        graph_configuration_id,
        backend_id,
    )?;
    let layer_ranges = ranges
        .iter()
        .map(|&(layer_start, layer_end)| {
            Ok(skippy_runtime::StageLayerRange {
                start: i32::try_from(layer_start).context("stage layer start exceeds i32")?,
                end: i32::try_from(layer_end).context("stage layer end exceeds i32")?,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let realized = skippy_runtime::plan_gguf_stages(&config, &layer_ranges, true)
        .map_err(|error| anyhow::anyhow!("{error}"))
        .context("plan and validate native stage-plan chain")?;
    anyhow::ensure!(
        realized.len() == ranges.len(),
        "native stage planner returned {} plans for {} ranges",
        realized.len(),
        ranges.len()
    );
    let converted = realized
        .into_iter()
        .zip(ranges.iter().copied().zip(sidecars_by_stage))
        .map(|(plan, (expected_range, sidecars))| {
            convert_realized_plan(plan, expected_range, sidecars.clone())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok((manifest.clone(), converted))
}

fn require_non_empty(value: &str, label: &str) -> anyhow::Result<String> {
    anyhow::ensure!(!value.is_empty(), "{label} is empty");
    Ok(value.to_owned())
}

fn path_string(path: &Path, label: &str) -> anyhow::Result<String> {
    let value = path
        .to_str()
        .with_context(|| format!("{label} is not valid UTF-8: {}", path.display()))?;
    require_non_empty(value, label)
}

fn planner_profiles(
    profiles: &[StagePlannerProfile],
) -> anyhow::Result<Vec<skippy_runtime::StagePlannerProfile>> {
    let mut previous_profile = None;
    let native_profiles = profiles
        .iter()
        .map(|profile| {
            if previous_profile
                .is_some_and(|previous: &str| previous >= profile.profile_id.as_str())
            {
                anyhow::bail!("stage planner profile IDs are not strictly sorted");
            }
            previous_profile = Some(profile.profile_id.as_str());
            Ok(skippy_runtime::StagePlannerProfile {
                profile_id: require_non_empty(&profile.profile_id, "profile ID")?,
                n_tokens: profile.n_tokens,
                n_sequences: profile.n_sequences,
                n_outputs: profile.n_outputs,
                n_recurrent_rollback_sequences: profile.n_recurrent_rollback_sequences,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(
        !native_profiles.is_empty(),
        "stage planner profile set is empty"
    );
    Ok(native_profiles)
}

fn build_planner_config(
    package_dir: Option<&Path>,
    explicit_shard_paths: Option<&[PathBuf]>,
    manifest: &PackageManifest,
    profiles: &[StagePlannerProfile],
    graph_configuration_id: &str,
    backend_id: &str,
) -> anyhow::Result<skippy_runtime::StagePlannerConfig> {
    let artifact_by_id = manifest
        .artifact_catalog
        .entries
        .iter()
        .map(|artifact| (artifact.id.as_str(), artifact))
        .collect::<BTreeMap<_, _>>();
    let mut shard_index_by_artifact = BTreeMap::new();
    let mut carrier_tensors = None;
    let shard_paths = match (package_dir, explicit_shard_paths) {
        (Some(package_dir), None) => {
            let artifact = artifact_by_id
                .get(manifest.source_model.metadata_artifact_id.as_str())
                .with_context(|| {
                    format!(
                        "package-v2 metadata artifact {:?} is absent",
                        manifest.source_model.metadata_artifact_id
                    )
                })?;
            let path = contained_package_path(package_dir, &artifact.path)?;
            anyhow::ensure!(
                path.is_file(),
                "stage-planning metadata carrier is missing: {}",
                path.display()
            );
            let catalog = skippy_model::gguf_catalog::read_gguf_metadata_catalog(&path)
                .with_context(|| {
                    format!("read stage-planning metadata carrier {}", path.display())
                })?;
            let tensors = catalog
                .tensors
                .into_iter()
                .map(|tensor| (tensor.name.clone(), tensor))
                .collect::<BTreeMap<_, _>>();
            anyhow::ensure!(
                tensors.len() == manifest.tensor_catalog.entries.len(),
                "metadata carrier and package tensor inventory sizes differ"
            );
            carrier_tensors = Some(tensors);
            vec![path_string(&path, "stage-planning metadata carrier path")?]
        }
        (None, Some(paths)) => {
            let mut source_artifacts = artifact_by_id
                .iter()
                .filter_map(|(id, artifact)| {
                    source_artifact_index(id).map(|index| (index, *artifact))
                })
                .collect::<Vec<_>>();
            source_artifacts.sort_by_key(|(index, _)| *index);
            anyhow::ensure!(
                !source_artifacts.is_empty()
                    && source_artifacts
                        .iter()
                        .enumerate()
                        .all(|(expected, (actual, _))| expected == *actual),
                "direct GGUF source artifacts are not a contiguous source-00000 shard set"
            );
            anyhow::ensure!(
                paths.len() == source_artifacts.len(),
                "direct GGUF source shard count differs from planning manifest"
            );
            let mut shard_paths = Vec::with_capacity(source_artifacts.len());
            for (index, artifact) in &source_artifacts {
                let path = paths
                    .get(*index)
                    .cloned()
                    .context("missing direct GGUF shard path")?;
                anyhow::ensure!(
                    path.is_file(),
                    "stage-planning source shard is missing: {}",
                    path.display()
                );
                shard_paths.push(path_string(&path, "stage-planning shard path")?);
                shard_index_by_artifact.insert(artifact.id.as_str(), *index);
            }
            shard_paths
        }
        _ => anyhow::bail!(
            "stage planner requires exactly one package directory or explicit shard set"
        ),
    };

    let tensor_by_id = manifest
        .tensor_catalog
        .entries
        .iter()
        .map(|tensor| (tensor.id.as_str(), tensor))
        .collect::<BTreeMap<_, _>>();
    anyhow::ensure!(
        tensor_by_id.len() == manifest.tensor_catalog.entries.len(),
        "package-v2 tensor IDs are duplicated"
    );
    let ordered_tensors = tensor_by_id.values().copied().collect::<Vec<_>>();
    let mut tensors = Vec::with_capacity(ordered_tensors.len());
    for tensor in &ordered_tensors {
        let (artifact_id, data_offset, stored_length) =
            tensor_storage(manifest, &tensor_by_id, &tensor.id)?;
        let (split_no, data_offset) = if let Some(carrier_tensors) = &carrier_tensors {
            let carrier = carrier_tensors.get(&tensor.name).with_context(|| {
                format!(
                    "tensor {:?} is absent from the metadata carrier",
                    tensor.name
                )
            })?;
            anyhow::ensure!(
                carrier.ggml_type == tensor.ggml_type && carrier.dimensions == tensor.dimensions,
                "tensor {:?} metadata differs from the metadata carrier",
                tensor.name
            );
            (0, carrier.data_offset)
        } else {
            let split_no = *shard_index_by_artifact.get(artifact_id).ok_or_else(|| {
                anyhow::anyhow!(
                    "tensor {:?} resolves to non-source artifact {:?}",
                    tensor.id,
                    artifact_id
                )
            })?;
            (split_no, data_offset)
        };
        anyhow::ensure!(
            !tensor.dimensions.is_empty() && tensor.dimensions.len() <= STAGE_PLAN_MAX_DIMS,
            "tensor {:?} has unsupported rank {}",
            tensor.id,
            tensor.dimensions.len()
        );
        let dimensions = tensor
            .dimensions
            .iter()
            .map(|&source| {
                let dimension = i64::try_from(source)
                    .with_context(|| format!("tensor {:?} dimension exceeds i64", tensor.id))?;
                anyhow::ensure!(
                    dimension > 0,
                    "tensor {:?} has an empty dimension",
                    tensor.id
                );
                Ok(dimension)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        tensors.push(skippy_runtime::StagePlannerTensor {
            tensor_id: require_non_empty(&tensor.id, "tensor ID")?,
            native_name: require_non_empty(&tensor.name, "native tensor name")?,
            ggml_type: i32::try_from(tensor.ggml_type).context("GGML tensor type exceeds i32")?,
            dimensions,
            split_no: u32::try_from(split_no).context("shard index exceeds u32")?,
            data_offset,
            stored_length,
        });
    }

    Ok(skippy_runtime::StagePlannerConfig {
        package_id: require_non_empty(&manifest.package_id, "package ID")?,
        shard_paths,
        tensors,
        profiles: planner_profiles(profiles)?,
        graph_configuration_id: require_non_empty(
            graph_configuration_id,
            "graph configuration ID",
        )?,
        backend_id: require_non_empty(backend_id, "backend ID")?,
    })
}

fn convert_realized_plan(
    realized: skippy_runtime::RealizedStagePlan,
    expected_range: (u32, u32),
    sidecars: Vec<Sidecar>,
) -> anyhow::Result<RealizedStagePlan> {
    anyhow::ensure!(realized.layer_count > 0, "native stage plan has no layers");
    anyhow::ensure!(
        realized.layer_start >= 0
            && realized.layer_end > realized.layer_start
            && realized.layer_end <= realized.layer_count,
        "native stage plan has invalid layer range {}..{} for {} layers",
        realized.layer_start,
        realized.layer_end,
        realized.layer_count
    );
    let layer_start =
        u32::try_from(realized.layer_start).expect("validated nonnegative native layer start");
    let layer_end = u32::try_from(realized.layer_end).expect("validated positive native layer end");
    anyhow::ensure!(
        (layer_start, layer_end) == expected_range,
        "native stage plan realized range {:?}, expected {:?}",
        (layer_start, layer_end),
        expected_range
    );

    ensure_canonical_strings(
        "native resident tensor IDs",
        &realized.resident_tensor_names,
    )?;

    anyhow::ensure!(
        !realized.profiles.is_empty(),
        "native stage plan has no guarded profiles"
    );
    let profiles = realized
        .profiles
        .into_iter()
        .enumerate()
        .map(|(profile_index, profile)| convert_realized_profile(profile_index, profile))
        .collect::<anyhow::Result<Vec<_>>>()?;
    ensure_canonical_strings(
        "native profile IDs",
        &profiles
            .iter()
            .map(|profile| profile.profile_id.clone())
            .collect::<Vec<_>>(),
    )?;

    for (index, window) in sidecars.windows(2).enumerate() {
        anyhow::ensure!(
            window[0] < window[1],
            "native stage host sidecars are not strictly sorted at index {index}"
        );
    }
    anyhow::ensure!(
        realized
            .package_id
            .strip_prefix("sha256:")
            .is_some_and(is_lower_hex_digest),
        "native stage package identity is not canonical"
    );
    anyhow::ensure!(
        realized
            .plan_id
            .strip_prefix("skippy-plan:v1:")
            .is_some_and(is_lower_hex_digest),
        "native stage plan identity is not canonical"
    );
    Ok(RealizedStagePlan {
        package_id: realized.package_id,
        plan_id: realized.plan_id,
        execution_contract: realized.execution_contract,
        layer_start,
        layer_end,
        resident_tensor_ids: realized.resident_tensor_names,
        sidecars,
        profiles,
    })
}

fn convert_realized_profile(
    profile_index: usize,
    profile: skippy_runtime::StageProfileFrontier,
) -> anyhow::Result<RealizedStageProfile> {
    anyhow::ensure!(
        profile.n_tokens > 0
            && profile.n_sequences > 0
            && profile.n_outputs > 0
            && profile.n_tokens % profile.n_sequences == 0
            && profile.n_outputs <= profile.n_tokens,
        "native stage profile {profile_index} has an invalid execution guard"
    );

    let (activation_imports, activation_import_bindings) =
        split_frontier_values("activation import", profile.activation_imports)?;
    let (activation_exports, activation_export_bindings) =
        split_frontier_values("activation export", profile.activation_exports)?;
    let request_inputs = profile
        .request_inputs
        .into_iter()
        .map(|value| value.identity)
        .collect::<Vec<_>>();
    ensure_unique_strings("native request input identities", &request_inputs)?;

    let mut state_identities = BTreeSet::new();
    let mut state_effects = Vec::with_capacity(profile.state_effects.len());
    for state in profile.state_effects {
        anyhow::ensure!(
            state_identities.insert(state.identity.clone()),
            "native state effect identity {:?} is duplicated",
            state.identity
        );
        state_effects.push(RealizedStageStateEffect {
            identity: state.identity,
            kind: state.kind,
            access: state.access,
            residency: state.residency,
            layer: state.layer,
            write_ordinal: state.write_ordinal,
        });
    }

    Ok(RealizedStageProfile {
        profile_id: profile.profile_id,
        graph_identity: profile.graph_identity,
        profile_identity: profile.profile_identity,
        slice_identity: profile.slice_identity,
        source_snapshot_identity: profile.source_snapshot_identity,
        graph_configuration_id: profile.graph_configuration_id,
        backend_id: profile.backend_id,
        activation_imports,
        activation_exports,
        activation_import_bindings,
        activation_export_bindings,
        request_inputs,
        state_effects,
    })
}

fn split_frontier_values(
    label: &str,
    values: Vec<skippy_runtime::StageValueBinding>,
) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    let mut identities = Vec::with_capacity(values.len());
    let mut bindings = Vec::with_capacity(values.len());
    for value in values {
        identities.push(value.identity);
        bindings.push(value.binding);
    }
    ensure_unique_strings(&format!("native {label} identities"), &identities)?;
    ensure_unique_strings(&format!("native {label} bindings"), &bindings)?;
    Ok((identities, bindings))
}

fn ensure_canonical_strings(label: &str, values: &[String]) -> anyhow::Result<()> {
    for (index, window) in values.windows(2).enumerate() {
        anyhow::ensure!(
            window[0] < window[1],
            "{label} are not strictly sorted at index {index}"
        );
    }
    Ok(())
}

fn ensure_unique_strings(label: &str, values: &[String]) -> anyhow::Result<()> {
    let mut unique = BTreeSet::new();
    for (index, value) in values.iter().enumerate() {
        anyhow::ensure!(
            unique.insert(value),
            "{label} contain a duplicate at index {index}: {value:?}"
        );
    }
    Ok(())
}

fn is_lower_hex_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn source_artifact_index(id: &str) -> Option<usize> {
    id.strip_prefix("source-")?.parse().ok()
}

fn tensor_storage<'a>(
    manifest: &'a PackageManifest,
    tensors: &BTreeMap<&str, &'a skippy_package_format::Tensor>,
    tensor_id: &str,
) -> anyhow::Result<(&'a str, u64, u64)> {
    let mut current = tensor_id;
    let mut visited = BTreeSet::new();
    loop {
        anyhow::ensure!(visited.insert(current), "tensor alias cycle at {current:?}");
        let tensor = tensors
            .get(current)
            .with_context(|| format!("tensor alias target {current:?} is absent"))?;
        match &tensor.storage {
            skippy_package_format::TensorStorage::Owned {
                artifact_id,
                data_offset,
                stored_length,
                ..
            } => {
                anyhow::ensure!(
                    manifest
                        .artifact_catalog
                        .entries
                        .iter()
                        .any(|artifact| artifact.id == *artifact_id),
                    "tensor {tensor_id:?} references missing artifact {artifact_id:?}"
                );
                return Ok((artifact_id, *data_offset, *stored_length));
            }
            skippy_package_format::TensorStorage::Alias { target_tensor_id } => {
                current = target_tensor_id;
            }
        }
    }
}

fn contained_package_path(package_dir: &Path, relative: &str) -> anyhow::Result<PathBuf> {
    let relative = Path::new(relative);
    anyhow::ensure!(
        !relative.as_os_str().is_empty()
            && relative
                .components()
                .all(|component| matches!(component, Component::Normal(_))),
        "package-v2 artifact path is not a safe relative path: {relative:?}"
    );
    Ok(package_dir.join(relative))
}

/// The state kind a native stage plan reports for one state effect.
#[cfg(test)]
pub(super) fn state_effect_kind(value: i32) -> anyhow::Result<skippy_runtime::StageStateKind> {
    skippy_runtime::parse_stage_state_kind(value)
        .ok_or_else(|| anyhow::anyhow!("native state effect kind {value} is unsupported"))
}
