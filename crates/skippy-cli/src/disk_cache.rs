//! Resolve standalone disk cache settings before entering the shared Skippy lifecycle.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use skippy_api::serving::{LocalDiskCacheOptions, LocalModelDiskLimits};
use skippy_cache::ModelLimits;
use skippy_cache::disk_policy::{DiskCacheBudget, parse_disk_budget};

pub(crate) fn from_public_settings(
    mode: Option<&str>,
    directory: Option<PathBuf>,
    minimum_free: Option<&str>,
) -> Result<Option<LocalDiskCacheOptions>> {
    from_public_settings_for_model(mode, directory, minimum_free, None)
}

/// As [`from_public_settings`], for a model whose resolved stage configuration
/// is `config`: its `kv_cache.persistence.model_disk_budget` is registered on
/// the shared manager once the node's disk tier is acquired. Without the disk
/// tier there is no manager to register on, so a per-model budget is inert and
/// comes back as part of no options at all.
pub(crate) fn from_public_settings_for_model(
    mode: Option<&str>,
    directory: Option<PathBuf>,
    minimum_free: Option<&str>,
    config: Option<&skippy_protocol::StageConfig>,
) -> Result<Option<LocalDiskCacheOptions>> {
    let public_mode = mode
        .map(str::to_owned)
        .or(env_utf8("SKIPPY_KV_CACHE_DISK")?);
    let legacy_directory = std::env::var_os("SKIPPY_L3_DIR").map(PathBuf::from);
    let budget = match public_mode {
        Some(mode) => parse_disk_budget(&mode)?,
        None if legacy_directory.is_some() => {
            let bytes = env_utf8("SKIPPY_L3_BUDGET_BYTES")?
                .map(|value| value.parse::<u64>())
                .transpose()
                .context("SKIPPY_L3_BUDGET_BYTES must be a byte count")?
                .filter(|bytes| *bytes != 0)
                .unwrap_or(32 * 1024 * 1024 * 1024);
            DiskCacheBudget::Fixed(bytes)
        }
        None => DiskCacheBudget::Off,
    };
    if budget == DiskCacheBudget::Off {
        return Ok(None);
    }
    let directory = directory
        .or_else(|| std::env::var_os("SKIPPY_KV_CACHE_DISK_DIR").map(PathBuf::from))
        .or(legacy_directory)
        .unwrap_or_else(|| {
            std::env::var_os("SKIPPY_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(".skippy"))
                .join("kv-cache")
        });
    if !directory.is_absolute() {
        bail!(
            "disk cache directory must be absolute: {}",
            directory.display()
        );
    }
    let minimum_free_bytes = minimum_free
        .map(str::to_owned)
        .or(env_utf8("SKIPPY_KV_CACHE_MIN_FREE")?)
        .map(|value| parse_disk_budget(&value))
        .transpose()?
        .map_or(16 * 1024 * 1024 * 1024, |budget| match budget {
            DiskCacheBudget::Fixed(bytes) => bytes,
            _ => 0,
        });
    if minimum_free_bytes < 1024 * 1024 * 1024 {
        bail!("disk cache minimum free space must be at least 1GiB");
    }
    Ok(Some(LocalDiskCacheOptions {
        directory,
        budget,
        minimum_free_bytes,
        model_limits: config.and_then(model_disk_limits),
    }))
}

/// The model's cap on its own records, keyed by the identity its manifests
/// carry. The policy's low-water mark is always set: a budget without one
/// deserializes with the protocol default, so the store never falls back to
/// the node-wide mark for a model's own records.
fn model_disk_limits(config: &skippy_protocol::StageConfig) -> Option<LocalModelDiskLimits> {
    let cache = config.kv_cache.as_ref()?;
    let budget = cache.persistence.as_ref()?.model_disk_budget?;
    // `LowWaterPercent` only constructs from 1..=99, which is never zero.
    let low_water_percent = Some(std::num::NonZeroU8::new(budget.low_water.get()).unwrap());
    Some(LocalModelDiskLimits {
        model_identity: skippy_cache::numerical_model_identity_for_stage(config),
        limits: ModelLimits {
            budget_bytes: Some(budget.budget_bytes),
            low_water_percent,
        },
    })
}

fn env_utf8(name: &str) -> Result<Option<String>> {
    std::env::var_os(name)
        .map(|value| {
            value
                .into_string()
                .map_err(|_| anyhow::anyhow!("{name} must contain valid UTF-8"))
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_settings_resolve_mesh_compatible_budget() {
        let directory = tempfile::tempdir().unwrap();
        let settings = from_public_settings(
            Some("32GiB"),
            Some(directory.path().to_path_buf()),
            Some("1GiB"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            settings.budget,
            DiskCacheBudget::Fixed(32 * 1024 * 1024 * 1024)
        );
        assert_eq!(settings.minimum_free_bytes, 1024 * 1024 * 1024);
        assert_eq!(settings.model_limits, None);
    }

    #[test]
    fn a_per_model_budget_is_only_a_limit_with_the_disk_tier() {
        let directory = tempfile::tempdir().unwrap();
        let mut config: skippy_protocol::StageConfig =
            serde_json::from_value(skippy_config::example_config()).unwrap();
        config.kv_cache = Some(skippy_protocol::StageKvCacheConfig {
            persistence: Some(skippy_protocol::CachePersistencePolicy {
                record_format: skippy_protocol::L3RecordFormat::FullSnapshot,
                model_disk_budget: Some(skippy_protocol::ModelDiskBudget {
                    budget_bytes: std::num::NonZeroU64::new(2 * 1024 * 1024 * 1024).unwrap(),
                    low_water: skippy_protocol::LowWaterPercent::new(50).unwrap(),
                }),
                ..Default::default()
            }),
            ..serde_json::from_str("{}").unwrap()
        });
        let settings = from_public_settings_for_model(
            Some("auto"),
            Some(directory.path().to_path_buf()),
            Some("1GiB"),
            Some(&config),
        )
        .unwrap()
        .unwrap();
        let model = settings.model_limits.unwrap();
        assert_eq!(
            model.model_identity,
            skippy_cache::numerical_model_identity_for_stage(&config)
        );
        assert_eq!(
            model.limits,
            ModelLimits {
                budget_bytes: std::num::NonZeroU64::new(2 * 1024 * 1024 * 1024),
                low_water_percent: std::num::NonZeroU8::new(50),
            }
        );

        // A budget without a low-water mark of its own carries the protocol
        // default through to the store.
        let policy = config
            .kv_cache
            .as_mut()
            .unwrap()
            .persistence
            .as_mut()
            .unwrap();
        policy.record_format = skippy_protocol::L3RecordFormat::AppendOnlyDelta;
        policy.model_disk_budget.as_mut().unwrap().low_water =
            skippy_protocol::LowWaterPercent::default();
        let settings = from_public_settings_for_model(
            Some("auto"),
            Some(directory.path().to_path_buf()),
            Some("1GiB"),
            Some(&config),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            settings.model_limits.unwrap().limits.low_water_percent,
            std::num::NonZeroU8::new(skippy_protocol::LowWaterPercent::DEFAULT.get())
        );

        // The node-wide disk tier off: no manager, so the budget is inert.
        let inert = from_public_settings_for_model(
            Some("off"),
            Some(directory.path().to_path_buf()),
            Some("1GiB"),
            Some(&config),
        )
        .unwrap();
        assert!(inert.is_none());

        // A policy without a budget caps nothing.
        config.kv_cache.as_mut().unwrap().persistence = None;
        let settings = from_public_settings_for_model(
            Some("auto"),
            Some(directory.path().to_path_buf()),
            Some("1GiB"),
            Some(&config),
        )
        .unwrap()
        .unwrap();
        assert_eq!(settings.model_limits, None);
    }
}
