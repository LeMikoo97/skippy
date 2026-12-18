use std::{ffi::OsString, path::Path};

use super::*;
use crate::{cli::Command, model_source};

fn write_gguf(path: &Path) {
    let mut bytes = Vec::from(*b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&4u64.to_le_bytes());
    let append_string = |bytes: &mut Vec<u8>, value: &str| {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    };
    append_string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    append_string(&mut bytes, "llama");
    for (key, value) in [
        ("llama.block_count", 2u32),
        ("llama.embedding_length", 128),
        ("llama.context_length", 4096),
    ] {
        append_string(&mut bytes, key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

#[tokio::test]
async fn cached_hub_reference_and_local_path_get_the_same_ids_as_single_serve() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny.gguf");
    write_gguf(&path);
    let reference = "skippy-serving-fixture/tiny-GGUF@abc123:tiny.gguf";
    skippy_model_hf::store::local::remember_model_ref_path(reference, &path);
    let settings = directory.path().join("serve.toml");
    std::fs::write(
        &settings,
        format!(
            "version = 1\n[[models]]\nmodel = {reference:?}\n\
             [[models]]\nmodel = './tiny.gguf'\n\
             [[models]]\nid = 'custom'\nmodel_path = 'tiny.gguf'\n"
        ),
    )
    .unwrap();
    let cli = crate::serve_settings::parse_with_environment(
        [
            OsString::from("skippy"),
            OsString::from("serve"),
            OsString::from("--settings"),
            settings.into_os_string(),
        ],
        |_| None,
    )
    .unwrap();
    let Command::Serve(mut args) = cli.command else {
        panic!("expected serve");
    };
    for model in &mut args.local_models {
        model_source::resolve(model).await.unwrap();
        assert_eq!(model.model_path.as_deref(), Some(path.as_path()));
    }

    let cli = crate::serve_settings::parse_with_environment(
        [
            OsString::from("skippy"),
            OsString::from("serve"),
            OsString::from("--model"),
            path.into_os_string(),
        ],
        |_| None,
    )
    .unwrap();
    let Command::Serve(mut single) = cli.command else {
        panic!("expected serve");
    };
    model_source::resolve(&mut single.public).await.unwrap();
    let single = local_openai_options(single.public).unwrap();
    let prepared = prepare_models(args.local_models).unwrap();
    assert_eq!(prepared[0].id(), reference);
    assert_eq!(prepared[1].id(), single.config.model_id);
    assert_eq!(prepared[1].id(), "tiny");
    assert_eq!(prepared[2].id(), "custom");
}

#[tokio::test]
async fn each_model_carries_its_own_disk_budget_to_the_shared_disk_tier() {
    let directory = tempfile::tempdir().unwrap();
    let chat = directory.path().join("chat.gguf");
    let embed = directory.path().join("embed.gguf");
    write_gguf(&chat);
    // The same header with a different context length: a different source
    // digest, so a different model identity.
    std::fs::write(&embed, {
        let mut bytes = std::fs::read(&chat).unwrap();
        let marker = 4_096u32.to_le_bytes();
        let position = bytes
            .windows(marker.len())
            .position(|window| window == marker)
            .unwrap();
        bytes[position..position + 4].copy_from_slice(&8_192u32.to_le_bytes());
        bytes
    })
    .unwrap();
    let settings = directory.path().join("serve.toml");
    std::fs::write(
        &settings,
        "version = 1\n\
         [[models]]\nid = 'chat'\nmodel_path = 'chat.gguf'\n\
         [models.settings]\nprefix_cache_disk_budget = '1GiB'\nprefix_cache_disk_low_water = 50\n\
         [[models]]\nid = 'embed'\nmodel_path = 'embed.gguf'\n\
         [models.settings]\nprefix_cache_disk_budget = '2GiB'\n",
    )
    .unwrap();
    let cli = crate::serve_settings::parse_with_environment(
        [
            OsString::from("skippy"),
            OsString::from("serve"),
            OsString::from("--settings"),
            settings.into_os_string(),
            OsString::from("--kv-cache-disk"),
            OsString::from("8MiB"),
            OsString::from("--kv-cache-disk-dir"),
            directory.path().as_os_str().to_os_string(),
            OsString::from("--kv-cache-min-free"),
            OsString::from("1GiB"),
        ],
        |_| None,
    )
    .unwrap();
    let Command::Serve(mut args) = cli.command else {
        panic!("expected serve")
    };
    for model in &mut args.local_models {
        model_source::resolve(model).await.unwrap();
    }
    let prepared = prepare_models(args.local_models).unwrap();
    assert_eq!(prepared.len(), 2);

    let limits = |index: usize| {
        let options = &prepared[index].options;
        let model = options
            .disk_cache
            .as_ref()
            .expect("the disk tier is on")
            .model_limits
            .as_ref()
            .expect("the model's disk budget did not reach the disk cache options");
        (
            model.model_identity.clone(),
            model.limits,
            skippy_cache::numerical_model_identity_for_stage(&options.config),
        )
    };
    let (chat_identity, chat_limits, chat_expected) = limits(0);
    let (embed_identity, embed_limits, embed_expected) = limits(1);
    assert_eq!(chat_identity, chat_expected);
    assert_eq!(embed_identity, embed_expected);
    assert_ne!(chat_identity, embed_identity);
    assert_eq!(
        chat_limits,
        skippy_cache::ModelLimits {
            budget_bytes: std::num::NonZeroU64::new(1024 * 1024 * 1024),
            low_water_percent: std::num::NonZeroU8::new(50),
        }
    );
    // A model that names no low-water mark carries the protocol default
    // rather than the store's node-wide mark.
    assert_eq!(
        embed_limits,
        skippy_cache::ModelLimits {
            budget_bytes: std::num::NonZeroU64::new(2 * 1024 * 1024 * 1024),
            low_water_percent: std::num::NonZeroU8::new(
                skippy_protocol::LowWaterPercent::DEFAULT.get()
            ),
        }
    );
    // One root for the node: both models join the same manager at acquire.
    assert_eq!(
        prepared[0].options.disk_cache.as_ref().unwrap().directory,
        prepared[1].options.disk_cache.as_ref().unwrap().directory
    );
}
