use std::env;
use std::ffi::OsStr;

const GATE_ENV: &str = "SKIPPY_COMPOSE_MTP_NATIVE_TEST";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateState {
    Unset,
    Disabled,
    Enabled,
}

fn parse_gate_value(raw: Option<&OsStr>) -> Result<GateState, String> {
    let Some(raw) = raw else {
        return Ok(GateState::Unset);
    };
    let Some(text) = raw.to_str() else {
        return Err(format!(
            "invalid non-UTF-8 {GATE_ENV}={raw:?}; expected \"1\", \"0\", empty, or unset"
        ));
    };
    match text {
        "" | "0" => Ok(GateState::Disabled),
        "1" => Ok(GateState::Enabled),
        other => Err(format!(
            "invalid {GATE_ENV}={other:?}; expected \"1\", \"0\", empty, or unset"
        )),
    }
}

#[test]
fn gate_env_parsing_rejects_ambiguous_values() {
    assert_eq!(parse_gate_value(None), Ok(GateState::Unset));
    for disabled in ["", "0"] {
        assert_eq!(
            parse_gate_value(Some(OsStr::new(disabled))),
            Ok(GateState::Disabled),
            "case {disabled:?}"
        );
    }
    assert_eq!(
        parse_gate_value(Some(OsStr::new("1"))),
        Ok(GateState::Enabled)
    );
    for invalid in ["true", "false", "yes", "on", "2", "1 ", " 1"] {
        assert!(
            parse_gate_value(Some(OsStr::new(invalid))).is_err(),
            "ambiguous opt-in value {invalid:?} must fail hard rather than skip"
        );
    }
}

#[test]
fn compose_mtp_native_runtime_load_and_malformed_rejection() {
    match parse_gate_value(env::var_os(GATE_ENV).as_deref()) {
        Ok(GateState::Unset) => {
            println!("BLOCKED: {GATE_ENV} unset");
            return;
        }
        Ok(GateState::Disabled) => {
            println!("BLOCKED: {GATE_ENV} disabled");
            return;
        }
        Ok(GateState::Enabled) => {}
        Err(message) => panic!("{message}"),
    }

    #[cfg(not(feature = "dynamic-skippy-runtime"))]
    {
        println!("BLOCKED: dynamic-skippy-runtime feature not enabled");
        panic!("{GATE_ENV}=1 requires the dynamic-skippy-runtime feature");
    }

    #[cfg(feature = "dynamic-skippy-runtime")]
    {
        native::run_native_compose_and_load_suite();
    }
}

#[cfg(feature = "dynamic-skippy-runtime")]
mod native {
    use std::collections::{BTreeMap, BTreeSet};
    use std::env;
    use std::fs::{self, File};
    use std::io::{BufReader, Read};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use skippy_model::gguf_metadata::{
        GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, GGUF_TYPE_FLOAT32, GGUF_TYPE_FLOAT64, GGUF_TYPE_INT8,
        GGUF_TYPE_INT32, GGUF_TYPE_INT64, GGUF_TYPE_STRING, GGUF_TYPE_UINT8, GGUF_TYPE_UINT16,
        GGUF_TYPE_UINT32, GGUF_TYPE_UINT64, GgufKv, write_kv,
    };

    use super::GATE_ENV;

    const BUNDLE_DIR_ENV: &str = "SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR";

    const GGUF_MAGIC: &[u8; 4] = b"GGUF";
    const GGUF_VERSION: u32 = 3;
    const GGUF_ALIGNMENT: u64 = 32;
    const GGML_TYPE_F32: u32 = 0;
    const GGML_TYPE_F16: u32 = 1;

    const N_EMBD: u32 = 64;
    const N_HEAD: u32 = 1;
    const N_HEAD_KV: u32 = 1;
    const HEAD_DIM: u32 = 64;
    const N_VOCAB: u32 = 16;
    const N_EXPERT: u32 = 2;
    const N_EXPERT_USED: u32 = 1;
    const N_FF_TRUNK: u32 = 64;
    const N_FF_MTP: u32 = 96;
    const N_LAYER_TRUNK: u32 = 2;
    const N_CTX: u32 = 64;

    const TARGET_SHARD1_TENSORS: usize = 15;
    const TARGET_SHARD2_TENSORS: usize = 12;
    const TARGET_TOTAL_TENSORS: i32 = (TARGET_SHARD1_TENSORS + TARGET_SHARD2_TENSORS) as i32;
    const MTP_LAYER_TENSORS: usize = 15;
    const COMPOSED_TOTAL_TENSORS: i32 = TARGET_TOTAL_TENSORS + MTP_LAYER_TENSORS as i32;

    static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    pub(super) fn run_native_compose_and_load_suite() {
        load_native_runtime_from_env();

        let temp = TempDir::new("skippy-compose-mtp-native");
        let native_log_path = temp.path().join("native.log");
        let _log_guard = NativeLogGuard::redirect(&native_log_path);
        let target_shard_1 = temp.path().join("Target-00001-of-00002.gguf");
        let target_shard_2 = temp.path().join("Target-00002-of-00002.gguf");
        let mtp_gguf = temp.path().join("mtp.gguf");
        let composed_shard_1 = temp.path().join("Target-MTP-00001-of-00002.gguf");
        let composed_shard_2 = temp.path().join("Target-MTP-00002-of-00002.gguf");

        write_qwen3moe_target_shards(&target_shard_1, &target_shard_2);
        write_qwen3moe_mtp_draft(&mtp_gguf);

        let output = Command::new(env!("CARGO_BIN_EXE_skippy-quantize"))
            .args([
                "compose-mtp",
                "--target-shard",
                target_shard_2.to_str().unwrap(),
                "--mtp-gguf",
                mtp_gguf.to_str().unwrap(),
                "--output",
                composed_shard_2.to_str().unwrap(),
                "--mtp-block",
                "2",
                "--metadata-shard",
                target_shard_1.to_str().unwrap(),
                "--metadata-output",
                composed_shard_1.to_str().unwrap(),
                "--set-kv",
                "qwen3moe.nextn_predict_layers=1",
                "--json",
            ])
            .output()
            .expect("run skippy-quantize compose-mtp");
        assert!(
            output.status.success(),
            "compose-mtp failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let report: serde_json::Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|err| panic!("parse compose-mtp JSON: {err}"));
        assert_eq!(report["target_tensors"], TARGET_SHARD2_TENSORS);
        assert_eq!(report["mtp_tensors"], MTP_LAYER_TENSORS);
        assert_eq!(report["block_count"], N_LAYER_TRUNK + 1);

        let shard1 = inspect_gguf(&composed_shard_1);
        let shard2 = inspect_gguf(&composed_shard_2);
        assert_composed_shards_metadata_and_tensors(&shard1, &shard2);

        let config = native_load_config();
        let model = skippy_runtime::StageModel::open_from_parts(
            &[&composed_shard_1, &composed_shard_2],
            &config,
        )
        .expect("native runtime should load composed 2-shard MTP GGUF cleanly");
        let mut session = model
            .create_session()
            .expect("native runtime should create a session on composed MTP model");
        let (_authoritative, proposal) = session
            .decode_step_sampled_mtp(0, None, 1)
            .expect("native runtime should execute integrated MTP decode step");
        assert_eq!(
            proposal
                .expect("composed MTP model should produce a native draft proposal")
                .token_ids
                .len(),
            1
        );
        println!(
            "valid compose-mtp native load + MTP decode succeeded: parts=2 tensors={COMPOSED_TOTAL_TENSORS} block_count={}",
            N_LAYER_TRUNK + 1
        );
        drop(session);
        drop(model);

        let bad_split_count_shard1 = temp.path().join("BadSplitCount-00001-of-00002.gguf");
        rewrite_shard_with_mutated_kv(&composed_shard_1, &bad_split_count_shard1, |kv| {
            let mut mutated = false;
            for entry in kv.iter_mut() {
                if let GgufKv::I32 { key, value } = entry
                    && key == "split.tensors.count"
                {
                    *value = TARGET_TOTAL_TENSORS;
                    mutated = true;
                }
            }
            assert!(mutated, "composed shard 1 missing split.tensors.count KV");
        });
        let split_log_offset = file_len(&native_log_path);
        let split_err = match skippy_runtime::StageModel::open_from_parts(
            &[&bad_split_count_shard1, &composed_shard_2],
            &config,
        ) {
            Ok(_) => panic!("native loader must reject mismatched split.tensors.count"),
            Err(err) => err.to_string(),
        };
        let split_native_log = read_log_since(&native_log_path, split_log_offset);
        assert!(
            split_err.contains("failed to load llama model from GGUF parts"),
            "unexpected native open error: {split_err}"
        );
        assert!(
            split_native_log.contains("corrupted model: 27 tensors expected but 42 found"),
            "expected split.tensors.count diagnostic in retained native log, got:\n{split_native_log}"
        );
        println!(
            "malformed split.tensors.count rejected: err={split_err}; diag={}",
            first_error_line(&split_native_log)
        );

        let bad_array_len_shard1 = temp.path().join("BadArrayLen-00001-of-00002.gguf");
        rewrite_shard_with_mutated_kv(&composed_shard_1, &bad_array_len_shard1, |kv| {
            let mut mutated = false;
            for entry in kv.iter_mut() {
                if let GgufKv::ArrayU32 { key, value } = entry
                    && key == "qwen3moe.feed_forward_length"
                {
                    value.truncate(N_LAYER_TRUNK as usize);
                    mutated = true;
                }
            }
            assert!(
                mutated,
                "composed shard 1 missing qwen3moe.feed_forward_length ArrayU32 KV"
            );
        });
        let array_log_offset = file_len(&native_log_path);
        let array_err = match skippy_runtime::StageModel::open_from_parts(
            &[&bad_array_len_shard1, &composed_shard_2],
            &config,
        ) {
            Ok(_) => panic!("native loader must reject truncated per-layer metadata array"),
            Err(err) => err.to_string(),
        };
        let array_native_log = read_log_since(&native_log_path, array_log_offset);
        assert!(
            array_err.contains("failed to load llama model from GGUF parts"),
            "unexpected native open error: {array_err}"
        );
        assert!(
            array_native_log.contains(
                "key qwen3moe.feed_forward_length has wrong array length; expected 3, got 2"
            ),
            "expected per-layer array length diagnostic in retained native log, got:\n{array_native_log}"
        );
        println!(
            "malformed per-layer array rejected: err={array_err}; diag={}",
            first_error_line(&array_native_log)
        );
    }

    struct NativeLogGuard;

    impl NativeLogGuard {
        fn redirect(path: &Path) -> Self {
            skippy_runtime::logging::redirect_native_logs_to_file(path)
                .expect("redirect native runtime logs to file");
            Self
        }
    }

    impl Drop for NativeLogGuard {
        fn drop(&mut self) {
            skippy_runtime::logging::restore_native_logs();
        }
    }

    fn file_len(path: &Path) -> usize {
        fs::metadata(path)
            .map(|meta| meta.len() as usize)
            .unwrap_or(0)
    }

    fn read_log_since(path: &Path, offset: usize) -> String {
        let bytes = fs::read(path).unwrap_or_default();
        let slice = bytes.get(offset..).unwrap_or_default();
        String::from_utf8_lossy(slice).into_owned()
    }

    fn first_error_line(log: &str) -> &str {
        log.lines()
            .find(|line| line.contains("error loading model"))
            .unwrap_or_else(|| log.lines().next().unwrap_or(""))
    }

    fn assert_composed_shards_metadata_and_tensors(shard1: &InspectedGguf, shard2: &InspectedGguf) {
        assert_eq!(
            shard1.kv.get("split.tensors.count"),
            Some(&GgufKv::i32("split.tensors.count", COMPOSED_TOTAL_TENSORS))
        );
        assert_eq!(
            shard1.kv.get("qwen3moe.block_count"),
            Some(&GgufKv::u32("qwen3moe.block_count", N_LAYER_TRUNK + 1))
        );
        assert_eq!(
            shard1.kv.get("qwen3moe.nextn_predict_layers"),
            Some(&GgufKv::u32("qwen3moe.nextn_predict_layers", 1))
        );
        assert_eq!(
            shard1.kv.get("qwen3moe.feed_forward_length"),
            Some(&GgufKv::array_u32(
                "qwen3moe.feed_forward_length",
                vec![N_FF_TRUNK, N_FF_TRUNK, N_FF_MTP],
            ))
        );
        assert_eq!(
            shard1.kv.get("qwen3moe.attention.head_count"),
            Some(&GgufKv::array_u32(
                "qwen3moe.attention.head_count",
                vec![N_HEAD, N_HEAD, N_HEAD],
            ))
        );
        assert_eq!(
            shard1.kv.get("qwen3moe.attention.head_count_kv"),
            Some(&GgufKv::array_u32(
                "qwen3moe.attention.head_count_kv",
                vec![N_HEAD_KV, N_HEAD_KV, N_HEAD_KV],
            ))
        );

        assert_eq!(shard1.tensors.len(), TARGET_SHARD1_TENSORS);
        assert_eq!(
            shard2.tensors.len(),
            TARGET_SHARD2_TENSORS + MTP_LAYER_TENSORS
        );
        assert_eq!(
            (shard1.tensors.len() + shard2.tensors.len()) as i32,
            COMPOSED_TOTAL_TENSORS
        );

        let shard2_names: BTreeSet<&str> = shard2.tensors.iter().map(String::as_str).collect();
        for expected in [
            "blk.1.attn_norm.weight",
            "blk.2.attn_norm.weight",
            "blk.2.ffn_gate.weight",
            "blk.2.ffn_up.weight",
            "blk.2.ffn_down.weight",
            "blk.2.nextn.eh_proj.weight",
            "blk.2.nextn.enorm.weight",
            "blk.2.nextn.hnorm.weight",
            "blk.2.nextn.shared_head_norm.weight",
        ] {
            assert!(
                shard2_names.contains(expected),
                "composed shard 2 missing expected tensor {expected}"
            );
        }
        assert!(
            !shard2_names.iter().any(|name| name.starts_with("blk.0.")),
            "composed shard 2 must not contain unrenamed blk.0.* tensors"
        );
        for shared in ["token_embd.weight", "output_norm.weight", "output.weight"] {
            assert!(
                !shard2_names.contains(shared),
                "composed shard 2 must deduplicate shared tensor {shared}"
            );
        }
    }

    fn native_load_config() -> skippy_runtime::RuntimeConfig {
        skippy_runtime::RuntimeConfig {
            stage_index: 0,
            layer_start: 0,
            layer_end: N_LAYER_TRUNK,
            ctx_size: N_CTX,
            lane_count: 1,
            n_batch: Some(N_CTX),
            n_ubatch: Some(N_CTX),
            n_gpu_layers: 0,
            mmap: Some(true),
            check_tensors: true,
            mtp_source: skippy_runtime::MtpSource::Integrated,
            ..skippy_runtime::RuntimeConfig::default()
        }
    }

    fn load_native_runtime_from_env() {
        if skippy_runtime::native_runtime_loaded() {
            return;
        }
        let bundle_dir = env::var_os(BUNDLE_DIR_ENV)
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| {
                println!("BLOCKED: {BUNDLE_DIR_ENV} unset");
                panic!(
                    "{GATE_ENV}=1 requires {BUNDLE_DIR_ENV} to point at a dynamic native runtime"
                );
            });
        let bundle_dir = PathBuf::from(bundle_dir);
        assert!(
            bundle_dir.is_dir(),
            "{BUNDLE_DIR_ENV} does not name an existing directory: {}",
            bundle_dir.display()
        );
        let libraries = discover_runtime_libraries(&bundle_dir);
        assert!(
            !libraries.is_empty(),
            "no native runtime libraries found under {}",
            bundle_dir.display()
        );
        // SAFETY: `libraries` comes from the explicitly configured dynamic native
        // runtime build or bundle, and `load_native_runtime_libraries` checks the
        // exported Skippy ABI before binding symbols.
        unsafe { skippy_runtime::load_native_runtime_libraries(&libraries) }.unwrap_or_else(
            |err| {
                panic!(
                    "load native runtime from {} ({libraries:?}): {err}",
                    bundle_dir.display()
                )
            },
        );
    }

    fn discover_runtime_libraries(bundle_dir: &Path) -> Vec<PathBuf> {
        if let Some(libraries) = libraries_from_manifest(bundle_dir) {
            return libraries;
        }
        if let Some(libraries) = libraries_from_flat_dir(bundle_dir) {
            return libraries;
        }
        let Ok(entries) = fs::read_dir(bundle_dir) else {
            return Vec::new();
        };
        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect();
        subdirs.sort();
        subdirs
            .iter()
            .find_map(|subdir| libraries_from_manifest(subdir))
            .unwrap_or_default()
    }

    fn libraries_from_manifest(runtime_dir: &Path) -> Option<Vec<PathBuf>> {
        let manifest_path = runtime_dir.join("manifest.json");
        if !manifest_path.exists() {
            return None;
        }
        let manifest_text = fs::read_to_string(&manifest_path)
            .unwrap_or_else(|err| panic!("read {}: {err}", manifest_path.display()));
        let manifest: serde_json::Value = serde_json::from_str(&manifest_text)
            .unwrap_or_else(|err| panic!("parse {}: {err}", manifest_path.display()));
        let entries = manifest
            .get("runtime")
            .and_then(|runtime| runtime.get("libraries"))
            .and_then(serde_json::Value::as_array)
            .unwrap_or_else(|| {
                panic!(
                    "{} missing runtime.libraries array",
                    manifest_path.display()
                )
            });
        let libraries: Vec<PathBuf> = entries
            .iter()
            .map(|value| {
                let relative = value.as_str().unwrap_or_else(|| {
                    panic!(
                        "{} contains non-string entry in runtime.libraries",
                        manifest_path.display()
                    )
                });
                let path = runtime_dir.join(relative);
                assert!(
                    path.is_file(),
                    "runtime library declared in {} is missing: {}",
                    manifest_path.display(),
                    path.display()
                );
                path
            })
            .collect();
        assert!(
            !libraries.is_empty(),
            "{} declared an empty runtime.libraries list",
            manifest_path.display()
        );
        Some(libraries)
    }

    fn is_unversioned_shared_library(name: &str) -> bool {
        if let Some(stem) = name.strip_suffix(".dylib") {
            !stem.rsplit_once('.').is_some_and(|(_, suffix)| {
                !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
            })
        } else {
            name.ends_with(".so") || name.ends_with(".dll")
        }
    }

    fn libraries_from_flat_dir(dir: &Path) -> Option<Vec<PathBuf>> {
        let entries = fs::read_dir(dir).ok()?;
        let mut candidates: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|value| value.to_str())
                    .is_some_and(is_unversioned_shared_library)
                    && path.is_file()
            })
            .collect();
        candidates.sort();
        let mut seen_canonical = BTreeSet::new();
        let mut libraries: Vec<PathBuf> = candidates
            .into_iter()
            .filter(|path| {
                let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
                seen_canonical.insert(canonical)
            })
            .collect();
        if libraries.is_empty() {
            return None;
        }
        libraries.sort_by_key(|path| {
            let name = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or_default();
            let rank = if name.starts_with("libggml-base.") || name.starts_with("ggml-base.") {
                0
            } else if name.starts_with("libggml-") || name.starts_with("ggml-") {
                1
            } else if name.starts_with("libggml.") || name.starts_with("ggml.") {
                2
            } else if name.starts_with("libmtmd.") || name.starts_with("mtmd.") {
                3
            } else if name.starts_with("libllama-common.") || name.starts_with("llama-common.") {
                4
            } else if name.starts_with("libllama.") || name.starts_with("llama.") {
                5
            } else {
                3
            };
            (rank, name.to_string())
        });
        Some(libraries)
    }

    struct TensorSpec {
        name: String,
        dims: Vec<u64>,
        tensor_type: u32,
        bytes: Vec<u8>,
    }

    impl TensorSpec {
        fn f32_ones(name: impl Into<String>, dims: &[u64]) -> Self {
            let count: u64 = dims.iter().product();
            let mut bytes = Vec::with_capacity((count as usize) * 4);
            for _ in 0..count {
                bytes.extend_from_slice(&1.0_f32.to_le_bytes());
            }
            Self {
                name: name.into(),
                dims: dims.to_vec(),
                tensor_type: GGML_TYPE_F32,
                bytes,
            }
        }

        fn f16_const(name: impl Into<String>, dims: &[u64], bits: u16) -> Self {
            let count: u64 = dims.iter().product();
            let mut bytes = Vec::with_capacity((count as usize) * 2);
            for _ in 0..count {
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            Self {
                name: name.into(),
                dims: dims.to_vec(),
                tensor_type: GGML_TYPE_F16,
                bytes,
            }
        }
    }

    fn write_qwen3moe_target_shards(shard1_path: &Path, shard2_path: &Path) {
        let tokens: Vec<String> = (0..N_VOCAB).map(|index| format!("t{index}")).collect();
        let scores = vec![0.0_f32; N_VOCAB as usize];
        let token_types = vec![1_i32; N_VOCAB as usize];

        let shard1_kv = vec![
            GgufKv::string("general.architecture", "qwen3moe"),
            GgufKv::string("general.name", "compose-mtp-fixture"),
            GgufKv::u32("general.alignment", GGUF_ALIGNMENT as u32),
            GgufKv::u32("qwen3moe.context_length", N_CTX),
            GgufKv::u32("qwen3moe.embedding_length", N_EMBD),
            GgufKv::u32("qwen3moe.block_count", N_LAYER_TRUNK),
            GgufKv::array_u32("qwen3moe.feed_forward_length", vec![N_FF_TRUNK, N_FF_TRUNK]),
            GgufKv::array_u32("qwen3moe.attention.head_count", vec![N_HEAD, N_HEAD]),
            GgufKv::array_u32(
                "qwen3moe.attention.head_count_kv",
                vec![N_HEAD_KV, N_HEAD_KV],
            ),
            GgufKv::u32("qwen3moe.attention.key_length", HEAD_DIM),
            GgufKv::u32("qwen3moe.attention.value_length", HEAD_DIM),
            GgufKv::f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6),
            GgufKv::u32("qwen3moe.rope.dimension_count", HEAD_DIM),
            GgufKv::f32("qwen3moe.rope.freq_base", 1_000_000.0),
            GgufKv::u32("qwen3moe.expert_count", N_EXPERT),
            GgufKv::u32("qwen3moe.expert_used_count", N_EXPERT_USED),
            GgufKv::u32("qwen3moe.expert_feed_forward_length", N_FF_TRUNK),
            GgufKv::string("tokenizer.ggml.model", "llama"),
            GgufKv::array_string("tokenizer.ggml.tokens", tokens),
            GgufKv::array_f32("tokenizer.ggml.scores", scores),
            GgufKv::array_i32("tokenizer.ggml.token_type", token_types),
            GgufKv::u32("tokenizer.ggml.bos_token_id", 0),
            GgufKv::u32("tokenizer.ggml.eos_token_id", 1),
            GgufKv::u16("split.no", 0),
            GgufKv::u16("split.count", 2),
            GgufKv::i32("split.tensors.count", TARGET_TOTAL_TENSORS),
        ];

        let mut shard1_tensors = shared_head_tensors();
        shard1_tensors.extend(trunk_layer_tensors(0));
        assert_eq!(shard1_tensors.len(), TARGET_SHARD1_TENSORS);
        write_gguf(shard1_path, &shard1_kv, &shard1_tensors);

        let shard2_kv = vec![
            GgufKv::u32("general.alignment", GGUF_ALIGNMENT as u32),
            GgufKv::u16("split.no", 1),
            GgufKv::u16("split.count", 2),
            GgufKv::i32("split.tensors.count", TARGET_TOTAL_TENSORS),
        ];
        let shard2_tensors = trunk_layer_tensors(1);
        assert_eq!(shard2_tensors.len(), TARGET_SHARD2_TENSORS);
        write_gguf(shard2_path, &shard2_kv, &shard2_tensors);
    }

    fn write_qwen3moe_mtp_draft(path: &Path) {
        let kv = vec![
            GgufKv::string("general.architecture", "qwen3moe"),
            GgufKv::u32("general.alignment", GGUF_ALIGNMENT as u32),
            GgufKv::u32("qwen3moe.feed_forward_length", N_FF_MTP),
            GgufKv::u32("qwen3moe.attention.head_count", N_HEAD),
            GgufKv::u32("qwen3moe.attention.head_count_kv", N_HEAD_KV),
        ];
        let mut tensors = shared_head_tensors();
        tensors.extend(mtp_layer_tensors(0));
        write_gguf(path, &kv, &tensors);
    }

    fn shared_head_tensors() -> Vec<TensorSpec> {
        let e = u64::from(N_EMBD);
        let v = u64::from(N_VOCAB);
        vec![
            TensorSpec::f16_const("token_embd.weight", &[e, v], 0x211f),
            TensorSpec::f32_ones("output_norm.weight", &[e]),
            TensorSpec::f16_const("output.weight", &[e, v], 0x211f),
        ]
    }

    fn trunk_layer_tensors(layer: u32) -> Vec<TensorSpec> {
        let e = u64::from(N_EMBD);
        let h = u64::from(HEAD_DIM);
        let ff = u64::from(N_FF_TRUNK);
        let exps = u64::from(N_EXPERT);
        vec![
            TensorSpec::f32_ones(format!("blk.{layer}.attn_norm.weight"), &[e]),
            TensorSpec::f16_const(format!("blk.{layer}.attn_q.weight"), &[e, h], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.attn_k.weight"), &[e, h], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.attn_v.weight"), &[e, h], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.attn_output.weight"), &[h, e], 0x211f),
            TensorSpec::f32_ones(format!("blk.{layer}.attn_k_norm.weight"), &[h]),
            TensorSpec::f32_ones(format!("blk.{layer}.attn_q_norm.weight"), &[h]),
            TensorSpec::f32_ones(format!("blk.{layer}.ffn_norm.weight"), &[e]),
            TensorSpec::f32_ones(format!("blk.{layer}.ffn_gate_inp.weight"), &[e, exps]),
            TensorSpec::f16_const(
                format!("blk.{layer}.ffn_gate_exps.weight"),
                &[e, ff, exps],
                0x211f,
            ),
            TensorSpec::f16_const(
                format!("blk.{layer}.ffn_down_exps.weight"),
                &[ff, e, exps],
                0x211f,
            ),
            TensorSpec::f16_const(
                format!("blk.{layer}.ffn_up_exps.weight"),
                &[e, ff, exps],
                0x211f,
            ),
        ]
    }

    fn mtp_layer_tensors(layer: u32) -> Vec<TensorSpec> {
        let e = u64::from(N_EMBD);
        let h = u64::from(HEAD_DIM);
        let ff = u64::from(N_FF_MTP);
        vec![
            TensorSpec::f32_ones(format!("blk.{layer}.attn_norm.weight"), &[e]),
            TensorSpec::f16_const(format!("blk.{layer}.attn_q.weight"), &[e, h], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.attn_k.weight"), &[e, h], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.attn_v.weight"), &[e, h], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.attn_output.weight"), &[h, e], 0x211f),
            TensorSpec::f32_ones(format!("blk.{layer}.attn_k_norm.weight"), &[h]),
            TensorSpec::f32_ones(format!("blk.{layer}.attn_q_norm.weight"), &[h]),
            TensorSpec::f32_ones(format!("blk.{layer}.ffn_norm.weight"), &[e]),
            TensorSpec::f16_const(format!("blk.{layer}.ffn_gate.weight"), &[e, ff], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.ffn_up.weight"), &[e, ff], 0x211f),
            TensorSpec::f16_const(format!("blk.{layer}.ffn_down.weight"), &[ff, e], 0x211f),
            TensorSpec::f16_const(
                format!("blk.{layer}.nextn.eh_proj.weight"),
                &[2 * e, e],
                0x211f,
            ),
            TensorSpec::f32_ones(format!("blk.{layer}.nextn.enorm.weight"), &[e]),
            TensorSpec::f32_ones(format!("blk.{layer}.nextn.hnorm.weight"), &[e]),
            TensorSpec::f32_ones(format!("blk.{layer}.nextn.shared_head_norm.weight"), &[e]),
        ]
    }

    fn write_gguf(path: &Path, kv: &[GgufKv], tensors: &[TensorSpec]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(GGUF_MAGIC);
        bytes.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for entry in kv {
            write_kv(&mut bytes, entry).expect("serialize GGUF KV");
        }
        let mut offset = 0_u64;
        for tensor in tensors {
            write_gguf_string(&mut bytes, &tensor.name);
            bytes.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for dim in &tensor.dims {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&tensor.tensor_type.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
            offset = align_to(offset + tensor.bytes.len() as u64, GGUF_ALIGNMENT);
        }
        let aligned_header = align_to(bytes.len() as u64, GGUF_ALIGNMENT) as usize;
        bytes.resize(aligned_header, 0);
        for tensor in tensors {
            bytes.extend_from_slice(&tensor.bytes);
            let padded = align_to(tensor.bytes.len() as u64, GGUF_ALIGNMENT) as usize;
            bytes.resize(bytes.len() + (padded - tensor.bytes.len()), 0);
        }
        fs::write(path, bytes).expect("write GGUF fixture");
    }

    fn rewrite_shard_with_mutated_kv(
        source: &Path,
        destination: &Path,
        mutate: impl FnOnce(&mut Vec<GgufKv>),
    ) {
        let parsed = parse_gguf_raw(source);
        let mut kv = parsed.kv;
        mutate(&mut kv);
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&parsed.version.to_le_bytes());
        out.extend_from_slice(&(parsed.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for entry in &kv {
            write_kv(&mut out, entry).expect("serialize mutated KV");
        }
        for tensor in &parsed.tensors {
            write_gguf_string(&mut out, &tensor.name);
            out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for dim in &tensor.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&tensor.tensor_type.to_le_bytes());
            out.extend_from_slice(&tensor.offset.to_le_bytes());
        }
        let aligned = align_to(out.len() as u64, GGUF_ALIGNMENT) as usize;
        out.resize(aligned, 0);
        out.extend_from_slice(&parsed.data);
        fs::write(destination, out).expect("write mutated shard");
    }

    struct ParsedTensorEntry {
        name: String,
        dims: Vec<u64>,
        tensor_type: u32,
        offset: u64,
    }

    struct ParsedGgufRaw {
        version: u32,
        kv: Vec<GgufKv>,
        tensors: Vec<ParsedTensorEntry>,
        data: Vec<u8>,
    }

    struct InspectedGguf {
        kv: BTreeMap<String, GgufKv>,
        tensors: Vec<String>,
    }

    fn inspect_gguf(path: &Path) -> InspectedGguf {
        let parsed = parse_gguf_raw(path);
        let kv = parsed
            .kv
            .into_iter()
            .map(|entry| (entry.key().to_string(), entry))
            .collect();
        let tensors = parsed.tensors.into_iter().map(|entry| entry.name).collect();
        InspectedGguf { kv, tensors }
    }

    fn parse_gguf_raw(path: &Path) -> ParsedGgufRaw {
        let file = File::open(path).expect("open GGUF for inspection");
        let mut reader = BufReader::new(file);
        let mut magic = [0_u8; 4];
        reader.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, GGUF_MAGIC);
        let version = read_u32(&mut reader);
        let tensor_count = read_u64(&mut reader) as usize;
        let metadata_count = read_u64(&mut reader) as usize;
        let mut kv = Vec::with_capacity(metadata_count);
        for _ in 0..metadata_count {
            kv.push(read_kv(&mut reader));
        }
        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_string(&mut reader);
            let n_dims = read_u32(&mut reader) as usize;
            let dims = (0..n_dims).map(|_| read_u64(&mut reader)).collect();
            let tensor_type = read_u32(&mut reader);
            let offset = read_u64(&mut reader);
            tensors.push(ParsedTensorEntry {
                name,
                dims,
                tensor_type,
                offset,
            });
        }
        let pos = std::io::Seek::stream_position(&mut reader).unwrap();
        let data_start = align_to(pos, GGUF_ALIGNMENT);
        std::io::Seek::seek(&mut reader, std::io::SeekFrom::Start(data_start)).unwrap();
        let mut data = Vec::new();
        reader.read_to_end(&mut data).unwrap();
        ParsedGgufRaw {
            version,
            kv,
            tensors,
            data,
        }
    }

    fn read_kv<R: Read>(reader: &mut R) -> GgufKv {
        let key = read_string(reader);
        let value_type = read_u32(reader);
        match value_type {
            GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 => {
                let mut byte = [0_u8; 1];
                reader.read_exact(&mut byte).unwrap();
                GgufKv::Raw {
                    key,
                    value_type,
                    bytes: byte.to_vec(),
                }
            }
            GGUF_TYPE_UINT16 => GgufKv::U16 {
                key,
                value: read_u16(reader),
            },
            GGUF_TYPE_UINT32 => GgufKv::U32 {
                key,
                value: read_u32(reader),
            },
            GGUF_TYPE_INT32 => GgufKv::I32 {
                key,
                value: read_u32(reader) as i32,
            },
            GGUF_TYPE_FLOAT32 => GgufKv::F32 {
                key,
                value: f32::from_le_bytes(read_u32(reader).to_le_bytes()),
            },
            GGUF_TYPE_BOOL => {
                let mut byte = [0_u8; 1];
                reader.read_exact(&mut byte).unwrap();
                GgufKv::Bool {
                    key,
                    value: byte[0] != 0,
                }
            }
            GGUF_TYPE_STRING => GgufKv::String {
                key,
                value: read_string(reader),
            },
            GGUF_TYPE_UINT64 => GgufKv::U64 {
                key,
                value: read_u64(reader),
            },
            GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => {
                let mut bytes = [0_u8; 8];
                reader.read_exact(&mut bytes).unwrap();
                GgufKv::Raw {
                    key,
                    value_type,
                    bytes: bytes.to_vec(),
                }
            }
            GGUF_TYPE_ARRAY => {
                let element_type = read_u32(reader);
                let len = read_u64(reader) as usize;
                match element_type {
                    GGUF_TYPE_UINT32 => GgufKv::ArrayU32 {
                        key,
                        value: (0..len).map(|_| read_u32(reader)).collect(),
                    },
                    GGUF_TYPE_INT32 => GgufKv::ArrayI32 {
                        key,
                        value: (0..len).map(|_| read_u32(reader) as i32).collect(),
                    },
                    GGUF_TYPE_FLOAT32 => GgufKv::ArrayF32 {
                        key,
                        value: (0..len)
                            .map(|_| f32::from_le_bytes(read_u32(reader).to_le_bytes()))
                            .collect(),
                    },
                    GGUF_TYPE_STRING => GgufKv::ArrayString {
                        key,
                        value: (0..len).map(|_| read_string(reader)).collect(),
                    },
                    GGUF_TYPE_BOOL => GgufKv::ArrayBool {
                        key,
                        value: (0..len)
                            .map(|_| {
                                let mut byte = [0_u8; 1];
                                reader.read_exact(&mut byte).unwrap();
                                byte[0] != 0
                            })
                            .collect(),
                    },
                    other => panic!("unexpected GGUF array element type {other}"),
                }
            }
            other => panic!("unexpected GGUF KV type {other}"),
        }
    }

    fn write_gguf_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn read_u16<R: Read>(reader: &mut R) -> u16 {
        let mut bytes = [0_u8; 2];
        reader.read_exact(&mut bytes).unwrap();
        u16::from_le_bytes(bytes)
    }

    fn read_u32<R: Read>(reader: &mut R) -> u32 {
        let mut bytes = [0_u8; 4];
        reader.read_exact(&mut bytes).unwrap();
        u32::from_le_bytes(bytes)
    }

    fn read_u64<R: Read>(reader: &mut R) -> u64 {
        let mut bytes = [0_u8; 8];
        reader.read_exact(&mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }

    fn read_string<R: Read>(reader: &mut R) -> String {
        let len = read_u64(reader) as usize;
        let mut bytes = vec![0_u8; len];
        reader.read_exact(&mut bytes).unwrap();
        String::from_utf8(bytes).unwrap()
    }

    fn align_to(value: u64, alignment: u64) -> u64 {
        let rem = value % alignment;
        if rem == 0 {
            value
        } else {
            value + (alignment - rem)
        }
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let base = std::env::temp_dir();
            let pid = std::process::id();
            for _ in 0..64 {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let counter = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
                let path = base.join(format!("{prefix}-{pid}-{nanos}-{counter}"));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(err) => panic!("create temp dir {}: {err}", path.display()),
                }
            }
            panic!(
                "failed to allocate unique temp dir under {}",
                base.display()
            );
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}
