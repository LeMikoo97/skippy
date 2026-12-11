use super::{RuntimeConfig, StageModel};
use anyhow::{Context, Result, ensure};
use std::sync::atomic::{AtomicUsize, Ordering};

static UNLOADS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn observe_unload(
    _: *mut std::ffi::c_void,
    event: *const skippy::RuntimeEventV1,
) {
    // SAFETY: the native reporter lends the record until its callback returns.
    if let Some(event) = unsafe { event.as_ref() }
        && event.kind == skippy::RUNTIME_EVENT_KIND_UNLOAD_COMPLETED
        && event.model_id != 0
    {
        UNLOADS.fetch_add(1, Ordering::Relaxed);
    }
}

struct Reporter;

impl Drop for Reporter {
    fn drop(&mut self) {
        // SAFETY: clearing waits for callbacks before the test ends.
        skippy::clear_runtime_event_callback();
    }
}

#[test]
#[ignore = "requires SKIPPY_CORRECTNESS_MODEL and a native runtime"]
fn rejected_projector_unloads_the_opened_model() -> Result<()> {
    crate::test_support::require_native_runtime();
    let path = std::env::var_os("SKIPPY_CORRECTNESS_MODEL")
        .context("SKIPPY_CORRECTNESS_MODEL is required")?;
    let layers = crate::ModelInfo::open(&path)?
        .tensors()?
        .iter()
        .filter_map(|tensor| tensor.layer_index)
        .max()
        .context("fixture has no layers")?
        + 1;
    ensure!(
        skippy::runtime_events_supported(),
        "native runtime events unavailable"
    );
    // SAFETY: `observe_unload` is async-safe, read-only, and cleared before unload checks finish.
    unsafe { skippy::set_runtime_event_callback(Some(observe_unload), std::ptr::null_mut()) };
    let _reporter = Reporter;
    UNLOADS.store(0, Ordering::Relaxed);
    let config = RuntimeConfig {
        layer_end: layers,
        ctx_size: 128,
        lane_count: 1,
        selected_backend_device: Some("CPU".into()),
        // Reject after native model allocation, before loading a projector.
        projector_path: Some("invalid\0projector.gguf".into()),
        ..RuntimeConfig::default()
    };
    let error = StageModel::open(path, &config)
        .err()
        .context("invalid projector unexpectedly loaded")?;
    ensure!(error.to_string().contains("interior NUL"), "{error:#}");
    ensure!(
        UNLOADS.load(Ordering::Relaxed) == 1,
        "projector refusal did not unload its native model"
    );
    Ok(())
}

fn write_tiny_llama_gguf(path: &std::path::Path) -> Result<()> {
    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn push_kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
        push_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        push_str(out, val);
    }
    fn push_kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
        push_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn push_kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
        push_str(out, key);
        out.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
        out.extend_from_slice(&val.to_le_bytes());
    }

    let tokens = [
        "<unk>", "<s>", "</s>", "a", "b", "{", "}", "\"", ":", "0", "1", " ", "foo", "bar", "x",
        "y",
    ];
    let token_types: [i32; 16] = [2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let scores = [0.0f32; 16];
    let tensors: [(&str, &[u64]); 12] = [
        ("token_embd.weight", &[32, 16]),
        ("output_norm.weight", &[32]),
        ("output.weight", &[32, 16]),
        ("blk.0.attn_norm.weight", &[32]),
        ("blk.0.attn_q.weight", &[32, 32]),
        ("blk.0.attn_k.weight", &[32, 32]),
        ("blk.0.attn_v.weight", &[32, 32]),
        ("blk.0.attn_output.weight", &[32, 32]),
        ("blk.0.ffn_norm.weight", &[32]),
        ("blk.0.ffn_gate.weight", &[32, 64]),
        ("blk.0.ffn_up.weight", &[32, 64]),
        ("blk.0.ffn_down.weight", &[64, 32]),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&16u64.to_le_bytes()); // kv count

    push_kv_str(&mut out, "general.architecture", "llama");
    push_kv_u32(&mut out, "llama.vocab_size", tokens.len() as u32);
    push_kv_u32(&mut out, "llama.context_length", 64);
    push_kv_u32(&mut out, "llama.embedding_length", 32);
    push_kv_u32(&mut out, "llama.feed_forward_length", 64);
    push_kv_u32(&mut out, "llama.block_count", 1);
    push_kv_u32(&mut out, "llama.attention.head_count", 1);
    push_kv_u32(&mut out, "llama.attention.head_count_kv", 1);
    push_kv_f32(&mut out, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    push_kv_str(&mut out, "tokenizer.ggml.model", "llama");
    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    out.extend_from_slice(&8u32.to_le_bytes()); // STRING
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for tok in tokens {
        push_str(&mut out, tok);
    }
    push_str(&mut out, "tokenizer.ggml.token_type");
    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    out.extend_from_slice(&5u32.to_le_bytes()); // INT32
    out.extend_from_slice(&(token_types.len() as u64).to_le_bytes());
    for ty in token_types {
        out.extend_from_slice(&ty.to_le_bytes());
    }
    push_str(&mut out, "tokenizer.ggml.scores");
    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    out.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
    out.extend_from_slice(&(scores.len() as u64).to_le_bytes());
    for score in scores {
        out.extend_from_slice(&score.to_le_bytes());
    }
    push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 1);
    push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 2);
    push_kv_u32(&mut out, "tokenizer.ggml.unknown_token_id", 0);

    let mut data_offset = 0u64;
    let mut tensor_bytes = 0usize;
    for (name, dims) in tensors {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&data_offset.to_le_bytes());
        let ne: u64 = dims.iter().product();
        let nbytes = (ne * 4).next_multiple_of(32);
        data_offset += nbytes;
        tensor_bytes += nbytes as usize;
    }
    let aligned_header = out.len().next_multiple_of(32);
    out.resize(aligned_header + tensor_bytes, 0);
    // Non-zero constant weights so tensor checks pass cleanly.
    for chunk in out[aligned_header..].as_chunks_mut::<4>().0 {
        chunk.copy_from_slice(&0.01f32.to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}

#[test]
fn open_with_events_delivers_native_progress_and_load_events() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model_path = dir.path().join("tiny.gguf");
    write_tiny_llama_gguf(&model_path)?;

    let config = RuntimeConfig {
        layer_end: 1,
        ctx_size: 64,
        lane_count: 1,
        selected_backend_device: Some("CPU".into()),
        ..RuntimeConfig::default()
    };

    for (label, use_parts) in [("single", false), ("parts", true)] {
        let queue = crate::ModelOpenEventQueue::new(crate::next_operation_id());
        let model = if use_parts {
            StageModel::open_from_parts_with_events(&[&model_path], &config, &queue)?
        } else {
            StageModel::open_with_events(&model_path, &config, &queue)?
        };
        drop(model);

        let mut records = Vec::new();
        queue.drain(&mut records, usize::MAX);
        assert_eq!(queue.dropped(), 0, "{label}: dropped records");
        assert_eq!(queue.rejected(), 0, "{label}: rejected records");

        let kinds: Vec<_> = records.iter().map(|r| r.to_event().kind).collect();
        assert!(
            kinds.contains(&crate::RuntimeEventKind::ModelOpenStarted),
            "{label}: missing ModelOpenStarted: {kinds:?}"
        );
        assert!(
            kinds.contains(&crate::RuntimeEventKind::BackendDeviceSelected),
            "{label}: missing BackendDeviceSelected: {kinds:?}"
        );
        assert!(
            kinds.contains(&crate::RuntimeEventKind::ModelLoadPhaseChanged),
            "{label}: missing ModelLoadPhaseChanged: {kinds:?}"
        );
        assert!(
            kinds.contains(&crate::RuntimeEventKind::ModelLoadTokenizerReady),
            "{label}: missing ModelLoadTokenizerReady: {kinds:?}"
        );
        assert!(
            kinds.contains(&crate::RuntimeEventKind::ModelOpenProgress),
            "{label}: missing native ModelOpenProgress: {kinds:?}"
        );
        assert!(
            kinds.contains(&crate::RuntimeEventKind::ModelOpenFinished),
            "{label}: missing ModelOpenFinished: {kinds:?}"
        );
    }
    Ok(())
}
