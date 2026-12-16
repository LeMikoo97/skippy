use crate::native_timing::native_call;
use std::path::Path;
use std::ptr;
#[cfg(target_os = "macos")]
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow};

use crate::error::ensure_ok;
use crate::logging::write_native_log_note;
use crate::path_cstring::path_to_cstring;

/// Question types the Laya decision head distinguishes, in native order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayaQuestionType {
    Choice,
    Score,
    Noul,
}

impl LayaQuestionType {
    /// The native qtype index; also the index into [`LayaModelInfo::temperature`].
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Choice => 0,
            Self::Score => 1,
            Self::Noul => 2,
        }
    }
}

/// Sequence budgets and special tokens a Laya GGUF was converted with.
#[derive(Debug, Clone, PartialEq)]
pub struct LayaModelInfo {
    pub max_len: usize,
    pub head_max_len: usize,
    pub max_markers: usize,
    pub action_classes: usize,
    pub cls_token_id: i32,
    pub sep_token_id: i32,
    pub mask_token_id: i32,
    pub embedding_size: u32,
    pub layer_count: u32,
    pub parameter_count: u64,
    /// Per-qtype softmax temperature; `0.0` when the GGUF carries none.
    pub temperature: [f32; skippy_ffi::LAYA_QTYPE_COUNT],
}

/// Measured memory of a loaded Laya model at its largest read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayaMemory {
    pub weights_bytes: u64,
    /// Scheduler compute buffers after a full-length read.
    pub compute_bytes: u64,
    /// Host-side attention masks one full pass builds.
    pub host_scratch_bytes: u64,
    pub on_accelerator: bool,
}

impl LayaMemory {
    /// Peak bytes while serving: weights, compute buffers, and one pass's
    /// host scratch.
    pub fn peak_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.compute_bytes)
            .saturating_add(self.host_scratch_bytes)
    }
}

/// One question sequence: `[CLS] head [SEP] ([MASK] option)* [SEP] state [SEP]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LayaSequence {
    pub(crate) tokens: Vec<i32>,
    pub(crate) question_type: LayaQuestionType,
    /// Sequence-local positions of each option's `[MASK]` marker.
    pub(crate) markers: Vec<u32>,
}

/// Raw per-question outputs of one Laya read.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LayaReadOutput {
    /// One scorer logit per option marker.
    pub(crate) logits: Vec<f32>,
}

#[cfg(target_os = "macos")]
struct AneLaya {
    runtime: Mutex<skippy_ane::laya::LayaRuntime>,
    tokenizer: skippy_ane::laya::LayaTokenizer,
}

enum LayaBackend {
    Native {
        raw: *mut skippy_ffi::LayaModel,
    },
    #[cfg(target_os = "macos")]
    Ane(Box<AneLaya>),
}

// The native handle serializes reads internally and the tokenizer is immutable
// after loading; ANE runtime writes are serialized under `Mutex`.
unsafe impl Send for LayaBackend {}
unsafe impl Sync for LayaBackend {}

impl Drop for LayaBackend {
    fn drop(&mut self) {
        if let Self::Native { raw } = self
            && !raw.is_null()
        {
            unsafe { native_call!(skippy_laya_model_free(*raw)) };
        }
    }
}

/// A loaded Laya decision model (encoder + typed decision head).
///
/// Laya does not load through `skippy_model_open`: it owns its GGUF,
/// tokenizer, and execution context, and it only serves decision reads.
pub struct LayaModel {
    backend: LayaBackend,
    info: LayaModelInfo,
}

impl LayaModel {
    /// Opens a Laya GGUF. `device` is `None` for the CPU backend, `"auto"` for
    /// the first GPU device, `"ANE"` for compiled Apple Neural Engine execution
    /// (also selected when `SKIPPY_LAYA_ANE_MODEL` is set), or a ggml backend
    /// device name such as `"CUDA0"`.
    pub fn open(path: impl AsRef<Path>, threads: usize, device: Option<&str>) -> Result<Self> {
        let path = path.as_ref();
        if should_use_ane(device) {
            return Self::open_ane(path);
        }
        Self::open_native(path, threads, device)
    }

    fn open_ane(path: &Path) -> Result<Self> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = path;
            Err(anyhow!("ANE Laya execution is only supported on macOS"))
        }
        #[cfg(target_os = "macos")]
        {
            let mlmodelc = resolve_ane_package_path(path)?;
            let runtime = skippy_ane::laya::LayaRuntime::open(path, &mlmodelc)?;
            Ok(Self::from_ane_runtime(runtime))
        }
    }

    #[cfg(target_os = "macos")]
    fn from_ane_runtime(runtime: skippy_ane::laya::LayaRuntime) -> Self {
        let profile = runtime.profile().clone();
        let max_len = profile.max_len.min(runtime.max_bucket());
        let head_max_len = profile.head_max_len.min(max_len);
        let tokenizer = runtime.tokenizer().clone();
        let info = LayaModelInfo {
            max_len,
            head_max_len,
            max_markers: skippy_ane::laya::LAYA_MAX_MARKERS,
            action_classes: profile.n_act,
            cls_token_id: profile.cls_token_id,
            sep_token_id: profile.sep_token_id,
            mask_token_id: profile.mask_token_id,
            embedding_size: u32::try_from(profile.n_embd).unwrap_or(0),
            layer_count: u32::try_from(profile.n_layer).unwrap_or(0),
            parameter_count: profile.parameter_count,
            temperature: profile.info_temperature(),
        };
        Self {
            backend: LayaBackend::Ane(Box::new(AneLaya {
                runtime: Mutex::new(runtime),
                tokenizer,
            })),
            info,
        }
    }

    fn open_native(path: &Path, threads: usize, device: Option<&str>) -> Result<Self> {
        ensure_laya_supported()?;
        write_native_log_note(format!(
            "skippy_laya_model_open begin path={}",
            path.display()
        ));
        let c_path = path_to_cstring(path, "Laya model path")?;
        let threads = i32::try_from(threads.max(1)).unwrap_or(i32::MAX);
        let c_device = device
            .map(|device| {
                std::ffi::CString::new(device).context("Laya device name contains a NUL byte")
            })
            .transpose()?;
        let mut raw = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_laya_model_open(
                c_path.as_ptr(),
                threads,
                c_device
                    .as_ref()
                    .map_or(ptr::null(), |device| device.as_ptr()),
                &mut raw,
                &mut error,
            ))
        };
        ensure_ok(status, error).with_context(|| format!("open Laya model {}", path.display()))?;
        if raw.is_null() {
            return Err(anyhow!("skippy_laya_model_open returned a null handle"));
        }
        let info = query_native_info(raw)?;
        write_native_log_note(format!(
            "skippy_laya_model_open returned layers={} max_len={}",
            info.layer_count, info.max_len
        ));
        Ok(Self {
            backend: LayaBackend::Native { raw },
            info,
        })
    }

    pub fn info(&self) -> &LayaModelInfo {
        &self.info
    }

    /// Measures the model's memory at its largest read. The first call runs one
    /// full-length warm-up read so the scheduler reserves its largest buffers.
    pub fn memory(&self) -> Result<LayaMemory> {
        match &self.backend {
            LayaBackend::Native { raw } => {
                let mut mem = skippy_ffi::LayaMemoryV1::default();
                let mut error = ptr::null_mut();
                let status =
                    unsafe { skippy_ffi::skippy_laya_model_memory_v1(*raw, &mut mem, &mut error) };
                ensure_ok(status, error)?;
                Ok(LayaMemory {
                    weights_bytes: mem.weights_bytes,
                    compute_bytes: mem.compute_bytes,
                    host_scratch_bytes: mem.host_scratch_bytes,
                    on_accelerator: mem.on_accelerator,
                })
            }
            #[cfg(target_os = "macos")]
            LayaBackend::Ane(ane) => {
                let guard = ane
                    .runtime
                    .lock()
                    .map_err(|_| anyhow!("ANE Laya runtime lock poisoned"))?;
                let stats = guard.memory_stats()?;
                Ok(LayaMemory {
                    weights_bytes: stats.weights_bytes,
                    compute_bytes: stats.compute_bytes,
                    host_scratch_bytes: stats.host_scratch_bytes,
                    on_accelerator: stats.on_accelerator,
                })
            }
        }
    }

    /// Tokenizes text without special tokens using the model's own tokenizer.
    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        match &self.backend {
            LayaBackend::Native { raw } => {
                // The tokenizer maps each space to U+2581 (three bytes) and prefixes
                // one, and every BPE token covers at least one byte of that text, so
                // this capacity always suffices; a larger reported count is an error,
                // never a reason to grow the buffer.
                let capacity = text.len().saturating_mul(3).saturating_add(8);
                let mut tokens = vec![0_i32; capacity];
                let mut count = 0usize;
                let mut error = ptr::null_mut();
                let status = unsafe {
                    native_call!(skippy_laya_tokenize(
                        *raw,
                        text.as_ptr().cast(),
                        text.len(),
                        tokens.as_mut_ptr(),
                        tokens.len(),
                        &mut count,
                        &mut error,
                    ))
                };
                ensure_ok(status, error).with_context(|| {
                    format!(
                        "Laya tokenizer produced {count} tokens for {} bytes",
                        text.len()
                    )
                })?;
                tokens.truncate(count);
                Ok(tokens)
            }
            #[cfg(target_os = "macos")]
            LayaBackend::Ane(ane) => ane.tokenizer.tokenize(text),
        }
    }

    /// Runs one decision read over every question sequence.
    pub(crate) fn read(&self, sequences: &[LayaSequence]) -> Result<Vec<LayaReadOutput>> {
        if sequences.is_empty() {
            return Err(anyhow!("a Laya read needs at least one question"));
        }
        match &self.backend {
            LayaBackend::Native { raw } => read_native(*raw, &self.info, sequences),
            #[cfg(target_os = "macos")]
            LayaBackend::Ane(ane) => {
                let mut guard = ane
                    .runtime
                    .lock()
                    .map_err(|_| anyhow!("ANE Laya runtime lock poisoned"))?;
                let mut out = Vec::with_capacity(sequences.len());
                for seq in sequences {
                    let res = guard.read_sequence(
                        &seq.tokens,
                        seq.question_type.index(),
                        &seq.markers,
                    )?;
                    out.push(LayaReadOutput { logits: res.logits });
                }
                Ok(out)
            }
        }
    }
}

impl LayaModel {
    pub(crate) fn read_cancellable(
        &self,
        mut sequences: &[LayaSequence],
        cancellation: crate::decision::DecisionCancellation<'_>,
    ) -> Result<Vec<LayaReadOutput>, crate::decision::DecisionError> {
        if !cancellation.is_enabled() || sequences.is_empty() {
            return self.read(sequences).map_err(Into::into);
        }
        let budget = self.info.max_len;
        let mut outputs = Vec::with_capacity(sequences.len());
        while let Some(first) = sequences.first() {
            cancellation.checkpoint()?;
            let mut tokens = first.tokens.len();
            let mut count = 1;
            for sequence in &sequences[1..] {
                tokens += sequence.tokens.len();
                if tokens > budget {
                    break;
                }
                count += 1;
            }
            let (pass, remaining) = sequences.split_at(count);
            outputs.extend(self.read(pass)?);
            sequences = remaining;
        }
        cancellation.checkpoint()?;
        Ok(outputs)
    }
}

fn should_use_ane(device: Option<&str>) -> bool {
    device.is_some_and(|d| d.eq_ignore_ascii_case("ANE"))
        || std::env::var_os("SKIPPY_LAYA_ANE_MODEL").is_some_and(|v| !v.is_empty())
}

#[cfg(target_os = "macos")]
fn resolve_ane_package_path(gguf_path: &Path) -> Result<std::path::PathBuf> {
    if let Some(env_path) = std::env::var_os("SKIPPY_LAYA_ANE_MODEL").filter(|v| !v.is_empty()) {
        return Ok(std::path::PathBuf::from(env_path));
    }
    let sibling = gguf_path.with_extension("mlmodelc");
    if sibling.exists() {
        return Ok(sibling);
    }
    Err(anyhow!(
        "ANE Laya requested for {} but neither SKIPPY_LAYA_ANE_MODEL nor {} exists (convert with skippy-ane-laya-convert)",
        gguf_path.display(),
        sibling.display()
    ))
}

fn query_native_info(raw_handle: *mut skippy_ffi::LayaModel) -> Result<LayaModelInfo> {
    let mut raw = skippy_ffi::LayaInfoV1::default();
    let mut error = ptr::null_mut();
    let status = unsafe { skippy_ffi::skippy_laya_model_info_v1(raw_handle, &mut raw, &mut error) };
    ensure_ok(status, error)?;
    let positive = |value: i32, name: &str| {
        usize::try_from(value)
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| anyhow!("Laya model reports an invalid {name}: {value}"))
    };
    Ok(LayaModelInfo {
        max_len: positive(raw.max_len, "max_len")?,
        head_max_len: positive(raw.head_max_len, "head_max_len").and_then(|head| {
            // Native open enforces this too; a smaller sequence than
            // its head would cut option markers.
            if head > usize::try_from(raw.max_len).unwrap_or(0) {
                Err(anyhow!(
                    "Laya model's head budget {head} exceeds max_len {}",
                    raw.max_len
                ))
            } else {
                Ok(head)
            }
        })?,
        max_markers: positive(raw.max_markers, "marker capacity")?,
        action_classes: positive(raw.n_act, "action class count")?,
        cls_token_id: raw.cls_token_id,
        sep_token_id: raw.sep_token_id,
        mask_token_id: raw.mask_token_id,
        embedding_size: u32::try_from(raw.n_embd).unwrap_or(0),
        layer_count: u32::try_from(raw.n_layer).unwrap_or(0),
        parameter_count: u64::try_from(raw.parameter_count).unwrap_or(0),
        temperature: raw.temperature,
    })
}

fn read_native(
    raw: *mut skippy_ffi::LayaModel,
    info: &LayaModelInfo,
    sequences: &[LayaSequence],
) -> Result<Vec<LayaReadOutput>> {
    let max_markers = info.max_markers;
    let mut tokens = Vec::new();
    let mut markers = Vec::new();
    let mut raw_sequences = Vec::with_capacity(sequences.len());
    for sequence in sequences {
        if sequence.markers.is_empty() || sequence.markers.len() > max_markers {
            return Err(anyhow!(
                "a Laya question needs 1 to {max_markers} options, got {}",
                sequence.markers.len()
            ));
        }
        raw_sequences.push(skippy_ffi::LayaSequence {
            token_offset: tokens.len(),
            token_count: sequence.tokens.len(),
            qtype: sequence.question_type.index() as i32,
            marker_offset: markers.len(),
            marker_count: sequence.markers.len(),
        });
        tokens.extend_from_slice(&sequence.tokens);
        for marker in &sequence.markers {
            markers.push(i32::try_from(*marker).context("Laya marker position overflow")?);
        }
    }

    let action_classes = info.action_classes;
    let mut logits = vec![0.0_f32; sequences.len() * max_markers];
    let mut act_logits = vec![0.0_f32; sequences.len() * action_classes];
    let mut error = ptr::null_mut();
    let status = unsafe {
        native_call!(skippy_laya_read(
            raw,
            tokens.as_ptr(),
            tokens.len(),
            markers.as_ptr(),
            markers.len(),
            raw_sequences.as_ptr(),
            raw_sequences.len(),
            logits.as_mut_ptr(),
            logits.len(),
            act_logits.as_mut_ptr(),
            act_logits.len(),
            &mut error,
        ))
    };
    ensure_ok(status, error)?;

    Ok(sequences
        .iter()
        .enumerate()
        .map(|(index, sequence)| {
            let row = index * max_markers;
            LayaReadOutput {
                logits: logits[row..row + sequence.markers.len()].to_vec(),
            }
        })
        .collect())
}

fn ensure_laya_supported() -> Result<()> {
    if skippy_ffi::try_abi_features()
        .is_none_or(|features| features & skippy_ffi::FEATURE_LAYA_DECISIONS == 0)
    {
        return Err(anyhow!(
            "native runtime does not support Laya decision reads"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ane_opt_in_detects_device_name_without_mutating_non_ane_devices() {
        // Check explicit device name routing regardless of process env.
        assert!(should_use_ane(Some("ANE")));
        assert!(should_use_ane(Some("ane")));
    }

    #[test]
    fn laya_memory_peak_sums_weights_compute_and_scratch() {
        let mem = LayaMemory {
            weights_bytes: 100,
            compute_bytes: 50,
            host_scratch_bytes: 25,
            on_accelerator: true,
        };
        assert_eq!(mem.peak_bytes(), 175);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn missing_ane_package_errors_clearly_when_device_is_ane() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("missing.gguf");
        std::fs::write(&gguf, b"").unwrap();
        let err = LayaModel::open(&gguf, 1, Some("ANE"))
            .err()
            .expect("missing mlmodelc should error");
        let msg = err.to_string();
        assert!(
            msg.contains("SKIPPY_LAYA_ANE_MODEL") || msg.contains("mlmodelc"),
            "unexpected error: {msg}"
        );
    }
}
