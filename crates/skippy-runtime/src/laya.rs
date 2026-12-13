use std::path::Path;
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, anyhow};

use crate::logging::write_native_log_note;
use crate::native_timing::timed;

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

    fn as_native(self) -> skippy::LayaQuestionType {
        match self {
            Self::Choice => skippy::LayaQuestionType::Choice,
            Self::Score => skippy::LayaQuestionType::Score,
            Self::Noul => skippy::LayaQuestionType::Noul,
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
    pub temperature: [f32; skippy::LAYA_QTYPE_COUNT],
}

impl TryFrom<&skippy::LayaModelInfo> for LayaModelInfo {
    type Error = anyhow::Error;

    fn try_from(info: &skippy::LayaModelInfo) -> Result<Self> {
        let positive = |value: usize, name: &str| {
            if value == 0 {
                Err(anyhow!("Laya model reports an invalid {name}: {value}"))
            } else {
                Ok(value)
            }
        };
        let max_len = positive(info.max_len, "max_len")?;
        let head_max_len = positive(info.head_max_len, "head_max_len").and_then(|head| {
            if head > max_len {
                Err(anyhow!(
                    "Laya model's head budget {head} exceeds max_len {max_len}"
                ))
            } else {
                Ok(head)
            }
        })?;
        Ok(Self {
            max_len,
            head_max_len,
            max_markers: positive(info.max_markers, "marker capacity")?,
            action_classes: positive(info.action_classes, "action class count")?,
            cls_token_id: info.cls_token_id,
            sep_token_id: info.sep_token_id,
            mask_token_id: info.mask_token_id,
            embedding_size: info.embedding_size,
            layer_count: info.layer_count,
            parameter_count: info.parameter_count,
            temperature: info.temperature,
        })
    }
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

/// A loaded Laya decision model (encoder + typed decision head).
///
/// Laya does not load through `skippy_model_open`: it owns its GGUF,
/// tokenizer, and execution context, and it only serves decision reads.
pub struct LayaModel {
    inner: Mutex<skippy::LayaModel>,
    info: LayaModelInfo,
}

impl LayaModel {
    /// Opens a Laya GGUF. `device` is `None` for the CPU backend, `"auto"` for
    /// the first GPU device, or a ggml backend device name such as `"CUDA0"`.
    pub fn open(path: impl AsRef<Path>, threads: usize, device: Option<&str>) -> Result<Self> {
        ensure_laya_supported()?;
        let path = path.as_ref();
        write_native_log_note(format!(
            "skippy::LayaModel::open begin path={}",
            path.display()
        ));
        let threads = i32::try_from(threads.max(1)).unwrap_or(i32::MAX);
        let inner = timed("skippy::laya_model_open", || {
            skippy::LayaModel::open(path, threads, device)
        })
        .with_context(|| format!("open Laya model {}", path.display()))?;
        let info = LayaModelInfo::try_from(inner.info())?;
        write_native_log_note(format!(
            "skippy::LayaModel::open returned layers={} max_len={}",
            info.layer_count, info.max_len
        ));
        Ok(Self {
            inner: Mutex::new(inner),
            info,
        })
    }

    pub fn info(&self) -> &LayaModelInfo {
        &self.info
    }

    /// Measures the model's memory at its largest read. The first call runs one
    /// full-length warm-up read so the scheduler reserves its largest buffers.
    pub fn memory(&self) -> Result<LayaMemory> {
        let measured = timed("skippy::laya_model_memory", || {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .memory()
        })?;
        Ok(LayaMemory {
            weights_bytes: measured.weights_bytes,
            compute_bytes: measured.compute_bytes,
            host_scratch_bytes: measured.host_scratch_bytes,
            on_accelerator: measured.on_accelerator,
        })
    }

    /// Tokenizes text without special tokens using the model's own tokenizer.
    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        timed("skippy::laya_tokenize", || {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .tokenize(text)
        })
        .map_err(anyhow::Error::from)
    }

    /// Runs one decision read over every question sequence.
    pub(crate) fn read(&self, sequences: &[LayaSequence]) -> Result<Vec<LayaReadOutput>> {
        if sequences.is_empty() {
            return Err(anyhow!("a Laya read needs at least one question"));
        }
        let max_markers = self.info.max_markers;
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
            raw_sequences.push(skippy::LayaSequence {
                token_offset: tokens.len(),
                token_count: sequence.tokens.len(),
                qtype: sequence.question_type.as_native(),
                marker_offset: markers.len(),
                marker_count: sequence.markers.len(),
            });
            tokens.extend_from_slice(&sequence.tokens);
            for marker in &sequence.markers {
                markers.push(i32::try_from(*marker).context("Laya marker position overflow")?);
            }
        }

        let output = timed("skippy::laya_read", || {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .read(&tokens, &markers, &raw_sequences)
        })?;

        Ok(sequences
            .iter()
            .enumerate()
            .map(|(index, sequence)| {
                let row = index * max_markers;
                LayaReadOutput {
                    logits: output.logits[row..row + sequence.markers.len()].to_vec(),
                }
            })
            .collect())
    }
}

fn ensure_laya_supported() -> Result<()> {
    if !skippy::laya_supported() {
        return Err(anyhow!(
            "native runtime does not support Laya decision reads"
        ));
    }
    Ok(())
}
