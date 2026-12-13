//! Native handle for a Clef decision model (`skippy::ClefModel`).
//!
//! The native side renders the `systemone` template, tokenizes the prompt
//! pieces with their decision order, and scores every option in one pass.
//! This wrapper owns the handle, its metadata, and the raw-score read.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result, anyhow};

use crate::logging::write_native_log_note;
use crate::native_timing::timed;

#[derive(Debug, Clone, PartialEq)]
pub struct ClefModelInfo {
    pub context_tokens: usize,
    pub embedding_size: usize,
    pub layer_count: usize,
    pub vocab_size: usize,
    pub parameter_count: u64,
    pub model_bytes: u64,
    pub decision_type: String,
    /// `<arch>.decision.*` metadata as `(key suffix, value)` in GGUF order.
    pub decision_metadata: Vec<(String, String)>,
}

impl From<&skippy::ClefModelInfo> for ClefModelInfo {
    fn from(info: &skippy::ClefModelInfo) -> Self {
        Self {
            context_tokens: usize::try_from(info.context_tokens).unwrap_or(usize::MAX),
            embedding_size: usize::try_from(info.embedding_size).unwrap_or(usize::MAX),
            layer_count: usize::try_from(info.layer_count).unwrap_or(usize::MAX),
            vocab_size: usize::try_from(info.vocab_size).unwrap_or(usize::MAX),
            parameter_count: info.parameter_count,
            model_bytes: info.model_bytes,
            decision_type: info.decision_type.clone(),
            decision_metadata: info
                .decision_metadata
                .iter()
                .map(|entry| (entry.key.clone(), entry.value.clone()))
                .collect(),
        }
    }
}

pub struct ClefModel {
    inner: Mutex<skippy::ClefModel>,
    info: ClefModelInfo,
}

impl ClefModel {
    /// Opens a Clef GGUF with a single-batch context of `context_tokens`.
    pub fn open(
        path: impl AsRef<Path>,
        context_tokens: usize,
        threads: usize,
        gpu_layers: Option<usize>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let path_str = path
            .to_str()
            .ok_or_else(|| anyhow!("Clef model path {} is not valid UTF-8", path.display()))?;
        write_native_log_note(format!(
            "skippy::ClefModel::open begin path={} n_ctx={context_tokens}",
            path.display()
        ));
        let context_tokens_u32 = u32::try_from(context_tokens.max(1)).unwrap_or(i32::MAX as u32);
        let threads_i32 = i32::try_from(threads.max(1)).unwrap_or(i32::MAX);
        let gpu_layers_i32 = gpu_layers.map(|layers| i32::try_from(layers).unwrap_or(i32::MAX));
        let inner = timed("skippy::clef_model_open", || {
            skippy::ClefModel::open(path_str, context_tokens_u32, threads_i32, gpu_layers_i32)
        })
        .with_context(|| format!("open Clef model {}", path.display()))?;
        let info = ClefModelInfo::from(inner.info());
        write_native_log_note(format!(
            "skippy::ClefModel::open returned layers={} n_ctx={} metadata={}",
            info.layer_count,
            info.context_tokens,
            info.decision_metadata.len()
        ));
        Ok(Self {
            inner: Mutex::new(inner),
            info,
        })
    }

    pub fn info(&self) -> &ClefModelInfo {
        &self.info
    }

    /// Plans the prompt of a request JSON: `(token ids, decision orders)`.
    pub fn plan(&self, request_json: &str) -> Result<(Vec<i32>, Vec<i32>)> {
        let plan = timed("skippy::clef_plan", || {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .plan(request_json)
        })
        .context("plan Clef prompt")?;
        let tokens = plan.tokens.into_iter().map(|token| token.0).collect();
        let orders = plan.orders.into_iter().map(|order| order.repr).collect();
        Ok((tokens, orders))
    }

    /// Plans and scores `option_count` options of a request JSON while holding
    /// the Clef lane across the entire decision request.
    pub fn plan_and_read(
        &self,
        request_json: &str,
        option_count: usize,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let plan =
            timed("skippy::clef_plan", || inner.plan(request_json)).context("plan Clef prompt")?;
        let scores = timed("skippy::clef_read", || inner.read(request_json))
            .context("read Clef decision")?;
        if scores.len() != option_count {
            return Err(anyhow!(
                "Clef read returned {} scores for {option_count} options",
                scores.len()
            ));
        }
        let tokens = plan.tokens.into_iter().map(|token| token.0).collect();
        Ok((tokens, scores))
    }

    /// Scores `option_count` options of a request JSON in prompt order.
    pub fn read(&self, request_json: &str, option_count: usize) -> Result<Vec<f32>> {
        let scores = timed("skippy::clef_read", || {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .read(request_json)
        })
        .context("read Clef decision")?;
        if scores.len() != option_count {
            return Err(anyhow!(
                "Clef read returned {} scores for {option_count} options",
                scores.len()
            ));
        }
        Ok(scores)
    }
}
