//! Stateful draft execution and lane state for a compiled DFlash profile.

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "ane-scheduler")]
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use memmap2::Mmap;
use serde::Deserialize;
#[cfg(feature = "ane-scheduler")]
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneCostUnits, AneGrant, AneModelKey, AnePriority, AneRequest, AneScheduler,
    AneWorkload,
};

use super::gguf_rows::{GgufOutputHeadProjector, GgufRowMatrix, OutputHeadProjector};
use super::profile::DFlashProfile;

#[path = "coreml.rs"]
mod coreml;

use coreml::{CoreMlDraft, OutputKind, PredictOutput, ProposeBucketSpec};

struct FeatureRow {
    position: i32,
    values: Vec<u16>,
}

struct Lane {
    pending: VecDeque<FeatureRow>,
    slots: Vec<Option<i32>>,
    generation: u64,
}

/// Draft tokens returned by ANE DFlash and any lazy pre-propose ingest duration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AneProposal {
    pub tokens: Vec<i32>,
    pub ingest_elapsed: Duration,
}

#[derive(Deserialize)]
struct ProposeBucketMeta {
    function: String,
    rows: usize,
}

#[derive(Deserialize)]
struct PackageMetadata {
    format_version: u32,
    draft_sha256: String,
    #[serde(default)]
    target_sha256: Option<String>,
    #[serde(default)]
    target_fingerprint: Option<String>,
    #[serde(default)]
    embeddings_sha256: Option<String>,
    #[serde(default)]
    body_only: bool,
    context: usize,
    rows: usize,
    #[serde(default)]
    propose_buckets: Vec<ProposeBucketMeta>,
    #[serde(default)]
    ingest_rows: Option<usize>,
    token_output: bool,
    taps: Vec<u32>,
    profile: DFlashProfile,
}

enum EmbeddingTable {
    MmapF16 {
        mmap: Mmap,
        vocabulary: usize,
        width: usize,
    },
    Gguf(GgufRowMatrix),
}

impl EmbeddingTable {
    fn open(path: &Path, vocabulary: usize, width: usize) -> Result<Self> {
        let expected_bytes = vocabulary
            .checked_mul(width)
            .and_then(|elements| elements.checked_mul(2))
            .context("ANE target embeddings size overflow")?;
        let expected_u64 = u64::try_from(expected_bytes).context("embeddings size exceeds u64")?;
        let file = File::open(path)
            .with_context(|| format!("open ANE target embeddings {}", path.display()))?;
        if file.metadata()?.len() != expected_u64 {
            bail!("ANE target embeddings have the wrong size");
        }
        // SAFETY: the embeddings table is read-only after conversion and its
        // exact byte length is verified against `vocabulary * width * 2`.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap ANE target embeddings {}", path.display()))?;
        if mmap.len() != expected_bytes {
            bail!("ANE target embeddings have the wrong size");
        }
        Ok(Self::MmapF16 {
            mmap,
            vocabulary,
            width,
        })
    }

    fn open_gguf(
        draft_path: &Path,
        target_path: &Path,
        vocabulary: usize,
        width: usize,
        scale: f32,
    ) -> Result<Self> {
        Ok(Self::Gguf(GgufRowMatrix::open_from_pair(
            draft_path,
            target_path,
            &["token_embd.weight"],
            vocabulary,
            width,
            scale,
        )?))
    }

    fn read_into(&self, token: i32, dst: &mut [u16]) -> Result<()> {
        match self {
            Self::MmapF16 {
                mmap,
                vocabulary,
                width,
            } => {
                if dst.len() != *width {
                    bail!("ANE DFlash anchor buffer length mismatch");
                }
                let token = usize::try_from(token)
                    .ok()
                    .filter(|&token| token < *vocabulary)
                    .ok_or_else(|| anyhow!("ANE DFlash anchor token {token} is invalid"))?;
                let row_bytes = *width * 2;
                let start = token
                    .checked_mul(row_bytes)
                    .context("ANE DFlash embedding offset overflow")?;
                let end = start
                    .checked_add(row_bytes)
                    .context("ANE DFlash embedding range overflow")?;
                let bytes = mmap
                    .get(start..end)
                    .context("ANE DFlash embedding slice out of bounds")?;
                for (slot, chunk) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *slot = u16::from_le_bytes(*chunk);
                }
                Ok(())
            }
            Self::Gguf(matrix) => {
                let row = usize::try_from(token)
                    .map_err(|_| anyhow!("ANE DFlash anchor token {token} is invalid"))?;
                matrix.read_row_fp16_bits(row, dst)
            }
        }
    }
}

struct IngestScratchBuffers {
    rows: usize,
    features: Vec<u16>,
    write: Vec<u16>,
    ctx_positions: Vec<i32>,
    ctx_cos: Vec<u16>,
    ctx_sin: Vec<u16>,
}

impl IngestScratchBuffers {
    fn new(context: usize, ingest_rows: usize, profile: &DFlashProfile) -> Result<Self> {
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        Ok(Self {
            rows: ingest_rows,
            features: vec![0u16; feature_width * ingest_rows],
            write: vec![0u16; ingest_rows * context],
            ctx_positions: vec![0i32; ingest_rows],
            ctx_cos: vec![0u16; ingest_rows * profile.rotary_width],
            ctx_sin: vec![0u16; ingest_rows * profile.rotary_width],
        })
    }
}

struct ProposeScratchBuffers {
    rows: usize,
    features: Vec<u16>,
    write: Vec<u16>,
    ctx_positions: Vec<i32>,
    query_positions: Vec<i32>,
    ctx_cos: Vec<u16>,
    ctx_sin: Vec<u16>,
    q_cos: Vec<u16>,
    q_sin: Vec<u16>,
    mask: Vec<u16>,
}

impl ProposeScratchBuffers {
    fn new(context: usize, rows: usize, profile: &DFlashProfile) -> Result<Self> {
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        Ok(Self {
            rows,
            features: vec![0u16; feature_width * rows],
            write: vec![0u16; rows * context],
            ctx_positions: vec![0i32; rows],
            query_positions: vec![0i32; rows],
            ctx_cos: vec![0u16; rows * profile.rotary_width],
            ctx_sin: vec![0u16; rows * profile.rotary_width],
            q_cos: vec![0u16; rows * profile.rotary_width],
            q_sin: vec![0u16; rows * profile.rotary_width],
            mask: vec![f16::MIN.to_bits(); rows * (context + rows)],
        })
    }
}

struct ScratchBuffers {
    anchor: Vec<u16>,
    slots: Vec<Option<i32>>,
    propose: Vec<ProposeScratchBuffers>,
    ingest: Option<IngestScratchBuffers>,
}

impl ScratchBuffers {
    fn new(
        context: usize,
        bucket_rows: &[usize],
        ingest_rows: Option<usize>,
        profile: &DFlashProfile,
    ) -> Result<Self> {
        let propose = bucket_rows
            .iter()
            .map(|&rows| ProposeScratchBuffers::new(context, rows, profile))
            .collect::<Result<Vec<_>>>()?;
        let ingest = ingest_rows
            .map(|n| IngestScratchBuffers::new(context, n, profile))
            .transpose()?;
        Ok(Self {
            anchor: vec![0u16; profile.width],
            slots: vec![None; context],
            propose,
            ingest,
        })
    }
}

/// One compiled model and one independent Core ML state per Skippy lane.
pub struct AneDraft {
    coreml: CoreMlDraft,
    embeddings: EmbeddingTable,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    #[cfg(feature = "ane-scheduler")]
    scheduler: Arc<AneScheduler>,
    #[cfg(feature = "ane-scheduler")]
    model_key: AneModelKey,
    #[cfg(feature = "ane-scheduler")]
    cost_units: AneCostUnits,
    #[cfg(feature = "ane-scheduler")]
    resident_warm: bool,
    scratch: ScratchBuffers,
    #[cfg(feature = "conversion")]
    _package_dir: Option<tempfile::TempDir>,
    context: usize,
    profile: DFlashProfile,
    max_proposals: usize,
    lanes: Vec<Lane>,
}

// SAFETY: `AneDraft` exclusively owns its Core ML model, per-lane states, and
// reusable I/O buffers; callers access it through `&mut self` (or `Mutex<AneDraft>`).
unsafe impl Send for AneDraft {}

/// Local GGUF pair and Core ML graph dimensions for load-time conversion.
#[cfg(feature = "conversion")]
pub struct PairedGguf<'a> {
    pub draft: &'a Path,
    pub target: &'a Path,
    pub context: usize,
    pub rows: usize,
}

impl AneDraft {
    /// Converts one paired GGUF into a private package and loads it on ANE.
    #[cfg(feature = "conversion")]
    pub fn from_pair(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
    ) -> Result<Self> {
        Self::from_pair_inner(
            lanes,
            n_vocab,
            mask_token,
            pair,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Converts one paired GGUF into a private package and schedules its ANE
    /// predictions through `scheduler`.
    #[cfg(all(feature = "conversion", feature = "ane-scheduler"))]
    pub fn from_pair_with_scheduler(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::from_pair_inner(lanes, n_vocab, mask_token, pair, scheduler)
    }

    #[cfg(feature = "conversion")]
    fn from_pair_inner(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let package_dir = tempfile::tempdir().context("create ANE draft package directory")?;
        let model = package_dir.path().join("draft.mlmodelc");
        super::conversion::convert(&super::conversion::ConversionOptions {
            draft: pair.draft.to_path_buf(),
            target: pair.target.to_path_buf(),
            out: model.clone(),
            embeddings_out: None,
            context: pair.context,
            rows: pair.rows,
            extra_propose_rows: Vec::new(),
            head_mode: crate::DFlashHeadMode::Baked(crate::WeightQuant::Int8PerChannel),
            body_quant: crate::WeightQuant::Int8PerChannel,
            keep_package: false,
        })?;
        let mut draft = Self::open_with_options(
            &model,
            None,
            lanes,
            n_vocab,
            mask_token,
            Some(pair.draft),
            pair.target,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )?;
        draft._package_dir = Some(package_dir);
        Ok(draft)
    }

    pub fn from_env(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
    ) -> Result<Option<Self>> {
        Self::from_env_inner(
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn from_env_with_scheduler(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Option<Self>> {
        Self::from_env_inner(
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            scheduler,
        )
    }

    fn from_env_inner(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Option<Self>> {
        let Some(model) = std::env::var_os("SKIPPY_DFLASH_ANE_MODEL") else {
            return Ok(None);
        };
        let embeddings = std::env::var_os("SKIPPY_DFLASH_ANE_EMBEDDINGS");
        Self::open_with_options(
            Path::new(&model),
            embeddings.as_deref().map(Path::new),
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )
        .map(Some)
    }

    /// Opens a pre-compiled `.mlmodelc` package directly with optional
    /// external embeddings and optional draft GGUF verification.
    pub fn from_compiled(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Opens a pre-compiled `.mlmodelc` package directly and schedules its
    /// ANE predictions through `scheduler`.
    #[cfg(feature = "ane-scheduler")]
    #[expect(
        clippy::too_many_arguments,
        reason = "standalone Core ML loading takes model, optional embeddings, and verification paths"
    )]
    pub fn from_compiled_with_scheduler(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            scheduler,
        )
    }

    #[cfg_attr(
        feature = "ane-scheduler",
        expect(
            clippy::too_many_arguments,
            reason = "paired GGUF verification requires model, optional embeddings, and source paths"
        )
    )]
    fn open_with_options(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let metadata_path = Path::new(&model).with_extension("json");
        let metadata: PackageMetadata = serde_json::from_slice(
            &std::fs::read(&metadata_path)
                .with_context(|| format!("read ANE draft metadata {}", metadata_path.display()))?,
        )
        .with_context(|| format!("parse ANE draft metadata {}", metadata_path.display()))?;
        if !matches!(metadata.format_version, 2..=4) {
            bail!("ANE DFlash package format is incompatible with this runtime");
        }
        let context = metadata.context;
        let rows = metadata.rows;
        let mut bucket_specs: Vec<ProposeBucketSpec> = if metadata.propose_buckets.is_empty() {
            vec![ProposeBucketSpec {
                function: None,
                rows,
            }]
        } else {
            metadata
                .propose_buckets
                .into_iter()
                .map(|b| ProposeBucketSpec {
                    function: Some(b.function),
                    rows: b.rows,
                })
                .collect()
        };
        bucket_specs.sort_by_key(|b| b.rows);
        #[cfg(feature = "ane-scheduler")]
        let max_bucket_rows = bucket_specs
            .last()
            .map(|b| b.rows)
            .context("ANE DFlash package defines no propose buckets")?;
        if bucket_specs.is_empty() {
            bail!("ANE DFlash package defines no propose buckets");
        }
        let ingest_rows = metadata.ingest_rows.filter(|&n| n > rows && n <= context);
        let profile = metadata.profile;
        if n_vocab != profile.vocabulary
            || mask_token.is_some_and(|m| usize::try_from(m).ok() != Some(profile.mask_token))
            || bucket_specs.iter().any(|b| b.rows < 2 || context < b.rows)
            || lanes == 0
        {
            bail!("ANE DFlash package dimensions do not match the loaded draft");
        }
        if metadata.body_only == metadata.token_output {
            bail!("ANE DFlash package metadata has conflicting body_only and token_output flags");
        }
        if metadata.taps != profile.target_layers {
            bail!("ANE DFlash package metadata does not match the paired draft graph");
        }
        let draft_for_lookup = if let Some(draft) =
            draft_path.filter(|p| p.extension().is_none_or(|e| e != "mlmodelc"))
        {
            if crate::sha256_file(draft)? != metadata.draft_sha256 {
                bail!("ANE DFlash package was generated from a different draft GGUF");
            }
            draft
        } else {
            target_path
        };
        if let Some(expected_fp) = metadata.target_fingerprint.as_deref() {
            if crate::gguf_structural_fingerprint(target_path)? != expected_fp {
                bail!("ANE DFlash package was generated from a different target GGUF");
            }
        } else if let Some(expected_sha) = metadata.target_sha256.as_deref() {
            if crate::sha256_file(target_path)? != expected_sha {
                bail!("ANE DFlash package was generated from a different target GGUF");
            }
        } else {
            bail!("ANE DFlash package metadata lacks target integrity checksum");
        }
        let embeddings = match metadata.embeddings_sha256.as_deref() {
            Some(expected_sha) => {
                let path = embeddings_path.context(
                    "SKIPPY_DFLASH_ANE_EMBEDDINGS must name the paired target embeddings",
                )?;
                if crate::sha256_file(path)? != expected_sha {
                    bail!("ANE DFlash target embeddings do not match the package metadata");
                }
                EmbeddingTable::open(path, profile.vocabulary, profile.width)?
            }
            None => EmbeddingTable::open_gguf(
                draft_for_lookup,
                target_path,
                profile.vocabulary,
                profile.width,
                profile.embedding_scale,
            )?,
        };
        let output_kind = if metadata.body_only {
            OutputKind::HiddenStates
        } else {
            OutputKind::Tokens
        };
        let output_projector: Option<Arc<dyn OutputHeadProjector>> = if metadata.body_only {
            Some(Arc::new(GgufOutputHeadProjector::from_pair_paths(
                draft_for_lookup,
                target_path,
                profile.vocabulary,
                profile.width,
            )?))
        } else {
            None
        };
        let coreml = CoreMlDraft::open(
            model,
            lanes,
            context,
            &bucket_specs,
            ingest_rows,
            output_kind,
            &profile,
        )?;
        let bucket_rows = coreml.bucket_rows();
        let scratch = ScratchBuffers::new(context, &bucket_rows, ingest_rows, &profile)?;
        let max_proposals = coreml.max_proposals();
        #[cfg(feature = "ane-scheduler")]
        let model_key = AneModelKey::from_name(&format!(
            "dflash-l{}-w{}-c{}-r{}",
            profile.layers(),
            profile.width,
            context,
            max_bucket_rows
        ));
        Ok(Self {
            coreml,
            embeddings,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::new((max_bucket_rows as f64 / 4.0).clamp(0.5, 16.0))
                .unwrap_or(AneCostUnits::ONE),
            #[cfg(feature = "ane-scheduler")]
            resident_warm: false,
            scratch,
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context,
            profile,
            max_proposals,
            lanes: (0..lanes)
                .map(|_| Lane {
                    pending: VecDeque::new(),
                    slots: vec![None; context],
                    generation: 0,
                })
                .collect(),
        })
    }

    pub fn max_proposals(&self) -> usize {
        self.max_proposals
    }

    pub fn profile(&self) -> &DFlashProfile {
        &self.profile
    }

    pub fn is_body_only(&self) -> bool {
        self.output_projector.is_some()
    }

    /// Replaces the output head projector used by `body_only` packages (for instance,
    /// with a Metal `llama.cpp` target `output.weight` projector).
    pub fn set_output_projector(&mut self, projector: Arc<dyn OutputHeadProjector>) {
        self.output_projector = Some(projector);
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn scheduler(&self) -> &Arc<AneScheduler> {
        &self.scheduler
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn ane_request(&self) -> AneRequest {
        AneRequest::new(self.model_key, AneWorkload::CoreMlGraph)
            .with_priority(AnePriority::Interactive)
            .with_units(self.cost_units)
            .with_exclusive_model(true)
            .with_cpu_fallback(false)
            .with_resident_warm(self.resident_warm)
    }

    pub fn lane_generation(&self, seq_id: i32) -> Result<u64> {
        let lane = self.lane_index(seq_id)?;
        Ok(self.lanes[lane].generation)
    }

    fn lane_index(&self, seq_id: i32) -> Result<usize> {
        usize::try_from(seq_id)
            .ok()
            .filter(|&index| index < self.lanes.len())
            .ok_or_else(|| anyhow!("ANE DFlash lane {seq_id} is invalid"))
    }

    pub fn ingest(&mut self, seq_id: i32, features: &[f32], positions: &[i32]) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        let width = self
            .profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        let lane = self.lane_index(seq_id)?;
        buffer_pending_rows(
            &mut self.lanes[lane].pending,
            self.context,
            width,
            features,
            positions,
        )
    }

    pub fn propose(
        &mut self,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Vec<i32>> {
        self.validate_propose_args(anchor_position, max_tokens)?;
        let _ = self.lane_index(seq_id)?;
        #[cfg(feature = "ane-scheduler")]
        {
            let grant = schedule_ane_grant(&self.scheduler, self.ane_request(), None)?;
            self.propose_with_grant(grant, None, seq_id, anchor_position, anchor, max_tokens)?
                .map(|proposal| proposal.tokens)
                .context("ANE DFlash lane state changed during proposal")
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            self.propose_direct(None, seq_id, anchor_position, anchor, max_tokens)?
                .map(|proposal| proposal.tokens)
                .context("ANE DFlash lane state changed during proposal")
        }
    }

    /// Execute a proposal directly on Core ML without acquiring an
    /// `AneScheduler` slot. Returns `Ok(None)` without mutating Core ML state
    /// when `expected_generation` no longer matches the lane.
    pub fn propose_direct(
        &mut self,
        expected_generation: Option<u64>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<AneProposal>> {
        self.propose_inner(
            expected_generation,
            seq_id,
            anchor_position,
            anchor,
            max_tokens,
            || {},
        )
    }

    /// Execute a proposal using a pre-acquired `AneGrant` so callers can
    /// acquire scheduler capacity without holding outer runtime or draft locks.
    /// Returns `Ok(None)` without mutating Core ML state when `expected_generation`
    /// no longer matches the lane.
    #[cfg(feature = "ane-scheduler")]
    pub fn propose_with_grant(
        &mut self,
        grant: AneGrant,
        expected_generation: Option<u64>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<AneProposal>> {
        self.propose_inner(
            expected_generation,
            seq_id,
            anchor_position,
            anchor,
            max_tokens,
            move || drop(grant),
        )
    }

    fn propose_inner(
        &mut self,
        expected_generation: Option<u64>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
        after_predict: impl FnOnce(),
    ) -> Result<Option<AneProposal>> {
        self.validate_propose_args(anchor_position, max_tokens)?;
        let lane = self.lane_index(seq_id)?;
        if expected_generation.is_some_and(|expected| self.lanes[lane].generation != expected) {
            return Ok(None);
        }
        let bucket_index = self.coreml.bucket_index_for(max_tokens);
        let bucket_rows = self.scratch.propose[bucket_index].rows;
        let ingest_elapsed = if self.lanes[lane].pending.len() > bucket_rows {
            let started = Instant::now();
            crate::trace_span("ane.dflash.ingest", || -> Result<()> {
                if let Some(chunk_rows) = self.scratch.ingest.as_ref().map(|ing| ing.rows) {
                    while self.lanes[lane].pending.len() > bucket_rows {
                        let take = self.lanes[lane].pending.len().min(chunk_rows);
                        let chunk: Vec<FeatureRow> =
                            self.lanes[lane].pending.drain(..take).collect();
                        self.run_ingest_chunk(lane, &chunk)?;
                    }
                } else {
                    while self.lanes[lane].pending.len() > bucket_rows {
                        let chunk: Vec<FeatureRow> =
                            self.lanes[lane].pending.drain(..bucket_rows).collect();
                        let after = chunk.last().expect("nonempty chunk").position + 1;
                        self.run_predict(
                            lane,
                            bucket_index,
                            after,
                            self.profile.mask_token as i32,
                            &chunk,
                        )?;
                    }
                }
                Ok(())
            })?;
            started.elapsed()
        } else {
            Duration::ZERO
        };
        let rows: Vec<FeatureRow> = std::mem::take(&mut self.lanes[lane].pending)
            .into_iter()
            .collect();
        let outcome = self.run_predict(lane, bucket_index, anchor_position, anchor, &rows);
        // Drop the caller-supplied grant immediately after the final Core ML
        // dispatch so observed duration covers only the serialized work.
        after_predict();
        let mut tokens = outcome?;
        tokens.truncate(max_tokens);
        if tokens
            .iter()
            .any(|&token| token < 0 || token as usize >= self.profile.vocabulary)
        {
            bail!("ANE DFlash returned a token outside the target vocabulary");
        }
        Ok(Some(AneProposal {
            tokens,
            ingest_elapsed,
        }))
    }

    fn validate_propose_args(&self, anchor_position: i32, max_tokens: usize) -> Result<()> {
        if max_tokens > self.max_proposals {
            bail!("ANE DFlash proposal count exceeds the compiled block width");
        }
        if anchor_position < 0 {
            bail!("ANE DFlash anchor position is negative");
        }
        Ok(())
    }

    fn run_ingest_chunk(&mut self, lane: usize, rows: &[FeatureRow]) -> Result<()> {
        let context = self.context;
        let rotary_width = self.profile.rotary_width;
        let rope_base = self.profile.rope_base;
        crate::trace_span("ane.dflash.host_prep", || -> Result<()> {
            let ingest = self
                .scratch
                .ingest
                .as_mut()
                .context("ANE DFlash ingest scratch missing")?;
            self.scratch.slots.copy_from_slice(&self.lanes[lane].slots);
            prepare_context_inputs(
                rows,
                context,
                ingest.rows,
                rotary_width,
                rope_base,
                &mut self.scratch.slots,
                &mut ingest.features,
                &mut ingest.write,
                &mut ingest.ctx_positions,
                &mut ingest.ctx_cos,
                &mut ingest.ctx_sin,
            )
        })?;
        crate::trace_span("ane.dflash.coreml_predict", || {
            let ingest = self
                .scratch
                .ingest
                .as_ref()
                .context("ANE DFlash ingest scratch missing")?;
            self.coreml.predict_ingest(
                lane,
                &ingest.features,
                &ingest.write,
                &ingest.ctx_cos,
                &ingest.ctx_sin,
            )
        })?;
        self.lanes[lane].slots.copy_from_slice(&self.scratch.slots);
        Ok(())
    }

    fn run_predict(
        &mut self,
        lane: usize,
        bucket_index: usize,
        anchor_position: i32,
        anchor: i32,
        rows: &[FeatureRow],
    ) -> Result<Vec<i32>> {
        let context = self.context;
        let block_rows = self.scratch.propose[bucket_index].rows;
        crate::trace_span("ane.dflash.host_prep", || -> Result<()> {
            let propose = &mut self.scratch.propose[bucket_index];
            self.scratch.slots.copy_from_slice(&self.lanes[lane].slots);
            prepare_context_inputs(
                rows,
                context,
                block_rows,
                self.profile.rotary_width,
                self.profile.rope_base,
                &mut self.scratch.slots,
                &mut propose.features,
                &mut propose.write,
                &mut propose.ctx_positions,
                &mut propose.ctx_cos,
                &mut propose.ctx_sin,
            )?;
            for (index, slot) in propose.query_positions.iter_mut().enumerate() {
                *slot = anchor_position + index as i32;
            }
            rope_into(
                &propose.query_positions,
                self.profile.rotary_width,
                self.profile.rope_base,
                &mut propose.q_cos,
                &mut propose.q_sin,
            );
            propose.mask.fill(f16::MIN.to_bits());
            for row in 0..block_rows {
                let offset = row * (context + block_rows);
                for (slot, position) in self.scratch.slots.iter().enumerate() {
                    if position.is_some_and(|position| {
                        position < anchor_position && position >= anchor_position - context as i32
                    }) {
                        propose.mask[offset + slot] = f16::ZERO.to_bits();
                    }
                }
                let visible = if self.profile.causal {
                    row + 1
                } else {
                    block_rows
                };
                propose.mask[offset + context..offset + context + visible]
                    .fill(f16::ZERO.to_bits());
            }
            Ok(())
        })?;
        crate::trace_span("ane.dflash.embed_read", || {
            self.embeddings.read_into(anchor, &mut self.scratch.anchor)
        })?;
        let predicted = crate::trace_span("ane.dflash.coreml_predict", || {
            let propose = &self.scratch.propose[bucket_index];
            self.coreml.predict(
                lane,
                bucket_index,
                &propose.features,
                &propose.write,
                &propose.ctx_cos,
                &propose.ctx_sin,
                &self.scratch.anchor,
                &propose.q_cos,
                &propose.q_sin,
                &propose.mask,
            )
        })?;
        let tokens = match predicted {
            PredictOutput::Tokens(tokens) => tokens,
            PredictOutput::HiddenStates { rows, width, data } => {
                let projector = self
                    .output_projector
                    .as_ref()
                    .context("body_only ANE draft requires an OutputHeadProjector")?;
                crate::trace_span("ane.dflash.head_project", || {
                    projector.project_argmax(&data, rows, width)
                })?
            }
        };
        #[cfg(feature = "ane-scheduler")]
        {
            self.resident_warm = true;
        }
        self.lanes[lane].slots.copy_from_slice(&self.scratch.slots);
        Ok(tokens)
    }

    pub fn truncate(&mut self, seq_id: i32, position: i32) {
        if let Ok(lane) = self.lane_index(seq_id) {
            self.lanes[lane]
                .pending
                .retain(|row| row.position < position);
            for slot in &mut self.lanes[lane].slots {
                if slot.is_some_and(|value| value >= position) {
                    *slot = None;
                }
            }
            self.lanes[lane].generation = self.lanes[lane].generation.wrapping_add(1);
        }
    }

    pub fn clear(&mut self, seq_id: i32) {
        if let Ok(lane) = self.lane_index(seq_id) {
            let _ = self.coreml.reset(lane);
            self.lanes[lane].pending.clear();
            self.lanes[lane].slots.fill(None);
            self.lanes[lane].generation = self.lanes[lane].generation.wrapping_add(1);
        }
    }

    pub fn clear_all(&mut self) {
        for lane in 0..self.lanes.len() {
            self.clear(lane as i32);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "packs shared DFlash context tensors cleanly across ingest and propose"
)]
fn prepare_context_inputs(
    rows: &[FeatureRow],
    context: usize,
    block_rows: usize,
    rotary_width: usize,
    rope_base: f32,
    slots: &mut [Option<i32>],
    features: &mut [u16],
    write: &mut [u16],
    ctx_positions: &mut [i32],
    ctx_cos: &mut [u16],
    ctx_sin: &mut [u16],
) -> Result<()> {
    features.fill(0);
    write.fill(0);
    ctx_positions.fill(0);
    for (row, feature) in rows.iter().enumerate() {
        let position =
            usize::try_from(feature.position).context("negative ANE feature position")?;
        let slot = position % context;
        ctx_positions[row] = feature.position;
        write[row * context + slot] = f16::ONE.to_bits();
        slots[slot] = Some(feature.position);
        for (channel, &value) in feature.values.iter().enumerate() {
            features[channel * block_rows + row] = value;
        }
    }
    rope_into(ctx_positions, rotary_width, rope_base, ctx_cos, ctx_sin);
    Ok(())
}

fn buffer_pending_rows(
    pending: &mut VecDeque<FeatureRow>,
    context: usize,
    width: usize,
    features: &[f32],
    positions: &[i32],
) -> Result<()> {
    if features.len() != positions.len() * width {
        bail!("ANE DFlash feature rows have the wrong width");
    }
    for &position in positions {
        if position < 0 {
            bail!("ANE DFlash feature position is negative");
        }
    }
    let keep_from = positions.len().saturating_sub(context);
    for (&position, values) in positions[keep_from..]
        .iter()
        .zip(features[keep_from * width..].chunks_exact(width))
    {
        pending.push_back(FeatureRow {
            position,
            values: values
                .iter()
                .map(|&value| f16::from_f32(value).to_bits())
                .collect(),
        });
    }
    while pending.len() > context {
        pending.pop_front();
    }
    Ok(())
}

#[cfg(feature = "ane-scheduler")]
pub fn schedule_ane_grant(
    scheduler: &AneScheduler,
    request: AneRequest,
    cancel: Option<&AtomicBool>,
) -> Result<AneGrant> {
    crate::trace_span("ane.dflash.schedule_wait", || {
        match scheduler.schedule_blocking(request, cancel)? {
            AneAssignment::Ane(grant) => Ok(grant),
            AneAssignment::CpuFallback => bail!("ANE DFlash dispatch routed to CPU fallback"),
        }
    })
}

fn rope_into(
    positions: &[i32],
    head_width: usize,
    base: f32,
    cosine: &mut [u16],
    sine: &mut [u16],
) {
    let half = head_width / 2;
    for (row, &position) in positions.iter().enumerate() {
        let base_idx = row * head_width;
        for axis in 0..head_width {
            let exponent = -(((axis % half) * 2) as f32) / head_width as f32;
            let frequency = base.powf(exponent);
            let angle = position as f32 * frequency;
            cosine[base_idx + axis] = f16::from_f32(angle.cos()).to_bits();
            sine[base_idx + axis] = f16::from_f32(angle.sin()).to_bits();
        }
    }
}

#[cfg(all(test, feature = "conversion"))]
mod tests {
    use super::*;

    #[test]
    fn compiled_package_rejects_a_different_target_before_opening_core_ml() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"first")?;
        let metadata = serde_json::json!({
            "format_version": 2,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_sha256": crate::sha256_file(&target)?,
            "embeddings_sha256": "",
            "context": 2,
            "rows": 2,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"other")?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            Some(&embeddings),
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("a package bound to another target should be rejected");
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};

    #[cfg(feature = "ane-scheduler")]
    use skippy_ane_scheduler::ane_plan::{
        AneLimits, AnePolicy, AneSlots, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
        LatencyBoundedParams, MaxWait,
    };
    #[cfg(feature = "ane-scheduler")]
    use skippy_ane_scheduler::ane_scheduler::AneSchedulerConfig;
    #[cfg(feature = "ane-scheduler")]
    use std::num::{NonZeroU32, NonZeroUsize};

    #[test]
    fn mmap_embeddings_match_file_seek_and_reject_invalid_tokens_or_sizes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("embeddings.f16");
        let vocab = 5usize;
        let width = 4usize;
        let mut raw = Vec::with_capacity(vocab * width * 2);
        for token in 0..vocab {
            for col in 0..width {
                let bits = f16::from_f32((token * 10 + col) as f32 * 0.25).to_bits();
                raw.extend_from_slice(&bits.to_le_bytes());
            }
        }
        std::fs::write(&path, &raw)?;

        let table = EmbeddingTable::open(&path, vocab, width)?;
        let mut file = File::open(&path)?;
        let mut actual = vec![0u16; width];
        for token in 0..vocab {
            table.read_into(token as i32, &mut actual)?;
            file.seek(SeekFrom::Start((token * width * 2) as u64))?;
            let mut bytes = vec![0u8; width * 2];
            file.read_exact(&mut bytes)?;
            let expected: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            assert_eq!(actual, expected);
        }

        assert!(table.read_into(-1, &mut actual).is_err());
        assert!(table.read_into(vocab as i32, &mut actual).is_err());
        let mut wrong_dst = vec![0u16; width + 1];
        assert!(table.read_into(0, &mut wrong_dst).is_err());

        let bad_path = dir.path().join("truncated.f16");
        std::fs::write(&bad_path, &raw[..raw.len() - 2])?;
        assert!(EmbeddingTable::open(&bad_path, vocab, width).is_err());
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn scheduler_grant_helper_accounts_slot_and_rejects_cpu_fallback_and_cancellation() -> Result<()>
    {
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
                max_batch_pick: NonZeroUsize::new(1).unwrap(),
                max_per_model: NonZeroUsize::new(1).unwrap(),
            },
            policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
                contention_cap: ContentionCap::from_millis(NonZeroU32::new(50).unwrap()),
                max_wait: MaxWait::DEFAULT,
                fallback_wait: FallbackWait::IMMEDIATE,
                ..LatencyBoundedParams::default()
            })),
            ..AneSchedulerConfig::default()
        });
        let req = AneRequest::new(AneModelKey::from_name("dflash"), AneWorkload::CoreMlGraph)
            .with_priority(AnePriority::Interactive)
            .with_cpu_fallback(false);
        let grant = schedule_ane_grant(&scheduler, req, None)?;
        assert_eq!(scheduler.snapshot().active, 1);

        let cancel = AtomicBool::new(true);
        let cancelled = schedule_ane_grant(&scheduler, req, Some(&cancel));
        assert!(cancelled.is_err());
        assert_eq!(scheduler.snapshot().waiting, 0);

        let fallback_req = req.with_cpu_fallback(true);
        let fallback_err = schedule_ane_grant(&scheduler, fallback_req, None)
            .err()
            .expect("cpu fallback should surface error");
        assert!(fallback_err.to_string().contains("CPU fallback"));

        drop(grant);
        assert_eq!(scheduler.snapshot().active, 0);
        let _ = LatencyBoundedAnePolicy::name;
        Ok(())
    }

    #[test]
    fn rope_into_matches_rope_fp16_tables() {
        let positions = [0, 5, 17, 63];
        let (expected_cos, expected_sin) = crate::rope_fp16_tables(&positions, 8, 10_000.0);
        let mut actual_cos = vec![0u16; positions.len() * 8];
        let mut actual_sin = vec![0u16; positions.len() * 8];
        rope_into(&positions, 8, 10_000.0, &mut actual_cos, &mut actual_sin);
        assert_eq!(actual_cos, expected_cos);
        assert_eq!(actual_sin, expected_sin);
    }

    #[test]
    fn buffer_pending_rows_bounds_to_context_preserves_fp16_and_validates() -> Result<()> {
        let mut pending = VecDeque::new();
        let width = 2usize;
        let context = 512usize;

        // Single batch exceeding context retains only the final `context` rows.
        let total = 700usize;
        let positions: Vec<i32> = (0..total as i32).collect();
        let features: Vec<f32> = (0..total * width).map(|i| i as f32 * 0.25).collect();
        buffer_pending_rows(&mut pending, context, width, &features, &positions)?;
        assert_eq!(pending.len(), context);
        assert_eq!(pending.front().unwrap().position, (total - context) as i32);
        assert_eq!(pending.back().unwrap().position, (total - 1) as i32);
        let expected_first = [
            f16::from_f32(((total - context) * width) as f32 * 0.25).to_bits(),
            f16::from_f32(((total - context) * width + 1) as f32 * 0.25).to_bits(),
        ];
        assert_eq!(pending.front().unwrap().values, expected_first);

        // Multi-chunk 4 x 512 keeps positions 1536..2048.
        pending.clear();
        for chunk in 0..4i32 {
            let start = chunk * 512;
            let chunk_pos: Vec<i32> = (start..start + 512).collect();
            let chunk_feat = vec![1.5f32; 512 * width];
            buffer_pending_rows(&mut pending, context, width, &chunk_feat, &chunk_pos)?;
        }
        assert_eq!(pending.len(), context);
        assert_eq!(pending.front().unwrap().position, 1536);
        assert_eq!(pending.back().unwrap().position, 2047);

        // Truncate removes positions >= target position cleanly.
        pending.retain(|row| row.position < 1600);
        assert_eq!(pending.len(), 64);
        assert_eq!(pending.back().unwrap().position, 1599);

        // Negative position in skipped prefix still errors; wrong width errors.
        let mut bad_pos: Vec<i32> = (0..600).collect();
        bad_pos[5] = -1;
        assert!(
            buffer_pending_rows(
                &mut pending,
                context,
                width,
                &vec![0.0; 600 * width],
                &bad_pos
            )
            .is_err()
        );
        assert!(buffer_pending_rows(&mut pending, context, width, &[0.0; 3], &[0, 1]).is_err());
        Ok(())
    }

    #[test]
    fn v3_package_rejects_mismatched_target_fingerprint_without_full_sha() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"first-gguf-payload")?;
        let metadata = serde_json::json!({
            "format_version": 3,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "embeddings_sha256": "",
            "context": 8,
            "rows": 3,
            "ingest_rows": 6,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"changed-gguf-payload")?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            Some(&embeddings),
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("a v3 package bound to another target fingerprint should be rejected");
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }

    #[test]
    fn conflicting_body_only_and_token_output_metadata_is_rejected() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"target")?;
        let metadata = serde_json::json!({
            "format_version": 4,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "context": 8,
            "rows": 3,
            "body_only": true,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            None,
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("conflicting body_only and token_output metadata should be rejected");
        };
        assert!(error.to_string().contains("conflicting body_only"));
        Ok(())
    }

    #[test]
    fn from_compiled_without_draft_path_skips_draft_sha_and_validates_target_fingerprint()
    -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let target = files.path().join("target.gguf");
        std::fs::write(&target, b"first-gguf-payload")?;
        let metadata = serde_json::json!({
            "format_version": 4,
            "draft_sha256": "deadbeef",
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "embeddings_sha256": "",
            "context": 8,
            "rows": 3,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"changed-gguf-payload")?;

        let Err(error) =
            AneDraft::from_compiled(&model, Some(&embeddings), 1, 2, None, None, &target)
        else {
            bail!(
                "standalone compiled package bound to another target fingerprint should be rejected"
            );
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }
}
