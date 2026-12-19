//! DFlash block-diffusion speculative drafts beside a Skippy target context.
//!
//! A DFlash draft is a small upstream llama.cpp model (`general.architecture =
//! dflash`) trained for one target. It never sees target tokens directly:
//! after every target decode, the target's inputs to a few chosen layers are
//! encoded and injected into the draft's KV cache at the target positions.
//! Drafting then decodes one noise block `[anchor, <mask> * n]` and reads the
//! whole block at once. DFlash2 drafts add a candidate selector and return a
//! token lattice instead of logits.
//!
//! The draft context shares the target's token embeddings and output head
//! through `ctx_other`, so it is created with upstream llama.cpp calls rather
//! than through the Skippy model ABI. Draft state is advisory: a failed draft
//! operation clears that lane's draft cache and never fails the target.

mod backend_readout;
mod context;
mod device_features;
mod draft_batch;
mod draft_tensors;
mod feature_wire;
#[cfg(test)]
mod head_isolation_tests;
mod heads;
mod noise_blocks;
pub mod off_primary;
pub mod output_head;
pub mod proposal_batch;
mod readout;
mod split;
mod types;

use std::ffi::CString;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use skippy_ffi::Opaque;
use skippy_ffi::llama_draft::{
    LLAMA_CONTEXT_TYPE_DEFAULT, LLAMA_ROPE_TYPE_MROPE, LlamaContextParams, LlamaDraftApi,
    LlamaFlashAttnType, LlamaModelParams,
};

use crate::path_cstring::path_to_cstring;
use crate::{RuntimeConfig, StageModel, StageSession, ensure_ok, write_native_log_note};

use context::{DraftContext, IngestPlan};
use draft_batch::{DraftBatch, target_feature_row};
use draft_tensors::{DraftTensors, inspect_draft_tensors};
use noise_blocks::NoiseBlock;
use readout::{BlockLayout, argmax_token, walk_dflash2_lattice};
#[cfg(target_os = "macos")]
use skippy_ane::dflash::AneDraft;
use types::{DraftContextPtr, SeqId, TargetContextPtr};
#[cfg(target_os = "macos")]
#[path = "dflash/ane.rs"]
mod ane;

use off_primary::{AtomicSessionLinkGeneration, OffPrimaryExecutionDisposition};
pub use off_primary::{
    BackendLaneGeneration, DraftExecutionMode, DraftHiddenBatch, NextOffPrimaryPrepare,
    OffPrimaryDraftBackend, OffPrimaryDraftJob, OffPrimaryDraftOutput, OffPrimaryLaneAbort,
    OffPrimaryQueueEta, OffPrimaryTelemetry, PiggybackedOffPrimaryDraft, PreparedOffPrimaryDraft,
    SessionLinkGeneration, UncommittedOffPrimaryDraft,
};
pub use output_head::{HiddenMatrixView, TargetOutputHeadProjector, TokenId};

pub use context::DFlashHealth;
pub use feature_wire::{DFlashFeatureEncoding, dflash_feature_identity, dflash_feature_layer};
pub use skippy_offload::AdaptivePauseToken;
pub use split::{DFlashFeatureRows, dflash_feature_payload_bytes, frame_has_dflash_features};
pub(crate) use split::{DFlashSplitSession, SharedDFlashCapture};
pub use types::{DFlashExecutionPolicy, FeatureCaptureMode, ReadoutMode};

/// Feature-capture mode passed to [`StageSession::dflash_set_capture_mode`].
#[derive(Debug, Default, PartialEq, Eq)]
pub enum DFlashCaptureMode<'a> {
    /// Capture target hidden-state rows normally on decode steps.
    #[default]
    Active,
    /// Adaptive block sizing is paused; skip decode feature capture and clear
    /// stale draft KV via `dflash_after_unattended`.
    SuspendedClearDraftKv(AdaptivePauseToken<'a>),
}

impl DFlashCaptureMode<'_> {
    pub const fn is_suspended(&self) -> bool {
        match self {
            Self::Active => false,
            Self::SuspendedClearDraftKv(_) => true,
        }
    }
}

/// Persisted feature-capture state for a DFlash session link.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DFlashCaptureState {
    /// Capture target hidden-state rows normally on decode steps.
    #[default]
    Active,
    /// Decode feature capture is suspended and stale draft KV is cleared.
    SuspendedClearDraftKv,
}

impl DFlashCaptureState {
    pub const fn is_suspended(self) -> bool {
        matches!(self, Self::SuspendedClearDraftKv)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnBoundaryKind {
    Prefill,
    Replace,
    RewindReset,
    PrefixRestore,
    HealthReset,
    OffPrimaryReset,
    VerifyCommit,
}

const DFLASH_ARCHITECTURE: &str = "dflash";
const DEFAULT_BLOCK_SIZE: usize = 16;
/// Draft cache and batch room reserved per lane for one scratch noise block.
/// Trained DFlash blocks are 8-16 tokens.
const MAX_BLOCK_SIZE: usize = 64;
/// DSpark drafts share the `dflash` architecture and add a Markov head,
/// which the draft graph applies to its logits.
const DSPARK_MARKOV_TENSOR: &str = "markov_w1.weight";
/// Whether a DSpark draft predicts from the anchor position. Upstream reads a
/// missing key as true.
const DSPARK_SAMPLE_FROM_ANCHOR_KEY: &str = "dflash.sample_from_anchor";
/// LiliCorr drafts share the `dflash` architecture and carry state
/// embeddings between blocks, which this drafter does not implement.
const LILICORR_CANDIDATE_TOPK_KEY: &str = "lilicorr.candidate_topk";

/// Which DFlash draft family a loaded model belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashVariant {
    /// Greedy readout of every masked block position.
    DFlash,
    /// Local convolution plus a candidate selector lattice.
    DFlash2,
    /// A Markov head biasing each position's logits by the token before it,
    /// read greedily like DFlash.
    DSpark,
}

impl DFlashVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DFlash => "dflash",
            Self::DFlash2 => "dflash2",
            Self::DSpark => "dspark",
        }
    }
}

/// Caller-selected draft placement and proposal bounds.
#[derive(Debug, Clone, Default)]
pub struct DFlashDraftOptions {
    /// Upper bound on draft tokens per block. Clamped to the trained block.
    pub max_draft_tokens: Option<usize>,
    /// Draft layers offloaded to the accelerator. Defaults to the target's.
    pub n_gpu_layers: Option<i32>,
    /// Backend device name for the draft, or `ANE` to require Core ML conversion.
    /// Defaults to the target's device.
    pub device: Option<String>,
}

/// Facts about an attached draft that callers use for policy and telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashDraftInfo {
    pub variant: DFlashVariant,
    pub block_size: usize,
    pub max_draft_tokens: usize,
    pub target_layer_ids: Vec<u32>,
    pub selector_top_k: usize,
}

/// Draft tokens for the position after the session's last committed token.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DFlashProposal {
    pub tokens: Vec<i32>,
    /// Draft time for this block: the block decode, plus the feature rows of
    /// the last decode when their injection was deferred to it.
    /// A shared forward charges each active block an equal share of its time.
    pub proposal_compute_us: u64,
}

/// Where a session's draft spent its time since the session was last
/// activated. Only injections of decode rows count; a prefill's rows are not
/// per-window draft work, whatever their chunk size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlashDraftStats {
    /// Block drafts, including empty ones from a draft without context.
    pub proposals: u64,
    /// Proposals whose noise block shared a forward with another lane.
    pub shared_proposals: u64,
    /// Time in block decodes.
    pub propose_us: u64,
    /// Feature injections of decode rows, and the time they took.
    pub ingests: u64,
    pub ingest_us: u64,
}

impl DFlashDraftStats {
    /// Injection and block time together: the draft's whole share of the
    /// stage's time per window.
    pub fn draft_us(self) -> u64 {
        self.propose_us.saturating_add(self.ingest_us)
    }
}

/// Feature rows of a target decode held back to be injected right before
/// the next block draft, so that a split final stage can reply to stage 0
/// first. The rows are copied out of the target's capture buffer, which the
/// next target decode on any lane overwrites.
#[derive(Clone)]
pub(super) struct PendingIngest {
    pub(super) features: Arc<[f32]>,
    pub(super) positions: Arc<[i32]>,
    /// The target position after the rows.
    pub(super) end: u64,
    pub(super) truncate_from: Option<u64>,
}

#[cfg(target_os = "macos")]
pub(crate) fn has_mlmodelc_extension(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mlmodelc"))
}

/// Returns whether `path` is a readable DFlash draft target on this platform:
/// a regular GGUF file anywhere, or a compiled `.mlmodelc` directory bundle on
/// macOS.
pub fn is_dflash_draft_path(path: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        path.is_file() || (path.is_dir() && has_mlmodelc_extension(path))
    }
    #[cfg(not(target_os = "macos"))]
    {
        path.is_file()
    }
}

pub(crate) struct DFlashDraft {
    api: &'static LlamaDraftApi,
    target_ctx: *mut Opaque,
    model: *mut Opaque,
    native_ctx: Option<NonNull<Opaque>>,
    info: DFlashDraftInfo,
    /// Per target layer: captured on this stage, or sent by an earlier stage
    /// of a split target.
    local_layers: Vec<bool>,
    /// The target layer whose input is the activation this final stage
    /// receives, when the draft reads it: its rows come from that activation.
    input_layer: Option<u32>,
    lanes: i32,
    n_embd_target: usize,
    n_embd_draft: usize,
    n_vocab: usize,
    n_batch: usize,
    n_ubatch: usize,
    target_n_batch: usize,
    mask_token: i32,
    mrope: bool,
    layout: BlockLayout,
    noise_batch_layout: heads::NoiseBatchLayout,
    batch: DraftBatch,
    #[cfg(target_os = "macos")]
    ane: Option<Arc<AneDraft>>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    native_head_projection: bool,
    backend_readout: Option<backend_readout::BackendReadout>,
    device_features: Option<device_features::DeviceFeatures>,
}

// The draft model, context, and Core ML states are only touched behind the
// owning Mutex. Skippy serializes target-context use on the runtime worker,
// including every prediction that uses a Core ML state.
unsafe impl Send for DFlashDraft {}

impl DFlashDraft {
    /// Loads `path` as a draft for the target context and enables capture of
    /// the target layer inputs the draft was trained on.
    pub(crate) fn open(
        target_ctx: *mut Opaque,
        path: &Path,
        target_path: Option<&Path>,
        options: &DFlashDraftOptions,
        policy: DFlashExecutionPolicy,
        config: &RuntimeConfig,
        model_inner: &crate::native::StageModelInner,
    ) -> Result<Self> {
        let api = skippy_ffi::llama_draft::llama_draft_api()
            .ok_or_else(|| anyhow!("native runtime does not export the draft-context API"))?;
        let target_model = unsafe { (api.get_model)(target_ctx) };
        if target_model.is_null() {
            bail!("target context has no model");
        }
        #[cfg(target_os = "macos")]
        if ane::requested(options, path) {
            return ane::open_ane_draft(
                target_ctx,
                target_model,
                api,
                path,
                target_path,
                options,
                config,
                model_inner,
            );
        }
        #[cfg(not(target_os = "macos"))]
        let _ = model_inner;
        let tensors = inspect_draft_tensors(path)?;
        if !tensors.embeds
            && let Some(tensor) = missing_borrowed_tensor(&config.resident_tensor_names)
        {
            bail!(
                "the target stage does not load {tensor}, which the DFlash draft embeds its block with"
            );
        }
        validate_default_params(api)?;
        let lanes = i32::try_from(config.lane_count.max(1)).context("lane count exceeds i32")?;
        let model = load_draft_model(api, path, options, config)?;
        let mut draft = Self {
            api,
            target_ctx,
            model,
            native_ctx: None,
            info: DFlashDraftInfo {
                variant: DFlashVariant::DFlash,
                block_size: DEFAULT_BLOCK_SIZE,
                max_draft_tokens: 0,
                target_layer_ids: Vec::new(),
                selector_top_k: 0,
            },
            local_layers: Vec::new(),
            input_layer: None,
            lanes,
            n_embd_target: 0,
            n_embd_draft: 0,
            n_vocab: 0,
            n_batch: 0,
            n_ubatch: 0,
            target_n_batch: 0,
            mask_token: -1,
            mrope: false,
            layout: BlockLayout::BonusAnchor,
            noise_batch_layout: heads::NoiseBatchLayout::Independent,
            batch: DraftBatch::default(),
            backend_readout: None,
            device_features: None,
            #[cfg(target_os = "macos")]
            ane: None,
            native_head_projection: false,
        };
        // From here the Drop impl owns the native handles.
        draft.configure(
            target_model,
            options,
            policy,
            config,
            &tensors,
            path,
            target_path,
        )?;
        Ok(draft)
    }

    #[allow(clippy::too_many_arguments)]
    fn configure(
        &mut self,
        target_model: *const Opaque,
        options: &DFlashDraftOptions,
        policy: DFlashExecutionPolicy,
        config: &RuntimeConfig,
        tensors: &DraftTensors,
        _draft_path: &Path,
        _target_path: Option<&Path>,
    ) -> Result<()> {
        let api = self.api;
        let architecture =
            unsafe { skippy_ffi::llama_model_meta_val_str(self.model, "general.architecture") };
        if architecture.as_deref() != Some(DFLASH_ARCHITECTURE) {
            bail!(
                "draft model architecture is {}, expected {DFLASH_ARCHITECTURE}",
                architecture.as_deref().unwrap_or("unknown")
            );
        }
        check_lilicorr_draft(self.model)?;
        let target_layers = unsafe { (api.model_n_layer)(target_model) };
        let target_ctx = self.target_ctx;
        self.info.target_layer_ids = target_layer_ids(api, self.model, target_layers, |lid| {
            // Asks the target's graph; capturing a layer it does not
            // publish would abort its next decode.
            unsafe { (api.layer_inp_published)(target_ctx, lid) }
        })?;
        // A final stage of a split target captures only the layers whose
        // input its graph produces; earlier stages send the rest with their
        // activations. The input of this stage's first layer is the
        // activation it receives. Layer `n_layer`, the output head's input,
        // is always this stage's: the draft runs where the head does.
        let complete = config.resident_tensor_names.is_empty() && config.layer_start == 0;
        let local_end = if complete || config.layer_end == 0 {
            u32::MAX
        } else {
            config.layer_end
        };
        let head_input = u32::try_from(target_layers).unwrap_or(u32::MAX);
        self.local_layers = self
            .info
            .target_layer_ids
            .iter()
            .map(|&lid| {
                lid == head_input
                    || split::stage_captures_layer_input(lid, config.layer_start, local_end)
            })
            .collect();
        self.input_layer = if complete {
            None
        } else {
            split::stage_receives_layer_input(&self.info.target_layer_ids, config.layer_start)
        };
        self.n_embd_target =
            positive_usize(unsafe { (api.model_n_embd)(target_model) }, "target n_embd")?;
        self.n_embd_draft =
            positive_usize(unsafe { (api.model_n_embd)(self.model) }, "draft n_embd")?;
        if self.n_embd_draft != self.n_embd_target {
            bail!(
                "draft hidden size {} does not match target hidden size {}",
                self.n_embd_draft,
                self.n_embd_target
            );
        }
        let draft_vocab = unsafe { (api.model_get_vocab)(self.model) };
        let target_vocab = unsafe { (api.model_get_vocab)(target_model) };
        self.n_vocab = positive_usize(unsafe { (api.vocab_n_tokens)(draft_vocab) }, "draft vocab")?;
        let target_n_vocab = unsafe { (api.vocab_n_tokens)(target_vocab) };
        if usize::try_from(target_n_vocab).ok() != Some(self.n_vocab) {
            bail!(
                "draft vocabulary has {} tokens but the target has {target_n_vocab}",
                self.n_vocab
            );
        }
        self.mask_token = unsafe { (api.vocab_mask)(draft_vocab) };
        if self.mask_token < 0 {
            bail!("draft model has no mask token");
        }
        self.mrope = unsafe { (api.model_rope_type)(self.model) } == LLAMA_ROPE_TYPE_MROPE;
        self.target_n_batch = usize::try_from(unsafe { (api.n_batch)(self.target_ctx) })
            .context("target n_batch exceeds usize")?;
        self.info.block_size =
            meta_usize(self.model, "dflash.block_size")?.unwrap_or(DEFAULT_BLOCK_SIZE);
        if !(2..=MAX_BLOCK_SIZE).contains(&self.info.block_size) {
            bail!(
                "draft block size {} is outside the supported 2..={MAX_BLOCK_SIZE}",
                self.info.block_size
            );
        }
        self.select_variant(tensors)?;
        self.info.max_draft_tokens = self.layout.capacity(
            self.info.block_size,
            options.max_draft_tokens.unwrap_or(usize::MAX),
        );
        // The draft's model builder publishes whether its block attends
        // causally (a decoder contract that needs it sets the key even when
        // the file does not).
        let causal =
            unsafe { skippy_ffi::llama_model_meta_val_str(self.model, "dflash.attention.causal") }
                .is_some_and(|value| value == "true");
        #[cfg(target_os = "macos")]
        let use_native_context = self.ane.is_none();
        #[cfg(not(target_os = "macos"))]
        let use_native_context = true;
        if use_native_context {
            self.configure_native_context(config, causal, policy)?;
        }
        unsafe {
            for (&lid, &local) in self.info.target_layer_ids.iter().zip(&self.local_layers) {
                if local {
                    (api.set_embeddings_layer_inp)(self.target_ctx, lid, true);
                }
            }
        }
        if self.native_ctx.is_some()
            && policy.device_features == FeatureCaptureMode::Auto
            && device_features::eligible(
                config.layer_start,
                config.layer_end,
                target_layers,
                &self.local_layers,
                &self.info.target_layer_ids,
            )
        {
            self.device_features = api.device_features.and_then(|device| {
                let target = TargetContextPtr::new(self.target_ctx)?;
                let draft = DraftContextPtr::from_non_null(self.native_ctx?);
                device_features::DeviceFeatures::attach(
                    device,
                    target,
                    draft,
                    device_features::FeatureShape {
                        ubatch: self.n_ubatch,
                        capacity: self.target_n_batch,
                        mrope: self.mrope,
                    },
                )
            });
            write_native_log_note(format!(
                "dflash device features enabled={}",
                self.device_features.is_some()
            ));
        }
        write_native_log_note(format!(
            "dflash draft attached variant={} block_size={} max_draft_tokens={} target_layers={:?} local_layers={:?} input_layer={:?} mask_token={} causal={causal} mrope={}",
            self.info.variant.as_str(),
            self.info.block_size,
            self.info.max_draft_tokens,
            self.info.target_layer_ids,
            self.local_layers,
            self.input_layer,
            self.mask_token,
            self.mrope,
        ));
        Ok(())
    }

    fn configure_native_context(
        &mut self,
        config: &RuntimeConfig,
        causal: bool,
        policy: DFlashExecutionPolicy,
    ) -> Result<()> {
        let api = self.api;
        let mut params = draft_context_params(api, self.target_ctx, config, self.lanes)?;
        if policy.backend_readout == ReadoutMode::Auto && api.sampling.is_some() {
            params.n_outputs_max_per_seq = self
                .info
                .max_draft_tokens
                .saturating_add(1)
                .clamp(1, MAX_BLOCK_SIZE) as u32;
        }
        let ctx = NonNull::new(unsafe { (api.init_from_model)(self.model, params) })
            .with_context(|| {
                format!(
                    "failed to create the DFlash draft context (cache_k={} cache_v={} flash_attn={:?})",
                    config.cache_type_k, config.cache_type_v, config.flash_attn_type
                )
            })?;
        self.native_ctx = Some(ctx);
        if self.info.variant != DFlashVariant::DFlash2
            && policy.backend_readout == ReadoutMode::Auto
        {
            self.backend_readout = api.sampling.and_then(|sampling| {
                backend_readout::BackendReadout::attach(
                    sampling,
                    DraftContextPtr::from_non_null(ctx),
                    self.lanes,
                )
            });
            write_native_log_note(format!(
                "dflash backend readout enabled={}",
                self.backend_readout.is_some()
            ));
        }
        self.n_batch = usize::try_from(unsafe { (api.n_batch)(ctx.as_ptr()) })
            .context("draft n_batch exceeds usize")?
            .max(1);
        self.n_ubatch = usize::try_from(unsafe { (api.n_ubatch)(ctx.as_ptr()) })
            .context("draft n_ubatch exceeds usize")?
            .max(1);
        let dflash2 = self.info.variant == DFlashVariant::DFlash2;
        unsafe {
            // DFlash2 reads its lattice from every row of the nextn output.
            (api.set_embeddings_nextn)(ctx.as_ptr(), true, !dflash2);
            (api.set_causal_attn)(ctx.as_ptr(), causal);
        }
        Ok(())
    }

    pub(crate) fn info(&self) -> &DFlashDraftInfo {
        &self.info
    }

    pub(crate) fn uses_ane(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.ane.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub(crate) fn execution_mode(&self) -> DraftExecutionMode {
        if self.uses_ane() {
            DraftExecutionMode::OffPrimary
        } else {
            DraftExecutionMode::InBand
        }
    }

    fn owns_lane(&self, seq_id: i32) -> bool {
        (0..self.lanes).contains(&seq_id)
    }

    /// Injects the target features for `positions.len()` rows of the last
    /// target decode, starting at batch row `first_row`. Layers an earlier
    /// stage owns come from the trailing rows of `remote`. Rows stream from
    /// the capture buffer into the draft microbatches without a full copy.
    pub(crate) fn ingest(
        &mut self,
        seq_id: i32,
        first_row: usize,
        positions: &[i32],
        remote: Option<(&DFlashFeatureRows, usize)>,
    ) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        if self.ane.is_some() {
            let features = self.gather_features(first_row, positions, remote)?;
            if let Some(ane) = self.ane.as_ref() {
                return ane.ingest(seq_id, &features, positions);
            }
        }
        if let Some(device) = self.device_features.as_mut() {
            let seq = SeqId::new(seq_id).context("draft seq_id must be non-negative")?;
            return device.ingest(seq, first_row, positions);
        }
        let layers = self.feature_layers(first_row, positions.len(), remote)?;
        let n_embd = self.n_embd_target;
        self.inject_rows(seq_id, positions, |row| {
            target_feature_row(&layers, n_embd, row)
        })
    }

    /// Coalesces multiple lanes' accepted host feature rows into a single
    /// `DraftBatch` decode per `n_ubatch` chunk without intermediate `Vec<f32>`
    /// staging.
    pub(super) fn ingest_host_batch(&mut self, lanes: &[(i32, usize, Vec<i32>)]) -> Result<()> {
        if lanes.iter().all(|(_, _, positions)| positions.is_empty()) {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        if self.ane.is_some() {
            for (seq_id, first_row, positions) in lanes {
                if !positions.is_empty() {
                    self.ingest(*seq_id, *first_row, positions, None)?;
                }
            }
            return Ok(());
        }
        let ctx = self
            .native_ctx
            .context("DFlash has no native draft context")?;
        let max_end = lanes
            .iter()
            .map(|(_, first_row, positions)| first_row.saturating_add(positions.len()))
            .max()
            .unwrap_or(0);
        if max_end == 0 {
            return Ok(());
        }
        let layers = self.feature_layers(0, max_end, None)?;
        let n_embd = self.n_embd_target;
        let chunk_limit = self.n_ubatch.max(1);
        self.batch.clear();
        for (seq_id, first_row, positions) in lanes {
            for (offset, &position) in positions.iter().enumerate() {
                if self.batch.len() == chunk_limit {
                    let rc =
                        unsafe { (self.api.decode)(ctx.as_ptr(), self.batch.as_raw(self.mrope)) };
                    if rc != 0 {
                        bail!("draft batched host feature injection failed with status {rc}");
                    }
                    self.batch.clear();
                }
                self.batch.push_feature_row_from_layers(
                    &layers,
                    n_embd,
                    *first_row + offset,
                    position,
                    *seq_id,
                );
            }
        }
        if !self.batch.is_empty() {
            let rc = unsafe { (self.api.decode)(ctx.as_ptr(), self.batch.as_raw(self.mrope)) };
            if rc != 0 {
                bail!("draft batched host feature injection failed with status {rc}");
            }
        }
        Ok(())
    }

    /// The draft's encoder input for `positions.len()` rows of the last
    /// target decode, one row after another, every target layer per row.
    /// Copied out, so it outlives the capture buffer the next target decode
    /// overwrites; only a deferred ingest needs that.
    fn gather_features(
        &self,
        first_row: usize,
        positions: &[i32],
        remote: Option<(&DFlashFeatureRows, usize)>,
    ) -> Result<Vec<f32>> {
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        let layers = self.feature_layers(first_row, positions.len(), remote)?;
        let mut features = Vec::with_capacity(positions.len() * self.n_embd_target * layers.len());
        for row in 0..positions.len() {
            features.extend(target_feature_row(&layers, self.n_embd_target, row));
        }
        Ok(features)
    }

    /// Each target layer's rows of the last target decode, from batch row
    /// `first_row`: this stage's own from the capture buffer, an earlier
    /// stage's from the trailing rows of `remote`. The capture rows stay
    /// valid until the next target decode, which cannot run while the draft
    /// is borrowed.
    fn feature_layers<'r>(
        &self,
        first_row: usize,
        rows: usize,
        remote: Option<(&'r DFlashFeatureRows, usize)>,
    ) -> Result<Vec<&'r [f32]>> {
        // The capture buffer holds `n_batch` rows per layer, filled by the
        // target decode that just ran; reading past it would be out of bounds.
        let rows_needed = first_row
            .checked_add(rows)
            .filter(|rows| *rows <= self.target_n_batch)
            .ok_or_else(|| {
                anyhow!(
                    "{rows} target rows from row {first_row} exceed the capture buffer of {} rows",
                    self.target_n_batch
                )
            })?;
        let layer_len = rows_needed * self.n_embd_target;
        let first_value = first_row * self.n_embd_target;
        let mut layers = Vec::with_capacity(self.info.target_layer_ids.len());
        for (&lid, &local) in self.info.target_layer_ids.iter().zip(&self.local_layers) {
            if !local {
                let layer_rows = remote
                    .and_then(|(remote, start)| remote.rows_of(lid, start, rows))
                    .ok_or_else(|| anyhow!("target layer {lid} features did not arrive"))?;
                layers.push(layer_rows);
                continue;
            }
            // The native getter aborts unless the buffer is allocated. Capture
            // is enabled for the draft's whole lifetime and nothing else
            // toggles it, and sessions only ingest rows of a target decode
            // that succeeded, which allocated the buffer.
            let data = unsafe { (self.api.get_embeddings_layer_inp)(self.target_ctx, lid) };
            if data.is_null() {
                bail!("target layer {lid} input was not captured");
            }
            let all: &'r [f32] =
                unsafe { std::slice::from_raw_parts(data.cast_const(), layer_len) };
            layers.push(&all[first_value..]);
        }
        Ok(layers)
    }

    /// Injects gathered encoder rows at `positions`, in microbatches.
    fn ingest_features(&mut self, seq_id: i32, features: &[f32], positions: &[i32]) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        if let Some(ane) = self.ane.as_ref() {
            return ane.ingest(seq_id, features, positions);
        }
        let row_len = features.len() / positions.len();
        self.inject_rows(seq_id, positions, |row| {
            features[row * row_len..(row + 1) * row_len].iter().copied()
        })
    }

    /// Injects one encoder row per position, `row(index)` giving its values,
    /// in microbatches of `n_ubatch` rows.
    fn inject_rows<I: IntoIterator<Item = f32>>(
        &mut self,
        seq_id: i32,
        positions: &[i32],
        mut row: impl FnMut(usize) -> I,
    ) -> Result<()> {
        let ctx = self
            .native_ctx
            .context("DFlash has no native draft context")?;
        for (chunk_index, chunk) in positions.chunks(self.n_ubatch).enumerate() {
            self.batch.clear();
            let chunk_row = chunk_index * self.n_ubatch;
            for (offset, &position) in chunk.iter().enumerate() {
                self.batch
                    .push_features(row(chunk_row + offset), position, seq_id);
            }
            let rc = unsafe { (self.api.decode)(ctx.as_ptr(), self.batch.as_raw(self.mrope)) };
            if rc != 0 {
                bail!("draft feature injection failed with status {rc}");
            }
        }
        Ok(())
    }

    /// Drops draft cache entries at or after `position` for one lane.
    pub(crate) fn truncate(&mut self, seq_id: i32, position: i32) {
        #[cfg(target_os = "macos")]
        if let Some(ane) = self.ane.as_ref() {
            ane.truncate(seq_id, position);
            return;
        }
        if let Some(ctx) = self.native_ctx {
            let memory = unsafe { (self.api.get_memory)(ctx.as_ptr()) };
            unsafe { (self.api.memory_seq_rm)(memory, seq_id, position.max(0), -1) };
        }
    }

    /// Drops every lane's draft cache.
    fn clear_all(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(ane) = self.ane.as_ref() {
            ane.clear_all();
            return;
        }
        if let Some(ctx) = self.native_ctx {
            let memory = unsafe { (self.api.get_memory)(ctx.as_ptr()) };
            unsafe { (self.api.memory_seq_rm)(memory, -1, -1, -1) };
        }
    }

    pub(crate) fn clear(&mut self, seq_id: i32) {
        #[cfg(target_os = "macos")]
        if let Some(ane) = self.ane.as_ref() {
            ane.clear(seq_id);
            return;
        }
        if let Some(ctx) = self.native_ctx {
            let memory = unsafe { (self.api.get_memory)(ctx.as_ptr()) };
            unsafe { (self.api.memory_seq_rm)(memory, seq_id, -1, -1) };
        }
    }
}

impl Drop for DFlashDraft {
    fn drop(&mut self) {
        // Detach/free samplers and device capture before destroying the context.
        self.backend_readout.take();
        self.device_features.take();
        unsafe {
            for (&lid, &local) in self.info.target_layer_ids.iter().zip(&self.local_layers) {
                if local {
                    (self.api.set_embeddings_layer_inp)(self.target_ctx, lid, false);
                }
            }
            if let Some(ctx) = self.native_ctx {
                (self.api.free)(ctx.as_ptr());
            }
            if !self.model.is_null() {
                (self.api.model_free)(self.model);
            }
        }
    }
}

/// The target tensor a DFlash draft without its own token embeddings reads
/// through `ctx_other`. A stage slice holds only the tensors its own layers
/// read, and keeps just the metadata of the rest: the draft would embed its
/// block from memory nothing loaded.
pub const DFLASH_BORROWED_TARGET_TENSOR: &str = "token_embd.weight";

/// The borrowed tensor a target filtered to `resident` tensors lacks. A
/// target without a resident list loads every tensor.
fn missing_borrowed_tensor(resident: &[String]) -> Option<&'static str> {
    (!resident.is_empty()
        && !resident
            .iter()
            .any(|name| name == DFLASH_BORROWED_TARGET_TENSOR))
    .then_some(DFLASH_BORROWED_TARGET_TENSOR)
}

/// Opt-in to run a LiliCorr draft as plain DFlash, without the correlation
/// head that rescores its top candidates. Verification stays exact; only
/// acceptance can differ.
const LILICORR_HEADLESS_ENV: &str = "SKIPPY_DFLASH_LILICORR_HEADLESS";

/// Refuses a LiliCorr draft unless [`LILICORR_HEADLESS_ENV`] asks to run it as
/// plain DFlash.
fn check_lilicorr_draft(model: *const Opaque) -> Result<()> {
    if !meta_usize(model, LILICORR_CANDIDATE_TOPK_KEY)?.is_some_and(|top_k| top_k > 0) {
        return Ok(());
    }
    if !lilicorr_headless_enabled_by(std::env::var(LILICORR_HEADLESS_ENV).ok().as_deref()) {
        bail!(
            "LiliCorr drafts are not supported; {LILICORR_HEADLESS_ENV}=1 runs one as plain DFlash without its correlation head"
        );
    }
    // Without state embeddings in the block batch the draft graph leaves out
    // the correlation head, and its logits are plain DFlash logits.
    write_native_log_note(
        "dflash draft is LiliCorr; running it as plain DFlash without its correlation head",
    );
    Ok(())
}

fn lilicorr_headless_enabled_by(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true"))
}

/// Refuses a runtime whose upstream parameter defaults do not match the
/// pinned layout mirrored in `skippy_ffi::llama_draft`.
fn validate_default_params(api: &LlamaDraftApi) -> Result<()> {
    let context = unsafe { (api.context_default_params)() };
    let model = unsafe { (api.model_default_params)() };
    let context_matches = context.n_ubatch == 512
        && context.n_seq_max == 1
        && context.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT
        && context.flash_attn_type == LlamaFlashAttnType::Auto
        && context.type_k == skippy_ffi::GgmlType::F16
        && context.type_v == skippy_ffi::GgmlType::F16
        && context.moe_cache_size == 0
        && !context.embeddings
        && context.offload_kqv
        && context.n_samplers == 0
        && context.ctx_other.is_null();
    let model_matches = model.n_gpu_layers == -1
        && model.kv_overrides.is_null()
        && !model.vocab_only
        && model.use_extra_bufts
        && !model.load_mtp;
    if !(context_matches && model_matches) {
        bail!("native runtime llama.cpp parameter layout does not match this build");
    }
    Ok(())
}

fn target_layer_ids(
    api: &LlamaDraftApi,
    model: *const Opaque,
    target_layers: i32,
    head_input_published: impl FnOnce(u32) -> bool,
) -> Result<Vec<u32>> {
    let count = unsafe { (api.model_target_layer_ids_n)(model) };
    let ids = unsafe { (api.model_target_layer_ids)(model) };
    if count == 0 || ids.is_null() {
        bail!("draft model does not name any target layers");
    }
    let count = usize::try_from(count).context("target layer count exceeds usize")?;
    let ids = unsafe { std::slice::from_raw_parts(ids, count) };
    let ids = ids
        .iter()
        .map(|&lid| {
            // Layer inputs are captured for 0..=n_layer; id n_layer is the
            // last layer's output, the input of the output head.
            if lid < 0 || lid > target_layers {
                bail!("draft target layer {lid} is outside the target's {target_layers} layers");
            }
            u32::try_from(lid).context("target layer id exceeds u32")
        })
        .collect::<Result<Vec<_>>>()?;
    check_head_input(&ids, target_layers, head_input_published)?;
    Ok(ids)
}

/// Refuses a draft that reads layer `n_layer`, the output head's input, from
/// a target whose graph does not publish it.
fn check_head_input(
    ids: &[u32],
    target_layers: i32,
    published: impl FnOnce(u32) -> bool,
) -> Result<()> {
    let Ok(head) = u32::try_from(target_layers) else {
        return Ok(());
    };
    if ids.contains(&head) && !published(head) {
        bail!(
            "draft reads target layer {head}, the output head's input, which this target's graph does not publish"
        );
    }
    Ok(())
}

fn load_draft_model(
    api: &LlamaDraftApi,
    path: &Path,
    options: &DFlashDraftOptions,
    config: &RuntimeConfig,
) -> Result<*mut Opaque> {
    #[cfg(not(target_os = "macos"))]
    if options.device.as_deref() == Some("ANE") {
        bail!("ANE DFlash requires macOS and Apple Neural Engine");
    }
    #[cfg(target_os = "macos")]
    let use_ane = ane::requested(options, path);
    #[cfg(not(target_os = "macos"))]
    let use_ane = false;
    let path = path_to_cstring(path, "DFlash draft model path")?;
    let device_name = if use_ane {
        None
    } else {
        options
            .device
            .as_deref()
            .or(config.selected_backend_device.as_deref())
    };
    let device_name = device_name
        .map(|name| CString::new(name).context("draft device name contains a NUL byte"))
        .transpose()?;
    let mut devices = Vec::new();
    if let Some(name) = &device_name {
        let device = unsafe { (api.backend_dev_by_name)(name.as_ptr()) };
        if device.is_null() {
            bail!("draft device {} is not available", name.to_string_lossy());
        }
        devices.extend([device, ptr::null_mut()]);
    }
    let mut model_params: LlamaModelParams = unsafe { (api.model_default_params)() };
    model_params.n_gpu_layers = if use_ane {
        0
    } else {
        options.n_gpu_layers.unwrap_or(config.n_gpu_layers)
    };
    if !devices.is_empty() {
        model_params.devices = devices.as_mut_ptr().cast();
    }
    write_native_log_note(format!(
        "dflash draft load begin path={} device={:?} n_gpu_layers={}",
        path.to_string_lossy(),
        device_name,
        model_params.n_gpu_layers
    ));
    let model = unsafe { (api.model_load_from_file)(path.as_ptr(), model_params) };
    if model.is_null() {
        bail!(
            "failed to load DFlash draft model {}",
            path.to_string_lossy()
        );
    }
    Ok(model)
}

fn draft_context_params(
    api: &LlamaDraftApi,
    target_ctx: *mut Opaque,
    config: &RuntimeConfig,
    lanes: i32,
) -> Result<LlamaContextParams> {
    let mut params = unsafe { (api.context_default_params)() };
    let target_n_ctx = unsafe { (api.n_ctx)(target_ctx) };
    let target_n_batch = unsafe { (api.n_batch)(target_ctx) };
    let target_n_ubatch = unsafe { (api.n_ubatch)(target_ctx) };
    // Every lane can hold one scratch noise block beyond its target context.
    let block_headroom = MAX_BLOCK_SIZE as u32;
    params.n_ctx = target_n_ctx.saturating_add(block_headroom.saturating_mul(lanes as u32));
    (params.n_batch, params.n_ubatch) = draft_batch_sizes(target_n_batch, target_n_ubatch);
    params.n_seq_max = lanes as u32;
    // A quantized V cache turns on flash attention under `Auto`; the native
    // context refuses to initialize when the backend cannot provide it.
    params.type_k = cache_ggml_type("cache_k", config.cache_type_k)?;
    params.type_v = cache_ggml_type("cache_v", config.cache_type_v)?;
    params.flash_attn_type = match config.flash_attn_type {
        crate::config::FlashAttentionType::Auto => LlamaFlashAttnType::Auto,
        crate::config::FlashAttentionType::Disabled => LlamaFlashAttnType::Disabled,
        crate::config::FlashAttentionType::Enabled => LlamaFlashAttnType::Enabled,
    };
    params.kv_unified = true;
    params.ctx_other = target_ctx.cast();
    let threads = config
        .n_threads
        .or_else(|| {
            std::thread::available_parallelism()
                .ok()
                .and_then(|threads| u32::try_from(threads.get()).ok())
        })
        .and_then(|threads| i32::try_from(threads).ok());
    if let Some(threads) = threads {
        params.n_threads = threads;
        params.n_threads_batch = config
            .n_threads_batch
            .and_then(|threads| i32::try_from(threads).ok())
            .unwrap_or(threads);
    }
    Ok(params)
}

/// Resolve a configured cache-type code to the upstream ggml type the draft
/// context stores. Publicly constructed configs can carry codes outside the
/// validated catalog, and the generated `ggml_type` enum has gaps, so an
/// unchecked conversion would be undefined behavior; refuse instead.
fn cache_ggml_type(field: &str, code: u32) -> Result<skippy_ffi::llama_draft::GgmlType> {
    let code = i32::try_from(code)
        .with_context(|| format!("draft {field} cache type {code} exceeds i32"))?;
    skippy_ffi::llama_draft::ggml_type_from_cache_code(code)
        .with_context(|| format!("draft {field} cache type {code} is not a declared ggml type"))
}

/// Draft `(n_batch, n_ubatch)` for a target's batch sizes. Non-causal
/// attention needs the whole noise block in one microbatch, so a small target
/// batch or microbatch must not shrink the draft's below the largest block.
fn draft_batch_sizes(target_n_batch: u32, target_n_ubatch: u32) -> (u32, u32) {
    let block = MAX_BLOCK_SIZE as u32;
    let n_batch = target_n_batch.max(block);
    (n_batch, target_n_ubatch.max(block).min(n_batch))
}

fn meta_usize(model: *const Opaque, key: &str) -> Result<Option<usize>> {
    unsafe { skippy_ffi::llama_model_meta_val_str(model, key) }
        .map(|value| {
            value
                .trim()
                .parse::<usize>()
                .with_context(|| format!("draft metadata {key} is not an integer: {value}"))
        })
        .transpose()
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn positive_usize(value: i32, label: &str) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| anyhow!("{label} must be positive, got {value}"))
}

static NEXT_DFLASH_LINK_ID: AtomicU64 = AtomicU64::new(1);

/// A session's handle to the model's draft. Weak so that the model frees the
/// draft before the target context it borrows from.
pub(crate) struct DFlashSessionLink {
    draft: Weak<Mutex<DFlashDraft>>,
    link_id: u64,
    generation: Arc<AtomicSessionLinkGeneration>,
    seq_id: i32,
    execution_mode: DraftExecutionMode,
    uses_device_features: bool,
    #[cfg(target_os = "macos")]
    ane: Option<Arc<AneDraft>>,
    #[cfg(target_os = "macos")]
    native_head_projection: bool,
    /// The draft's layer read from this stage's input activation, and the
    /// target width.
    pub(crate) input_layer: Option<(u32, usize)>,
    /// The width of the feature rows the draft reads, when it is attached.
    pub(crate) feature_width: Option<usize>,
    /// The target positions this lane's draft holds.
    context: DraftContext,
    stats: DFlashDraftStats,
    /// Hold back the next decode's feature rows until the next proposal.
    defer_next_ingest: bool,
    /// Controls whether decode target rows skip feature capture during paused
    /// adaptive serial calibration.
    capture_state: DFlashCaptureState,
    pending: Option<PendingIngest>,
    last_known_generation: Option<BackendLaneGeneration>,
}

impl DFlashSessionLink {
    pub(crate) fn new(draft: &Arc<Mutex<DFlashDraft>>, seq_id: i32) -> Option<Self> {
        let locked = lock_draft(draft);
        if !locked.owns_lane(seq_id) {
            return None;
        }
        #[cfg(target_os = "macos")]
        let ane = locked.ane.clone();
        #[cfg(target_os = "macos")]
        let native_head_projection = locked.native_head_projection;
        #[cfg(target_os = "macos")]
        let last_known_generation = ane
            .as_ref()
            .and_then(|ane| ane.lane_generation(seq_id).ok())
            .map(BackendLaneGeneration::from);
        #[cfg(not(target_os = "macos"))]
        let last_known_generation = None;
        let input_layer = locked
            .input_layer
            .map(|layer| (layer, locked.n_embd_target));
        let feature_width = locked.n_embd_target;
        let execution_mode = locked.execution_mode();
        let uses_device_features = locked.device_features.is_some();
        drop(locked);
        Some(Self {
            draft: Arc::downgrade(draft),
            link_id: NEXT_DFLASH_LINK_ID.fetch_add(1, Ordering::Relaxed),
            generation: Arc::new(AtomicSessionLinkGeneration::new(
                SessionLinkGeneration::ZERO,
            )),
            seq_id,
            execution_mode,
            uses_device_features,
            #[cfg(target_os = "macos")]
            ane,
            #[cfg(target_os = "macos")]
            native_head_projection,
            input_layer,
            feature_width: Some(feature_width),
            context: DraftContext::empty(),
            stats: DFlashDraftStats::default(),
            defer_next_ingest: false,
            capture_state: DFlashCaptureState::Active,
            pending: None,
            last_known_generation,
        })
    }

    /// A link whose draft is already gone, for tests of session bookkeeping.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn detached(seq_id: i32) -> Self {
        Self {
            draft: Weak::new(),
            link_id: NEXT_DFLASH_LINK_ID.fetch_add(1, Ordering::Relaxed),
            generation: Arc::new(AtomicSessionLinkGeneration::new(
                SessionLinkGeneration::ZERO,
            )),
            seq_id,
            execution_mode: DraftExecutionMode::InBand,
            uses_device_features: false,
            #[cfg(target_os = "macos")]
            ane: None,
            #[cfg(target_os = "macos")]
            native_head_projection: false,
            input_layer: None,
            feature_width: None,
            context: DraftContext::empty(),
            stats: DFlashDraftStats::default(),
            defer_next_ingest: false,
            capture_state: DFlashCaptureState::Active,
            pending: None,
            last_known_generation: None,
        }
    }

    fn on_turn_boundary(&mut self, boundary: TurnBoundaryKind) {
        self.capture_state = DFlashCaptureState::Active;
        match boundary {
            TurnBoundaryKind::Replace
            | TurnBoundaryKind::PrefixRestore
            | TurnBoundaryKind::HealthReset
            | TurnBoundaryKind::OffPrimaryReset => {
                self.pending = None;
                self.defer_next_ingest = false;
            }
            TurnBoundaryKind::Prefill
            | TurnBoundaryKind::RewindReset
            | TurnBoundaryKind::VerifyCommit => {}
        }
    }

    fn current_generation(&self) -> SessionLinkGeneration {
        self.generation.load(Ordering::Acquire)
    }

    fn bump_generation(&self) {
        self.generation.fetch_next(Ordering::AcqRel);
    }

    fn with_draft<R>(&self, operation: impl FnOnce(&mut DFlashDraft, i32) -> R) -> Option<R> {
        let draft = self.draft.upgrade()?;
        let mut draft = lock_draft(&draft);
        Some(operation(&mut draft, self.seq_id))
    }

    #[cfg(target_os = "macos")]
    fn current_ane_generation(&self) -> Option<BackendLaneGeneration> {
        self.ane
            .as_ref()
            .and_then(|ane| ane.lane_generation(self.seq_id).ok())
            .map(BackendLaneGeneration::from)
    }

    #[cfg(not(target_os = "macos"))]
    fn current_ane_generation(&self) -> Option<BackendLaneGeneration> {
        None
    }

    fn refresh_ane_generation(&mut self) {
        self.last_known_generation = self.current_ane_generation();
    }

    fn reconcile_ane_generation_with(
        &mut self,
        current_gen: BackendLaneGeneration,
        target_position: u64,
    ) -> bool {
        let changed = self
            .last_known_generation
            .is_some_and(|known| known != current_gen);
        if changed {
            self.pending = None;
            self.context.cleared(target_position);
            self.bump_generation();
        }
        self.last_known_generation = Some(current_gen);
        changed
    }

    fn reconcile_ane_generation(&mut self, target_position: u64) -> bool {
        let Some(current_gen) = self.current_ane_generation() else {
            return false;
        };
        self.reconcile_ane_generation_with(current_gen, target_position)
    }

    /// Injects held-back feature rows. Every operation that reads or changes
    /// the draft cache calls this first, so the cache always sees the rows in
    /// decode order.
    fn flush_pending(&mut self, target_position: Option<u64>) {
        if let Some(position) = target_position
            && self.reconcile_ane_generation(position)
        {
            return;
        }
        let Some(pending) = self.pending.take() else {
            return;
        };
        let clear_from = self.context.take_clear_for_ingest(pending.truncate_from);
        let started = Instant::now();
        let injected = self.with_draft(|draft, seq_id| {
            if let Some(from) = clear_from {
                draft.truncate(seq_id, i32::try_from(from).unwrap_or(i32::MAX));
            }
            let injected = draft.ingest_features(seq_id, &pending.features, &pending.positions);
            if injected.is_err() {
                draft.clear(seq_id);
            }
            injected
        });
        self.refresh_ane_generation();
        // Only decode rows are deferred.
        self.record_ingest(started);
        self.finish_ingest(injected, pending.end);
        self.bump_generation();
    }

    fn after_target_rows(
        &mut self,
        rows: DecodedRows<'_>,
        span_count: usize,
        phase: TargetPhase,
        end: Option<u64>,
        remote: Option<(DFlashFeatureRows, usize)>,
    ) {
        self.flush_pending(end);
        let defer = std::mem::take(&mut self.defer_next_ingest);
        let count = u64::try_from(span_count).unwrap_or(u64::MAX);
        let Some(end) = end.filter(|end| *end >= count) else {
            write_native_log_note("dflash feature injection skipped: target position unknown");
            self.with_draft(|draft, seq_id| draft.clear(seq_id));
            self.refresh_ane_generation();
            self.context.lose(count);
            self.bump_generation();
            return;
        };
        let start = end - count;
        let truncate_from = match self.context.plan_ingest(start, end) {
            IngestPlan::Ingest { truncate_from } => truncate_from,
            IngestPlan::Skip => {
                self.bump_generation();
                return;
            }
        };
        let (first_row, trailing_positions);
        let positions = match rows {
            DecodedRows::At {
                first_row: row,
                positions,
            } => {
                first_row = row;
                positions
            }
            DecodedRows::Trailing {
                first_row: row,
                count,
            } => {
                first_row = row;
                let end = i32::try_from(end).unwrap_or(i32::MAX);
                let count = i32::try_from(count).unwrap_or(i32::MAX);
                trailing_positions = (end.saturating_sub(count)..end).collect::<Vec<_>>();
                &trailing_positions
            }
        };
        let remote = remote.as_ref().map(|(rows, consumed)| (rows, *consumed));
        // Device rows borrow the current capture buffer. Consume them now;
        // deferred host rows instead own a copy that survives another decode.
        let device_rows = self.uses_device_features;
        if defer && !device_rows && phase == TargetPhase::Decode && span_count <= MAX_BLOCK_SIZE + 1
        {
            let gathered =
                self.with_draft(|draft, _| draft.gather_features(first_row, positions, remote));
            match gathered {
                Some(Ok(features)) => {
                    self.pending = Some(PendingIngest {
                        features: Arc::from(features),
                        positions: Arc::from(positions),
                        end,
                        truncate_from,
                    });
                    self.bump_generation();
                    return;
                }
                Some(Err(error)) => {
                    self.with_draft(|draft, seq_id| draft.clear(seq_id));
                    self.refresh_ane_generation();
                    self.finish_ingest(Some(Err(error)), end);
                    self.bump_generation();
                    return;
                }
                None => return,
            }
        }
        let clear_from = self.context.take_clear_for_ingest(truncate_from);
        let started = Instant::now();
        let injected = self.with_draft(|draft, seq_id| {
            if let Some(from) = clear_from {
                draft.truncate(seq_id, i32::try_from(from).unwrap_or(i32::MAX));
            }
            let injected = draft.ingest(seq_id, first_row, positions, remote);
            if injected.is_err() {
                draft.clear(seq_id);
            }
            injected
        });
        self.refresh_ane_generation();
        if phase == TargetPhase::Decode {
            self.record_ingest(started);
        }
        self.finish_ingest(injected, end);
        self.bump_generation();
    }

    /// Counts one injection of decode rows as draft time.
    fn record_ingest(&mut self, started: Instant) {
        self.stats.ingests += 1;
        self.stats.ingest_us = self.stats.ingest_us.saturating_add(elapsed_us(started));
    }

    fn finish_ingest(&mut self, injected: Option<Result<()>>, end: u64) {
        match injected {
            Some(Ok(())) => self.context.ingested(end),
            Some(Err(error)) => {
                write_native_log_note(format!(
                    "dflash feature injection failed, draft context cleared: {error:#}"
                ));
                self.context.lose(end);
            }
            None => {}
        }
    }
}

/// Locks the draft, recovering it if a panic poisoned the lock. The panic may
/// have interrupted a cache update on any lane, so recovery drops every lane's
/// draft cache; lanes then draft from the context they decode next instead of
/// leaving DFlash off until restart.
fn lock_draft(draft: &Mutex<DFlashDraft>) -> MutexGuard<'_, DFlashDraft> {
    lock_recovering(draft, DFlashDraft::clear_all)
}

fn lock_recovering<T>(mutex: &Mutex<T>, reset: impl FnOnce(&mut T)) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| {
        let mut guard = poisoned.into_inner();
        reset(&mut guard);
        mutex.clear_poison();
        guard
    })
}

/// Which kind of target decode produced the rows a draft ingests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetPhase {
    /// Prompt prefill: context for the draft, not per-window draft work.
    Prefill,
    /// Token decode and verify windows.
    Decode,
}

/// Rows of the last target decode that belong to one session.
pub(crate) enum DecodedRows<'a> {
    /// `count` rows ending at the session's current native position.
    Trailing { first_row: usize, count: usize },
    /// Rows at explicit sequence positions (the first M-RoPE axis).
    At {
        first_row: usize,
        positions: &'a [i32],
    },
}

impl<'a> DecodedRows<'a> {
    pub(crate) fn trailing(first_row: usize, count: usize) -> Self {
        Self::Trailing { first_row, count }
    }

    /// Rows for a prefill chunk. Explicit positions are laid out axis-major,
    /// so the first `count` entries are the sequence positions.
    pub(crate) fn for_prefill(count: usize, positions: &'a [i32]) -> Self {
        if positions.len() >= count && !positions.is_empty() {
            Self::At {
                first_row: 0,
                positions: &positions[..count],
            }
        } else {
            Self::trailing(0, count)
        }
    }

    /// The first batch row and the number of rows.
    fn span(&self) -> (usize, usize) {
        match self {
            Self::Trailing { first_row, count } => (*first_row, *count),
            Self::At {
                first_row,
                positions,
            } => (*first_row, positions.len()),
        }
    }

    pub(crate) fn offset(self, rows: usize) -> Self {
        match self {
            Self::Trailing { first_row, count } => Self::Trailing {
                first_row: first_row + rows,
                count,
            },
            Self::At {
                first_row,
                positions,
            } => Self::At {
                first_row: first_row + rows,
                positions,
            },
        }
    }
}

impl StageSession {
    pub(crate) fn link_dflash(&mut self, draft: &Arc<Mutex<DFlashDraft>>) -> Result<()> {
        let seq_id = self.native_sequence_id()?;
        self.dflash = DFlashSessionLink::new(draft, seq_id);
        self.dflash_after_replace();
        Ok(())
    }

    /// Whether this session can draft with an attached DFlash model.
    pub fn dflash_attached(&self) -> bool {
        self.dflash.is_some()
    }

    /// Drafts tokens that follow `anchor`, the token the target consumes
    /// next. Returns `None` when no draft is attached. A draft failure clears
    /// the lane's draft cache and yields an empty proposal, as does a draft
    /// whose context is empty or has a gap.
    pub fn dflash_propose(
        &mut self,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<DFlashProposal>> {
        if self.dflash.is_none() {
            return Ok(None);
        }
        let anchor_position = self.native_position()?;
        self.dflash_propose_from(anchor, anchor_position, max_tokens)
    }

    /// Where this session's attached draft executes relative to the primary
    /// target device.
    pub fn dflash_execution_mode(&self) -> DraftExecutionMode {
        self.dflash
            .as_ref()
            .map_or(DraftExecutionMode::InBand, |link| link.execution_mode)
    }

    /// Prepares an off-primary draft proposal job under a brief runtime lock.
    /// Returns `Ok(None)` when no off-primary draft backend is attached.
    pub fn dflash_prepare_off_primary_propose(
        &mut self,
        anchor: i32,
        max_drafts: usize,
    ) -> Result<Option<OffPrimaryDraftJob>> {
        #[cfg(target_os = "macos")]
        {
            if self.dflash_execution_mode() != DraftExecutionMode::OffPrimary {
                return Ok(None);
            }
            let anchor_position = self.native_position()?;
            self.dflash_prepare_off_primary_propose_from(anchor, anchor_position, max_drafts)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (anchor, max_drafts);
            Ok(None)
        }
    }

    /// Prepares an off-primary draft proposal job anchored at a caller-verified
    /// `anchor_position` (for example right after verify/repair commits).
    pub fn dflash_prepare_off_primary_propose_at(
        &mut self,
        anchor: i32,
        anchor_position: u64,
        max_drafts: usize,
    ) -> Result<Option<OffPrimaryDraftJob>> {
        #[cfg(target_os = "macos")]
        {
            if self.dflash_execution_mode() != DraftExecutionMode::OffPrimary {
                return Ok(None);
            }
            self.dflash_prepare_off_primary_propose_from(anchor, anchor_position, max_drafts)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (anchor, anchor_position, max_drafts);
            Ok(None)
        }
    }

    #[cfg(target_os = "macos")]
    fn dflash_prepare_off_primary_propose_from(
        &mut self,
        anchor: i32,
        anchor_position: u64,
        max_drafts: usize,
    ) -> Result<Option<OffPrimaryDraftJob>> {
        let _ = i32::try_from(anchor_position).context("anchor position exceeds i32")?;
        let Some(link) = self.dflash.as_mut() else {
            return Ok(None);
        };
        let Some(ane) = link.ane.clone() else {
            return Ok(None);
        };
        let native_head_projection = link.native_head_projection;
        let ane_lane_generation = ane.lane_generation(link.seq_id)?;
        link.reconcile_ane_generation_with(ane_lane_generation.into(), anchor_position);
        let pending = link.pending.clone();
        let pending_clear_from = pending
            .as_ref()
            .and_then(|p| link.context.peek_clear_for_ingest(p.truncate_from));
        let context_can_propose = link.context.can_propose(anchor_position)
            || pending.as_ref().is_some_and(|p| {
                link.context
                    .can_propose_with_pending(anchor_position, p.end)
            });
        let can_propose = max_drafts > 0 && context_can_propose;
        let initial_propose_clear_from = if context_can_propose {
            if let Some(pending) = pending.as_ref() {
                (pending.end > anchor_position).then_some(anchor_position)
            } else {
                link.context.peek_clear_for_propose(anchor_position)
            }
        } else {
            None
        };
        let propose_clear_from = if can_propose {
            initial_propose_clear_from
        } else {
            None
        };
        let consumed_pending = pending.is_some();
        let consumed_clear = pending_clear_from.is_some() || propose_clear_from.is_some();
        if !can_propose && !consumed_pending && !consumed_clear {
            return Ok(None);
        }
        let supported_batch_lanes = ane.supported_batch_lanes();
        Ok(Some(OffPrimaryDraftJob::new(Box::new(
            ane::PreparedAneDraft {
                ane,
                supported_batch_lanes,
                native_head_projection,
                link_id: link.link_id,
                expected_link_generation: link.current_generation(),
                live_link_generation: Arc::clone(&link.generation),
                seq_id: link.seq_id,
                ane_lane_generation,
                anchor,
                anchor_position,
                max_drafts,
                pending,
                pending_clear_from,
                context_can_propose,
                can_propose,
                initial_propose_clear_from,
                propose_clear_from,
                consumed_pending,
                consumed_clear,
            },
        ))))
    }

    /// Commits an [`UncommittedOffPrimaryDraft`] into this session's draft
    /// context and statistics, returning any produced draft output and total
    /// compute microseconds. If the session has no active draft link, the
    /// draft belongs to a different session link or stale generation, or the
    /// draft failed, the backend lane is aborted cleanly without corrupting the
    /// live session.
    pub fn dflash_commit_off_primary_draft(
        &mut self,
        draft: UncommittedOffPrimaryDraft,
    ) -> (Option<OffPrimaryDraftOutput>, u64) {
        let Some(link) = self.dflash.as_mut() else {
            let compute_us = draft.compute_us();
            drop(draft);
            return (None, compute_us);
        };
        if draft.link_id() != link.link_id
            || draft.seq_id() != link.seq_id
            || draft.link_generation() != link.current_generation()
        {
            let compute_us = draft.compute_us();
            drop(draft);
            return (None, compute_us);
        }
        let disarmed = draft.disarm_and_take();
        if disarmed.disposition != OffPrimaryExecutionDisposition::Executed {
            return (None, disarmed.compute_us);
        }
        if disarmed.consumed_pending {
            link.pending = None;
        }
        if disarmed.consumed_clear {
            link.context.clear_dirty();
        }
        if let Some(receipt) = disarmed.ingest_receipt {
            link.stats.ingests += 1;
            link.stats.ingest_us = link.stats.ingest_us.saturating_add(receipt.ingest_us);
            link.finish_ingest(Some(Ok(())), receipt.next_position);
        }
        link.stats.proposals += 1;
        let committed_output = match disarmed.output {
            Ok(Some(body)) => {
                link.context.truncated(disarmed.anchor_position);
                let non_empty = match &body {
                    OffPrimaryDraftOutput::Tokens(tokens) => !tokens.is_empty(),
                    OffPrimaryDraftOutput::Hidden(_) => true,
                };
                if non_empty {
                    link.context.mark_dirty_from(disarmed.anchor_position);
                }
                Some(body)
            }
            Ok(None) => {
                if disarmed.ingest_receipt.is_none()
                    && (disarmed.consumed_pending || disarmed.can_propose)
                {
                    disarmed
                        .abort
                        .abort_lane(disarmed.seq_id, disarmed.ane_lane_generation);
                    link.pending = None;
                    link.context.cleared(disarmed.anchor_position);
                    link.refresh_ane_generation();
                }
                None
            }
            Err(error) => {
                write_native_log_note(format!(
                    "dflash off-primary proposal failed, draft context cleared: {error:#}"
                ));
                disarmed
                    .abort
                    .abort_lane(disarmed.seq_id, disarmed.ane_lane_generation);
                link.pending = None;
                link.context.cleared(disarmed.anchor_position);
                link.refresh_ane_generation();
                None
            }
        };
        link.stats.propose_us = link.stats.propose_us.saturating_add(disarmed.compute_us);
        link.bump_generation();
        (committed_output, disarmed.compute_us)
    }

    /// Aborts an uncommitted off-primary draft. Drops the RAII guard first and
    /// clears session pending/context only when the draft matches the current
    /// session link/generation and the abort cleared the lane, an external
    /// generation mismatch is detected, or the draft is non-ANE.
    pub fn dflash_abort_off_primary_draft(&mut self, draft: UncommittedOffPrimaryDraft) {
        let anchor_position = draft.anchor_position();
        let draft_link_id = draft.link_id();
        let draft_link_generation = draft.link_generation();
        let touched_backend = draft.disposition() == OffPrimaryExecutionDisposition::Executed;
        let gen_before = self
            .dflash
            .as_ref()
            .and_then(DFlashSessionLink::current_ane_generation);
        drop(draft);
        if !touched_backend {
            return;
        }
        if let Some(link) = self.dflash.as_mut() {
            if draft_link_id != link.link_id || draft_link_generation != link.current_generation() {
                return;
            }
            let gen_after = link.current_ane_generation();
            let should_clear = match (gen_before, gen_after) {
                (Some(before), Some(after)) => {
                    before != after || link.last_known_generation != Some(after)
                }
                _ => true,
            };
            if should_clear {
                link.pending = None;
                link.context.cleared(anchor_position);
                link.bump_generation();
            }
            link.last_known_generation = gen_after;
        }
    }

    /// Resets uncommitted off-primary draft state when an off-primary batch
    /// execution fails before producing an `UncommittedOffPrimaryDraft`.
    pub fn dflash_reset_off_primary_state(&mut self, anchor_position: u64) {
        let Some(link) = self.dflash.as_mut() else {
            return;
        };
        link.pending = None;
        link.defer_next_ingest = false;
        link.on_turn_boundary(TurnBoundaryKind::OffPrimaryReset);
        link.with_draft(|draft, seq_id| draft.clear(seq_id));
        link.refresh_ane_generation();
        link.context.cleared(anchor_position);
        link.bump_generation();
    }

    /// Drafts tokens that follow `anchor` at `anchor_position`, for a split
    /// final stage whose target has already decoded past the anchor: rows the
    /// target verified beyond it are dropped from the draft first. Returns
    /// `None` when no draft is attached.
    pub fn dflash_propose_at(
        &mut self,
        anchor: i32,
        anchor_position: u64,
        max_tokens: usize,
    ) -> Result<Option<DFlashProposal>> {
        self.dflash_propose_from(anchor, anchor_position, max_tokens)
    }

    fn dflash_propose_from(
        &mut self,
        anchor: i32,
        anchor_position: u64,
        max_tokens: usize,
    ) -> Result<Option<DFlashProposal>> {
        let Some(link) = self.dflash.as_mut() else {
            return Ok(None);
        };
        let started = Instant::now();
        // Rows held back for this proposal go in first; their time is part
        // of this block's draft time.
        link.flush_pending(Some(anchor_position));
        link.stats.proposals += 1;
        // A draft missing any earlier target row proposes noise; the target
        // decodes this step serially instead. Zero-width probes skip proposing
        // without discarding pending dirty-row clears.
        if max_tokens == 0 || !link.context.can_propose(anchor_position) {
            link.bump_generation();
            return Ok(Some(DFlashProposal {
                tokens: Vec::new(),
                proposal_compute_us: elapsed_us(started),
            }));
        }
        let position = i32::try_from(anchor_position).context("anchor position exceeds i32")?;
        let clear_from = link
            .context
            .take_clear_for_propose(anchor_position)
            .map(|p| i32::try_from(p).unwrap_or(i32::MAX));
        let propose_started = Instant::now();
        let model_owner = self._model_owner.as_deref();
        let tokens = link.with_draft(|draft, seq_id| {
            let tokens = draft.propose(
                seq_id,
                position,
                anchor,
                max_tokens,
                clear_from,
                model_owner,
            );
            if tokens.is_err() {
                draft.clear(seq_id);
            }
            tokens
        });
        link.refresh_ane_generation();
        let tokens = match tokens {
            Some(Ok(tokens)) => {
                link.context.truncated(anchor_position);
                if !tokens.is_empty() {
                    link.context.mark_dirty_from(anchor_position);
                }
                Some(tokens)
            }
            Some(Err(error)) => {
                write_native_log_note(format!(
                    "dflash proposal failed, draft context cleared: {error:#}"
                ));
                link.context.cleared(anchor_position);
                Some(Vec::new())
            }
            None => None,
        };
        link.stats.propose_us = link
            .stats
            .propose_us
            .saturating_add(elapsed_us(propose_started));
        link.bump_generation();
        Ok(tokens.map(|tokens| DFlashProposal {
            tokens,
            proposal_compute_us: elapsed_us(started),
        }))
    }

    /// Holds back the feature rows of this session's next target decode until
    /// its next proposal, instead of injecting them right after the decode. A
    /// split final stage uses this to send stage 0 its verdict before it
    /// spends any draft time. The draft sees the same rows in the same
    /// batches either way, so proposals do not change.
    pub fn dflash_defer_next_ingest(&mut self) {
        if let Some(link) = self.dflash.as_mut() {
            link.defer_next_ingest = true;
        }
    }

    /// Sets the DFlash feature-capture mode for decode steps.
    pub fn dflash_set_capture_mode(&mut self, mode: DFlashCaptureMode<'_>) {
        if let Some(link) = self.dflash.as_mut() {
            link.capture_state = match mode {
                DFlashCaptureMode::Active => DFlashCaptureState::Active,
                DFlashCaptureMode::SuspendedClearDraftKv(_) => {
                    DFlashCaptureState::SuspendedClearDraftKv
                }
            };
        }
    }

    /// Current DFlash feature-capture state, or `None` when no draft is attached.
    pub fn dflash_capture_mode(&self) -> Option<DFlashCaptureState> {
        self.dflash.as_ref().map(|link| link.capture_state)
    }

    /// Whether feature rows are waiting for the next proposal.
    pub fn dflash_ingest_pending(&self) -> bool {
        self.dflash
            .as_ref()
            .is_some_and(|link| link.pending.is_some())
    }

    /// Where this session's draft spent its time since it was last activated.
    /// `None` without a draft.
    pub fn dflash_draft_stats(&self) -> Option<DFlashDraftStats> {
        self.dflash.as_ref().map(|link| link.stats)
    }

    /// Feeds the target features of this session's rows in the last prefill
    /// chunk to the draft. Their injection is not counted as draft time.
    pub(crate) fn dflash_after_prefill(&mut self, rows: DecodedRows<'_>) {
        if let Some(link) = self.dflash.as_mut() {
            link.on_turn_boundary(TurnBoundaryKind::Prefill);
        }
        self.dflash_after_target(rows, TargetPhase::Prefill);
    }

    /// Feeds the target features of this session's rows in the last decode to
    /// the draft.
    pub(crate) fn dflash_after_decode(&mut self, rows: DecodedRows<'_>) {
        self.dflash_after_target(rows, TargetPhase::Decode);
    }

    fn dflash_after_target(&mut self, rows: DecodedRows<'_>, phase: TargetPhase) {
        if self.dflash_unattended()
            || (phase == TargetPhase::Decode
                && self
                    .dflash
                    .as_ref()
                    .is_some_and(|link| link.capture_state.is_suspended()))
        {
            let end = self.native_position().ok();
            self.dflash_after_unattended(rows.span().1, end);
            return;
        }
        let (span_row, span_count) = rows.span();
        let remote = match self.dflash_split.as_mut() {
            Some(split) => {
                split.after_decode(span_row, span_count);
                split.remote.take()
            }
            None => None,
        };
        // Earlier stages' rows are consumed in decode order; keep the rest
        // for a decode that continues the same message.
        if let Some((rows, consumed)) = &remote
            && consumed + span_count < rows.rows()
            && let Some(split) = self.dflash_split.as_mut()
        {
            split.remote = Some((rows.clone(), consumed + span_count));
        }
        if self.dflash.is_none() {
            return;
        }
        // The target's position after the decode bounds the rows it added.
        let end = self.native_position().ok();
        let Some(link) = self.dflash.as_mut() else {
            return;
        };
        link.after_target_rows(rows, span_count, phase, end, remote);
        link.bump_generation();
    }

    /// Rows of the last target decode that the draft never attends: nothing
    /// is captured or ingested for them. A drafting stage drops whatever its
    /// draft held, all of it older still, and starts a new run after these
    /// rows, which is not a loss.
    fn dflash_after_unattended(&mut self, rows: usize, end: Option<u64>) {
        if let Some(split) = self.dflash_split.as_mut() {
            split.drop_unattended_rows();
        }
        let Some(link) = self.dflash.as_mut() else {
            return;
        };
        link.pending = None;
        link.defer_next_ingest = false;
        link.with_draft(|draft, seq_id| draft.clear(seq_id));
        link.refresh_ane_generation();
        let count = u64::try_from(rows).unwrap_or(u64::MAX);
        match end.filter(|end| *end >= count) {
            Some(end) => link.context.restarted_at(end),
            None => {
                write_native_log_note("dflash unattended rows: target position unknown");
                link.context.lose(count);
            }
        }
        link.bump_generation();
    }

    /// Keeps the draft cache no longer than a rewound target session.
    pub(crate) fn dflash_after_rewind(&mut self) {
        if self.dflash.is_none() {
            return;
        }
        let position = self.native_position().ok();
        self.dflash_after_rewind_to(position);
    }

    fn dflash_after_rewind_to(&mut self, position: Option<u64>) {
        let Some(link) = self.dflash.as_mut() else {
            return;
        };
        if position.is_none_or(|pos| pos == 0) {
            link.on_turn_boundary(TurnBoundaryKind::RewindReset);
        }
        if let Some(pos) = position
            && link.pending.is_some()
        {
            if link.reconcile_ane_generation(pos) {
                return;
            }
            if let Some(pending) = link.pending.as_mut() {
                if pending.end <= pos {
                    link.bump_generation();
                    return;
                }
                let count = pending.positions.len();
                let start = pending.end.saturating_sub(count as u64);
                if pos > start && count > 0 && pending.features.len().is_multiple_of(count) {
                    let keep = usize::try_from(pos - start).unwrap_or(0).min(count);
                    let stride = pending.features.len() / count;
                    pending.positions = Arc::from(&pending.positions[..keep]);
                    pending.features = Arc::from(&pending.features[..keep * stride]);
                    pending.end = pos;
                    link.bump_generation();
                    return;
                }
                let truncate_from = pending.truncate_from;
                link.pending = None;
                if let Some(from) = truncate_from {
                    link.context.mark_dirty_from(from);
                }
            }
        }
        link.flush_pending(position);
        match position.and_then(|position| i32::try_from(position).ok().map(|p| (position, p))) {
            Some((position, _native)) => {
                if let Some(clear_from) = link.context.take_clear_for_rewind(position) {
                    let clear_native = i32::try_from(clear_from).unwrap_or(i32::MAX);
                    link.with_draft(|draft, seq_id| draft.truncate(seq_id, clear_native));
                }
                link.refresh_ane_generation();
                link.context.truncated(position);
            }
            None => {
                link.with_draft(|draft, seq_id| draft.clear(seq_id));
                link.refresh_ane_generation();
                link.context.lose(0);
            }
        }
        link.bump_generation();
    }

    /// Batched accepted-only DFlash feature ingestion after `verify_batch_sampled`.
    ///
    /// Ingests only `entry.accepted_rows` (`base..base + accepted_rows`) per lane
    /// in a single batched `DeviceFeatures::ingest_batch` or coalesced host
    /// `DraftBatch` decode, avoiding both rejected-row writes and per-lane
    /// `skippy_session_position` FFI calls.
    pub(crate) fn dflash_after_verify_batch(entries: &mut [VerifyIngestEntry<'_>]) {
        if entries.is_empty() {
            return;
        }
        struct PlannedLane {
            entry_index: usize,
            seq_id: i32,
            first_row: usize,
            positions: Vec<i32>,
            end: u64,
            truncate_from: Option<u64>,
            clear_from: Option<u64>,
            defer_ane: bool,
        }
        enum LaneVerifyOutcome {
            Deferred(Result<Vec<f32>>),
            Ingested(Result<()>),
        }
        let mut draft_arc: Option<SharedDFlashDraft> = None;
        let mut planned = Vec::with_capacity(entries.len());
        for (entry_index, entry) in entries.iter_mut().enumerate() {
            if entry.session.dflash_unattended() {
                let end = Some(entry.session.token_count);
                entry
                    .session
                    .dflash_after_unattended(entry.accepted_rows, end);
                continue;
            }
            let Some(link) = entry.session.dflash.as_mut() else {
                continue;
            };
            let Some(lane_draft) = link.draft.upgrade() else {
                continue;
            };
            let shared_draft = draft_arc.get_or_insert_with(|| Arc::clone(&lane_draft));
            if !Arc::ptr_eq(shared_draft, &lane_draft) {
                continue;
            }
            link.flush_pending(Some(entry.base));
            link.defer_next_ingest = false;
            link.on_turn_boundary(TurnBoundaryKind::VerifyCommit);
            let count = u64::try_from(entry.accepted_rows).unwrap_or(u64::MAX);
            let Some(end) = entry.base.checked_add(count) else {
                link.with_draft(|draft, seq_id| draft.clear(seq_id));
                link.refresh_ane_generation();
                link.context.lose(count);
                link.bump_generation();
                continue;
            };
            let truncate_from = match link.context.plan_ingest(entry.base, end) {
                IngestPlan::Ingest { truncate_from } => truncate_from,
                IngestPlan::Skip => {
                    link.bump_generation();
                    continue;
                }
            };
            #[cfg(target_os = "macos")]
            let is_ane_lane = link.ane.is_some();
            #[cfg(not(target_os = "macos"))]
            let is_ane_lane = false;
            let defer_ane =
                is_ane_lane && entry.accepted_rows > 0 && entry.accepted_rows <= MAX_BLOCK_SIZE + 1;
            let clear_from = if defer_ane {
                None
            } else {
                link.context.take_clear_for_ingest(truncate_from)
            };
            let Ok(start_i32) = i32::try_from(entry.base) else {
                link.with_draft(|draft, seq_id| draft.clear(seq_id));
                link.refresh_ane_generation();
                link.context.lose(count);
                link.bump_generation();
                continue;
            };
            let Ok(end_i32) = i32::try_from(end) else {
                link.with_draft(|draft, seq_id| draft.clear(seq_id));
                link.refresh_ane_generation();
                link.context.lose(count);
                link.bump_generation();
                continue;
            };
            let positions: Vec<i32> = (start_i32..end_i32).collect();
            planned.push(PlannedLane {
                entry_index,
                seq_id: link.seq_id,
                first_row: entry.first_row,
                positions,
                end,
                truncate_from,
                clear_from,
                defer_ane,
            });
        }
        let Some(draft_arc) = draft_arc.filter(|_| !planned.is_empty()) else {
            return;
        };
        let started = Instant::now();
        let lane_outcomes: Vec<LaneVerifyOutcome> = {
            let mut draft = lock_draft(&draft_arc);
            #[cfg(target_os = "macos")]
            let is_ane = draft.ane.is_some();
            #[cfg(not(target_os = "macos"))]
            let is_ane = false;
            if is_ane {
                planned
                    .iter()
                    .map(|lane| {
                        if lane.defer_ane {
                            let gathered =
                                draft.gather_features(lane.first_row, &lane.positions, None);
                            if gathered.is_err() {
                                draft.clear(lane.seq_id);
                            }
                            return LaneVerifyOutcome::Deferred(gathered);
                        }
                        if let Some(from) = lane.clear_from {
                            draft.truncate(lane.seq_id, i32::try_from(from).unwrap_or(i32::MAX));
                        }
                        let res = if lane.positions.is_empty() {
                            Ok(())
                        } else {
                            draft.ingest(lane.seq_id, lane.first_row, &lane.positions, None)
                        };
                        if res.is_err() {
                            draft.clear(lane.seq_id);
                        }
                        LaneVerifyOutcome::Ingested(res)
                    })
                    .collect()
            } else {
                for lane in &planned {
                    if let Some(from) = lane.clear_from {
                        draft.truncate(lane.seq_id, i32::try_from(from).unwrap_or(i32::MAX));
                    }
                }
                let result = if let Some(device) = draft.device_features.as_mut() {
                    let device_lanes: Result<Vec<_>> = planned
                        .iter()
                        .map(|lane| {
                            Ok(device_features::DeviceIngestLane {
                                seq_id: SeqId::new(lane.seq_id)
                                    .context("draft seq_id must be non-negative")?,
                                first_row: lane.first_row,
                                positions: &lane.positions,
                            })
                        })
                        .collect();
                    device_lanes.and_then(|lanes| device.ingest_batch(&lanes).map(|_| ()))
                } else {
                    let host_lanes: Vec<(i32, usize, Vec<i32>)> = planned
                        .iter()
                        .map(|lane| (lane.seq_id, lane.first_row, lane.positions.clone()))
                        .collect();
                    draft.ingest_host_batch(&host_lanes)
                };
                if result.is_err() {
                    for lane in &planned {
                        draft.clear(lane.seq_id);
                    }
                }
                planned
                    .iter()
                    .map(|_| {
                        LaneVerifyOutcome::Ingested(match &result {
                            Ok(()) => Ok(()),
                            Err(error) => Err(anyhow!("{error:#}")),
                        })
                    })
                    .collect()
            }
        };
        let immediate_lanes = lane_outcomes
            .iter()
            .filter(|outcome| matches!(outcome, LaneVerifyOutcome::Ingested(_)))
            .count();
        let elapsed_share = if immediate_lanes > 0 {
            elapsed_us(started) / immediate_lanes as u64
        } else {
            0
        };
        for (lane, lane_outcome) in planned.into_iter().zip(lane_outcomes) {
            let link = entries[lane.entry_index]
                .session
                .dflash
                .as_mut()
                .expect("checked attached draft");
            match lane_outcome {
                LaneVerifyOutcome::Deferred(Ok(features)) => {
                    link.pending = Some(PendingIngest {
                        features: Arc::from(features),
                        positions: Arc::from(lane.positions),
                        end: lane.end,
                        truncate_from: lane.truncate_from,
                    });
                }
                LaneVerifyOutcome::Deferred(Err(error)) => {
                    link.refresh_ane_generation();
                    link.finish_ingest(Some(Err(error)), lane.end);
                }
                LaneVerifyOutcome::Ingested(lane_result) => {
                    link.refresh_ane_generation();
                    link.stats.ingests += 1;
                    link.stats.ingest_us = link.stats.ingest_us.saturating_add(elapsed_share);
                    match lane_result {
                        Ok(()) => link.finish_ingest(Some(Ok(())), lane.end),
                        Err(error) => link.finish_ingest(Some(Err(error)), lane.end),
                    }
                }
            }
            link.bump_generation();
        }
    }

    /// Resets DFlash state after an L2 resident or L3 imported prefix restore
    /// and re-anchors the local sliding context at `restored_tokens`.
    pub fn dflash_on_prefix_restore(&mut self, restored_tokens: usize) {
        if let Some(split) = self.dflash_split.as_mut() {
            split.clear();
        }
        let Some(link) = self.dflash.as_mut() else {
            return;
        };
        link.pending = None;
        link.defer_next_ingest = false;
        link.on_turn_boundary(TurnBoundaryKind::PrefixRestore);
        link.with_draft(|draft, seq_id| draft.clear(seq_id));
        link.refresh_ane_generation();
        let position = u64::try_from(restored_tokens).unwrap_or(u64::MAX);
        if position > 0 {
            write_native_log_note(format!(
                "dflash draft re-anchored at position {position} after prefix restore"
            ));
        }
        link.context.reanchor_at(position);
        link.bump_generation();
    }

    /// Forgets draft context after the target state was replaced without a
    /// decode (reset, cache restore, or imported state). A target restored
    /// past position 0 leaves the draft without the restored prefix; it
    /// drafts again from the rows decoded after it.
    pub(crate) fn dflash_after_replace(&mut self) {
        if let Some(split) = self.dflash_split.as_mut() {
            split.clear();
        }
        if self.dflash.is_none() {
            return;
        }
        let position = self.native_position().ok();
        let Some(link) = self.dflash.as_mut() else {
            return;
        };
        // The cache is cleared below; held-back rows are moot.
        link.pending = None;
        link.defer_next_ingest = false;
        link.on_turn_boundary(TurnBoundaryKind::Replace);
        link.with_draft(|draft, seq_id| draft.clear(seq_id));
        link.refresh_ane_generation();
        match position {
            Some(position) => {
                if position > 0 {
                    write_native_log_note(format!(
                        "dflash draft restarts at position {position}: the target was restored there, so the draft drafts from the rows decoded after it"
                    ));
                }
                link.context.restarted_at(position);
            }
            None => link.context.lose(0),
        }
        link.bump_generation();
    }

    /// Feature rows this session's draft lost and its context resets, since
    /// the session was last activated. `None` without a draft.
    pub fn dflash_health(&self) -> Option<DFlashHealth> {
        self.dflash.as_ref().map(|link| link.context.health())
    }

    /// The draft's loss counters when they grew since the last call.
    pub fn dflash_take_new_losses(&mut self) -> Option<DFlashHealth> {
        self.dflash.as_mut()?.context.take_new_losses()
    }

    /// Starts this session's loss counters over, for a new request.
    pub fn dflash_reset_health(&mut self) {
        if let Some(link) = self.dflash.as_mut() {
            link.context.reset_health();
            link.stats = DFlashDraftStats::default();
            link.on_turn_boundary(TurnBoundaryKind::HealthReset);
        }
        if let Some(split) = self.dflash_split.as_mut() {
            split.clear();
            split.rows_dropped = 0;
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl StageSession {
    /// A session without native state whose DFlash draft is already gone,
    /// for tests of split DFlash bookkeeping above the runtime.
    pub fn detached_dflash_for_test() -> Self {
        Self {
            raw: ptr::null_mut(),
            token_count: 0,
            terminal_stage: true,
            batched_activation_exports: true,
            dflash: Some(DFlashSessionLink::detached(0)),
            dflash_split: None,
            _model_owner: None,
        }
    }

    /// The earlier stages' feature rows waiting for this session's next
    /// decode.
    pub fn dflash_remote_features_for_test(&self) -> Option<&DFlashFeatureRows> {
        self.dflash_split
            .as_ref()
            .and_then(|split| split.remote.as_ref())
            .map(|(rows, _)| rows)
    }

    /// Records that `rows` target rows never reached this session's draft.
    pub fn dflash_lose_rows_for_test(&mut self, rows: u64) {
        if let Some(link) = self.dflash.as_mut() {
            link.context.lose(rows);
        }
    }
}

/// Draft storage owned by a target model.
pub(crate) type SharedDFlashDraft = Arc<Mutex<DFlashDraft>>;

/// Attached DFlash draft plus immutable attach-time capabilities cached so
/// lock-free queries on [`StageModel`] never acquire `Mutex<DFlashDraft>`.
pub(crate) struct DFlashAttachment {
    pub(crate) draft: SharedDFlashDraft,
    info: DFlashDraftInfo,
    backend_readout_enabled: bool,
    execution_mode: DraftExecutionMode,
    off_primary_telemetry: Option<OffPrimaryTelemetry>,
}

impl DFlashAttachment {
    pub(crate) fn new(draft: DFlashDraft) -> Self {
        let info = draft.info().clone();
        let backend_readout_enabled = draft.backend_readout.is_some();
        let execution_mode = draft.execution_mode();
        #[cfg(target_os = "macos")]
        let off_primary_telemetry = draft.ane.as_ref().map(ane::telemetry_from_arc);
        #[cfg(not(target_os = "macos"))]
        let off_primary_telemetry = None;
        Self {
            draft: Arc::new(Mutex::new(draft)),
            info,
            backend_readout_enabled,
            execution_mode,
            off_primary_telemetry,
        }
    }
}

/// One lane's accepted target verification rows for batched DFlash ingestion.
pub(crate) struct VerifyIngestEntry<'a> {
    pub(crate) session: &'a mut StageSession,
    pub(crate) base: u64,
    pub(crate) first_row: usize,
    pub(crate) accepted_rows: usize,
}

impl StageModel {
    /// Attaches a DFlash or DFlash2 draft to this complete target model using
    /// [`DFlashExecutionPolicy::from_env`].
    ///
    /// Attach before creating serving sessions: only sessions created
    /// afterwards mirror their target positions into the draft.
    pub fn attach_dflash_draft(
        &mut self,
        path: impl AsRef<Path>,
        options: &DFlashDraftOptions,
        config: &RuntimeConfig,
    ) -> Result<DFlashDraftInfo> {
        self.attach_dflash_draft_with_policy(
            path,
            options,
            DFlashExecutionPolicy::from_env(),
            config,
        )
    }

    /// Attaches a DFlash or DFlash2 draft with an explicit [`DFlashExecutionPolicy`].
    pub fn attach_dflash_draft_with_policy(
        &mut self,
        path: impl AsRef<Path>,
        options: &DFlashDraftOptions,
        policy: DFlashExecutionPolicy,
        config: &RuntimeConfig,
    ) -> Result<DFlashDraftInfo> {
        if self.raw_model().is_null() {
            bail!("cannot attach a DFlash draft to a null model");
        }
        if self.dflash_draft().is_some() {
            bail!("a DFlash draft is already attached");
        }
        // Every lane shares one target context; a scratch session exposes it
        // and refreshes any installed stage program for layer capture.
        let probe = self.create_session()?;
        let target_ctx: *mut Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(probe.raw) }.cast();
        if target_ctx.is_null() {
            bail!("target session has no llama context");
        }
        let draft = DFlashDraft::open(
            target_ctx,
            path.as_ref(),
            self.source_gguf(),
            options,
            policy,
            config,
            &self.inner,
        )?;
        let attachment = DFlashAttachment::new(draft);
        let info = attachment.info.clone();
        refresh_target_program(&probe)?;
        drop(probe);
        self.install_dflash_draft(attachment)?;
        Ok(info)
    }

    /// The attached DFlash draft, if any.
    pub fn dflash_info(&self) -> Option<DFlashDraftInfo> {
        self.dflash_attachment()
            .map(|attachment| attachment.info.clone())
    }

    /// Whether the attached draft uses backend sampling rather than requesting
    /// host logits. DFlash2's lattice readout is independent of this path.
    pub fn dflash_backend_readout_enabled(&self) -> bool {
        self.dflash_attachment()
            .is_some_and(|attachment| attachment.backend_readout_enabled)
    }

    /// Observed backend token rows and rows that fell back to host logits for
    /// the attached draft's lifetime. Attachment alone does not prove offload.
    pub fn dflash_backend_readout_rows(&self) -> (u64, u64) {
        self.dflash_draft().map_or((0, 0), |draft| {
            lock_draft(draft)
                .backend_readout
                .as_ref()
                .map_or((0, 0), backend_readout::BackendReadout::rows)
        })
    }

    /// Feature rows consumed directly from the target's device capture buffer.
    pub fn dflash_device_feature_rows(&self) -> u64 {
        self.dflash_draft().map_or(0, |draft| {
            lock_draft(draft)
                .device_features
                .as_ref()
                .map_or(0, device_features::DeviceFeatures::rows)
        })
    }

    /// Where the attached DFlash draft executes relative to the primary target
    /// device.
    pub fn dflash_execution_mode(&self) -> DraftExecutionMode {
        self.dflash_attachment()
            .map_or(DraftExecutionMode::InBand, |attachment| {
                attachment.execution_mode
            })
    }

    /// Returns a lock-free `Weak`-backed telemetry handle reporting off-primary
    /// queue occupancy and ETA without extending the backend's lifetime.
    pub fn dflash_off_primary_telemetry(&self) -> Option<OffPrimaryTelemetry> {
        self.dflash_attachment()
            .and_then(|attachment| attachment.off_primary_telemetry.clone())
    }

    fn ensure_output_head_projector(&self) -> Result<bool> {
        if self.inner.has_output_head_projector() {
            return Ok(true);
        }
        if !self.has_native_model() {
            return Ok(false);
        }
        if let Some(model_ctx_fn) = skippy_ffi::skippy_model_llama_context_fn() {
            let target_ctx = unsafe { (model_ctx_fn)(self.raw_model()) };
            if !target_ctx.is_null() {
                return self
                    .inner
                    .ensure_output_head_projector_with_ctx(target_ctx.cast_mut().cast());
            }
        }
        Ok(false)
    }

    /// Projects `[rows, width]` hidden states from a body-only draft into
    /// caller-owned `out_tokens` using the target model's native output head.
    pub fn dflash_project_output_head_into(
        &self,
        hidden: HiddenMatrixView<'_>,
        out_tokens: &mut [TokenId],
    ) -> Result<()> {
        let _ = self.ensure_output_head_projector()?;
        self.inner.project_output_head_into(hidden, out_tokens)
    }

    /// Projects a batch of `[rows, width]` hidden states from body-only
    /// off-primary draft lanes in one synchronous primary-device `output.weight`
    /// pass (called under the caller's already-held runtime lock).
    pub fn dflash_project_output_head_batch(
        &self,
        hidden: HiddenMatrixView<'_>,
    ) -> Result<Vec<TokenId>> {
        let _ = self.ensure_output_head_projector()?;
        self.inner.project_output_head_batch(hidden)
    }
}

/// Reinstalls a stage program after layer capture changed the target's
/// computation; a no-op for targets without an installed program.
fn refresh_target_program(session: &StageSession) -> Result<()> {
    let mut error = ptr::null_mut();
    let status =
        unsafe { skippy_ffi::skippy_session_begin_external_decode(session.raw, &mut error) };
    ensure_ok(status, error)?;
    let mut error = ptr::null_mut();
    let status = unsafe { skippy_ffi::skippy_session_end_external_decode(session.raw, &mut error) };
    ensure_ok(status, error)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every runtime the host ships carries the draft-context entry points,
    /// whichever C++ decoration its toolchain gives the `llama-ext.h` ones.
    #[test]
    fn the_loaded_runtime_exports_the_draft_context_api() {
        crate::test_support::require_native_runtime();
        assert!(skippy_ffi::llama_draft::llama_draft_api().is_some());
    }

    #[test]
    fn a_draft_reading_the_head_input_needs_a_target_that_publishes_it() {
        let ids = [2, 14, 26, 34, 40];
        assert!(check_head_input(&ids, 40, |_| true).is_ok());
        let refused = check_head_input(&ids, 40, |lid| lid != 40).unwrap_err();
        assert!(
            refused.to_string().contains("does not publish"),
            "{refused}"
        );
        // Drafts below the head never ask.
        assert!(check_head_input(&[2, 14, 26], 40, |_| panic!("asked")).is_ok());
    }

    #[test]
    fn a_poisoned_lock_is_reset_and_reusable() {
        let mutex = Mutex::new(vec![1, 2, 3]);
        let _ = std::panic::catch_unwind(|| {
            let _guard = mutex.lock().unwrap();
            panic!("poison the lock");
        });
        assert!(mutex.is_poisoned());

        lock_recovering(&mutex, Vec::clear).push(7);

        assert!(!mutex.is_poisoned());
        assert_eq!(*lock_recovering(&mutex, |_| unreachable!()), vec![7]);
    }

    fn drafting_session() -> StageSession {
        StageSession {
            raw: ptr::null_mut(),
            token_count: 0,
            terminal_stage: true,
            batched_activation_exports: true,
            dflash: Some(DFlashSessionLink::detached(0)),
            dflash_split: None,
            _model_owner: None,
        }
    }

    #[test]
    fn a_draft_without_context_proposes_nothing() {
        let mut session = drafting_session();
        // Position 9 with an empty draft: a restore, or rows that never came.
        let proposal = session.dflash_propose_at(5, 9, 4).unwrap().unwrap();
        assert!(proposal.tokens.is_empty());
    }

    #[test]
    fn a_draft_with_a_gap_proposes_nothing_until_the_target_restarts() {
        let mut session = drafting_session();
        let link = session.dflash.as_mut().unwrap();
        link.context.plan_ingest(0, 6);
        link.context.ingested(6);
        link.context.lose(1);
        assert!(
            session
                .dflash_propose_at(5, 6, 4)
                .unwrap()
                .unwrap()
                .tokens
                .is_empty()
        );
        assert_eq!(
            session.dflash_take_new_losses(),
            Some(DFlashHealth {
                feature_rows_missing: 1,
                draft_context_resets: 1
            })
        );
        session.dflash_reset_health();
        assert_eq!(session.dflash_health(), Some(DFlashHealth::default()));
    }

    #[test]
    fn draft_stats_count_every_block_and_start_over_per_request() {
        let mut session = drafting_session();
        assert_eq!(
            session.dflash_draft_stats(),
            Some(DFlashDraftStats::default())
        );
        session.dflash_propose_at(5, 9, 4).unwrap().unwrap();
        session.dflash_propose_at(6, 10, 4).unwrap().unwrap();
        let stats = session.dflash_draft_stats().unwrap();
        assert_eq!(stats.proposals, 2);
        assert_eq!(stats.draft_us(), stats.propose_us + stats.ingest_us);
        session.dflash_reset_health();
        assert_eq!(
            session.dflash_draft_stats(),
            Some(DFlashDraftStats::default())
        );
    }

    #[test]
    fn a_deferred_ingest_is_held_only_until_the_next_draft_operation() {
        crate::test_support::require_native_runtime();
        let mut session = drafting_session();
        let rows = [0.5_f32; 4];
        session.dflash.as_mut().unwrap().pending = Some(PendingIngest {
            features: Arc::from(rows),
            positions: Arc::from([3, 4]),
            end: 5,
            truncate_from: None,
        });
        assert!(session.dflash_ingest_pending());
        // A proposal injects held rows first; with the draft gone they are
        // simply dropped, never carried past it.
        session.dflash_propose_at(5, 5, 4).unwrap();
        assert!(!session.dflash_ingest_pending());

        session.dflash.as_mut().unwrap().pending = Some(PendingIngest {
            features: Arc::from(rows),
            positions: Arc::from([5, 6]),
            end: 7,
            truncate_from: None,
        });
        session.dflash_defer_next_ingest();
        // A replaced target state makes held rows moot, and the deferral too.
        session.dflash_after_replace();
        assert!(!session.dflash_ingest_pending());
        assert!(!session.dflash.as_ref().unwrap().defer_next_ingest);
    }

    #[test]
    fn a_stage_slice_must_hold_the_embeddings_the_draft_borrows() {
        // A whole model loads every tensor.
        assert_eq!(missing_borrowed_tensor(&[]), None);
        // The final stage of an untied target: its layers and output head.
        let final_stage = [
            "blk.47.attn_norm.weight",
            "output.weight",
            "output_norm.weight",
        ]
        .map(String::from);
        assert_eq!(
            missing_borrowed_tensor(&final_stage),
            Some("token_embd.weight")
        );
        let mut with_embeddings = final_stage.to_vec();
        with_embeddings.push("token_embd.weight".to_string());
        assert_eq!(missing_borrowed_tensor(&with_embeddings), None);
    }

    #[test]
    fn a_lilicorr_draft_runs_headless_only_when_asked() {
        for (value, enabled) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("yes"), false),
            (Some("1"), true),
            (Some("true"), true),
            (Some(" 1 "), true),
        ] {
            assert_eq!(lilicorr_headless_enabled_by(value), enabled, "{value:?}");
        }
    }

    #[test]
    fn draft_microbatch_always_holds_a_whole_block() {
        assert_eq!(draft_batch_sizes(2048, 512), (2048, 512));
        assert_eq!(draft_batch_sizes(2048, 8), (2048, MAX_BLOCK_SIZE as u32));
        assert_eq!(
            draft_batch_sizes(8, 8),
            (MAX_BLOCK_SIZE as u32, MAX_BLOCK_SIZE as u32)
        );
    }

    #[test]
    fn zero_width_keeps_scratch_clear_for_ingest_and_rewind() {
        let mut session = drafting_session();
        let link = session.dflash.as_mut().unwrap();
        link.context.plan_ingest(0, 10);
        link.context.ingested(10);
        link.context.mark_dirty_from(10);

        let gen_before = link.current_generation();
        let proposal = session.dflash_propose_at(5, 10, 0).unwrap().unwrap();
        assert!(proposal.tokens.is_empty());

        let link = session.dflash.as_mut().unwrap();
        assert_ne!(link.current_generation(), gen_before);
        assert_eq!(link.context.peek_clear_for_propose(10), Some(10));
        assert_eq!(link.context.peek_clear_for_ingest(None), Some(10));
        assert_eq!(link.context.take_clear_for_rewind(10), Some(10));
    }

    #[test]
    fn verify_batch_restarts_only_unattended_lanes() {
        let mut unattended = drafting_session();
        unattended.dflash_split = Some(Box::new(DFlashSplitSession::default()));
        unattended.token_count = 8;
        unattended
            .dflash
            .as_mut()
            .unwrap()
            .context
            .plan_ingest(0, 6);
        unattended.dflash.as_mut().unwrap().context.ingested(6);
        unattended.dflash_mark_unattended(true);

        let mut attended = drafting_session();
        attended.token_count = 7;
        attended.dflash.as_mut().unwrap().context.plan_ingest(0, 6);
        attended.dflash.as_mut().unwrap().context.ingested(6);

        let unattended_gen_before = unattended.dflash.as_ref().unwrap().current_generation();
        let attended_gen_before = attended.dflash.as_ref().unwrap().current_generation();

        StageSession::dflash_after_verify_batch(&mut [
            VerifyIngestEntry {
                session: &mut unattended,
                base: 6,
                first_row: 0,
                accepted_rows: 2,
            },
            VerifyIngestEntry {
                session: &mut attended,
                base: 6,
                first_row: 2,
                accepted_rows: 1,
            },
        ]);

        let unattended_link = unattended.dflash.as_mut().unwrap();
        assert_ne!(unattended_link.current_generation(), unattended_gen_before);
        assert!(!unattended_link.context.can_propose(8));
        assert!(unattended_link.context.health().is_clean());
        assert_eq!(
            unattended_link.context.plan_ingest(8, 10),
            IngestPlan::Ingest {
                truncate_from: None
            }
        );

        let attended_link = attended.dflash.as_ref().unwrap();
        assert_eq!(attended_link.current_generation(), attended_gen_before);
        assert!(attended_link.context.can_propose(6));
    }

    #[cfg(target_os = "macos")]
    mod ane_off_primary_tests {
        use super::*;
        use skippy_ane::dflash::OutputHeadProjector;
        use std::time::Duration;

        struct FixedProjector(i32);
        impl OutputHeadProjector for FixedProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![self.0; rows])
            }
        }

        fn mock_ane_model_and_sessions(
            lanes: usize,
        ) -> (
            tempfile::TempDir,
            Arc<AneDraft>,
            StageModel,
            Vec<StageSession>,
        ) {
            let api = skippy_ffi::llama_draft::llama_draft_api().expect("draft API");
            let (dir, ane) =
                AneDraft::mock_for_test(lanes, Some(Arc::new(FixedProjector(3)))).unwrap();
            let ane = Arc::new(ane);
            let draft = DFlashDraft {
                api,
                target_ctx: ptr::null_mut(),
                model: ptr::null_mut(),
                native_ctx: None,
                info: DFlashDraftInfo {
                    variant: DFlashVariant::DFlash,
                    block_size: 3,
                    max_draft_tokens: 2,
                    target_layer_ids: Vec::new(),
                    selector_top_k: 0,
                },
                local_layers: Vec::new(),
                input_layer: None,
                lanes: lanes as i32,
                n_embd_target: 2,
                n_embd_draft: 2,
                n_vocab: 4,
                n_batch: 0,
                n_ubatch: 0,
                target_n_batch: 0,
                mask_token: 1,
                mrope: false,
                layout: BlockLayout::BonusAnchor,
                noise_batch_layout: heads::NoiseBatchLayout::Independent,
                batch: DraftBatch::default(),
                ane: Some(Arc::clone(&ane)),
                native_head_projection: false,
                backend_readout: None,
                device_features: None,
            };
            let mut model = StageModel::new_dummy();
            model
                .install_dflash_draft(DFlashAttachment::new(draft))
                .unwrap();
            let shared_draft = model.dflash_draft().unwrap();
            let sessions = (0..lanes)
                .map(|lane| StageSession {
                    raw: ptr::null_mut(),
                    token_count: 0,
                    terminal_stage: true,
                    batched_activation_exports: true,
                    dflash: DFlashSessionLink::new(shared_draft, lane as i32),
                    dflash_split: None,
                    _model_owner: Some(Arc::clone(&model.inner)),
                })
                .collect();
            (dir, ane, model, sessions)
        }

        fn seed_fed_context(session: &mut StageSession, end: u64) {
            let link = session.dflash.as_mut().unwrap();
            link.context.plan_ingest(0, end);
            link.context.ingested(end);
        }

        #[test]
        fn lock_free_queries_do_not_deadlock_while_draft_mutex_is_held() {
            let (_dir, _ane, model, mut sessions) = mock_ane_model_and_sessions(1);
            seed_fed_context(&mut sessions[0], 2);

            let _held = lock_draft(model.dflash_draft().unwrap());

            assert_eq!(model.dflash_info().unwrap().max_draft_tokens, 2);
            assert!(!model.dflash_backend_readout_enabled());
            assert_eq!(
                model.dflash_execution_mode(),
                DraftExecutionMode::OffPrimary
            );
            let telemetry = model.dflash_off_primary_telemetry().unwrap();
            let _ = telemetry.queue_eta();
            assert_eq!(
                sessions[0].dflash_execution_mode(),
                DraftExecutionMode::OffPrimary
            );
            assert!(!sessions[0].dflash.as_ref().unwrap().uses_device_features);
            assert!(
                sessions[0]
                    .dflash
                    .as_ref()
                    .unwrap()
                    .current_ane_generation()
                    .is_some()
            );
            let job = sessions[0]
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .expect("prepare must not lock Mutex<DFlashDraft>");
            drop(job);
        }

        #[test]
        fn dropping_prepared_off_primary_draft_preserves_pending_and_dirty_state() {
            let (_dir, _ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            seed_fed_context(session, 2);
            {
                let link = session.dflash.as_mut().unwrap();
                link.context.mark_dirty_from(2);
                link.pending = Some(PendingIngest {
                    features: Arc::from([0.1, 0.2]),
                    positions: Arc::from([2]),
                    end: 3,
                    truncate_from: None,
                });
            }

            let job = session
                .dflash_prepare_off_primary_propose_from(2, 3, 2)
                .unwrap()
                .unwrap();
            drop(job);

            assert!(session.dflash_ingest_pending());
            assert_eq!(
                session
                    .dflash
                    .as_ref()
                    .unwrap()
                    .context
                    .peek_clear_for_propose(3),
                Some(2)
            );

            let job2 = session
                .dflash_prepare_off_primary_propose_from(2, 3, 2)
                .unwrap()
                .unwrap();
            let outcome = job2.execute(None);
            let (output, _) = session.dflash_commit_off_primary_draft(outcome);
            assert!(matches!(output, Some(OffPrimaryDraftOutput::Tokens(ref t)) if t == &[3, 3]));
            assert!(!session.dflash_ingest_pending());
            assert_eq!(
                session
                    .dflash
                    .as_ref()
                    .unwrap()
                    .context
                    .peek_clear_for_propose(3),
                Some(3)
            );
        }

        #[test]
        fn off_primary_commit_rejects_cross_session_link_id() {
            let (_dir, _ane, model, mut sessions) = mock_ane_model_and_sessions(1);
            let mut s0 = sessions.pop().unwrap();
            seed_fed_context(&mut s0, 2);
            let mut s1 = StageSession {
                raw: ptr::null_mut(),
                token_count: 0,
                terminal_stage: true,
                batched_activation_exports: true,
                dflash: DFlashSessionLink::new(model.dflash_draft().unwrap(), 0),
                dflash_split: None,
                _model_owner: Some(Arc::clone(&model.inner)),
            };
            seed_fed_context(&mut s1, 4);
            s1.dflash.as_mut().unwrap().pending = Some(PendingIngest {
                features: Arc::from([0.3, 0.4]),
                positions: Arc::from([4]),
                end: 5,
                truncate_from: None,
            });
            let s1_gen_before = s1.dflash.as_ref().unwrap().current_generation();
            let s1_stats_before = s1.dflash_draft_stats().unwrap();

            let job = s0
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .unwrap();
            let outcome = job.execute(None);
            let (committed, _) = s1.dflash_commit_off_primary_draft(outcome);

            assert!(committed.is_none());
            assert_eq!(s1.dflash_draft_stats().unwrap(), s1_stats_before);
            assert!(s1.dflash_ingest_pending());
            assert_eq!(
                s1.dflash.as_ref().unwrap().current_generation(),
                s1_gen_before
            );
            assert!(s1.dflash.as_ref().unwrap().context.can_propose(4));
        }

        #[test]
        fn off_primary_commit_rejects_stale_link_generation_after_replace() {
            let (_dir, _ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            seed_fed_context(session, 2);

            let job_before_exec = session
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .unwrap();
            let job_after_exec = session
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .unwrap();
            let executed_before_replace = job_after_exec.execute(None);

            session.dflash_after_replace();
            session.dflash.as_mut().unwrap().pending = Some(PendingIngest {
                features: Arc::from([0.5, 0.6]),
                positions: Arc::from([0]),
                end: 1,
                truncate_from: None,
            });
            let gen_after_replace = session.dflash.as_ref().unwrap().current_generation();
            let stats_after_replace = session.dflash_draft_stats().unwrap();

            // Pre-execute generation check skips Core ML when executed after replace.
            let skipped = job_before_exec.execute(None);
            assert_eq!(skipped.compute_us(), 0);
            let (committed_skipped, us_skipped) = session.dflash_commit_off_primary_draft(skipped);
            assert!(committed_skipped.is_none());
            assert_eq!(us_skipped, 0);

            // Post-execute draft from before replace is also rejected without touching live link.
            let (committed_stale, _) =
                session.dflash_commit_off_primary_draft(executed_before_replace);
            assert!(committed_stale.is_none());
            assert_eq!(session.dflash_draft_stats().unwrap(), stats_after_replace);
            assert!(session.dflash_ingest_pending());
            assert_eq!(
                session.dflash.as_ref().unwrap().current_generation(),
                gen_after_replace
            );
        }

        #[test]
        fn off_primary_draft_compute_us_excludes_lane_wait() {
            let (_dir, ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            seed_fed_context(session, 2);

            let job = session
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .unwrap();

            let holder_ane = Arc::clone(&ane);
            let (tx, rx) = std::sync::mpsc::channel();
            let holder = std::thread::spawn(move || {
                let _guard = holder_ane.lock_lane_for_test(0).unwrap();
                tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(30));
            });
            rx.recv().unwrap();

            let wall_started = Instant::now();
            let outcome = job.execute(None);
            let wall = wall_started.elapsed();
            holder.join().unwrap();

            assert!(wall >= Duration::from_millis(25), "wall={wall:?}");
            let compute_us = outcome.compute_us();
            assert!(
                compute_us < 15_000,
                "compute_us={compute_us} should exclude wait (wall={wall:?})"
            );
            let (committed, committed_us) = session.dflash_commit_off_primary_draft(outcome);
            assert!(committed.is_some());
            assert_eq!(committed_us, compute_us);
        }

        #[test]
        fn zero_width_off_primary_preserves_dirty_mark_and_context() {
            let (_dir, _ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            seed_fed_context(session, 2);
            session.dflash.as_mut().unwrap().context.mark_dirty_from(2);

            assert!(
                session
                    .dflash_prepare_off_primary_propose_from(2, 2, 0)
                    .unwrap()
                    .is_none()
            );

            let link = session.dflash.as_ref().unwrap();
            assert!(link.context.can_propose(2));
            assert_eq!(link.context.peek_clear_for_propose(2), Some(2));
        }

        #[test]
        fn after_target_rows_bumps_generation_and_fences_stale_off_primary_draft() {
            let (_dir, _ane, model, mut sessions) = mock_ane_model_and_sessions(1);
            lock_draft(model.dflash_draft().unwrap()).target_n_batch = 16;
            let session = &mut sessions[0];
            seed_fed_context(session, 2);

            let stale_job = session
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .unwrap();
            let stale_draft = stale_job.execute(None);

            // Intervening deferred decode mutates pending and must bump generation.
            let gen_before = session.dflash.as_ref().unwrap().current_generation();
            session.dflash_defer_next_ingest();
            session.dflash.as_mut().unwrap().after_target_rows(
                DecodedRows::trailing(0, 1),
                1,
                TargetPhase::Decode,
                Some(3),
                None,
            );
            let gen_after_defer = session.dflash.as_ref().unwrap().current_generation();
            assert!(gen_after_defer > gen_before);
            assert!(session.dflash_ingest_pending());

            let (committed, _) = session.dflash_commit_off_primary_draft(stale_draft);
            assert!(committed.is_none());
            assert!(session.dflash_ingest_pending());
            assert_eq!(
                session.dflash.as_ref().unwrap().current_generation(),
                gen_after_defer
            );

            // Unknown-end and skip paths also bump generation.
            session.dflash.as_mut().unwrap().after_target_rows(
                DecodedRows::trailing(0, 1),
                1,
                TargetPhase::Decode,
                None,
                None,
            );
            let gen_after_unknown = session.dflash.as_ref().unwrap().current_generation();
            assert!(gen_after_unknown > gen_after_defer);

            session.dflash.as_mut().unwrap().after_target_rows(
                DecodedRows::trailing(0, 1),
                1,
                TargetPhase::Decode,
                Some(4),
                None,
            );
            let gen_after_skip = session.dflash.as_ref().unwrap().current_generation();
            assert!(gen_after_skip > gen_after_unknown);
        }

        #[test]
        fn stale_uncommitted_pre_mutation_cancel_and_set_max_drafts_zero_preserve_warm_ane_lane() {
            use std::sync::atomic::AtomicBool;

            let (_dir, ane, _model, mut sessions) = mock_ane_model_and_sessions(2);
            seed_fed_context(&mut sessions[0], 2);
            seed_fed_context(&mut sessions[1], 2);

            // 1. Pre-execution fenced stale_uncommitted must be disarmed so drop preserves warm ANE KV.
            let ane_gen_before = ane.lane_generation(0).unwrap();
            let stale_job = sessions[0]
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .unwrap();
            sessions[0].dflash.as_ref().unwrap().bump_generation();
            let stale_outcome = stale_job.execute(None);
            drop(stale_outcome);
            assert_eq!(ane.lane_generation(0).unwrap(), ane_gen_before);

            // 2. Pre-mutation cancellation preserves pending, dirty mark, context, and ANE lane.
            {
                let link = sessions[0].dflash.as_mut().unwrap();
                link.context.mark_dirty_from(2);
                link.pending = Some(PendingIngest {
                    features: Arc::from([0.1, 0.2]),
                    positions: Arc::from([2]),
                    end: 3,
                    truncate_from: None,
                });
            }
            let cancel = AtomicBool::new(true);
            let cancelled_job = sessions[0]
                .dflash_prepare_off_primary_propose_from(2, 3, 2)
                .unwrap()
                .unwrap();
            let cancelled_outcome = cancelled_job.execute(Some(&cancel));
            let (committed, us) = sessions[0].dflash_commit_off_primary_draft(cancelled_outcome);
            assert!(committed.is_none());
            assert_eq!(us, 0);
            assert_eq!(ane.lane_generation(0).unwrap(), ane_gen_before);
            assert!(sessions[0].dflash_ingest_pending());
            assert_eq!(
                sessions[0]
                    .dflash
                    .as_ref()
                    .unwrap()
                    .context
                    .peek_clear_for_propose(3),
                Some(2)
            );
            assert!(
                sessions[0]
                    .dflash
                    .as_ref()
                    .unwrap()
                    .context
                    .health()
                    .is_clean()
            );

            // 3. set_max_drafts(0) clears can_propose and consumed_clear cleanly.
            sessions[1]
                .dflash
                .as_mut()
                .unwrap()
                .context
                .mark_dirty_from(2);
            let ane_gen_lane1 = ane.lane_generation(1).unwrap();
            let mut zeroed_job = sessions[1]
                .dflash_prepare_off_primary_propose_from(2, 2, 2)
                .unwrap()
                .unwrap();
            assert_eq!(zeroed_job.draft_row_count(), 2);
            zeroed_job.set_max_drafts(0);
            assert_eq!(zeroed_job.draft_row_count(), 0);
            let zeroed_outcome = zeroed_job.execute(None);
            assert_eq!(zeroed_outcome.compute_us(), 0);
            let (committed_zero, us_zero) =
                sessions[1].dflash_commit_off_primary_draft(zeroed_outcome);
            assert!(committed_zero.is_none());
            assert_eq!(us_zero, 0);
            assert_eq!(ane.lane_generation(1).unwrap(), ane_gen_lane1);
            assert_eq!(
                sessions[1]
                    .dflash
                    .as_ref()
                    .unwrap()
                    .context
                    .peek_clear_for_propose(2),
                Some(2)
            );
        }

        #[test]
        fn dflash_after_verify_batch_defers_ane_ingest_into_pending() {
            let (_dir, ane, model, mut sessions) = mock_ane_model_and_sessions(2);
            lock_draft(model.dflash_draft().unwrap()).target_n_batch = 16;
            for session in &mut sessions {
                seed_fed_context(session, 4);
                session.dflash.as_mut().unwrap().context.mark_dirty_from(4);
            }
            let ane_gens_before = [
                ane.lane_generation(0).unwrap(),
                ane.lane_generation(1).unwrap(),
            ];
            let (left, right) = sessions.split_at_mut(1);
            StageSession::dflash_after_verify_batch(&mut [
                VerifyIngestEntry {
                    session: &mut left[0],
                    base: 4,
                    first_row: 0,
                    accepted_rows: 2,
                },
                VerifyIngestEntry {
                    session: &mut right[0],
                    base: 4,
                    first_row: 4,
                    accepted_rows: 2,
                },
            ]);

            for (lane, session) in sessions.iter().enumerate() {
                let link = session.dflash.as_ref().unwrap();
                assert_eq!(link.stats.ingests, 0);
                assert_eq!(
                    ane.lane_generation(lane as i32).unwrap(),
                    ane_gens_before[lane]
                );
                let pending = link.pending.as_ref().expect("ANE verify ingest deferred");
                assert_eq!(pending.positions.as_ref(), &[4, 5]);
                assert_eq!(pending.end, 6);
                assert_eq!(
                    link.context.peek_clear_for_ingest(pending.truncate_from),
                    Some(4)
                );
                let cloned = pending.clone();
                assert!(Arc::ptr_eq(&pending.features, &cloned.features));
                assert!(Arc::ptr_eq(&pending.positions, &cloned.positions));
            }
        }

        #[test]
        fn dflash_on_prefix_restore_resets_stale_state_and_reanchors_on_suffix_tokens() {
            let (_dir, ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            seed_fed_context(session, 12);
            {
                let link = session.dflash.as_mut().unwrap();
                link.context.mark_dirty_from(12);
                link.pending = Some(PendingIngest {
                    features: Arc::from([0.1, 0.2]),
                    positions: Arc::from([12]),
                    end: 13,
                    truncate_from: None,
                });
            }
            let gen_before = session.dflash.as_ref().unwrap().current_generation();
            let ane_gen_before = ane.lane_generation(0).unwrap();

            session.dflash_on_prefix_restore(2048);

            let link = session.dflash.as_ref().unwrap();
            assert!(link.current_generation() > gen_before);
            assert!(ane.lane_generation(0).unwrap() > ane_gen_before);
            assert!(link.pending.is_none());
            assert_eq!(link.context.local_anchor_base(), 2048);
            assert!(link.context.health().is_clean());
            assert!(!link.context.can_propose(2048));

            assert!(
                session
                    .dflash_prepare_off_primary_propose_from(2, 2048, 2)
                    .unwrap()
                    .is_none()
            );

            // Once suffix/decode tokens warm the local context starting at 2048, proposing resumes.
            {
                let link = session.dflash.as_mut().unwrap();
                assert_eq!(
                    link.context.plan_ingest(2048, 2052),
                    IngestPlan::Ingest {
                        truncate_from: None
                    }
                );
                link.context.ingested(2052);
            }
            assert!(session.dflash.as_ref().unwrap().context.can_propose(2052));
            let warm_job = session
                .dflash_prepare_off_primary_propose_from(2, 2052, 2)
                .unwrap()
                .unwrap();
            assert_eq!(warm_job.draft_row_count(), 2);
            drop(warm_job);
        }

        #[test]
        fn capture_mode_resets_to_active_across_all_turn_boundaries() {
            let (_dir, _ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];

            type BoundaryReset = (&'static str, fn(&mut StageSession));
            let transitions: [BoundaryReset; 6] = [
                ("after_replace", |s| s.dflash_after_replace()),
                ("reset_health", |s| s.dflash_reset_health()),
                ("reset_off_primary", |s| s.dflash_reset_off_primary_state(0)),
                ("prefix_restore", |s| s.dflash_on_prefix_restore(4)),
                ("rewind_reset_zero", |s| s.dflash_after_rewind_to(Some(0))),
                ("rewind_reset_unknown", |s| s.dflash_after_rewind_to(None)),
            ];
            for (name, reset_fn) in transitions {
                session.dflash.as_mut().unwrap().capture_state =
                    DFlashCaptureState::SuspendedClearDraftKv;
                assert_eq!(
                    session.dflash_capture_mode(),
                    Some(DFlashCaptureState::SuspendedClearDraftKv),
                    "precondition failed for {name}"
                );
                reset_fn(session);
                assert_eq!(
                    session.dflash_capture_mode(),
                    Some(DFlashCaptureState::Active),
                    "{name} must restore Active capture mode"
                );
            }

            session.dflash.as_mut().unwrap().capture_state =
                DFlashCaptureState::SuspendedClearDraftKv;
            session.dflash_after_prefill(DecodedRows::trailing(0, 0));
            assert_eq!(
                session.dflash_capture_mode(),
                Some(DFlashCaptureState::Active)
            );
        }

        #[test]
        fn rewind_reset_restores_active_capture_even_with_pending_rows() {
            let (_dir, _ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            for pos in [Some(0), None] {
                {
                    let link = session.dflash.as_mut().unwrap();
                    link.capture_state = DFlashCaptureState::SuspendedClearDraftKv;
                    link.pending = Some(PendingIngest {
                        features: Arc::from([1.0, 2.0]),
                        positions: Arc::from([0]),
                        end: 0,
                        truncate_from: None,
                    });
                }
                session.dflash_after_rewind_to(pos);
                assert_eq!(
                    session.dflash_capture_mode(),
                    Some(DFlashCaptureState::Active),
                    "rewind({pos:?}) must restore Active capture mode before pending early returns"
                );
            }
        }

        #[test]
        fn reset_health_clears_transient_link_and_split_buffers() {
            let (_dir, _ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            let mut rows = DFlashFeatureRows::new(1, 1);
            rows.insert(2, vec![1.0]).unwrap();
            let mut split = DFlashSplitSession::with_captured(rows.clone());
            split.remote = Some((rows, 0));
            split.unattended = true;
            split.rows_dropped = 3;
            session.dflash_split = Some(Box::new(split));
            {
                let link = session.dflash.as_mut().unwrap();
                link.capture_state = DFlashCaptureState::SuspendedClearDraftKv;
                link.defer_next_ingest = true;
                link.pending = Some(PendingIngest {
                    features: Arc::from([1.0, 2.0]),
                    positions: Arc::from([0]),
                    end: 1,
                    truncate_from: None,
                });
            }

            session.dflash_reset_health();

            let link = session.dflash.as_ref().unwrap();
            assert_eq!(link.capture_state, DFlashCaptureState::Active);
            assert!(!link.defer_next_ingest);
            assert!(link.pending.is_none());
            let split = session.dflash_split.as_ref().unwrap();
            assert!(!split.unattended);
            assert_eq!(split.rows_dropped, 0);
            assert!(split.remote.is_none());
        }

        #[test]
        fn dflash_after_rewind_trims_deferred_pending_in_host_memory_without_ingesting() {
            let (_dir, ane, _model, mut sessions) = mock_ane_model_and_sessions(1);
            let session = &mut sessions[0];
            seed_fed_context(session, 10);

            {
                let link = session.dflash.as_mut().unwrap();
                link.pending = Some(PendingIngest {
                    features: Arc::from([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                    positions: Arc::from([10, 11, 12, 13]),
                    end: 14,
                    truncate_from: None,
                });
            }
            let ane_gen_before = ane.lane_generation(0).unwrap();
            let gen_before = session.dflash.as_ref().unwrap().current_generation();

            // Partial rewind within deferred rows trims host buffer with zero Core ML ingests.
            session.dflash_after_rewind_to(Some(12));
            {
                let link = session.dflash.as_ref().unwrap();
                assert_eq!(link.stats.ingests, 0);
                assert_eq!(ane.lane_generation(0).unwrap(), ane_gen_before);
                assert!(link.current_generation() > gen_before);
                let pending = link.pending.as_ref().expect("trimmed pending remains");
                assert_eq!(pending.positions.as_ref(), &[10, 11]);
                assert_eq!(pending.features.as_ref(), &[1.0, 2.0, 3.0, 4.0]);
                assert_eq!(pending.end, 12);
            }

            // Rewind to `start` drops pending completely with zero Core ML ingests or truncates.
            session.dflash_after_rewind_to(Some(10));
            {
                let link = session.dflash.as_ref().unwrap();
                assert_eq!(link.stats.ingests, 0);
                assert_eq!(ane.lane_generation(0).unwrap(), ane_gen_before);
                assert!(link.pending.is_none());
            }

            // Rewind past `start` with pending `truncate_from` folds dirty mark and truncates backend
            // without flushing the dropped pending rows.
            {
                let link = session.dflash.as_mut().unwrap();
                link.pending = Some(PendingIngest {
                    features: Arc::from([9.0, 10.0]),
                    positions: Arc::from([10]),
                    end: 11,
                    truncate_from: Some(8),
                });
            }
            session.dflash_after_rewind_to(Some(10));
            {
                let link = session.dflash.as_ref().unwrap();
                assert_eq!(link.stats.ingests, 0);
                assert!(link.pending.is_none());
                assert!(ane.lane_generation(0).unwrap() > ane_gen_before);
            }
        }
    }
}
