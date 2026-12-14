//! Safe API over skippy_api's llama.cpp backend.
//!
//! Ownership follows the native layer:
//!   [`Runtime`]  owns every model and session (one native runtime behind its serialiser)
//!   [`Model`]    borrows its `Runtime`; dropping it unloads the model
//!   [`Session`]  borrows its `Model`; dropping it releases the native context
//!
//! The borrows make the native rules static: a session cannot outlive its
//! model, a model cannot outlive the runtime, and `ModelInUse` cannot happen.
//!
//! Threading: the native runtime declares itself *not thread-affine; serialise
//! calls* (`Bridge` is `Send`, not `Sync`), so the consumer that shares it owns
//! the serialiser. That is [`Runtime::bridge`]: a `Mutex` held for exactly one
//! bridge call, never longer, which is what lets every handle here be
//! `Send + Sync`. It is the one lock in the facade and it guards a call
//! sequence, not shared state — the C++ side stays lock-free (TYPE-RULES §3.2).
//! It is held across the native call by design: today concurrency across
//! sessions of one runtime is a type-system fact, not a runtime one.

use std::marker::PhantomData;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

use skippy_sys as sys;
use sys::cxx::UniquePtr;

pub mod events;
pub mod execution;
pub mod receipts;
pub mod state;
pub mod verify_mtp;

pub use execution::{
    ACTIVATION_BOUNDARY_DESC_VERSION, ACTIVATION_FRAME_VERSION, ACTIVATION_IDENTITY_BYTES, ActivationBlockSpec,
    ActivationBoundarySpec, ActivationFrameDescriptor, ActivationFrameReadoutSpec, ActivationInputValidationRequest,
    ActivationPartDescriptor, ActivationPartSpec, ActivationResolvedPart, BackendSamplerStatus, BatchCausalReadout,
    BatchExecutionTarget, BatchFrontierCopySlice, BatchFrontierPartPlan, BatchIterationPlan, BatchIterationResult,
    BatchSampledOutcome, BatchStageEnvironment, BatchedExportSliceTarget, CausalReadoutCapabilities, ChatSampler,
    ChatSamplerConfig, ChatSamplerError, ChatSamplerErrorKind, ChatSamplerMetadata, ChatSamplingMetadataSpec,
    DEFAULT_SAMPLING_SEED, ExecutionError, ExecutionErrorKind, ExecutionPhaseHint, ExecutionProfileKind,
    ExecutionProfileSelection, ExportSliceOp, ExportSlicePlan, ExportSliceTransferKind, GrammarTriggerKind,
    GrammarTriggerSpec, LegacyBatchExecutionTarget, LegacyBatchLaneResult, LogitBias, MAX_ACTIVATION_DIMS,
    MAX_ACTIVATION_PARTS, MAX_DRY_SEQUENCE_BREAKER_BYTES, MAX_DRY_SEQUENCE_BREAKERS, MAX_LOGIT_BIAS, MAX_SAMPLERS,
    MirostatMode, NativeBatchLane, NativeBatchScratch, NativeIterationItem, NativeStageCapabilities,
    OutputFramePlanRequest, ReasoningBudgetState, STAGE_EXECUTION_CONTRACT_VERSION, SampleThreadCap, SamplerKind,
    SamplingPolicy, SingleBatchSpec, SingleStepExecutionContext, SingleStepExecutionRequest, SingleStepExecutionResult,
    SingleStepKind, SingleStepPlan, StageContractAuxiliarySpec, StageDependencyCheckInputs, StageEnvironmentSpec,
    StageExecutionContract, StageExecutionError, StageExecutionRole, StageInputSource, TokenCandidate,
    build_batch_stage_environment, copy_batched_export_tensor, execute_batch_iteration, execute_legacy_decode_batch,
    execute_legacy_decode_batch_into, execute_single_step, inspect_stage_capabilities, read_context_activation_frame,
    validate_stage_contract,
};

pub use state::{
    CACHEGEN_RECORD_V1_ABI_VERSION, CacheGenRecordKind, CacheGenRecordV1, CheckpointPartMask,
    KV_PAGE_CODEC_ISWA_COMPOSITE_V1, KV_PAGE_CODEC_SINGLE_V1, KV_PAGE_COMPONENT_BASE, KV_PAGE_COMPONENT_SWA,
    KV_PAGE_FLAG_CANONICAL_POSITIONS, KV_PAGE_FLAG_HAS_K_IDX, KV_PAGE_FLAG_V_TRANSPOSED, KvPageComponentDesc,
    KvPageDesc, KvPageQuery, MemoryCacheCapabilities, ResidentCellSharingMode, ResidentDropOutcome,
    ResidentPrefixCache, ResidentSaveOutcome, StateError, StateErrorKind, borrowed_context_checkpoint_parts,
    borrowed_context_kv_pool_cells, borrowed_context_memory_cache_capabilities,
    borrowed_context_memory_used_attention_cells, borrowed_export_kv_page, borrowed_export_kv_page_into,
    borrowed_export_recurrent_state, borrowed_export_recurrent_state_into, borrowed_export_state,
    borrowed_export_state_into, borrowed_import_cachegen_kv_page, borrowed_import_checkpoint, borrowed_import_kv_page,
    borrowed_import_kv_page_chunks, borrowed_import_recurrent_state, borrowed_import_state, borrowed_kv_page_layout,
    borrowed_recurrent_state_size, borrowed_state_size,
};

pub use verify_mtp::{
    MTP_DRAFT_VERSION, MTP_MAX_DRAFT_TOKENS, MTP_RECENT_HIDDEN_ROW_LIMIT, MtpChainingMode, MtpDeviceTransferConfig,
    MtpDraftError, MtpDraftProposal, MtpDrafter, MtpError, MtpErrorKind, MtpNextnMaskMode, MtpNextnRowSlice,
    MtpPendingDraft, MtpPendingDraftDisposition, MtpPrefixState, MtpProposeAfterRowRequest, MtpProposeAfterRowSpec,
    MtpProposeMode, MtpProposePlan, MtpProposeRequest, MtpProposeSpec, MtpRuntimeCapabilities, MtpScratch,
    MtpSyncAction, MtpSyncDecodeRow, MtpSyncInput, MtpSyncPlan, MtpSyncSpec, MtpTargetHandles, MtpTrimDecision,
    VERIFY_CHECKPOINT_MAX_ACTIVE, VERIFY_CHECKPOINT_MAX_POOL_DEPTH, VerifyCheckpoint, VerifyCheckpointInputSpec,
    VerifyCheckpointMeta, VerifyCheckpointPool, VerifyCheckpointPoolConfig, VerifyCheckpointRecordSpec,
    VerifyCheckpointSlotView, VerifyFrameMetadata, VerifyFrameOutput, VerifyFrameRequest, VerifyInPlaceWindowView,
    VerifyRollbackEligibility, VerifyWindowBounds, VerifyWindowError, VerifyWindowHost, VerifyWindowLedger,
    VerifyWindowMode, VerifyWindowPlan, VerifyWindowRestoreView, VerifyWindowTracker, borrowed_trim_sequence,
    clear_mtp_state, companion_mtp_context, configure_external_mtp_capture, configure_nextn_device_transfer,
    configure_nextn_embeddings, find_mtp_input_embedding_slice, greedy_sample_context, inspect_mtp_capabilities,
    mtp_input_embedding_identity, plan_mtp_propose, plan_mtp_propose_after_row, plan_mtp_sync, plan_mtp_sync_into,
    propose_mtp_after_row, propose_mtp_next_draft, read_nextn_embeddings_rows, sync_mtp_target_inputs,
    take_external_mtp_embeddings, trim_mtp_state, write_nextn_embeddings_rows,
};

/// A vocabulary token id; layout-compatible with llama's `int32_t`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Token(pub i32);

impl Token {
    /// Zero-copy view of raw `i32` token IDs as `&[Token]`.
    #[must_use]
    pub const fn from_i32_slice(ids: &[i32]) -> &[Self] {
        const {
            assert!(std::mem::size_of::<Self>() == std::mem::size_of::<i32>());
            assert!(std::mem::align_of::<Self>() == std::mem::align_of::<i32>());
        }
        // SAFETY: `Token` is `#[repr(transparent)]` over `i32`, so `&[i32]` and `&[Token]`
        // share identical layout, alignment, and validity across all initialized bit patterns.
        unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<Self>(), ids.len()) }
    }
}

/// Most alternatives recorded per token (`skippy::kMaxTopLogprobs`).
pub const MAX_TOP_LOGPROBS: u32 = 20;

/// Why a logits row yielded no log probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum LogprobError {
    #[error("native logprobs support is unavailable in this build")]
    Unsupported,
    #[error("logits row is empty")]
    EmptyLogits,
    #[error("sampled token is out of range")]
    TokenOutOfRange,
    #[error("requested top_logprobs exceeds maximum ({MAX_TOP_LOGPROBS})")]
    TopCountTooLarge,
    #[error("logits row contains NaN, +infinity, or only masked entries")]
    NonFiniteLogits,
    #[error("native allocation failed")]
    AllocationFailed,
    #[error("native layer failed unexpectedly")]
    Internal,
}

/// One alternative token and its log probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenLogprob {
    pub token: Token,
    pub logprob: f32,
}

/// The log probabilities recorded for one sampled token over a raw logits row.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    pub token: Token,
    pub logprob: f32,
    pub top: Vec<TokenLogprob>,
}

/// Computes `log P(sampled_token)` under `logits` and up to `top_logprobs`
/// (`0..=MAX_TOP_LOGPROBS`) most likely alternatives, ordered by logit
/// descending (ties preserve smaller token id). Pure `skippy_core`, available
/// in `SKIPPY_SYS_CORE_ONLY` builds as well.
pub fn compute_token_logprobs(
    logits: &[f32],
    sampled_token: Token,
    top_logprobs: u32,
) -> Result<TokenLogprobs, LogprobError> {
    let result = sys::compute_token_logprobs(logits, sampled_token.0, top_logprobs);
    logprob_result(result.status)?;
    Ok(token_logprobs_from_sys(result))
}

fn token_logprobs_from_sys(result: sys::TokenLogprobsResult) -> TokenLogprobs {
    TokenLogprobs {
        token: Token(result.token),
        logprob: result.logprob,
        top: result
            .top
            .into_iter()
            .map(|entry| TokenLogprob { token: Token(entry.token), logprob: entry.logprob })
            .collect(),
    }
}

fn logprob_result(status: sys::LogprobStatus) -> Result<(), LogprobError> {
    use sys::LogprobStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::Unsupported => LogprobError::Unsupported,
        S::EmptyLogits => LogprobError::EmptyLogits,
        S::TokenOutOfRange => LogprobError::TokenOutOfRange,
        S::TopCountTooLarge => LogprobError::TopCountTooLarge,
        S::NonFiniteLogits => LogprobError::NonFiniteLogits,
        S::AllocationFailed => LogprobError::AllocationFailed,
        _ => LogprobError::Internal,
    })
}

/// Entropy threshold (`skippy::kHighEntropyThreshold`) above which a token
/// counts toward `GenerationSignalWindow::high_entropy_count`.
pub const SIGNAL_HIGH_ENTROPY_THRESHOLD: f32 = 4.0;

/// Why a generation signal operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum SignalError {
    #[error("native signal support is unavailable in this build")]
    Unsupported,
    #[error("logits row is empty")]
    EmptyLogits,
    #[error("logits row contains NaN, +infinity, or only masked entries")]
    NonFiniteLogits,
    #[error("signal window size must be greater than zero")]
    ZeroWindowSize,
    #[error("token signal history is empty")]
    EmptyHistory,
    #[error("native allocation failed")]
    AllocationFailed,
    #[error("native layer failed unexpectedly")]
    Internal,
}

/// Uncertainty and top-2 probability margin for one decoded logits row.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TokenSignal {
    pub entropy: f32,
    pub top_logprob: f32,
    pub second_logprob: f32,
    pub margin: f32,
    pub top_token: i32,
    pub second_token: i32,
}

/// Aggregated uncertainty and repetition statistics over a trailing window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GenerationSignalWindow {
    pub token_count: u32,
    pub mean_entropy: f32,
    pub max_entropy: f32,
    pub mean_margin: f32,
    pub min_margin: f32,
    pub high_entropy_count: u32,
    pub repetition_count: u32,
}

pub(crate) fn token_signal_from_sys(record: sys::TokenSignalRecord) -> TokenSignal {
    TokenSignal {
        entropy: record.entropy,
        top_logprob: record.top_logprob,
        second_logprob: record.second_logprob,
        margin: record.margin,
        top_token: record.top_token,
        second_token: record.second_token,
    }
}

fn token_signal_to_sys(signal: &TokenSignal) -> sys::TokenSignalRecord {
    sys::TokenSignalRecord {
        entropy: signal.entropy,
        top_logprob: signal.top_logprob,
        second_logprob: signal.second_logprob,
        margin: signal.margin,
        top_token: signal.top_token,
        second_token: signal.second_token,
    }
}

fn signal_result(status: sys::SignalStatus) -> Result<(), SignalError> {
    use sys::SignalStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::Unsupported => SignalError::Unsupported,
        S::EmptyLogits => SignalError::EmptyLogits,
        S::NonFiniteLogits => SignalError::NonFiniteLogits,
        S::ZeroWindowSize => SignalError::ZeroWindowSize,
        S::EmptyHistory => SignalError::EmptyHistory,
        S::AllocationFailed => SignalError::AllocationFailed,
        _ => SignalError::Internal,
    })
}

/// Computes Shannon entropy, top-2 log probabilities, margin, and top-2 token
/// ids over one raw vocabulary `logits` row. Pure `skippy_core`, available in
/// `SKIPPY_SYS_CORE_ONLY` builds as well.
pub fn compute_token_signal(logits: &[f32]) -> Result<TokenSignal, SignalError> {
    let result = sys::compute_token_signal(logits);
    signal_result(result.status)?;
    Ok(token_signal_from_sys(result.signal))
}

/// Computes [`TokenSignal`] for row `logits_index` of a borrowed native
/// `llama_context*` using `model`'s vocabulary size.
///
/// # Safety
///
/// `model` must either be null (returning `Err(SignalError::EmptyLogits)` in
/// native builds or `Err(SignalError::Unsupported)` in core-only builds) or
/// point to a valid `llama_model`, and `ctx` must either be null or point to a
/// valid `llama_context` for the duration of the call.
pub unsafe fn compute_context_token_signal(
    model: *const std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    logits_index: i32,
) -> Result<TokenSignal, SignalError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::compute_context_token_signal(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            logits_index,
        )
    };
    signal_result(result.status)?;
    Ok(token_signal_from_sys(result.signal))
}

/// Aggregates uncertainty over the trailing `min(window_tokens, signals.len())`
/// signals and adjacent token repetitions over the trailing
/// `min(window_tokens, recent_tokens.len())` tokens. Pure `skippy_core`.
pub fn summarize_signal_window(
    signals: &[TokenSignal],
    recent_tokens: &[i32],
    window_tokens: u32,
) -> Result<GenerationSignalWindow, SignalError> {
    let records: Vec<sys::TokenSignalRecord> = signals.iter().map(token_signal_to_sys).collect();
    let result = sys::summarize_signal_window(&records, recent_tokens, window_tokens);
    signal_result(result.status)?;
    Ok(GenerationSignalWindow {
        token_count: result.window.token_count,
        mean_entropy: result.window.mean_entropy,
        max_entropy: result.window.max_entropy,
        mean_margin: result.window.mean_margin,
        min_margin: result.window.min_margin,
        high_entropy_count: result.window.high_entropy_count,
        repetition_count: result.window.repetition_count,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
pub enum RuntimeError {
    #[error("model handle does not resolve")]
    InvalidModel,
    #[error("session handle does not resolve")]
    InvalidSession,
    #[error("model still has live sessions")]
    ModelInUse,
    #[error("native allocation failed")]
    AllocationFailed,
    #[error("model could not be loaded: {message}")]
    LoadFailed {
        /// The loader's own reason (the inventory parser's text, say); empty
        /// when the native load failed before producing one.
        message: String,
    },
    #[error("native context could not be created")]
    SessionCreationFailed,
    #[error("session configuration not supported by the backend")]
    UnsupportedConfiguration,
    #[error("runtime capacity exhausted")]
    CapacityExceeded,
    #[error("backend returned an invalid resource")]
    InvalidBackendResult,
    #[error("native layer failed unexpectedly")]
    Internal,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
pub enum WorkloadError {
    #[error("session handle does not resolve")]
    InvalidSession,
    #[error("model does not support this workload")]
    UnsupportedWorkload,
    #[error("rerank needs exactly one classifier output")]
    UnsupportedClassifierCount,
    #[error("input is empty")]
    EmptyInput,
    #[error("input exceeds the session's max_tokens")]
    TooManyTokens,
    #[error("more inputs than the session was created for")]
    TooManySequences,
    #[error("text could not be tokenized")]
    TokenizationFailed,
    #[error("model advertises no embedding width")]
    NoEmbeddingDimensions,
    #[error("output holds fewer than {required} values")]
    OutputTooSmall { required: usize },
    #[error("native allocation failed")]
    AllocationFailed,
    #[error("native decode failed: {message}")]
    DecodeFailed {
        /// The backend's own failure text (its exception's what()), empty when
        /// even copying it failed under OOM.
        message: String,
    },
    #[error("native encode failed: {message}")]
    EncodeFailed {
        /// The backend's own failure text (its exception's what()), empty when
        /// even copying it failed under OOM.
        message: String,
    },
    #[error("model has no decoder start token")]
    NoDecoderStartToken,
    #[error("decode produced no output")]
    NoOutput,
    #[error("native output width differs from the advertised width")]
    DimensionMismatch,
    #[error("native layer failed unexpectedly")]
    Internal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkloadKind {
    CausalGeneration,
    Embedding,
    Rerank,
    EncoderDecoder,
}

/// Pooling modes the embedding path can drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pooling {
    None,
    Mean,
    Cls,
    Last,
}

/// Pooling as llama reports it. `Other` is a value from a newer llama.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativePooling {
    Unspecified,
    None,
    Mean,
    Cls,
    Last,
    Rank,
    Other(i8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkloadInfo {
    pub kind: WorkloadKind,
    pub pooling: NativePooling,
    /// Set iff the session can embed.
    pub embedding_pooling: Option<Pooling>,
    /// Embedding only, else 0.
    pub output_dimensions: usize,
    /// Rerank only, else 0.
    pub classifier_outputs: usize,
    pub has_encoder: bool,
    pub has_decoder: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionConfig {
    /// Longest single input, in tokens. The whole input goes through in one
    /// physical batch, so a single-sequence session's context is this size.
    pub max_tokens: u32,
    /// How many inputs one batch call may decode together. A batch session's
    /// context holds `sequences * max_tokens` tokens and costs accordingly.
    pub sequences: u32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self { max_tokens: 512, sequences: 1 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rerank {
    pub score: f32,
    /// Tokens the composed query/document prompt produced.
    pub token_count: usize,
}

pub struct Runtime {
    /// The serialiser the native declaration demands (see the crate doc);
    /// locked for one bridge call at a time via [`Runtime::lock`].
    bridge: Mutex<UniquePtr<sys::Bridge>>,
}

/// A model running as N chained stages. The caller drives it: one `run` call
/// pushes tokens through every stage and hands back the terminal frame, if the
/// terminal stage produces one.
pub struct StageChain<'rt> {
    runtime: &'rt Runtime,
    chain: UniquePtr<sys::StageChainHandle>,
    stages: usize,
}

/// How far a verify window may rewind recurrent state in place (patch 0015).
///
/// Caller policy, never plan output: the caller that knows the speculative
/// plan states it, so a session cannot pick up snapshots by omission.
/// `None` is the session that never verifies drafts - the loader opens with
/// `n_rs_seq == 0` and a rejected window restores from checkpoint, not a
/// snapshot. `InPlace(n)` keeps `n` prior recurrent states so a rejected
/// draft rewinds without a refill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyRollback {
    /// Never verify drafts: no snapshots, checkpoint restore on rewind.
    None,
    /// Keep `n` prior recurrent states for in-place verify rewinds.
    InPlace(core::num::NonZeroU32),
}

impl VerifyRollback {
    /// The native default for a drafting session
    /// (`SKIPPY_VERIFY_ROLLBACK_TOKENS_DEFAULT`): two planned snapshots.
    pub const DEFAULT_IN_PLACE: Self = Self::InPlace(match core::num::NonZeroU32::new(2) {
        Some(tokens) => tokens,
        None => panic!("2 is non-zero"),
    });

    /// Chooses the policy from the speculative plan: a session that drafts
    /// keeps snapshots in place; one that never drafts carries none.
    pub const fn for_drafting(drafts: bool) -> Self {
        if drafts { Self::DEFAULT_IN_PLACE } else { Self::None }
    }

    /// The native encoding for the bridge: `None` folds to 0, the value the
    /// loader reads as "keep no snapshots".
    pub const fn tokens(self) -> u32 {
        match self {
            Self::None => 0,
            Self::InPlace(tokens) => tokens.get(),
        }
    }
}

impl Default for VerifyRollback {
    /// Drafting is the common case, so the default is the native drafting
    /// default; a non-drafting caller states `None` explicitly.
    fn default() -> Self {
        Self::DEFAULT_IN_PLACE
    }
}

impl Runtime {
    pub fn open_chain(&self, path: &str, ranges: &[(i32, i32)]) -> Result<StageChain<'_>, StageError> {
        let mut flat = Vec::with_capacity(ranges.len() * 2);
        for &(start, end) in ranges {
            flat.push(start);
            flat.push(end);
        }
        let result = self.lock().pin_mut().open_chain(path, &flat);
        if !result.ok {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StageChain { runtime: self, chain: result.chain, stages: ranges.len() })
    }
}

impl StageChain<'_> {
    pub fn run(&mut self, tokens: &[Token]) -> Result<Option<Vec<u8>>, StageError> {
        let result = self.runtime.lock().pin_mut().run_chain(self.chain.pin_mut(), tokens_as_native(tokens));
        if !result.ok {
            return Err(StageError::Rejected(result.error));
        }
        Ok(result.has_frame.then_some(result.frame))
    }

    /// How many stages this chain drives; the plan decides it, so it is fixed.
    pub fn stages(&self) -> usize {
        self.stages
    }
}

impl Runtime {
    pub fn new() -> Result<Self, RuntimeError> {
        let bridge = sys::new_bridge();
        if bridge.is_null() {
            return Err(RuntimeError::AllocationFailed);
        }
        Ok(Self { bridge: Mutex::new(bridge) })
    }

    /// Loads a GGUF model. The path is passed to llama as UTF-8.
    /// Plans `stages` contiguous stages over the model at `path`.
    ///
    /// A stage carries everything a split runtime needs: the layers it owns,
    /// its execution contract, and the values crossing each boundary. The
    /// planner's identities are opaque 32-byte tags, so they are hex-encoded.
    pub fn plan_stages(&self, path: &str, stages: u32) -> Result<Vec<StagePlan>, StagePlanError> {
        let result = self.lock().plan_stages(path, stages);
        if !result.ok {
            return Err(StagePlanError::Rejected(result.error));
        }
        let infos = result.stages;
        let mut plans = Vec::with_capacity(infos.len());
        for info in infos {
            plans.push(StagePlan {
                profile_id: info.profile_id_hex,
                graph_identity: info.graph_identity_hex,
                profile_identity: info.profile_identity_hex,
                slice_identity: info.slice_identity_hex,
                source_snapshot: info.source_snapshot_hex,
                graph_configuration: info.graph_configuration_hex,
                backend: info.backend_hex,
                layers: info.layer_start..info.layer_end,
                execution_contract_hex: info.execution_contract_hex,
                resident_identities: info.resident_identity_hex,
                imports: info
                    .import_identity_hex
                    .into_iter()
                    .zip(info.import_binding_hex)
                    .map(|(identity, binding)| FrontierValue { identity, binding })
                    .collect(),
                exports: info
                    .export_identity_hex
                    .into_iter()
                    .zip(info.export_binding_hex)
                    .map(|(identity, binding)| FrontierValue { identity, binding })
                    .collect(),
                request_inputs: info
                    .request_identity_hex
                    .into_iter()
                    .zip(info.request_binding_hex)
                    .map(|(identity, binding)| FrontierValue { identity, binding })
                    .collect(),
                semantics: StageSemantics {
                    frontier_values: info.frontier_values,
                    state_effects: info.state_effects,
                    written_state_effects: info.written_state_effects,
                    recurrent: info.recurrent_state,
                },
            });
        }
        plan_or_oom(plans)
    }

    /// Reads the model's family from its GGUF architecture.
    pub fn model_family(&self, path: &str) -> ModelFamily {
        self.lock().model_family(path)
    }

    /// Opens stage `index` of `stages` in `path` as a model of its own.
    pub fn load_stage(&self, path: &str, stages: u32, index: u32) -> Result<StagedModel<'_>, StageError> {
        let result = self.lock().pin_mut().load_staged_model(path, stages, index);
        if !result.ok || result.model.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedModel { runtime: self, handle: result.model })
    }

    /// Opens stage `index` of a `stages`-way split with routed-expert blocks
    /// `host_experts` placed in host memory (patch 0013): the range's
    /// `ffn_*_exps` tensors load on the CPU so a accelerator-bound context
    /// can keep routing through them. `None` leaves every expert on the
    /// accelerator. A malformed range is rejected with the rule it broke.
    pub fn load_stage_with_host_experts(
        &self,
        path: &str,
        stages: u32,
        index: u32,
        host_experts: Option<(i32, i32)>,
    ) -> Result<StagedModel<'_>, StageError> {
        let (start, end) = host_experts.unwrap_or((0, 0));
        let result = self.lock().pin_mut().load_staged_model_host_experts(path, stages, index, start, end);
        if !result.ok || result.model.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedModel { runtime: self, handle: result.model })
    }

    /// Opens stage `index` of a `stages`-way split stating how far a verify
    /// window may rewind recurrent state in place (patch 0015). The policy
    /// is required caller knowledge - `VerifyRollback::None` for a session
    /// that never verifies drafts, `InPlace(n)` to keep `n` prior recurrent
    /// states. Dense models ignore the knob; only recurrent/hybrid
    /// families read it.
    pub fn load_stage_with_verify_rollback(
        &self,
        path: &str,
        stages: u32,
        index: u32,
        verify_rollback: VerifyRollback,
    ) -> Result<StagedModel<'_>, StageError> {
        let result =
            self.lock().pin_mut().load_staged_model_verify_rollback(path, stages, index, verify_rollback.tokens());
        if !result.ok || result.model.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedModel { runtime: self, handle: result.model })
    }

    /// Checks that the stages of `path` form one contiguous, handover-clean chain.
    pub fn validate_stage_chain(&self, path: &str, stages: u32) -> Result<(), ChainError> {
        let result = self.lock().validate_chain(path, stages);
        if result.ok { Ok(()) } else { Err(ChainError::Invalid(result.error)) }
    }

    /// Opens a staged or unsplit model with a full [`StagedOpenConfig`].
    pub fn open_staged_model(&self, path: &str, config: &StagedOpenConfig) -> Result<StagedModel<'_>, StageError> {
        let sys_cfg = config.to_sys();
        let result = self.lock().pin_mut().open_staged_model(path, &sys_cfg);
        if !result.ok || result.model.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedModel { runtime: self, handle: result.model })
    }

    /// Opens a staged or unsplit model with a full [`StagedOpenConfig`] and per-call runtime-event reporter.
    ///
    /// # Safety
    ///
    /// `callback` and `user_data` must be thread-safe, non-blocking, and remain valid for the duration
    /// of this call.
    pub unsafe fn open_staged_model_with_events(
        &self,
        path: &str,
        config: &StagedOpenConfig,
        callback: events::RuntimeEventCallback,
        user_data: *mut std::ffi::c_void,
    ) -> Result<StagedModel<'_>, StageError> {
        let sys_cfg = config.to_sys();
        let reporter = sys::events::BorrowedRuntimeEventReporter { callback, user_data };
        let result = unsafe { self.lock().pin_mut().open_staged_model_with_events(path, &sys_cfg, &reporter) };
        if !result.ok || result.model.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedModel { runtime: self, handle: result.model })
    }

    /// Opens a split GGUF model from `paths` with a full [`StagedOpenConfig`].
    pub fn open_staged_model_from_parts(
        &self,
        paths: &[String],
        config: &StagedOpenConfig,
    ) -> Result<StagedModel<'_>, StageError> {
        let sys_cfg = config.to_sys();
        let result = self.lock().pin_mut().open_staged_model_from_parts(paths, &sys_cfg);
        if !result.ok || result.model.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedModel { runtime: self, handle: result.model })
    }

    /// Opens a split GGUF model from `paths` with a full [`StagedOpenConfig`] and per-call runtime-event reporter.
    ///
    /// # Safety
    ///
    /// `callback` and `user_data` must be thread-safe, non-blocking, and remain valid for the duration
    /// of this call.
    pub unsafe fn open_staged_model_from_parts_with_events(
        &self,
        paths: &[String],
        config: &StagedOpenConfig,
        callback: events::RuntimeEventCallback,
        user_data: *mut std::ffi::c_void,
    ) -> Result<StagedModel<'_>, StageError> {
        let sys_cfg = config.to_sys();
        let reporter = sys::events::BorrowedRuntimeEventReporter { callback, user_data };
        let result =
            unsafe { self.lock().pin_mut().open_staged_model_from_parts_with_events(paths, &sys_cfg, &reporter) };
        if !result.ok || result.model.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedModel { runtime: self, handle: result.model })
    }

    pub fn load_model(&self, path: &str) -> Result<Model<'_>, RuntimeError> {
        let result = self.lock().pin_mut().load_model(path);
        model_result(&result)?;
        Ok(Model { runtime: self, handle: result.model })
    }

    fn lock(&self) -> MutexGuard<'_, UniquePtr<sys::Bridge>> {
        self.bridge.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Model families the facade names explicitly.
///
/// Branch on this instead of parsing GGUF strings; unknown architectures are
/// `Unknown`, never an error.
pub use skippy_sys::ModelFamily;

/// Sample rate of the PCM [`asr_decode_audio`] returns and [`AsrModel::transcribe`] takes.
pub const ASR_SAMPLE_RATE: u32 = 16_000;
/// Longest audio decoded or transcribed in one call: 30 minutes.
pub const ASR_MAX_SAMPLES: usize = 28_800_000;

/// Why a speech-recognition call failed, ordered by where in a call it is detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum AsrErrorKind {
    #[error("this build has no speech recognition")]
    Unsupported,
    #[error("the upload, the options or the sample count were rejected")]
    InvalidArgument,
    #[error("the file is not a model the decoder can open")]
    ModelError,
    #[error("the call was cancelled")]
    Cancelled,
    #[error("the decoder failed")]
    RuntimeError,
}

/// A failed speech-recognition call: the kind, and the native reason when there is one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsrError {
    pub kind: AsrErrorKind,
    /// The native explanation; empty when even copying it failed (out of memory).
    pub message: String,
}

impl std::fmt::Display for AsrError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for AsrError {}

/// The status-to-error mapping every ASR call goes through; the reason text
/// travels with the status, never without it.
fn asr_result(status: sys::AsrStatus, message: &str) -> Result<(), AsrError> {
    use sys::AsrStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::Unsupported => AsrErrorKind::Unsupported,
        S::InvalidArgument => AsrErrorKind::InvalidArgument,
        S::ModelError => AsrErrorKind::ModelError,
        S::Cancelled => AsrErrorKind::Cancelled,
        _ => AsrErrorKind::RuntimeError,
    };
    Err(AsrError { kind, message: message.to_owned() })
}

/// Whether the native library was built with speech recognition. False means
/// every other ASR call fails with [`AsrErrorKind::Unsupported`].
pub fn asr_supported() -> bool {
    sys::asr_supported()
}

fn unsupported() -> AsrError {
    AsrError {
        kind: AsrErrorKind::Unsupported,
        message: "this runtime was built without speech recognition".to_owned(),
    }
}

/// Decodes a WAV, MP3 or FLAC upload to 16 kHz mono PCM, the format
/// [`AsrModel::transcribe`] takes. Audio longer than [`ASR_MAX_SAMPLES`] is
/// refused while decoding, never materialised first.
pub fn asr_decode_audio(bytes: &[u8]) -> Result<Vec<f32>, AsrError> {
    if !asr_supported() {
        return Err(unsupported());
    }
    let result = sys::asr_decode_audio(bytes);
    asr_result(result.status, &result.error)?;
    if result.samples.is_empty() {
        return Err(AsrError {
            kind: AsrErrorKind::InvalidArgument,
            message: "the audio upload holds no samples".to_owned(),
        });
    }
    Ok(result.samples)
}

/// Shape and weight memory of an opened ASR model.
pub use skippy_sys::AsrModelInfo;
/// Options for one transcription.
pub use skippy_sys::AsrTranscribeOptions as TranscribeOptions;
/// One timed segment of a transcription.
pub use skippy_sys::TranscriptSegment;

/// The segments of one transcription, and the language it was spoken in.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcription {
    pub segments: Vec<TranscriptSegment>,
    /// ISO 639-1 code of the spoken language; empty when it is unknown.
    pub language: String,
    /// Seconds of audio the transcription covers.
    pub duration_seconds: f64,
}

impl Transcription {
    /// The segments joined into one transcript with surrounding space trimmed.
    #[must_use]
    pub fn text(&self) -> String {
        self.segments.iter().map(|segment| segment.text.as_str()).collect::<String>().trim().to_string()
    }
}

/// An opened Whisper model.
///
/// Speech recognition does not load through the llama model loader: the model
/// owns its whisper.cpp file and runs on the runtime's ggml backends. It is
/// immutable once open and every transcription allocates its own decoder
/// state, so one model may be transcribed on several threads at once.
pub struct AsrModel {
    handle: UniquePtr<sys::AsrModel>,
}

impl std::fmt::Debug for AsrModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("AsrModel").field("info", &self.info()).finish()
    }
}

impl AsrModel {
    /// Opens a whisper.cpp model file. `device` is `None` for the CPU backend,
    /// `Some("auto")` for the first GPU device, or a ggml backend device name
    /// such as `Some("MTL0")`.
    pub fn open(path: &str, device: Option<&str>) -> Result<Self, AsrError> {
        if !asr_supported() {
            return Err(unsupported());
        }
        let result = sys::asr_model_open(path, device.unwrap_or(""));
        asr_result(result.status, &result.error)?;
        let handle = result.model;
        if handle.is_null() {
            return Err(AsrError {
                kind: AsrErrorKind::RuntimeError,
                message: "asr_model_open returned no model".to_owned(),
            });
        }
        Ok(Self { handle })
    }

    #[must_use]
    pub fn info(&self) -> AsrModelInfo {
        sys::asr_model_info(self.handle())
    }

    /// Transcribes 16 kHz mono PCM, 1..=[`ASR_MAX_SAMPLES`] samples. `cancelled`
    /// is polled between decoder steps; once it returns true the call fails with
    /// [`AsrErrorKind::Cancelled`] instead of finishing. A poll that panics is
    /// treated as a request to cancel. Backends poll on the calling thread
    /// today; the `Sync` bound keeps it sound if one ever polls from a worker.
    pub fn transcribe<F>(
        &self,
        samples: &[f32],
        options: &TranscribeOptions,
        cancelled: F,
    ) -> Result<Transcription, AsrError>
    where
        F: Fn() -> bool + Sync,
    {
        if samples.is_empty() {
            return Err(AsrError {
                kind: AsrErrorKind::InvalidArgument,
                message: "transcription needs at least one audio sample".to_owned(),
            });
        }
        if samples.len() > ASR_MAX_SAMPLES {
            return Err(AsrError {
                kind: AsrErrorKind::InvalidArgument,
                message: "transcription takes at most 30 minutes of audio".to_owned(),
            });
        }
        let mut abort = sys::AsrAbort::new(&cancelled);
        let result = self.handle().transcribe(samples, options, &mut abort);
        asr_result(result.status, &result.error)?;
        Ok(Transcription {
            segments: result.segments,
            language: result.language,
            duration_seconds: result.duration_seconds,
        })
    }

    fn handle(&self) -> &sys::AsrModel {
        self.handle.as_ref().expect("an AsrModel always holds its handle")
    }
}

/// Native ABI version returned by `llama_skippy_abi_version()`.
pub use skippy_sys::SkippyAbiVersionRecord as SkippyAbiVersion;
pub use skippy_sys::{StagedModelLoadMode, StagedModelSplitMode, StagedMtpSourceMode, StagedTristateOverride};

/// Native ABI version reported by `llama_skippy_abi_version()`.
#[must_use]
pub fn abi_version() -> SkippyAbiVersion {
    sys::staged_abi_version()
}

/// Native ABI structural fingerprint reported by `llama_skippy_abi_fingerprint()`.
#[must_use]
pub fn abi_fingerprint() -> u64 {
    sys::staged_abi_fingerprint()
}

/// Full configuration for opening a [`StagedModel`] or attaching an external MTP draft.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedOpenConfig {
    pub stage_index: i32,
    pub layer_start: i32,
    pub layer_end: i32,
    pub ctx_size: u32,
    pub lane_count: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub n_gpu_layers: i32,
    pub mmap: Option<bool>,
    pub mlock: bool,
    pub disable_repack: bool,
    pub direct_io: bool,
    pub check_tensors: bool,
    pub no_host_buffer: bool,
    pub cache_type_k: i32,
    pub cache_type_v: i32,
    pub flash_attn_type: i32,
    pub load_mode: StagedModelLoadMode,
    pub mtp_source: StagedMtpSourceMode,
    pub selected_backend_device: String,
    pub main_gpu: Option<i32>,
    pub split_mode: StagedModelSplitMode,
    pub glm_dsa_policy_profile: u32,
    pub glm_dsa_policy_flags: u32,
    pub glm_dsa_short_prefill_max_tokens: u32,
    pub glm_dsa_direct_sparse_decode_max_top_k: u32,
    pub glm_dsa_dense_sparse_mask_max_bytes: u64,
    pub glm_dsa_compact_flash_min_kv: u32,
    pub kv_offload: StagedTristateOverride,
    pub kv_unified: StagedTristateOverride,
    pub swa_full: StagedTristateOverride,
    pub kv_pool_tokens: u32,
    pub kv_lazy_clear: StagedTristateOverride,
    pub kv_release_pages: StagedTristateOverride,
    pub kv_row_attention: StagedTristateOverride,
    pub op_offload: StagedTristateOverride,
    pub host_expert_start: i32,
    pub host_expert_end: i32,
    pub recurrent_rollback_tokens: u32,
    pub n_rs_resident: u32,
    pub execution_contract: String,
    pub resident_identities: Vec<String>,
    pub import_identities: Vec<String>,
    pub import_bindings: Vec<String>,
    pub export_identities: Vec<String>,
    pub export_bindings: Vec<String>,
}

impl Default for StagedOpenConfig {
    fn default() -> Self {
        Self {
            stage_index: 0,
            layer_start: 0,
            layer_end: 0,
            ctx_size: 512,
            lane_count: 1,
            n_batch: 512,
            n_ubatch: 512,
            n_threads: 0,
            n_threads_batch: 0,
            n_gpu_layers: 999,
            mmap: None,
            mlock: false,
            disable_repack: false,
            direct_io: false,
            check_tensors: false,
            no_host_buffer: false,
            cache_type_k: 1, // GGML_TYPE_F16
            cache_type_v: 1,
            flash_attn_type: -1, // LLAMA_FLASH_ATTN_TYPE_AUTO
            load_mode: StagedModelLoadMode::LayerPackage,
            mtp_source: StagedMtpSourceMode::Disabled,
            selected_backend_device: String::new(),
            main_gpu: None,
            split_mode: StagedModelSplitMode::Auto,
            glm_dsa_policy_profile: 0,
            glm_dsa_policy_flags: 0,
            glm_dsa_short_prefill_max_tokens: 0,
            glm_dsa_direct_sparse_decode_max_top_k: 0,
            glm_dsa_dense_sparse_mask_max_bytes: 0,
            glm_dsa_compact_flash_min_kv: 0,
            kv_offload: StagedTristateOverride::Auto,
            kv_unified: StagedTristateOverride::Auto,
            swa_full: StagedTristateOverride::Auto,
            kv_pool_tokens: 0,
            kv_lazy_clear: StagedTristateOverride::Auto,
            kv_release_pages: StagedTristateOverride::Auto,
            kv_row_attention: StagedTristateOverride::Auto,
            op_offload: StagedTristateOverride::Auto,
            host_expert_start: 0,
            host_expert_end: 0,
            recurrent_rollback_tokens: 2,
            n_rs_resident: 0,
            execution_contract: String::new(),
            resident_identities: Vec::new(),
            import_identities: Vec::new(),
            import_bindings: Vec::new(),
            export_identities: Vec::new(),
            export_bindings: Vec::new(),
        }
    }
}

impl StagedOpenConfig {
    fn to_sys(&self) -> sys::StagedOpenConfigRecord {
        sys::StagedOpenConfigRecord {
            stage_index: self.stage_index,
            layer_start: self.layer_start,
            layer_end: self.layer_end,
            ctx_size: self.ctx_size,
            lane_count: self.lane_count,
            n_batch: self.n_batch,
            n_ubatch: self.n_ubatch,
            n_threads: self.n_threads,
            n_threads_batch: self.n_threads_batch,
            n_gpu_layers: self.n_gpu_layers,
            has_mmap: self.mmap.is_some(),
            mmap: self.mmap.unwrap_or(false),
            mlock: self.mlock,
            disable_repack: self.disable_repack,
            direct_io: self.direct_io,
            check_tensors: self.check_tensors,
            no_host_buffer: self.no_host_buffer,
            cache_type_k: self.cache_type_k,
            cache_type_v: self.cache_type_v,
            flash_attn_type: self.flash_attn_type,
            load_mode: self.load_mode,
            mtp_source: self.mtp_source,
            selected_backend_device: self.selected_backend_device.clone(),
            has_main_gpu: self.main_gpu.is_some(),
            main_gpu: self.main_gpu.unwrap_or(0),
            split_mode: self.split_mode,
            glm_dsa_policy_profile: self.glm_dsa_policy_profile,
            glm_dsa_policy_flags: self.glm_dsa_policy_flags,
            glm_dsa_short_prefill_max_tokens: self.glm_dsa_short_prefill_max_tokens,
            glm_dsa_direct_sparse_decode_max_top_k: self.glm_dsa_direct_sparse_decode_max_top_k,
            glm_dsa_dense_sparse_mask_max_bytes: self.glm_dsa_dense_sparse_mask_max_bytes,
            glm_dsa_compact_flash_min_kv: self.glm_dsa_compact_flash_min_kv,
            kv_offload: self.kv_offload,
            kv_unified: self.kv_unified,
            swa_full: self.swa_full,
            kv_pool_tokens: self.kv_pool_tokens,
            kv_lazy_clear: self.kv_lazy_clear,
            kv_release_pages: self.kv_release_pages,
            kv_row_attention: self.kv_row_attention,
            op_offload: self.op_offload,
            host_expert_start: self.host_expert_start,
            host_expert_end: self.host_expert_end,
            recurrent_rollback_tokens: self.recurrent_rollback_tokens,
            n_rs_resident: self.n_rs_resident,
            execution_contract: self.execution_contract.clone(),
            resident_identities: self.resident_identities.clone(),
            import_identities: self.import_identities.clone(),
            import_bindings: self.import_bindings.clone(),
            export_identities: self.export_identities.clone(),
            export_bindings: self.export_bindings.clone(),
        }
    }
}

/// Activation boundary descriptor returned by [`StagedModel::input_activation_boundary`] and
/// [`StagedModel::output_activation_boundary`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ActivationBoundaryDescriptor {
    pub version: u32,
    pub frontier_identity: [u8; 32],
    pub parts: Vec<ActivationPartDescriptor>,
}

/// Request parameters for [`StagedModel::apply_chat_template_json`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTemplateJsonRequest<'a> {
    pub messages_json: &'a str,
    pub tools_json: Option<&'a str>,
    pub tool_choice_json: Option<&'a str>,
    pub add_assistant: bool,
    pub enable_thinking: Option<bool>,
    pub parallel_tool_calls: bool,
    pub reasoning_format_name: Option<&'a str>,
    pub chat_template_kwargs_json: Option<&'a str>,
    pub chat_template: Option<&'a str>,
    pub use_jinja: bool,
    pub grammar: Option<&'a str>,
    pub json_schema: Option<&'a str>,
    pub skip_chat_parsing: bool,
}

/// Rendered prompt and parser metadata JSON returned by [`StagedModel::apply_chat_template_json`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTemplateJsonOutput {
    pub prompt: String,
    pub metadata_json: String,
}

/// A stage of a split model, opened as its own model.
///
/// A stage is a real model: it owns native resources and must outlive every
/// session created from it. The borrow in [`StagedSession`] enforces that.
pub struct StagedModel<'rt> {
    runtime: &'rt Runtime,
    handle: UniquePtr<sys::StagedModel>,
}

/// Architecture state flags queried from an opened [`StagedModel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ModelStateFlags {
    pub is_recurrent: bool,
    pub is_hybrid: bool,
    pub is_diffusion: bool,
}

/// A session on a stage. Borrows the stage it belongs to.
pub struct StagedSession<'model> {
    model: &'model StagedModel<'model>,
    handle: UniquePtr<sys::StagedSession>,
}

impl<'rt> StagedModel<'rt> {
    /// Opens a session on this stage.
    pub fn create_session(&self) -> Result<StagedSession<'_>, StageError> {
        let result = self.runtime.lock().pin_mut().create_staged_session(&self.handle);
        if !result.ok || result.session.is_null() {
            return Err(StageError::Rejected(result.error));
        }
        Ok(StagedSession { model: self, handle: result.session })
    }

    /// Attaches an external `LLAMA_CONTEXT_TYPE_MTP` draft model + context to this model.
    pub fn attach_mtp_draft_model(&mut self, path: &str, config: &StagedOpenConfig) -> Result<(), StageError> {
        let sys_cfg = config.to_sys();
        let result = self.runtime.lock().pin_mut().attach_mtp_draft_model(self.handle.pin_mut(), path, &sys_cfg);
        if result.ok { Ok(()) } else { Err(StageError::Rejected(result.error)) }
    }

    /// Returns this stage's declared input activation boundary descriptor, if any.
    pub fn input_activation_boundary(&self) -> Result<Option<ActivationBoundaryDescriptor>, StageError> {
        let res = sys::staged_model_input_activation_boundary(&self.handle);
        if !res.ok {
            return Err(StageError::Rejected(res.error));
        }
        Ok(res.has_boundary.then(|| ActivationBoundaryDescriptor {
            version: res.boundary.version,
            frontier_identity: res.boundary.frontier_identity,
            parts: res.boundary.parts.into_iter().map(execution::activation_part_desc_from_sys).collect(),
        }))
    }

    /// Returns this stage's declared output activation boundary descriptor, if any.
    pub fn output_activation_boundary(&self) -> Result<Option<ActivationBoundaryDescriptor>, StageError> {
        let res = sys::staged_model_output_activation_boundary(&self.handle);
        if !res.ok {
            return Err(StageError::Rejected(res.error));
        }
        Ok(res.has_boundary.then(|| ActivationBoundaryDescriptor {
            version: res.boundary.version,
            frontier_identity: res.boundary.frontier_identity,
            parts: res.boundary.parts.into_iter().map(execution::activation_part_desc_from_sys).collect(),
        }))
    }

    /// Applies the model's chat template and returns the rendered prompt plus parser metadata JSON.
    pub fn apply_chat_template_json(
        &self,
        request: &ChatTemplateJsonRequest<'_>,
    ) -> Result<ChatTemplateJsonOutput, StageError> {
        let sys_req = sys::ChatTemplateJsonRequestRecord {
            messages_json: request.messages_json.to_owned(),
            has_tools_json: request.tools_json.is_some(),
            tools_json: request.tools_json.unwrap_or_default().to_owned(),
            has_tool_choice_json: request.tool_choice_json.is_some(),
            tool_choice_json: request.tool_choice_json.unwrap_or_default().to_owned(),
            add_assistant: request.add_assistant,
            has_enable_thinking: request.enable_thinking.is_some(),
            enable_thinking: request.enable_thinking.unwrap_or(false),
            parallel_tool_calls: request.parallel_tool_calls,
            has_reasoning_format_name: request.reasoning_format_name.is_some(),
            reasoning_format_name: request.reasoning_format_name.unwrap_or_default().to_owned(),
            has_chat_template_kwargs_json: request.chat_template_kwargs_json.is_some(),
            chat_template_kwargs_json: request.chat_template_kwargs_json.unwrap_or_default().to_owned(),
            has_chat_template: request.chat_template.is_some(),
            chat_template: request.chat_template.unwrap_or_default().to_owned(),
            use_jinja: request.use_jinja,
            has_grammar: request.grammar.is_some(),
            grammar: request.grammar.unwrap_or_default().to_owned(),
            has_json_schema: request.json_schema.is_some(),
            json_schema: request.json_schema.unwrap_or_default().to_owned(),
            skip_chat_parsing: request.skip_chat_parsing,
        };
        let res = sys::staged_model_apply_chat_template_json(&self.handle, &sys_req);
        if res.ok {
            Ok(ChatTemplateJsonOutput { prompt: res.prompt, metadata_json: res.metadata_json })
        } else {
            Err(StageError::Rejected(res.error))
        }
    }

    /// Parses generated chat completion output using metadata JSON produced by `apply_chat_template_json`.
    pub fn parse_chat_response_json(
        generated_text: &str,
        metadata_json: &str,
        is_partial: bool,
    ) -> Result<String, StageError> {
        let res = sys::parse_chat_response_json(generated_text, metadata_json, is_partial);
        if res.ok { Ok(res.message_json) } else { Err(StageError::Rejected(res.error)) }
    }

    /// Queries whether the loaded model uses recurrent, hybrid, or diffusion state.
    #[must_use]
    pub fn model_state_flags(&self) -> Option<ModelStateFlags> {
        let flags = sys::staged_model_state_flags(&self.handle);
        flags.present.then_some(ModelStateFlags {
            is_recurrent: flags.is_recurrent,
            is_hybrid: flags.is_hybrid,
            is_diffusion: flags.is_diffusion,
        })
    }

    /// Reads a string GGUF metadata value by key from the loaded model.
    #[must_use]
    pub fn meta_val_str(&self, key: &str) -> Option<String> {
        let res = sys::staged_model_meta_val_str(&self.handle, key);
        res.found.then_some(res.value)
    }

    /// Non-owning pointer to the underlying `llama_model`, valid while `self` lives.
    #[must_use]
    pub fn llama_model(&self) -> *const std::ffi::c_void {
        sys::staged_model_llama_model(&self.handle).cast()
    }

    /// Non-owning pointer to the underlying `llama_context`, valid while `self` lives.
    #[must_use]
    pub fn llama_context(&self) -> *mut std::ffi::c_void {
        sys::staged_model_llama_context(&self.handle).cast()
    }

    pub(crate) fn runtime(&self) -> &'rt Runtime {
        self.runtime
    }
}

impl StagedSession<'_> {
    pub(crate) fn runtime(&self) -> &Runtime {
        self.model.runtime()
    }

    pub(crate) fn handle(&self) -> &sys::StagedSession {
        self.handle.as_ref().expect("a StagedSession always holds its handle")
    }

    pub(crate) fn split_mut(&mut self) -> (&Runtime, std::pin::Pin<&mut sys::StagedSession>) {
        (self.model.runtime(), self.handle.pin_mut())
    }

    /// Current KV/token position on this session.
    #[must_use]
    pub fn position(&self) -> i32 {
        sys::staged_session_position(self.handle())
    }

    /// Sets the tracked KV/token position on this session.
    pub fn set_position(&mut self, n_past: i32) -> Result<(), StageError> {
        let res = sys::staged_session_set_position(self.handle.pin_mut(), n_past);
        if res.ok { Ok(()) } else { Err(StageError::Rejected(res.error)) }
    }

    /// Sequence ID leased to this session.
    #[must_use]
    pub fn sequence_id(&self) -> i32 {
        sys::staged_session_sequence_id(self.handle())
    }

    /// Begins an external decode critical section on this session's sequence.
    pub fn begin_external_decode(&mut self) -> Result<(), StageError> {
        let res = sys::staged_session_begin_external_decode(self.handle.pin_mut());
        if res.ok { Ok(()) } else { Err(StageError::Rejected(res.error)) }
    }

    /// Ends an external decode critical section on this session's sequence.
    pub fn end_external_decode(&mut self) -> Result<(), StageError> {
        let res = sys::staged_session_end_external_decode(self.handle.pin_mut());
        if res.ok { Ok(()) } else { Err(StageError::Rejected(res.error)) }
    }

    /// Restores recorded token history after KV checkpoint import or external decode.
    pub fn restore_token_history(&mut self, tokens: &[Token]) -> Result<(), StageError> {
        let res = sys::staged_session_restore_token_history(self.handle.pin_mut(), tokens_as_native(tokens));
        if res.ok { Ok(()) } else { Err(StageError::Rejected(res.error)) }
    }

    /// Clears recorded tokens and KV state so the session can be re-fed from position zero.
    pub fn reset(&mut self) -> Result<(), StageError> {
        let res = sys::staged_session_reset(self.handle.pin_mut());
        if res.ok { Ok(()) } else { Err(StageError::Rejected(res.error)) }
    }

    /// Non-owning pointer to the parent stage's `llama_context`, valid while the parent stage lives.
    #[must_use]
    pub fn llama_context(&self) -> *mut std::ffi::c_void {
        sys::staged_session_llama_context(self.handle()).cast()
    }
    /// Embeds `tokens` into `output`, which must hold one embedding.
    ///
    /// Returns the number of values written, or the backend's reason: a
    /// non-terminal stage has no pooling head and refuses to embed.
    pub fn embed_into(&mut self, tokens: &[Token], output: &mut [f32]) -> Result<usize, StageError> {
        let result =
            self.model.runtime.lock().pin_mut().staged_embed(self.handle.pin_mut(), tokens_as_native(tokens), output);
        if result.ok { Ok(result.dimensions) } else { Err(StageError::Rejected(result.error)) }
    }

    /// Reads bounded, unsampled conditional log probabilities for `selected`
    /// tokens from the final row after feeding `tokens` (patch 0011). Never
    /// samples a token and never changes sampler history. Fed tokens beyond
    /// [`StagedSession::batch_width`] are a typed rejection, never a native
    /// abort.
    pub fn read_selected_log_probs(&mut self, tokens: &[Token], selected: &[Token]) -> Result<Vec<f32>, StageError> {
        let result = self.model.runtime.lock().pin_mut().staged_readout(
            self.handle.pin_mut(),
            tokens_as_native(tokens),
            tokens_as_native(selected),
        );
        if result.ok { Ok(result.scores) } else { Err(StageError::Rejected(result.error)) }
    }

    /// The maximum number of tokens one readout or embed can feed. The bound
    /// belongs to the session: the facade reads it from the session and
    /// rejects a larger batch before any native call.
    pub fn batch_width(&self) -> usize {
        self.model.runtime.lock().staged_batch_width(&self.handle).max(0) as usize
    }
}

/// Why a stage could not be opened or used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageError {
    /// The backend refused; the message is its own explanation.
    Rejected(String),
}

impl std::fmt::Display for StageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(message) => write!(formatter, "stage rejected: {message}"),
        }
    }
}

impl std::error::Error for StageError {}

/// One stage of a model split across runtimes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagePlan {
    /// Layers this stage owns, half-open.
    pub layers: std::ops::Range<i32>,
    /// Hex-encoded contract the planner produced for this stage.
    pub execution_contract_hex: String,
    /// Hex-encoded identities of the tensors the stage keeps resident.
    pub resident_identities: Vec<String>,
    /// Values consumed from the predecessor stage.
    pub imports: Vec<FrontierValue>,
    /// Values handed to the successor stage.
    pub exports: Vec<FrontierValue>,
    /// Values this stage is handed as input (attention masks, positions, ...).
    pub request_inputs: Vec<FrontierValue>,
    /// Hex-encoded identities of the slice this stage is.
    pub profile_id: String,
    pub graph_identity: String,
    pub profile_identity: String,
    pub slice_identity: String,
    pub source_snapshot: String,
    pub graph_configuration: String,
    pub backend: String,
    /// What the stage's state looks like, without materialising it.
    pub semantics: StageSemantics,
}

/// State shape of one stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageSemantics {
    /// Values crossing the boundary in either direction.
    pub frontier_values: usize,
    /// State effects (KV or recurrent) this stage touches.
    pub state_effects: usize,
    /// How many of those are written.
    pub written_state_effects: usize,
    /// True when the stage holds recurrent state rather than attention KV.
    pub recurrent: bool,
}

/// Outcome of validating a plan chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChainError {
    /// The chain is not a valid split; the message names the broken rule.
    Invalid(String),
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) => write!(formatter, "invalid stage chain: {message}"),
        }
    }
}

impl std::error::Error for ChainError {}

/// One value crossing a stage boundary. Both halves are hex-encoded tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierValue {
    pub identity: String,
    pub binding: String,
}

/// Why a model could not be split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StagePlanError {
    /// The planner refused the request; the message says why.
    Rejected(String),
    /// The bridge could not even build the plan vector; an empty result is
    /// this surface's out-of-memory spelling, never a valid plan.
    OutOfMemory,
}

impl std::fmt::Display for StagePlanError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(message) => write!(formatter, "stage plan rejected: {message}"),
            Self::OutOfMemory => write!(formatter, "stage plan out of memory"),
        }
    }
}

/// An empty plan vector is the bridge's out-of-memory spelling, never a
/// valid plan: a request for at least one stage always yields at least one.
fn plan_or_oom(plans: Vec<StagePlan>) -> Result<Vec<StagePlan>, StagePlanError> {
    if plans.is_empty() { Err(StagePlanError::OutOfMemory) } else { Ok(plans) }
}

impl std::error::Error for StagePlanError {}

pub struct Model<'rt> {
    runtime: &'rt Runtime,
    handle: UniquePtr<sys::Model>,
}

impl Model<'_> {
    pub fn create_session(&self, config: SessionConfig) -> Result<Session<'_>, RuntimeError> {
        let mut bridge = self.runtime.lock();
        let created = bridge.pin_mut().create_session(
            &self.handle,
            sys::SessionConfig { max_tokens: config.max_tokens, sequences: config.sequences },
        );
        runtime_result(created.status)?;
        let mut handle = created.session;

        let workload = bridge.workload(&handle);
        if let Err(error) = runtime_result(workload.status) {
            let _ = bridge.pin_mut().release_session(handle.pin_mut());
            return Err(error);
        }
        Ok(Session { runtime: self.runtime, _model: PhantomData, handle, workload: workload_info(workload.info) })
    }
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        // Sessions borrow the model, so none are live: this cannot fail with
        // ModelInUse, and a stale handle after shutdown is nothing to report.
        let _ = self.runtime.lock().pin_mut().unload_model(self.handle.pin_mut());
    }
}

pub struct Session<'m> {
    runtime: &'m Runtime,
    _model: PhantomData<&'m ()>,
    handle: UniquePtr<sys::Session>,
    workload: WorkloadInfo,
}

impl Session<'_> {
    #[must_use]
    pub fn workload(&self) -> &WorkloadInfo {
        &self.workload
    }

    pub fn tokenize(&mut self, text: &str) -> Result<Vec<Token>, WorkloadError> {
        let mut tokens = Vec::new();
        self.tokenize_into(text, &mut tokens)?;
        Ok(tokens)
    }

    /// Replaces the contents of `tokens`, reusing its allocation.
    pub fn tokenize_into(&mut self, text: &str, tokens: &mut Vec<Token>) -> Result<(), WorkloadError> {
        let mut native = tokens_into_native(std::mem::take(tokens));
        let status = self.runtime.lock().pin_mut().tokenize(&self.handle, text, &mut native);
        *tokens = tokens_from_native(native);
        workload_result(status, "")
    }

    /// One unit-normalised embedding of `tokens`.
    pub fn embed(&mut self, tokens: &[Token]) -> Result<Vec<f32>, WorkloadError> {
        let mut output = vec![0.0f32; self.workload.output_dimensions];
        let written = self.embed_into(tokens, &mut output)?;
        output.truncate(written);
        Ok(output)
    }

    /// One score per document for `query`, decoded in a single native pass.
    /// Needs a session created with `SessionConfig::sequences` at least
    /// `documents.len()`.
    pub fn rerank_batch(&mut self, query: &str, documents: &[&str]) -> Result<Vec<f32>, WorkloadError> {
        let mut scores = vec![0.0f32; documents.len()];
        let result = self.runtime.lock().pin_mut().rerank_batch(&self.handle, query, documents, &mut scores);
        workload_result(result.status, &result.error)?;
        Ok(scores)
    }

    /// One unit-normalised embedding per group, decoded in a single native
    /// pass. Needs an embedding session created with `SessionConfig::sequences`
    /// at least `groups.len()`.
    pub fn embed_batch(&mut self, groups: &[&[Token]]) -> Result<Vec<Vec<f32>>, WorkloadError> {
        let extent = batch_extent(&self.workload, groups.iter().map(|group| group.len()))?;
        let dimensions = self.workload.output_dimensions;
        let mut flat: Vec<i32> = Vec::with_capacity(extent.tokens);
        let mut lengths: Vec<u32> = Vec::with_capacity(groups.len());
        for group in groups {
            flat.extend(group.iter().map(|token| token.0));
            lengths.push(u32::try_from(group.len()).map_err(|_| WorkloadError::TooManyTokens)?);
        }

        let mut output = vec![0.0f32; extent.values];
        let result = self.runtime.lock().pin_mut().embed_batch(&self.handle, &flat, &lengths, &mut output);
        workload_result(result.status, &result.error)?;
        Ok(output.chunks_exact(dimensions).map(<[f32]>::to_vec).collect())
    }

    /// Writes the embedding into the front of `output` and returns its width.
    pub fn embed_into(&mut self, tokens: &[Token], output: &mut [f32]) -> Result<usize, WorkloadError> {
        // The native check would report the zero width first; the kind is the
        // better answer and is already known here.
        if self.workload.kind != WorkloadKind::Embedding {
            return Err(WorkloadError::UnsupportedWorkload);
        }
        let result = self.runtime.lock().pin_mut().embed(&self.handle, tokens_as_native(tokens), output);
        if result.status == sys::WorkloadStatus::OutputTooSmall {
            return Err(WorkloadError::OutputTooSmall { required: result.dimensions });
        }
        workload_result(result.status, &result.error)?;
        Ok(result.dimensions)
    }

    pub fn rerank(&mut self, query: &str, document: &str) -> Result<Rerank, WorkloadError> {
        let result = self.runtime.lock().pin_mut().rerank(&self.handle, query, document);
        workload_result(result.status, &result.error)?;
        Ok(Rerank { score: result.score, token_count: result.token_count })
    }

    /// Runs the encoder over `tokens`; returns the token the decoder starts from.
    pub fn encode(&mut self, tokens: &[Token]) -> Result<Token, WorkloadError> {
        let result = self.runtime.lock().pin_mut().encode(&self.handle, tokens_as_native(tokens));
        workload_result(result.status, &result.error)?;
        Ok(Token(result.decoder_start))
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        let _ = self.runtime.lock().pin_mut().release_session(self.handle.pin_mut());
    }
}

/// How much of each buffer one `embed_batch` call fills, settled before
/// anything is allocated or the bridge is called.
#[derive(Debug, PartialEq, Eq)]
struct BatchExtent {
    /// Values in the flattened token buffer.
    tokens: usize,
    /// Values in the output buffer: one embedding per group.
    values: usize,
}

/// Sizes a batch against the session's workload: what the backend would
/// refuse is refused here, as a typed error rather than a wrapping size.
fn batch_extent(
    workload: &WorkloadInfo,
    lengths: impl ExactSizeIterator<Item = usize>,
) -> Result<BatchExtent, WorkloadError> {
    // The native check would report the zero width first; the kind is the
    // better answer and is already known here.
    if workload.kind != WorkloadKind::Embedding {
        return Err(WorkloadError::UnsupportedWorkload);
    }
    let dimensions = workload.output_dimensions;
    if dimensions == 0 {
        return Err(WorkloadError::NoEmbeddingDimensions);
    }
    // A size that does not fit exceeds any sequence or token budget a session
    // was created with, which is what the backend would have said.
    let values = dimensions.checked_mul(lengths.len()).ok_or(WorkloadError::TooManySequences)?;
    let tokens = lengths
        .into_iter()
        .try_fold(0usize, |total, length| total.checked_add(length).ok_or(WorkloadError::TooManyTokens))?;
    Ok(BatchExtent { tokens, values })
}

/// The model path: the bridge carries the loader's reason in
/// `ModelResult.error`, and it stops here unless something reads it.
fn model_result(result: &sys::ModelResult) -> Result<(), RuntimeError> {
    use sys::RuntimeStatus as S;
    match result.status {
        S::LoadFailed => Err(RuntimeError::LoadFailed { message: result.error.to_string() }),
        status => runtime_result(status),
    }
}

fn runtime_result(status: sys::RuntimeStatus) -> Result<(), RuntimeError> {
    use sys::RuntimeStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::InvalidModel => RuntimeError::InvalidModel,
        S::InvalidSession => RuntimeError::InvalidSession,
        S::ModelInUse => RuntimeError::ModelInUse,
        S::AllocationFailed => RuntimeError::AllocationFailed,
        // Sessions never fail a load; a status-only caller has no message to
        // carry. The model path goes through model_result below.
        S::LoadFailed => RuntimeError::LoadFailed { message: String::new() },
        S::SessionCreationFailed => RuntimeError::SessionCreationFailed,
        S::UnsupportedConfiguration => RuntimeError::UnsupportedConfiguration,
        S::CapacityExceeded => RuntimeError::CapacityExceeded,
        S::InvalidBackendResult => RuntimeError::InvalidBackendResult,
        _ => RuntimeError::Internal,
    })
}

fn workload_result(status: sys::WorkloadStatus, error: &str) -> Result<(), WorkloadError> {
    use sys::WorkloadStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::InvalidSession => WorkloadError::InvalidSession,
        S::UnsupportedWorkload => WorkloadError::UnsupportedWorkload,
        S::UnsupportedClassifierCount => WorkloadError::UnsupportedClassifierCount,
        S::EmptyInput => WorkloadError::EmptyInput,
        S::TooManyTokens => WorkloadError::TooManyTokens,
        S::TooManySequences => WorkloadError::TooManySequences,
        S::TokenizationFailed => WorkloadError::TokenizationFailed,
        S::NoEmbeddingDimensions => WorkloadError::NoEmbeddingDimensions,
        // The width travels with the result, not the status; see embed_into.
        S::OutputTooSmall => WorkloadError::OutputTooSmall { required: 0 },
        S::AllocationFailed => WorkloadError::AllocationFailed,
        S::DecodeFailed => WorkloadError::DecodeFailed { message: error.to_owned() },
        S::EncodeFailed => WorkloadError::EncodeFailed { message: error.to_owned() },
        S::NoDecoderStartToken => WorkloadError::NoDecoderStartToken,
        S::NoOutput => WorkloadError::NoOutput,
        S::DimensionMismatch => WorkloadError::DimensionMismatch,
        _ => WorkloadError::Internal,
    })
}

fn workload_info(info: sys::WorkloadInfo) -> WorkloadInfo {
    use sys::WorkloadKind as K;
    let kind = match info.kind {
        K::CausalGeneration => WorkloadKind::CausalGeneration,
        K::Embedding => WorkloadKind::Embedding,
        K::Rerank => WorkloadKind::Rerank,
        K::EncoderDecoder => WorkloadKind::EncoderDecoder,
        other => unreachable!("facade produced WorkloadKind {}", other.repr),
    };
    let pooling = native_pooling(info.pooling);
    let embedding_pooling = match native_pooling(info.embedding_pooling) {
        NativePooling::None => Some(Pooling::None),
        NativePooling::Mean => Some(Pooling::Mean),
        NativePooling::Cls => Some(Pooling::Cls),
        NativePooling::Last => Some(Pooling::Last),
        NativePooling::Unspecified | NativePooling::Rank | NativePooling::Other(_) => None,
    };
    WorkloadInfo {
        kind,
        pooling,
        embedding_pooling,
        output_dimensions: info.output_dimensions,
        classifier_outputs: info.classifier_outputs,
        has_encoder: info.has_encoder,
        has_decoder: info.has_decoder,
    }
}

fn native_pooling(pooling: sys::NativePooling) -> NativePooling {
    use sys::NativePooling as P;
    match pooling {
        P::Unspecified => NativePooling::Unspecified,
        P::None => NativePooling::None,
        P::Mean => NativePooling::Mean,
        P::Cls => NativePooling::Cls,
        P::Last => NativePooling::Last,
        P::Rank => NativePooling::Rank,
        other => NativePooling::Other(other.repr),
    }
}

// Token is repr(transparent) over i32: same size, alignment and allocation
// layout, so a Vec or slice of one is a Vec or slice of the other.
pub(crate) fn tokens_as_native(tokens: &[Token]) -> &[i32] {
    // SAFETY: see above; the slice keeps its length and lifetime.
    unsafe { std::slice::from_raw_parts(tokens.as_ptr().cast::<i32>(), tokens.len()) }
}

pub(crate) fn tokens_slice_from_native(tokens: &[i32]) -> &[Token] {
    // SAFETY: `Token` is `#[repr(transparent)]` over `i32`.
    unsafe { std::slice::from_raw_parts(tokens.as_ptr().cast::<Token>(), tokens.len()) }
}

pub(crate) fn tokens_into_native(mut tokens: Vec<Token>) -> Vec<i32> {
    let (ptr, len, capacity) = (tokens.as_mut_ptr(), tokens.len(), tokens.capacity());
    std::mem::forget(tokens);
    // SAFETY: see above; the allocation was made for `capacity` elements of
    // the same size and alignment, and `tokens` no longer owns it.
    unsafe { Vec::from_raw_parts(ptr.cast::<i32>(), len, capacity) }
}

pub(crate) fn tokens_from_native(mut tokens: Vec<i32>) -> Vec<Token> {
    let (ptr, len, capacity) = (tokens.as_mut_ptr(), tokens.len(), tokens.capacity());
    std::mem::forget(tokens);
    // SAFETY: as tokens_into_native, in the other direction.
    unsafe { Vec::from_raw_parts(ptr.cast::<Token>(), len, capacity) }
}

const _: () = {
    assert!(size_of::<Token>() == size_of::<i32>());
    assert!(align_of::<Token>() == align_of::<i32>());
    // The bridge pins the same numbers against the facade's constants.
    assert!(ASR_MAX_SAMPLES == ASR_SAMPLE_RATE as usize * 60 * 30);
};

// A closure coerced to `fn()`: the body is type-checked, never run.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_send_sync<T: Send + Sync>() {}
    // `NgramCache` is *not thread-affine; serialise calls*.
    assert_send::<NgramCache>();
    // `SessionState` is *not thread-affine; serialise calls*.
    assert_send::<SessionState>();
    // `ChatSampler` is *not thread-affine; serialise calls*.
    assert_send::<ChatSampler>();
    // `NativeBatchScratch` is *not thread-affine; serialise calls*.
    assert_send::<NativeBatchScratch>();
    // VerifyWindow and MTP handles are *not thread-affine; serialise calls*.
    assert_send::<VerifyCheckpoint>();
    assert_send::<VerifyCheckpointPool>();
    assert_send::<VerifyWindowHost>();
    assert_send::<VerifyWindowLedger>();
    assert_send::<MtpPrefixState>();
    assert_send::<MtpScratch>();
    assert_send::<MtpDrafter>();
    assert_send::<VerifyFrameOutput>();
    assert_send::<VerifyFrameMetadata>();
    assert_send::<MtpDraftProposal>();
    assert_send::<VerifyWindowError>();
    assert_send::<MtpDraftError>();
    assert_send::<MtpError>();
    // `ClefModel` owns one `llama_context`; *not thread-affine; serialise mutating calls*.
    assert_send::<ClefModel>();
    // The owner's thread model is immutable-after-construction (see `AsrModel`).
    assert_send_sync::<AsrModel>();
    assert_send_sync::<ModelPackageInfo>();
};

pub use skippy_sys::{ClefMetadataEntry, ClefModelInfo, ClefOrder};

/// Why a Clef decision call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ClefErrorKind {
    #[error("this build was compiled without Clef decision support")]
    Unsupported,
    #[error("the Clef request or open options were rejected")]
    InvalidArgument,
    #[error("the file is not a Clef decision model")]
    ModelError,
    #[error("the Clef prompt exceeds the model context")]
    ContextOverflow,
    #[error("the Clef runtime failed")]
    RuntimeError,
}

/// A failed Clef decision call: the kind, and the native reason when there is one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClefError {
    pub kind: ClefErrorKind,
    /// The native explanation; empty when allocation failed before copying text.
    pub message: String,
}

impl std::fmt::Display for ClefError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for ClefError {}

fn clef_result(status: sys::ClefStatus, message: &str) -> Result<(), ClefError> {
    use sys::ClefStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::Unsupported => ClefErrorKind::Unsupported,
        S::InvalidArgument => ClefErrorKind::InvalidArgument,
        S::ModelError => ClefErrorKind::ModelError,
        S::ContextOverflow => ClefErrorKind::ContextOverflow,
        _ => ClefErrorKind::RuntimeError,
    };
    Err(ClefError { kind, message: message.to_owned() })
}

/// Planned tokens and per-token decision orders for a Clef request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClefPlan {
    pub tokens: Vec<Token>,
    pub orders: Vec<ClefOrder>,
    pub option_count: usize,
}

/// An opened Clef decision model (`skippy::llama::ClefModel`).
///
/// Not thread-affine: may move between threads (`Send`), while callers must
/// serialise mutating [`Self::read`] calls (`!Sync`).
pub struct ClefModel {
    handle: UniquePtr<sys::ClefModel>,
    info: ClefModelInfo,
}

impl std::fmt::Debug for ClefModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("ClefModel").field("info", &self.info).finish_non_exhaustive()
    }
}

impl ClefModel {
    /// Opens a Clef GGUF with a single-batch context of `context_tokens`.
    pub fn open(path: &str, context_tokens: u32, threads: i32, gpu_layers: Option<i32>) -> Result<Self, ClefError> {
        let result = sys::clef_model_open(path, context_tokens, threads, gpu_layers.unwrap_or(-1));
        clef_result(result.status, &result.error)?;
        let handle = result.model;
        if handle.is_null() {
            return Err(ClefError {
                kind: ClefErrorKind::RuntimeError,
                message: "clef_model_open returned no model".to_owned(),
            });
        }
        Ok(Self { handle, info: result.info })
    }

    #[must_use]
    pub fn info(&self) -> &ClefModelInfo {
        &self.info
    }

    /// Plans prompt tokens and decision-order marks for `request_json`.
    pub fn plan(&self, request_json: &str) -> Result<ClefPlan, ClefError> {
        let result = self.handle().plan(request_json);
        clef_result(result.status, &result.error)?;
        Ok(ClefPlan {
            tokens: tokens_from_native(result.tokens),
            orders: result.orders,
            option_count: result.option_count,
        })
    }

    /// Evaluates one Clef joint decision read and returns one raw score per option.
    pub fn read(&mut self, request_json: &str) -> Result<Vec<f32>, ClefError> {
        let result = self.handle.pin_mut().read(request_json);
        clef_result(result.status, &result.error)?;
        Ok(result.scores)
    }

    fn handle(&self) -> &sys::ClefModel {
        self.handle.as_ref().expect("a ClefModel always holds its handle")
    }
}

/// Maximum n-gram prefix length supported by [`NgramCache`].
pub const NGRAM_CACHE_MAX_NGRAM: usize = 4;

/// Why an N-gram cache operation failed.
#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
pub enum NgramError {
    #[error("invalid n-gram window: {message}")]
    InvalidWindow { message: String },
    #[error("n-gram history capacity exceeded: {message}")]
    HistoryOverflow { message: String },
    #[error("invalid n-gram draft limit {max_draft}: exceeds u16::MAX")]
    InvalidDraftLimit { max_draft: usize },
    #[error("n-gram allocation failed")]
    AllocationFailed,
    #[error("n-gram cache failed: {message}")]
    Internal { message: String },
}

/// Request-local N-gram proposal cache backed by pure C++23 (`skippy_core`).
///
/// Feed only committed history through [`Self::reset`] and [`Self::append`].
/// [`Self::draft_after`] borrows `&self` and performs zero history copies.
pub struct NgramCache {
    handle: UniquePtr<sys::NgramCacheHandle>,
}

impl std::fmt::Debug for NgramCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("NgramCache").finish_non_exhaustive()
    }
}

impl NgramCache {
    pub fn new(ngram_min: usize, ngram_max: usize) -> Result<Self, NgramError> {
        let (Ok(min_len), Ok(max_len)) = (u16::try_from(ngram_min), u16::try_from(ngram_max)) else {
            return Err(NgramError::InvalidWindow {
                message: format!(
                    "n-gram window {ngram_min}..={ngram_max} exceeds NGRAM_CACHE_MAX_NGRAM ({NGRAM_CACHE_MAX_NGRAM})"
                ),
            });
        };
        let result = sys::ngram_cache_create(min_len, max_len);
        ngram_result(result.status, &result.error)?;
        let handle = result.cache;
        if handle.is_null() {
            return Err(NgramError::Internal { message: "ngram_cache_create returned a null handle".to_owned() });
        }
        Ok(Self { handle })
    }

    pub fn reset(&mut self, history: &[i32]) -> Result<(), NgramError> {
        let result = self.handle.pin_mut().reset(history);
        ngram_result(result.status, &result.error)
    }

    pub fn append(&mut self, committed: &[i32]) -> Result<(), NgramError> {
        if committed.is_empty() {
            return Ok(());
        }
        let result = self.handle.pin_mut().append(committed);
        ngram_result(result.status, &result.error)
    }

    pub fn draft_after(&self, continuation_prefix: &[i32], max_draft: usize) -> Result<Vec<i32>, NgramError> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        let max_draft = u16::try_from(max_draft).map_err(|_| NgramError::InvalidDraftLimit { max_draft })?;
        let result = self.handle().draft_after(continuation_prefix, max_draft);
        ngram_result(result.status, &result.error)?;
        Ok(result.tokens)
    }

    fn handle(&self) -> &sys::NgramCacheHandle {
        self.handle.as_ref().expect("an NgramCache always holds its handle")
    }
}

fn ngram_result(status: sys::NgramStatus, message: &str) -> Result<(), NgramError> {
    use sys::NgramStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::InvalidWindow => NgramError::InvalidWindow { message: message.to_owned() },
        S::HistoryOverflow => NgramError::HistoryOverflow { message: message.to_owned() },
        S::AllocationFailed => NgramError::AllocationFailed,
        _ => NgramError::Internal { message: message.to_owned() },
    })
}

/// Kind of ggml backend device reported by [`backend_devices`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendDeviceType {
    Cpu,
    Gpu,
    IntegratedGpu,
    Accelerator,
    Meta,
}

/// Description of one ggml backend device available to the native runtime.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BackendDevice {
    pub name: String,
    pub description: Option<String>,
    pub device_id: Option<String>,
    pub memory_free: u64,
    pub memory_total: u64,
    pub device_type: BackendDeviceType,
    pub caps: u64,
}

/// Why querying ggml backend devices failed.
#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
pub enum BackendDeviceError {
    #[error("backend device discovery is unavailable: {message}")]
    Unsupported { message: String },
    #[error("backend device allocation failed")]
    AllocationFailed,
    #[error("backend device query failed: {message}")]
    Internal { message: String },
}

/// Enumerates every ggml backend device available to the process.
pub fn backend_devices() -> Result<Vec<BackendDevice>, BackendDeviceError> {
    use sys::DeviceStatus as S;
    let result = sys::backend_devices();
    match result.status {
        S::Ok => Ok(result
            .devices
            .into_iter()
            .map(|device| BackendDevice {
                name: device.name,
                description: device.has_description.then_some(device.description),
                device_id: device.has_device_id.then_some(device.device_id),
                memory_free: device.memory_free,
                memory_total: device.memory_total,
                device_type: backend_device_type(device.device_type),
                caps: device.caps,
            })
            .collect()),
        S::Unsupported => Err(BackendDeviceError::Unsupported { message: result.error }),
        S::AllocationFailed => Err(BackendDeviceError::AllocationFailed),
        _ => Err(BackendDeviceError::Internal { message: result.error }),
    }
}

/// Architectural role of a tensor inside a GGUF model package.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorRole {
    Unknown,
    Metadata,
    Embedding,
    Layer,
    FinalNorm,
    Output,
}

/// Parsed metadata for one tensor inside a GGUF model package.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PackageTensorInfo {
    pub name: String,
    pub layer_index: Option<u32>,
    pub role: TensorRole,
    pub ggml_type: u32,
    pub byte_size: u64,
    pub element_count: u64,
}

/// Why a model package operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum PackageErrorKind {
    #[error("this build was compiled without native GGUF package support")]
    Unsupported,
    #[error("invalid model package argument")]
    InvalidArgument,
    #[error("invalid or unreadable GGUF model package")]
    ModelError,
    #[error("model package I/O failed")]
    IoError,
    #[error("native model package failure")]
    Internal,
}

/// A failed GGUF model package operation: the kind and native reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageError {
    pub kind: PackageErrorKind,
    pub message: String,
}

impl std::fmt::Display for PackageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for PackageError {}

/// An opened GGUF package metadata reader (`skippy::llama::ModelPackageInfo`).
///
/// Immutable after construction (`Send + Sync`).
pub struct ModelPackageInfo {
    handle: UniquePtr<sys::ModelPackageInfo>,
}

impl std::fmt::Debug for ModelPackageInfo {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("ModelPackageInfo").field("tensor_count", &self.tensor_count()).finish()
    }
}

impl ModelPackageInfo {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PackageError> {
        let path_str = path_as_utf8(path.as_ref())?;
        let result = sys::model_package_open(path_str);
        package_result(result.status, &result.error)?;
        let handle = result.info;
        if handle.is_null() {
            return Err(PackageError {
                kind: PackageErrorKind::Internal,
                message: "model_package_open returned no info handle".to_owned(),
            });
        }
        Ok(Self { handle })
    }

    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.handle().tensor_count()
    }

    pub fn tensor_at(&self, index: usize) -> Result<PackageTensorInfo, PackageError> {
        let result = self.handle().tensor_at(index);
        package_result(result.status, &result.error)?;
        Ok(PackageTensorInfo {
            name: result.tensor.name,
            layer_index: result.tensor.has_layer_index.then_some(result.tensor.layer_index),
            role: tensor_role(result.tensor.role),
            ggml_type: result.tensor.ggml_type,
            byte_size: result.tensor.byte_size,
            element_count: result.tensor.element_count,
        })
    }

    pub fn tensors(&self) -> Result<Vec<PackageTensorInfo>, PackageError> {
        (0..self.tensor_count()).map(|index| self.tensor_at(index)).collect()
    }

    fn handle(&self) -> &sys::ModelPackageInfo {
        self.handle.as_ref().expect("a ModelPackageInfo always holds its handle")
    }
}

pub fn write_gguf_metadata_from_parts(
    input_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
) -> Result<(), PackageError> {
    let inputs = paths_as_utf8(input_paths)?;
    let output = path_as_utf8(output_path.as_ref())?;
    let result = sys::write_gguf_metadata_from_parts(&inputs, output);
    package_result(result.status, &result.error)
}

pub fn write_gguf_from_parts(
    input_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
) -> Result<(), PackageError> {
    write_gguf_from_parts_impl(input_paths, output_path, false)
}

pub fn write_gguf_from_parts_consuming(
    input_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
) -> Result<(), PackageError> {
    write_gguf_from_parts_impl(input_paths, output_path, true)
}

fn write_gguf_from_parts_impl(
    input_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
    consume_inputs: bool,
) -> Result<(), PackageError> {
    let inputs = paths_as_utf8(input_paths)?;
    let output = path_as_utf8(output_path.as_ref())?;
    let result = sys::write_gguf_from_parts(&inputs, output, consume_inputs);
    package_result(result.status, &result.error)
}

fn path_as_utf8(path: &Path) -> Result<&str, PackageError> {
    path.to_str().ok_or_else(|| PackageError {
        kind: PackageErrorKind::InvalidArgument,
        message: "package path is not valid UTF-8".to_owned(),
    })
}

fn paths_as_utf8(paths: &[impl AsRef<Path>]) -> Result<Vec<&str>, PackageError> {
    paths.iter().map(|path| path_as_utf8(path.as_ref())).collect()
}

fn tensor_role(role: sys::PackageTensorRole) -> TensorRole {
    use sys::PackageTensorRole as R;
    match role {
        R::Unknown => TensorRole::Unknown,
        R::Metadata => TensorRole::Metadata,
        R::Embedding => TensorRole::Embedding,
        R::Layer => TensorRole::Layer,
        R::FinalNorm => TensorRole::FinalNorm,
        R::Output => TensorRole::Output,
        other => unreachable!("facade produced PackageTensorRole {}", other.repr),
    }
}

fn package_result(status: sys::PackageStatus, message: &str) -> Result<(), PackageError> {
    use sys::PackageStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::Unsupported => PackageErrorKind::Unsupported,
        S::InvalidArgument => PackageErrorKind::InvalidArgument,
        S::ModelError => PackageErrorKind::ModelError,
        S::IoError => PackageErrorKind::IoError,
        _ => PackageErrorKind::Internal,
    };
    Err(PackageError { kind, message: message.to_owned() })
}

fn backend_device_type(device_type: sys::BackendDeviceType) -> BackendDeviceType {
    use sys::BackendDeviceType as T;
    match device_type {
        T::Cpu => BackendDeviceType::Cpu,
        T::Gpu => BackendDeviceType::Gpu,
        T::IntegratedGpu => BackendDeviceType::IntegratedGpu,
        T::Accelerator => BackendDeviceType::Accelerator,
        T::Meta => BackendDeviceType::Meta,
        other => unreachable!("facade produced BackendDeviceType {}", other.repr),
    }
}

/// Binds the llama.cpp entry points skippy_api's backend calls to the native
/// runtime the host loaded, through the `skippy-sys/dynamic-loader` stubs.
/// Call it once after the runtime loads and before the first [`Runtime`] call.
/// Returns false, binding nothing, when the runtime lacks an entry point this
/// build needs: an incompatible runtime is then reported where it loads,
/// instead of aborting at its first use.
#[cfg(feature = "dynamic-loader")]
pub fn bind_dynamic_runtime(lookup: impl FnMut(&std::ffi::CStr) -> *const std::ffi::c_void) -> bool {
    sys::dynamic::bind_dynamic_symbols(lookup)
}

/// Whether the bound native runtime exports the whisper entry points.
#[cfg(feature = "dynamic-loader")]
pub fn dynamic_whisper_available() -> bool {
    sys::dynamic::whisper_available()
}

/// Whether the bound native runtime exports the Laya C ABI entry points.
#[cfg(feature = "dynamic-loader")]
pub fn dynamic_laya_available() -> bool {
    sys::dynamic::laya_available()
}

/// Whether the bound native runtime exports the DiffusionGemma system-one entry points.
#[cfg(feature = "dynamic-loader")]
pub fn dynamic_diffusion_available() -> bool {
    sys::dynamic::diffusion_available()
}

/// Why a borrowed-model vocabulary call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum VocabErrorKind {
    #[error("native vocab support is unavailable in this build")]
    Unsupported,
    #[error("the vocab arguments were rejected")]
    InvalidArgument,
    #[error("the native vocab call failed")]
    RuntimeError,
    #[error("the native vocab layer failed unexpectedly")]
    InternalError,
}

/// A failed borrowed-model vocabulary call: the kind and native reason when present.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VocabError {
    pub kind: VocabErrorKind,
    pub message: String,
}

impl std::fmt::Display for VocabError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for VocabError {}

fn vocab_result(status: sys::VocabStatus, message: &str) -> Result<(), VocabError> {
    use sys::VocabStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::Unsupported => VocabErrorKind::Unsupported,
        S::InvalidArgument => VocabErrorKind::InvalidArgument,
        S::RuntimeError => VocabErrorKind::RuntimeError,
        _ => VocabErrorKind::InternalError,
    };
    Err(VocabError { kind, message: message.to_owned() })
}

/// Tokenises `text` with a borrowed native `llama_model*` up to `max_tokens`.
///
/// Returns `Ok(None)` when `text` requires more than `max_tokens` tokens.
///
/// # Safety
///
/// `model` must either be null (which returns `Err(VocabError)` with
/// [`VocabErrorKind::InvalidArgument`]) or point to a valid, immutable
/// `llama_model` that remains alive for the duration of the call.
pub unsafe fn vocab_tokenize_bounded(
    model: *const std::ffi::c_void,
    text: &str,
    add_special: bool,
    max_tokens: usize,
) -> Result<Option<Vec<i32>>, VocabError> {
    // SAFETY: Caller guarantees `model` is either null or a valid `llama_model`.
    let result =
        unsafe { sys::vocab_tokenize_bounded(model.cast::<sys::BorrowedLlamaModel>(), text, add_special, max_tokens) };
    vocab_result(result.status, &result.error)?;
    Ok((!result.exceeded_limit).then_some(result.tokens))
}

/// Detokenises `tokens` to raw UTF-8 bytes with a borrowed native `llama_model*`.
///
/// # Safety
///
/// `model` must either be null (which returns `Err(VocabError)` with
/// [`VocabErrorKind::InvalidArgument`]) or point to a valid, immutable
/// `llama_model` that remains alive for the duration of the call.
pub unsafe fn vocab_detokenize_bytes(model: *const std::ffi::c_void, tokens: &[i32]) -> Result<Vec<u8>, VocabError> {
    // SAFETY: Caller guarantees `model` is either null or a valid `llama_model`.
    let result = unsafe { sys::vocab_detokenize_bytes(model.cast::<sys::BorrowedLlamaModel>(), tokens) };
    vocab_result(result.status, &result.error)?;
    Ok(result.bytes)
}

/// Returns whether `token` is an end-of-generation token in a borrowed native
/// `llama_model*`'s vocabulary.
///
/// # Safety
///
/// `model` must either be null (which returns `Err(VocabError)` with
/// [`VocabErrorKind::InvalidArgument`]) or point to a valid, immutable
/// `llama_model` that remains alive for the duration of the call.
pub unsafe fn vocab_token_is_eog(model: *const std::ffi::c_void, token: i32) -> Result<bool, VocabError> {
    // SAFETY: Caller guarantees `model` is either null or a valid `llama_model`.
    let result = unsafe { sys::vocab_token_is_eog(model.cast::<sys::BorrowedLlamaModel>(), token) };
    vocab_result(result.status, &result.error)?;
    Ok(result.value)
}

/// Number of Laya question types (`choice`, `score`, `noul`).
pub const LAYA_QTYPE_COUNT: usize = 3;
/// Maximum option markers per Laya question sequence (`LAYA_MAX_MARKERS`).
pub const LAYA_MAX_MARKERS: usize = 16;
/// Maximum sequence tokens supported by a Laya model (`kLayaMaxSequenceTokens`).
pub const LAYA_MAX_SEQUENCE_TOKENS: usize = 4096;

pub use skippy_sys::{LayaMemoryInfo as LayaMemory, LayaQuestionType, LayaSequence};

/// Why a Laya decision model call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum LayaErrorKind {
    #[error("native Laya support is unavailable in this build")]
    Unsupported,
    #[error("invalid Laya argument")]
    InvalidArgument,
    #[error("invalid Laya model")]
    ModelError,
    #[error("Laya runtime failure")]
    RuntimeError,
    #[error("native Laya allocation failed")]
    AllocationFailed,
    #[error("native Laya layer failed unexpectedly")]
    Internal,
}

/// A failed Laya operation: the kind and native reason when present.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LayaError {
    pub kind: LayaErrorKind,
    pub message: String,
}

impl std::fmt::Display for LayaError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for LayaError {}

fn laya_result(status: sys::LayaStatus, message: &str) -> Result<(), LayaError> {
    use sys::LayaStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::Unsupported => LayaErrorKind::Unsupported,
        S::InvalidArgument => LayaErrorKind::InvalidArgument,
        S::ModelError => LayaErrorKind::ModelError,
        S::RuntimeError => LayaErrorKind::RuntimeError,
        S::AllocationFailed => LayaErrorKind::AllocationFailed,
        _ => LayaErrorKind::Internal,
    };
    Err(LayaError { kind, message: message.to_owned() })
}

/// Sequence budgets, special tokens, dimensions, and temperatures of an opened Laya model.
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
    pub temperature: [f32; LAYA_QTYPE_COUNT],
}

/// Row-major scorer and action-head logits returned by [`LayaModel::read`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayaReadOutput {
    pub logits: Vec<f32>,
    pub act_logits: Vec<f32>,
}

/// Whether Laya decision reads are supported in this build and bound runtime.
#[must_use]
pub fn laya_supported() -> bool {
    sys::laya_supported()
}

/// An opened Laya decision model (`skippy::llama::LayaModel`).
///
/// Not thread-affine: may move between threads (`Send`), while callers must
/// serialise mutating [`Self::memory`] and [`Self::read`] calls (`!Sync`).
pub struct LayaModel {
    handle: UniquePtr<sys::LayaModel>,
    info: LayaModelInfo,
}

impl std::fmt::Debug for LayaModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("LayaModel").field("info", &self.info).finish_non_exhaustive()
    }
}

impl LayaModel {
    pub fn open(path: impl AsRef<Path>, threads: i32, device: Option<&str>) -> Result<Self, LayaError> {
        let path_str = path.as_ref().to_str().ok_or_else(|| LayaError {
            kind: LayaErrorKind::InvalidArgument,
            message: "Laya model path is not valid UTF-8".to_owned(),
        })?;
        let result = sys::laya_model_open(path_str, threads, device.unwrap_or(""));
        laya_result(result.status, &result.error)?;
        let handle = result.model;
        if handle.is_null() {
            return Err(LayaError {
                kind: LayaErrorKind::Internal,
                message: "laya_model_open returned no model".to_owned(),
            });
        }
        let info = LayaModelInfo {
            max_len: usize::try_from(result.info.max_len).unwrap_or(0),
            head_max_len: usize::try_from(result.info.head_max_len).unwrap_or(0),
            max_markers: usize::try_from(result.info.max_markers).unwrap_or(0),
            action_classes: usize::try_from(result.info.action_classes).unwrap_or(0),
            cls_token_id: result.info.cls_token_id,
            sep_token_id: result.info.sep_token_id,
            mask_token_id: result.info.mask_token_id,
            embedding_size: u32::try_from(result.info.embedding_size).unwrap_or(0),
            layer_count: u32::try_from(result.info.layer_count).unwrap_or(0),
            parameter_count: u64::try_from(result.info.parameter_count).unwrap_or(0),
            temperature: result.info.temperature,
        };
        Ok(Self { handle, info })
    }

    #[must_use]
    pub fn info(&self) -> &LayaModelInfo {
        &self.info
    }

    pub fn memory(&mut self) -> Result<LayaMemory, LayaError> {
        let result = self.handle.pin_mut().memory();
        laya_result(result.status, &result.error)?;
        Ok(result.memory)
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>, LayaError> {
        let result = self.handle().tokenize(text);
        laya_result(result.status, &result.error)?;
        Ok(result.tokens)
    }

    pub fn read(
        &mut self,
        tokens: &[i32],
        marker_positions: &[i32],
        sequences: &[LayaSequence],
    ) -> Result<LayaReadOutput, LayaError> {
        let result = self.handle.pin_mut().read(tokens, marker_positions, sequences);
        laya_result(result.status, &result.error)?;
        Ok(LayaReadOutput { logits: result.logits, act_logits: result.act_logits })
    }

    fn handle(&self) -> &sys::LayaModel {
        self.handle.as_ref().expect("a LayaModel always holds its handle")
    }
}

pub use skippy_sys::SystemOneSlot;

/// Why a DiffusionGemma system-one read failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum SystemOneErrorKind {
    #[error("native system-one reads are unavailable in this build")]
    Unsupported,
    #[error("system-one request rejected")]
    InvalidArgument,
    #[error("the model does not support system-one reads")]
    ModelError,
    #[error("the native system-one read failed")]
    RuntimeError,
    #[error("system-one output buffer is too small")]
    BufferTooSmall,
    #[error("native system-one allocation failed")]
    AllocationFailed,
    #[error("native system-one read failed unexpectedly")]
    Internal,
}

/// A failed DiffusionGemma system-one operation: the kind and native reason when present.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SystemOneError {
    pub kind: SystemOneErrorKind,
    pub message: String,
}

impl std::fmt::Display for SystemOneError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for SystemOneError {}

fn system_one_result(status: sys::SystemOneStatus, message: &str) -> Result<(), SystemOneError> {
    use sys::SystemOneStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::Unsupported => SystemOneErrorKind::Unsupported,
        S::InvalidArgument => SystemOneErrorKind::InvalidArgument,
        S::ModelError => SystemOneErrorKind::ModelError,
        S::RuntimeError => SystemOneErrorKind::RuntimeError,
        S::BufferTooSmall => SystemOneErrorKind::BufferTooSmall,
        S::AllocationFailed => SystemOneErrorKind::AllocationFailed,
        _ => SystemOneErrorKind::Internal,
    };
    Err(SystemOneError { kind, message: message.to_owned() })
}

/// Whether native DiffusionGemma system-one reads are supported in this build and bound runtime.
#[must_use]
pub fn system_one_supported() -> bool {
    sys::system_one_supported()
}

/// Returns `diffusion.canvas_length` for a borrowed native `llama_model*`.
///
/// # Safety
///
/// `model` must either be null (returning [`SystemOneErrorKind::InvalidArgument`]
/// in native builds or [`SystemOneErrorKind::Unsupported`] in core-only /
/// unbound dynamic builds) or point to a valid `llama_model` for the duration of
/// the call.
pub unsafe fn system_one_canvas_length(model: *const std::ffi::c_void) -> Result<usize, SystemOneError> {
    // SAFETY: Caller guarantees `model` is either null or a valid `llama_model`.
    let result = unsafe { sys::system_one_canvas_length(model.cast::<sys::BorrowedLlamaModel>()) };
    system_one_result(result.status, &result.error)?;
    Ok(result.canvas_length)
}

/// Runs a single zero-self-conditioning DiffusionGemma system-one read over a
/// borrowed `llama_model*` and `llama_context*`.
///
/// # Safety
///
/// `model` and `ctx` must either be null or point to valid native objects for
/// the duration of the call.
pub unsafe fn system_one_read(
    model: *mut std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    prompt_tokens: &[i32],
    canvas_tokens: &[i32],
    label_token_ids: &[i32],
    slots: &[SystemOneSlot],
) -> Result<Vec<f32>, SystemOneError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::system_one_read(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            seq_id,
            prompt_tokens,
            canvas_tokens,
            label_token_ids,
            slots,
        )
    };
    system_one_result(result.status, &result.error)?;
    Ok(result.probabilities)
}

/// Whether a borrowed native `llama_model*` supports causal next-token score reads.
///
/// # Safety
///
/// `model` must either be null (returning `false`) or point to a valid
/// `llama_model` for the duration of the call.
pub unsafe fn model_supports_causal_readout(model: *const std::ffi::c_void) -> bool {
    // SAFETY: Caller guarantees `model` is either null or a valid `llama_model`.
    unsafe { sys::model_supports_causal_readout(model.cast::<sys::BorrowedLlamaModel>()) }
}

/// Why a borrowed-context non-chat workload operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum BorrowedWorkloadErrorKind {
    #[error("native borrowed workloads are unavailable in this build")]
    Unsupported,
    #[error("borrowed workload request rejected")]
    InvalidArgument,
    #[error("the model does not support the requested borrowed workload")]
    ModelError,
    #[error("the native borrowed workload failed")]
    RuntimeError,
    #[error("borrowed workload output buffer is too small")]
    BufferTooSmall,
    #[error("native borrowed workload allocation failed")]
    AllocationFailed,
    #[error("native borrowed workload failed unexpectedly")]
    Internal,
}

/// A failed borrowed-context non-chat workload operation: the kind and native reason.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BorrowedWorkloadError {
    pub kind: BorrowedWorkloadErrorKind,
    pub message: String,
}

impl std::fmt::Display for BorrowedWorkloadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

pub use events::{
    RUNTIME_EVENT_CATEGORY_BACKEND, RUNTIME_EVENT_CATEGORY_DEVICE, RUNTIME_EVENT_CATEGORY_DIAGNOSTIC,
    RUNTIME_EVENT_CATEGORY_KV, RUNTIME_EVENT_CATEGORY_MODEL_OPEN, RUNTIME_EVENT_CATEGORY_SESSION,
    RUNTIME_EVENT_CATEGORY_UNLOAD, RUNTIME_EVENT_CATEGORY_WARNING, RUNTIME_EVENT_EMITTER_OPEN_THREAD,
    RUNTIME_EVENT_EMITTER_UNKNOWN, RUNTIME_EVENT_EMITTER_WORKER_THREAD, RUNTIME_EVENT_FAILURE_BACKEND_ERROR,
    RUNTIME_EVENT_FAILURE_CANCELLED, RUNTIME_EVENT_FAILURE_INTERNAL_ERROR, RUNTIME_EVENT_FAILURE_INVALID_ARGUMENT,
    RUNTIME_EVENT_FAILURE_IO_ERROR, RUNTIME_EVENT_FAILURE_MODEL_ERROR, RUNTIME_EVENT_FAILURE_NONE,
    RUNTIME_EVENT_FAILURE_RUNTIME_ERROR, RUNTIME_EVENT_KIND_BACKEND_DEVICE_SELECTED,
    RUNTIME_EVENT_KIND_DEVICE_BACKEND_INITIALIZED, RUNTIME_EVENT_KIND_DEVICE_DEGRADED,
    RUNTIME_EVENT_KIND_DEVICE_FALLBACK_ACTIVATED, RUNTIME_EVENT_KIND_DEVICE_LOST,
    RUNTIME_EVENT_KIND_DEVICE_OUT_OF_MEMORY, RUNTIME_EVENT_KIND_DEVICE_READY, RUNTIME_EVENT_KIND_DEVICE_RECOVERED,
    RUNTIME_EVENT_KIND_DEVICE_RESOURCE_ALLOCATED, RUNTIME_EVENT_KIND_DEVICE_UNAVAILABLE,
    RUNTIME_EVENT_KIND_DIAGNOSTIC_FATAL_FAILURE, RUNTIME_EVENT_KIND_DIAGNOSTIC_INVARIANT_VIOLATION,
    RUNTIME_EVENT_KIND_DIAGNOSTIC_RECOVERABLE_FAILURE, RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_CLEARED,
    RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_RAISED, RUNTIME_EVENT_KIND_KV_CONTEXT_APPROACHING_CAPACITY,
    RUNTIME_EVENT_KIND_KV_CONTEXT_CAPACITY_EXHAUSTED, RUNTIME_EVENT_KIND_KV_INITIALIZED,
    RUNTIME_EVENT_KIND_KV_PRESSURE_CLEARED, RUNTIME_EVENT_KIND_KV_PRESSURE_CROSSED,
    RUNTIME_EVENT_KIND_MODEL_LOAD_AUX_COMPONENT_READY, RUNTIME_EVENT_KIND_MODEL_LOAD_MEMORY_ALLOCATED,
    RUNTIME_EVENT_KIND_MODEL_LOAD_PHASE_CHANGED, RUNTIME_EVENT_KIND_MODEL_LOAD_TENSORS_OFFLOADED,
    RUNTIME_EVENT_KIND_MODEL_LOAD_TOKENIZER_READY, RUNTIME_EVENT_KIND_MODEL_OPEN_FAILED_HANDLED,
    RUNTIME_EVENT_KIND_MODEL_OPEN_FINISHED, RUNTIME_EVENT_KIND_MODEL_OPEN_PROGRESS,
    RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED, RUNTIME_EVENT_KIND_UNLOAD_COMPLETED, RUNTIME_EVENT_KIND_UNLOAD_FAILED,
    RUNTIME_EVENT_KIND_UNLOAD_FORCED, RUNTIME_EVENT_KIND_UNLOAD_SESSION_DRAINING, RUNTIME_EVENT_KIND_UNLOAD_STARTED,
    RUNTIME_EVENT_PROGRESS_UNIT_BYTES, RUNTIME_EVENT_PROGRESS_UNIT_ITEMS, RUNTIME_EVENT_PROGRESS_UNIT_NONE,
    RUNTIME_EVENT_PROGRESS_UNIT_STEPS, RUNTIME_EVENT_PROGRESS_UNIT_TENSORS, RUNTIME_EVENT_V1_ABI_VERSION,
    RuntimeEventCallback, RuntimeEventInput, RuntimeEventV1, clear_runtime_event_callback, emit_runtime_event,
    emit_runtime_event_raw, runtime_events_supported, set_runtime_event_callback,
};
pub use skippy_sys::{StageLayerRange, StageValueBinding};

/// Persistent-state family recorded on a realized stage profile.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageStateKind {
    KvKey = 0,
    KvValue = 1,
    RecurrentConv = 2,
    RecurrentSsm = 3,
    DerivedPersistent = 4,
}

/// Access direction for one realized persistent-state effect.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageStateAccess {
    Write = 0,
    Read = 1,
}

/// Residency scope for one realized persistent-state effect.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageStateResidency {
    PerStage = 0,
    LayerLocal = 1,
}

/// Persistent-state effect emitted for one profile of a realized stage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StageStateEffectRecord {
    pub identity: String,
    pub kind: StageStateKind,
    pub access: StageStateAccess,
    pub residency: StageStateResidency,
    pub layer: i32,
    pub write_ordinal: i64,
}

/// Activation frontier and realized descriptors for one execution profile of a stage.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct StageProfileFrontier {
    pub profile_id: String,
    pub graph_identity: String,
    pub profile_identity: String,
    pub slice_identity: String,
    pub source_snapshot_identity: String,
    pub graph_configuration_id: String,
    pub backend_id: String,
    pub n_tokens: u32,
    pub n_sequences: u32,
    pub n_outputs: u32,
    pub n_recurrent_rollback_sequences: u32,
    pub activation_imports: Vec<StageValueBinding>,
    pub activation_exports: Vec<StageValueBinding>,
    pub request_inputs: Vec<StageValueBinding>,
    pub state_effects: Vec<StageStateEffectRecord>,
}

/// Parses a native numeric `llama_stage_plan_state_kind` discriminant into [`StageStateKind`].
#[must_use]
pub const fn parse_stage_state_kind(value: i32) -> Option<StageStateKind> {
    match value {
        0 => Some(StageStateKind::KvKey),
        1 => Some(StageStateKind::KvValue),
        2 => Some(StageStateKind::RecurrentConv),
        3 => Some(StageStateKind::RecurrentSsm),
        4 => Some(StageStateKind::DerivedPersistent),
        _ => None,
    }
}

/// Exact package tensor binding passed to [`plan_gguf_stages`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct StagePlannerTensor {
    pub tensor_id: String,
    pub native_name: String,
    pub ggml_type: i32,
    pub dimensions: Vec<i64>,
    pub split_no: u32,
    pub data_offset: u64,
    pub stored_length: u64,
}

/// Guarded execution profile requested from [`plan_gguf_stages`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct StagePlannerProfile {
    pub profile_id: String,
    pub n_tokens: u32,
    pub n_sequences: u32,
    pub n_outputs: u32,
    pub n_recurrent_rollback_sequences: u32,
}

/// Metadata-only GGUF stage planner configuration passed to [`plan_gguf_stages`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct StagePlannerConfig {
    pub package_id: String,
    pub shard_paths: Vec<String>,
    pub tensors: Vec<StagePlannerTensor>,
    pub profiles: Vec<StagePlannerProfile>,
    pub graph_configuration_id: String,
    pub backend_id: String,
}

/// Materialized plan for one layer range returned by [`plan_gguf_stages`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct RealizedStagePlan {
    pub package_id: String,
    pub plan_id: String,
    pub layer_start: i32,
    pub layer_end: i32,
    pub layer_count: i32,
    pub resident_tensor_names: Vec<String>,
    pub execution_contract: String,
    pub profiles: Vec<StageProfileFrontier>,
}

/// Why a synchronous GGUF stage planning call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum StagePlannerErrorKind {
    #[error("stage planning requires the native llama backend")]
    Unsupported,
    #[error("stage planning request was rejected")]
    Rejected,
    #[error("native stage planner backend failed")]
    BackendFailed,
    #[error("native stage planner allocation failed")]
    AllocationFailed,
    #[error("native stage planner failed unexpectedly")]
    Internal,
}

/// A failed synchronous GGUF stage planning call: the kind and native reason when present.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StagePlannerError {
    pub kind: StagePlannerErrorKind,
    pub message: String,
}

impl std::fmt::Display for StagePlannerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for BorrowedWorkloadError {}

fn borrowed_workload_result(status: sys::BorrowedWorkloadStatus, message: &str) -> Result<(), BorrowedWorkloadError> {
    use sys::BorrowedWorkloadStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::Unsupported => BorrowedWorkloadErrorKind::Unsupported,
        S::InvalidArgument => BorrowedWorkloadErrorKind::InvalidArgument,
        S::ModelError => BorrowedWorkloadErrorKind::ModelError,
        S::RuntimeError => BorrowedWorkloadErrorKind::RuntimeError,
        S::BufferTooSmall => BorrowedWorkloadErrorKind::BufferTooSmall,
        S::AllocationFailed => BorrowedWorkloadErrorKind::AllocationFailed,
        _ => BorrowedWorkloadErrorKind::Internal,
    };
    Err(BorrowedWorkloadError { kind, message: message.to_owned() })
}

/// Classifies a borrowed native `llama_model*` and `llama_context*` into [`WorkloadInfo`].
///
/// # Safety
///
/// `model` and `ctx` must either be null (returning [`BorrowedWorkloadErrorKind::InvalidArgument`]
/// in native builds or [`BorrowedWorkloadErrorKind::Unsupported`] in core-only builds) or point to
/// valid native objects for the duration of the call.
pub unsafe fn borrowed_model_workload_info(
    model: *const std::ffi::c_void,
    ctx: *const std::ffi::c_void,
) -> Result<WorkloadInfo, BorrowedWorkloadError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::borrowed_model_workload_info(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
        )
    };
    borrowed_workload_result(result.status, &result.error)?;
    Ok(workload_info(result.info))
}

/// Decodes `tokens` on a borrowed native `llama_model*` and `llama_context*` for sequence
/// `seq_id`, L2-normalises the embedding, and returns `dimensions` floats.
///
/// # Safety
///
/// `model` and `ctx` must either be null or point to valid native objects for the duration of
/// the call.
pub unsafe fn borrowed_session_embed(
    model: *const std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    tokens: &[i32],
    dimensions: usize,
) -> Result<Vec<f32>, BorrowedWorkloadError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::borrowed_session_embed(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            seq_id,
            tokens,
            dimensions,
        )
    };
    borrowed_workload_result(result.status, &result.error)?;
    Ok(result.values)
}

/// Reports `(max_inputs, max_tokens)` accepted by one call to [`borrowed_session_embed_batch`].
///
/// # Safety
///
/// `model` and `ctx` must either be null or point to valid native objects for the duration of
/// the call.
pub unsafe fn borrowed_session_embed_batch_capacity(
    model: *const std::ffi::c_void,
    ctx: *const std::ffi::c_void,
    lane_count: u32,
) -> Result<(usize, usize), BorrowedWorkloadError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::borrowed_session_embed_batch_capacity(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            lane_count,
        )
    };
    borrowed_workload_result(result.status, &result.error)?;
    Ok((result.max_inputs, result.max_tokens))
}

/// Decodes a pack of tokenized inputs in one native pass on a borrowed `llama_model*` and
/// `llama_context*`, returning one normalised embedding vector per input.
///
/// # Safety
///
/// `model` and `ctx` must either be null or point to valid native objects for the duration of
/// the call.
pub unsafe fn borrowed_session_embed_batch(
    model: *const std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    lane_count: u32,
    inputs: &[&[i32]],
    dimensions: usize,
) -> Result<Vec<Vec<f32>>, BorrowedWorkloadError> {
    let total_tokens: usize = inputs.iter().map(|tokens| tokens.len()).sum();
    let mut flat = Vec::with_capacity(total_tokens);
    let mut counts = Vec::with_capacity(inputs.len());
    for tokens in inputs {
        flat.extend_from_slice(tokens);
        counts.push(tokens.len());
    }
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::borrowed_session_embed_batch(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            seq_id,
            lane_count,
            &flat,
            &counts,
            dimensions,
        )
    };
    borrowed_workload_result(result.status, &result.error)?;
    if result.dimensions == 0 {
        return Err(BorrowedWorkloadError {
            kind: BorrowedWorkloadErrorKind::ModelError,
            message: "native packed embedding returned zero dimensions".to_owned(),
        });
    }
    let rows: Vec<Vec<f32>> = result.values.chunks_exact(result.dimensions).map(|row| row.to_vec()).collect();
    if rows.len() != inputs.len() || result.values.len() != inputs.len() * result.dimensions {
        return Err(BorrowedWorkloadError {
            kind: BorrowedWorkloadErrorKind::RuntimeError,
            message: format!(
                "native packed embedding returned {} values across {} rows for {} inputs",
                result.values.len(),
                rows.len(),
                inputs.len()
            ),
        });
    }
    Ok(rows)
}

/// Scores a `query`/`document` pair on a borrowed native reranker `llama_model*` and
/// `llama_context*` for sequence `seq_id`.
///
/// # Safety
///
/// `model` and `ctx` must either be null or point to valid native objects for the duration of
/// the call.
pub unsafe fn borrowed_session_rerank(
    model: *const std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    query: &str,
    document: &str,
) -> Result<Rerank, BorrowedWorkloadError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::borrowed_session_rerank(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            seq_id,
            query,
            document,
        )
    };
    borrowed_workload_result(result.status, &result.error)?;
    Ok(Rerank { score: result.score, token_count: result.token_count })
}

/// Encodes `tokens` on a borrowed native encoder-decoder `llama_model*` and `llama_context*`
/// and returns the decoder's start token id.
///
/// # Safety
///
/// `model` and `ctx` must either be null or point to valid native objects for the duration of
/// the call.
pub unsafe fn borrowed_session_encode_prompt(
    model: *const std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    tokens: &[i32],
) -> Result<i32, BorrowedWorkloadError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::borrowed_session_encode_prompt(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            tokens,
        )
    };
    borrowed_workload_result(result.status, &result.error)?;
    Ok(result.decoder_start)
}

impl std::error::Error for StagePlannerError {}

fn stage_planner_result(ok: bool, status: i32, message: &str) -> Result<(), StagePlannerError> {
    if ok && status == 0 {
        return Ok(());
    }
    let kind = match status {
        1 => StagePlannerErrorKind::Unsupported,
        2 => StagePlannerErrorKind::Rejected,
        3 => StagePlannerErrorKind::BackendFailed,
        4 => StagePlannerErrorKind::AllocationFailed,
        _ => StagePlannerErrorKind::Internal,
    };
    Err(StagePlannerError { kind, message: message.to_owned() })
}

/// Creates a metadata-only native `StagePlanner`, realizes `ranges`, optionally
/// validates the resulting chain, and returns each stage's resident tensor
/// names, execution contract, and per-profile activation frontier.
pub fn plan_gguf_stages(
    config: &StagePlannerConfig,
    ranges: &[StageLayerRange],
    validate_chain: bool,
) -> Result<Vec<RealizedStagePlan>, StagePlannerError> {
    let sys_config = sys::StagePlannerConfigInput {
        package_id: config.package_id.clone(),
        shard_paths: config.shard_paths.clone(),
        tensors: config
            .tensors
            .iter()
            .map(|tensor| sys::StagePlannerTensorInput {
                tensor_id: tensor.tensor_id.clone(),
                native_name: tensor.native_name.clone(),
                ggml_type: tensor.ggml_type,
                dimensions: tensor.dimensions.clone(),
                split_no: tensor.split_no,
                data_offset: tensor.data_offset,
                stored_length: tensor.stored_length,
            })
            .collect(),
        profiles: config
            .profiles
            .iter()
            .map(|profile| sys::StagePlannerProfileInput {
                profile_id: profile.profile_id.clone(),
                n_tokens: profile.n_tokens,
                n_sequences: profile.n_sequences,
                n_outputs: profile.n_outputs,
                n_recurrent_rollback_sequences: profile.n_recurrent_rollback_sequences,
            })
            .collect(),
        graph_configuration_id: config.graph_configuration_id.clone(),
        backend_id: config.backend_id.clone(),
    };
    let result = sys::plan_gguf_stages(&sys_config, ranges, validate_chain);
    stage_planner_result(result.ok, result.status, &result.error_message)?;
    result
        .plans
        .into_iter()
        .map(|plan| {
            let profiles = plan
                .profiles
                .into_iter()
                .map(|profile| {
                    let state_effects = profile
                        .state_effects
                        .into_iter()
                        .map(|effect| {
                            let kind = match effect.kind {
                                sys::StageStateKind::KvKey => StageStateKind::KvKey,
                                sys::StageStateKind::KvValue => StageStateKind::KvValue,
                                sys::StageStateKind::RecurrentConv => StageStateKind::RecurrentConv,
                                sys::StageStateKind::RecurrentSsm => StageStateKind::RecurrentSsm,
                                sys::StageStateKind::DerivedPersistent => StageStateKind::DerivedPersistent,
                                other => {
                                    return Err(StagePlannerError {
                                        kind: StagePlannerErrorKind::Rejected,
                                        message: format!("unknown stage state kind {}", other.repr),
                                    });
                                }
                            };
                            let access = match effect.access {
                                sys::StageStateAccess::Write => StageStateAccess::Write,
                                sys::StageStateAccess::Read => StageStateAccess::Read,
                                other => {
                                    return Err(StagePlannerError {
                                        kind: StagePlannerErrorKind::Rejected,
                                        message: format!("unknown stage state access {}", other.repr),
                                    });
                                }
                            };
                            let residency = match effect.residency {
                                sys::StageStateResidency::PerStage => StageStateResidency::PerStage,
                                sys::StageStateResidency::LayerLocal => StageStateResidency::LayerLocal,
                                other => {
                                    return Err(StagePlannerError {
                                        kind: StagePlannerErrorKind::Rejected,
                                        message: format!("unknown stage state residency {}", other.repr),
                                    });
                                }
                            };
                            Ok(StageStateEffectRecord {
                                identity: effect.identity,
                                kind,
                                access,
                                residency,
                                layer: effect.layer,
                                write_ordinal: effect.write_ordinal,
                            })
                        })
                        .collect::<Result<Vec<_>, StagePlannerError>>()?;
                    Ok(StageProfileFrontier {
                        profile_id: profile.profile_id,
                        graph_identity: profile.graph_identity,
                        profile_identity: profile.profile_identity,
                        slice_identity: profile.slice_identity,
                        source_snapshot_identity: profile.source_snapshot_identity,
                        graph_configuration_id: profile.graph_configuration_id,
                        backend_id: profile.backend_id,
                        n_tokens: profile.n_tokens,
                        n_sequences: profile.n_sequences,
                        n_outputs: profile.n_outputs,
                        n_recurrent_rollback_sequences: profile.n_recurrent_rollback_sequences,
                        activation_imports: profile.activation_imports,
                        activation_exports: profile.activation_exports,
                        request_inputs: profile.request_inputs,
                        state_effects,
                    })
                })
                .collect::<Result<Vec<_>, StagePlannerError>>()?;
            Ok(RealizedStagePlan {
                package_id: plan.package_id,
                plan_id: plan.plan_id,
                layer_start: plan.layer_start,
                layer_end: plan.layer_end,
                layer_count: plan.layer_count,
                resident_tensor_names: plan.resident_tensor_names,
                execution_contract: plan.execution_contract,
                profiles,
            })
        })
        .collect()
}

// --- Tracing ---

/// Bit 63 is set on every native span ID so IDs never collide with caller tags.
pub const NATIVE_SPAN_ID_BIT: u64 = 1 << 63;
pub const NATIVE_SPAN_ABI_VERSION: u32 = 1;
pub const GPU_COMMAND_TIMING_ABI_VERSION: u32 = 1;

pub use skippy_sys::{GpuCommandTimingRecord, GpuOpClass, NativeSpanRecord};

/// Process-unique, nonzero native span identifier (`NATIVE_SPAN_ID_BIT` set).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpanId(u64);

impl SpanId {
    /// Parses a raw native span ID, rejecting `0`, values with bit 63 clear, and
    /// `NATIVE_SPAN_ID_BIT` with a zero sequence.
    #[must_use]
    pub const fn parse(raw: u64) -> Option<Self> {
        if (raw & NATIVE_SPAN_ID_BIT) == 0 || raw == NATIVE_SPAN_ID_BIT {
            return None;
        }
        Some(Self(raw))
    }

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Caller-supplied trace correlation tag with bit 63 (`NATIVE_SPAN_ID_BIT`) clear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TraceTag(u64);

impl TraceTag {
    #[must_use]
    pub const fn none() -> Self {
        Self(0)
    }

    /// Validates that `raw` leaves bit 63 (`NATIVE_SPAN_ID_BIT`) clear.
    pub fn new(raw: u64) -> Result<Self, TracingError> {
        if (raw & NATIVE_SPAN_ID_BIT) != 0 {
            return Err(TracingError {
                kind: TracingErrorKind::InvalidTag,
                message: "trace tag cannot set bit 63 (reserved for native span IDs)".to_owned(),
            });
        }
        Ok(Self(raw))
    }

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

/// Why a trace collector or backend tracing operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum TracingErrorKind {
    #[error("invalid trace tag: bit 63 is reserved for native span IDs")]
    InvalidTag,
    #[error("native backend tracing is unavailable in this build")]
    Unsupported,
    #[error("trace collector allocation failed")]
    OutOfMemory,
    #[error("trace collector failed unexpectedly")]
    Internal,
}

/// A failed tracing operation: the kind and native reason when present.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TracingError {
    pub kind: TracingErrorKind,
    pub message: String,
}

impl std::fmt::Display for TracingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for TracingError {}

fn tracing_result(status: sys::TracingStatus, message: &str) -> Result<(), TracingError> {
    use sys::TracingStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::InvalidTag => TracingErrorKind::InvalidTag,
        S::Unsupported => TracingErrorKind::Unsupported,
        S::OutOfMemory => TracingErrorKind::OutOfMemory,
        _ => TracingErrorKind::Internal,
    };
    Err(TracingError { kind, message: message.to_owned() })
}

/// Native spans drained from a [`TraceCollector`] along with the cumulative drop count.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrainedSpans {
    pub spans: Vec<NativeSpanRecord>,
    pub dropped: u64,
}

/// GPU command timing records drained from a [`TraceCollector`] along with the cumulative drop count.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrainedGpuTimings {
    pub timings: Vec<GpuCommandTimingRecord>,
    pub dropped: u64,
}

/// Thread-safe lock-free trace collector (`skippy::TraceCollector` /
/// `skippy::llama::BackendTracingHost`).
///
/// Threading: *thread-safe; lock-free record capture* (`Send + Sync`).
pub struct TraceCollector {
    handle: UniquePtr<sys::TraceCollectorHandle>,
}

impl std::fmt::Debug for TraceCollector {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TraceCollector")
            .field("backend_tracing_enabled", &self.backend_tracing_enabled())
            .field("dropped_spans", &self.dropped_spans())
            .field("dropped_gpu_timings", &self.dropped_gpu_timings())
            .finish()
    }
}

impl TraceCollector {
    pub fn new() -> Result<Self, TracingError> {
        let result = sys::create_trace_collector();
        tracing_result(result.status, &result.error)?;
        let handle = result.collector;
        if handle.is_null() {
            return Err(TracingError {
                kind: TracingErrorKind::OutOfMemory,
                message: "create_trace_collector returned null".to_owned(),
            });
        }
        Ok(Self { handle })
    }

    pub fn enable_backend_tracing(&mut self) -> Result<(), TracingError> {
        let result = self.handle_mut().enable_backend_tracing();
        tracing_result(result.status, &result.error)
    }

    pub fn disable_backend_tracing(&mut self) -> Result<(), TracingError> {
        let result = self.handle_mut().disable_backend_tracing();
        tracing_result(result.status, &result.error)
    }

    #[must_use]
    pub fn backend_tracing_enabled(&self) -> bool {
        self.handle().backend_tracing_enabled()
    }

    pub fn set_trace_tag(&self, tag: TraceTag) -> Result<(), TracingError> {
        let result = self.handle().set_trace_tag(tag.raw());
        tracing_result(result.status, &result.error)
    }

    pub fn clear_trace_tag(&self) -> Result<(), TracingError> {
        self.set_trace_tag(TraceTag::none())
    }

    #[must_use]
    pub fn next_span_id(&self) -> SpanId {
        SpanId(self.handle().next_span_id())
    }

    pub fn record_span(&self, span: &NativeSpanRecord) -> Result<bool, TracingError> {
        let result = self.handle().record_span(span);
        tracing_result(result.status, &result.error)?;
        Ok(result.recorded)
    }

    pub fn record_gpu_timing(&self, timing: &GpuCommandTimingRecord) -> Result<bool, TracingError> {
        let result = self.handle().record_gpu_timing(timing);
        tracing_result(result.status, &result.error)?;
        Ok(result.recorded)
    }

    pub fn drain_spans(&self, max_records: usize) -> Result<DrainedSpans, TracingError> {
        let result = self.handle().drain_spans(max_records);
        tracing_result(result.status, &result.error)?;
        Ok(DrainedSpans { spans: result.spans, dropped: result.dropped })
    }

    pub fn drain_gpu_timings(&self, max_records: usize) -> Result<DrainedGpuTimings, TracingError> {
        let result = self.handle().drain_gpu_timings(max_records);
        tracing_result(result.status, &result.error)?;
        Ok(DrainedGpuTimings { timings: result.timings, dropped: result.dropped })
    }

    #[must_use]
    pub fn dropped_spans(&self) -> u64 {
        self.handle().dropped_spans()
    }

    #[must_use]
    pub fn dropped_gpu_timings(&self) -> u64 {
        self.handle().dropped_gpu_timings()
    }

    fn handle(&self) -> &sys::TraceCollectorHandle {
        self.handle.as_ref().expect("a TraceCollector always holds its handle")
    }

    fn handle_mut(&mut self) -> std::pin::Pin<&mut sys::TraceCollectorHandle> {
        self.handle.pin_mut()
    }
}

// --- Context Logprobs & SessionState ---

/// Computes `log P(sampled_token)` and up to `top_logprobs`
/// (`0..=MAX_TOP_LOGPROBS`) alternatives from row `logits_index` of a borrowed
/// native `llama_context*` using `model`'s vocabulary size.
///
/// # Safety
///
/// `model` must either be null (returning `Err(LogprobError::EmptyLogits)` in
/// native builds or `Err(LogprobError::Unsupported)` in core-only builds) or
/// point to a valid `llama_model`, and `ctx` must either be null or point to a
/// valid `llama_context` for the duration of the call.
pub unsafe fn compute_context_token_logprobs(
    model: *const std::ffi::c_void,
    ctx: *mut std::ffi::c_void,
    logits_index: i32,
    sampled_token: Token,
    top_logprobs: u32,
) -> Result<TokenLogprobs, LogprobError> {
    // SAFETY: Caller guarantees `model` and `ctx` are either null or valid native objects.
    let result = unsafe {
        sys::compute_context_token_logprobs(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            logits_index,
            sampled_token.0,
            top_logprobs,
        )
    };
    logprob_result(result.status)?;
    Ok(token_logprobs_from_sys(result))
}

/// Why a [`SessionState`] operation was rejected or failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum SessionStateError {
    #[error("session position must be non-negative")]
    NegativePosition,
    #[error("session position exceeds i32::MAX")]
    PositionOverflow,
    #[error("trim target position exceeds current session position")]
    PositionExceedsHistory,
    #[error("restored token history length does not match session position")]
    HistoryLengthMismatch,
    #[error("session requires reset before recording additional decoded tokens")]
    ResetRequired,
    #[error("requested top_logprobs exceeds maximum ({MAX_TOP_LOGPROBS})")]
    TopCountTooLarge,
    #[error("session state allocation failed")]
    OutOfMemory,
    #[error("session state operation failed unexpectedly")]
    Internal,
}

/// Counts of speculative verify windows held in place vs restored via host checkpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct VerifyRollbackCounts {
    pub in_place: u64,
    pub checkpointed: u64,
}

fn session_state_result(status: sys::SessionStateStatus) -> Result<(), SessionStateError> {
    use sys::SessionStateStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::NegativePosition => SessionStateError::NegativePosition,
        S::PositionOverflow => SessionStateError::PositionOverflow,
        S::PositionExceedsHistory => SessionStateError::PositionExceedsHistory,
        S::HistoryLengthMismatch => SessionStateError::HistoryLengthMismatch,
        S::ResetRequired => SessionStateError::ResetRequired,
        S::TopCountTooLarge => SessionStateError::TopCountTooLarge,
        S::OutOfMemory => SessionStateError::OutOfMemory,
        _ => SessionStateError::Internal,
    })
}

/// Pure C++23 session state machine (`skippy::SessionState`), available in
/// `SKIPPY_SYS_CORE_ONLY` builds as well.
///
/// Not thread-affine: may move between threads (`Send`), while callers must
/// serialise calls (`!Sync`).
pub struct SessionState {
    handle: UniquePtr<sys::SessionStateHandle>,
}

impl std::fmt::Debug for SessionState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionState")
            .field("position", &self.position())
            .field("reset_required", &self.reset_required())
            .finish_non_exhaustive()
    }
}

impl SessionState {
    pub fn new() -> Result<Self, SessionStateError> {
        let result = sys::new_session_state();
        session_state_result(result.status)?;
        let handle = result.state;
        if handle.is_null() {
            return Err(SessionStateError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    pub fn from_borrowed_prefix(prefix_tokens: i32) -> Result<Self, SessionStateError> {
        let result = sys::session_state_from_borrowed_prefix(prefix_tokens);
        session_state_result(result.status)?;
        let handle = result.state;
        if handle.is_null() {
            return Err(SessionStateError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    #[must_use]
    pub fn position(&self) -> i32 {
        self.handle().position()
    }

    #[must_use]
    pub fn has_borrowed_prefix(&self) -> bool {
        self.handle().has_borrowed_prefix()
    }

    #[must_use]
    pub fn borrowed_prefix_tokens(&self) -> Option<i32> {
        self.has_borrowed_prefix().then(|| self.handle().borrowed_prefix_tokens())
    }

    #[must_use]
    pub fn reset_required(&self) -> bool {
        self.handle().reset_required()
    }

    #[must_use]
    pub fn verify_rollbacks(&self) -> VerifyRollbackCounts {
        let counts = self.handle().verify_rollbacks();
        VerifyRollbackCounts { in_place: counts.in_place, checkpointed: counts.checkpointed }
    }

    pub fn token_history(&self) -> Result<Vec<i32>, SessionStateError> {
        let result = self.handle().token_history();
        session_state_result(result.status)?;
        Ok(result.tokens)
    }

    pub fn signal_history(&self) -> Result<Vec<TokenSignal>, SessionStateError> {
        let result = self.handle().signal_history();
        session_state_result(result.status)?;
        Ok(result.signals.into_iter().map(token_signal_from_sys).collect())
    }

    #[must_use]
    pub fn pending_logprobs_count(&self) -> usize {
        self.handle().pending_logprobs_count()
    }

    pub fn record_decoded_tokens(&mut self, tokens: &[i32]) -> Result<(), SessionStateError> {
        let result = self.handle.pin_mut().record_decoded_tokens(tokens);
        session_state_result(result.status)
    }

    pub fn record_token_signal(&mut self, signal: TokenSignal) -> Result<(), SessionStateError> {
        let result = self.handle.pin_mut().record_token_signal(token_signal_to_sys(&signal));
        session_state_result(result.status)
    }

    pub fn clear_signals(&mut self) {
        self.handle.pin_mut().clear_signals();
    }

    pub fn record_token_logprobs(&mut self, entry: &TokenLogprobs) -> Result<(), SessionStateError> {
        let top: Vec<sys::TokenLogprobEntry> = entry
            .top
            .iter()
            .map(|item| sys::TokenLogprobEntry { token: item.token.0, logprob: item.logprob })
            .collect();
        let result = self.handle.pin_mut().record_token_logprobs(entry.token.0, entry.logprob, &top);
        session_state_result(result.status)
    }

    pub fn take_token_logprobs(&mut self, max_count: usize) -> Result<Vec<TokenLogprobs>, SessionStateError> {
        let result = self.handle.pin_mut().take_token_logprobs(max_count);
        session_state_result(result.status)?;
        Ok(result
            .entries
            .into_iter()
            .map(|record| TokenLogprobs {
                token: Token(record.token),
                logprob: record.logprob,
                top: record
                    .top
                    .into_iter()
                    .map(|item| TokenLogprob { token: Token(item.token), logprob: item.logprob })
                    .collect(),
            })
            .collect())
    }

    pub fn record_verify_in_place(&mut self) {
        self.handle.pin_mut().record_verify_in_place();
    }

    pub fn record_verify_checkpointed(&mut self) {
        self.handle.pin_mut().record_verify_checkpointed();
    }

    pub fn mark_reset_required(&mut self) {
        self.handle.pin_mut().mark_reset_required();
    }

    pub fn trim(&mut self, target: i32) -> Result<(), SessionStateError> {
        let result = self.handle.pin_mut().trim(target);
        session_state_result(result.status)
    }

    pub fn set_position(&mut self, target: i32) -> Result<(), SessionStateError> {
        let result = self.handle.pin_mut().set_position(target);
        session_state_result(result.status)
    }

    pub fn restore_prefix(&mut self, prefix_tokens: &[i32]) -> Result<(), SessionStateError> {
        let result = self.handle.pin_mut().restore_prefix(prefix_tokens);
        session_state_result(result.status)
    }

    pub fn restore_token_history(&mut self, tokens: &[i32]) -> Result<(), SessionStateError> {
        let result = self.handle.pin_mut().restore_token_history(tokens);
        session_state_result(result.status)
    }

    pub fn reset(&mut self) {
        self.handle.pin_mut().reset();
    }

    pub fn clear_for_non_chat_workload(&mut self) {
        self.handle.pin_mut().clear_for_non_chat_workload();
    }

    fn handle(&self) -> &sys::SessionStateHandle {
        self.handle.as_ref().expect("a SessionState always holds its handle")
    }

    pub(crate) fn handle_mut(&mut self) -> std::pin::Pin<&mut sys::SessionStateHandle> {
        self.handle.pin_mut()
    }

    pub(crate) fn as_sys_mut_ptr(&mut self) -> *mut sys::SessionStateHandle {
        // SAFETY: Used only for synchronous FFI execution calls borrowing `&mut SessionState`.
        unsafe { self.handle_mut().get_unchecked_mut() as *mut sys::SessionStateHandle }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_vectors_round_trip_without_reallocating() {
        let mut tokens = Vec::with_capacity(16);
        tokens.extend([Token(1), Token(2)]);
        let before = tokens.as_ptr();

        let native = tokens_into_native(tokens);
        assert_eq!(native, [1, 2]);
        let tokens = tokens_from_native(native);

        assert_eq!(tokens, [Token(1), Token(2)]);
        assert_eq!(tokens.capacity(), 16);
        assert_eq!(tokens.as_ptr(), before);
    }

    #[test]
    fn status_mapping_is_total() {
        assert_eq!(runtime_result(sys::RuntimeStatus::Ok), Ok(()));
        assert_eq!(runtime_result(sys::RuntimeStatus::InternalError), Err(RuntimeError::Internal));
        assert_eq!(runtime_result(sys::RuntimeStatus { repr: 200 }), Err(RuntimeError::Internal));
        assert_eq!(workload_result(sys::WorkloadStatus::Ok, ""), Ok(()));
        assert_eq!(
            workload_result(sys::WorkloadStatus::DecodeFailed, ""),
            Err(WorkloadError::DecodeFailed { message: String::new() })
        );
        // A native failure with text carries it into the variant.
        assert_eq!(
            workload_result(sys::WorkloadStatus::DecodeFailed, "metal: command buffer failed"),
            Err(WorkloadError::DecodeFailed { message: "metal: command buffer failed".to_owned() })
        );
        assert_eq!(workload_result(sys::WorkloadStatus { repr: 200 }, ""), Err(WorkloadError::Internal));
    }

    #[test]
    fn unknown_pooling_is_preserved() {
        assert_eq!(native_pooling(sys::NativePooling { repr: 9 }), NativePooling::Other(9));
        assert_eq!(native_pooling(sys::NativePooling::Rank), NativePooling::Rank);
    }

    #[test]
    fn asr_status_mapping_is_total_and_carries_the_reason() {
        assert_eq!(asr_result(sys::AsrStatus::Ok, ""), Ok(()));
        for status in [
            sys::AsrStatus::Unsupported,
            sys::AsrStatus::InvalidArgument,
            sys::AsrStatus::ModelError,
            sys::AsrStatus::Cancelled,
            sys::AsrStatus::RuntimeError,
            sys::AsrStatus { repr: 200 },
        ] {
            let error = asr_result(status, "whisper: no decoder").unwrap_err();
            assert_eq!(error.message, "whisper: no decoder");
            let expected = match status {
                sys::AsrStatus::Unsupported => AsrErrorKind::Unsupported,
                sys::AsrStatus::InvalidArgument => AsrErrorKind::InvalidArgument,
                sys::AsrStatus::ModelError => AsrErrorKind::ModelError,
                sys::AsrStatus::Cancelled => AsrErrorKind::Cancelled,
                _ => AsrErrorKind::RuntimeError,
            };
            assert_eq!(error.kind, expected);
            assert_eq!(error.to_string(), "whisper: no decoder");
        }
        // Out of memory arrives as a bare code; the kind supplies the text.
        let bare = AsrError { kind: AsrErrorKind::RuntimeError, message: String::new() };
        assert_eq!(bare.to_string(), "the decoder failed");
    }

    #[test]
    fn empty_plans_are_out_of_memory() {
        assert_eq!(plan_or_oom(Vec::new()), Err(StagePlanError::OutOfMemory));
    }

    /// Runs `embed_batch` on a session whose bridge is never meant to be
    /// reached: the handle is null, so anything that crosses into native code
    /// panics at the deref. What Rust refuses first needs no model to prove.
    fn embed_batch_of(workload: WorkloadInfo, groups: &[&[Token]]) -> Result<Vec<Vec<f32>>, WorkloadError> {
        let runtime = Runtime { bridge: Mutex::new(UniquePtr::null()) };
        let mut session = Session { runtime: &runtime, _model: PhantomData, handle: UniquePtr::null(), workload };
        let result = session.embed_batch(groups);
        // Nothing native exists behind this session, so its Drop has nothing
        // to release - and could not hand a null handle to a null bridge.
        std::mem::forget(session);
        result
    }

    fn embedding_of_width(output_dimensions: usize) -> WorkloadInfo {
        WorkloadInfo {
            kind: WorkloadKind::Embedding,
            pooling: NativePooling::None,
            embedding_pooling: Some(Pooling::Mean),
            output_dimensions,
            classifier_outputs: 0,
            has_encoder: true,
            has_decoder: false,
        }
    }

    #[test]
    fn a_batch_too_large_to_size_is_a_typed_error() {
        let groups = [&[Token(1)][..], &[Token(2)][..]];
        let error = embed_batch_of(embedding_of_width(usize::MAX), &groups).unwrap_err();
        assert_eq!(error, WorkloadError::TooManySequences);

        // The token total is checked too, though no real slices could reach it.
        assert_eq!(
            batch_extent(&embedding_of_width(1), [usize::MAX, 1].into_iter()),
            Err(WorkloadError::TooManyTokens)
        );
    }

    #[test]
    fn a_batch_extent_is_its_token_total_and_one_embedding_per_group() {
        assert_eq!(batch_extent(&embedding_of_width(4), [2, 3].into_iter()), Ok(BatchExtent { tokens: 5, values: 8 }));
    }

    #[test]
    fn a_batch_on_a_session_that_cannot_embed_is_refused_before_the_bridge() {
        let zero_width = embedding_of_width(0);
        let error = embed_batch_of(zero_width, &[&[Token(1)]]).unwrap_err();
        assert_eq!(error, WorkloadError::NoEmbeddingDimensions);

        let reranker = WorkloadInfo { kind: WorkloadKind::Rerank, classifier_outputs: 1, ..zero_width };
        let error = embed_batch_of(reranker, &[&[Token(1)]]).unwrap_err();
        assert_eq!(error, WorkloadError::UnsupportedWorkload);
    }

    #[test]
    fn compute_token_logprobs_valid_and_top_k_ordering() {
        let logits = [1.0f32, 3.0, 3.0, 2.0, f32::NEG_INFINITY];
        let res = compute_token_logprobs(&logits, Token(3), 4).unwrap();
        assert_eq!(res.token, Token(3));

        // Double reference: max = 3.0, sum_exp = exp(-2) + 1 + 1 + exp(-1) + 0
        let max = 3.0f64;
        let lse = max + logits.iter().map(|&x| (f64::from(x) - max).exp()).sum::<f64>().ln();
        let expected_sampled = (2.0f64 - lse) as f32;
        assert!((res.logprob - expected_sampled).abs() < 1e-5);

        assert_eq!(res.top.len(), 4);
        // Ties (tokens 1 and 2 at 3.0) preserve smaller token id first.
        assert_eq!(res.top[0].token, Token(1));
        assert_eq!(res.top[1].token, Token(2));
        assert_eq!(res.top[2].token, Token(3));
        assert_eq!(res.top[3].token, Token(0));
        assert!(res.top[0].logprob >= res.top[2].logprob);
        assert!(res.top[2].logprob >= res.top[3].logprob);

        let zero_top = compute_token_logprobs(&logits, Token(4), 0).unwrap();
        assert_eq!(zero_top.logprob, f32::NEG_INFINITY);
        assert!(zero_top.top.is_empty());
    }

    #[test]
    fn compute_token_logprobs_rejections() {
        assert_eq!(compute_token_logprobs(&[], Token(0), 0), Err(LogprobError::EmptyLogits));

        let logits = [0.0f32, 1.0, 2.0];
        assert_eq!(compute_token_logprobs(&logits, Token(-1), 0), Err(LogprobError::TokenOutOfRange));
        assert_eq!(compute_token_logprobs(&logits, Token(3), 0), Err(LogprobError::TokenOutOfRange));
        assert_eq!(
            compute_token_logprobs(&logits, Token(0), MAX_TOP_LOGPROBS + 1),
            Err(LogprobError::TopCountTooLarge)
        );
        assert_eq!(compute_token_logprobs(&[0.0f32, f32::NAN], Token(0), 0), Err(LogprobError::NonFiniteLogits));
        assert_eq!(compute_token_logprobs(&[0.0f32, f32::INFINITY], Token(0), 0), Err(LogprobError::NonFiniteLogits));
        assert_eq!(
            compute_token_logprobs(&[f32::NEG_INFINITY, f32::NEG_INFINITY], Token(0), 0),
            Err(LogprobError::NonFiniteLogits)
        );
    }

    #[test]
    fn signal_status_mapping_is_total() {
        assert_eq!(signal_result(sys::SignalStatus::Ok), Ok(()));
        assert_eq!(signal_result(sys::SignalStatus::Unsupported), Err(SignalError::Unsupported));
        assert_eq!(signal_result(sys::SignalStatus::EmptyLogits), Err(SignalError::EmptyLogits));
        assert_eq!(signal_result(sys::SignalStatus::NonFiniteLogits), Err(SignalError::NonFiniteLogits));
        assert_eq!(signal_result(sys::SignalStatus::ZeroWindowSize), Err(SignalError::ZeroWindowSize));
        assert_eq!(signal_result(sys::SignalStatus::EmptyHistory), Err(SignalError::EmptyHistory));
        assert_eq!(signal_result(sys::SignalStatus::AllocationFailed), Err(SignalError::AllocationFailed));
        assert_eq!(signal_result(sys::SignalStatus { repr: 200 }), Err(SignalError::Internal));
    }

    #[test]
    fn logprob_and_session_state_status_mappings_are_total() {
        assert_eq!(logprob_result(sys::LogprobStatus::Ok), Ok(()));
        assert_eq!(logprob_result(sys::LogprobStatus::Unsupported), Err(LogprobError::Unsupported));
        assert_eq!(logprob_result(sys::LogprobStatus::EmptyLogits), Err(LogprobError::EmptyLogits));
        assert_eq!(logprob_result(sys::LogprobStatus::TokenOutOfRange), Err(LogprobError::TokenOutOfRange));
        assert_eq!(logprob_result(sys::LogprobStatus::TopCountTooLarge), Err(LogprobError::TopCountTooLarge));
        assert_eq!(logprob_result(sys::LogprobStatus::NonFiniteLogits), Err(LogprobError::NonFiniteLogits));
        assert_eq!(logprob_result(sys::LogprobStatus::AllocationFailed), Err(LogprobError::AllocationFailed));
        assert_eq!(logprob_result(sys::LogprobStatus { repr: 200 }), Err(LogprobError::Internal));

        assert_eq!(session_state_result(sys::SessionStateStatus::Ok), Ok(()));
        assert_eq!(
            session_state_result(sys::SessionStateStatus::NegativePosition),
            Err(SessionStateError::NegativePosition)
        );
        assert_eq!(
            session_state_result(sys::SessionStateStatus::PositionOverflow),
            Err(SessionStateError::PositionOverflow)
        );
        assert_eq!(
            session_state_result(sys::SessionStateStatus::PositionExceedsHistory),
            Err(SessionStateError::PositionExceedsHistory)
        );
        assert_eq!(
            session_state_result(sys::SessionStateStatus::HistoryLengthMismatch),
            Err(SessionStateError::HistoryLengthMismatch)
        );
        assert_eq!(session_state_result(sys::SessionStateStatus::ResetRequired), Err(SessionStateError::ResetRequired));
        assert_eq!(
            session_state_result(sys::SessionStateStatus::TopCountTooLarge),
            Err(SessionStateError::TopCountTooLarge)
        );
        assert_eq!(session_state_result(sys::SessionStateStatus::OutOfMemory), Err(SessionStateError::OutOfMemory));
        assert_eq!(session_state_result(sys::SessionStateStatus { repr: 200 }), Err(SessionStateError::Internal));
    }

    #[test]
    fn ngram_cache_drafts_from_committed_history_and_never_mutates_for_a_prefix() {
        let mut cache = NgramCache::new(2, 2).unwrap();
        cache.reset(&[1, 2, 3, 1, 2, 3, 1, 2]).unwrap();

        assert_eq!(cache.draft_after(&[], 2).unwrap(), vec![3, 1]);
        assert_eq!(cache.draft_after(&[9], 2).unwrap(), Vec::<i32>::new());
        assert_eq!(cache.draft_after(&[], 2).unwrap(), vec![3, 1]);
    }

    #[test]
    fn ngram_cache_append_extends_the_committed_history() {
        let mut cache = NgramCache::new(2, 2).unwrap();
        cache.reset(&[1, 9, 7, 1, 9, 7, 1]).unwrap();

        assert_eq!(cache.draft_after(&[9], 1).unwrap(), vec![7]);
        cache.append(&[9, 7, 1]).unwrap();
        assert_eq!(cache.draft_after(&[9], 1).unwrap(), vec![7]);
    }

    #[test]
    fn ngram_cache_rejects_invalid_windows_and_draft_limits() {
        for (min_len, max_len) in [(0, 2), (2, 1), (2, NGRAM_CACHE_MAX_NGRAM + 1), (2, usize::MAX)] {
            assert!(
                matches!(NgramCache::new(min_len, max_len), Err(NgramError::InvalidWindow { .. })),
                "expected InvalidWindow for ({min_len}, {max_len})"
            );
        }

        let cache = NgramCache::new(1, NGRAM_CACHE_MAX_NGRAM).unwrap();
        assert_eq!(cache.draft_after(&[], 0), Ok(Vec::new()));
        assert_eq!(cache.draft_after(&[], usize::MAX), Err(NgramError::InvalidDraftLimit { max_draft: usize::MAX }));
    }

    #[test]
    fn backend_devices_enumerates_native_devices() {
        let devices = backend_devices().expect("standalone build enumerates ggml backend devices");
        assert!(!devices.is_empty());
        // Note: in sandboxed macOS environments without Metal access, ggml-metal
        // registers a Gpu entry with an empty `name` while CPU/BLAS remain intact.
        let cpu = devices
            .iter()
            .find(|device| device.device_type == BackendDeviceType::Cpu)
            .expect("at least one CPU backend device");
        assert_eq!(cpu.name, "CPU");
        assert!(cpu.memory_total > 0);
    }

    #[test]
    fn clef_status_maps_every_error_kind_and_empty_message_falls_back() {
        for status in [
            sys::ClefStatus::Unsupported,
            sys::ClefStatus::InvalidArgument,
            sys::ClefStatus::ModelError,
            sys::ClefStatus::ContextOverflow,
            sys::ClefStatus::RuntimeError,
            sys::ClefStatus { repr: 200 },
        ] {
            let error = clef_result(status, "clef prompt rejected").unwrap_err();
            assert_eq!(error.message, "clef prompt rejected");
            let expected = match status {
                sys::ClefStatus::Unsupported => ClefErrorKind::Unsupported,
                sys::ClefStatus::InvalidArgument => ClefErrorKind::InvalidArgument,
                sys::ClefStatus::ModelError => ClefErrorKind::ModelError,
                sys::ClefStatus::ContextOverflow => ClefErrorKind::ContextOverflow,
                _ => ClefErrorKind::RuntimeError,
            };
            assert_eq!(error.kind, expected);
            assert_eq!(error.to_string(), "clef prompt rejected");
        }
        let bare = ClefError { kind: ClefErrorKind::ContextOverflow, message: String::new() };
        assert_eq!(bare.to_string(), "the Clef prompt exceeds the model context");
    }

    #[test]
    fn clef_open_rejects_empty_path_or_zero_context_before_touching_files() {
        let error = ClefModel::open("", 128, 1, None).unwrap_err();
        assert_eq!(error.kind, ClefErrorKind::InvalidArgument);

        let error = ClefModel::open("/nonexistent/clef.gguf", 0, 1, None).unwrap_err();
        assert_eq!(error.kind, ClefErrorKind::InvalidArgument);
    }

    #[test]
    fn vocab_status_maps_every_error_kind_and_empty_message_falls_back() {
        assert_eq!(vocab_result(sys::VocabStatus::Ok, ""), Ok(()));
        for status in [
            sys::VocabStatus::Unsupported,
            sys::VocabStatus::InvalidArgument,
            sys::VocabStatus::RuntimeError,
            sys::VocabStatus::InternalError,
            sys::VocabStatus { repr: 200 },
        ] {
            let error = vocab_result(status, "vocab call rejected").unwrap_err();
            assert_eq!(error.message, "vocab call rejected");
            let expected = match status {
                sys::VocabStatus::Unsupported => VocabErrorKind::Unsupported,
                sys::VocabStatus::InvalidArgument => VocabErrorKind::InvalidArgument,
                sys::VocabStatus::RuntimeError => VocabErrorKind::RuntimeError,
                _ => VocabErrorKind::InternalError,
            };
            assert_eq!(error.kind, expected);
            assert_eq!(error.to_string(), "vocab call rejected");
        }
        let bare = VocabError { kind: VocabErrorKind::InvalidArgument, message: String::new() };
        assert_eq!(bare.to_string(), "the vocab arguments were rejected");
    }

    #[test]
    fn package_status_maps_every_error_kind_and_empty_message_falls_back() {
        assert_eq!(package_result(sys::PackageStatus::Ok, ""), Ok(()));
        for status in [
            sys::PackageStatus::Unsupported,
            sys::PackageStatus::InvalidArgument,
            sys::PackageStatus::ModelError,
            sys::PackageStatus::IoError,
            sys::PackageStatus::InternalError,
            sys::PackageStatus { repr: 200 },
        ] {
            let error = package_result(status, "package failure").unwrap_err();
            assert_eq!(error.message, "package failure");
            let expected = match status {
                sys::PackageStatus::Unsupported => PackageErrorKind::Unsupported,
                sys::PackageStatus::InvalidArgument => PackageErrorKind::InvalidArgument,
                sys::PackageStatus::ModelError => PackageErrorKind::ModelError,
                sys::PackageStatus::IoError => PackageErrorKind::IoError,
                _ => PackageErrorKind::Internal,
            };
            assert_eq!(error.kind, expected);
            assert_eq!(error.to_string(), "package failure");
        }
        let bare = PackageError { kind: PackageErrorKind::IoError, message: String::new() };
        assert_eq!(bare.to_string(), "model package I/O failed");
    }

    #[test]
    fn laya_status_maps_every_error_kind_and_empty_message_falls_back() {
        assert_eq!(laya_result(sys::LayaStatus::Ok, ""), Ok(()));
        for status in [
            sys::LayaStatus::Unsupported,
            sys::LayaStatus::InvalidArgument,
            sys::LayaStatus::ModelError,
            sys::LayaStatus::RuntimeError,
            sys::LayaStatus::AllocationFailed,
            sys::LayaStatus { repr: 200 },
        ] {
            let error = laya_result(status, "laya request rejected").unwrap_err();
            assert_eq!(error.message, "laya request rejected");
            let expected = match status {
                sys::LayaStatus::Unsupported => LayaErrorKind::Unsupported,
                sys::LayaStatus::InvalidArgument => LayaErrorKind::InvalidArgument,
                sys::LayaStatus::ModelError => LayaErrorKind::ModelError,
                sys::LayaStatus::RuntimeError => LayaErrorKind::RuntimeError,
                sys::LayaStatus::AllocationFailed => LayaErrorKind::AllocationFailed,
                _ => LayaErrorKind::Internal,
            };
            assert_eq!(error.kind, expected);
            assert_eq!(error.to_string(), "laya request rejected");
        }
        let bare = LayaError { kind: LayaErrorKind::AllocationFailed, message: String::new() };
        assert_eq!(bare.to_string(), "native Laya allocation failed");
    }

    #[test]
    fn laya_open_rejects_empty_path_before_touching_files() {
        let error = LayaModel::open("", 1, None).unwrap_err();
        if laya_supported() {
            assert_eq!(error.kind, LayaErrorKind::InvalidArgument);
        } else {
            assert_eq!(error.kind, LayaErrorKind::Unsupported);
        }
    }

    #[test]
    fn system_one_status_maps_every_error_kind_and_empty_message_falls_back() {
        assert_eq!(system_one_result(sys::SystemOneStatus::Ok, ""), Ok(()));
        for status in [
            sys::SystemOneStatus::Unsupported,
            sys::SystemOneStatus::InvalidArgument,
            sys::SystemOneStatus::ModelError,
            sys::SystemOneStatus::RuntimeError,
            sys::SystemOneStatus::BufferTooSmall,
            sys::SystemOneStatus::AllocationFailed,
            sys::SystemOneStatus { repr: 200 },
        ] {
            let error = system_one_result(status, "system-one request rejected").unwrap_err();
            assert_eq!(error.message, "system-one request rejected");
            let expected = match status {
                sys::SystemOneStatus::Unsupported => SystemOneErrorKind::Unsupported,
                sys::SystemOneStatus::InvalidArgument => SystemOneErrorKind::InvalidArgument,
                sys::SystemOneStatus::ModelError => SystemOneErrorKind::ModelError,
                sys::SystemOneStatus::RuntimeError => SystemOneErrorKind::RuntimeError,
                sys::SystemOneStatus::BufferTooSmall => SystemOneErrorKind::BufferTooSmall,
                sys::SystemOneStatus::AllocationFailed => SystemOneErrorKind::AllocationFailed,
                _ => SystemOneErrorKind::Internal,
            };
            assert_eq!(error.kind, expected);
            assert_eq!(error.to_string(), "system-one request rejected");
        }
        let bare = SystemOneError { kind: SystemOneErrorKind::RuntimeError, message: String::new() };
        assert_eq!(bare.to_string(), "the native system-one read failed");
    }

    #[test]
    fn system_one_and_causal_readout_reject_null_pointers() {
        let canvas_err = unsafe { system_one_canvas_length(std::ptr::null()) }.unwrap_err();
        let read_err =
            unsafe { system_one_read(std::ptr::null_mut(), std::ptr::null_mut(), 0, &[], &[], &[], &[]) }.unwrap_err();
        if system_one_supported() {
            assert_eq!(canvas_err.kind, SystemOneErrorKind::InvalidArgument);
            assert_eq!(read_err.kind, SystemOneErrorKind::InvalidArgument);
        } else {
            assert_eq!(canvas_err.kind, SystemOneErrorKind::Unsupported);
            assert_eq!(read_err.kind, SystemOneErrorKind::Unsupported);
        }
        assert!(!unsafe { model_supports_causal_readout(std::ptr::null()) });
    }

    #[test]
    fn borrowed_workload_status_maps_every_error_kind_and_empty_message_falls_back() {
        assert_eq!(borrowed_workload_result(sys::BorrowedWorkloadStatus::Ok, ""), Ok(()));
        for status in [
            sys::BorrowedWorkloadStatus::Unsupported,
            sys::BorrowedWorkloadStatus::InvalidArgument,
            sys::BorrowedWorkloadStatus::ModelError,
            sys::BorrowedWorkloadStatus::RuntimeError,
            sys::BorrowedWorkloadStatus::BufferTooSmall,
            sys::BorrowedWorkloadStatus::AllocationFailed,
            sys::BorrowedWorkloadStatus { repr: 200 },
        ] {
            let error = borrowed_workload_result(status, "borrowed workload rejected").unwrap_err();
            assert_eq!(error.message, "borrowed workload rejected");
            let expected = match status {
                sys::BorrowedWorkloadStatus::Unsupported => BorrowedWorkloadErrorKind::Unsupported,
                sys::BorrowedWorkloadStatus::InvalidArgument => BorrowedWorkloadErrorKind::InvalidArgument,
                sys::BorrowedWorkloadStatus::ModelError => BorrowedWorkloadErrorKind::ModelError,
                sys::BorrowedWorkloadStatus::RuntimeError => BorrowedWorkloadErrorKind::RuntimeError,
                sys::BorrowedWorkloadStatus::BufferTooSmall => BorrowedWorkloadErrorKind::BufferTooSmall,
                sys::BorrowedWorkloadStatus::AllocationFailed => BorrowedWorkloadErrorKind::AllocationFailed,
                _ => BorrowedWorkloadErrorKind::Internal,
            };
            assert_eq!(error.kind, expected);
            assert_eq!(error.to_string(), "borrowed workload rejected");
        }
        let bare = BorrowedWorkloadError { kind: BorrowedWorkloadErrorKind::RuntimeError, message: String::new() };
        assert_eq!(bare.to_string(), "the native borrowed workload failed");
    }

    #[test]
    fn borrowed_workloads_reject_null_pointers() {
        let info_err = unsafe { borrowed_model_workload_info(std::ptr::null(), std::ptr::null()) }.unwrap_err();
        let embed_err =
            unsafe { borrowed_session_embed(std::ptr::null(), std::ptr::null_mut(), 0, &[1], 4) }.unwrap_err();
        let rerank_err =
            unsafe { borrowed_session_rerank(std::ptr::null(), std::ptr::null_mut(), 0, "q", "d") }.unwrap_err();
        let encode_err =
            unsafe { borrowed_session_encode_prompt(std::ptr::null(), std::ptr::null_mut(), &[1]) }.unwrap_err();
        for err in [info_err, embed_err, rerank_err, encode_err] {
            assert_eq!(err.kind, BorrowedWorkloadErrorKind::InvalidArgument);
            assert!(!err.message.is_empty());
        }
    }

    #[test]
    fn stage_planner_status_maps_every_error_kind_and_empty_message_falls_back() {
        assert_eq!(stage_planner_result(true, 0, ""), Ok(()));
        for (status, expected) in [
            (1, StagePlannerErrorKind::Unsupported),
            (2, StagePlannerErrorKind::Rejected),
            (3, StagePlannerErrorKind::BackendFailed),
            (4, StagePlannerErrorKind::AllocationFailed),
            (99, StagePlannerErrorKind::Internal),
        ] {
            let error = stage_planner_result(false, status, "planner failure").unwrap_err();
            assert_eq!(error.kind, expected);
            assert_eq!(error.message, "planner failure");
            assert_eq!(error.to_string(), "planner failure");
        }
        assert_eq!(stage_planner_result(false, 0, "").unwrap_err().kind, StagePlannerErrorKind::Internal);
        assert_eq!(stage_planner_result(true, 2, "").unwrap_err().kind, StagePlannerErrorKind::Rejected);
        let bare = StagePlannerError { kind: StagePlannerErrorKind::BackendFailed, message: String::new() };
        assert_eq!(bare.to_string(), "native stage planner backend failed");
    }

    #[test]
    fn tracing_status_maps_every_error_kind_and_validates_tags() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TraceCollector>();

        assert_eq!(tracing_result(sys::TracingStatus::Ok, ""), Ok(()));
        for (status, expected) in [
            (sys::TracingStatus::InvalidTag, TracingErrorKind::InvalidTag),
            (sys::TracingStatus::Unsupported, TracingErrorKind::Unsupported),
            (sys::TracingStatus::OutOfMemory, TracingErrorKind::OutOfMemory),
            (sys::TracingStatus { repr: 200 }, TracingErrorKind::Internal),
        ] {
            let error = tracing_result(status, "trace failure").unwrap_err();
            assert_eq!(error.kind, expected);
            assert_eq!(error.message, "trace failure");
        }
        assert_eq!(TraceTag::new(NATIVE_SPAN_ID_BIT).unwrap_err().kind, TracingErrorKind::InvalidTag);
        assert_eq!(TraceTag::new(42).unwrap().raw(), 42);
        assert!(SpanId::parse(0).is_none());
        assert!(SpanId::parse(NATIVE_SPAN_ID_BIT).is_none());
        assert_eq!(SpanId::parse(NATIVE_SPAN_ID_BIT | 7).unwrap().raw(), NATIVE_SPAN_ID_BIT | 7);
    }
}
