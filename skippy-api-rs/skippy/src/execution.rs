//! Safe Rust wrappers for `skippy::llama::ChatSampler` and `skippy::llama`
//! single-step and batched stage execution.
//!
//! Native execution entry points accept raw borrowed llama/ggml pointers (for
//! the duration of one synchronous FFI call) and return structured errors. In
//! `SKIPPY_SYS_CORE_ONLY` builds, pure contract validation
//! ([`validate_stage_contract`]) remains available while llama-dependent native
//! operations return [`ExecutionErrorKind::Unsupported`] or
//! [`ChatSamplerErrorKind::Unsupported`].

use std::ffi::c_void;
use std::fmt;
use std::pin::Pin;

use skippy_sys as sys;

use crate::{
    SessionState, StageLayerRange, Token, TokenLogprob, TokenLogprobs, TokenSignal, token_signal_from_sys,
    tokens_as_native, tokens_from_native, tokens_slice_from_native,
};

/// Sentinel seed requesting non-deterministic random seeding (`LLAMA_DEFAULT_SEED`).
pub const DEFAULT_SAMPLING_SEED: u32 = 0xFFFF_FFFF;

/// Maximum sampler stages in a [`SamplingPolicy`].
pub const MAX_SAMPLERS: usize = 16;

/// Maximum explicit logit bias entries in a [`SamplingPolicy`].
pub const MAX_LOGIT_BIAS: usize = 256;

/// Maximum DRY sequence breaker strings in a [`SamplingPolicy`].
pub const MAX_DRY_SEQUENCE_BREAKERS: usize = 8;

/// Maximum byte length of a single DRY sequence breaker string.
pub const MAX_DRY_SEQUENCE_BREAKER_BYTES: usize = 16;

/// ABI version expected in [`ActivationFrameDescriptor::version`].
pub const ACTIVATION_FRAME_VERSION: u32 = 2;

/// ABI version expected in [`ActivationBoundarySpec::version`].
pub const ACTIVATION_BOUNDARY_DESC_VERSION: u32 = 2;

/// Byte length of an activation part or frontier identity digest.
pub const ACTIVATION_IDENTITY_BYTES: usize = 32;

/// Maximum tensor rank in activation boundary and frame descriptors.
pub const MAX_ACTIVATION_DIMS: usize = 4;

/// Maximum part count in a single activation boundary or frame.
pub const MAX_ACTIVATION_PARTS: usize = 16;

/// Supported version of [`StageExecutionContract`].
pub const STAGE_EXECUTION_CONTRACT_VERSION: i32 = 1;

/// Discrete sampling stage identifier inside [`SamplingPolicy::samplers`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerKind {
    Penalties = 1,
    Dry = 2,
    TopNSigma = 3,
    TopK = 4,
    TypicalP = 5,
    TopP = 6,
    MinP = 7,
    Xtc = 8,
    Temperature = 9,
}

/// Mirostat sampling algorithm variant.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MirostatMode {
    #[default]
    Disabled = 0,
    V1 = 1,
    V2 = 2,
}

/// Trigger pattern kind for lazy grammar activation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GrammarTriggerKind {
    Token = 0,
    Word = 1,
    Pattern = 2,
    PatternFull = 3,
}

/// Backend context attachment lifecycle of a [`ChatSampler`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BackendSamplerStatus {
    #[default]
    Detached = 0,
    Attached = 1,
    Retired = 2,
}

/// State machine phase of reasoning token budget enforcement.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ReasoningBudgetState {
    #[default]
    Idle = 0,
    Counting = 1,
    Forcing = 2,
    WaitingUtf8 = 3,
    Done = 4,
}

/// Execution phase hint derived for a planned stage step.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ExecutionPhaseHint {
    #[default]
    Auto = 0,
    Prefill = 1,
    Decode = 2,
}

/// Execution graph profile kind inside a stage contract.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ExecutionProfileKind {
    #[default]
    Decoder = 0,
    DecoderEmbeddings = 1,
    Auxiliary = 2,
}

/// Requested step kind for [`execute_single_step`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SingleStepKind {
    #[default]
    Prefill = 0,
    Decode = 1,
    Verify = 2,
}

/// Input source selected for a planned single step.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StageInputSource {
    #[default]
    Tokens = 0,
    ActivationFrame = 1,
}

/// Copy plan layout returned by [`copy_batched_export_tensor`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ExportSliceTransferKind {
    #[default]
    PackedPlanes = 0,
    Strided2D = 1,
}

/// Token-specific logit bias entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitBias {
    pub token: Token,
    pub bias: f32,
}

/// Validated sampling configuration for [`ChatSampler`].
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingPolicy {
    pub enabled: bool,
    pub ignore_eos: bool,
    pub record_logprobs: bool,
    pub indexed_draw: bool,
    pub seed: u32,
    pub top_k: i32,
    pub penalty_last_n: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_penalty: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub top_nsigma: f32,
    pub dynatemp_range: f32,
    pub dynatemp_exponent: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub mirostat_mode: MirostatMode,
    pub mirostat_entropy: f32,
    pub mirostat_learning_rate: f32,
    pub reasoning_budget_tokens: i32,
    pub top_logprobs: u32,
    pub samplers: Vec<SamplerKind>,
    pub dry_sequence_breakers: Vec<String>,
    pub logit_bias: Vec<LogitBias>,
}

impl Default for SamplingPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            ignore_eos: false,
            record_logprobs: false,
            indexed_draw: false,
            seed: DEFAULT_SAMPLING_SEED,
            top_k: 40,
            penalty_last_n: 64,
            temperature: 0.8,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            min_p: 0.05,
            typical_p: 1.0,
            top_nsigma: -1.0,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            mirostat_mode: MirostatMode::Disabled,
            mirostat_entropy: 5.0,
            mirostat_learning_rate: 0.1,
            reasoning_budget_tokens: -1,
            top_logprobs: 0,
            samplers: Vec::new(),
            dry_sequence_breakers: Vec::new(),
            logit_bias: Vec::new(),
        }
    }
}

/// One grammar trigger specification in [`ChatSamplingMetadataSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarTriggerSpec {
    pub kind: GrammarTriggerKind,
    pub value: String,
    pub token: Token,
}

/// Optional chat template grammar and thinking metadata for [`ChatSampler`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatSamplingMetadataSpec {
    pub grammar: String,
    pub grammar_root: String,
    pub grammar_lazy: bool,
    pub prefill_grammar: bool,
    pub generation_prompt: String,
    pub triggers: Vec<GrammarTriggerSpec>,
    pub supports_thinking: bool,
    pub thinking_start_tag: String,
    pub thinking_end_tags: Vec<String>,
}

/// Creation and reconfiguration spec for [`ChatSampler`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatSamplerConfig {
    pub policy: SamplingPolicy,
    pub chat_metadata: Option<ChatSamplingMetadataSpec>,
    pub configure_reasoning: bool,
}

/// Introspected runtime metadata of a [`ChatSampler`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ChatSamplerMetadata {
    pub seed: u32,
    pub enabled: bool,
    pub ignore_eos: bool,
    pub record_logprobs: bool,
    pub top_logprobs: u32,
    pub greedy_equivalent: bool,
    pub has_grammar: bool,
    pub grammar_lazy: bool,
    pub has_reasoning_budget: bool,
    pub reasoning_budget_tokens: i32,
    pub reasoning_budget_state: ReasoningBudgetState,
    pub has_chat_metadata: bool,
    pub indexed_draw: bool,
    pub argmax_eligible: bool,
    pub backend_status: BackendSamplerStatus,
    pub backend_verifying: bool,
    pub backend_row_invalid: bool,
    pub generated_start: u64,
    pub accepted_count: usize,
    pub reuse_hit_count: u64,
    pub argmax_count: u64,
}

/// One token candidate captured from the last draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenCandidate {
    pub token: Token,
    pub logit: f32,
    pub prob: f32,
}

/// Why a [`ChatSampler`] operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ChatSamplerErrorKind {
    #[error("invalid chat sampler argument")]
    InvalidArgument,
    #[error("chat sampler backend is unsupported in this build")]
    Unsupported,
    #[error("chat sampler initialisation failed")]
    InitFailed,
    #[error("failed to attach backend sampler to llama context")]
    BackendAttachFailed,
    #[error("sampling failed")]
    SamplingFailed,
    #[error("sampled candidate or grammar state is exhausted")]
    Exhausted,
    #[error("native chat sampler allocation failed")]
    OutOfMemory,
    #[error("unexpected internal chat sampler error")]
    Internal,
}

/// A failed [`ChatSampler`] operation: the category and native diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChatSamplerError {
    pub kind: ChatSamplerErrorKind,
    pub message: String,
}

impl fmt::Display for ChatSamplerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for ChatSamplerError {}

/// Move-only stateful sampler owning llama sampling chains, grammar, and
/// reasoning budget state (`skippy::llama::ChatSampler`).
///
/// Not thread-affine; concurrent workers must use distinct `ChatSampler`
/// instances and callers serialise mutating calls via Rust borrows.
pub struct ChatSampler {
    handle: sys::cxx::UniquePtr<sys::ChatSamplerHandle>,
}

// SAFETY: `skippy::llama::ChatSampler` declares itself *not thread-affine;
// serialise calls* per instance, so moving a `ChatSampler` across threads is
// sound as long as calls are serialised by `&mut self` / `&self`.
unsafe impl Send for ChatSampler {}

impl ChatSampler {
    /// Creates a new [`ChatSampler`] bound to the vocabulary of `model`.
    ///
    /// # Safety
    /// `model` must either be null (rejected with
    /// [`ChatSamplerErrorKind::InvalidArgument`]) or point to a valid
    /// `llama_model` for the duration of the call.
    pub unsafe fn create(model: *const c_void, config: &ChatSamplerConfig) -> Result<Self, ChatSamplerError> {
        let sys_cfg = chat_sampler_config_to_sys(config);
        // SAFETY: Caller guarantees `model` is null or a valid `llama_model`.
        let res = unsafe { sys::create_chat_sampler(model.cast::<sys::BorrowedLlamaModel>(), &sys_cfg) };
        chat_sampler_result(res.status, res.error)?;
        if res.sampler.is_null() {
            return Err(ChatSamplerError {
                kind: ChatSamplerErrorKind::Internal,
                message: String::from("create_chat_sampler succeeded with a null handle"),
            });
        }
        Ok(Self { handle: res.sampler })
    }

    /// Reconfigures this sampler for `model` and `config`, reusing the existing
    /// native chain when policy and metadata allow.
    ///
    /// # Safety
    /// `model` must either be null (rejected with
    /// [`ChatSamplerErrorKind::InvalidArgument`]) or point to a valid
    /// `llama_model` for the duration of the call.
    pub unsafe fn reconfigure(
        &mut self,
        model: *const c_void,
        config: &ChatSamplerConfig,
    ) -> Result<(), ChatSamplerError> {
        let sys_cfg = chat_sampler_config_to_sys(config);
        // SAFETY: Caller guarantees `model` is null or a valid `llama_model`.
        let res = unsafe { self.handle_mut().reconfigure(model.cast::<sys::BorrowedLlamaModel>(), &sys_cfg) };
        chat_sampler_result(res.status, res.error)
    }

    /// Attaches this sampler as a backend sampler for sequence `seq_id` on `ctx`.
    ///
    /// # Safety
    /// `ctx` must either be null (rejected with
    /// [`ChatSamplerErrorKind::InvalidArgument`]) or point to a valid
    /// `llama_context` for the duration of the call.
    pub unsafe fn attach_to_context(&mut self, ctx: *mut c_void, seq_id: i32) -> Result<bool, ChatSamplerError> {
        // SAFETY: Caller guarantees `ctx` is null or a valid `llama_context`.
        let res = unsafe { self.handle_mut().attach_to_context(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id) };
        chat_sampler_result(res.status, res.error)?;
        Ok(res.value)
    }

    /// Retires this sampler from sequence `seq_id` on `ctx`.
    ///
    /// # Safety
    /// `ctx` must either be null (rejected with
    /// [`ChatSamplerErrorKind::InvalidArgument`]) or point to a valid
    /// `llama_context` for the duration of the call.
    pub unsafe fn retire_from_context(&mut self, ctx: *mut c_void, seq_id: i32) -> Result<(), ChatSamplerError> {
        // SAFETY: Caller guarantees `ctx` is null or a valid `llama_context`.
        let res = unsafe { self.handle_mut().retire_from_context(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id) };
        chat_sampler_result(res.status, res.error)
    }

    /// Replays pending accepted history tokens into sampler penalties, DRY,
    /// grammar, and reasoning state.
    pub fn accept_pending(&mut self, history: &[Token]) -> Result<(), ChatSamplerError> {
        let res = self.handle_mut().accept_pending(tokens_as_native(history));
        chat_sampler_result(res.status, res.error)
    }

    /// Samples one token from logit row `logits_index` for draw `draw_index`.
    ///
    /// # Safety
    /// `model` and `ctx` must either be null (rejected with
    /// [`ChatSamplerErrorKind::InvalidArgument`]) or point to valid
    /// `llama_model` and `llama_context` instances for the duration of the call.
    pub unsafe fn sample_ith(
        &mut self,
        model: *const c_void,
        ctx: *mut c_void,
        logits_index: i32,
        draw_index: usize,
    ) -> Result<Token, ChatSamplerError> {
        // SAFETY: Caller guarantees `model` and `ctx` are null or valid native handles.
        let res = unsafe {
            self.handle_mut().sample_ith(
                model.cast::<sys::BorrowedLlamaModel>(),
                ctx.cast::<sys::BorrowedLlamaContext>(),
                logits_index,
                draw_index,
            )
        };
        chat_sampler_result(res.status, res.error)?;
        Ok(Token(res.token))
    }

    /// Forces the active reasoning budget into closing/forcing mode if active.
    pub fn force_reasoning_budget(&mut self) -> bool {
        self.handle_mut().force_reasoning_budget()
    }

    /// Resets per-turn grammar, history acceptance, and reasoning state.
    pub fn reset(&mut self, generated_start: u64) {
        self.handle_mut().reset(generated_start);
    }

    /// Returns whether this sampler's compiled state can be reused for `requested`.
    pub fn can_reuse_for(&self, requested: &SamplingPolicy, has_chat_metadata: bool) -> Result<bool, ChatSamplerError> {
        let sys_policy = sampling_policy_to_sys(requested);
        let res = self.handle().can_reuse_for(&sys_policy, has_chat_metadata);
        chat_sampler_result(res.status, res.error)?;
        Ok(res.value)
    }

    /// Attempts in-place reuse of this sampler for `requested`, returning
    /// `Ok(true)` if reused or `Ok(false)` when caller must reconfigure.
    pub fn try_reuse(
        &mut self,
        requested: &SamplingPolicy,
        has_chat_metadata: bool,
        generated_start: u64,
    ) -> Result<bool, ChatSamplerError> {
        let sys_policy = sampling_policy_to_sys(requested);
        let res = self.handle_mut().try_reuse(&sys_policy, has_chat_metadata, generated_start);
        chat_sampler_result(res.status, res.error)?;
        Ok(res.value)
    }

    pub fn mark_verifying(&mut self) {
        self.handle_mut().mark_verifying();
    }

    pub fn clear_verifying(&mut self) {
        self.handle_mut().clear_verifying();
    }

    pub fn mark_row_valid(&mut self) {
        self.handle_mut().mark_row_valid();
    }

    pub fn mark_row_invalid(&mut self) {
        self.handle_mut().mark_row_invalid();
    }

    pub fn valid(&self) -> bool {
        self.handle().valid()
    }

    pub fn seed(&self) -> u32 {
        self.handle().seed()
    }

    pub fn metadata(&self) -> ChatSamplerMetadata {
        chat_sampler_metadata_from_sys(self.handle().metadata())
    }

    /// Writes the most recent draw's candidate table into `out`, reusing `out`'s
    /// allocated capacity.
    pub fn last_candidates_into(&self, out: &mut Vec<TokenCandidate>) -> Result<(), ChatSamplerError> {
        out.clear();
        let mut records = Vec::new();
        let res = self.handle().last_candidates_into(&mut records);
        chat_sampler_result(res.status, res.error)?;
        out.reserve(records.len());
        out.extend(records.into_iter().map(|entry| TokenCandidate {
            token: Token(entry.token),
            logit: entry.logit,
            prob: entry.prob,
        }));
        Ok(())
    }

    /// Returns the most recent draw's candidate table.
    pub fn last_candidates(&self) -> Result<Vec<TokenCandidate>, ChatSamplerError> {
        let mut out = Vec::new();
        self.last_candidates_into(&mut out)?;
        Ok(out)
    }

    fn handle(&self) -> &sys::ChatSamplerHandle {
        self.handle.as_ref().expect("a ChatSampler always holds its handle")
    }

    fn handle_mut(&mut self) -> Pin<&mut sys::ChatSamplerHandle> {
        self.handle.pin_mut()
    }

    pub(crate) fn as_sys_mut_ptr(&mut self) -> *mut sys::ChatSamplerHandle {
        // SAFETY: The raw pointer is passed only to synchronous FFI functions
        // that borrow the handle for the duration of the call; the handle is
        // never moved or destroyed through this pointer.
        unsafe { self.handle_mut().get_unchecked_mut() as *mut sys::ChatSamplerHandle }
    }
}

/// Optional cap on OpenMP/worker threads for batched sampling (`0` = runtime default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SampleThreadCap(u32);

impl SampleThreadCap {
    pub const fn from_raw(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Contract- and plan-level rejection reason (`skippy::StageExecutionError`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum StageExecutionError {
    #[error("missing stage execution contract")]
    MissingExecutionContract = 1,
    #[error("unsupported stage execution contract version")]
    UnsupportedContractVersion,
    #[error("stage contract range does not match runtime stage")]
    ContractStageRangeMismatch,
    #[error("stage execution contract contains an empty parameter name")]
    EmptyParameterName,
    #[error("stage execution contract parameters must be strictly sorted and unique")]
    ParametersNotSortedOrUnique,
    #[error("invalid auxiliary parameter offset")]
    InvalidAuxiliaryOffset,
    #[error("requested auxiliary profile is missing from stage contract")]
    MissingAuxiliaryProfile,
    #[error("requested decoder-embeddings profile is missing from stage contract")]
    MissingEmbeddingProfile,
    #[error("resident tensor set does not match stage contract")]
    ResidentSetMismatch,
    #[error("realized parameters do not satisfy stage contract")]
    RealizedDependencyMismatch,
    #[error("request batch is empty")]
    EmptyRequestBatch,
    #[error("token input is empty")]
    EmptyTokenInput,
    #[error("token count overflow")]
    TokenCountOverflow,
    #[error("position-per-embedding dimension count must be positive")]
    ZeroPosDimensions,
    #[error("invalid stage execution role")]
    InvalidStageRole,
    #[error("non-source stage requires activation input")]
    ActivationInputRequired,
    #[error("duplicate session in batch execution")]
    DuplicateLaneSession,
    #[error("batch item belongs to a mismatched context or stage model")]
    MismatchedContextOrStage,
    #[error("explicit positions sideband length does not match tokens")]
    InvalidPositionSideband,
    #[error("sequence position overflow")]
    PositionOverflow,
    #[error("output buffer capacity is too small")]
    OutputCapacityTooSmall,
    #[error("causal readout is unsupported on this stage")]
    CausalReadoutUnsupported,
    #[error("causal readout conflicts with token sampling on the same request")]
    ReadoutConflictsWithSampling,
    #[error("invalid causal readout request")]
    InvalidReadoutRequest,
    #[error("causal readout token id is outside model vocabulary")]
    ReadoutTokenOutOfVocabulary,
    #[error("batched activation export requires unified KV cache")]
    ExportBatchRequiresUnifiedKv,
    #[error("batched activation export is disallowed for recurrent or hybrid models")]
    ExportBatchDisallowedForRecurrentOrHybrid,
    #[error("batched activation export exceeds physical ubatch capacity")]
    ExportBatchExceedsUbatch,
    #[error("batch activation frontiers are incompatible across items")]
    IncompatibleBatchFrontier,
    #[error("invalid activation token axis")]
    InvalidTokenAxis,
    #[error("activation export tensor shape mismatch")]
    ExportTensorShapeMismatch,
    #[error("invalid activation layout or frame metadata")]
    InvalidActivationLayout,
}

/// Top-level category of a stage execution failure (`skippy::llama::NativeExecutionError`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ExecutionErrorKind {
    #[error("invalid stage execution argument")]
    InvalidArgument,
    #[error("native stage execution is unsupported in this build")]
    Unsupported,
    #[error("stage execution requires session/context reset")]
    ResetRequired,
    #[error("batch capacity exceeded")]
    BatchCapacityExceeded,
    #[error("stage execution contract validation failed")]
    ContractValidationFailed,
    #[error("stage execution plan was rejected")]
    PlanRejected,
    #[error("activation frame validation failed")]
    FrameValidationFailed,
    #[error("native decode failed")]
    DecodeFailed,
    #[error("native sampling failed")]
    SamplingFailed,
    #[error("causal readout failed")]
    ReadoutFailed,
    #[error("token logprob computation failed")]
    LogprobsFailed,
    #[error("token signal computation failed")]
    SignalFailed,
    #[error("batched export tensor copy failed")]
    ExportCopyFailed,
    #[error("native stage execution out of memory")]
    OutOfMemory,
    #[error("unexpected internal stage execution error")]
    Internal,
}

/// A failed stage execution or contract operation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExecutionError {
    pub kind: ExecutionErrorKind,
    pub plan_error: Option<StageExecutionError>,
    pub message: String,
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.message.is_empty() {
            formatter.write_str(&self.message)
        } else if let Some(plan_error) = self.plan_error {
            plan_error.fmt(formatter)
        } else {
            self.kind.fmt(formatter)
        }
    }
}

impl std::error::Error for ExecutionError {}

/// Execution role for one pipeline stage (`skippy::StageExecutionRole`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StageExecutionRole {
    pub stage_range: StageLayerRange,
    pub is_filtered_stage: bool,
    pub is_terminal_stage: bool,
    pub emits_activation_frame: bool,
}

/// Readout capabilities exposed by the model/context (`skippy::CausalReadoutCapabilities`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CausalReadoutCapabilities {
    pub has_decoder: bool,
    pub has_encoder: bool,
    pub has_causal_attention: bool,
    pub is_diffusion: bool,
    pub vocabulary_size: i32,
}

/// Capabilities inspected from a live `(model, ctx)` pair.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct NativeStageCapabilities {
    pub pos_per_embd: i32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub is_recurrent_or_hybrid: bool,
    pub readout: CausalReadoutCapabilities,
}

/// Specification passed to [`build_batch_stage_environment`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StageEnvironmentSpec {
    pub role: StageExecutionRole,
    pub context_id: u64,
    pub stage_model_id: u64,
    pub kv_unified: bool,
}

/// Validated stage environment derived by [`build_batch_stage_environment`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BatchStageEnvironment {
    pub n_pos_per_embd: i32,
    pub n_ubatch: usize,
    pub is_recurrent_or_hybrid: bool,
    pub readout_capabilities: CausalReadoutCapabilities,
}

/// Profile selected for a single-step or contract dependency check.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ExecutionProfileSelection {
    pub kind: ExecutionProfileKind,
    pub auxiliary_offset: i32,
}

/// Auxiliary parameter group in a [`StageExecutionContract`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageContractAuxiliarySpec<'a> {
    pub offset: i32,
    pub parameters: &'a [&'a str],
}

/// Pure parameter dependency contract for a realized model stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageExecutionContract<'a> {
    pub version: i32,
    pub range: StageLayerRange,
    pub decoder: &'a [&'a str],
    pub decoder_embeddings: Option<&'a [&'a str]>,
    pub auxiliary: &'a [StageContractAuxiliarySpec<'a>],
    pub borrowed: Option<&'a [&'a str]>,
}

/// Inputs to [`validate_stage_contract`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageDependencyCheckInputs<'a> {
    pub stage_range: StageLayerRange,
    pub contract: Option<&'a StageExecutionContract<'a>>,
    pub profile: ExecutionProfileSelection,
    pub resident_tensor_names: &'a [&'a str],
    pub realized_parameters: &'a [&'a str],
}

/// Quantization/element layout block dimensions for one activation tensor part.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ActivationBlockSpec {
    pub ggml_type_id: u32,
    pub block_size: u64,
    pub type_bytes: u64,
}

/// Expected tensor schema for one part of an activation boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ActivationPartSpec {
    pub identity: [u8; ACTIVATION_IDENTITY_BYTES],
    pub block_spec: ActivationBlockSpec,
    pub rank: u32,
    pub token_axis: i32,
    pub optional: bool,
    pub dimensions: [i64; MAX_ACTIVATION_DIMS],
}

/// Activation frame boundary contract shared between producer and consumer stages.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ActivationBoundarySpec {
    pub version: u32,
    pub frontier_identity: [u8; ACTIVATION_IDENTITY_BYTES],
    pub parts: Vec<ActivationPartSpec>,
}

/// Concrete wire layout of one part inside an [`ActivationFrameDescriptor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ActivationPartDescriptor {
    pub identity: [u8; ACTIVATION_IDENTITY_BYTES],
    pub block_spec: ActivationBlockSpec,
    pub rank: u32,
    pub token_axis: i32,
    pub optional: bool,
    pub dimensions: [i64; MAX_ACTIVATION_DIMS],
    pub byte_strides: [u64; MAX_ACTIVATION_DIMS],
    pub payload_offset: u64,
    pub payload_bytes: u64,
}

/// Concrete activation frame descriptor passed across stages.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ActivationFrameDescriptor {
    pub version: u32,
    pub producer_stage_index: i32,
    pub layer_start: i32,
    pub layer_end: i32,
    pub token_count: u32,
    pub sequence_count: u32,
    pub frontier_identity: [u8; ACTIVATION_IDENTITY_BYTES],
    pub parts: Vec<ActivationPartDescriptor>,
    pub payload_bytes: u64,
}

/// Concrete part geometry resolved for emitting an activation output frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ActivationResolvedPart {
    pub identity: [u8; ACTIVATION_IDENTITY_BYTES],
    pub block_spec: ActivationBlockSpec,
    pub token_axis: i32,
    pub dimensions: [i64; MAX_ACTIVATION_DIMS],
}

/// Request to plan an emitted output activation frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct OutputFramePlanRequest<'a> {
    pub output_boundary: Option<&'a ActivationBoundarySpec>,
    pub emits_activation_frame: bool,
    pub producer_stage_index: i32,
    pub layer_start: i32,
    pub layer_end: i32,
    pub token_count: usize,
    pub sequence_count: Option<u32>,
    pub input_desc: Option<&'a ActivationFrameDescriptor>,
    pub resolved_parts: &'a [ActivationResolvedPart],
    pub pending_optional_parts: &'a [ActivationPartDescriptor],
    pub output_capacity: Option<usize>,
}

/// Activation input validation parameters for [`SingleStepExecutionRequest`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ActivationInputValidationRequest<'a> {
    pub boundary: Option<&'a ActivationBoundarySpec>,
    pub is_source_stage: bool,
    pub stage_layer_start: i32,
    pub expected_token_count: usize,
    pub expected_sequence_count: u32,
    pub input_desc: Option<&'a ActivationFrameDescriptor>,
    pub input_payload: &'a [u8],
}

/// Specification passed to [`NativeBatchScratch::prepare_single`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SingleBatchSpec {
    pub pos_per_embd: i32,
    pub sequence_id: i32,
    pub session_n_past: i32,
    pub request_logits: bool,
    pub logits_all: bool,
}

/// Caller-owned reusable flat batch buffers (`skippy::llama::NativeBatchScratch`)
/// plus staging capacity for synchronous batch FFI marshalling.
///
/// Reusing one [`NativeBatchScratch`] across warm execution calls avoids heap
/// allocations on batch staging vectors. All FFI staging vectors hold only
/// scoped borrows during a single synchronous call and are cleared on return.
pub struct NativeBatchScratch {
    handle: sys::cxx::UniquePtr<sys::NativeBatchScratchHandle>,
    lanes: Vec<sys::execution_ffi::BorrowedNativeBatchLane>,
    items: Vec<sys::execution_ffi::BorrowedNativeIterationItem>,
    boundaries: Vec<sys::ActivationBoundaryRecord>,
    frame_descs: Vec<sys::ActivationFrameDescRecord>,
    output_plans: Vec<sys::OutputFramePlanRecord>,
    resolved_parts: Vec<sys::ActivationResolvedPartRecord>,
    pending_optional_parts: Vec<sys::ActivationPartDescRecord>,
}

// SAFETY: `skippy::llama::NativeBatchScratch` declares itself *not
// thread-affine; serialise calls*. The staging vectors (`lanes`, `items`, ...)
// are always cleared before returning from any synchronous execution call, so no
// cross-thread raw pointers are ever held inside a quiescent `NativeBatchScratch`.
unsafe impl Send for NativeBatchScratch {}

impl NativeBatchScratch {
    /// Allocates a new empty [`NativeBatchScratch`].
    pub fn new() -> Result<Self, ExecutionError> {
        let res = sys::new_native_batch_scratch();
        execution_result(res.status, res.plan_error, res.error)?;
        if res.scratch.is_null() {
            return Err(ExecutionError {
                kind: ExecutionErrorKind::Internal,
                plan_error: None,
                message: String::from("new_native_batch_scratch succeeded with a null handle"),
            });
        }
        Ok(Self {
            handle: res.scratch,
            lanes: Vec::new(),
            items: Vec::new(),
            boundaries: Vec::new(),
            frame_descs: Vec::new(),
            output_plans: Vec::new(),
            resolved_parts: Vec::new(),
            pending_optional_parts: Vec::new(),
        })
    }

    /// Populates the internal flat token/position/logits vectors from a single
    /// request, reusing native buffer capacity.
    pub fn prepare_single(
        &mut self,
        spec: &SingleBatchSpec,
        tokens: &[Token],
        positions: &[i32],
    ) -> Result<(), ExecutionError> {
        let sys_spec = sys::SingleBatchSpecRecord {
            pos_per_embd: spec.pos_per_embd,
            sequence_id: spec.sequence_id,
            session_n_past: spec.session_n_past,
            request_logits: spec.request_logits,
            logits_all: spec.logits_all,
        };
        let res = self.handle_mut().prepare_single(&sys_spec, tokens_as_native(tokens), positions);
        execution_result(res.status, res.plan_error, res.error)
    }

    /// Prepared logical token count.
    pub fn token_count(&self) -> usize {
        self.handle().token_count()
    }

    /// Zero-copy view of prepared tokens.
    pub fn tokens(&self) -> &[Token] {
        tokens_slice_from_native(self.handle().tokens())
    }

    /// Zero-copy view of prepared flat positions (`token_count * pos_per_embd`).
    pub fn positions(&self) -> &[i32] {
        self.handle().positions()
    }

    /// Zero-copy view of per-token logit flags (`0` or `1`).
    pub fn logits_flags(&self) -> &[i8] {
        self.handle().logits_flags()
    }

    fn handle(&self) -> &sys::NativeBatchScratchHandle {
        self.handle.as_ref().expect("a NativeBatchScratch always holds its handle")
    }

    fn handle_mut(&mut self) -> Pin<&mut sys::NativeBatchScratchHandle> {
        self.handle.pin_mut()
    }

    fn clear_ffi_staging(&mut self) {
        self.lanes.clear();
        self.items.clear();
        self.boundaries.clear();
        self.frame_descs.clear();
        self.output_plans.clear();
        self.resolved_parts.clear();
        self.pending_optional_parts.clear();
    }

    fn push_boundary(&mut self, spec: &ActivationBoundarySpec) -> usize {
        let index = self.boundaries.len();
        self.boundaries.push(activation_boundary_to_sys(spec));
        index
    }

    fn push_frame_desc(&mut self, desc: &ActivationFrameDescriptor) -> usize {
        let index = self.frame_descs.len();
        self.frame_descs.push(activation_frame_desc_to_sys(desc));
        index
    }

    fn push_output_plan(&mut self, req: &OutputFramePlanRequest<'_>) -> usize {
        let output_boundary_index = req.output_boundary.map(|b| self.push_boundary(b));
        let input_desc_index = req.input_desc.map(|d| self.push_frame_desc(d));

        let resolved_parts_offset = self.resolved_parts.len();
        self.resolved_parts.extend(req.resolved_parts.iter().map(activation_resolved_part_to_sys));

        let pending_optional_offset = self.pending_optional_parts.len();
        self.pending_optional_parts.extend(req.pending_optional_parts.iter().map(activation_part_desc_to_sys));

        let index = self.output_plans.len();
        self.output_plans.push(sys::OutputFramePlanRecord {
            has_output_boundary: output_boundary_index.is_some(),
            output_boundary_index: output_boundary_index.unwrap_or(0),
            emits_activation_frame: req.emits_activation_frame,
            producer_stage_index: req.producer_stage_index,
            layer_start: req.layer_start,
            layer_end: req.layer_end,
            token_count: req.token_count,
            has_sequence_count: req.sequence_count.is_some(),
            sequence_count: req.sequence_count.unwrap_or(0),
            has_input_desc: input_desc_index.is_some(),
            input_desc_index: input_desc_index.unwrap_or(0),
            resolved_parts_offset,
            resolved_parts_len: req.resolved_parts.len(),
            pending_optional_offset,
            pending_optional_len: req.pending_optional_parts.len(),
            has_output_capacity: req.output_capacity.is_some(),
            output_capacity: req.output_capacity.unwrap_or(0),
        });
        index
    }
}

struct ScratchStagingGuard<'a> {
    scratch: &'a mut NativeBatchScratch,
}

impl Drop for ScratchStagingGuard<'_> {
    fn drop(&mut self) {
        self.scratch.clear_ffi_staging();
    }
}

/// Target and contract context for [`execute_single_step`].
#[derive(Debug, Clone, Copy)]
pub struct SingleStepExecutionContext<'a> {
    pub model: *const c_void,
    pub ctx: *mut c_void,
    pub sequence_id: i32,
    pub role: StageExecutionRole,
    pub contract: Option<&'a StageExecutionContract<'a>>,
    pub profile: ExecutionProfileSelection,
    pub resident_tensor_names: &'a [&'a str],
    pub realized_parameters: &'a [&'a str],
}

/// Per-step execution inputs for [`execute_single_step`].
pub struct SingleStepExecutionRequest<'a> {
    pub kind: SingleStepKind,
    pub tokens: &'a [Token],
    pub positions: &'a [i32],
    pub request_logits: bool,
    pub want_predicted_token: bool,
    pub requested_mtp_draft_tokens: usize,
    pub top_logprobs: Option<u32>,
    pub record_signal: bool,
    pub activation_input: Option<ActivationInputValidationRequest<'a>>,
    pub activation_output: Option<OutputFramePlanRequest<'a>>,
    pub sampler: Option<&'a mut ChatSampler>,
}

/// Derived execution plan returned inside [`SingleStepExecutionResult`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleStepPlan {
    pub token_count: usize,
    pub input_source: StageInputSource,
    pub phase_hint: ExecutionPhaseHint,
    pub request_logits: bool,
    pub sample_output_token: bool,
    pub emits_activation_frame: bool,
    pub mtp_draft_tokens: usize,
    pub output_frame: Option<ActivationFrameDescriptor>,
}

/// Result returned by [`execute_single_step`].
#[derive(Debug, Clone, PartialEq)]
pub struct SingleStepExecutionResult {
    plan: SingleStepPlan,
    predicted_token: Option<Token>,
    logprobs: Option<TokenLogprobs>,
    signal: Option<TokenSignal>,
    output_frame: Option<ActivationFrameDescriptor>,
    output_payload: Vec<u8>,
}

impl SingleStepExecutionResult {
    pub fn plan(&self) -> &SingleStepPlan {
        &self.plan
    }

    pub fn predicted_token(&self) -> Option<Token> {
        self.predicted_token
    }

    pub fn logprobs(&self) -> Option<&TokenLogprobs> {
        self.logprobs.as_ref()
    }

    pub fn signal(&self) -> Option<TokenSignal> {
        self.signal
    }

    pub fn output_frame(&self) -> Option<&ActivationFrameDescriptor> {
        self.output_frame.as_ref()
    }

    pub fn output_payload(&self) -> &[u8] {
        &self.output_payload
    }

    pub fn into_output(self) -> (Option<ActivationFrameDescriptor>, Vec<u8>) {
        (self.output_frame, self.output_payload)
    }
}

/// Target context for [`execute_legacy_decode_batch`] and
/// [`execute_legacy_decode_batch_into`].
#[derive(Debug, Clone, Copy)]
pub struct LegacyBatchExecutionTarget {
    pub model: *const c_void,
    pub ctx: *mut c_void,
    pub role: StageExecutionRole,
    pub expected_context_id: u64,
    pub expected_stage_model_id: u64,
    pub sample_threads: SampleThreadCap,
}

/// One decode lane in [`execute_legacy_decode_batch`].
pub struct NativeBatchLane<'a> {
    pub session_handle_id: u64,
    pub context_id: u64,
    pub stage_model_id: u64,
    pub sequence_id: i32,
    pub token_id: Token,
    pub top_logprobs: Option<u32>,
    pub record_signal: bool,
    pub session_state: &'a mut SessionState,
    pub sampler: &'a mut ChatSampler,
}

/// Per-lane output from [`execute_legacy_decode_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct LegacyBatchLaneResult {
    pub predicted_token: Token,
    pub logprobs: Option<TokenLogprobs>,
    pub signal: Option<TokenSignal>,
}

/// Target context for [`execute_batch_iteration`].
#[derive(Debug, Clone, Copy)]
pub struct BatchExecutionTarget<'a> {
    pub model: *const c_void,
    pub ctx: *mut c_void,
    pub role: StageExecutionRole,
    pub context_id: u64,
    pub stage_model_id: u64,
    pub kv_unified: bool,
    pub sample_threads: SampleThreadCap,
    pub input_boundary: Option<&'a ActivationBoundarySpec>,
    pub output_boundary: Option<&'a ActivationBoundarySpec>,
}

/// Optional causal readout request and caller-reusable score slice for one
/// item in [`execute_batch_iteration`].
pub struct BatchCausalReadout<'a> {
    pub token_ids: &'a [Token],
    pub output_capacity: usize,
    pub scores: &'a mut [f32],
}

/// One sequence item in [`execute_batch_iteration`].
pub struct NativeIterationItem<'a> {
    pub session_handle_id: u64,
    pub context_id: u64,
    pub stage_model_id: u64,
    pub sequence_id: i32,
    pub tokens: &'a [Token],
    pub positions: &'a [i32],
    pub sample_last: bool,
    pub readout: Option<BatchCausalReadout<'a>>,
    pub top_logprobs: Option<u32>,
    pub record_signal: bool,
    pub input_desc: Option<&'a ActivationFrameDescriptor>,
    pub input_payload: &'a [u8],
    pub output_plan: Option<OutputFramePlanRequest<'a>>,
    pub session_state: &'a mut SessionState,
    pub sampler: Option<&'a mut ChatSampler>,
}

/// Planned copy slice for assembling a multi-request batch activation frontier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BatchFrontierCopySlice {
    pub request_index: usize,
    pub source_offset_bytes: usize,
    pub destination_offset_bytes: usize,
    pub copy_bytes: usize,
}

/// Planned merged frontier part in [`BatchIterationPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchFrontierPartPlan {
    pub identity: [u8; ACTIVATION_IDENTITY_BYTES],
    pub block_spec: ActivationBlockSpec,
    pub rank: u32,
    pub token_axis: i32,
    pub combined_dimensions: [i64; MAX_ACTIVATION_DIMS],
    pub byte_strides: [u64; MAX_ACTIVATION_DIMS],
    pub total_payload_bytes: usize,
    pub copy_slices: Vec<BatchFrontierCopySlice>,
    pub sequence_ids: Vec<i32>,
    pub sequence_offsets: Vec<usize>,
    pub sequence_pos_starts: Vec<i32>,
}

/// Execution plan derived and executed by [`execute_batch_iteration`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchIterationPlan {
    total_tokens: usize,
    token_offsets: Vec<usize>,
    flat_tokens: Vec<Token>,
    flat_positions: Vec<i32>,
    flat_sequence_ids: Vec<i32>,
    flat_logits_flags: Vec<u8>,
    sampled_request_indices: Vec<usize>,
    sampled_batch_rows: Vec<i32>,
    readout_request_indices: Vec<usize>,
    readout_batch_rows: Vec<i32>,
    retire_backend_sampling_indices: Vec<usize>,
    planned_outputs: Vec<ActivationFrameDescriptor>,
    frontier_parts: Vec<BatchFrontierPartPlan>,
}

impl BatchIterationPlan {
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn token_offsets(&self) -> &[usize] {
        &self.token_offsets
    }

    pub fn flat_tokens(&self) -> &[Token] {
        &self.flat_tokens
    }

    pub fn flat_positions(&self) -> &[i32] {
        &self.flat_positions
    }

    pub fn flat_sequence_ids(&self) -> &[i32] {
        &self.flat_sequence_ids
    }

    pub fn flat_logits_flags(&self) -> &[u8] {
        &self.flat_logits_flags
    }

    pub fn sampled_request_indices(&self) -> &[usize] {
        &self.sampled_request_indices
    }

    pub fn sampled_batch_rows(&self) -> &[i32] {
        &self.sampled_batch_rows
    }

    pub fn readout_request_indices(&self) -> &[usize] {
        &self.readout_request_indices
    }

    pub fn readout_batch_rows(&self) -> &[i32] {
        &self.readout_batch_rows
    }

    pub fn retire_backend_sampling_indices(&self) -> &[usize] {
        &self.retire_backend_sampling_indices
    }

    pub fn planned_outputs(&self) -> &[ActivationFrameDescriptor] {
        &self.planned_outputs
    }

    pub fn frontier_parts(&self) -> &[BatchFrontierPartPlan] {
        &self.frontier_parts
    }
}

/// One sampled token outcome produced by [`execute_batch_iteration`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BatchSampledOutcome {
    pub request_index: usize,
    pub predicted_token: Token,
    pub is_eog: bool,
}

/// Output produced by [`execute_batch_iteration`].
#[derive(Debug, Clone, PartialEq)]
pub struct BatchIterationResult {
    plan: BatchIterationPlan,
    sampled_request_indices: Vec<usize>,
    predicted_tokens: Vec<Token>,
    sampled_outcomes: Vec<BatchSampledOutcome>,
    sampled_logprobs: Vec<Option<TokenLogprobs>>,
    signals: Vec<Option<TokenSignal>>,
    output_payloads: Vec<Vec<u8>>,
}

impl BatchIterationResult {
    pub fn plan(&self) -> &BatchIterationPlan {
        &self.plan
    }

    pub fn sampled_request_indices(&self) -> &[usize] {
        &self.sampled_request_indices
    }

    pub fn predicted_tokens(&self) -> &[Token] {
        &self.predicted_tokens
    }

    pub fn sampled_outcomes(&self) -> &[BatchSampledOutcome] {
        &self.sampled_outcomes
    }

    pub fn sampled_logprobs(&self) -> &[Option<TokenLogprobs>] {
        &self.sampled_logprobs
    }

    pub fn signals(&self) -> &[Option<TokenSignal>] {
        &self.signals
    }

    pub fn output_payloads(&self) -> &[Vec<u8>] {
        &self.output_payloads
    }

    pub fn take_output_payloads(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.output_payloads)
    }
}

/// Destination slice parameters for [`copy_batched_export_tensor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BatchedExportSliceTarget {
    pub destination_part: ActivationPartDescriptor,
    pub batch_total_tokens: usize,
    pub request_token_offset: usize,
    pub request_token_count: usize,
}

/// One executed copy operation in [`ExportSlicePlan`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ExportSliceOp {
    pub source_offset_bytes: usize,
    pub destination_offset_bytes: usize,
    pub row_bytes: usize,
    pub row_count: usize,
    pub source_row_stride_bytes: usize,
    pub destination_row_stride_bytes: usize,
}

/// Copy plan executed by [`copy_batched_export_tensor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSlicePlan {
    kind: ExportSliceTransferKind,
    ops: Vec<ExportSliceOp>,
}

impl ExportSlicePlan {
    pub fn kind(&self) -> ExportSliceTransferKind {
        self.kind
    }

    pub fn ops(&self) -> &[ExportSliceOp] {
        &self.ops
    }
}

/// Inspects native stage batch and causal readout capabilities for `(model, ctx)`.
///
/// # Safety
/// `model` and `ctx` must either be null (rejected with
/// [`ExecutionErrorKind::InvalidArgument`]) or point to valid `llama_model` and
/// `llama_context` instances for the duration of the call.
pub unsafe fn inspect_stage_capabilities(
    model: *const c_void,
    ctx: *const c_void,
) -> Result<NativeStageCapabilities, ExecutionError> {
    // SAFETY: Caller guarantees `model` and `ctx` are null or valid native handles.
    let res = unsafe {
        sys::inspect_stage_capabilities(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
        )
    };
    execution_result(res.status, res.plan_error, res.error)?;
    Ok(NativeStageCapabilities {
        pos_per_embd: res.capabilities.pos_per_embd,
        n_batch: res.capabilities.n_batch,
        n_ubatch: res.capabilities.n_ubatch,
        n_seq_max: res.capabilities.n_seq_max,
        is_recurrent_or_hybrid: res.capabilities.is_recurrent_or_hybrid,
        readout: readout_caps_from_sys(res.capabilities.readout),
    })
}

/// Validates and builds the native stage environment for batched execution.
///
/// # Safety
/// `model` and `ctx` must either be null (rejected with
/// [`ExecutionErrorKind::InvalidArgument`]) or point to valid `llama_model` and
/// `llama_context` instances for the duration of the call.
pub unsafe fn build_batch_stage_environment(
    model: *const c_void,
    ctx: *const c_void,
    spec: &StageEnvironmentSpec,
) -> Result<BatchStageEnvironment, ExecutionError> {
    let sys_spec = sys::StageEnvironmentSpecRecord {
        role: stage_role_to_sys(spec.role),
        context_id: spec.context_id,
        stage_model_id: spec.stage_model_id,
        kv_unified: spec.kv_unified,
    };
    // SAFETY: Caller guarantees `model` and `ctx` are null or valid native handles.
    let res = unsafe {
        sys::build_batch_stage_environment(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            &sys_spec,
        )
    };
    execution_result(res.status, res.plan_error, res.error)?;
    Ok(BatchStageEnvironment {
        n_pos_per_embd: res.n_pos_per_embd,
        n_ubatch: res.n_ubatch,
        is_recurrent_or_hybrid: res.is_recurrent_or_hybrid,
        readout_capabilities: readout_caps_from_sys(res.readout),
    })
}

/// Validates a stage's parameter dependency contract against realized parameters
/// and resident tensor names (`skippy::validate_execution_dependencies`).
///
/// Pure `skippy_core`, available in `SKIPPY_SYS_CORE_ONLY` builds as well.
pub fn validate_stage_contract(inputs: &StageDependencyCheckInputs<'_>) -> Result<(), ExecutionError> {
    let packed = pack_stage_contract(inputs.contract);
    let sys_inputs = sys::StageContractValidationInputsRecord {
        stage_range: inputs.stage_range,
        has_contract: packed.has_contract,
        contract: packed.record,
        profile_kind: execution_profile_kind_to_sys(inputs.profile.kind),
        auxiliary_offset: inputs.profile.auxiliary_offset,
    };
    let res = sys::validate_stage_contract(
        &sys_inputs,
        &packed.strings,
        &packed.aux,
        inputs.resident_tensor_names,
        inputs.realized_parameters,
    );
    execution_result(res.status, res.plan_error, res.error)
}

/// Executes one prefill, decode, or speculative verify step on a single sequence.
///
/// # Safety
/// `context.model` and `context.ctx` must either be null (rejected cleanly) or
/// point to valid `llama_model` and `llama_context` instances for the duration
/// of the call.
pub unsafe fn execute_single_step(
    context: &SingleStepExecutionContext<'_>,
    request: &mut SingleStepExecutionRequest<'_>,
    session_state: &mut SessionState,
    scratch: &mut NativeBatchScratch,
) -> Result<SingleStepExecutionResult, ExecutionError> {
    let packed = pack_stage_contract(context.contract);
    let sys_ctx = sys::SingleStepContextRecord {
        sequence_id: context.sequence_id,
        role: stage_role_to_sys(context.role),
        has_contract: packed.has_contract,
        contract: packed.record,
        profile_kind: execution_profile_kind_to_sys(context.profile.kind),
        auxiliary_offset: context.profile.auxiliary_offset,
    };

    let guard = ScratchStagingGuard { scratch };

    let input_payload = request.activation_input.as_ref().map_or(&[][..], |req| req.input_payload);
    let activation_input = match request.activation_input.as_ref() {
        Some(req) => sys::ActivationInputValidationRecord {
            has_boundary: req.boundary.is_some(),
            boundary: req.boundary.map(activation_boundary_to_sys).unwrap_or_default(),
            is_source_stage: req.is_source_stage,
            stage_layer_start: req.stage_layer_start,
            expected_token_count: req.expected_token_count,
            expected_sequence_count: req.expected_sequence_count,
            has_input_desc: req.input_desc.is_some(),
            input_desc: req.input_desc.map(activation_frame_desc_to_sys).unwrap_or_default(),
        },
        None => sys::ActivationInputValidationRecord::default(),
    };

    let activation_output = if let Some(req) = request.activation_output.as_ref() {
        let idx = guard.scratch.push_output_plan(req);
        guard.scratch.output_plans[idx]
    } else {
        sys::OutputFramePlanRecord::default()
    };

    let sys_req = sys::SingleStepRequestRecord {
        kind: single_step_kind_to_sys(request.kind),
        request_logits: request.request_logits,
        want_predicted_token: request.want_predicted_token,
        requested_mtp_draft_tokens: request.requested_mtp_draft_tokens,
        has_top_logprobs: request.top_logprobs.is_some(),
        top_logprobs: request.top_logprobs.unwrap_or(0),
        record_signal: request.record_signal,
        has_activation_input: request.activation_input.is_some(),
        activation_input,
        has_activation_output: request.activation_output.is_some(),
        activation_output,
    };

    let sampler_ptr = request.sampler.as_mut().map_or(std::ptr::null_mut(), |s| s.as_sys_mut_ptr());

    // Split disjoint fields of `guard.scratch` so slices can borrow simultaneously
    // with `guard.scratch.handle.pin_mut()`.
    let NativeBatchScratch {
        ref mut handle,
        ref boundaries,
        ref frame_descs,
        ref resolved_parts,
        ref pending_optional_parts,
        ..
    } = *guard.scratch;

    // SAFETY: Caller guarantees `context.model` and `context.ctx` are null or
    // valid native handles; `sampler_ptr`, `session_state`, and `handle` point
    // to exclusively borrowed native handles for the duration of this call.
    let res = unsafe {
        sys::execute_single_step(
            context.model.cast::<sys::BorrowedLlamaModel>(),
            context.ctx.cast::<sys::BorrowedLlamaContext>(),
            &sys_ctx,
            &packed.strings,
            &packed.aux,
            context.resident_tensor_names,
            context.realized_parameters,
            &sys_req,
            tokens_as_native(request.tokens),
            request.positions,
            input_payload,
            boundaries,
            frame_descs,
            resolved_parts,
            pending_optional_parts,
            sampler_ptr,
            session_state.handle_mut(),
            handle.pin_mut(),
        )
    };
    drop(guard);

    execution_result(res.status, res.plan_error, res.error)?;
    Ok(SingleStepExecutionResult {
        plan: SingleStepPlan {
            token_count: res.plan.token_count,
            input_source: input_source_from_sys(res.plan.input_source),
            phase_hint: phase_hint_from_sys(res.plan.phase_hint),
            request_logits: res.plan.request_logits,
            sample_output_token: res.plan.sample_output_token,
            emits_activation_frame: res.plan.emits_activation_frame,
            mtp_draft_tokens: res.plan.mtp_draft_tokens,
            output_frame: res.plan.has_output_frame.then(|| activation_frame_desc_from_sys(res.plan.output_frame)),
        },
        predicted_token: res.has_predicted_token.then_some(Token(res.predicted_token)),
        logprobs: res.has_logprobs.then(|| session_logprobs_from_sys(res.logprobs)),
        signal: res.has_signal.then(|| token_signal_from_sys(res.signal)),
        output_frame: res.has_output_frame.then(|| activation_frame_desc_from_sys(res.output_frame)),
        output_payload: res.output_payload,
    })
}

/// Executes a legacy single-token-per-lane decode batch, writing results into
/// `out` and preserving `out`'s heap capacity.
///
/// # Safety
/// `target.model` and `target.ctx` must either be null (rejected cleanly) or
/// point to valid `llama_model` and `llama_context` instances for the duration
/// of the call.
pub unsafe fn execute_legacy_decode_batch_into(
    target: &LegacyBatchExecutionTarget,
    lanes: &mut [NativeBatchLane<'_>],
    scratch: &mut NativeBatchScratch,
    out: &mut Vec<LegacyBatchLaneResult>,
) -> Result<(), ExecutionError> {
    out.clear();
    let guard = ScratchStagingGuard { scratch };
    guard.scratch.lanes.reserve(lanes.len().saturating_sub(guard.scratch.lanes.capacity()));
    for lane in lanes.iter_mut() {
        guard.scratch.lanes.push(sys::execution_ffi::BorrowedNativeBatchLane {
            session_handle_id: lane.session_handle_id,
            context_id: lane.context_id,
            stage_model_id: lane.stage_model_id,
            sequence_id: lane.sequence_id,
            token_id: lane.token_id.0,
            has_top_logprobs: lane.top_logprobs.is_some(),
            top_logprobs: lane.top_logprobs.unwrap_or(0),
            record_signal: lane.record_signal,
            session_state: lane.session_state.as_sys_mut_ptr(),
            sampler: lane.sampler.as_sys_mut_ptr(),
        });
    }

    let sys_target = sys::LegacyBatchTargetRecord {
        role: stage_role_to_sys(target.role),
        expected_context_id: target.expected_context_id,
        expected_stage_model_id: target.expected_stage_model_id,
        sample_threads: target.sample_threads.get(),
    };

    let NativeBatchScratch { ref mut handle, lanes: ref sys_lanes, .. } = *guard.scratch;
    // SAFETY: Caller guarantees `target.model` and `target.ctx` are null or
    // valid native handles; every lane exclusively borrows its `SessionState`
    // and `ChatSampler` for this synchronous call.
    let res = unsafe {
        sys::execute_legacy_decode_batch(
            target.model.cast::<sys::BorrowedLlamaModel>(),
            target.ctx.cast::<sys::BorrowedLlamaContext>(),
            &sys_target,
            sys_lanes,
            handle.pin_mut(),
        )
    };
    drop(guard);

    execution_result(res.status, res.plan_error, res.error)?;
    out.reserve(res.results.len());
    out.extend(res.results.into_iter().map(|entry| LegacyBatchLaneResult {
        predicted_token: Token(entry.predicted_token),
        logprobs: entry.has_logprobs.then(|| session_logprobs_from_sys(entry.logprobs)),
        signal: entry.has_signal.then(|| token_signal_from_sys(entry.signal)),
    }));
    Ok(())
}

/// Executes a legacy single-token-per-lane decode batch.
///
/// # Safety
/// `target.model` and `target.ctx` must either be null (rejected cleanly) or
/// point to valid `llama_model` and `llama_context` instances for the duration
/// of the call.
pub unsafe fn execute_legacy_decode_batch(
    target: &LegacyBatchExecutionTarget,
    lanes: &mut [NativeBatchLane<'_>],
    scratch: &mut NativeBatchScratch,
) -> Result<Vec<LegacyBatchLaneResult>, ExecutionError> {
    let mut out = Vec::with_capacity(lanes.len());
    // SAFETY: Same invariants as `execute_legacy_decode_batch_into`.
    unsafe { execute_legacy_decode_batch_into(target, lanes, scratch, &mut out)? };
    Ok(out)
}

/// Plans and executes a heterogeneous multi-sequence batch iteration across
/// prefill, decode, causal readout, and stage activation inputs/outputs.
///
/// # Safety
/// `target.model` and `target.ctx` must either be null (rejected cleanly) or
/// point to valid `llama_model` and `llama_context` instances for the duration
/// of the call.
pub unsafe fn execute_batch_iteration(
    target: &BatchExecutionTarget<'_>,
    items: &mut [NativeIterationItem<'_>],
    scratch: &mut NativeBatchScratch,
) -> Result<BatchIterationResult, ExecutionError> {
    let guard = ScratchStagingGuard { scratch };

    let input_boundary_index = target.input_boundary.map(|b| guard.scratch.push_boundary(b));
    let output_boundary_index = target.output_boundary.map(|b| guard.scratch.push_boundary(b));

    guard.scratch.items.reserve(items.len().saturating_sub(guard.scratch.items.capacity()));
    for item in items.iter_mut() {
        let input_desc_index = item.input_desc.map(|d| guard.scratch.push_frame_desc(d));
        let output_plan_index = item.output_plan.as_ref().map(|p| guard.scratch.push_output_plan(p));

        let (readout_tokens_ptr, readout_tokens_len, readout_output_capacity, readout_scores_ptr, readout_scores_len) =
            match item.readout.as_mut() {
                Some(r) => (
                    tokens_as_native(r.token_ids).as_ptr(),
                    r.token_ids.len(),
                    r.output_capacity,
                    r.scores.as_mut_ptr(),
                    r.scores.len(),
                ),
                None => (std::ptr::null(), 0, 0, std::ptr::null_mut(), 0),
            };

        guard.scratch.items.push(sys::execution_ffi::BorrowedNativeIterationItem {
            session_handle_id: item.session_handle_id,
            context_id: item.context_id,
            stage_model_id: item.stage_model_id,
            sequence_id: item.sequence_id,
            tokens_ptr: tokens_as_native(item.tokens).as_ptr(),
            tokens_len: item.tokens.len(),
            positions_ptr: item.positions.as_ptr(),
            positions_len: item.positions.len(),
            sample_last: item.sample_last,
            has_readout: item.readout.is_some(),
            readout_tokens_ptr,
            readout_tokens_len,
            readout_output_capacity,
            readout_scores_ptr,
            readout_scores_len,
            has_top_logprobs: item.top_logprobs.is_some(),
            top_logprobs: item.top_logprobs.unwrap_or(0),
            record_signal: item.record_signal,
            has_input_desc: input_desc_index.is_some(),
            input_desc_index: input_desc_index.unwrap_or(0),
            input_payload_ptr: item.input_payload.as_ptr(),
            input_payload_len: item.input_payload.len(),
            has_output_plan: output_plan_index.is_some(),
            output_plan_index: output_plan_index.unwrap_or(0),
            session_state: item.session_state.as_sys_mut_ptr(),
            sampler: item.sampler.as_mut().map_or(std::ptr::null_mut(), |s| s.as_sys_mut_ptr()),
        });
    }

    let sys_target = sys::BatchExecutionTargetRecord {
        role: stage_role_to_sys(target.role),
        context_id: target.context_id,
        stage_model_id: target.stage_model_id,
        kv_unified: target.kv_unified,
        sample_threads: target.sample_threads.get(),
        has_input_boundary: input_boundary_index.is_some(),
        input_boundary_index: input_boundary_index.unwrap_or(0),
        has_output_boundary: output_boundary_index.is_some(),
        output_boundary_index: output_boundary_index.unwrap_or(0),
    };

    let NativeBatchScratch {
        ref mut handle,
        items: ref sys_items,
        ref boundaries,
        ref frame_descs,
        ref output_plans,
        ref resolved_parts,
        ref pending_optional_parts,
        ..
    } = *guard.scratch;

    // SAFETY: Caller guarantees `target.model` and `target.ctx` are null or
    // valid native handles; every item borrows all slices, `scores`,
    // `session_state`, and optional `sampler` for this synchronous call.
    let res = unsafe {
        sys::execute_batch_iteration(
            target.model.cast::<sys::BorrowedLlamaModel>(),
            target.ctx.cast::<sys::BorrowedLlamaContext>(),
            &sys_target,
            sys_items,
            boundaries,
            frame_descs,
            output_plans,
            resolved_parts,
            pending_optional_parts,
            handle.pin_mut(),
        )
    };
    drop(guard);

    execution_result(res.status, res.plan_error, res.error)?;
    let plan = BatchIterationPlan {
        total_tokens: res.plan.total_tokens,
        token_offsets: res.plan.token_offsets,
        flat_tokens: tokens_from_native(res.plan.flat_tokens),
        flat_positions: res.plan.flat_positions,
        flat_sequence_ids: res.plan.flat_sequence_ids,
        flat_logits_flags: res.plan.flat_logits_flags,
        sampled_request_indices: res.plan.sampled_request_indices,
        sampled_batch_rows: res.plan.sampled_batch_rows,
        readout_request_indices: res.plan.readout_request_indices,
        readout_batch_rows: res.plan.readout_batch_rows,
        retire_backend_sampling_indices: res.plan.retire_backend_sampling_indices,
        planned_outputs: res.plan.planned_outputs.into_iter().map(activation_frame_desc_from_sys).collect(),
        frontier_parts: res
            .plan
            .frontier_parts
            .into_iter()
            .map(|part| BatchFrontierPartPlan {
                identity: part.identity,
                block_spec: activation_block_spec_from_sys(part.block_spec),
                rank: part.rank,
                token_axis: part.token_axis,
                combined_dimensions: part.combined_dimensions,
                byte_strides: part.byte_strides,
                total_payload_bytes: part.total_payload_bytes,
                copy_slices: part
                    .copy_slices
                    .into_iter()
                    .map(|slice| BatchFrontierCopySlice {
                        request_index: slice.request_index,
                        source_offset_bytes: slice.source_offset_bytes,
                        destination_offset_bytes: slice.destination_offset_bytes,
                        copy_bytes: slice.copy_bytes,
                    })
                    .collect(),
                sequence_ids: part.sequence_ids,
                sequence_offsets: part.sequence_offsets,
                sequence_pos_starts: part.sequence_pos_starts,
            })
            .collect(),
    };
    let predicted_tokens = tokens_from_native(res.predicted_tokens);
    let sampled_outcomes = res
        .sampled_outcomes
        .into_iter()
        .map(|item| BatchSampledOutcome {
            request_index: item.request_index,
            predicted_token: Token(item.predicted_token),
            is_eog: item.is_eog,
        })
        .collect();
    let sampled_logprobs =
        res.sampled_logprobs.into_iter().map(|opt| opt.present.then(|| session_logprobs_from_sys(opt.entry))).collect();
    let signals = res.signals.into_iter().map(|opt| opt.present.then(|| token_signal_from_sys(opt.signal))).collect();
    let output_payloads = res.output_payloads.into_iter().map(|p| p.bytes).collect();

    Ok(BatchIterationResult {
        plan,
        sampled_request_indices: res.sampled_request_indices,
        predicted_tokens,
        sampled_outcomes,
        sampled_logprobs,
        signals,
        output_payloads,
    })
}

/// Copies a request's token slice from a batched ggml export tensor into the
/// caller's `destination_payload` buffer.
///
/// # Safety
/// `source_tensor` must either be null (rejected with
/// [`ExecutionErrorKind::InvalidArgument`] or [`ExecutionErrorKind::ExportCopyFailed`])
/// or point to a valid `ggml_tensor` for the duration of the call.
pub unsafe fn copy_batched_export_tensor(
    source_tensor: *const c_void,
    target: &BatchedExportSliceTarget,
    destination_payload: &mut [u8],
) -> Result<ExportSlicePlan, ExecutionError> {
    let sys_target = sys::BatchedExportSliceTargetRecord {
        destination_part: activation_part_desc_to_sys(&target.destination_part),
        batch_total_tokens: target.batch_total_tokens,
        request_token_offset: target.request_token_offset,
        request_token_count: target.request_token_count,
    };
    // SAFETY: Caller guarantees `source_tensor` is null or a valid `ggml_tensor`.
    let res = unsafe {
        sys::copy_batched_export_tensor(
            source_tensor.cast::<sys::BorrowedGgmlTensor>(),
            &sys_target,
            destination_payload,
        )
    };
    execution_result(res.status, res.plan_error, res.error)?;
    Ok(ExportSlicePlan {
        kind: transfer_kind_from_sys(res.kind),
        ops: res
            .ops
            .into_iter()
            .map(|op| ExportSliceOp {
                source_offset_bytes: op.source_offset_bytes,
                destination_offset_bytes: op.destination_offset_bytes,
                row_bytes: op.row_bytes,
                row_count: op.row_count,
                source_row_stride_bytes: op.source_row_stride_bytes,
                destination_row_stride_bytes: op.destination_row_stride_bytes,
            })
            .collect(),
    })
}

/// Metadata attached when reading live context activation exports into an [`ActivationFrameDescriptor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActivationFrameReadoutSpec {
    pub producer_stage_index: i32,
    pub layer_start: i32,
    pub layer_end: i32,
    pub token_count: u32,
    pub sequence_count: u32,
    pub frontier_identity: [u8; 32],
}

/// Reads live activation export tensors from `ctx` into an owned descriptor and packed payload.
///
/// # Safety
///
/// `ctx` must either be null (rejected cleanly) or point to a valid `llama_context` for the
/// duration of the call.
pub unsafe fn read_context_activation_frame(
    ctx: *mut c_void,
    spec: &ActivationFrameReadoutSpec,
) -> Result<Option<(ActivationFrameDescriptor, Vec<u8>)>, ExecutionError> {
    let sys_spec = sys::ActivationFrameReadoutSpecRecord {
        producer_stage_index: spec.producer_stage_index,
        layer_start: spec.layer_start,
        layer_end: spec.layer_end,
        token_count: spec.token_count,
        sequence_count: spec.sequence_count,
        frontier_identity: spec.frontier_identity,
    };
    let res = unsafe { sys::read_context_activation_frame(ctx.cast::<sys::BorrowedLlamaContext>(), &sys_spec) };
    execution_result(res.status, res.plan_error, res.error)?;
    if !res.has_frame {
        return Ok(None);
    }
    Ok(Some((activation_frame_desc_from_sys(res.desc), res.payload)))
}

// --- Conversions ---

fn sampler_kind_to_sys(kind: SamplerKind) -> sys::SamplerKind {
    match kind {
        SamplerKind::Penalties => sys::SamplerKind::Penalties,
        SamplerKind::Dry => sys::SamplerKind::Dry,
        SamplerKind::TopNSigma => sys::SamplerKind::TopNSigma,
        SamplerKind::TopK => sys::SamplerKind::TopK,
        SamplerKind::TypicalP => sys::SamplerKind::TypicalP,
        SamplerKind::TopP => sys::SamplerKind::TopP,
        SamplerKind::MinP => sys::SamplerKind::MinP,
        SamplerKind::Xtc => sys::SamplerKind::Xtc,
        SamplerKind::Temperature => sys::SamplerKind::Temperature,
    }
}

fn mirostat_mode_to_sys(mode: MirostatMode) -> sys::MirostatMode {
    match mode {
        MirostatMode::Disabled => sys::MirostatMode::Disabled,
        MirostatMode::V1 => sys::MirostatMode::V1,
        MirostatMode::V2 => sys::MirostatMode::V2,
    }
}

fn grammar_trigger_kind_to_sys(kind: GrammarTriggerKind) -> sys::GrammarTriggerKind {
    match kind {
        GrammarTriggerKind::Token => sys::GrammarTriggerKind::Token,
        GrammarTriggerKind::Word => sys::GrammarTriggerKind::Word,
        GrammarTriggerKind::Pattern => sys::GrammarTriggerKind::Pattern,
        GrammarTriggerKind::PatternFull => sys::GrammarTriggerKind::PatternFull,
    }
}

fn backend_sampler_status_from_sys(status: sys::BackendSamplerStatus) -> BackendSamplerStatus {
    match status {
        sys::BackendSamplerStatus::Detached => BackendSamplerStatus::Detached,
        sys::BackendSamplerStatus::Attached => BackendSamplerStatus::Attached,
        sys::BackendSamplerStatus::Retired => BackendSamplerStatus::Retired,
        _ => BackendSamplerStatus::Detached,
    }
}

fn reasoning_budget_state_from_sys(state: sys::ReasoningBudgetState) -> ReasoningBudgetState {
    match state {
        sys::ReasoningBudgetState::Idle => ReasoningBudgetState::Idle,
        sys::ReasoningBudgetState::Counting => ReasoningBudgetState::Counting,
        sys::ReasoningBudgetState::Forcing => ReasoningBudgetState::Forcing,
        sys::ReasoningBudgetState::WaitingUtf8 => ReasoningBudgetState::WaitingUtf8,
        sys::ReasoningBudgetState::Done => ReasoningBudgetState::Done,
        _ => ReasoningBudgetState::Idle,
    }
}

pub(crate) fn sampling_policy_to_sys(policy: &SamplingPolicy) -> sys::SamplingPolicyRecord {
    sys::SamplingPolicyRecord {
        enabled: policy.enabled,
        ignore_eos: policy.ignore_eos,
        record_logprobs: policy.record_logprobs,
        indexed_draw: policy.indexed_draw,
        seed: policy.seed,
        top_k: policy.top_k,
        penalty_last_n: policy.penalty_last_n,
        temperature: policy.temperature,
        top_p: policy.top_p,
        presence_penalty: policy.presence_penalty,
        frequency_penalty: policy.frequency_penalty,
        repeat_penalty: policy.repeat_penalty,
        min_p: policy.min_p,
        typical_p: policy.typical_p,
        top_nsigma: policy.top_nsigma,
        dynatemp_range: policy.dynatemp_range,
        dynatemp_exponent: policy.dynatemp_exponent,
        dry_multiplier: policy.dry_multiplier,
        dry_base: policy.dry_base,
        dry_allowed_length: policy.dry_allowed_length,
        dry_penalty_last_n: policy.dry_penalty_last_n,
        xtc_probability: policy.xtc_probability,
        xtc_threshold: policy.xtc_threshold,
        mirostat_mode: mirostat_mode_to_sys(policy.mirostat_mode),
        mirostat_entropy: policy.mirostat_entropy,
        mirostat_learning_rate: policy.mirostat_learning_rate,
        reasoning_budget_tokens: policy.reasoning_budget_tokens,
        top_logprobs: policy.top_logprobs,
        samplers: policy.samplers.iter().copied().map(sampler_kind_to_sys).collect(),
        dry_sequence_breakers: policy.dry_sequence_breakers.clone(),
        logit_bias: policy
            .logit_bias
            .iter()
            .map(|entry| sys::LogitBiasRecord { token: entry.token.0, bias: entry.bias })
            .collect(),
    }
}

fn chat_metadata_to_sys(meta: &ChatSamplingMetadataSpec) -> sys::ChatSamplingMetadataRecord {
    sys::ChatSamplingMetadataRecord {
        grammar: meta.grammar.clone(),
        grammar_root: meta.grammar_root.clone(),
        grammar_lazy: meta.grammar_lazy,
        prefill_grammar: meta.prefill_grammar,
        generation_prompt: meta.generation_prompt.clone(),
        triggers: meta
            .triggers
            .iter()
            .map(|trigger| sys::GrammarTriggerRecord {
                kind: grammar_trigger_kind_to_sys(trigger.kind),
                value: trigger.value.clone(),
                token: trigger.token.0,
            })
            .collect(),
        supports_thinking: meta.supports_thinking,
        thinking_start_tag: meta.thinking_start_tag.clone(),
        thinking_end_tags: meta.thinking_end_tags.clone(),
    }
}

fn chat_sampler_config_to_sys(config: &ChatSamplerConfig) -> sys::ChatSamplerConfigRecord {
    sys::ChatSamplerConfigRecord {
        policy: sampling_policy_to_sys(&config.policy),
        has_chat_metadata: config.chat_metadata.is_some(),
        chat_metadata: config.chat_metadata.as_ref().map(chat_metadata_to_sys).unwrap_or(
            sys::ChatSamplingMetadataRecord {
                grammar: String::new(),
                grammar_root: String::new(),
                grammar_lazy: false,
                prefill_grammar: false,
                generation_prompt: String::new(),
                triggers: Vec::new(),
                supports_thinking: false,
                thinking_start_tag: String::new(),
                thinking_end_tags: Vec::new(),
            },
        ),
        configure_reasoning: config.configure_reasoning,
    }
}

fn chat_sampler_metadata_from_sys(rec: sys::ChatSamplerMetadataRecord) -> ChatSamplerMetadata {
    ChatSamplerMetadata {
        seed: rec.seed,
        enabled: rec.enabled,
        ignore_eos: rec.ignore_eos,
        record_logprobs: rec.record_logprobs,
        top_logprobs: rec.top_logprobs,
        greedy_equivalent: rec.greedy_equivalent,
        has_grammar: rec.has_grammar,
        grammar_lazy: rec.grammar_lazy,
        has_reasoning_budget: rec.has_reasoning_budget,
        reasoning_budget_tokens: rec.reasoning_budget_tokens,
        reasoning_budget_state: reasoning_budget_state_from_sys(rec.reasoning_budget_state),
        has_chat_metadata: rec.has_chat_metadata,
        indexed_draw: rec.indexed_draw,
        argmax_eligible: rec.argmax_eligible,
        backend_status: backend_sampler_status_from_sys(rec.backend_status),
        backend_verifying: rec.backend_verifying,
        backend_row_invalid: rec.backend_row_invalid,
        generated_start: rec.generated_start,
        accepted_count: rec.accepted_count,
        reuse_hit_count: rec.reuse_hit_count,
        argmax_count: rec.argmax_count,
    }
}

fn chat_sampler_result(status: sys::ChatSamplerStatus, message: String) -> Result<(), ChatSamplerError> {
    use sys::ChatSamplerStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::InvalidArgument => ChatSamplerErrorKind::InvalidArgument,
        S::Unsupported => ChatSamplerErrorKind::Unsupported,
        S::InitFailed => ChatSamplerErrorKind::InitFailed,
        S::BackendAttachFailed => ChatSamplerErrorKind::BackendAttachFailed,
        S::SamplingFailed => ChatSamplerErrorKind::SamplingFailed,
        S::Exhausted => ChatSamplerErrorKind::Exhausted,
        S::OutOfMemory => ChatSamplerErrorKind::OutOfMemory,
        _ => ChatSamplerErrorKind::Internal,
    };
    Err(ChatSamplerError { kind, message })
}

fn stage_plan_reject_from_sys(code: sys::StagePlanRejectCode) -> Option<StageExecutionError> {
    use sys::StagePlanRejectCode as P;
    match code {
        P::None => None,
        P::MissingExecutionContract => Some(StageExecutionError::MissingExecutionContract),
        P::UnsupportedContractVersion => Some(StageExecutionError::UnsupportedContractVersion),
        P::ContractStageRangeMismatch => Some(StageExecutionError::ContractStageRangeMismatch),
        P::EmptyParameterName => Some(StageExecutionError::EmptyParameterName),
        P::ParametersNotSortedOrUnique => Some(StageExecutionError::ParametersNotSortedOrUnique),
        P::InvalidAuxiliaryOffset => Some(StageExecutionError::InvalidAuxiliaryOffset),
        P::MissingAuxiliaryProfile => Some(StageExecutionError::MissingAuxiliaryProfile),
        P::MissingEmbeddingProfile => Some(StageExecutionError::MissingEmbeddingProfile),
        P::ResidentSetMismatch => Some(StageExecutionError::ResidentSetMismatch),
        P::RealizedDependencyMismatch => Some(StageExecutionError::RealizedDependencyMismatch),
        P::EmptyRequestBatch => Some(StageExecutionError::EmptyRequestBatch),
        P::EmptyTokenInput => Some(StageExecutionError::EmptyTokenInput),
        P::TokenCountOverflow => Some(StageExecutionError::TokenCountOverflow),
        P::ZeroPosDimensions => Some(StageExecutionError::ZeroPosDimensions),
        P::InvalidStageRole => Some(StageExecutionError::InvalidStageRole),
        P::ActivationInputRequired => Some(StageExecutionError::ActivationInputRequired),
        P::DuplicateLaneSession => Some(StageExecutionError::DuplicateLaneSession),
        P::MismatchedContextOrStage => Some(StageExecutionError::MismatchedContextOrStage),
        P::InvalidPositionSideband => Some(StageExecutionError::InvalidPositionSideband),
        P::PositionOverflow => Some(StageExecutionError::PositionOverflow),
        P::OutputCapacityTooSmall => Some(StageExecutionError::OutputCapacityTooSmall),
        P::CausalReadoutUnsupported => Some(StageExecutionError::CausalReadoutUnsupported),
        P::ReadoutConflictsWithSampling => Some(StageExecutionError::ReadoutConflictsWithSampling),
        P::InvalidReadoutRequest => Some(StageExecutionError::InvalidReadoutRequest),
        P::ReadoutTokenOutOfVocabulary => Some(StageExecutionError::ReadoutTokenOutOfVocabulary),
        P::ExportBatchRequiresUnifiedKv => Some(StageExecutionError::ExportBatchRequiresUnifiedKv),
        P::ExportBatchDisallowedForRecurrentOrHybrid => {
            Some(StageExecutionError::ExportBatchDisallowedForRecurrentOrHybrid)
        }
        P::ExportBatchExceedsUbatch => Some(StageExecutionError::ExportBatchExceedsUbatch),
        P::IncompatibleBatchFrontier => Some(StageExecutionError::IncompatibleBatchFrontier),
        P::InvalidTokenAxis => Some(StageExecutionError::InvalidTokenAxis),
        P::ExportTensorShapeMismatch => Some(StageExecutionError::ExportTensorShapeMismatch),
        P::InvalidActivationLayout => Some(StageExecutionError::InvalidActivationLayout),
        _ => None,
    }
}

fn execution_result(
    status: sys::ExecutionStatus,
    plan_error: sys::StagePlanRejectCode,
    message: String,
) -> Result<(), ExecutionError> {
    use sys::ExecutionStatus as S;
    let kind = match status {
        S::Ok => return Ok(()),
        S::InvalidArgument => ExecutionErrorKind::InvalidArgument,
        S::Unsupported => ExecutionErrorKind::Unsupported,
        S::ResetRequired => ExecutionErrorKind::ResetRequired,
        S::BatchCapacityExceeded => ExecutionErrorKind::BatchCapacityExceeded,
        S::ContractValidationFailed => ExecutionErrorKind::ContractValidationFailed,
        S::PlanRejected => ExecutionErrorKind::PlanRejected,
        S::FrameValidationFailed => ExecutionErrorKind::FrameValidationFailed,
        S::DecodeFailed => ExecutionErrorKind::DecodeFailed,
        S::SamplingFailed => ExecutionErrorKind::SamplingFailed,
        S::ReadoutFailed => ExecutionErrorKind::ReadoutFailed,
        S::LogprobsFailed => ExecutionErrorKind::LogprobsFailed,
        S::SignalFailed => ExecutionErrorKind::SignalFailed,
        S::ExportCopyFailed => ExecutionErrorKind::ExportCopyFailed,
        S::OutOfMemory => ExecutionErrorKind::OutOfMemory,
        _ => ExecutionErrorKind::Internal,
    };
    Err(ExecutionError { kind, plan_error: stage_plan_reject_from_sys(plan_error), message })
}

fn stage_role_to_sys(role: StageExecutionRole) -> sys::StageExecutionRoleRecord {
    sys::StageExecutionRoleRecord {
        stage_range: role.stage_range,
        is_filtered_stage: role.is_filtered_stage,
        is_terminal_stage: role.is_terminal_stage,
        emits_activation_frame: role.emits_activation_frame,
    }
}

fn readout_caps_from_sys(caps: sys::CausalReadoutCapabilitiesRecord) -> CausalReadoutCapabilities {
    CausalReadoutCapabilities {
        has_decoder: caps.has_decoder,
        has_encoder: caps.has_encoder,
        has_causal_attention: caps.has_causal_attention,
        is_diffusion: caps.is_diffusion,
        vocabulary_size: caps.vocabulary_size,
    }
}

fn execution_profile_kind_to_sys(kind: ExecutionProfileKind) -> sys::ExecutionProfileKind {
    match kind {
        ExecutionProfileKind::Decoder => sys::ExecutionProfileKind::Decoder,
        ExecutionProfileKind::DecoderEmbeddings => sys::ExecutionProfileKind::DecoderEmbeddings,
        ExecutionProfileKind::Auxiliary => sys::ExecutionProfileKind::Auxiliary,
    }
}

fn single_step_kind_to_sys(kind: SingleStepKind) -> sys::SingleStepKind {
    match kind {
        SingleStepKind::Prefill => sys::SingleStepKind::Prefill,
        SingleStepKind::Decode => sys::SingleStepKind::Decode,
        SingleStepKind::Verify => sys::SingleStepKind::Verify,
    }
}

fn phase_hint_from_sys(hint: sys::ExecutionPhaseHint) -> ExecutionPhaseHint {
    match hint {
        sys::ExecutionPhaseHint::Prefill => ExecutionPhaseHint::Prefill,
        sys::ExecutionPhaseHint::Decode => ExecutionPhaseHint::Decode,
        _ => ExecutionPhaseHint::Auto,
    }
}

fn input_source_from_sys(src: sys::StageInputSource) -> StageInputSource {
    match src {
        sys::StageInputSource::ActivationFrame => StageInputSource::ActivationFrame,
        _ => StageInputSource::Tokens,
    }
}

fn transfer_kind_from_sys(kind: sys::ExportSliceTransferKind) -> ExportSliceTransferKind {
    match kind {
        sys::ExportSliceTransferKind::Strided2D => ExportSliceTransferKind::Strided2D,
        _ => ExportSliceTransferKind::PackedPlanes,
    }
}

fn activation_block_spec_to_sys(spec: ActivationBlockSpec) -> sys::ActivationBlockSpecRecord {
    sys::ActivationBlockSpecRecord {
        ggml_type_id: spec.ggml_type_id,
        block_size: spec.block_size,
        type_bytes: spec.type_bytes,
    }
}

fn activation_block_spec_from_sys(spec: sys::ActivationBlockSpecRecord) -> ActivationBlockSpec {
    ActivationBlockSpec { ggml_type_id: spec.ggml_type_id, block_size: spec.block_size, type_bytes: spec.type_bytes }
}

fn activation_part_spec_to_sys(part: &ActivationPartSpec) -> sys::ActivationPartSpecRecord {
    sys::ActivationPartSpecRecord {
        identity: part.identity,
        block_spec: activation_block_spec_to_sys(part.block_spec),
        rank: part.rank,
        token_axis: part.token_axis,
        optional: part.optional,
        dimensions: part.dimensions,
    }
}

fn activation_boundary_to_sys(boundary: &ActivationBoundarySpec) -> sys::ActivationBoundaryRecord {
    sys::ActivationBoundaryRecord {
        version: boundary.version,
        frontier_identity: boundary.frontier_identity,
        parts: boundary.parts.iter().map(activation_part_spec_to_sys).collect(),
    }
}

fn activation_part_desc_to_sys(part: &ActivationPartDescriptor) -> sys::ActivationPartDescRecord {
    sys::ActivationPartDescRecord {
        identity: part.identity,
        block_spec: activation_block_spec_to_sys(part.block_spec),
        rank: part.rank,
        token_axis: part.token_axis,
        optional: part.optional,
        dimensions: part.dimensions,
        byte_strides: part.byte_strides,
        payload_offset: part.payload_offset,
        payload_bytes: part.payload_bytes,
    }
}

pub(crate) fn activation_part_desc_from_sys(part: sys::ActivationPartDescRecord) -> ActivationPartDescriptor {
    ActivationPartDescriptor {
        identity: part.identity,
        block_spec: activation_block_spec_from_sys(part.block_spec),
        rank: part.rank,
        token_axis: part.token_axis,
        optional: part.optional,
        dimensions: part.dimensions,
        byte_strides: part.byte_strides,
        payload_offset: part.payload_offset,
        payload_bytes: part.payload_bytes,
    }
}

pub(crate) fn activation_frame_desc_to_sys(desc: &ActivationFrameDescriptor) -> sys::ActivationFrameDescRecord {
    sys::ActivationFrameDescRecord {
        version: desc.version,
        producer_stage_index: desc.producer_stage_index,
        layer_start: desc.layer_start,
        layer_end: desc.layer_end,
        token_count: desc.token_count,
        sequence_count: desc.sequence_count,
        frontier_identity: desc.frontier_identity,
        parts: desc.parts.iter().map(activation_part_desc_to_sys).collect(),
        payload_bytes: desc.payload_bytes,
    }
}

pub(crate) fn activation_frame_desc_from_sys(desc: sys::ActivationFrameDescRecord) -> ActivationFrameDescriptor {
    ActivationFrameDescriptor {
        version: desc.version,
        producer_stage_index: desc.producer_stage_index,
        layer_start: desc.layer_start,
        layer_end: desc.layer_end,
        token_count: desc.token_count,
        sequence_count: desc.sequence_count,
        frontier_identity: desc.frontier_identity,
        parts: desc.parts.into_iter().map(activation_part_desc_from_sys).collect(),
        payload_bytes: desc.payload_bytes,
    }
}

fn activation_resolved_part_to_sys(part: &ActivationResolvedPart) -> sys::ActivationResolvedPartRecord {
    sys::ActivationResolvedPartRecord {
        identity: part.identity,
        block_spec: activation_block_spec_to_sys(part.block_spec),
        token_axis: part.token_axis,
        dimensions: part.dimensions,
    }
}

pub(crate) fn session_logprobs_from_sys(record: sys::SessionTokenLogprobsRecord) -> TokenLogprobs {
    TokenLogprobs {
        token: Token(record.token),
        logprob: record.logprob,
        top: record
            .top
            .into_iter()
            .map(|entry| TokenLogprob { token: Token(entry.token), logprob: entry.logprob })
            .collect(),
    }
}

struct PackedStageContract<'a> {
    has_contract: bool,
    record: sys::StageExecutionContractRecord,
    strings: Vec<&'a str>,
    aux: Vec<sys::StageContractAuxRange>,
}

fn pack_stage_contract<'a>(contract: Option<&'a StageExecutionContract<'a>>) -> PackedStageContract<'a> {
    let Some(contract) = contract else {
        return PackedStageContract {
            has_contract: false,
            record: sys::StageExecutionContractRecord::default(),
            strings: Vec::new(),
            aux: Vec::new(),
        };
    };

    let mut strings = Vec::with_capacity(
        contract.decoder.len()
            + contract.decoder_embeddings.map_or(0, <[&str]>::len)
            + contract.borrowed.map_or(0, <[&str]>::len)
            + contract.auxiliary.iter().map(|aux| aux.parameters.len()).sum::<usize>(),
    );
    let mut aux = Vec::with_capacity(contract.auxiliary.len());

    let decoder_start = strings.len();
    strings.extend_from_slice(contract.decoder);

    let embeddings_start = strings.len();
    let embeddings_len = contract.decoder_embeddings.map_or(0, |slice| {
        strings.extend_from_slice(slice);
        slice.len()
    });

    let borrowed_start = strings.len();
    let borrowed_len = contract.borrowed.map_or(0, |slice| {
        strings.extend_from_slice(slice);
        slice.len()
    });

    for group in contract.auxiliary {
        let start = strings.len();
        strings.extend_from_slice(group.parameters);
        aux.push(sys::StageContractAuxRange { offset: group.offset, start, len: group.parameters.len() });
    }

    PackedStageContract {
        has_contract: true,
        record: sys::StageExecutionContractRecord {
            version: contract.version,
            range: contract.range,
            decoder_start,
            decoder_len: contract.decoder.len(),
            has_decoder_embeddings: contract.decoder_embeddings.is_some(),
            embeddings_start,
            embeddings_len,
            aux_start: 0,
            aux_len: aux.len(),
            has_borrowed: contract.borrowed.is_some(),
            borrowed_start,
            borrowed_len,
        },
        strings,
        aux,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_contract_validation_accepts_sorted_satisfied_dependencies() {
        let contract = StageExecutionContract {
            version: STAGE_EXECUTION_CONTRACT_VERSION,
            range: StageLayerRange { start: 0, end: 4 },
            decoder: &["a.weight", "b.weight"],
            decoder_embeddings: Some(&["tok_embd.weight"]),
            auxiliary: &[StageContractAuxiliarySpec { offset: 0, parameters: &["mtp.weight"] }],
            borrowed: None,
        };
        let inputs = StageDependencyCheckInputs {
            stage_range: StageLayerRange { start: 0, end: 4 },
            contract: Some(&contract),
            profile: ExecutionProfileSelection { kind: ExecutionProfileKind::DecoderEmbeddings, auxiliary_offset: 0 },
            resident_tensor_names: &["a.weight", "b.weight", "mtp.weight", "tok_embd.weight"],
            realized_parameters: &["tok_embd.weight"],
        };
        validate_stage_contract(&inputs).expect("valid decoder-embeddings stage contract should pass");
    }

    #[test]
    fn stage_contract_validation_rejects_unsatisfied_dependencies_and_missing_contract() {
        let missing = validate_stage_contract(&StageDependencyCheckInputs {
            stage_range: StageLayerRange { start: 0, end: 2 },
            contract: None,
            profile: ExecutionProfileSelection::default(),
            resident_tensor_names: &[],
            realized_parameters: &[],
        })
        .expect_err("missing contract must be rejected");
        assert_eq!(missing.kind, ExecutionErrorKind::ContractValidationFailed);
        assert_eq!(missing.plan_error, Some(StageExecutionError::MissingExecutionContract));

        let contract = StageExecutionContract {
            version: STAGE_EXECUTION_CONTRACT_VERSION,
            range: StageLayerRange { start: 0, end: 2 },
            decoder: &["b.weight", "a.weight"],
            decoder_embeddings: None,
            auxiliary: &[],
            borrowed: None,
        };
        let unsorted = validate_stage_contract(&StageDependencyCheckInputs {
            stage_range: StageLayerRange { start: 0, end: 2 },
            contract: Some(&contract),
            profile: ExecutionProfileSelection::default(),
            resident_tensor_names: &["a.weight", "b.weight"],
            realized_parameters: &["a.weight", "b.weight"],
        })
        .expect_err("unsorted parameters must be rejected");
        assert_eq!(unsorted.kind, ExecutionErrorKind::ContractValidationFailed);
        assert_eq!(unsorted.plan_error, Some(StageExecutionError::ParametersNotSortedOrUnique));
    }

    #[test]
    fn ffi_bridge_rejects_null_item_pointers_and_out_of_bounds_indices() {
        let mut scratch = match NativeBatchScratch::new() {
            Ok(s) => s,
            Err(err) => {
                assert_eq!(err.kind, ExecutionErrorKind::Unsupported);
                return;
            }
        };
        let legacy_lane = sys::execution_ffi::BorrowedNativeBatchLane {
            session_handle_id: 1,
            context_id: 1,
            stage_model_id: 1,
            sequence_id: 0,
            token_id: 1,
            has_top_logprobs: false,
            top_logprobs: 0,
            record_signal: false,
            session_state: std::ptr::null_mut(),
            sampler: std::ptr::null_mut(),
        };
        let legacy_res = unsafe {
            sys::execute_legacy_decode_batch(
                std::ptr::null(),
                std::ptr::null_mut(),
                &sys::LegacyBatchTargetRecord {
                    role: stage_role_to_sys(StageExecutionRole::default()),
                    expected_context_id: 1,
                    expected_stage_model_id: 1,
                    sample_threads: 0,
                },
                &[legacy_lane],
                scratch.handle_mut(),
            )
        };
        assert_eq!(legacy_res.status, sys::ExecutionStatus::InvalidArgument);

        let iter_null_state = sys::execution_ffi::BorrowedNativeIterationItem {
            session_handle_id: 1,
            context_id: 1,
            stage_model_id: 1,
            sequence_id: 0,
            tokens_ptr: std::ptr::null(),
            tokens_len: 0,
            positions_ptr: std::ptr::null(),
            positions_len: 0,
            sample_last: false,
            has_readout: false,
            readout_tokens_ptr: std::ptr::null(),
            readout_tokens_len: 0,
            readout_output_capacity: 0,
            readout_scores_ptr: std::ptr::null_mut(),
            readout_scores_len: 0,
            has_top_logprobs: false,
            top_logprobs: 0,
            record_signal: false,
            has_input_desc: false,
            input_desc_index: 0,
            input_payload_ptr: std::ptr::null(),
            input_payload_len: 0,
            has_output_plan: false,
            output_plan_index: 0,
            session_state: std::ptr::null_mut(),
            sampler: std::ptr::null_mut(),
        };
        let null_state_res = unsafe {
            sys::execute_batch_iteration(
                std::ptr::null(),
                std::ptr::null_mut(),
                &sys::BatchExecutionTargetRecord {
                    role: stage_role_to_sys(StageExecutionRole::default()),
                    context_id: 1,
                    stage_model_id: 1,
                    kv_unified: true,
                    sample_threads: 0,
                    has_input_boundary: false,
                    input_boundary_index: 0,
                    has_output_boundary: false,
                    output_boundary_index: 0,
                },
                &[iter_null_state],
                &[],
                &[],
                &[],
                &[],
                &[],
                scratch.handle_mut(),
            )
        };
        assert_eq!(null_state_res.status, sys::ExecutionStatus::InvalidArgument);

        let mut state = SessionState::new().expect("new SessionState");
        let mut iter_bad_slice = iter_null_state;
        iter_bad_slice.session_state = state.as_sys_mut_ptr();
        iter_bad_slice.tokens_len = 2;
        let bad_slice_res = unsafe {
            sys::execute_batch_iteration(
                std::ptr::null(),
                std::ptr::null_mut(),
                &sys::BatchExecutionTargetRecord {
                    role: stage_role_to_sys(StageExecutionRole::default()),
                    context_id: 1,
                    stage_model_id: 1,
                    kv_unified: true,
                    sample_threads: 0,
                    has_input_boundary: false,
                    input_boundary_index: 0,
                    has_output_boundary: false,
                    output_boundary_index: 0,
                },
                &[iter_bad_slice],
                &[],
                &[],
                &[],
                &[],
                &[],
                scratch.handle_mut(),
            )
        };
        assert_eq!(bad_slice_res.status, sys::ExecutionStatus::InvalidArgument);

        let bad_boundary_res = unsafe {
            sys::execute_batch_iteration(
                std::ptr::null(),
                std::ptr::null_mut(),
                &sys::BatchExecutionTargetRecord {
                    role: stage_role_to_sys(StageExecutionRole::default()),
                    context_id: 1,
                    stage_model_id: 1,
                    kv_unified: true,
                    sample_threads: 0,
                    has_input_boundary: true,
                    input_boundary_index: 0,
                    has_output_boundary: false,
                    output_boundary_index: 0,
                },
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                scratch.handle_mut(),
            )
        };
        assert_eq!(bad_boundary_res.status, sys::ExecutionStatus::InvalidArgument);
    }
}
