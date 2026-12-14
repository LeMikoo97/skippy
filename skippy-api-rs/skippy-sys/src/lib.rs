//! Raw cxx bindings to skippy_api's llama.cpp backend.
//!
//! Everything crosses the boundary by value or by borrowed slice; every
//! fallible call returns a status, never an exception or a panic. The safe
//! API is the `skippy` crate; use this crate directly only to build another.
//!
//! Ownership:
//!   `Bridge`           owns the native runtime and every model and session in it
//!   `Model`/`Session`  tokens minted by the runtime; they own nothing and must be
//!                      handed back to `unload_model`/`release_session` or they
//!                      stop resolving when the `Bridge` drops
//!   `AsrModel`         a Whisper model outside the runtime: immutable once open,
//!                      owning its own native context, `Send` and `Sync`

#[cxx::bridge(namespace = "skippy::ffi")]
pub mod ffi {
    /// `skippy::RuntimeError` plus `Ok`, and `InternalError` for anything that
    /// tried to unwind across the boundary.
    #[repr(u8)]
    #[derive(Debug, Hash)]
    enum RuntimeStatus {
        Ok,
        InvalidModel,
        InvalidSession,
        ModelInUse,
        AllocationFailed,
        LoadFailed,
        SessionCreationFailed,
        UnsupportedConfiguration,
        CapacityExceeded,
        InvalidBackendResult,
        InternalError,
    }

    /// `skippy::WorkloadError` plus `Ok` and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Hash)]
    enum WorkloadStatus {
        Ok,
        InvalidSession,
        UnsupportedWorkload,
        UnsupportedClassifierCount,
        EmptyInput,
        TooManyTokens,
        TooManySequences,
        TokenizationFailed,
        NoEmbeddingDimensions,
        OutputTooSmall,
        AllocationFailed,
        DecodeFailed,
        EncodeFailed,
        NoDecoderStartToken,
        NoOutput,
        DimensionMismatch,
        InternalError,
    }

    #[repr(i8)]
    #[derive(Debug, Hash)]
    enum WorkloadKind {
        CausalGeneration,
        Embedding,
        Rerank,
        EncoderDecoder,
    }

    /// Mirrors `llama_pooling_type`. In `WorkloadInfo::embedding_pooling`,
    /// `Unspecified` means the context cannot embed.
    #[repr(i8)]
    #[derive(Debug, Hash)]
    enum NativePooling {
        Unspecified = -1,
        None = 0,
        Mean = 1,
        Cls = 2,
        Last = 3,
        Rank = 4,
    }

    /// Longest single input, in tokens, and how many inputs one batch call may
    /// decode together. A batch session's context holds sequences x max_tokens.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct SessionConfig {
        max_tokens: u32,
        sequences: u32,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct WorkloadInfo {
        kind: WorkloadKind,
        pooling: NativePooling,
        embedding_pooling: NativePooling,
        output_dimensions: usize,
        classifier_outputs: usize,
        has_encoder: bool,
        has_decoder: bool,
    }

    /// `model` is null unless `status` is `Ok`. `error` is the loader's own
    /// reason when `status` is `LoadFailed`, empty otherwise.
    struct ModelResult {
        status: RuntimeStatus,
        model: UniquePtr<Model>,
        error: String,
    }

    /// `session` is null unless `status` is `Ok`.
    struct SessionResult {
        status: RuntimeStatus,
        session: UniquePtr<Session>,
    }

    #[derive(Debug, Clone, Copy)]
    struct WorkloadResult {
        status: RuntimeStatus,
        info: WorkloadInfo,
    }

    /// `dimensions` is the model's width on `Ok` and on `OutputTooSmall`.
    #[derive(Debug, Clone)]
    struct EmbedResult {
        status: WorkloadStatus,
        dimensions: usize,
        /// The backend's failure text on a native DecodeFailed; empty otherwise.
        error: String,
    }

    /// plan_stages result: failure is the envelope's, never an entry's.
    #[derive(Debug)]
    struct PlanStagesResult {
        ok: bool,
        error: String,
        stages: Vec<StagePlanInfo>,
    }

    /// One stage of a split model.
    #[derive(Debug)]
    struct StagePlanInfo {
        /// Position in the native chain, also used for producer provenance.
        stage_index: i32,
        layer_start: i32,
        layer_end: i32,
        /// Hex-encoded: the contract is opaque bytes, not text.
        execution_contract_hex: String,
        /// Hex-encoded: the planner's resident entries are 32-byte identities.
        resident_identity_hex: Vec<String>,
        /// Hex-encoded: an activation identity is a 32-byte tag.
        import_identity_hex: Vec<String>,
        import_binding_hex: Vec<String>,
        export_identity_hex: Vec<String>,
        export_binding_hex: Vec<String>,
        /// Hex-encoded identities of the slice this stage is.
        profile_id_hex: String,
        graph_identity_hex: String,
        profile_identity_hex: String,
        slice_identity_hex: String,
        source_snapshot_hex: String,
        graph_configuration_hex: String,
        backend_hex: String,
        request_identity_hex: Vec<String>,
        request_binding_hex: Vec<String>,
        frontier_values: usize,
        state_effects: usize,
        written_state_effects: usize,
        recurrent_state: bool,
    }

    /// Model families the facade names explicitly.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    enum ModelFamily {
        Unknown = 0,
        Llama = 1,
        Qwen = 2,
        Mistral = 3,
        Gemma = 4,
        Phi = 5,
        Bert = 6,
        Mamba = 7,
        Rwkv = 8,
        T5 = 9,
    }

    /// A stage opened as its own model.
    struct ChainResult {
        ok: bool,
        error: String,
        chain: UniquePtr<StageChainHandle>,
    }

    struct ChainRunResult {
        ok: bool,
        error: String,
        has_frame: bool,
        frame: Vec<u8>,
    }

    struct StagedModelResult {
        ok: bool,
        error: String,
        /// Null unless `ok`.
        model: UniquePtr<StagedModel>,
    }

    /// A session on a stage.
    struct StagedSessionResult {
        ok: bool,
        error: String,
        /// Null unless `ok`.
        session: UniquePtr<StagedSession>,
    }

    /// One embedding from a staged session.
    #[derive(Debug)]
    struct StagedEmbedResult {
        ok: bool,
        error: String,
        dimensions: usize,
    }

    /// Selected log-probability readout from a staged session (patch 0011).
    #[derive(Debug)]
    struct ReadoutResult {
        ok: bool,
        error: String,
        status: i32,
        scores: Vec<f32>,
    }

    /// Outcome of validating a stage chain.
    #[derive(Debug)]
    struct ChainValidation {
        ok: bool,
        error: String,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StagedTristateOverride {
        Auto = 0,
        ForceFalse = 1,
        ForceTrue = 2,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StagedModelLoadMode {
        RuntimeSlice = 0,
        LayerPackage = 1,
        ArtifactSlice = 2,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StagedMtpSourceMode {
        Disabled = 0,
        Integrated = 1,
        External = 2,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StagedModelSplitMode {
        Auto = 0,
        None = 1,
        Layer = 2,
        Row = 3,
        Tensor = 4,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct SkippyAbiVersionRecord {
        major: u32,
        minor: u32,
        patch: u32,
    }

    #[derive(Debug, Clone)]
    struct StagedOpResult {
        ok: bool,
        status: i32,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct StagedOpenConfigRecord {
        stage_index: i32,
        layer_start: i32,
        layer_end: i32,
        ctx_size: u32,
        lane_count: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_threads: i32,
        n_threads_batch: i32,
        n_gpu_layers: i32,
        has_mmap: bool,
        mmap: bool,
        mlock: bool,
        disable_repack: bool,
        direct_io: bool,
        check_tensors: bool,
        no_host_buffer: bool,
        cache_type_k: i32,
        cache_type_v: i32,
        flash_attn_type: i32,
        load_mode: StagedModelLoadMode,
        mtp_source: StagedMtpSourceMode,
        selected_backend_device: String,
        has_main_gpu: bool,
        main_gpu: i32,
        split_mode: StagedModelSplitMode,
        glm_dsa_policy_profile: u32,
        glm_dsa_policy_flags: u32,
        glm_dsa_short_prefill_max_tokens: u32,
        glm_dsa_direct_sparse_decode_max_top_k: u32,
        glm_dsa_dense_sparse_mask_max_bytes: u64,
        glm_dsa_compact_flash_min_kv: u32,
        kv_offload: StagedTristateOverride,
        kv_unified: StagedTristateOverride,
        swa_full: StagedTristateOverride,
        kv_pool_tokens: u32,
        kv_lazy_clear: StagedTristateOverride,
        kv_release_pages: StagedTristateOverride,
        kv_row_attention: StagedTristateOverride,
        op_offload: StagedTristateOverride,
        host_expert_start: i32,
        host_expert_end: i32,
        recurrent_rollback_tokens: u32,
        n_rs_resident: u32,
        execution_contract: String,
        resident_identities: Vec<String>,
        import_identities: Vec<String>,
        import_bindings: Vec<String>,
        export_identities: Vec<String>,
        export_bindings: Vec<String>,
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
    struct ActivationBoundaryDescRecord {
        version: u32,
        frontier_identity: [u8; 32],
        parts: Vec<ActivationPartDescRecord>,
    }

    #[derive(Debug, Clone)]
    struct StagedBoundaryResult {
        ok: bool,
        has_boundary: bool,
        error: String,
        boundary: ActivationBoundaryDescRecord,
    }

    struct StagedModelStateFlagsResult {
        present: bool,
        is_recurrent: bool,
        is_hybrid: bool,
        is_diffusion: bool,
    }

    struct StagedMetaValResult {
        found: bool,
        value: String,
    }

    #[derive(Debug, Clone)]
    struct ChatTemplateJsonRequestRecord {
        messages_json: String,
        has_tools_json: bool,
        tools_json: String,
        has_tool_choice_json: bool,
        tool_choice_json: String,
        add_assistant: bool,
        has_enable_thinking: bool,
        enable_thinking: bool,
        parallel_tool_calls: bool,
        has_reasoning_format_name: bool,
        reasoning_format_name: String,
        has_chat_template_kwargs_json: bool,
        chat_template_kwargs_json: String,
        has_chat_template: bool,
        chat_template: String,
        use_jinja: bool,
        has_grammar: bool,
        grammar: String,
        has_json_schema: bool,
        json_schema: String,
        skip_chat_parsing: bool,
    }

    #[derive(Debug, Clone)]
    struct ChatTemplateJsonResult {
        ok: bool,
        status: i32,
        prompt: String,
        metadata_json: String,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct ChatParseJsonResult {
        ok: bool,
        status: i32,
        message_json: String,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct RerankBatchResult {
        status: WorkloadStatus,
        /// The backend's failure text on a native DecodeFailed; empty otherwise.
        error: String,
    }

    #[derive(Debug, Clone)]
    struct RerankResult {
        status: WorkloadStatus,
        score: f32,
        token_count: usize,
        /// The backend's failure text on a native DecodeFailed; empty otherwise.
        error: String,
    }

    #[derive(Debug, Clone)]
    struct EncodeResult {
        status: WorkloadStatus,
        decoder_start: i32,
        /// The backend's failure text on a native EncodeFailed; empty otherwise.
        error: String,
    }

    /// `skippy::AsrErrorKind` plus `Ok`. The barrier's out-of-memory arm reads as
    /// `RuntimeError` with no text: out of memory is a code, never text.
    #[repr(u8)]
    #[derive(Debug, Hash)]
    enum AsrStatus {
        Ok,
        Unsupported,
        InvalidArgument,
        ModelError,
        Cancelled,
        RuntimeError,
    }

    /// Shape and weight memory of an opened ASR model; re-exported by `skippy`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct AsrModelInfo {
        /// False for English-only (`.en`) Whisper models.
        multilingual: bool,
        vocab_size: u32,
        audio_layer_count: u32,
        text_layer_count: u32,
        mel_count: u32,
        /// Size of the model file, which is almost all tensor data.
        weights_bytes: u64,
        /// Weights live on a non-CPU device.
        on_accelerator: bool,
    }

    /// Options for one transcription; re-exported by `skippy` as `TranscribeOptions`.
    #[derive(Debug, Clone, Default, PartialEq)]
    struct AsrTranscribeOptions {
        /// ISO 639-1 code such as "en"; empty detects the language.
        language: String,
        /// Translate the speech into English instead of transcribing it.
        translate: bool,
        /// Text that conditions the first window, such as expected vocabulary.
        prompt: String,
        /// `0.0` decodes greedily; above it samples, with fallback on low confidence.
        temperature: f32,
        /// CPU threads for the parts that run on the CPU; `0` picks at most four, and
        /// every count is clamped to the hardware.
        n_threads: i32,
    }

    /// One timed segment of a transcription; re-exported by `skippy`.
    #[derive(Debug, Clone, PartialEq)]
    struct TranscriptSegment {
        start_ms: i64,
        end_ms: i64,
        text: String,
        /// Probability that the segment holds no speech.
        no_speech_prob: f32,
    }

    /// `samples` is empty unless `status` is `Ok`.
    #[derive(Debug, Clone)]
    struct AsrDecodeResult {
        status: AsrStatus,
        samples: Vec<f32>,
        /// The native explanation on every failure; empty when out of memory.
        error: String,
    }

    struct AsrModelResult {
        status: AsrStatus,
        /// Null unless `status` is `Ok`.
        model: UniquePtr<AsrModel>,
        /// The native explanation on every failure; empty when out of memory.
        error: String,
    }

    #[derive(Debug, Clone)]
    struct AsrTranscribeResult {
        status: AsrStatus,
        segments: Vec<TranscriptSegment>,
        /// ISO 639-1 code of the spoken language; empty when it is unknown.
        language: String,
        duration_seconds: f64,
        /// The native explanation on every failure; empty when out of memory.
        error: String,
    }

    /// `skippy::ClefErrorCode` plus `Ok`, `Unsupported`, `AllocationFailed`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ClefStatus {
        Ok,
        Unsupported,
        InvalidArgument,
        ModelError,
        ContextOverflow,
        RuntimeError,
        AllocationFailed,
        InternalError,
    }

    /// Mirrors `skippy::ClefOrder` / `enum llama_decision_order`.
    #[repr(i32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ClefOrder {
        None = 0,
        QuestionNoul = 1,
        QuestionChoice = 2,
        QuestionScore = 3,
        Option = 4,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct ClefMetadataEntry {
        key: String,
        value: String,
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    struct ClefModelInfo {
        context_tokens: u32,
        embedding_size: u32,
        layer_count: u32,
        vocab_size: u32,
        parameter_count: u64,
        model_bytes: u64,
        decision_type: String,
        decision_metadata: Vec<ClefMetadataEntry>,
    }

    struct ClefModelResult {
        status: ClefStatus,
        /// Null unless `status` is `Ok`.
        model: UniquePtr<ClefModel>,
        info: ClefModelInfo,
        /// The native explanation on every failure; empty when out of memory.
        error: String,
    }

    #[derive(Debug, Clone)]
    struct ClefPlanResult {
        status: ClefStatus,
        tokens: Vec<i32>,
        orders: Vec<ClefOrder>,
        option_count: usize,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct ClefReadResult {
        status: ClefStatus,
        scores: Vec<f32>,
        error: String,
    }

    /// `skippy::NgramError` plus `Ok`, `AllocationFailed`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Hash)]
    enum NgramStatus {
        Ok,
        InvalidWindow,
        HistoryOverflow,
        AllocationFailed,
        InternalError,
    }

    struct NgramCacheResult {
        status: NgramStatus,
        /// Null unless `status` is `Ok`.
        cache: UniquePtr<NgramCacheHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct NgramOpResult {
        status: NgramStatus,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct NgramDraftResult {
        status: NgramStatus,
        tokens: Vec<i32>,
        error: String,
    }

    /// Mirrors `skippy::llama::BackendDeviceType`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum BackendDeviceType {
        Cpu = 0,
        Gpu = 1,
        IntegratedGpu = 2,
        Accelerator = 3,
        Meta = 4,
    }

    #[repr(u8)]
    #[derive(Debug, Hash)]
    enum DeviceStatus {
        Ok,
        Unsupported,
        AllocationFailed,
        InternalError,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct BackendDeviceInfo {
        name: String,
        has_description: bool,
        description: String,
        has_device_id: bool,
        device_id: String,
        memory_free: u64,
        memory_total: u64,
        device_type: BackendDeviceType,
        caps: u64,
    }

    #[derive(Debug, Clone)]
    struct BackendDevicesResult {
        status: DeviceStatus,
        devices: Vec<BackendDeviceInfo>,
        error: String,
    }

    /// `skippy::LogprobError` plus `Ok`, `Unsupported`, `AllocationFailed`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Hash)]
    enum LogprobStatus {
        Ok,
        Unsupported,
        EmptyLogits,
        TokenOutOfRange,
        TopCountTooLarge,
        NonFiniteLogits,
        AllocationFailed,
        InternalError,
    }

    /// One alternative token and its log probability.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct TokenLogprobEntry {
        token: i32,
        logprob: f32,
    }

    /// Per-token log probabilities over one raw logits row.
    #[derive(Debug, Clone)]
    struct TokenLogprobsResult {
        status: LogprobStatus,
        token: i32,
        logprob: f32,
        top: Vec<TokenLogprobEntry>,
        error: String,
    }

    /// `skippy::SignalError` plus `Ok`, `Unsupported`, `AllocationFailed`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum SignalStatus {
        Ok,
        Unsupported,
        EmptyLogits,
        NonFiniteLogits,
        ZeroWindowSize,
        EmptyHistory,
        AllocationFailed,
        InternalError,
    }

    /// Per-token distribution signal record across the cxx boundary.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    struct TokenSignalRecord {
        entropy: f32,
        top_logprob: f32,
        second_logprob: f32,
        margin: f32,
        top_token: i32,
        second_token: i32,
    }

    /// Aggregated generation signal summary over a recent window across the cxx boundary.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    struct GenerationSignalWindowRecord {
        token_count: u32,
        mean_entropy: f32,
        max_entropy: f32,
        mean_margin: f32,
        min_margin: f32,
        high_entropy_count: u32,
        repetition_count: u32,
    }

    #[derive(Debug, Clone)]
    struct TokenSignalResult {
        status: SignalStatus,
        signal: TokenSignalRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct SignalWindowResult {
        status: SignalStatus,
        window: GenerationSignalWindowRecord,
        error: String,
    }

    /// `skippy::VocabErrorCode` plus `Ok` and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum VocabStatus {
        Ok,
        InvalidArgument,
        RuntimeError,
        Unsupported,
        InternalError,
    }

    #[derive(Debug, Clone)]
    struct VocabTokenizeResult {
        status: VocabStatus,
        exceeded_limit: bool,
        tokens: Vec<i32>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VocabDetokenizeResult {
        status: VocabStatus,
        bytes: Vec<u8>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VocabBoolResult {
        status: VocabStatus,
        value: bool,
        error: String,
    }

    /// Mirrors `skippy::PackageTensorRole`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum PackageTensorRole {
        Unknown = 0,
        Metadata = 1,
        Embedding = 2,
        Layer = 3,
        FinalNorm = 4,
        Output = 5,
    }

    /// `skippy::PackageErrorCode` plus `Ok`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum PackageStatus {
        Ok,
        InvalidArgument,
        ModelError,
        IoError,
        Unsupported,
        InternalError,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct PackageTensorInfo {
        name: String,
        has_layer_index: bool,
        layer_index: u32,
        role: PackageTensorRole,
        ggml_type: u32,
        byte_size: u64,
        element_count: u64,
    }

    struct ModelPackageOpenResult {
        status: PackageStatus,
        /// Null unless `status` is `Ok`.
        info: UniquePtr<ModelPackageInfo>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct ModelPackageTensorResult {
        status: PackageStatus,
        tensor: PackageTensorInfo,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct PackageWriteResult {
        status: PackageStatus,
        error: String,
    }

    /// `skippy::LayaErrorCode` plus `Ok`, `AllocationFailed`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum LayaStatus {
        Ok,
        Unsupported,
        InvalidArgument,
        ModelError,
        RuntimeError,
        AllocationFailed,
        InternalError,
    }

    /// Mirrors `skippy::LayaQuestionType`.
    #[repr(i32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum LayaQuestionType {
        Choice = 0,
        Score = 1,
        Noul = 2,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    struct LayaModelInfo {
        max_len: i32,
        head_max_len: i32,
        max_markers: i32,
        action_classes: i32,
        cls_token_id: i32,
        sep_token_id: i32,
        mask_token_id: i32,
        embedding_size: i32,
        layer_count: i32,
        parameter_count: i64,
        temperature: [f32; 3],
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct LayaMemoryInfo {
        weights_bytes: u64,
        compute_bytes: u64,
        host_scratch_bytes: u64,
        on_accelerator: bool,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct LayaSequence {
        token_offset: usize,
        token_count: usize,
        qtype: LayaQuestionType,
        marker_offset: usize,
        marker_count: usize,
    }

    struct LayaModelResult {
        status: LayaStatus,
        /// Null unless `status` is `Ok`.
        model: UniquePtr<LayaModel>,
        info: LayaModelInfo,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct LayaMemoryResult {
        status: LayaStatus,
        memory: LayaMemoryInfo,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct LayaTokenizeResult {
        status: LayaStatus,
        tokens: Vec<i32>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct LayaReadResult {
        status: LayaStatus,
        logits: Vec<f32>,
        act_logits: Vec<f32>,
        error: String,
    }

    /// `skippy::SystemOneErrorCode` plus `Ok` and `AllocationFailed`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum SystemOneStatus {
        Ok,
        Unsupported,
        InvalidArgument,
        ModelError,
        RuntimeError,
        BufferTooSmall,
        AllocationFailed,
        InternalError,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct SystemOneSlot {
        canvas_position: u32,
        label_token_offset: usize,
        label_token_count: usize,
    }

    #[derive(Debug, Clone)]
    struct SystemOneCanvasLengthResult {
        status: SystemOneStatus,
        canvas_length: usize,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct SystemOneReadResult {
        status: SystemOneStatus,
        probabilities: Vec<f32>,
        error: String,
    }

    /// `skippy::llama::BorrowedWorkloadErrorCode` plus `Ok`, `AllocationFailed`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum BorrowedWorkloadStatus {
        Ok,
        Unsupported,
        InvalidArgument,
        ModelError,
        RuntimeError,
        BufferTooSmall,
        AllocationFailed,
        InternalError,
    }

    #[derive(Debug, Clone)]
    struct BorrowedWorkloadInfoResult {
        status: BorrowedWorkloadStatus,
        info: WorkloadInfo,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedEmbedResult {
        status: BorrowedWorkloadStatus,
        dimensions: usize,
        values: Vec<f32>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedEmbedBatchCapacityResult {
        status: BorrowedWorkloadStatus,
        max_inputs: usize,
        max_tokens: usize,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedRerankResult {
        status: BorrowedWorkloadStatus,
        score: f32,
        token_count: usize,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedEncodeResult {
        status: BorrowedWorkloadStatus,
        decoder_start: i32,
        error: String,
    }

    /// Exact package tensor descriptor passed to [`plan_gguf_stages`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StagePlannerTensorInput {
        tensor_id: String,
        native_name: String,
        ggml_type: i32,
        dimensions: Vec<i64>,
        split_no: u32,
        data_offset: u64,
        stored_length: u64,
    }

    /// Guarded execution profile requested from [`plan_gguf_stages`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StagePlannerProfileInput {
        profile_id: String,
        n_tokens: u32,
        n_sequences: u32,
        n_outputs: u32,
        n_recurrent_rollback_sequences: u32,
    }

    /// Metadata-only GGUF stage planner configuration passed to [`plan_gguf_stages`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StagePlannerConfigInput {
        package_id: String,
        shard_paths: Vec<String>,
        tensors: Vec<StagePlannerTensorInput>,
        profiles: Vec<StagePlannerProfileInput>,
        graph_configuration_id: String,
        backend_id: String,
    }

    /// Half-open layer range `[start, end)` to realize.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct StageLayerRange {
        start: i32,
        end: i32,
    }

    #[repr(i32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StageStateKind {
        KvKey = 0,
        KvValue = 1,
        RecurrentConv = 2,
        RecurrentSsm = 3,
        DerivedPersistent = 4,
    }

    #[repr(i32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StageStateAccess {
        Write = 0,
        Read = 1,
    }

    #[repr(i32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StageStateResidency {
        PerStage = 0,
        LayerLocal = 1,
    }

    /// Persistent-state effect emitted for one profile of a realized stage.
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct StageStateEffectRecord {
        identity: String,
        kind: StageStateKind,
        access: StageStateAccess,
        residency: StageStateResidency,
        layer: i32,
        write_ordinal: i64,
    }

    /// Semantic identity and tensor binding of one activation frontier value.
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct StageValueBinding {
        identity: String,
        binding: String,
    }

    /// Activation frontier and realized descriptors for one execution profile of a stage.
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct StageProfileFrontier {
        profile_id: String,
        graph_identity: String,
        profile_identity: String,
        slice_identity: String,
        source_snapshot_identity: String,
        graph_configuration_id: String,
        backend_id: String,
        n_tokens: u32,
        n_sequences: u32,
        n_outputs: u32,
        n_recurrent_rollback_sequences: u32,
        activation_imports: Vec<StageValueBinding>,
        activation_exports: Vec<StageValueBinding>,
        request_inputs: Vec<StageValueBinding>,
        state_effects: Vec<StageStateEffectRecord>,
    }

    /// One materialized stage plan returned by [`plan_gguf_stages`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RealizedStagePlanRecord {
        package_id: String,
        plan_id: String,
        layer_start: i32,
        layer_end: i32,
        layer_count: i32,
        resident_tensor_names: Vec<String>,
        execution_contract: String,
        profiles: Vec<StageProfileFrontier>,
    }

    /// Synchronous batch result returned by [`plan_gguf_stages`].
    #[derive(Debug, Clone)]
    struct StagePlanBatchResult {
        ok: bool,
        status: i32,
        error_message: String,
        plans: Vec<RealizedStagePlanRecord>,
    }

    // --- Tracing ---

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum GpuOpClass {
        Other = 0,
        Attention = 1,
        Matmul = 2,
        Recurrent = 3,
        KvWrite = 4,
        Mixed = 5,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum TracingStatus {
        Ok = 0,
        InvalidTag = 1,
        Unsupported = 2,
        OutOfMemory = 3,
        Internal = 4,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct NativeSpanRecord {
        abi_version: u32,
        id: u64,
        parent: u64,
        name: String,
        detail: String,
        start_unix_ns: i64,
        end_unix_ns: i64,
        value_name: String,
        value: i64,
        name_truncated: bool,
        detail_truncated: bool,
        value_name_truncated: bool,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct GpuCommandTimingRecord {
        abi_version: u32,
        tag: u64,
        backend_name: String,
        context_id: u32,
        compute_index: u32,
        command_index: u32,
        command_count: u32,
        node_count: u32,
        status: i32,
        encode_start_unix_ns: i64,
        encode_end_unix_ns: i64,
        execute_start_unix_ns: i64,
        execute_end_unix_ns: i64,
        op_class: GpuOpClass,
        layer: i32,
        split_by_class: bool,
        attention_kv_cells: u32,
        attention_queries: u32,
        attention_row_list_nodes: u32,
        attention_flash_nodes: u32,
        attention_nodes: u32,
        matmul_nodes: u32,
        recurrent_nodes: u32,
        kv_write_nodes: u32,
        other_nodes: u32,
        attention_bytes: u64,
        matmul_bytes: u64,
        recurrent_bytes: u64,
        kv_write_bytes: u64,
        other_bytes: u64,
        recurrent_states: u32,
        recurrent_states_carried: u32,
    }

    struct TraceCollectorResult {
        status: TracingStatus,
        collector: UniquePtr<TraceCollectorHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct TraceOpResult {
        status: TracingStatus,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct TraceRecordResult {
        status: TracingStatus,
        recorded: bool,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct TraceSpansResult {
        status: TracingStatus,
        spans: Vec<NativeSpanRecord>,
        dropped: u64,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct GpuTimingsResult {
        status: TracingStatus,
        timings: Vec<GpuCommandTimingRecord>,
        dropped: u64,
        error: String,
    }

    // --- Context Logprobs & SessionState ---

    /// `skippy::SessionStateError` plus `Ok`, `TopCountTooLarge`, `OutOfMemory`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum SessionStateStatus {
        Ok,
        NegativePosition,
        PositionOverflow,
        PositionExceedsHistory,
        HistoryLengthMismatch,
        ResetRequired,
        TopCountTooLarge,
        OutOfMemory,
        InternalError,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct SessionVerifyRollbackCounts {
        in_place: u64,
        checkpointed: u64,
    }

    #[derive(Debug, Clone)]
    struct SessionTokenLogprobsRecord {
        token: i32,
        logprob: f32,
        top: Vec<TokenLogprobEntry>,
    }

    struct SessionStateCreateResult {
        status: SessionStateStatus,
        /// Null unless `status` is `Ok`.
        state: UniquePtr<SessionStateHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct SessionStateOpResult {
        status: SessionStateStatus,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct SessionTokenHistoryResult {
        status: SessionStateStatus,
        tokens: Vec<i32>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct SessionSignalsResult {
        status: SessionStateStatus,
        signals: Vec<TokenSignalRecord>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct SessionLogprobsBatchResult {
        status: SessionStateStatus,
        entries: Vec<SessionTokenLogprobsRecord>,
        error: String,
    }

    // --- Context Memory Queries, State & KV Pages ---

    /// `skippy::llama::StateErrorCode` plus `Ok` and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StateStatus {
        Ok,
        InvalidArgument,
        Unsupported,
        BufferTooSmall,
        RuntimeError,
        OutOfMemory,
        InternalError,
    }

    /// Validated `skippy::MemoryCacheCapabilities` flags for a context.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MemoryCacheCapabilitiesRecord {
        raw_bits: u32,
        resident: bool,
        kv_recurrent: bool,
        full_state: bool,
        resident_checkpoint: bool,
        resident_attention: bool,
    }

    /// Validated `skippy::CheckpointPartMask` flags for a context.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct CheckpointPartsRecord {
        raw_bits: u32,
        kv_page: bool,
        recurrent: bool,
    }

    /// Half-open layer range `[layer_start, layer_end)` for state export/import.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedStateRange {
        layer_start: i32,
        layer_end: i32,
    }

    /// Layer and token range for KV page layout and export queries.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedKvPageQuery {
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    }

    /// Sequence and current session position paired to prevent argument swapping.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedKvImportTarget {
        seq_id: i32,
        session_position: i32,
    }

    /// Component geometry and payload bounds within a composite KV page.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedKvPageComponentDesc {
        version: u32,
        role: u32,
        token_start: u64,
        token_count: u64,
        layer_count: u32,
        k_type: u32,
        v_type: u32,
        k_row_bytes: u32,
        v_row_bytes: u32,
        v_element_bytes: u32,
        k_idx_row_bytes: u32,
        payload_offset: u64,
        payload_bytes: u64,
        flags: u64,
    }

    /// Descriptor mirroring `llama_kv_page_desc`.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedKvPageDesc {
        version: u32,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
        layer_count: u32,
        k_type: u32,
        v_type: u32,
        k_row_bytes: u32,
        v_row_bytes: u32,
        v_element_bytes: u32,
        k_idx_row_bytes: u32,
        payload_bytes: u64,
        flags: u64,
        codec: u32,
        component_count: u32,
        components: [BorrowedKvPageComponentDesc; 2],
    }

    #[derive(Debug, Clone)]
    struct BorrowedMemoryCapabilitiesResult {
        status: StateStatus,
        capabilities: MemoryCacheCapabilitiesRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedKvPoolCellsResult {
        status: StateStatus,
        cells: u32,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedCheckpointPartsResult {
        status: StateStatus,
        parts: CheckpointPartsRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedUsedCellsResult {
        status: StateStatus,
        cells: u64,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedStateBytesResult {
        status: StateStatus,
        bytes: usize,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedStateImportResult {
        status: StateStatus,
        position: u32,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedStateOpResult {
        status: StateStatus,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedKvPageLayoutResult {
        status: StateStatus,
        desc: BorrowedKvPageDesc,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedKvPageExportResult {
        status: StateStatus,
        desc: BorrowedKvPageDesc,
        bytes: usize,
        error: String,
    }

    /// Cell-sharing policy for `ResidentPrefixCache::save_prefix`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    enum ResidentCellSharingMode {
        #[default]
        Allow = 0,
        HostCopyOnly = 1,
    }

    /// Paired source sequence, cache slot, and session position for `ResidentPrefixCache::save_prefix`.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedResidentSaveSpec {
        src_seq_id: i32,
        cache_seq_id: i32,
        session_position: i32,
        cell_sharing: ResidentCellSharingMode,
    }

    #[derive(Debug, Clone)]
    struct BorrowedResidentSaveResult {
        status: StateStatus,
        resident_bytes: u64,
        uses_resident_cell: bool,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct BorrowedResidentDropResult {
        status: StateStatus,
        used_attention_cells: u64,
        attention_cells_known: bool,
        error: String,
    }

    /// Paired destination sequence and cache slot for `ResidentPrefixCache::restore_prefix`.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedResidentRestoreSpec {
        dst_seq_id: i32,
        cache_seq_id: i32,
    }

    /// Paired target fields for `borrowed_context_import_checkpoint`.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedCheckpointImportTarget {
        seq_id: i32,
        session_position: i32,
        token_count: u64,
        has_page: bool,
    }

    #[derive(Debug, Clone)]
    struct BorrowedResidentBytesResult {
        status: StateStatus,
        bytes: u64,
        error: String,
    }

    struct ResidentPrefixCacheResult {
        status: StateStatus,
        cache: UniquePtr<ResidentPrefixCacheHandle>,
        error: String,
    }

    // --- Verify Window & Speculative MTP ---

    /// `skippy::VerifyWindowError` plus `Ok`, `OutOfMemory`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum VerifyWindowStatus {
        Ok = 0,
        EmptyWindow,
        PositionOverflow,
        DepthExceeded,
        CheckpointNotFound,
        TrimPastInPlaceAnchor,
        MissingSnapshot,
        RollbackPastStart,
        OutOfMemory,
        InternalError,
    }

    /// Mirrors `skippy::VerifyWindowMode`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum VerifyWindowMode {
        InPlace = 0,
        Checkpointed = 1,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyWindowBoundsRecord {
        token_start: i32,
        token_count: usize,
        token_end: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyRollbackEligibilityRecord {
        is_hybrid_iswa: bool,
        arch_supports_rollback: bool,
        n_rs_seq: u32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyCheckpointPoolConfigRecord {
        max_active: usize,
        max_pool_depth: usize,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyCheckpointInputSpecRecord {
        token_start: i32,
        token_count: usize,
        has_activation: bool,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyCheckpointRecordPartsSpecRecord {
        token_start: i32,
        token_count: usize,
        state_offset: usize,
        has_activation: bool,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyCheckpointMetaRecord {
        valid: bool,
        has_bounds: bool,
        bounds: VerifyWindowBoundsRecord,
        state_offset: usize,
        state_capacity: usize,
        has_activation_input: bool,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyTrimRequestRecord {
        current_pos: i32,
        target: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyBeginWindowSpecRecord {
        current_pos: i32,
        bounds: VerifyWindowBoundsRecord,
        eligibility: VerifyRollbackEligibilityRecord,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyRetireEligibilitySpecRecord {
        bounds: VerifyWindowBoundsRecord,
        eligibility: VerifyRollbackEligibilityRecord,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyWindowPlanRecord {
        mode: VerifyWindowMode,
        has_settle_window: bool,
        settle_window: VerifyWindowBoundsRecord,
    }

    struct VerifyCheckpointCreateResult {
        status: VerifyWindowStatus,
        checkpoint: UniquePtr<VerifyCheckpointHandle>,
        error: String,
    }

    struct VerifyCheckpointPoolCreateResult {
        status: VerifyWindowStatus,
        pool: UniquePtr<VerifyCheckpointPoolHandle>,
        error: String,
    }

    struct VerifyWindowLedgerCreateResult {
        status: VerifyWindowStatus,
        ledger: UniquePtr<VerifyWindowLedgerHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VerifyWindowOpResult {
        status: VerifyWindowStatus,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VerifyBoolResult {
        status: VerifyWindowStatus,
        value: bool,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VerifyReplayRangeResult {
        status: VerifyWindowStatus,
        offset: usize,
        len: usize,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VerifyFindSlotResult {
        status: VerifyWindowStatus,
        found: bool,
        index: usize,
        meta: VerifyCheckpointMetaRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VerifyRestoreLookupResult {
        status: VerifyWindowStatus,
        found: bool,
        meta: VerifyCheckpointMetaRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VerifyWindowPlanResult {
        status: VerifyWindowStatus,
        plan: VerifyWindowPlanRecord,
        error: String,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct VerifyRetireSpecRecord {
        token_start: u64,
        token_count: u64,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BorrowedTrimSequenceSpecRecord {
        seq_id: i32,
        pos_start: i32,
    }

    #[derive(Debug, Clone)]
    struct StagedVerifyRollbackCountsResult {
        status: StateStatus,
        counts: SessionVerifyRollbackCounts,
        error: String,
    }

    /// `skippy::MtpDraftError` plus `Ok`, `OutOfMemory`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpDraftStatus {
        Ok = 0,
        Unavailable,
        EmptyProposal,
        DraftLimitExceeded,
        InvalidToken,
        InvalidDuration,
        InvalidPosition,
        PositionOverflow,
        HiddenWidthMismatch,
        EmptyHiddenRow,
        InvalidHiddenRowLength,
        AnchorOutOfRange,
        InvalidDepthCount,
        InvalidBatchCount,
        OutOfMemory,
        InternalError,
    }

    /// Mirrors `skippy::MtpChainingMode`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpChainingMode {
        SingleHead = 0,
        ChainedAdvancing = 1,
        ChainedSamePosition = 2,
    }

    /// Mirrors `skippy::MtpSyncAction`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpSyncAction {
        NoOp = 0,
        PrimePendingHidden = 1,
        SyncSidecar = 2,
    }

    /// Mirrors `skippy::MtpPendingDraftDisposition`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpPendingDraftDisposition {
        None = 0,
        PruneFullWindow = 1,
        KeepAcceptedFirstPruneTail = 2,
        PruneRejectedDraft = 3,
    }

    /// Mirrors `skippy::MtpProposeMode`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpProposeMode {
        Skip = 0,
        ChainedPrefixRows = 1,
        SingleRowIterative = 2,
    }

    /// Mirrors `skippy::MtpTrimDecision`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpTrimDecision {
        ClearAll = 0,
        KeepPrefix = 1,
    }

    /// `skippy::llama::MtpErrorCode` plus `Ok`, `Unsupported`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpErrorCode {
        Ok = 0,
        Unsupported,
        InvalidArgument,
        HiddenWidthMismatch,
        HiddenStateUnavailable,
        DecodeFailed,
        SamplingFailed,
        OutOfMemory,
        InternalError,
    }

    /// Mirrors `skippy::llama::MtpNextnMaskMode`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MtpNextnMaskMode {
        Unmasked = 0,
        MaskedOnly = 1,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpDraftProposalRecord {
        version: u32,
        available: bool,
        token_count: usize,
        token_ids: [i32; 8],
        proposal_compute_us: i64,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpPendingDraftRecord {
        pos: i32,
        token: i32,
        end_pos: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpRuntimeCapabilitiesRecord {
        has_mtp_context: bool,
        is_terminal_stage: bool,
        depth: u32,
        is_inkling_arch: bool,
        ctx_other_matches_target: bool,
        has_target_hidden_width: bool,
        target_hidden_width: i32,
        has_mtp_hidden_width: bool,
        mtp_hidden_width: i32,
        has_target_input_width: bool,
        target_input_width: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpSyncDecodeRowRecord {
        src_index: usize,
        pos: i32,
        uses_pending_hidden: bool,
        target_hidden_row: i32,
        request_logits: bool,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct MtpSyncPlanSpecRecord {
        capabilities: MtpRuntimeCapabilitiesRecord,
        token_start: i32,
        has_input_embeddings: bool,
        token_count: usize,
        prefix_valid: bool,
        has_pending_hidden: bool,
        next_pos: i32,
        has_pending_draft: bool,
        pending_draft: MtpPendingDraftRecord,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct MtpSyncPlanRecord {
        action: MtpSyncAction,
        chaining_mode: MtpChainingMode,
        pending_disposition: MtpPendingDraftDisposition,
        should_prune_memory: bool,
        prune_from_pos: i32,
        reprime_prefix: bool,
        should_decode_sidecar: bool,
        sync_depth_count: u32,
        decode_start_pos: i32,
        result_next_pos: i32,
        capture_last_row: i32,
        decode_rows: Vec<MtpSyncDecodeRowRecord>,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct MtpProposePlanSpecRecord {
        capabilities: MtpRuntimeCapabilitiesRecord,
        prefix_valid: bool,
        has_pending_hidden: bool,
        pending_hidden_size: usize,
        predicted_token: i32,
        max_draft_tokens: usize,
        resume_pos: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct MtpProposeAfterRowPlanSpecRecord {
        base: MtpProposePlanSpecRecord,
        token_start: i32,
        anchor_row: usize,
        verified_end: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct MtpProposePlanRecord {
        mode: MtpProposeMode,
        chaining_mode: MtpChainingMode,
        draft_limit: usize,
        shares_target_memory: bool,
        should_advance_pos: bool,
        needs_trim_before_propose: bool,
        resume_pos: i32,
        initial_proposal_end_pos: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpPrefixStateInitRecord {
        hidden_width: i32,
        initial_pos: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpApplyTrimSpecRecord {
        target: i32,
        single_head: bool,
        shares_target_memory: bool,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpNextnRowSliceRecord {
        row0: i64,
        n_rows: i64,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpSyncInputSpecRecord {
        token_start: i32,
        token_count: usize,
        target_row_offset: usize,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpProposeRequestRecord {
        predicted_token: i32,
        max_draft_tokens: usize,
        session_pos: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct MtpProposeAfterRowRequestRecord {
        token_start: i32,
        anchor_row: usize,
        predicted_token: i32,
        max_draft_tokens: usize,
        verified_end: i32,
    }

    struct MtpPrefixStateCreateResult {
        status: MtpDraftStatus,
        state: UniquePtr<MtpPrefixStateHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpOpResult {
        status: MtpDraftStatus,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpBoolResult {
        status: MtpDraftStatus,
        value: bool,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpIndexResult {
        status: MtpDraftStatus,
        index: usize,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpTrimResult {
        status: MtpDraftStatus,
        decision: MtpTrimDecision,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpSyncPlanResult {
        status: MtpDraftStatus,
        plan: MtpSyncPlanRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpProposePlanResult {
        status: MtpDraftStatus,
        plan: MtpProposePlanRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpSliceRangeResult {
        found: bool,
        offset: usize,
        len: usize,
    }

    struct MtpScratchCreateResult {
        status: MtpErrorCode,
        scratch: UniquePtr<MtpScratchHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpCapabilitiesResult {
        status: MtpErrorCode,
        capabilities: MtpRuntimeCapabilitiesRecord,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpNativeOpResult {
        status: MtpErrorCode,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpNativeBoolResult {
        status: MtpErrorCode,
        value: bool,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpNativeTokenResult {
        status: MtpErrorCode,
        token: i32,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpNativeDraftResult {
        status: MtpErrorCode,
        proposal: MtpDraftProposalRecord,
        error: String,
    }

    // --- ChatSampler & Stage Execution ---

    /// Mirrors `skippy::SamplerKind`.
    #[repr(i32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum SamplerKind {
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

    /// Mirrors `skippy::MirostatMode`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum MirostatMode {
        Disabled = 0,
        V1 = 1,
        V2 = 2,
    }

    /// Mirrors `skippy::GrammarTriggerKind`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum GrammarTriggerKind {
        Token = 0,
        Word = 1,
        Pattern = 2,
        PatternFull = 3,
    }

    /// Mirrors `skippy::BackendSamplerStatus`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum BackendSamplerStatus {
        Detached = 0,
        Attached = 1,
        Retired = 2,
    }

    /// Mirrors `skippy::llama::ReasoningBudgetState`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ReasoningBudgetState {
        Idle = 0,
        Counting = 1,
        Forcing = 2,
        WaitingUtf8 = 3,
        Done = 4,
    }

    /// `skippy::llama::ChatSamplerError` plus `Ok`, `OutOfMemory`, and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ChatSamplerStatus {
        Ok = 0,
        InvalidArgument,
        Unsupported,
        InitFailed,
        BackendAttachFailed,
        SamplingFailed,
        Exhausted,
        OutOfMemory,
        InternalError,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct LogitBiasRecord {
        token: i32,
        bias: f32,
    }

    #[derive(Debug, Clone, PartialEq)]
    struct SamplingPolicyRecord {
        enabled: bool,
        ignore_eos: bool,
        record_logprobs: bool,
        indexed_draw: bool,
        seed: u32,
        top_k: i32,
        penalty_last_n: i32,
        temperature: f32,
        top_p: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
        repeat_penalty: f32,
        min_p: f32,
        typical_p: f32,
        top_nsigma: f32,
        dynatemp_range: f32,
        dynatemp_exponent: f32,
        dry_multiplier: f32,
        dry_base: f32,
        dry_allowed_length: i32,
        dry_penalty_last_n: i32,
        xtc_probability: f32,
        xtc_threshold: f32,
        mirostat_mode: MirostatMode,
        mirostat_entropy: f32,
        mirostat_learning_rate: f32,
        reasoning_budget_tokens: i32,
        top_logprobs: u32,
        samplers: Vec<SamplerKind>,
        dry_sequence_breakers: Vec<String>,
        logit_bias: Vec<LogitBiasRecord>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct GrammarTriggerRecord {
        kind: GrammarTriggerKind,
        value: String,
        token: i32,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct ChatSamplingMetadataRecord {
        grammar: String,
        grammar_root: String,
        grammar_lazy: bool,
        prefill_grammar: bool,
        generation_prompt: String,
        triggers: Vec<GrammarTriggerRecord>,
        supports_thinking: bool,
        thinking_start_tag: String,
        thinking_end_tags: Vec<String>,
    }

    #[derive(Debug, Clone, PartialEq)]
    struct ChatSamplerConfigRecord {
        policy: SamplingPolicyRecord,
        has_chat_metadata: bool,
        chat_metadata: ChatSamplingMetadataRecord,
        configure_reasoning: bool,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct ChatSamplerMetadataRecord {
        seed: u32,
        enabled: bool,
        ignore_eos: bool,
        record_logprobs: bool,
        top_logprobs: u32,
        greedy_equivalent: bool,
        has_grammar: bool,
        grammar_lazy: bool,
        has_reasoning_budget: bool,
        reasoning_budget_tokens: i32,
        reasoning_budget_state: ReasoningBudgetState,
        has_chat_metadata: bool,
        indexed_draw: bool,
        argmax_eligible: bool,
        backend_status: BackendSamplerStatus,
        backend_verifying: bool,
        backend_row_invalid: bool,
        generated_start: u64,
        accepted_count: usize,
        reuse_hit_count: u64,
        argmax_count: u64,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct TokenCandidateRecord {
        token: i32,
        logit: f32,
        prob: f32,
    }

    struct ChatSamplerCreateResult {
        status: ChatSamplerStatus,
        sampler: UniquePtr<ChatSamplerHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct ChatSamplerOpResult {
        status: ChatSamplerStatus,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct ChatSamplerBoolResult {
        status: ChatSamplerStatus,
        value: bool,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct ChatSamplerTokenResult {
        status: ChatSamplerStatus,
        token: i32,
        error: String,
    }

    /// `skippy::llama::NativeExecutionError` plus `Ok` and `InternalError`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ExecutionStatus {
        Ok = 0,
        InvalidArgument,
        Unsupported,
        ResetRequired,
        BatchCapacityExceeded,
        ContractValidationFailed,
        PlanRejected,
        FrameValidationFailed,
        DecodeFailed,
        SamplingFailed,
        ReadoutFailed,
        LogprobsFailed,
        SignalFailed,
        ExportCopyFailed,
        OutOfMemory,
        InternalError,
    }

    /// `skippy::StageExecutionError` plus `None = 0`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StagePlanRejectCode {
        None = 0,
        MissingExecutionContract,
        UnsupportedContractVersion,
        ContractStageRangeMismatch,
        EmptyParameterName,
        ParametersNotSortedOrUnique,
        InvalidAuxiliaryOffset,
        MissingAuxiliaryProfile,
        MissingEmbeddingProfile,
        ResidentSetMismatch,
        RealizedDependencyMismatch,
        EmptyRequestBatch,
        EmptyTokenInput,
        TokenCountOverflow,
        ZeroPosDimensions,
        InvalidStageRole,
        ActivationInputRequired,
        DuplicateLaneSession,
        MismatchedContextOrStage,
        InvalidPositionSideband,
        PositionOverflow,
        OutputCapacityTooSmall,
        CausalReadoutUnsupported,
        ReadoutConflictsWithSampling,
        InvalidReadoutRequest,
        ReadoutTokenOutOfVocabulary,
        ExportBatchRequiresUnifiedKv,
        ExportBatchDisallowedForRecurrentOrHybrid,
        ExportBatchExceedsUbatch,
        IncompatibleBatchFrontier,
        InvalidTokenAxis,
        ExportTensorShapeMismatch,
        InvalidActivationLayout,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ExecutionPhaseHint {
        Auto = 0,
        Prefill = 1,
        Decode = 2,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ExecutionProfileKind {
        Decoder = 0,
        DecoderEmbeddings = 1,
        Auxiliary = 2,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum SingleStepKind {
        Prefill = 0,
        Decode = 1,
        Verify = 2,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum StageInputSource {
        Tokens = 0,
        ActivationFrame = 1,
    }

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ExportSliceTransferKind {
        PackedPlanes = 0,
        Strided2D = 1,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct StageExecutionRoleRecord {
        stage_range: StageLayerRange,
        is_filtered_stage: bool,
        is_terminal_stage: bool,
        emits_activation_frame: bool,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct CausalReadoutCapabilitiesRecord {
        has_decoder: bool,
        has_encoder: bool,
        has_causal_attention: bool,
        is_diffusion: bool,
        vocabulary_size: i32,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct NativeStageCapabilitiesRecord {
        pos_per_embd: i32,
        n_batch: u32,
        n_ubatch: u32,
        n_seq_max: u32,
        is_recurrent_or_hybrid: bool,
        readout: CausalReadoutCapabilitiesRecord,
    }

    #[derive(Debug, Clone)]
    struct StageCapabilitiesResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        capabilities: NativeStageCapabilitiesRecord,
        error: String,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct StageEnvironmentSpecRecord {
        role: StageExecutionRoleRecord,
        context_id: u64,
        stage_model_id: u64,
        kv_unified: bool,
    }

    #[derive(Debug, Clone)]
    struct BatchStageEnvironmentResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        n_pos_per_embd: i32,
        n_ubatch: usize,
        is_recurrent_or_hybrid: bool,
        readout: CausalReadoutCapabilitiesRecord,
        error: String,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct ActivationBlockSpecRecord {
        ggml_type_id: u32,
        block_size: u64,
        type_bytes: u64,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct ActivationPartSpecRecord {
        identity: [u8; 32],
        block_spec: ActivationBlockSpecRecord,
        rank: u32,
        token_axis: i32,
        optional: bool,
        dimensions: [i64; 4],
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
    struct ActivationBoundaryRecord {
        version: u32,
        frontier_identity: [u8; 32],
        parts: Vec<ActivationPartSpecRecord>,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct ActivationPartDescRecord {
        identity: [u8; 32],
        block_spec: ActivationBlockSpecRecord,
        rank: u32,
        token_axis: i32,
        optional: bool,
        dimensions: [i64; 4],
        byte_strides: [u64; 4],
        payload_offset: u64,
        payload_bytes: u64,
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
    struct ActivationFrameDescRecord {
        version: u32,
        producer_stage_index: i32,
        layer_start: i32,
        layer_end: i32,
        token_count: u32,
        sequence_count: u32,
        frontier_identity: [u8; 32],
        parts: Vec<ActivationPartDescRecord>,
        payload_bytes: u64,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct ActivationResolvedPartRecord {
        identity: [u8; 32],
        block_spec: ActivationBlockSpecRecord,
        token_axis: i32,
        dimensions: [i64; 4],
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct OutputFramePlanRecord {
        has_output_boundary: bool,
        output_boundary_index: usize,
        emits_activation_frame: bool,
        producer_stage_index: i32,
        layer_start: i32,
        layer_end: i32,
        token_count: usize,
        has_sequence_count: bool,
        sequence_count: u32,
        has_input_desc: bool,
        input_desc_index: usize,
        resolved_parts_offset: usize,
        resolved_parts_len: usize,
        pending_optional_offset: usize,
        pending_optional_len: usize,
        has_output_capacity: bool,
        output_capacity: usize,
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    struct ActivationInputValidationRecord {
        has_boundary: bool,
        boundary: ActivationBoundaryRecord,
        is_source_stage: bool,
        stage_layer_start: i32,
        expected_token_count: usize,
        expected_sequence_count: u32,
        has_input_desc: bool,
        input_desc: ActivationFrameDescRecord,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct StageContractAuxRange {
        offset: i32,
        start: usize,
        len: usize,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct StageExecutionContractRecord {
        version: i32,
        range: StageLayerRange,
        decoder_start: usize,
        decoder_len: usize,
        has_decoder_embeddings: bool,
        embeddings_start: usize,
        embeddings_len: usize,
        aux_start: usize,
        aux_len: usize,
        has_borrowed: bool,
        borrowed_start: usize,
        borrowed_len: usize,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct StageContractValidationInputsRecord {
        stage_range: StageLayerRange,
        has_contract: bool,
        contract: StageExecutionContractRecord,
        profile_kind: ExecutionProfileKind,
        auxiliary_offset: i32,
    }

    #[derive(Debug, Clone)]
    struct ExecutionOpResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        error: String,
    }

    struct NativeBatchScratchResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        scratch: UniquePtr<NativeBatchScratchHandle>,
        error: String,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct SingleBatchSpecRecord {
        pos_per_embd: i32,
        sequence_id: i32,
        session_n_past: i32,
        request_logits: bool,
        logits_all: bool,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct SingleStepContextRecord {
        sequence_id: i32,
        role: StageExecutionRoleRecord,
        has_contract: bool,
        contract: StageExecutionContractRecord,
        profile_kind: ExecutionProfileKind,
        auxiliary_offset: i32,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct SingleStepRequestRecord {
        kind: SingleStepKind,
        request_logits: bool,
        want_predicted_token: bool,
        requested_mtp_draft_tokens: usize,
        has_top_logprobs: bool,
        top_logprobs: u32,
        record_signal: bool,
        has_activation_input: bool,
        activation_input: ActivationInputValidationRecord,
        has_activation_output: bool,
        activation_output: OutputFramePlanRecord,
    }

    #[derive(Debug, Clone)]
    struct SingleStepPlanRecord {
        token_count: usize,
        input_source: StageInputSource,
        phase_hint: ExecutionPhaseHint,
        request_logits: bool,
        sample_output_token: bool,
        emits_activation_frame: bool,
        mtp_draft_tokens: usize,
        has_output_frame: bool,
        output_frame: ActivationFrameDescRecord,
    }

    #[derive(Debug, Clone)]
    struct SingleStepResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        error: String,
        plan: SingleStepPlanRecord,
        has_predicted_token: bool,
        predicted_token: i32,
        has_logprobs: bool,
        logprobs: SessionTokenLogprobsRecord,
        has_signal: bool,
        signal: TokenSignalRecord,
        has_output_frame: bool,
        output_frame: ActivationFrameDescRecord,
        output_payload: Vec<u8>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct LegacyBatchTargetRecord {
        role: StageExecutionRoleRecord,
        expected_context_id: u64,
        expected_stage_model_id: u64,
        sample_threads: u32,
    }

    #[derive(Debug, Clone)]
    struct LegacyBatchLaneResultRecord {
        predicted_token: i32,
        has_logprobs: bool,
        logprobs: SessionTokenLogprobsRecord,
        has_signal: bool,
        signal: TokenSignalRecord,
    }

    #[derive(Debug, Clone)]
    struct LegacyBatchResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        error: String,
        results: Vec<LegacyBatchLaneResultRecord>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct BatchExecutionTargetRecord {
        role: StageExecutionRoleRecord,
        context_id: u64,
        stage_model_id: u64,
        kv_unified: bool,
        sample_threads: u32,
        has_input_boundary: bool,
        input_boundary_index: usize,
        has_output_boundary: bool,
        output_boundary_index: usize,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BatchFrontierCopySliceRecord {
        request_index: usize,
        source_offset_bytes: usize,
        destination_offset_bytes: usize,
        copy_bytes: usize,
    }

    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    struct BatchFrontierPartPlanRecord {
        identity: [u8; 32],
        block_spec: ActivationBlockSpecRecord,
        rank: u32,
        token_axis: i32,
        combined_dimensions: [i64; 4],
        byte_strides: [u64; 4],
        total_payload_bytes: usize,
        copy_slices: Vec<BatchFrontierCopySliceRecord>,
        sequence_ids: Vec<i32>,
        sequence_offsets: Vec<usize>,
        sequence_pos_starts: Vec<i32>,
    }

    #[derive(Debug, Clone, Default)]
    struct BatchIterationPlanRecord {
        total_tokens: usize,
        token_offsets: Vec<usize>,
        flat_tokens: Vec<i32>,
        flat_positions: Vec<i32>,
        flat_sequence_ids: Vec<i32>,
        flat_logits_flags: Vec<u8>,
        sampled_request_indices: Vec<usize>,
        sampled_batch_rows: Vec<i32>,
        readout_request_indices: Vec<usize>,
        readout_batch_rows: Vec<i32>,
        retire_backend_sampling_indices: Vec<usize>,
        planned_outputs: Vec<ActivationFrameDescRecord>,
        frontier_parts: Vec<BatchFrontierPartPlanRecord>,
    }

    #[derive(Debug, Clone)]
    struct BatchIterationOptLogprobsRecord {
        present: bool,
        entry: SessionTokenLogprobsRecord,
    }

    #[derive(Debug, Clone)]
    struct BatchIterationOptSignalRecord {
        present: bool,
        signal: TokenSignalRecord,
    }

    #[derive(Debug, Clone)]
    struct BatchIterationPayloadRecord {
        bytes: Vec<u8>,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BatchSampledOutcomeRecord {
        request_index: usize,
        predicted_token: i32,
        is_eog: bool,
    }

    #[derive(Debug, Clone)]
    struct BatchIterationResultRecord {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        error: String,
        plan: BatchIterationPlanRecord,
        sampled_request_indices: Vec<usize>,
        predicted_tokens: Vec<i32>,
        sampled_outcomes: Vec<BatchSampledOutcomeRecord>,
        sampled_logprobs: Vec<BatchIterationOptLogprobsRecord>,
        signals: Vec<BatchIterationOptSignalRecord>,
        output_payloads: Vec<BatchIterationPayloadRecord>,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct BatchedExportSliceTargetRecord {
        destination_part: ActivationPartDescRecord,
        batch_total_tokens: usize,
        request_token_offset: usize,
        request_token_count: usize,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    struct ExportSliceOpRecord {
        source_offset_bytes: usize,
        destination_offset_bytes: usize,
        row_bytes: usize,
        row_count: usize,
        source_row_stride_bytes: usize,
        destination_row_stride_bytes: usize,
    }

    #[derive(Debug, Clone)]
    struct ExportSliceResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        error: String,
        kind: ExportSliceTransferKind,
        ops: Vec<ExportSliceOpRecord>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct ActivationFrameReadoutSpecRecord {
        producer_stage_index: i32,
        layer_start: i32,
        layer_end: i32,
        token_count: u32,
        sequence_count: u32,
        frontier_identity: [u8; 32],
    }

    #[derive(Debug, Clone)]
    struct ActivationFrameReadoutResult {
        status: ExecutionStatus,
        plan_error: StagePlanRejectCode,
        error: String,
        has_frame: bool,
        desc: ActivationFrameDescRecord,
        payload: Vec<u8>,
    }

    struct VerifyWindowHostResult {
        status: StateStatus,
        host: UniquePtr<VerifyWindowHostHandle>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct MtpCaptureTakeResult {
        status: MtpErrorCode,
        data: Vec<f32>,
        error: String,
    }

    #[derive(Debug, Clone)]
    struct VerifyFrameRequestRecord {
        has_input_desc: bool,
        input_desc: ActivationFrameDescRecord,
        emit_activation_frame: bool,
        is_terminal_stage: bool,
        max_draft_tokens: usize,
        stage_layer_start: i32,
        stage_layer_end: i32,
        producer_stage_index: i32,
        output_frontier_identity: [u8; 32],
        has_top_logprobs: bool,
        top_logprobs: u32,
        record_signal: bool,
    }

    #[derive(Debug, Clone)]
    struct VerifyFrameResult {
        status: StateStatus,
        has_output_desc: bool,
        output_desc: ActivationFrameDescRecord,
        mtp_draft: MtpDraftProposalRecord,
        sampled_logprobs: Vec<SessionTokenLogprobsRecord>,
        has_last_signal: bool,
        last_signal: TokenSignalRecord,
        error: String,
    }

    unsafe extern "C++" {
        include!("skippy-sys/cpp/bridge.h");

        type Bridge;

        type StageChainHandle;
        #[namespace = "skippy"]
        type Model;
        #[namespace = "skippy"]
        type Session;

        /// Null when the runtime could not be allocated.
        fn new_bridge() -> UniquePtr<Bridge>;

        fn load_model(self: Pin<&mut Bridge>, path: &str) -> ModelResult;
        fn unload_model(self: Pin<&mut Bridge>, model: Pin<&mut Model>) -> RuntimeStatus;

        fn create_session(self: Pin<&mut Bridge>, model: &Model, config: SessionConfig) -> SessionResult;
        fn release_session(self: Pin<&mut Bridge>, session: Pin<&mut Session>) -> RuntimeStatus;

        fn workload(self: &Bridge, session: &Session) -> WorkloadResult;

        /// Replaces the contents of `tokens`.
        fn tokenize(self: Pin<&mut Bridge>, session: &Session, text: &str, tokens: &mut Vec<i32>) -> WorkloadStatus;

        /// Writes the unit-normalised embedding into the first `dimensions`
        /// elements of `output`.
        /// Plans `stage_count` contiguous stages over the model at `path`.
        fn plan_stages(self: &Bridge, path: &str, stage_count: u32) -> PlanStagesResult;

        /// A stage opened as its own model.
        type StagedModel;
        /// A session on a stage.
        type StagedSession;

        /// Opens stage `index` of `stages` over the model at `path`.
        fn load_staged_model(self: Pin<&mut Bridge>, path: &str, stages: u32, index: u32) -> StagedModelResult;

        /// Opens stage `index` of `stages` with routed-expert blocks
        /// `[host_start, host_end)` placed in host memory (patch 0013).
        fn load_staged_model_host_experts(
            self: Pin<&mut Bridge>,
            path: &str,
            stages: u32,
            index: u32,
            host_start: i32,
            host_end: i32,
        ) -> StagedModelResult;

        /// Opens stage `index` of `stages` stating how far a verify window
        /// may rewind recurrent state in place (patch 0015). `rollback` is
        /// the safe enum's encoding: 0 is `None` - the session never
        /// verifies drafts - and any other value is `InPlace(n)`.
        fn load_staged_model_verify_rollback(
            self: Pin<&mut Bridge>,
            path: &str,
            stages: u32,
            index: u32,
            rollback: u32,
        ) -> StagedModelResult;

        type BorrowedRuntimeEventReporter = crate::events::BorrowedRuntimeEventReporter;

        /// Opens a staged or unsplit model with a full native `StagedOpenConfig`.
        fn open_staged_model(self: Pin<&mut Bridge>, path: &str, config: &StagedOpenConfigRecord) -> StagedModelResult;

        /// Opens a staged or unsplit model with a per-call native runtime-event reporter.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn open_staged_model_with_events(
            self: Pin<&mut Bridge>,
            path: &str,
            config: &StagedOpenConfigRecord,
            reporter: *const BorrowedRuntimeEventReporter,
        ) -> StagedModelResult;

        /// Opens a split GGUF staged model from `paths` with a full native `StagedOpenConfig`.
        fn open_staged_model_from_parts(
            self: Pin<&mut Bridge>,
            paths: &[String],
            config: &StagedOpenConfigRecord,
        ) -> StagedModelResult;

        /// Opens a split GGUF staged model from `paths` with a per-call native runtime-event reporter.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn open_staged_model_from_parts_with_events(
            self: Pin<&mut Bridge>,
            paths: &[String],
            config: &StagedOpenConfigRecord,
            reporter: *const BorrowedRuntimeEventReporter,
        ) -> StagedModelResult;

        /// Attaches an external `LLAMA_CONTEXT_TYPE_MTP` draft model + context to `model`.
        fn attach_mtp_draft_model(
            self: Pin<&mut Bridge>,
            model: Pin<&mut StagedModel>,
            path: &str,
            config: &StagedOpenConfigRecord,
        ) -> StagedOpResult;

        /// Opens a session on a stage.
        fn create_staged_session(self: Pin<&mut Bridge>, model: &StagedModel) -> StagedSessionResult;

        /// Embeds `tokens` into `output` on a stage.
        fn staged_embed(
            self: Pin<&mut Bridge>,
            session: Pin<&mut StagedSession>,
            tokens: &[i32],
            output: &mut [f32],
        ) -> StagedEmbedResult;

        /// Reads bounded, unsampled log probabilities for `selected` tokens
        /// from the final row after feeding `tokens` (patch 0011).
        fn staged_readout(
            self: Pin<&mut Bridge>,
            session: Pin<&mut StagedSession>,
            tokens: &[i32],
            selected: &[i32],
        ) -> ReadoutResult;

        /// The session's native batch width: the fed-token bound every
        /// readout and embed pays. Read from the session, never configured.
        fn staged_batch_width(self: &Bridge, session: &StagedSession) -> i32;

        /// Host-owned verify window checkpoints, scratch batch, and MTP prefix state.
        type VerifyWindowHostHandle;

        fn new_verify_window_host() -> VerifyWindowHostResult;
        fn reset(self: Pin<&mut VerifyWindowHostHandle>);
        fn has_inplace_window(self: &VerifyWindowHostHandle) -> bool;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn clear_mtp_state(
            self: Pin<&mut VerifyWindowHostHandle>,
            handles: BorrowedMtpTargetHandles,
            session_pos: i32,
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn sync_mtp_target_inputs(
            self: Pin<&mut VerifyWindowHostHandle>,
            handles: BorrowedMtpTargetHandles,
            input_spec: MtpSyncInputSpecRecord,
            token_ids: &[i32],
            input_embeddings: &[f32],
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn propose_mtp_next_draft(
            self: Pin<&mut VerifyWindowHostHandle>,
            handles: BorrowedMtpTargetHandles,
            request: MtpProposeRequestRecord,
        ) -> MtpNativeDraftResult;

        fn staged_settle_verify_before_decode(
            self: Pin<&mut Bridge>,
            session: Pin<&mut StagedSession>,
            host: Pin<&mut VerifyWindowHostHandle>,
            session_state: &SessionStateHandle,
        ) -> BorrowedStateOpResult;

        fn staged_verify_tokens(
            self: Pin<&mut Bridge>,
            session: Pin<&mut StagedSession>,
            host: Pin<&mut VerifyWindowHostHandle>,
            session_state: Pin<&mut SessionStateHandle>,
            tokens: &[i32],
            predicted_out: &mut Vec<i32>,
        ) -> BorrowedStateOpResult;

        #[allow(clippy::missing_safety_doc)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn staged_verify_tokens_frame_sampled(
            self: Pin<&mut Bridge>,
            session: Pin<&mut StagedSession>,
            host: Pin<&mut VerifyWindowHostHandle>,
            session_state: Pin<&mut SessionStateHandle>,
            sampler: *mut ChatSamplerHandle,
            tokens: &[i32],
            request: &VerifyFrameRequestRecord,
            input_payload: &[u8],
            predicted_out: &mut Vec<i32>,
            output_payload_out: &mut Vec<u8>,
        ) -> VerifyFrameResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn staged_trim_session(
            self: Pin<&mut Bridge>,
            session: Pin<&mut StagedSession>,
            host: Pin<&mut VerifyWindowHostHandle>,
            session_state: Pin<&mut SessionStateHandle>,
            sampler: *mut ChatSamplerHandle,
            target: i32,
        ) -> BorrowedStateOpResult;

        fn staged_retire_verify_checkpoint(
            self: Pin<&mut Bridge>,
            session: Pin<&mut StagedSession>,
            host: Pin<&mut VerifyWindowHostHandle>,
            spec: VerifyRetireSpecRecord,
        ) -> BorrowedStateOpResult;

        fn staged_verify_rollback_counts(
            self: &Bridge,
            session: &StagedSession,
            host: &VerifyWindowHostHandle,
        ) -> StagedVerifyRollbackCountsResult;

        /// Reads the model's family from its GGUF architecture.
        fn model_family(self: &Bridge, path: &str) -> ModelFamily;

        /// Checks that a plan chain is contiguous and hands over cleanly.
        fn validate_chain(self: &Bridge, path: &str, stage_count: u32) -> ChainValidation;

        fn open_chain(self: Pin<&mut Bridge>, path: &str, ranges: &[i32]) -> ChainResult;

        fn run_chain(self: Pin<&mut Bridge>, chain: Pin<&mut StageChainHandle>, tokens: &[i32]) -> ChainRunResult;

        fn embed(self: Pin<&mut Bridge>, session: &Session, tokens: &[i32], output: &mut [f32]) -> EmbedResult;

        /// One embedding per group, decoded in a single native pass. `tokens`
        /// is every group concatenated; `lengths[i]` is group i's token count.
        fn embed_batch(
            self: Pin<&mut Bridge>,
            session: &Session,
            tokens: &[i32],
            lengths: &[u32],
            output: &mut [f32],
        ) -> EmbedResult;

        fn rerank(self: Pin<&mut Bridge>, session: &Session, query: &str, document: &str) -> RerankResult;

        /// One score per document, decoded in a single native pass.
        fn rerank_batch(
            self: Pin<&mut Bridge>,
            session: &Session,
            query: &str,
            documents: &[&str],
            scores: &mut [f32],
        ) -> RerankBatchResult;

        fn encode(self: Pin<&mut Bridge>, session: &Session, tokens: &[i32]) -> EncodeResult;

        /// An opened Whisper model, `skippy::llama::AsrModel` behind a UniquePtr.
        type AsrModel;

        /// Whether this build carries whisper.cpp and, under `dynamic-loader`,
        /// the bound runtime exports it. False means every other ASR call fails
        /// with `Unsupported`.
        fn asr_supported() -> bool;

        /// Decodes a WAV, MP3 or FLAC upload to 16 kHz mono PCM. Audio longer than
        /// 30 minutes is refused while decoding.
        fn asr_decode_audio(bytes: &[u8]) -> AsrDecodeResult;

        /// Opens a whisper.cpp model file. An empty `device` is the CPU backend,
        /// `"auto"` the first GPU device, and any other name a ggml backend device.
        fn asr_model_open(path: &str, device: &str) -> AsrModelResult;

        fn asr_model_info(model: &AsrModel) -> AsrModelInfo;

        /// Transcribes 16 kHz mono PCM, at most 30 minutes of it. `abort` is polled
        /// between decoder steps for the length of the call.
        fn transcribe(
            self: &AsrModel,
            samples: &[f32],
            options: &AsrTranscribeOptions,
            abort: &mut AsrAbort<'_>,
        ) -> AsrTranscribeResult;

        /// An opened Clef decision model (`skippy::llama::ClefModel` behind a UniquePtr).
        type ClefModel;

        fn clef_model_open(path: &str, context_tokens: u32, threads: i32, gpu_layers: i32) -> ClefModelResult;
        fn plan(self: &ClefModel, request_json: &str) -> ClefPlanResult;
        fn read(self: Pin<&mut ClefModel>, request_json: &str) -> ClefReadResult;

        /// Pure-core request-local N-gram proposal cache (`skippy::NgramCache`).
        /// Works in `SKIPPY_SYS_CORE_ONLY` builds as well.
        type NgramCacheHandle;

        fn ngram_cache_create(min_len: u16, max_len: u16) -> NgramCacheResult;
        fn reset(self: Pin<&mut NgramCacheHandle>, tokens: &[i32]) -> NgramOpResult;
        fn append(self: Pin<&mut NgramCacheHandle>, tokens: &[i32]) -> NgramOpResult;
        fn draft_after(self: &NgramCacheHandle, prefix: &[i32], max_draft: u16) -> NgramDraftResult;

        /// Enumerates ggml backend devices available to the native runtime.
        fn backend_devices() -> BackendDevicesResult;

        /// Computes `log P(sampled_token)` and up to `top_logprobs` (0..=20)
        /// alternatives over one raw vocabulary `logits` row. Pure `skippy_core`.
        fn compute_token_logprobs(logits: &[f32], sampled_token: i32, top_logprobs: u32) -> TokenLogprobsResult;

        /// Computes distribution uncertainty and top-2 token signal over one raw
        /// vocabulary `logits` row. Pure `skippy_core`.
        fn compute_token_signal(logits: &[f32]) -> TokenSignalResult;

        /// Summarises `signals` and `recent_tokens` over a trailing window of
        /// `window_tokens` entries. Pure `skippy_core`.
        fn summarize_signal_window(
            signals: &[TokenSignalRecord],
            recent_tokens: &[i32],
            window_tokens: u32,
        ) -> SignalWindowResult;

        /// Opaque borrowed `::llama_model` pointer target.
        type BorrowedLlamaModel;
        /// Opaque borrowed `::llama_context` pointer target.
        type BorrowedLlamaContext;

        /// Computes distribution uncertainty and top-2 token signal from a borrowed
        /// native `llama_model*` and `llama_context*` at `logits_index`.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn compute_context_token_signal(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            logits_index: i32,
        ) -> TokenSignalResult;

        /// Tokenises `text` with a borrowed `llama_model*` up to `max_tokens`.
        ///
        /// # Safety
        ///
        /// `model` must either be null or point to a valid, immutable
        /// `BorrowedLlamaModel` for the duration of the call.
        // cxx::bridge generates wrappers that trigger clippy::missing_safety_doc on raw cxx unsafe fns;
        // documented safety contracts live here and on the public `skippy::vocab_*` wrappers.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn vocab_tokenize_bounded(
            model: *const BorrowedLlamaModel,
            text: &str,
            add_special: bool,
            max_tokens: usize,
        ) -> VocabTokenizeResult;

        /// Detokenises `tokens` into UTF-8 bytes with a borrowed `llama_model*`.
        ///
        /// # Safety
        ///
        /// `model` must either be null or point to a valid, immutable
        /// `BorrowedLlamaModel` for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn vocab_detokenize_bytes(model: *const BorrowedLlamaModel, tokens: &[i32]) -> VocabDetokenizeResult;

        /// Returns whether `token` is an end-of-generation token for `model`.
        ///
        /// # Safety
        ///
        /// `model` must either be null or point to a valid, immutable
        /// `BorrowedLlamaModel` for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn vocab_token_is_eog(model: *const BorrowedLlamaModel, token: i32) -> VocabBoolResult;

        /// An opened GGUF package metadata reader (`skippy::llama::ModelPackageInfo`).
        type ModelPackageInfo;

        fn model_package_open(path: &str) -> ModelPackageOpenResult;
        fn tensor_count(self: &ModelPackageInfo) -> usize;
        fn tensor_at(self: &ModelPackageInfo, index: usize) -> ModelPackageTensorResult;
        fn write_gguf_metadata_from_parts(input_paths: &[&str], output_path: &str) -> PackageWriteResult;
        fn write_gguf_from_parts(input_paths: &[&str], output_path: &str, consume_inputs: bool) -> PackageWriteResult;

        /// An opened Laya decision model (`skippy::llama::LayaModel` behind a UniquePtr).
        type LayaModel;

        fn laya_supported() -> bool;
        fn laya_model_open(path: &str, n_threads: i32, device: &str) -> LayaModelResult;
        fn memory(self: Pin<&mut LayaModel>) -> LayaMemoryResult;
        fn tokenize(self: &LayaModel, text: &str) -> LayaTokenizeResult;
        fn read(
            self: Pin<&mut LayaModel>,
            tokens: &[i32],
            marker_positions: &[i32],
            sequences: &[LayaSequence],
        ) -> LayaReadResult;

        /// Whether native DiffusionGemma system-one reads are available in this build and bound runtime.
        fn system_one_supported() -> bool;

        /// Queries `diffusion.canvas_length` from a borrowed native `llama_model*`.
        ///
        /// # Safety
        ///
        /// `model` must either be null or point to a valid `llama_model` for
        /// the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn system_one_canvas_length(model: *const BorrowedLlamaModel) -> SystemOneCanvasLengthResult;

        /// Runs a zero-self-conditioning DiffusionGemma system-one read on a
        /// borrowed `llama_model*` and `llama_context*`.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn system_one_read(
            model: *mut BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            prompt_tokens: &[i32],
            canvas_tokens: &[i32],
            label_token_ids: &[i32],
            slots: &[SystemOneSlot],
        ) -> SystemOneReadResult;

        /// Whether a borrowed native `llama_model*` supports causal next-token score reads.
        ///
        /// # Safety
        ///
        /// `model` must either be null or point to a valid `llama_model` for
        /// the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn model_supports_causal_readout(model: *const BorrowedLlamaModel) -> bool;

        /// Classifies a borrowed native `llama_model*` and `llama_context*` into a `WorkloadInfo`.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_model_workload_info(
            model: *const BorrowedLlamaModel,
            ctx: *const BorrowedLlamaContext,
        ) -> BorrowedWorkloadInfoResult;

        /// Decodes `tokens` on a borrowed `llama_context*` and returns the normalised embedding.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_session_embed(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            tokens: &[i32],
            dimensions: usize,
        ) -> BorrowedEmbedResult;

        /// Reports packed embedding decode capacity for a stage with `lane_count` lanes.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_session_embed_batch_capacity(
            model: *const BorrowedLlamaModel,
            ctx: *const BorrowedLlamaContext,
            lane_count: u32,
        ) -> BorrowedEmbedBatchCapacityResult;

        /// Decodes concatenated `tokens` (`token_counts`) on a borrowed `llama_context*`
        /// and returns normalised row-major embeddings.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_session_embed_batch(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            lane_count: u32,
            tokens: &[i32],
            token_counts: &[usize],
            dimensions: usize,
        ) -> BorrowedEmbedResult;

        /// Scores a query/document pair on a borrowed reranker `llama_model*` and `llama_context*`.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_session_rerank(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            query: &str,
            document: &str,
        ) -> BorrowedRerankResult;

        /// Encodes `tokens` on a borrowed encoder-decoder `llama_model*` and `llama_context*`.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native objects
        /// for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_session_encode_prompt(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            tokens: &[i32],
        ) -> BorrowedEncodeResult;
        /// Creates a metadata-only native `StagePlanner`, realizes `ranges`,
        /// optionally validates the resulting chain, and materializes every stage plan.
        fn plan_gguf_stages(
            config: &StagePlannerConfigInput,
            ranges: &[StageLayerRange],
            validate_chain: bool,
        ) -> StagePlanBatchResult;

        // --- Tracing ---

        /// Lock-free native trace collector (`skippy::TraceCollector` /
        /// `skippy::llama::BackendTracingHost`).
        type TraceCollectorHandle;

        fn create_trace_collector() -> TraceCollectorResult;
        fn enable_backend_tracing(self: Pin<&mut TraceCollectorHandle>) -> TraceOpResult;
        fn disable_backend_tracing(self: Pin<&mut TraceCollectorHandle>) -> TraceOpResult;
        fn backend_tracing_enabled(self: &TraceCollectorHandle) -> bool;
        fn set_trace_tag(self: &TraceCollectorHandle, tag: u64) -> TraceOpResult;
        fn next_span_id(self: &TraceCollectorHandle) -> u64;
        fn record_span(self: &TraceCollectorHandle, record: &NativeSpanRecord) -> TraceRecordResult;
        fn record_gpu_timing(self: &TraceCollectorHandle, record: &GpuCommandTimingRecord) -> TraceRecordResult;
        fn drain_spans(self: &TraceCollectorHandle, max_records: usize) -> TraceSpansResult;
        fn drain_gpu_timings(self: &TraceCollectorHandle, max_records: usize) -> GpuTimingsResult;
        fn dropped_spans(self: &TraceCollectorHandle) -> u64;
        fn dropped_gpu_timings(self: &TraceCollectorHandle) -> u64;

        // --- Context Logprobs & SessionState ---

        /// Computes `log P(sampled_token)` and up to `top_logprobs` (0..=20)
        /// alternatives from a borrowed native `llama_model*` and
        /// `llama_context*` at `logits_index`.
        ///
        /// # Safety
        ///
        /// `model` and `ctx` must either be null or point to valid native
        /// objects for the duration of the call.
        #[allow(clippy::missing_safety_doc)]
        unsafe fn compute_context_token_logprobs(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            logits_index: i32,
            sampled_token: i32,
            top_logprobs: u32,
        ) -> TokenLogprobsResult;

        /// Pure-core session state machine (`skippy::SessionState`), available in
        /// `SKIPPY_SYS_CORE_ONLY` builds as well.
        type SessionStateHandle;

        fn new_session_state() -> SessionStateCreateResult;
        fn session_state_from_borrowed_prefix(prefix_tokens: i32) -> SessionStateCreateResult;

        fn position(self: &SessionStateHandle) -> i32;
        fn has_borrowed_prefix(self: &SessionStateHandle) -> bool;
        fn borrowed_prefix_tokens(self: &SessionStateHandle) -> i32;
        fn reset_required(self: &SessionStateHandle) -> bool;
        fn verify_rollbacks(self: &SessionStateHandle) -> SessionVerifyRollbackCounts;
        fn token_history(self: &SessionStateHandle) -> SessionTokenHistoryResult;
        fn signal_history(self: &SessionStateHandle) -> SessionSignalsResult;
        fn pending_logprobs_count(self: &SessionStateHandle) -> usize;

        fn record_decoded_tokens(self: Pin<&mut SessionStateHandle>, tokens: &[i32]) -> SessionStateOpResult;
        fn record_token_signal(self: Pin<&mut SessionStateHandle>, signal: TokenSignalRecord) -> SessionStateOpResult;
        fn clear_signals(self: Pin<&mut SessionStateHandle>);
        fn record_token_logprobs(
            self: Pin<&mut SessionStateHandle>,
            sampled_token: i32,
            logprob: f32,
            top: &[TokenLogprobEntry],
        ) -> SessionStateOpResult;
        fn take_token_logprobs(self: Pin<&mut SessionStateHandle>, max_count: usize) -> SessionLogprobsBatchResult;
        fn record_verify_in_place(self: Pin<&mut SessionStateHandle>);
        fn record_verify_checkpointed(self: Pin<&mut SessionStateHandle>);
        fn mark_reset_required(self: Pin<&mut SessionStateHandle>);
        fn trim(self: Pin<&mut SessionStateHandle>, target: i32) -> SessionStateOpResult;
        fn set_position(self: Pin<&mut SessionStateHandle>, target: i32) -> SessionStateOpResult;
        fn restore_prefix(self: Pin<&mut SessionStateHandle>, prefix_tokens: &[i32]) -> SessionStateOpResult;
        fn restore_token_history(self: Pin<&mut SessionStateHandle>, tokens: &[i32]) -> SessionStateOpResult;
        fn reset(self: Pin<&mut SessionStateHandle>);
        fn clear_for_non_chat_workload(self: Pin<&mut SessionStateHandle>);

        // --- Context Memory Queries, State & KV Pages ---

        /// Layout-compatible with `llama_cachegen_record_v1` for zero-copy slice import.
        type BorrowedCacheGenRecordV1 = crate::cachegen_ffi::BorrowedCacheGenRecordV1;
        /// Layout-compatible with `llama_kv_page_chunk` for zero-copy chunked KV import.
        type BorrowedKvPageChunk = crate::kv_chunk_ffi::BorrowedKvPageChunk;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_memory_cache_capabilities(
            ctx: *const BorrowedLlamaContext,
        ) -> BorrowedMemoryCapabilitiesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_kv_pool_cells(ctx: *const BorrowedLlamaContext) -> BorrowedKvPoolCellsResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_checkpoint_parts(ctx: *const BorrowedLlamaContext) -> BorrowedCheckpointPartsResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_memory_used_attention_cells(
            ctx: *const BorrowedLlamaContext,
        ) -> BorrowedUsedCellsResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_state_size(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            range: BorrowedStateRange,
            full_state: bool,
        ) -> BorrowedStateBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_export_state_into(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            range: BorrowedStateRange,
            full_state: bool,
            output: &mut [u8],
        ) -> BorrowedStateBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_import_state(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            range: BorrowedStateRange,
            full_state: bool,
            payload: &[u8],
        ) -> BorrowedStateImportResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_recurrent_state_size(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
        ) -> BorrowedStateBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_export_recurrent_state_into(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            output: &mut [u8],
        ) -> BorrowedStateBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_import_recurrent_state(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            payload: &[u8],
        ) -> BorrowedStateOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_kv_page_layout(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            query: BorrowedKvPageQuery,
        ) -> BorrowedKvPageLayoutResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_export_kv_page_into(
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
            query: BorrowedKvPageQuery,
            output: &mut [u8],
        ) -> BorrowedKvPageExportResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_import_kv_page(
            ctx: *mut BorrowedLlamaContext,
            target: BorrowedKvImportTarget,
            desc: &BorrowedKvPageDesc,
            payload: &[u8],
        ) -> BorrowedStateOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_import_kv_page_chunks(
            ctx: *mut BorrowedLlamaContext,
            target: BorrowedKvImportTarget,
            desc: &BorrowedKvPageDesc,
            chunks: &[BorrowedKvPageChunk],
        ) -> BorrowedStateOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_import_cachegen_kv_page(
            ctx: *mut BorrowedLlamaContext,
            target: BorrowedKvImportTarget,
            desc: &BorrowedKvPageDesc,
            records: &[BorrowedCacheGenRecordV1],
        ) -> BorrowedStateOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_context_import_checkpoint(
            ctx: *mut BorrowedLlamaContext,
            target: BorrowedCheckpointImportTarget,
            page: &BorrowedKvPageDesc,
            page_payload: &[u8],
            recurrent_state: &[u8],
        ) -> BorrowedStateOpResult;

        /// Move-only host resident prefix cache (`skippy::llama::ResidentPrefixCache`).
        type ResidentPrefixCacheHandle;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn new_resident_prefix_cache(
            ctx: *const BorrowedLlamaContext,
            lane_count: u32,
        ) -> ResidentPrefixCacheResult;

        fn entry_count(self: &ResidentPrefixCacheHandle) -> usize;
        fn reserve_checkpoints(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            max_bytes: u64,
        ) -> BorrowedResidentBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn save_prefix(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            spec: BorrowedResidentSaveSpec,
            prefix_tokens: &[i32],
        ) -> BorrowedResidentSaveResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn save_prefix_checked(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            verify_host: &VerifyWindowHostHandle,
            spec: BorrowedResidentSaveSpec,
            prefix_tokens: &[i32],
        ) -> BorrowedResidentSaveResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn restore_prefix(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            spec: BorrowedResidentRestoreSpec,
            tokens: &[i32],
        ) -> BorrowedStateOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn drop_sequence(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            cache_seq_id: i32,
        ) -> BorrowedResidentDropResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn drop_sequences(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            cache_seq_ids: &[i32],
        ) -> BorrowedResidentDropResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn resident_prefix_bytes(
            self: &ResidentPrefixCacheHandle,
            ctx: *const BorrowedLlamaContext,
            cache_seq_id: i32,
        ) -> BorrowedResidentBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn export_resident_kv_page_layout(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            cache_seq_id: i32,
            query: BorrowedKvPageQuery,
        ) -> BorrowedKvPageLayoutResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn export_resident_kv_page_into(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            cache_seq_id: i32,
            query: BorrowedKvPageQuery,
            output: &mut [u8],
        ) -> BorrowedKvPageExportResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn export_resident_kv_page_component_into(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            cache_seq_id: i32,
            query: BorrowedKvPageQuery,
            role: u32,
            output: &mut [u8],
        ) -> BorrowedKvPageExportResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn resident_recurrent_state_size(
            self: &ResidentPrefixCacheHandle,
            ctx: *const BorrowedLlamaContext,
            cache_seq_id: i32,
        ) -> BorrowedStateBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn export_resident_recurrent_state_into(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            cache_seq_id: i32,
            output: &mut [u8],
        ) -> BorrowedStateBytesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn copy_resident_recurrent_range(
            self: Pin<&mut ResidentPrefixCacheHandle>,
            ctx: *mut BorrowedLlamaContext,
            cache_seq_id: i32,
            offset: usize,
            output: &mut [u8],
        ) -> BorrowedStateOpResult;

        // --- ChatSampler & Stage Execution ---

        /// Opaque borrowed `::ggml_tensor` pointer target.
        type BorrowedGgmlTensor;

        /// Move-only chat sampler (`skippy::llama::ChatSampler`).
        type ChatSamplerHandle;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn create_chat_sampler(
            model: *const BorrowedLlamaModel,
            config: &ChatSamplerConfigRecord,
        ) -> ChatSamplerCreateResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn reconfigure(
            self: Pin<&mut ChatSamplerHandle>,
            model: *const BorrowedLlamaModel,
            config: &ChatSamplerConfigRecord,
        ) -> ChatSamplerOpResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn attach_to_context(
            self: Pin<&mut ChatSamplerHandle>,
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
        ) -> ChatSamplerBoolResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn retire_from_context(
            self: Pin<&mut ChatSamplerHandle>,
            ctx: *mut BorrowedLlamaContext,
            seq_id: i32,
        ) -> ChatSamplerOpResult;

        fn accept_pending(self: Pin<&mut ChatSamplerHandle>, history: &[i32]) -> ChatSamplerOpResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn sample_ith(
            self: Pin<&mut ChatSamplerHandle>,
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            logits_index: i32,
            draw_index: usize,
        ) -> ChatSamplerTokenResult;

        fn force_reasoning_budget(self: Pin<&mut ChatSamplerHandle>) -> bool;
        fn reset(self: Pin<&mut ChatSamplerHandle>, generated_start: u64);
        fn can_reuse_for(
            self: &ChatSamplerHandle,
            requested: &SamplingPolicyRecord,
            has_chat_metadata: bool,
        ) -> ChatSamplerBoolResult;
        fn try_reuse(
            self: Pin<&mut ChatSamplerHandle>,
            requested: &SamplingPolicyRecord,
            has_chat_metadata: bool,
            generated_start: u64,
        ) -> ChatSamplerBoolResult;
        fn mark_verifying(self: Pin<&mut ChatSamplerHandle>);
        fn clear_verifying(self: Pin<&mut ChatSamplerHandle>);
        fn mark_row_valid(self: Pin<&mut ChatSamplerHandle>);
        fn mark_row_invalid(self: Pin<&mut ChatSamplerHandle>);
        fn valid(self: &ChatSamplerHandle) -> bool;
        fn seed(self: &ChatSamplerHandle) -> u32;
        fn metadata(self: &ChatSamplerHandle) -> ChatSamplerMetadataRecord;
        fn last_candidates_into(self: &ChatSamplerHandle, out: &mut Vec<TokenCandidateRecord>) -> ChatSamplerOpResult;

        /// Move-only reusable flat batch scratch (`skippy::llama::NativeBatchScratch`).
        ///
        /// Declared before `VerifyFrameRequestRecord` references `SamplingPolicyRecord` and
        /// `ActivationFrameDescRecord`.
        #[allow(dead_code)]
        type NativeBatchScratchHandle;

        fn new_native_batch_scratch() -> NativeBatchScratchResult;
        fn prepare_single(
            self: Pin<&mut NativeBatchScratchHandle>,
            spec: &SingleBatchSpecRecord,
            tokens: &[i32],
            positions: &[i32],
        ) -> ExecutionOpResult;
        fn token_count(self: &NativeBatchScratchHandle) -> usize;
        fn tokens(self: &NativeBatchScratchHandle) -> &[i32];
        fn positions(self: &NativeBatchScratchHandle) -> &[i32];
        fn logits_flags(self: &NativeBatchScratchHandle) -> &[i8];

        type BorrowedNativeBatchLane = crate::execution_ffi::BorrowedNativeBatchLane;
        type BorrowedNativeIterationItem = crate::execution_ffi::BorrowedNativeIterationItem;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn inspect_stage_capabilities(
            model: *const BorrowedLlamaModel,
            ctx: *const BorrowedLlamaContext,
        ) -> StageCapabilitiesResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn build_batch_stage_environment(
            model: *const BorrowedLlamaModel,
            ctx: *const BorrowedLlamaContext,
            spec: &StageEnvironmentSpecRecord,
        ) -> BatchStageEnvironmentResult;

        fn validate_stage_contract(
            inputs: &StageContractValidationInputsRecord,
            contract_strs: &[&str],
            contract_aux: &[StageContractAuxRange],
            resident_tensor_names: &[&str],
            realized_parameters: &[&str],
        ) -> ExecutionOpResult;

        #[allow(clippy::missing_safety_doc)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn execute_single_step(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            target: &SingleStepContextRecord,
            contract_strs: &[&str],
            contract_aux: &[StageContractAuxRange],
            resident_tensor_names: &[&str],
            realized_parameters: &[&str],
            request: &SingleStepRequestRecord,
            tokens: &[i32],
            positions: &[i32],
            input_payload: &[u8],
            output_boundaries: &[ActivationBoundaryRecord],
            output_frame_descs: &[ActivationFrameDescRecord],
            resolved_parts: &[ActivationResolvedPartRecord],
            pending_optional_parts: &[ActivationPartDescRecord],
            sampler: *mut ChatSamplerHandle,
            session_state: Pin<&mut SessionStateHandle>,
            scratch: Pin<&mut NativeBatchScratchHandle>,
        ) -> SingleStepResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn execute_legacy_decode_batch(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            target: &LegacyBatchTargetRecord,
            lanes: &[BorrowedNativeBatchLane],
            scratch: Pin<&mut NativeBatchScratchHandle>,
        ) -> LegacyBatchResult;

        #[allow(clippy::missing_safety_doc)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn execute_batch_iteration(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            target: &BatchExecutionTargetRecord,
            items: &[BorrowedNativeIterationItem],
            boundaries: &[ActivationBoundaryRecord],
            frame_descs: &[ActivationFrameDescRecord],
            output_plans: &[OutputFramePlanRecord],
            resolved_parts: &[ActivationResolvedPartRecord],
            pending_optional_parts: &[ActivationPartDescRecord],
            scratch: Pin<&mut NativeBatchScratchHandle>,
        ) -> BatchIterationResultRecord;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn copy_batched_export_tensor(
            source_tensor: *const BorrowedGgmlTensor,
            target: &BatchedExportSliceTargetRecord,
            destination_payload: &mut [u8],
        ) -> ExportSliceResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn read_context_activation_frame(
            ctx: *mut BorrowedLlamaContext,
            spec: &ActivationFrameReadoutSpecRecord,
        ) -> ActivationFrameReadoutResult;

        // --- VerifyCheckpointPool, VerifyWindowLedger & MTP ---

        /// Pure-core reusable verify checkpoint buffer (`skippy::VerifyCheckpoint`).
        type VerifyCheckpointHandle;
        /// Pure-core verify checkpoint pool (`skippy::VerifyCheckpointPool`).
        type VerifyCheckpointPoolHandle;
        /// Pure-core verify window ledger (`skippy::VerifyWindowTracker`).
        type VerifyWindowLedgerHandle;
        /// Pure-core MTP sidecar prefix state (`skippy::MtpPrefixState`).
        type MtpPrefixStateHandle;
        /// Native MTP scratch buffer (`skippy::llama::MtpScratch`).
        type MtpScratchHandle;

        type BorrowedMtpTargetHandles = crate::mtp_ffi::BorrowedMtpTargetHandles;
        type BorrowedMtpDeviceTransferConfig = crate::mtp_ffi::BorrowedMtpDeviceTransferConfig;

        fn new_verify_checkpoint() -> VerifyCheckpointCreateResult;
        fn record_inputs(
            self: Pin<&mut VerifyCheckpointHandle>,
            spec: &VerifyCheckpointInputSpecRecord,
            token_ids: &[i32],
            desc_bytes: &[u8],
            payload: &[u8],
        ) -> VerifyWindowOpResult;
        fn assign_state(self: Pin<&mut VerifyCheckpointHandle>, bytes: &[u8]) -> VerifyWindowOpResult;
        fn set_state_offset(self: Pin<&mut VerifyCheckpointHandle>, offset: usize) -> VerifyWindowOpResult;
        fn reset_for_reuse(self: Pin<&mut VerifyCheckpointHandle>);
        fn meta(self: &VerifyCheckpointHandle) -> VerifyCheckpointMetaRecord;
        fn state(self: &VerifyCheckpointHandle) -> &[u8];
        fn token_ids(self: &VerifyCheckpointHandle) -> &[i32];
        fn input_desc_bytes(self: &VerifyCheckpointHandle) -> &[u8];
        fn input_payload(self: &VerifyCheckpointHandle) -> &[u8];
        fn replay_token_range(self: &VerifyCheckpointHandle, target: i32) -> VerifyReplayRangeResult;

        fn new_verify_checkpoint_pool() -> VerifyCheckpointPoolCreateResult;
        fn new_verify_checkpoint_pool_with_limits(
            config: VerifyCheckpointPoolConfigRecord,
        ) -> VerifyCheckpointPoolCreateResult;
        fn acquire(self: Pin<&mut VerifyCheckpointPoolHandle>) -> VerifyCheckpointCreateResult;
        fn recycle(
            self: Pin<&mut VerifyCheckpointPoolHandle>,
            checkpoint: UniquePtr<VerifyCheckpointHandle>,
        ) -> VerifyWindowOpResult;
        fn push_checkpoint(
            self: Pin<&mut VerifyCheckpointPoolHandle>,
            checkpoint: UniquePtr<VerifyCheckpointHandle>,
        ) -> VerifyWindowOpResult;
        fn record_parts(
            self: Pin<&mut VerifyCheckpointPoolHandle>,
            spec: &VerifyCheckpointRecordPartsSpecRecord,
            token_ids: &[i32],
            state: &[u8],
            desc_bytes: &[u8],
            payload: &[u8],
        ) -> VerifyWindowOpResult;
        fn retire_exact(
            self: Pin<&mut VerifyCheckpointPoolHandle>,
            bounds: VerifyWindowBoundsRecord,
        ) -> VerifyWindowOpResult;
        fn find_restore_index(self: &VerifyCheckpointPoolHandle, target: i32) -> VerifyFindSlotResult;
        fn slot_meta(self: &VerifyCheckpointPoolHandle, index: usize) -> VerifyCheckpointMetaRecord;
        fn slot_state(self: &VerifyCheckpointPoolHandle, index: usize) -> &[u8];
        fn slot_token_ids(self: &VerifyCheckpointPoolHandle, index: usize) -> &[i32];
        fn slot_input_desc_bytes(self: &VerifyCheckpointPoolHandle, index: usize) -> &[u8];
        fn slot_input_payload(self: &VerifyCheckpointPoolHandle, index: usize) -> &[u8];
        fn slot_replay_token_range(
            self: &VerifyCheckpointPoolHandle,
            index: usize,
            target: i32,
        ) -> VerifyReplayRangeResult;
        fn clear(self: Pin<&mut VerifyCheckpointPoolHandle>);
        fn active_count(self: &VerifyCheckpointPoolHandle) -> usize;
        fn pooled_count(self: &VerifyCheckpointPoolHandle) -> usize;
        fn active_limit(self: &VerifyCheckpointPoolHandle) -> usize;
        fn pool_depth_limit(self: &VerifyCheckpointPoolHandle) -> usize;

        fn new_verify_window_ledger() -> VerifyWindowLedgerCreateResult;
        fn begin_window(
            self: Pin<&mut VerifyWindowLedgerHandle>,
            spec: &VerifyBeginWindowSpecRecord,
        ) -> VerifyWindowPlanResult;
        fn acquire_checkpoint(self: Pin<&mut VerifyWindowLedgerHandle>) -> VerifyCheckpointCreateResult;
        fn recycle_checkpoint(
            self: Pin<&mut VerifyWindowLedgerHandle>,
            checkpoint: UniquePtr<VerifyCheckpointHandle>,
        ) -> VerifyWindowOpResult;
        fn record_inplace(
            self: Pin<&mut VerifyWindowLedgerHandle>,
            spec: &VerifyCheckpointInputSpecRecord,
            token_ids: &[i32],
            desc_bytes: &[u8],
            payload: &[u8],
        ) -> VerifyWindowOpResult;
        fn should_settle_inplace(self: &VerifyWindowLedgerHandle, current_pos: i32) -> VerifyBoolResult;
        fn settle_inplace_to_checkpoint(
            self: Pin<&mut VerifyWindowLedgerHandle>,
            settled: UniquePtr<VerifyCheckpointHandle>,
        ) -> VerifyWindowOpResult;
        fn settle_inplace_with_state(self: Pin<&mut VerifyWindowLedgerHandle>, state: &[u8]) -> VerifyWindowOpResult;
        fn push_checkpoint(
            self: Pin<&mut VerifyWindowLedgerHandle>,
            checkpoint: UniquePtr<VerifyCheckpointHandle>,
        ) -> VerifyWindowOpResult;
        fn push_checkpoint_parts(
            self: Pin<&mut VerifyWindowLedgerHandle>,
            spec: &VerifyCheckpointRecordPartsSpecRecord,
            token_ids: &[i32],
            state: &[u8],
            desc_bytes: &[u8],
            payload: &[u8],
        ) -> VerifyWindowOpResult;
        fn can_trim_to(self: &VerifyWindowLedgerHandle, request: VerifyTrimRequestRecord) -> VerifyWindowOpResult;
        fn resolve_trim(self: Pin<&mut VerifyWindowLedgerHandle>, current_pos: i32) -> VerifyWindowOpResult;
        fn find_restore_checkpoint(self: &VerifyWindowLedgerHandle, target: i32) -> VerifyRestoreLookupResult;
        fn restore_state(self: &VerifyWindowLedgerHandle, target: i32) -> &[u8];
        fn restore_token_ids(self: &VerifyWindowLedgerHandle, target: i32) -> &[i32];
        fn restore_input_desc_bytes(self: &VerifyWindowLedgerHandle, target: i32) -> &[u8];
        fn restore_input_payload(self: &VerifyWindowLedgerHandle, target: i32) -> &[u8];
        fn restore_replay_token_range(self: &VerifyWindowLedgerHandle, target: i32) -> VerifyReplayRangeResult;
        fn retire_exact(
            self: Pin<&mut VerifyWindowLedgerHandle>,
            spec: &VerifyRetireEligibilitySpecRecord,
        ) -> VerifyWindowOpResult;
        fn clear(self: Pin<&mut VerifyWindowLedgerHandle>);
        fn counters(self: &VerifyWindowLedgerHandle) -> SessionVerifyRollbackCounts;
        fn active_checkpoint_count(self: &VerifyWindowLedgerHandle) -> usize;
        fn pooled_checkpoint_count(self: &VerifyWindowLedgerHandle) -> usize;
        fn has_inplace_window(self: &VerifyWindowLedgerHandle) -> bool;
        fn inplace_meta(self: &VerifyWindowLedgerHandle) -> VerifyCheckpointMetaRecord;
        fn inplace_state(self: &VerifyWindowLedgerHandle) -> &[u8];
        fn inplace_token_ids(self: &VerifyWindowLedgerHandle) -> &[i32];
        fn inplace_input_desc_bytes(self: &VerifyWindowLedgerHandle) -> &[u8];
        fn inplace_input_payload(self: &VerifyWindowLedgerHandle) -> &[u8];
        fn inplace_replay_token_range(self: &VerifyWindowLedgerHandle, target: i32) -> VerifyReplayRangeResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn borrowed_trim_sequence(
            ctx: *mut BorrowedLlamaContext,
            spec: BorrowedTrimSequenceSpecRecord,
        ) -> BorrowedStateOpResult;

        fn staged_abi_version() -> SkippyAbiVersionRecord;
        fn staged_abi_fingerprint() -> u64;
        fn parse_chat_response_json(generated_text: &str, metadata_json: &str, is_partial: bool)
        -> ChatParseJsonResult;
        fn staged_model_input_activation_boundary(model: &StagedModel) -> StagedBoundaryResult;
        fn staged_model_output_activation_boundary(model: &StagedModel) -> StagedBoundaryResult;
        fn staged_model_apply_chat_template_json(
            model: &StagedModel,
            request: &ChatTemplateJsonRequestRecord,
        ) -> ChatTemplateJsonResult;
        fn staged_model_llama_model(model: &StagedModel) -> *const BorrowedLlamaModel;
        fn staged_model_llama_context(model: &StagedModel) -> *mut BorrowedLlamaContext;
        fn staged_model_state_flags(model: &StagedModel) -> StagedModelStateFlagsResult;
        fn staged_model_meta_val_str(model: &StagedModel, key: &str) -> StagedMetaValResult;
        fn staged_session_position(session: &StagedSession) -> i32;
        fn staged_session_set_position(session: Pin<&mut StagedSession>, n_past: i32) -> StagedOpResult;
        fn staged_session_sequence_id(session: &StagedSession) -> i32;
        fn staged_session_begin_external_decode(session: Pin<&mut StagedSession>) -> StagedOpResult;
        fn staged_session_end_external_decode(session: Pin<&mut StagedSession>) -> StagedOpResult;
        fn staged_session_restore_token_history(session: Pin<&mut StagedSession>, tokens: &[i32]) -> StagedOpResult;
        fn staged_session_reset(session: Pin<&mut StagedSession>) -> StagedOpResult;
        fn staged_session_llama_context(session: &StagedSession) -> *mut BorrowedLlamaContext;

        fn new_mtp_prefix_state(init: MtpPrefixStateInitRecord) -> MtpPrefixStateCreateResult;
        fn hidden_width(self: &MtpPrefixStateHandle) -> i32;
        fn next_pos(self: &MtpPrefixStateHandle) -> i32;
        fn prefix_valid(self: &MtpPrefixStateHandle) -> bool;
        fn has_pending_hidden(self: &MtpPrefixStateHandle) -> bool;
        fn has_pending_draft(self: &MtpPrefixStateHandle) -> bool;
        fn pending_draft(self: &MtpPrefixStateHandle) -> MtpPendingDraftRecord;
        fn recent_hidden_start(self: &MtpPrefixStateHandle) -> i32;
        fn recent_hidden_rows(self: &MtpPrefixStateHandle) -> usize;
        fn pending_hidden(self: &MtpPrefixStateHandle) -> &[f32];
        fn seed_hidden(self: &MtpPrefixStateHandle) -> &[f32];
        fn has_recent_hidden_at(self: &MtpPrefixStateHandle, pos: i32) -> MtpBoolResult;
        fn recent_hidden_at(self: &MtpPrefixStateHandle, pos: i32) -> &[f32];
        fn clear(self: Pin<&mut MtpPrefixStateHandle>, session_pos: i32) -> MtpOpResult;
        fn set_pending_hidden(self: Pin<&mut MtpPrefixStateHandle>, row: &[f32]) -> MtpOpResult;
        fn begin_remember_recent_hidden(
            self: Pin<&mut MtpPrefixStateHandle>,
            token_start: i32,
            token_count: usize,
        ) -> MtpIndexResult;
        fn append_recent_hidden_row(self: Pin<&mut MtpPrefixStateHandle>, row: &[f32]) -> MtpOpResult;
        fn abort_remember_recent_hidden(self: Pin<&mut MtpPrefixStateHandle>);
        fn record_pending_draft(self: Pin<&mut MtpPrefixStateHandle>, draft: MtpPendingDraftRecord) -> MtpOpResult;
        fn clear_pending_draft(self: Pin<&mut MtpPrefixStateHandle>);
        fn apply_trim(self: Pin<&mut MtpPrefixStateHandle>, spec: MtpApplyTrimSpecRecord) -> MtpTrimResult;
        fn complete_prime_sync(self: Pin<&mut MtpPrefixStateHandle>, next_pos: i32) -> MtpOpResult;
        fn complete_sync(self: Pin<&mut MtpPrefixStateHandle>, next_pos: i32, mark_prefix_valid: bool) -> MtpOpResult;
        fn invalidate_prefix(self: Pin<&mut MtpPrefixStateHandle>);

        fn plan_mtp_sync(spec: &MtpSyncPlanSpecRecord, token_ids: &[i32]) -> MtpSyncPlanResult;
        fn plan_mtp_propose(spec: &MtpProposePlanSpecRecord) -> MtpProposePlanResult;
        fn plan_mtp_propose_after_row(spec: &MtpProposeAfterRowPlanSpecRecord) -> MtpProposePlanResult;
        fn find_mtp_input_embedding_range(
            desc: &ActivationFrameDescRecord,
            payload: &[u8],
            expected_token_count: usize,
        ) -> MtpSliceRangeResult;
        fn mtp_input_embedding_identity() -> [u8; 32];

        fn new_mtp_scratch() -> MtpScratchCreateResult;
        fn clear(self: Pin<&mut MtpScratchHandle>);

        #[allow(clippy::missing_safety_doc)]
        unsafe fn inspect_mtp_capabilities(handles: BorrowedMtpTargetHandles) -> MtpCapabilitiesResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn configure_nextn_embeddings(
            ctx: *mut BorrowedLlamaContext,
            enabled: bool,
            mask_mode: MtpNextnMaskMode,
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn configure_nextn_device_transfer(config: BorrowedMtpDeviceTransferConfig) -> MtpNativeBoolResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn read_nextn_embeddings_rows(
            ctx: *mut BorrowedLlamaContext,
            slice: MtpNextnRowSliceRecord,
            out: &mut [f32],
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn write_nextn_embeddings_rows(
            ctx: *mut BorrowedLlamaContext,
            slice: MtpNextnRowSliceRecord,
            data: &[f32],
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn greedy_sample_context(
            model: *const BorrowedLlamaModel,
            ctx: *mut BorrowedLlamaContext,
            row_index: i32,
        ) -> MtpNativeTokenResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn clear_mtp_state(
            handles: BorrowedMtpTargetHandles,
            session_pos: i32,
            state: Pin<&mut MtpPrefixStateHandle>,
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn trim_mtp_state(
            handles: BorrowedMtpTargetHandles,
            token_count: i32,
            state: Pin<&mut MtpPrefixStateHandle>,
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn sync_mtp_target_inputs(
            handles: BorrowedMtpTargetHandles,
            input_spec: MtpSyncInputSpecRecord,
            token_ids: &[i32],
            input_embeddings: &[f32],
            state: Pin<&mut MtpPrefixStateHandle>,
            scratch: Pin<&mut MtpScratchHandle>,
        ) -> MtpNativeOpResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn propose_mtp_next_draft(
            handles: BorrowedMtpTargetHandles,
            request: MtpProposeRequestRecord,
            state: Pin<&mut MtpPrefixStateHandle>,
            scratch: Pin<&mut MtpScratchHandle>,
        ) -> MtpNativeDraftResult;
        #[allow(clippy::missing_safety_doc)]
        unsafe fn propose_mtp_after_row(
            handles: BorrowedMtpTargetHandles,
            request: MtpProposeAfterRowRequestRecord,
            state: Pin<&mut MtpPrefixStateHandle>,
            scratch: Pin<&mut MtpScratchHandle>,
        ) -> MtpNativeDraftResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn companion_mtp_context(ctx: *const BorrowedLlamaContext) -> *mut BorrowedLlamaContext;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn configure_external_mtp_capture(ctx: *mut BorrowedLlamaContext, enable: bool) -> MtpNativeOpResult;

        #[allow(clippy::missing_safety_doc)]
        unsafe fn take_external_mtp_embeddings(ctx: *mut BorrowedLlamaContext) -> MtpCaptureTakeResult;
    }

    // The cancellation poll `transcribe` calls back into. cxx turns the one
    // method into the member the C++ side calls on the opaque type.
    extern "Rust" {
        type AsrAbort<'a>;
        fn asr_abort_poll(self: &AsrAbort) -> bool;
    }
}

// The native runtime is single-threaded but not thread-affine: every object
// may be used from any thread as long as calls are serialised, which is what
// moving a Bridge (or a token) to another thread needs.
unsafe impl Send for ffi::Bridge {}
unsafe impl Send for ffi::Model {}
unsafe impl Send for ffi::Session {}

// `skippy::llama::AsrModel` declares itself immutable after construction and
// allocates a decoder state per transcription, so one model may be transcribed
// on several threads at once; its header comment is the authority.
unsafe impl Send for ffi::AsrModel {}
unsafe impl Sync for ffi::AsrModel {}

// `skippy::NgramCache` declares itself *not thread-affine; serialise calls*
// (may move across threads; caller serialises mutating vs read calls via Rust borrows).
unsafe impl Send for ffi::NgramCacheHandle {}

// `skippy::llama::ClefModel` owns one `llama_context`; not thread-affine; caller
// serialises mutating `read` calls.
unsafe impl Send for ffi::ClefModel {}

// `skippy::llama::ModelPackageInfo` is immutable after construction.
unsafe impl Send for ffi::ModelPackageInfo {}
unsafe impl Sync for ffi::ModelPackageInfo {}

// `skippy::llama::LayaModel` owns one `laya_context`; not thread-affine; caller
// serialises mutating `memory` and `read` calls.
unsafe impl Send for ffi::LayaModel {}

// `skippy::TraceCollector` and `skippy::llama::BackendTracingHost` declare
// themselves *thread-safe; lock-free record capture*, so concurrent callers may
// share `&TraceCollectorHandle` across threads.
unsafe impl Send for ffi::TraceCollectorHandle {}
unsafe impl Sync for ffi::TraceCollectorHandle {}

// `skippy::SessionState` declares itself *not thread-affine; serialise calls*
// (may move across threads; caller serialises mutating vs read calls via Rust borrows).
unsafe impl Send for ffi::SessionStateHandle {}

// `skippy::llama::ResidentPrefixCache` declares itself *not thread-affine; serialise calls*
// (may move across threads; caller serialises mutating vs read calls via Rust borrows).
unsafe impl Send for ffi::ResidentPrefixCacheHandle {}

// `skippy::llama::ChatSampler` declares itself *not thread-affine; serialise calls*
// per instance (`llama/stage_execution.h`: concurrent workers require distinct instances).
unsafe impl Send for ffi::ChatSamplerHandle {}

// `skippy::llama::NativeBatchScratch` declares itself *not thread-affine; serialise calls*.
unsafe impl Send for ffi::NativeBatchScratchHandle {}

// `skippy::VerifyCheckpoint` declares itself *not thread-affine; serialise calls*.
unsafe impl Send for ffi::VerifyCheckpointHandle {}

// `skippy::VerifyCheckpointPool` declares itself *not thread-affine; serialise calls*.
unsafe impl Send for ffi::VerifyCheckpointPoolHandle {}

// `skippy::VerifyWindowTracker` declares itself *not thread-affine; serialise calls*.
unsafe impl Send for ffi::VerifyWindowLedgerHandle {}

// `skippy::MtpPrefixState` declares itself *not thread-affine; serialise calls*.
unsafe impl Send for ffi::MtpPrefixStateHandle {}

// `skippy::llama::MtpScratch` declares itself *not thread-affine; serialise calls*.
unsafe impl Send for ffi::MtpScratchHandle {}

// `skippy::llama::VerifyWindowHostState` declares itself *not thread-affine; serialise calls*.
unsafe impl Send for ffi::VerifyWindowHostHandle {}

pub mod mtp_ffi {
    use crate::ffi::BorrowedLlamaContext;

    /// C-ABI layout matching `skippy::ffi::BorrowedMtpTargetHandles`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct BorrowedMtpTargetHandles {
        pub target_ctx: *mut BorrowedLlamaContext,
        pub mtp_ctx: *mut BorrowedLlamaContext,
        pub sequence_id: i32,
        pub is_terminal_stage: bool,
    }

    // SAFETY: `BorrowedMtpTargetHandles` matches `skippy::ffi::BorrowedMtpTargetHandles`
    // in layout and is trivially copyable across FFI for the duration of a synchronous call.
    unsafe impl cxx::ExternType for BorrowedMtpTargetHandles {
        type Id = cxx::type_id!("skippy::ffi::BorrowedMtpTargetHandles");
        type Kind = cxx::kind::Trivial;
    }

    /// C-ABI layout matching `skippy::ffi::BorrowedMtpDeviceTransferConfig`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct BorrowedMtpDeviceTransferConfig {
        pub target_ctx: *mut BorrowedLlamaContext,
        pub mtp_ctx: *mut BorrowedLlamaContext,
        pub enabled: bool,
    }

    // SAFETY: `BorrowedMtpDeviceTransferConfig` matches `skippy::ffi::BorrowedMtpDeviceTransferConfig`
    // in layout and is trivially copyable across FFI for the duration of a synchronous call.
    unsafe impl cxx::ExternType for BorrowedMtpDeviceTransferConfig {
        type Id = cxx::type_id!("skippy::ffi::BorrowedMtpDeviceTransferConfig");
        type Kind = cxx::kind::Trivial;
    }
}

impl Default for ffi::BackendSamplerStatus {
    fn default() -> Self {
        Self::Detached
    }
}

impl Default for ffi::ReasoningBudgetState {
    fn default() -> Self {
        Self::Idle
    }
}

impl Default for ffi::VerifyWindowMode {
    fn default() -> Self {
        Self::InPlace
    }
}

impl Default for ffi::MtpChainingMode {
    fn default() -> Self {
        Self::SingleHead
    }
}

impl Default for ffi::MtpProposeMode {
    fn default() -> Self {
        Self::Skip
    }
}

pub mod execution_ffi {
    use crate::ffi::{ChatSamplerHandle, SessionStateHandle};

    /// C-ABI layout matching `skippy::ffi::BorrowedNativeBatchLane`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct BorrowedNativeBatchLane {
        pub session_handle_id: u64,
        pub context_id: u64,
        pub stage_model_id: u64,
        pub sequence_id: i32,
        pub token_id: i32,
        pub has_top_logprobs: bool,
        pub top_logprobs: u32,
        pub record_signal: bool,
        pub session_state: *mut SessionStateHandle,
        pub sampler: *mut ChatSamplerHandle,
    }

    // SAFETY: `BorrowedNativeBatchLane` matches `skippy::ffi::BorrowedNativeBatchLane`
    // in layout and is trivially copyable across FFI for the duration of a synchronous call.
    unsafe impl cxx::ExternType for BorrowedNativeBatchLane {
        type Id = cxx::type_id!("skippy::ffi::BorrowedNativeBatchLane");
        type Kind = cxx::kind::Trivial;
    }

    /// C-ABI layout matching `skippy::ffi::BorrowedNativeIterationItem`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct BorrowedNativeIterationItem {
        pub session_handle_id: u64,
        pub context_id: u64,
        pub stage_model_id: u64,
        pub sequence_id: i32,
        pub tokens_ptr: *const i32,
        pub tokens_len: usize,
        pub positions_ptr: *const i32,
        pub positions_len: usize,
        pub sample_last: bool,
        pub has_readout: bool,
        pub readout_tokens_ptr: *const i32,
        pub readout_tokens_len: usize,
        pub readout_output_capacity: usize,
        pub readout_scores_ptr: *mut f32,
        pub readout_scores_len: usize,
        pub has_top_logprobs: bool,
        pub top_logprobs: u32,
        pub record_signal: bool,
        pub has_input_desc: bool,
        pub input_desc_index: usize,
        pub input_payload_ptr: *const u8,
        pub input_payload_len: usize,
        pub has_output_plan: bool,
        pub output_plan_index: usize,
        pub session_state: *mut SessionStateHandle,
        pub sampler: *mut ChatSamplerHandle,
    }

    // SAFETY: `BorrowedNativeIterationItem` matches `skippy::ffi::BorrowedNativeIterationItem`
    // in layout and is trivially copyable across FFI for the duration of a synchronous call.
    unsafe impl cxx::ExternType for BorrowedNativeIterationItem {
        type Id = cxx::type_id!("skippy::ffi::BorrowedNativeIterationItem");
        type Kind = cxx::kind::Trivial;
    }
}

/// The caller's cancellation poll, borrowed for one `transcribe` call. C++
/// reaches the closure only through `asr_abort_poll`.
pub struct AsrAbort<'a>(&'a (dyn Fn() -> bool + Sync));

impl<'a> AsrAbort<'a> {
    pub fn new(poll: &'a (dyn Fn() -> bool + Sync)) -> Self {
        Self(poll)
    }

    fn asr_abort_poll(&self) -> bool {
        // A panicking poll cannot unwind into C, so it is treated as a request to cancel.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.0)())).unwrap_or(true)
    }
}

pub mod cachegen_ffi {
    use std::ffi::c_void;

    /// C-ABI layout matching `llama_cachegen_record_v1` / `skippy::ffi::BorrowedCacheGenRecordV1`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct BorrowedCacheGenRecordV1 {
        pub abi_version: u32,
        pub kind: u32,
        pub element_bytes: u32,
        pub reserved0: u32,
        pub output_offset: u64,
        pub decoded_bytes: u64,
        pub token_count: u64,
        pub token_start: u64,
        pub total_tokens: u64,
        pub payload: *const c_void,
        pub payload_bytes: usize,
    }

    // SAFETY: `BorrowedCacheGenRecordV1` matches the `#[repr(C)]` layout of
    // `skippy::ffi::BorrowedCacheGenRecordV1` (exact field order/widths as
    // `llama_cachegen_record_v1`) and is trivially copyable across FFI.
    unsafe impl cxx::ExternType for BorrowedCacheGenRecordV1 {
        type Id = cxx::type_id!("skippy::ffi::BorrowedCacheGenRecordV1");
        type Kind = cxx::kind::Trivial;
    }

    const _: () = {
        use std::mem::{align_of, offset_of, size_of};

        assert!(size_of::<BorrowedCacheGenRecordV1>() == 72);
        assert!(align_of::<BorrowedCacheGenRecordV1>() == 8);
        assert!(offset_of!(BorrowedCacheGenRecordV1, abi_version) == 0);
        assert!(offset_of!(BorrowedCacheGenRecordV1, kind) == 4);
        assert!(offset_of!(BorrowedCacheGenRecordV1, element_bytes) == 8);
        assert!(offset_of!(BorrowedCacheGenRecordV1, reserved0) == 12);
        assert!(offset_of!(BorrowedCacheGenRecordV1, output_offset) == 16);
        assert!(offset_of!(BorrowedCacheGenRecordV1, decoded_bytes) == 24);
        assert!(offset_of!(BorrowedCacheGenRecordV1, token_count) == 32);
        assert!(offset_of!(BorrowedCacheGenRecordV1, token_start) == 40);
        assert!(offset_of!(BorrowedCacheGenRecordV1, total_tokens) == 48);
        assert!(offset_of!(BorrowedCacheGenRecordV1, payload) == 56);
        assert!(offset_of!(BorrowedCacheGenRecordV1, payload_bytes) == 64);
    };
}

pub mod kv_chunk_ffi {
    use std::ffi::c_void;

    /// C-ABI layout matching `llama_kv_page_chunk` / `skippy::ffi::BorrowedKvPageChunk`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct BorrowedKvPageChunk {
        pub data: *const c_void,
        pub bytes: usize,
    }

    // SAFETY: `BorrowedKvPageChunk` matches the `#[repr(C)]` layout of
    // `skippy::ffi::BorrowedKvPageChunk` (matching `llama_kv_page_chunk`)
    // and is trivially copyable across FFI.
    unsafe impl cxx::ExternType for BorrowedKvPageChunk {
        type Id = cxx::type_id!("skippy::ffi::BorrowedKvPageChunk");
        type Kind = cxx::kind::Trivial;
    }

    const _: () = {
        use std::mem::{align_of, offset_of, size_of};

        assert!(size_of::<BorrowedKvPageChunk>() == 16);
        assert!(align_of::<BorrowedKvPageChunk>() == 8);
        assert!(offset_of!(BorrowedKvPageChunk, data) == 0);
        assert!(offset_of!(BorrowedKvPageChunk, bytes) == 8);
    };
}

pub use ffi::*;

pub mod events;
pub mod receipts;

/// The cxx version these bindings were generated with; `UniquePtr` lives here.
pub use cxx;

/// Binds the llama.cpp entry points `skippy_llama` calls to a runtime loaded
/// after the process starts. Built by the `dynamic-loader` feature: the crate
/// then links no llama.cpp, `cpp/dynamic_stubs.cpp` defines every entry point
/// `skippy_llama` references behind an atomic function pointer, and
/// [`dynamic::bind_dynamic_symbols`] fills them from the libraries the host
/// loaded. A stub called before that prints its symbol and aborts, so nothing
/// ever calls through a null pointer.
#[cfg(feature = "dynamic-loader")]
pub mod dynamic {
    use std::ffi::{CStr, c_char, c_void};

    /// Resolves a NUL-terminated native symbol name to the address of the
    /// function it names, or null when the loaded runtime does not export it.
    pub type Lookup = unsafe extern "C" fn(name: *const c_char, context: *const c_void) -> *const c_void;

    unsafe extern "C" {
        // Defined in cpp/dynamic_stubs.cpp, or in bridge.cpp for a build without
        // llama.cpp headers: resolves every entry point first and binds none
        // unless all of them resolve.
        fn skippy_sys_bind_dynamic_symbols(lookup: Lookup, context: *const c_void) -> bool;
        fn skippy_sys_dynamic_whisper_available() -> bool;
        fn skippy_sys_dynamic_laya_available() -> bool;
        fn skippy_sys_dynamic_diffusion_available() -> bool;
    }

    /// Binds every llama.cpp entry point `skippy_llama` calls to what `lookup`
    /// resolves, and the whisper ones when the runtime has all of them.
    /// Returns false, binding nothing, when any llama.cpp entry point is
    /// missing; the missing names are on stderr. A runtime that fails here was
    /// not built for this `skippy_llama`, and the first call into it would
    /// otherwise abort. A runtime without speech recognition still binds.
    pub fn bind_dynamic_symbols<L: FnMut(&CStr) -> *const c_void>(mut lookup: L) -> bool {
        unsafe extern "C" fn trampoline<L: FnMut(&CStr) -> *const c_void>(
            name: *const c_char,
            context: *const c_void,
        ) -> *const c_void {
            // SAFETY: `context` is the `&mut lookup` bind_dynamic_symbols sends
            // with this call and it lives for the whole call, exclusively; `name`
            // is one of the NUL-terminated literals in the stub table.
            unsafe { (*context.cast_mut().cast::<L>())(CStr::from_ptr(name)) }
        }
        // SAFETY: the trampoline reads `context` only as the `&mut lookup` sent with it.
        unsafe { skippy_sys_bind_dynamic_symbols(trampoline::<L>, std::ptr::from_mut(&mut lookup).cast()) }
    }

    /// Whether the bound runtime exports the whisper entry points: false before
    /// a bind, after a bind whose runtime lacks speech recognition, and in a
    /// build without a whisper.cpp checkout. The bridge folds it into
    /// `asr_supported`.
    pub fn whisper_available() -> bool {
        unsafe { skippy_sys_dynamic_whisper_available() }
    }

    /// Whether the bound runtime exports the Laya C ABI entry points.
    pub fn laya_available() -> bool {
        unsafe { skippy_sys_dynamic_laya_available() }
    }

    /// Whether the bound runtime exports the DiffusionGemma system-one entry points.
    pub fn diffusion_available() -> bool {
        unsafe { skippy_sys_dynamic_diffusion_available() }
    }
}
