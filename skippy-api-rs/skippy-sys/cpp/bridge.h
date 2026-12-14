#pragma once

// The cxx-facing facade over NativeRuntime<LlamaBackend>.
//
// Ownership:
//   Bridge            owns the runtime (pimpl, so this header never sees llama.h)
//   Model / Session   skippy's own non-forgeable tokens; Rust holds them in
//                     UniquePtr and gives them back to unload/release
// Shared enums and structs below are defined by the cxx bridge (lib.rs); the
// generated header completes them. Nothing here throws: every status is a
// return value.

#include "activation_layout.h"
#include "chat_sampling.h"
#include "laya.h"
#include "model_package.h"
#include "mtp_draft.h"
#include "ngram_cache.h"
#include "runtime.h"
#include "sampling_policy.h"
#include "session_state.h"
#include "signals.h"
#include "stage_execution.h"
#include "tracing.h"
#include "types.h"
#include "verify_window.h"

#include "events_types.h"
#include "rust/cxx.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

// SKIPPY_SYS_CORE_ONLY (build.rs: `dynamic-loader` without a prepared llama.cpp
// checkout) compiles this bridge against skippy_core alone: the handles below
// own nothing and bridge.cpp answers every call with a typed failure.
#if !defined(SKIPPY_SYS_CORE_ONLY)
struct ggml_tensor;
struct llama_model;
struct llama_context;
#include "llama/asr.h"
#include "llama/chat_sampling.h"
#include "llama/clef.h"
#include "llama/devices.h"
#include "llama/kv_pages.h"
#include "llama/laya.h"
#include "llama/logprobs.h"
#include "llama/model_package.h"
#include "llama/resident_prefix.h"
#include "llama/signals.h"
#include "llama/stage_chain.h"
#include "llama/stage_execution.h"
#include "llama/staged.h"
#include "llama/tracing.h"
#include "llama/workloads.h"
#endif

namespace skippy::ffi {

enum class RuntimeStatus : std::uint8_t;
enum class WorkloadStatus : std::uint8_t;
struct SessionConfig;
struct ModelResult;
struct SessionResult;
struct WorkloadResult;
struct EmbedResult;
struct RerankBatchResult;
struct RerankResult;
struct StagePlanInfo;
struct PlanStagesResult;
struct ChainValidation;
struct StagedModelResult;
struct StagedSessionResult;
struct ChainResult;
struct ChainRunResult;
struct ReadoutResult;
struct StagedEmbedResult;
enum class StagedTristateOverride : std::uint8_t;
enum class StagedModelLoadMode : std::uint8_t;
enum class StagedMtpSourceMode : std::uint8_t;
enum class StagedModelSplitMode : std::uint8_t;
struct SkippyAbiVersionRecord;
struct StagedOpResult;
struct StagedOpenConfigRecord;
struct ActivationBoundaryDescRecord;
struct StagedBoundaryResult;
struct StagedModelStateFlagsResult;
struct StagedMetaValResult;
struct ChatTemplateJsonRequestRecord;
struct ChatTemplateJsonResult;
struct ChatParseJsonResult;
enum class ModelFamily : ::std::uint8_t;
struct EncodeResult;
enum class AsrStatus : std::uint8_t;
struct AsrModelInfo;
struct AsrTranscribeOptions;
struct TranscriptSegment;
struct AsrDecodeResult;
struct AsrModelResult;
struct AsrTranscribeResult;
struct AsrAbort;
enum class ClefStatus : std::uint8_t;
enum class ClefOrder : std::int32_t;
struct ClefMetadataEntry;
struct ClefModelInfo;
struct ClefModelResult;
struct ClefPlanResult;
struct ClefReadResult;
enum class NgramStatus : std::uint8_t;
struct NgramCacheResult;
struct NgramOpResult;
struct NgramDraftResult;
enum class BackendDeviceType : std::uint8_t;
enum class DeviceStatus : std::uint8_t;
struct BackendDeviceInfo;
struct BackendDevicesResult;
enum class LogprobStatus : std::uint8_t;
struct TokenLogprobEntry;
struct TokenLogprobsResult;
enum class SignalStatus : std::uint8_t;
struct TokenSignalRecord;
struct GenerationSignalWindowRecord;
struct TokenSignalResult;
struct SignalWindowResult;
enum class VocabStatus : std::uint8_t;
struct VocabTokenizeResult;
struct VocabDetokenizeResult;
struct VocabBoolResult;
enum class PackageTensorRole : std::uint8_t;
enum class PackageStatus : std::uint8_t;
struct PackageTensorInfo;
struct ModelPackageOpenResult;
struct ModelPackageTensorResult;
struct PackageWriteResult;
enum class LayaStatus : std::uint8_t;
enum class LayaQuestionType : std::int32_t;
struct LayaModelInfo;
struct LayaMemoryInfo;
struct LayaSequence;
struct LayaModelResult;
struct LayaMemoryResult;
struct LayaTokenizeResult;
struct LayaReadResult;
enum class SystemOneStatus : std::uint8_t;
struct SystemOneSlot;
struct SystemOneCanvasLengthResult;
struct SystemOneReadResult;
enum class BorrowedWorkloadStatus : std::uint8_t;
struct BorrowedWorkloadInfoResult;
struct BorrowedEmbedResult;
struct BorrowedEmbedBatchCapacityResult;
struct BorrowedRerankResult;
struct BorrowedEncodeResult;
struct StagePlannerTensorInput;
struct StagePlannerProfileInput;
struct StagePlannerConfigInput;
struct StageLayerRange;
struct StageValueBinding;
struct StageProfileFrontier;
struct RealizedStagePlanRecord;
struct StagePlanBatchResult;

// --- Tracing ---
enum class GpuOpClass : std::uint8_t;
enum class TracingStatus : std::uint8_t;
struct NativeSpanRecord;
struct GpuCommandTimingRecord;
struct TraceCollectorResult;
struct TraceOpResult;
struct TraceRecordResult;
struct TraceSpansResult;
struct GpuTimingsResult;

// --- ChatSampler & Stage Execution ---
enum class SamplerKind : std::int32_t;
enum class MirostatMode : std::uint8_t;
enum class GrammarTriggerKind : std::uint8_t;
enum class BackendSamplerStatus : std::uint8_t;
enum class ReasoningBudgetState : std::uint8_t;
enum class ChatSamplerStatus : std::uint8_t;
struct LogitBiasRecord;
struct SamplingPolicyRecord;
struct GrammarTriggerRecord;
struct ChatSamplingMetadataRecord;
struct ChatSamplerConfigRecord;
struct ChatSamplerMetadataRecord;
struct TokenCandidateRecord;
struct ChatSamplerCreateResult;
struct ChatSamplerOpResult;
struct ChatSamplerBoolResult;
struct ChatSamplerTokenResult;
enum class ExecutionStatus : std::uint8_t;
enum class StagePlanRejectCode : std::uint8_t;
enum class ExecutionPhaseHint : std::uint8_t;
enum class ExecutionProfileKind : std::uint8_t;
enum class SingleStepKind : std::uint8_t;
enum class StageInputSource : std::uint8_t;
enum class ExportSliceTransferKind : std::uint8_t;
struct StageExecutionRoleRecord;
struct CausalReadoutCapabilitiesRecord;
struct NativeStageCapabilitiesRecord;
struct StageCapabilitiesResult;
struct StageEnvironmentSpecRecord;
struct BatchStageEnvironmentResult;
struct ActivationBlockSpecRecord;
struct ActivationPartSpecRecord;
struct ActivationBoundaryRecord;
struct ActivationPartDescRecord;
struct ActivationFrameDescRecord;
struct ActivationResolvedPartRecord;
struct OutputFramePlanRecord;
struct ActivationInputValidationRecord;
struct StageContractAuxRange;
struct StageExecutionContractRecord;
struct StageContractValidationInputsRecord;
struct ExecutionOpResult;
struct NativeBatchScratchResult;
struct SingleBatchSpecRecord;
struct SingleStepContextRecord;
struct SingleStepRequestRecord;
struct SingleStepPlanRecord;
struct SingleStepResult;
struct LegacyBatchTargetRecord;
struct LegacyBatchLaneResultRecord;
struct LegacyBatchResult;
struct BatchExecutionTargetRecord;
struct BatchFrontierCopySliceRecord;
struct BatchFrontierPartPlanRecord;
struct BatchIterationPlanRecord;
struct BatchIterationOptLogprobsRecord;
struct BatchIterationOptSignalRecord;
struct BatchIterationPayloadRecord;
struct BatchSampledOutcomeRecord;
struct BatchIterationResultRecord;
struct BatchedExportSliceTargetRecord;
struct ExportSliceOpRecord;
struct ExportSliceResult;
struct ActivationFrameReadoutSpecRecord;
struct ActivationFrameReadoutResult;

// --- VerifyCheckpointPool, VerifyWindowLedger & MTP ---
struct BorrowedStateOpResult;
enum class VerifyWindowStatus : std::uint8_t;
enum class VerifyWindowMode : std::uint8_t;
struct VerifyWindowBoundsRecord;
struct VerifyRollbackEligibilityRecord;
struct VerifyCheckpointPoolConfigRecord;
struct VerifyCheckpointInputSpecRecord;
struct VerifyCheckpointRecordPartsSpecRecord;
struct VerifyCheckpointMetaRecord;
struct VerifyTrimRequestRecord;
struct VerifyBeginWindowSpecRecord;
struct VerifyRetireEligibilitySpecRecord;
struct VerifyWindowPlanRecord;
struct VerifyCheckpointCreateResult;
struct VerifyCheckpointPoolCreateResult;
struct VerifyWindowLedgerCreateResult;
struct VerifyWindowOpResult;
struct VerifyBoolResult;
struct VerifyReplayRangeResult;
struct VerifyFindSlotResult;
struct VerifyRestoreLookupResult;
struct VerifyWindowPlanResult;
struct VerifyRetireSpecRecord;
struct BorrowedTrimSequenceSpecRecord;
struct StagedVerifyRollbackCountsResult;
struct VerifyWindowHostResult;
struct VerifyFrameRequestRecord;
struct VerifyFrameResult;
class SessionStateHandle;

enum class MtpDraftStatus : std::uint8_t;
enum class MtpChainingMode : std::uint8_t;
enum class MtpSyncAction : std::uint8_t;
enum class MtpPendingDraftDisposition : std::uint8_t;
enum class MtpProposeMode : std::uint8_t;
enum class MtpTrimDecision : std::uint8_t;
enum class MtpErrorCode : std::uint8_t;
enum class MtpNextnMaskMode : std::uint8_t;
struct MtpDraftProposalRecord;
struct MtpPendingDraftRecord;
struct MtpRuntimeCapabilitiesRecord;
struct MtpSyncDecodeRowRecord;
struct MtpSyncPlanSpecRecord;
struct MtpSyncPlanRecord;
struct MtpProposePlanSpecRecord;
struct MtpProposeAfterRowPlanSpecRecord;
struct MtpProposePlanRecord;
struct MtpPrefixStateInitRecord;
struct MtpApplyTrimSpecRecord;
struct MtpNextnRowSliceRecord;
struct MtpSyncInputSpecRecord;
struct MtpProposeRequestRecord;
struct MtpProposeAfterRowRequestRecord;
struct MtpPrefixStateCreateResult;
struct MtpOpResult;
struct MtpBoolResult;
struct MtpIndexResult;
struct MtpTrimResult;
struct MtpSyncPlanResult;
struct MtpProposePlanResult;
struct MtpSliceRangeResult;
struct MtpScratchCreateResult;
struct MtpCapabilitiesResult;
struct MtpNativeOpResult;
struct MtpNativeBoolResult;
struct MtpNativeTokenResult;
struct MtpNativeDraftResult;
struct MtpCaptureTakeResult;

#if defined(SKIPPY_SYS_CORE_ONLY)
struct BorrowedLlamaModel {};
struct BorrowedLlamaContext {};
struct BorrowedGgmlTensor {};
class StageChainHandle {
public:
    StageChainHandle() = default;
};

class StagedModel {
public:
    StagedModel() = default;
};

class StagedSession {
public:
    StagedSession() = default;
};

/// Owns nothing, like the handles above: no ASR model can be opened without
/// llama.cpp headers, and transcribe answers as every other call here does.
class AsrModel {
public:
    AsrModel() = default;

    [[nodiscard]] AsrTranscribeResult transcribe(rust::Slice<const float> samples,
                                                 const AsrTranscribeOptions& options,
                                                 AsrAbort& abort) const noexcept;
};

class ClefModel {
public:
    ClefModel() = default;

    [[nodiscard]] ClefPlanResult plan(rust::Str request_json) const noexcept;
    [[nodiscard]] ClefReadResult read(rust::Str request_json) noexcept;
};

class ModelPackageInfo {
public:
    ModelPackageInfo() = default;

    [[nodiscard]] std::size_t tensor_count() const noexcept;
    [[nodiscard]] ModelPackageTensorResult tensor_at(std::size_t index) const noexcept;
};

class LayaModel {
public:
    LayaModel() = default;

    [[nodiscard]] LayaMemoryResult memory() noexcept;
    [[nodiscard]] LayaTokenizeResult tokenize(rust::Str text) const noexcept;
    [[nodiscard]] LayaReadResult read(rust::Slice<const std::int32_t> tokens,
                                      rust::Slice<const std::int32_t> marker_positions,
                                      rust::Slice<const LayaSequence> sequences) noexcept;
};

class ChatSamplerHandle {
public:
    ChatSamplerHandle() noexcept = default;

    [[nodiscard]] ChatSamplerOpResult reconfigure(const BorrowedLlamaModel* model,
                                                  const ChatSamplerConfigRecord& config) noexcept;
    [[nodiscard]] ChatSamplerBoolResult attach_to_context(BorrowedLlamaContext* ctx,
                                                          std::int32_t seq_id) noexcept;
    [[nodiscard]] ChatSamplerOpResult retire_from_context(BorrowedLlamaContext* ctx,
                                                          std::int32_t seq_id) noexcept;
    [[nodiscard]] ChatSamplerOpResult
    accept_pending(rust::Slice<const std::int32_t> history) noexcept;
    [[nodiscard]] ChatSamplerTokenResult sample_ith(const BorrowedLlamaModel* model,
                                                    BorrowedLlamaContext* ctx,
                                                    std::int32_t logits_index,
                                                    std::size_t draw_index) noexcept;
    [[nodiscard]] bool force_reasoning_budget() noexcept;
    void reset(std::uint64_t generated_start) noexcept;
    [[nodiscard]] ChatSamplerBoolResult can_reuse_for(const SamplingPolicyRecord& requested,
                                                      bool has_chat_metadata) const noexcept;
    [[nodiscard]] ChatSamplerBoolResult try_reuse(const SamplingPolicyRecord& requested,
                                                  bool has_chat_metadata,
                                                  std::uint64_t generated_start) noexcept;
    void mark_verifying() noexcept;
    void clear_verifying() noexcept;
    void mark_row_valid() noexcept;
    void mark_row_invalid() noexcept;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] std::uint32_t seed() const noexcept;
    [[nodiscard]] ChatSamplerMetadataRecord metadata() const noexcept;
    [[nodiscard]] ChatSamplerOpResult
    last_candidates_into(rust::Vec<TokenCandidateRecord>& out) const noexcept;
};

class NativeBatchScratchHandle {
public:
    NativeBatchScratchHandle() noexcept = default;

    [[nodiscard]] ExecutionOpResult
    prepare_single(const SingleBatchSpecRecord& spec, rust::Slice<const std::int32_t> tokens,
                   rust::Slice<const std::int32_t> positions) noexcept;
    [[nodiscard]] std::size_t token_count() const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t> tokens() const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t> positions() const noexcept;
    [[nodiscard]] rust::Slice<const std::int8_t> logits_flags() const noexcept;
};

class MtpScratchHandle {
public:
    MtpScratchHandle();
    ~MtpScratchHandle();

    MtpScratchHandle(const MtpScratchHandle&) = delete;
    MtpScratchHandle& operator=(const MtpScratchHandle&) = delete;

    void clear() noexcept;

    struct Impl;
    [[nodiscard]] Impl& impl() noexcept { return *impl_; }
    [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};
#else
/// Thin owners so the cxx bridge can hold a stage in a UniquePtr.
/// Owns a chain of stages; cxx holds it behind a Box because it is move-only.
class StageChainHandle {
public:
    StageChainHandle() = default;
    explicit StageChainHandle(skippy::llama::StageChain chain) noexcept
        : chain_(std::move(chain)) {}
    [[nodiscard]] skippy::llama::StageChain& get() noexcept { return chain_; }

private:
    skippy::llama::StageChain chain_;
};

class StagedModel {
public:
    explicit StagedModel(skippy::llama::StagedModel model) noexcept : model_(std::move(model)) {}
    [[nodiscard]] const skippy::llama::StagedModel& get() const noexcept { return model_; }
    [[nodiscard]] skippy::llama::StagedModel& get() noexcept { return model_; }

private:
    skippy::llama::StagedModel model_;
};

class StagedSession {
public:
    explicit StagedSession(skippy::llama::StagedSession session) noexcept
        : session_(std::move(session)) {}
    [[nodiscard]] skippy::llama::StagedSession& get() noexcept { return session_; }
    [[nodiscard]] const skippy::llama::StagedSession& get() const noexcept { return session_; }

private:
    skippy::llama::StagedSession session_;
};

/// Thin owner so the cxx bridge can hold an ASR model in a UniquePtr. The
/// model is immutable once open, so every method is const.
class AsrModel {
public:
    explicit AsrModel(skippy::llama::AsrModel model) noexcept : model_(std::move(model)) {}
    [[nodiscard]] const skippy::llama::AsrModel& get() const noexcept { return model_; }

    [[nodiscard]] AsrTranscribeResult transcribe(rust::Slice<const float> samples,
                                                 const AsrTranscribeOptions& options,
                                                 AsrAbort& abort) const noexcept;

private:
    skippy::llama::AsrModel model_;
};

/// Thin owner so the cxx bridge can hold a Clef model in a UniquePtr.
class ClefModel {
public:
    explicit ClefModel(skippy::llama::ClefModel model) noexcept : model_(std::move(model)) {}
    [[nodiscard]] const skippy::llama::ClefModel& get() const noexcept { return model_; }

    [[nodiscard]] ClefPlanResult plan(rust::Str request_json) const noexcept;
    [[nodiscard]] ClefReadResult read(rust::Str request_json) noexcept;

private:
    skippy::llama::ClefModel model_;
};

using BorrowedLlamaModel = ::llama_model;
using BorrowedLlamaContext = ::llama_context;
using BorrowedGgmlTensor = ::ggml_tensor;

/// Thin owner so the cxx bridge can hold a `ChatSampler` in a UniquePtr.
/// Threading: *not thread-affine; serialise calls* per instance.
class ChatSamplerHandle {
public:
    explicit ChatSamplerHandle(skippy::llama::ChatSampler sampler) noexcept
        : sampler_(std::move(sampler)) {}

    [[nodiscard]] skippy::llama::ChatSampler& get() noexcept { return sampler_; }
    [[nodiscard]] const skippy::llama::ChatSampler& get() const noexcept { return sampler_; }

    [[nodiscard]] ChatSamplerOpResult reconfigure(const BorrowedLlamaModel* model,
                                                  const ChatSamplerConfigRecord& config) noexcept;
    [[nodiscard]] ChatSamplerBoolResult attach_to_context(BorrowedLlamaContext* ctx,
                                                          std::int32_t seq_id) noexcept;
    [[nodiscard]] ChatSamplerOpResult retire_from_context(BorrowedLlamaContext* ctx,
                                                          std::int32_t seq_id) noexcept;
    [[nodiscard]] ChatSamplerOpResult
    accept_pending(rust::Slice<const std::int32_t> history) noexcept;
    [[nodiscard]] ChatSamplerTokenResult sample_ith(const BorrowedLlamaModel* model,
                                                    BorrowedLlamaContext* ctx,
                                                    std::int32_t logits_index,
                                                    std::size_t draw_index) noexcept;
    [[nodiscard]] bool force_reasoning_budget() noexcept;
    void reset(std::uint64_t generated_start) noexcept;
    [[nodiscard]] ChatSamplerBoolResult can_reuse_for(const SamplingPolicyRecord& requested,
                                                      bool has_chat_metadata) const noexcept;
    [[nodiscard]] ChatSamplerBoolResult try_reuse(const SamplingPolicyRecord& requested,
                                                  bool has_chat_metadata,
                                                  std::uint64_t generated_start) noexcept;
    void mark_verifying() noexcept;
    void clear_verifying() noexcept;
    void mark_row_valid() noexcept;
    void mark_row_invalid() noexcept;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] std::uint32_t seed() const noexcept;
    [[nodiscard]] ChatSamplerMetadataRecord metadata() const noexcept;
    [[nodiscard]] ChatSamplerOpResult
    last_candidates_into(rust::Vec<TokenCandidateRecord>& out) const noexcept;

private:
    skippy::llama::ChatSampler sampler_;
    std::vector<Token> token_scratch_;
};

/// Move-only reusable flat batch scratch (`skippy::llama::NativeBatchScratch`).
/// Threading: *not thread-affine; serialise calls*.
class NativeBatchScratchHandle {
public:
    NativeBatchScratchHandle() noexcept = default;

    [[nodiscard]] skippy::llama::NativeBatchScratch& get() noexcept { return scratch_; }
    [[nodiscard]] const skippy::llama::NativeBatchScratch& get() const noexcept { return scratch_; }

    [[nodiscard]] ExecutionOpResult
    prepare_single(const SingleBatchSpecRecord& spec, rust::Slice<const std::int32_t> tokens,
                   rust::Slice<const std::int32_t> positions) noexcept;
    [[nodiscard]] std::size_t token_count() const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t> tokens() const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t> positions() const noexcept;
    [[nodiscard]] rust::Slice<const std::int8_t> logits_flags() const noexcept;

private:
    skippy::llama::NativeBatchScratch scratch_;
    std::vector<Token> token_scratch_;
};

/// Thin owner so the cxx bridge can hold GGUF package metadata in a UniquePtr.
/// Immutable once open, so every method is const.
class ModelPackageInfo {
public:
    explicit ModelPackageInfo(skippy::llama::ModelPackageInfo info) noexcept
        : info_(std::move(info)) {}
    [[nodiscard]] const skippy::llama::ModelPackageInfo& get() const noexcept { return info_; }

    [[nodiscard]] std::size_t tensor_count() const noexcept;
    [[nodiscard]] ModelPackageTensorResult tensor_at(std::size_t index) const noexcept;

private:
    skippy::llama::ModelPackageInfo info_;
};

/// Thin owner so the cxx bridge can hold a Laya model in a UniquePtr.
class LayaModel {
public:
    explicit LayaModel(skippy::llama::LayaModel model) noexcept : model_(std::move(model)) {}

    [[nodiscard]] LayaMemoryResult memory() noexcept;
    [[nodiscard]] LayaTokenizeResult tokenize(rust::Str text) const noexcept;
    [[nodiscard]] LayaReadResult read(rust::Slice<const std::int32_t> tokens,
                                      rust::Slice<const std::int32_t> marker_positions,
                                      rust::Slice<const LayaSequence> sequences) noexcept;

private:
    skippy::llama::LayaModel model_;
};

/// Move-only reusable MTP scratch buffers (`skippy::llama::MtpScratch`).
/// Threading: *not thread-affine; serialise calls*.
class MtpScratchHandle {
public:
    MtpScratchHandle();
    ~MtpScratchHandle();

    MtpScratchHandle(const MtpScratchHandle&) = delete;
    MtpScratchHandle& operator=(const MtpScratchHandle&) = delete;

    void clear() noexcept;

    struct Impl;
    [[nodiscard]] Impl& impl() noexcept { return *impl_; }
    [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};
#endif // SKIPPY_SYS_CORE_ONLY

/// C-ABI layout matching `skippy_sys::mtp_ffi::BorrowedMtpTargetHandles`.
struct BorrowedMtpTargetHandles {
    BorrowedLlamaContext* target_ctx;
    BorrowedLlamaContext* mtp_ctx;
    std::int32_t sequence_id;
    bool is_terminal_stage;
};

/// C-ABI layout matching `skippy_sys::mtp_ffi::BorrowedMtpDeviceTransferConfig`.
struct BorrowedMtpDeviceTransferConfig {
    BorrowedLlamaContext* target_ctx;
    BorrowedLlamaContext* mtp_ctx;
    bool enabled;
};

/// Move-only host-owned state for speculative verification checkpoints and MTP prefix sync.
/// Threading: *not thread-affine; serialise calls*.
class VerifyWindowHostHandle {
public:
    VerifyWindowHostHandle();
    ~VerifyWindowHostHandle();

    VerifyWindowHostHandle(const VerifyWindowHostHandle&) = delete;
    VerifyWindowHostHandle& operator=(const VerifyWindowHostHandle&) = delete;

    void reset() noexcept;
    [[nodiscard]] bool has_inplace_window() const noexcept;
    [[nodiscard]] MtpNativeOpResult clear_mtp_state(BorrowedMtpTargetHandles handles,
                                                    std::int32_t session_pos) noexcept;
    [[nodiscard]] MtpNativeOpResult
    sync_mtp_target_inputs(BorrowedMtpTargetHandles handles, MtpSyncInputSpecRecord input_spec,
                           rust::Slice<const std::int32_t> token_ids,
                           rust::Slice<const float> input_embeddings) noexcept;
    [[nodiscard]] MtpNativeDraftResult
    propose_mtp_next_draft(BorrowedMtpTargetHandles handles,
                           MtpProposeRequestRecord request) noexcept;

    struct Impl;
    [[nodiscard]] Impl& impl() noexcept { return *impl_; }
    [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

/// Thin owner so the cxx bridge can hold a pure-core N-gram cache in a UniquePtr.
/// Threading: *not thread-affine; serialise calls* (matches `skippy::NgramCache`).
class NgramCacheHandle {
public:
    explicit NgramCacheHandle(skippy::NgramCache cache) noexcept : cache_(std::move(cache)) {}

    [[nodiscard]] NgramOpResult reset(rust::Slice<const std::int32_t> tokens) noexcept;
    [[nodiscard]] NgramOpResult append(rust::Slice<const std::int32_t> tokens) noexcept;
    [[nodiscard]] NgramDraftResult draft_after(rust::Slice<const std::int32_t> prefix,
                                               std::uint16_t max_draft) const noexcept;

private:
    skippy::NgramCache cache_;
    std::vector<Token> token_scratch_;
};

class Bridge {
public:
    Bridge();
    ~Bridge();

    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    [[nodiscard]] ModelResult load_model(rust::Str path) noexcept;

    /// Plans `stage_count` contiguous stages over the model at `path`.
    /// Failure is the envelope's, never an entry's: the result carries
    /// ok/error and the stages together, so an out-of-memory entry cannot be
    /// mistaken for "a model with no plan".
    [[nodiscard]] PlanStagesResult plan_stages(rust::Str path,
                                               std::uint32_t stage_count) const noexcept;

    /// Opens stage `index` of `stages` over the model at `path`.
    [[nodiscard]] StagedModelResult load_staged_model(rust::Str path, std::uint32_t stages,
                                                      std::uint32_t index) noexcept;

    /// Opens stage `index` of `stages` with routed-expert blocks
    /// `[host_start, host_end)` placed in host memory (patch 0013); a range
    /// that fails the loader's guards is rejected with the rule it broke.
    [[nodiscard]] StagedModelResult
    load_staged_model_host_experts(rust::Str path, std::uint32_t stages, std::uint32_t index,
                                   std::int32_t host_start, std::int32_t host_end) noexcept;

    /// Opens stage `index` of `stages` stating how far a verify window may
    /// rewind recurrent state in place (patch 0015). `rollback` is the safe
    /// enum's encoding: 0 is `None` - the session never verifies drafts, the
    /// loader keeps no snapshots and verify falls back to checkpoint
    /// restore - and any other value is `InPlace(n)`, `n` prior recurrent
    /// states. The policy is the caller's, never derived from model
    /// metadata.
    [[nodiscard]] StagedModelResult
    load_staged_model_verify_rollback(rust::Str path, std::uint32_t stages, std::uint32_t index,
                                      std::uint32_t rollback) noexcept;

    [[nodiscard]] StagedModelResult
    open_staged_model(rust::Str path, const StagedOpenConfigRecord& config) noexcept;

    [[nodiscard]] StagedModelResult open_staged_model_with_events(
        rust::Str path, const StagedOpenConfigRecord& config,
        const skippy::ffi::BorrowedRuntimeEventReporter* reporter) noexcept;

    [[nodiscard]] StagedModelResult
    open_staged_model_from_parts(rust::Slice<const rust::String> paths,
                                 const StagedOpenConfigRecord& config) noexcept;

    [[nodiscard]] StagedModelResult open_staged_model_from_parts_with_events(
        rust::Slice<const rust::String> paths, const StagedOpenConfigRecord& config,
        const skippy::ffi::BorrowedRuntimeEventReporter* reporter) noexcept;

    [[nodiscard]] StagedOpResult
    attach_mtp_draft_model(StagedModel& model, rust::Str path,
                           const StagedOpenConfigRecord& config) noexcept;

    /// Opens a session on a stage.
    [[nodiscard]] StagedSessionResult create_staged_session(const StagedModel& model) noexcept;

    /// Embeds `tokens` into `output` on a stage.
    [[nodiscard]] StagedEmbedResult staged_embed(StagedSession& session,
                                                 rust::Slice<const std::int32_t> tokens,
                                                 rust::Slice<float> output) noexcept;

    /// Reads bounded, unsampled log probabilities for `selected` tokens from
    /// the final row after feeding `tokens` (patch 0011). Never samples and
    /// never changes sampler history.
    [[nodiscard]] ReadoutResult staged_readout(StagedSession& session,
                                               rust::Slice<const std::int32_t> tokens,
                                               rust::Slice<const std::int32_t> selected) noexcept;

    /// The session's native batch width: the fed-token bound every readout
    /// and embed pays. Read from the session, never configured by a caller.
    [[nodiscard]] std::int32_t staged_batch_width(const StagedSession& session) const noexcept;

    /// Settles an active in-place verify window before a subsequent decode overwrites snapshots.
    [[nodiscard]] BorrowedStateOpResult
    staged_settle_verify_before_decode(StagedSession& session, VerifyWindowHostHandle& host,
                                       const SessionStateHandle& session_state) noexcept;

    /// Verifies proposed tokens on `session`, reusing `predicted_out`'s capacity.
    [[nodiscard]] BorrowedStateOpResult
    staged_verify_tokens(StagedSession& session, VerifyWindowHostHandle& host,
                         SessionStateHandle& session_state, rust::Slice<const std::int32_t> tokens,
                         rust::Vec<std::int32_t>& predicted_out) noexcept;

    /// Verifies proposed tokens with optional `ChatSampler`, activation frame I/O, and MTP.
    // NOLINTBEGIN(skippy-no-raw-pointer): optional non-owning ChatSamplerHandle borrowed for one call
    [[nodiscard]] VerifyFrameResult staged_verify_tokens_frame_sampled(
        StagedSession& session, VerifyWindowHostHandle& host, SessionStateHandle& session_state,
        ChatSamplerHandle* sampler, rust::Slice<const std::int32_t> tokens,
        const VerifyFrameRequestRecord& request, rust::Slice<const std::uint8_t> input_payload,
        rust::Vec<std::int32_t>& predicted_out,
        rust::Vec<std::uint8_t>& output_payload_out) noexcept;
    // NOLINTEND(skippy-no-raw-pointer)

    /// Trims `session` back to `target` tokens.
    // NOLINTNEXTLINE(skippy-no-raw-pointer): optional non-owning ChatSamplerHandle borrowed for one call
    [[nodiscard]] BorrowedStateOpResult staged_trim_session(StagedSession& session,
                                                            VerifyWindowHostHandle& host,
                                                            SessionStateHandle& session_state,
                                                            ChatSamplerHandle* sampler,
                                                            std::int32_t target) noexcept;

    /// Retires an exact verify checkpoint window on `session`.
    [[nodiscard]] BorrowedStateOpResult
    staged_retire_verify_checkpoint(StagedSession& session, VerifyWindowHostHandle& host,
                                    VerifyRetireSpecRecord spec) noexcept;

    /// Returns cumulative verify rollback counts on `session`.
    [[nodiscard]] StagedVerifyRollbackCountsResult
    staged_verify_rollback_counts(const StagedSession& session,
                                  const VerifyWindowHostHandle& host) const noexcept;

    /// Plans `ranges` (start/end pairs) and opens one stage per range.
    [[nodiscard]] ChainResult open_chain(rust::Str path,
                                         rust::Slice<const std::int32_t> ranges) noexcept;

    /// Runs `tokens` through every stage, returning the terminal frame if any.
    [[nodiscard]] ChainRunResult run_chain(StageChainHandle& chain,
                                           rust::Slice<const std::int32_t> tokens) noexcept;

    /// Reads the model's family from its GGUF architecture.
    [[nodiscard]] ModelFamily model_family(rust::Str path) const noexcept;

    /// Checks that a plan chain is contiguous and hands over cleanly.
    [[nodiscard]] ChainValidation validate_chain(rust::Str path,
                                                 std::uint32_t stage_count) const noexcept;
    [[nodiscard]] RuntimeStatus unload_model(Model& model) noexcept;

    [[nodiscard]] SessionResult create_session(const Model& model, SessionConfig config) noexcept;
    [[nodiscard]] RuntimeStatus release_session(Session& session) noexcept;

    [[nodiscard]] WorkloadResult workload(const Session& session) const noexcept;

    // Replaces the contents of `tokens`.
    [[nodiscard]] WorkloadStatus tokenize(const Session& session, rust::Str text,
                                          rust::Vec<std::int32_t>& tokens) noexcept;

    // Writes the normalised embedding into `output`; `dimensions` is also
    // filled on OutputTooSmall so the caller can resize and retry.
    [[nodiscard]] EmbedResult embed(const Session& session, rust::Slice<const std::int32_t> tokens,
                                    rust::Slice<float> output) noexcept;

    // `tokens` holds every group concatenated; `lengths[i]` is group i's size.
    // The group split lives in bridge-owned scratch, so a warm call allocates
    // nothing - which is also why this is not const.
    [[nodiscard]] EmbedResult embed_batch(const Session& session,
                                          rust::Slice<const std::int32_t> tokens,
                                          rust::Slice<const std::uint32_t> lengths,
                                          rust::Slice<float> output) noexcept;

    [[nodiscard]] RerankResult rerank(const Session& session, rust::Str query,
                                      rust::Str document) noexcept;

    // One score per document; the whole group is decoded in a single pass.
    // The document views live in bridge-owned scratch for the call alone.
    [[nodiscard]] RerankBatchResult rerank_batch(const Session& session, rust::Str query,
                                                 rust::Slice<const rust::Str> documents,
                                                 rust::Slice<float> scores) noexcept;

    [[nodiscard]] EncodeResult encode(const Session& session,
                                      rust::Slice<const std::int32_t> tokens) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Null when the runtime could not be allocated.
[[nodiscard]] std::unique_ptr<Bridge> new_bridge() noexcept;

// Speech recognition. None of these needs a Bridge: a Whisper model owns its
// own native context and decodes on a state each call allocates. A build
// without whisper.cpp, or under SKIPPY_SYS_DYNAMIC_LOADER (build.rs:
// `dynamic-loader` with the prepared headers) a bound runtime that exports
// none, leaves asr_supported() false and makes asr_decode_audio and
// asr_model_open fail with Unsupported, naming the reason. The decode needs
// no whisper entry point of its own; it is gated alike so the surface keeps
// one answer.
[[nodiscard]] bool asr_supported() noexcept;
[[nodiscard]] AsrDecodeResult asr_decode_audio(rust::Slice<const std::uint8_t> bytes) noexcept;
[[nodiscard]] AsrModelResult asr_model_open(rust::Str path, rust::Str device) noexcept;
// Copies scalars out of the model; nothing here can throw.
[[nodiscard]] AsrModelInfo asr_model_info(const AsrModel& model) noexcept;

// Llama-backed Clef decision model; returns ClefStatus::Unsupported in
// SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] ClefModelResult clef_model_open(rust::Str path, std::uint32_t context_tokens,
                                              std::int32_t threads,
                                              std::int32_t gpu_layers) noexcept;

// Pure-core N-gram cache; available in SKIPPY_SYS_CORE_ONLY builds too.
[[nodiscard]] NgramCacheResult ngram_cache_create(std::uint16_t min_len,
                                                  std::uint16_t max_len) noexcept;

// Native ggml backend device discovery; returns DeviceStatus::Unsupported in
// SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] BackendDevicesResult backend_devices() noexcept;

// Pure skippy_core per-token logprobs over one raw vocabulary logits row;
// available in SKIPPY_SYS_CORE_ONLY builds as well.
[[nodiscard]] TokenLogprobsResult compute_token_logprobs(rust::Slice<const float> logits,
                                                         std::int32_t sampled_token,
                                                         std::uint32_t top_logprobs) noexcept;

// Pure skippy_core generation signals over one raw logits row or recent signal
// window; available in SKIPPY_SYS_CORE_ONLY builds as well.
[[nodiscard]] TokenSignalResult compute_token_signal(rust::Slice<const float> logits) noexcept;
[[nodiscard]] SignalWindowResult
summarize_signal_window(rust::Slice<const TokenSignalRecord> signals,
                        rust::Slice<const std::int32_t> recent_tokens,
                        std::uint32_t window_tokens) noexcept;

// Borrowed llama_model + llama_context generation signal; returns
// SignalStatus::Unsupported in SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] TokenSignalResult compute_context_token_signal(const BorrowedLlamaModel* model,
                                                             BorrowedLlamaContext* ctx,
                                                             std::int32_t logits_index) noexcept;

// Borrowed llama_model vocabulary helpers; returns VocabStatus::Unsupported in
// SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] VocabTokenizeResult vocab_tokenize_bounded(const BorrowedLlamaModel* model,
                                                         rust::Str text, bool add_special,
                                                         std::size_t max_tokens) noexcept;
[[nodiscard]] VocabDetokenizeResult
vocab_detokenize_bytes(const BorrowedLlamaModel* model,
                       rust::Slice<const std::int32_t> tokens) noexcept;
[[nodiscard]] VocabBoolResult vocab_token_is_eog(const BorrowedLlamaModel* model,
                                                 std::int32_t token) noexcept;

// Native GGUF package inspection and part composition; returns
// PackageStatus::Unsupported in SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] ModelPackageOpenResult model_package_open(rust::Str path) noexcept;
[[nodiscard]] PackageWriteResult
write_gguf_metadata_from_parts(rust::Slice<const rust::Str> input_paths,
                               rust::Str output_path) noexcept;
[[nodiscard]] PackageWriteResult write_gguf_from_parts(rust::Slice<const rust::Str> input_paths,
                                                       rust::Str output_path,
                                                       bool consume_inputs) noexcept;

// Laya decision model; returns LayaStatus::Unsupported in SKIPPY_SYS_CORE_ONLY
// builds and when an unbound dynamic runtime lacks laya_c_*.
[[nodiscard]] bool laya_supported() noexcept;
[[nodiscard]] LayaModelResult laya_model_open(rust::Str path, std::int32_t n_threads,
                                              rust::Str device) noexcept;

// DiffusionGemma system-one reads and causal-readout capability probe over
// borrowed llama_model/llama_context handles. Returns SystemOneStatus::Unsupported
// / false in SKIPPY_SYS_CORE_ONLY builds or when optional dynamic symbols are unbound.
[[nodiscard]] bool system_one_supported() noexcept;
[[nodiscard]] SystemOneCanvasLengthResult
system_one_canvas_length(const BorrowedLlamaModel* model) noexcept;
[[nodiscard]] SystemOneReadResult system_one_read(BorrowedLlamaModel* model,
                                                  BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                                  rust::Slice<const std::int32_t> prompt_tokens,
                                                  rust::Slice<const std::int32_t> canvas_tokens,
                                                  rust::Slice<const std::int32_t> label_token_ids,
                                                  rust::Slice<const SystemOneSlot> slots) noexcept;
[[nodiscard]] bool model_supports_causal_readout(const BorrowedLlamaModel* model) noexcept;

// Borrowed-context non-chat workloads over caller-owned llama_model and
// llama_context handles; returns BorrowedWorkloadStatus::Unsupported in
// SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] BorrowedWorkloadInfoResult
borrowed_model_workload_info(const BorrowedLlamaModel* model,
                             const BorrowedLlamaContext* ctx) noexcept;
[[nodiscard]] BorrowedEmbedResult borrowed_session_embed(const BorrowedLlamaModel* model,
                                                         BorrowedLlamaContext* ctx,
                                                         std::int32_t seq_id,
                                                         rust::Slice<const std::int32_t> tokens,
                                                         std::size_t dimensions) noexcept;
[[nodiscard]] BorrowedEmbedBatchCapacityResult
borrowed_session_embed_batch_capacity(const BorrowedLlamaModel* model,
                                      const BorrowedLlamaContext* ctx,
                                      std::uint32_t lane_count) noexcept;
[[nodiscard]] BorrowedEmbedResult borrowed_session_embed_batch(
    const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx, std::int32_t seq_id,
    std::uint32_t lane_count, rust::Slice<const std::int32_t> tokens,
    rust::Slice<const std::size_t> token_counts, std::size_t dimensions) noexcept;
[[nodiscard]] BorrowedRerankResult borrowed_session_rerank(const BorrowedLlamaModel* model,
                                                           BorrowedLlamaContext* ctx,
                                                           std::int32_t seq_id, rust::Str query,
                                                           rust::Str document) noexcept;
[[nodiscard]] BorrowedEncodeResult
borrowed_session_encode_prompt(const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                               rust::Slice<const std::int32_t> tokens) noexcept;
// Plans GGUF layer ranges synchronously via skippy::llama::StagePlanner and
// materializes each stage plan's resident tensors, execution contract, and
// per-profile activation frontiers. Returns ok=false in SKIPPY_SYS_CORE_ONLY.
[[nodiscard]] StagePlanBatchResult plan_gguf_stages(const StagePlannerConfigInput& config,
                                                    rust::Slice<const StageLayerRange> ranges,
                                                    bool validate_chain) noexcept;

// --- Tracing ---

/// Thin owner so the cxx bridge can hold a trace collector in a UniquePtr.
/// Threading: *thread-safe; lock-free record capture* (`Send + Sync` in Rust).
class TraceCollectorHandle {
public:
    TraceCollectorHandle() = default;
    TraceCollectorHandle(const TraceCollectorHandle&) = delete;
    TraceCollectorHandle& operator=(const TraceCollectorHandle&) = delete;
    TraceCollectorHandle(TraceCollectorHandle&&) = delete;
    TraceCollectorHandle& operator=(TraceCollectorHandle&&) = delete;
    ~TraceCollectorHandle() = default;

    [[nodiscard]] TraceOpResult enable_backend_tracing() noexcept;
    [[nodiscard]] TraceOpResult disable_backend_tracing() noexcept;
    [[nodiscard]] bool backend_tracing_enabled() const noexcept;
    [[nodiscard]] TraceOpResult set_trace_tag(std::uint64_t tag) const noexcept;
    [[nodiscard]] std::uint64_t next_span_id() const noexcept;
    [[nodiscard]] TraceRecordResult record_span(const NativeSpanRecord& record) const noexcept;
    [[nodiscard]] TraceRecordResult
    record_gpu_timing(const GpuCommandTimingRecord& record) const noexcept;
    [[nodiscard]] TraceSpansResult drain_spans(std::size_t max_records) const noexcept;
    [[nodiscard]] GpuTimingsResult drain_gpu_timings(std::size_t max_records) const noexcept;
    [[nodiscard]] std::uint64_t dropped_spans() const noexcept;
    [[nodiscard]] std::uint64_t dropped_gpu_timings() const noexcept;

private:
    // Interior lock-free mutability for Rust `&TraceCollectorHandle` (`Sync`):
    // capture, drain, and sequence generation on `TraceCollector` are
    // thread-safe and lock-free; callback install/uninstall stays `Pin<&mut>`.
#if defined(SKIPPY_SYS_CORE_ONLY)
    [[nodiscard]] skippy::TraceCollector& collector_ref() const noexcept { return collector_; }
    mutable skippy::TraceCollector collector_;
#else
    [[nodiscard]] skippy::TraceCollector& collector_ref() const noexcept {
        return host_.collector();
    }
    mutable skippy::llama::BackendTracingHost host_;
#endif
};

[[nodiscard]] TraceCollectorResult create_trace_collector() noexcept;

// --- Context Logprobs & SessionState ---

enum class SessionStateStatus : std::uint8_t;
struct SessionVerifyRollbackCounts;
struct SessionTokenLogprobsRecord;
struct SessionStateCreateResult;
struct SessionStateOpResult;
struct SessionTokenHistoryResult;
struct SessionSignalsResult;
struct SessionLogprobsBatchResult;

// --- Context Memory Queries, State & KV Pages ---

enum class StateStatus : std::uint8_t;
struct MemoryCacheCapabilitiesRecord;
struct CheckpointPartsRecord;
struct BorrowedStateRange;
struct BorrowedKvPageQuery;
struct BorrowedKvImportTarget;
struct BorrowedKvPageComponentDesc;
struct BorrowedKvPageDesc;
struct BorrowedMemoryCapabilitiesResult;
struct BorrowedKvPoolCellsResult;
struct BorrowedCheckpointPartsResult;
struct BorrowedUsedCellsResult;
struct BorrowedStateBytesResult;
struct BorrowedStateImportResult;
struct BorrowedStateOpResult;
struct BorrowedKvPageLayoutResult;
struct BorrowedKvPageExportResult;
enum class ResidentCellSharingMode : std::uint8_t;
struct BorrowedResidentSaveSpec;
struct BorrowedResidentSaveResult;
struct BorrowedResidentDropResult;
struct BorrowedResidentRestoreSpec;
struct BorrowedCheckpointImportTarget;
struct BorrowedResidentBytesResult;
struct ResidentPrefixCacheResult;

/// Move-only host resident prefix cache owning `skippy::llama::ResidentPrefixCache`
/// (`CheckpointPool`, `ResidentCellBudget`, and `ResidentPrefixTable`).
/// Threading: *not thread-affine; serialise calls* (zero `std::mutex`).
class ResidentPrefixCacheHandle {
public:
#if defined(SKIPPY_SYS_CORE_ONLY)
    ResidentPrefixCacheHandle() noexcept = default;
#else
    explicit ResidentPrefixCacheHandle(skippy::llama::ResidentPrefixCache cache) noexcept
        : cache_(std::move(cache)) {}
#endif

    [[nodiscard]] std::size_t entry_count() const noexcept;
    [[nodiscard]] BorrowedResidentBytesResult reserve_checkpoints(std::uint64_t max_bytes) noexcept;
    [[nodiscard]] BorrowedResidentSaveResult
    save_prefix(BorrowedLlamaContext* ctx, BorrowedResidentSaveSpec spec,
                rust::Slice<const std::int32_t> prefix_tokens) noexcept;
    [[nodiscard]] BorrowedResidentSaveResult
    save_prefix_checked(BorrowedLlamaContext* ctx, const VerifyWindowHostHandle& verify_host,
                        BorrowedResidentSaveSpec spec,
                        rust::Slice<const std::int32_t> prefix_tokens) noexcept;
    [[nodiscard]] BorrowedStateOpResult
    restore_prefix(BorrowedLlamaContext* ctx, BorrowedResidentRestoreSpec spec,
                   rust::Slice<const std::int32_t> tokens) noexcept;
    [[nodiscard]] BorrowedResidentDropResult drop_sequence(BorrowedLlamaContext* ctx,
                                                           std::int32_t cache_seq_id) noexcept;
    [[nodiscard]] BorrowedResidentDropResult
    drop_sequences(BorrowedLlamaContext* ctx,
                   rust::Slice<const std::int32_t> cache_seq_ids) noexcept;
    [[nodiscard]] BorrowedResidentBytesResult
    resident_prefix_bytes(const BorrowedLlamaContext* ctx,
                          std::int32_t cache_seq_id) const noexcept;
    [[nodiscard]] BorrowedKvPageLayoutResult
    export_resident_kv_page_layout(BorrowedLlamaContext* ctx, std::int32_t cache_seq_id,
                                   BorrowedKvPageQuery query) noexcept;
    [[nodiscard]] BorrowedKvPageExportResult
    export_resident_kv_page_into(BorrowedLlamaContext* ctx, std::int32_t cache_seq_id,
                                 BorrowedKvPageQuery query,
                                 rust::Slice<std::uint8_t> output) noexcept;
    [[nodiscard]] BorrowedKvPageExportResult
    export_resident_kv_page_component_into(BorrowedLlamaContext* ctx, std::int32_t cache_seq_id,
                                           BorrowedKvPageQuery query, std::uint32_t role,
                                           rust::Slice<std::uint8_t> output) noexcept;
    [[nodiscard]] BorrowedStateBytesResult
    resident_recurrent_state_size(const BorrowedLlamaContext* ctx,
                                  std::int32_t cache_seq_id) const noexcept;
    [[nodiscard]] BorrowedStateBytesResult
    export_resident_recurrent_state_into(BorrowedLlamaContext* ctx, std::int32_t cache_seq_id,
                                         rust::Slice<std::uint8_t> output) noexcept;
    [[nodiscard]] BorrowedStateOpResult
    copy_resident_recurrent_range(BorrowedLlamaContext* ctx, std::int32_t cache_seq_id,
                                  std::size_t offset, rust::Slice<std::uint8_t> output) noexcept;

private:
#if !defined(SKIPPY_SYS_CORE_ONLY)
    skippy::llama::ResidentPrefixCache cache_;
    std::vector<Token> token_scratch_;
#endif
};

/// ABI-compatible KV page chunk view matching `llama_kv_page_chunk`.
struct BorrowedKvPageChunk {
    const void* data;
    std::size_t bytes;
};

/// ABI-compatible CacheGen record view matching `llama_cachegen_record_v1`.
struct BorrowedCacheGenRecordV1 {
    std::uint32_t abi_version;
    std::uint32_t kind;
    std::uint32_t element_bytes;
    std::uint32_t reserved0;
    std::uint64_t output_offset;
    std::uint64_t decoded_bytes;
    std::uint64_t token_count;
    std::uint64_t token_start;
    std::uint64_t total_tokens;
    const void* payload;
    std::size_t payload_bytes;
};

/// Thin owner so the cxx bridge can hold a pure-core session state in a UniquePtr.
/// Threading: *not thread-affine; serialise calls* (matches `skippy::SessionState`).
class SessionStateHandle {
public:
    SessionStateHandle() noexcept = default;
    explicit SessionStateHandle(skippy::SessionState state) noexcept : state_(std::move(state)) {}

    [[nodiscard]] std::int32_t position() const noexcept;
    [[nodiscard]] bool has_borrowed_prefix() const noexcept;
    [[nodiscard]] std::int32_t borrowed_prefix_tokens() const noexcept;
    [[nodiscard]] bool reset_required() const noexcept;
    [[nodiscard]] SessionVerifyRollbackCounts verify_rollbacks() const noexcept;
    [[nodiscard]] SessionTokenHistoryResult token_history() const noexcept;
    [[nodiscard]] SessionSignalsResult signal_history() const noexcept;
    [[nodiscard]] std::size_t pending_logprobs_count() const noexcept;

    [[nodiscard]] SessionStateOpResult
    record_decoded_tokens(rust::Slice<const std::int32_t> tokens) noexcept;
    [[nodiscard]] SessionStateOpResult record_token_signal(TokenSignalRecord signal) noexcept;
    void clear_signals() noexcept;
    [[nodiscard]] SessionStateOpResult
    record_token_logprobs(std::int32_t sampled_token, float logprob,
                          rust::Slice<const TokenLogprobEntry> top) noexcept;
    [[nodiscard]] SessionLogprobsBatchResult take_token_logprobs(std::size_t max_count) noexcept;
    void record_verify_in_place() noexcept;
    void record_verify_checkpointed() noexcept;
    void mark_reset_required() noexcept;
    [[nodiscard]] SessionStateOpResult trim(std::int32_t target) noexcept;
    [[nodiscard]] SessionStateOpResult set_position(std::int32_t target) noexcept;
    [[nodiscard]] SessionStateOpResult
    restore_prefix(rust::Slice<const std::int32_t> prefix_tokens) noexcept;
    [[nodiscard]] SessionStateOpResult
    restore_token_history(rust::Slice<const std::int32_t> tokens) noexcept;
    void reset() noexcept;
    [[nodiscard]] bool has_inplace_window() const noexcept;
    [[nodiscard]] MtpNativeOpResult clear_mtp_state(BorrowedMtpTargetHandles handles,
                                                    std::int32_t session_pos) noexcept;
    [[nodiscard]] MtpNativeOpResult
    sync_mtp_target_inputs(BorrowedMtpTargetHandles handles, MtpSyncInputSpecRecord input_spec,
                           rust::Slice<const std::int32_t> token_ids,
                           rust::Slice<const float> input_embeddings) noexcept;
    [[nodiscard]] MtpNativeDraftResult
    propose_mtp_next_draft(BorrowedMtpTargetHandles handles,
                           MtpProposeRequestRecord request) noexcept;
    void clear_for_non_chat_workload() noexcept;

    [[nodiscard]] skippy::SessionState& get() noexcept { return state_; }
    [[nodiscard]] const skippy::SessionState& get() const noexcept { return state_; }

private:
    skippy::SessionState state_;
    std::vector<Token> token_scratch_;
};

/// C-ABI layout matching `skippy::ffi::execution_ffi::BorrowedNativeBatchLane`.
struct BorrowedNativeBatchLane {
    std::uint64_t session_handle_id;
    std::uint64_t context_id;
    std::uint64_t stage_model_id;
    std::int32_t sequence_id;
    std::int32_t token_id;
    bool has_top_logprobs;
    std::uint32_t top_logprobs;
    bool record_signal;
    SessionStateHandle* session_state;
    ChatSamplerHandle* sampler;
};

/// C-ABI layout matching `skippy::ffi::execution_ffi::BorrowedNativeIterationItem`.
struct BorrowedNativeIterationItem {
    std::uint64_t session_handle_id;
    std::uint64_t context_id;
    std::uint64_t stage_model_id;
    std::int32_t sequence_id;
    const std::int32_t* tokens_ptr;
    std::size_t tokens_len;
    const std::int32_t* positions_ptr;
    std::size_t positions_len;
    bool sample_last;
    bool has_readout;
    const std::int32_t* readout_tokens_ptr;
    std::size_t readout_tokens_len;
    std::size_t readout_output_capacity;
    float* readout_scores_ptr;
    std::size_t readout_scores_len;
    bool has_top_logprobs;
    std::uint32_t top_logprobs;
    bool record_signal;
    bool has_input_desc;
    std::size_t input_desc_index;
    const std::uint8_t* input_payload_ptr;
    std::size_t input_payload_len;
    bool has_output_plan;
    std::size_t output_plan_index;
    SessionStateHandle* session_state;
    ChatSamplerHandle* sampler;
};

// Pure skippy_core session state machine; available in SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] SessionStateCreateResult new_session_state() noexcept;
[[nodiscard]] SessionStateCreateResult
session_state_from_borrowed_prefix(std::int32_t prefix_tokens) noexcept;

// Borrowed llama_model + llama_context per-token logprobs; returns
// LogprobStatus::Unsupported in SKIPPY_SYS_CORE_ONLY builds.
[[nodiscard]] TokenLogprobsResult
compute_context_token_logprobs(const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                               std::int32_t logits_index, std::int32_t sampled_token,
                               std::uint32_t top_logprobs) noexcept;

// --- Context Memory Queries, State & KV Pages ---

[[nodiscard]] BorrowedMemoryCapabilitiesResult
borrowed_context_memory_cache_capabilities(const BorrowedLlamaContext* ctx) noexcept;
[[nodiscard]] BorrowedKvPoolCellsResult
borrowed_context_kv_pool_cells(const BorrowedLlamaContext* ctx) noexcept;
[[nodiscard]] BorrowedCheckpointPartsResult
borrowed_context_checkpoint_parts(const BorrowedLlamaContext* ctx) noexcept;
[[nodiscard]] BorrowedUsedCellsResult
borrowed_context_memory_used_attention_cells(const BorrowedLlamaContext* ctx) noexcept;
[[nodiscard]] BorrowedStateBytesResult borrowed_context_state_size(BorrowedLlamaContext* ctx,
                                                                   std::int32_t seq_id,
                                                                   BorrowedStateRange range,
                                                                   bool full_state) noexcept;
[[nodiscard]] BorrowedStateBytesResult
borrowed_context_export_state_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                   BorrowedStateRange range, bool full_state,
                                   rust::Slice<std::uint8_t> output) noexcept;
[[nodiscard]] BorrowedStateImportResult
borrowed_context_import_state(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                              BorrowedStateRange range, bool full_state,
                              rust::Slice<const std::uint8_t> payload) noexcept;
[[nodiscard]] BorrowedStateBytesResult
borrowed_context_recurrent_state_size(BorrowedLlamaContext* ctx, std::int32_t seq_id) noexcept;
[[nodiscard]] BorrowedStateBytesResult
borrowed_context_export_recurrent_state_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                             rust::Slice<std::uint8_t> output) noexcept;
[[nodiscard]] BorrowedStateOpResult
borrowed_context_import_recurrent_state(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                        rust::Slice<const std::uint8_t> payload) noexcept;
[[nodiscard]] BorrowedKvPageLayoutResult
borrowed_context_kv_page_layout(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                BorrowedKvPageQuery query) noexcept;
[[nodiscard]] BorrowedKvPageExportResult
borrowed_context_export_kv_page_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                     BorrowedKvPageQuery query,
                                     rust::Slice<std::uint8_t> output) noexcept;
[[nodiscard]] BorrowedStateOpResult
borrowed_context_import_kv_page(BorrowedLlamaContext* ctx, BorrowedKvImportTarget target,
                                const BorrowedKvPageDesc& desc,
                                rust::Slice<const std::uint8_t> payload) noexcept;
[[nodiscard]] BorrowedStateOpResult
borrowed_context_import_kv_page_chunks(BorrowedLlamaContext* ctx, BorrowedKvImportTarget target,
                                       const BorrowedKvPageDesc& desc,
                                       rust::Slice<const BorrowedKvPageChunk> chunks) noexcept;
[[nodiscard]] BorrowedStateOpResult borrowed_context_import_cachegen_kv_page(
    BorrowedLlamaContext* ctx, BorrowedKvImportTarget target, const BorrowedKvPageDesc& desc,
    rust::Slice<const BorrowedCacheGenRecordV1> records) noexcept;
[[nodiscard]] BorrowedStateOpResult
borrowed_context_import_checkpoint(BorrowedLlamaContext* ctx, BorrowedCheckpointImportTarget target,
                                   const BorrowedKvPageDesc& page,
                                   rust::Slice<const std::uint8_t> page_payload,
                                   rust::Slice<const std::uint8_t> recurrent_state) noexcept;
[[nodiscard]] ResidentPrefixCacheResult
new_resident_prefix_cache(const BorrowedLlamaContext* ctx, std::uint32_t lane_count) noexcept;

// --- ChatSampler & Stage Execution ---

[[nodiscard]] ChatSamplerCreateResult
create_chat_sampler(const BorrowedLlamaModel* model,
                    const ChatSamplerConfigRecord& config) noexcept;
[[nodiscard]] NativeBatchScratchResult new_native_batch_scratch() noexcept;
[[nodiscard]] StageCapabilitiesResult
inspect_stage_capabilities(const BorrowedLlamaModel* model,
                           const BorrowedLlamaContext* ctx) noexcept;
[[nodiscard]] BatchStageEnvironmentResult
build_batch_stage_environment(const BorrowedLlamaModel* model, const BorrowedLlamaContext* ctx,
                              const StageEnvironmentSpecRecord& spec) noexcept;
[[nodiscard]] ExecutionOpResult
validate_stage_contract(const StageContractValidationInputsRecord& inputs,
                        rust::Slice<const rust::Str> contract_strs,
                        rust::Slice<const StageContractAuxRange> contract_aux,
                        rust::Slice<const rust::Str> resident_tensor_names,
                        rust::Slice<const rust::Str> realized_parameters) noexcept;
[[nodiscard]] SingleStepResult execute_single_step(
    const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
    const SingleStepContextRecord& target, rust::Slice<const rust::Str> contract_strs,
    rust::Slice<const StageContractAuxRange> contract_aux,
    rust::Slice<const rust::Str> resident_tensor_names,
    rust::Slice<const rust::Str> realized_parameters, const SingleStepRequestRecord& request,
    rust::Slice<const std::int32_t> tokens, rust::Slice<const std::int32_t> positions,
    rust::Slice<const std::uint8_t> input_payload,
    rust::Slice<const ActivationBoundaryRecord> output_boundaries,
    rust::Slice<const ActivationFrameDescRecord> output_frame_descs,
    rust::Slice<const ActivationResolvedPartRecord> resolved_parts,
    rust::Slice<const ActivationPartDescRecord> pending_optional_parts, ChatSamplerHandle* sampler,
    SessionStateHandle& session_state, NativeBatchScratchHandle& scratch) noexcept;
[[nodiscard]] LegacyBatchResult
execute_legacy_decode_batch(const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                            const LegacyBatchTargetRecord& target,
                            rust::Slice<const BorrowedNativeBatchLane> lanes,
                            NativeBatchScratchHandle& scratch) noexcept;
[[nodiscard]] BatchIterationResultRecord
execute_batch_iteration(const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                        const BatchExecutionTargetRecord& target,
                        rust::Slice<const BorrowedNativeIterationItem> items,
                        rust::Slice<const ActivationBoundaryRecord> boundaries,
                        rust::Slice<const ActivationFrameDescRecord> frame_descs,
                        rust::Slice<const OutputFramePlanRecord> output_plans,
                        rust::Slice<const ActivationResolvedPartRecord> resolved_parts,
                        rust::Slice<const ActivationPartDescRecord> pending_optional_parts,
                        NativeBatchScratchHandle& scratch) noexcept;
[[nodiscard]] ExportSliceResult
copy_batched_export_tensor(const BorrowedGgmlTensor* source_tensor,
                           const BatchedExportSliceTargetRecord& target,
                           rust::Slice<std::uint8_t> destination_payload) noexcept;
[[nodiscard]] ActivationFrameReadoutResult
read_context_activation_frame(BorrowedLlamaContext* ctx,
                              const ActivationFrameReadoutSpecRecord& spec) noexcept;

// --- VerifyCheckpointPool, VerifyWindowLedger & MTP ---

/// Pure-core reusable verify checkpoint buffer (`skippy::VerifyCheckpoint`).
/// Threading: *not thread-affine; serialise calls*.
class VerifyCheckpointHandle {
public:
    VerifyCheckpointHandle() noexcept = default;
    explicit VerifyCheckpointHandle(skippy::VerifyCheckpoint checkpoint) noexcept
        : checkpoint_(std::move(checkpoint)) {}

    [[nodiscard]] skippy::VerifyCheckpoint& get() noexcept { return checkpoint_; }
    [[nodiscard]] const skippy::VerifyCheckpoint& get() const noexcept { return checkpoint_; }
    [[nodiscard]] skippy::VerifyCheckpoint release_owned() noexcept {
        return std::move(checkpoint_);
    }

    [[nodiscard]] VerifyWindowOpResult
    record_inputs(const VerifyCheckpointInputSpecRecord& spec,
                  rust::Slice<const std::int32_t> token_ids,
                  rust::Slice<const std::uint8_t> desc_bytes,
                  rust::Slice<const std::uint8_t> payload) noexcept;
    [[nodiscard]] VerifyWindowOpResult assign_state(rust::Slice<const std::uint8_t> bytes) noexcept;
    [[nodiscard]] VerifyWindowOpResult set_state_offset(std::size_t offset) noexcept;
    void reset_for_reuse() noexcept;
    [[nodiscard]] VerifyCheckpointMetaRecord meta() const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> state() const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t> token_ids() const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> input_desc_bytes() const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> input_payload() const noexcept;
    [[nodiscard]] VerifyReplayRangeResult replay_token_range(std::int32_t target) const noexcept;

private:
    skippy::VerifyCheckpoint checkpoint_;
    std::vector<Token> token_scratch_;
};

/// Pure-core active verify checkpoint pool (`skippy::VerifyCheckpointPool`).
/// Threading: *not thread-affine; serialise calls*.
class VerifyCheckpointPoolHandle {
public:
    VerifyCheckpointPoolHandle() noexcept = default;
    explicit VerifyCheckpointPoolHandle(skippy::VerifyCheckpointPoolLimits limits) noexcept
        : pool_(limits) {}

    [[nodiscard]] VerifyCheckpointCreateResult acquire() noexcept;
    [[nodiscard]] VerifyWindowOpResult
    recycle(std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept;
    [[nodiscard]] VerifyWindowOpResult
    push_checkpoint(std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept;
    [[nodiscard]] VerifyWindowOpResult
    record_parts(const VerifyCheckpointRecordPartsSpecRecord& spec,
                 rust::Slice<const std::int32_t> token_ids, rust::Slice<const std::uint8_t> state,
                 rust::Slice<const std::uint8_t> desc_bytes,
                 rust::Slice<const std::uint8_t> payload) noexcept;
    [[nodiscard]] VerifyWindowOpResult retire_exact(VerifyWindowBoundsRecord bounds) noexcept;
    [[nodiscard]] VerifyFindSlotResult find_restore_index(std::int32_t target) const noexcept;
    [[nodiscard]] VerifyCheckpointMetaRecord slot_meta(std::size_t index) const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> slot_state(std::size_t index) const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t> slot_token_ids(std::size_t index) const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t>
    slot_input_desc_bytes(std::size_t index) const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t>
    slot_input_payload(std::size_t index) const noexcept;
    [[nodiscard]] VerifyReplayRangeResult
    slot_replay_token_range(std::size_t index, std::int32_t target) const noexcept;
    void clear() noexcept;
    [[nodiscard]] std::size_t active_count() const noexcept;
    [[nodiscard]] std::size_t pooled_count() const noexcept;
    [[nodiscard]] std::size_t active_limit() const noexcept;
    [[nodiscard]] std::size_t pool_depth_limit() const noexcept;

private:
    skippy::VerifyCheckpointPool pool_;
    std::vector<Token> token_scratch_;
};

/// Pure-core verify window ledger (`skippy::VerifyWindowTracker`).
/// Threading: *not thread-affine; serialise calls*.
class VerifyWindowLedgerHandle {
public:
    VerifyWindowLedgerHandle() noexcept = default;

    [[nodiscard]] VerifyWindowPlanResult
    begin_window(const VerifyBeginWindowSpecRecord& spec) noexcept;
    [[nodiscard]] VerifyCheckpointCreateResult acquire_checkpoint() noexcept;
    [[nodiscard]] VerifyWindowOpResult
    recycle_checkpoint(std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept;
    [[nodiscard]] VerifyWindowOpResult
    record_inplace(const VerifyCheckpointInputSpecRecord& spec,
                   rust::Slice<const std::int32_t> token_ids,
                   rust::Slice<const std::uint8_t> desc_bytes,
                   rust::Slice<const std::uint8_t> payload) noexcept;
    [[nodiscard]] VerifyBoolResult should_settle_inplace(std::int32_t current_pos) const noexcept;
    [[nodiscard]] VerifyWindowOpResult
    settle_inplace_to_checkpoint(std::unique_ptr<VerifyCheckpointHandle> settled) noexcept;
    [[nodiscard]] VerifyWindowOpResult
    settle_inplace_with_state(rust::Slice<const std::uint8_t> state) noexcept;
    [[nodiscard]] VerifyWindowOpResult
    push_checkpoint(std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept;
    [[nodiscard]] VerifyWindowOpResult
    push_checkpoint_parts(const VerifyCheckpointRecordPartsSpecRecord& spec,
                          rust::Slice<const std::int32_t> token_ids,
                          rust::Slice<const std::uint8_t> state,
                          rust::Slice<const std::uint8_t> desc_bytes,
                          rust::Slice<const std::uint8_t> payload) noexcept;
    [[nodiscard]] VerifyWindowOpResult can_trim_to(VerifyTrimRequestRecord request) const noexcept;
    [[nodiscard]] VerifyWindowOpResult resolve_trim(std::int32_t current_pos) noexcept;
    [[nodiscard]] VerifyRestoreLookupResult
    find_restore_checkpoint(std::int32_t target) const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> restore_state(std::int32_t target) const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t>
    restore_token_ids(std::int32_t target) const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t>
    restore_input_desc_bytes(std::int32_t target) const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t>
    restore_input_payload(std::int32_t target) const noexcept;
    [[nodiscard]] VerifyReplayRangeResult
    restore_replay_token_range(std::int32_t target) const noexcept;
    [[nodiscard]] VerifyWindowOpResult
    retire_exact(const VerifyRetireEligibilitySpecRecord& spec) noexcept;
    void clear() noexcept;
    [[nodiscard]] SessionVerifyRollbackCounts counters() const noexcept;
    [[nodiscard]] std::size_t active_checkpoint_count() const noexcept;
    [[nodiscard]] std::size_t pooled_checkpoint_count() const noexcept;
    [[nodiscard]] bool has_inplace_window() const noexcept;
    [[nodiscard]] VerifyCheckpointMetaRecord inplace_meta() const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> inplace_state() const noexcept;
    [[nodiscard]] rust::Slice<const std::int32_t> inplace_token_ids() const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> inplace_input_desc_bytes() const noexcept;
    [[nodiscard]] rust::Slice<const std::uint8_t> inplace_input_payload() const noexcept;
    [[nodiscard]] VerifyReplayRangeResult
    inplace_replay_token_range(std::int32_t target) const noexcept;

private:
    skippy::VerifyWindowTracker tracker_;
    std::vector<Token> token_scratch_;
};

/// Pure-core MTP sidecar prefix state (`skippy::MtpPrefixState`).
/// Threading: *not thread-affine; serialise calls*.
class MtpPrefixStateHandle {
public:
    explicit MtpPrefixStateHandle(skippy::MtpPrefixState state) noexcept
        : state_(std::move(state)) {}

    [[nodiscard]] skippy::MtpPrefixState& get() noexcept { return state_; }
    [[nodiscard]] const skippy::MtpPrefixState& get() const noexcept { return state_; }

    [[nodiscard]] std::int32_t hidden_width() const noexcept;
    [[nodiscard]] std::int32_t next_pos() const noexcept;
    [[nodiscard]] bool prefix_valid() const noexcept;
    [[nodiscard]] bool has_pending_hidden() const noexcept;
    [[nodiscard]] bool has_pending_draft() const noexcept;
    [[nodiscard]] MtpPendingDraftRecord pending_draft() const noexcept;
    [[nodiscard]] std::int32_t recent_hidden_start() const noexcept;
    [[nodiscard]] std::size_t recent_hidden_rows() const noexcept;
    [[nodiscard]] rust::Slice<const float> pending_hidden() const noexcept;
    [[nodiscard]] rust::Slice<const float> seed_hidden() const noexcept;
    [[nodiscard]] MtpBoolResult has_recent_hidden_at(std::int32_t pos) const noexcept;
    [[nodiscard]] rust::Slice<const float> recent_hidden_at(std::int32_t pos) const noexcept;
    [[nodiscard]] MtpOpResult clear(std::int32_t session_pos) noexcept;
    [[nodiscard]] MtpOpResult set_pending_hidden(rust::Slice<const float> row) noexcept;
    [[nodiscard]] MtpIndexResult begin_remember_recent_hidden(std::int32_t token_start,
                                                              std::size_t token_count) noexcept;
    [[nodiscard]] MtpOpResult append_recent_hidden_row(rust::Slice<const float> row) noexcept;
    void abort_remember_recent_hidden() noexcept;
    [[nodiscard]] MtpOpResult record_pending_draft(MtpPendingDraftRecord draft) noexcept;
    void clear_pending_draft() noexcept;
    [[nodiscard]] MtpTrimResult apply_trim(MtpApplyTrimSpecRecord spec) noexcept;
    [[nodiscard]] MtpOpResult complete_prime_sync(std::int32_t next_pos) noexcept;
    [[nodiscard]] MtpOpResult complete_sync(std::int32_t next_pos, bool mark_prefix_valid) noexcept;
    void invalidate_prefix() noexcept;

private:
    skippy::MtpPrefixState state_;
};

[[nodiscard]] VerifyWindowHostResult new_verify_window_host() noexcept;

[[nodiscard]] VerifyCheckpointCreateResult new_verify_checkpoint() noexcept;
[[nodiscard]] VerifyCheckpointPoolCreateResult new_verify_checkpoint_pool() noexcept;
[[nodiscard]] VerifyCheckpointPoolCreateResult
new_verify_checkpoint_pool_with_limits(VerifyCheckpointPoolConfigRecord config) noexcept;
[[nodiscard]] VerifyWindowLedgerCreateResult new_verify_window_ledger() noexcept;
[[nodiscard]] BorrowedStateOpResult
borrowed_trim_sequence(BorrowedLlamaContext* ctx, BorrowedTrimSequenceSpecRecord spec) noexcept;

[[nodiscard]] SkippyAbiVersionRecord staged_abi_version() noexcept;
[[nodiscard]] std::uint64_t staged_abi_fingerprint() noexcept;
[[nodiscard]] ChatParseJsonResult parse_chat_response_json(rust::Str generated_text,
                                                           rust::Str metadata_json,
                                                           bool is_partial) noexcept;
[[nodiscard]] StagedBoundaryResult
staged_model_input_activation_boundary(const StagedModel& model) noexcept;
[[nodiscard]] StagedBoundaryResult
staged_model_output_activation_boundary(const StagedModel& model) noexcept;
[[nodiscard]] ChatTemplateJsonResult
staged_model_apply_chat_template_json(const StagedModel& model,
                                      const ChatTemplateJsonRequestRecord& request) noexcept;
// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning handles valid while parent model/session lives
[[nodiscard]] const BorrowedLlamaModel* staged_model_llama_model(const StagedModel& model) noexcept;
[[nodiscard]] BorrowedLlamaContext* staged_model_llama_context(const StagedModel& model) noexcept;
[[nodiscard]] StagedModelStateFlagsResult
staged_model_state_flags(const StagedModel& model) noexcept;
[[nodiscard]] StagedMetaValResult staged_model_meta_val_str(const StagedModel& model,
                                                            rust::Str key) noexcept;
[[nodiscard]] std::int32_t staged_session_position(const StagedSession& session) noexcept;
[[nodiscard]] StagedOpResult staged_session_set_position(StagedSession& session,
                                                         std::int32_t n_past) noexcept;
[[nodiscard]] std::int32_t staged_session_sequence_id(const StagedSession& session) noexcept;
[[nodiscard]] StagedOpResult staged_session_begin_external_decode(StagedSession& session) noexcept;
[[nodiscard]] StagedOpResult staged_session_end_external_decode(StagedSession& session) noexcept;
[[nodiscard]] StagedOpResult
staged_session_restore_token_history(StagedSession& session,
                                     rust::Slice<const std::int32_t> tokens) noexcept;
[[nodiscard]] StagedOpResult staged_session_reset(StagedSession& session) noexcept;
[[nodiscard]] BorrowedLlamaContext*
staged_session_llama_context(const StagedSession& session) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] MtpPrefixStateCreateResult
new_mtp_prefix_state(MtpPrefixStateInitRecord init) noexcept;
[[nodiscard]] MtpSyncPlanResult plan_mtp_sync(const MtpSyncPlanSpecRecord& spec,
                                              rust::Slice<const std::int32_t> token_ids) noexcept;
[[nodiscard]] MtpProposePlanResult plan_mtp_propose(const MtpProposePlanSpecRecord& spec) noexcept;
[[nodiscard]] MtpProposePlanResult
plan_mtp_propose_after_row(const MtpProposeAfterRowPlanSpecRecord& spec) noexcept;
[[nodiscard]] MtpSliceRangeResult
find_mtp_input_embedding_range(const ActivationFrameDescRecord& desc,
                               rust::Slice<const std::uint8_t> payload,
                               std::size_t expected_token_count) noexcept;
[[nodiscard]] std::array<std::uint8_t, 32> mtp_input_embedding_identity() noexcept;

[[nodiscard]] MtpScratchCreateResult new_mtp_scratch() noexcept;
[[nodiscard]] MtpCapabilitiesResult
inspect_mtp_capabilities(BorrowedMtpTargetHandles handles) noexcept;
[[nodiscard]] MtpNativeOpResult configure_nextn_embeddings(BorrowedLlamaContext* ctx, bool enabled,
                                                           MtpNextnMaskMode mask_mode) noexcept;
[[nodiscard]] MtpNativeBoolResult
configure_nextn_device_transfer(BorrowedMtpDeviceTransferConfig config) noexcept;
[[nodiscard]] MtpNativeOpResult read_nextn_embeddings_rows(BorrowedLlamaContext* ctx,
                                                           MtpNextnRowSliceRecord slice,
                                                           rust::Slice<float> out) noexcept;
[[nodiscard]] MtpNativeOpResult write_nextn_embeddings_rows(BorrowedLlamaContext* ctx,
                                                            MtpNextnRowSliceRecord slice,
                                                            rust::Slice<const float> data) noexcept;
[[nodiscard]] MtpNativeTokenResult greedy_sample_context(const BorrowedLlamaModel* model,
                                                         BorrowedLlamaContext* ctx,
                                                         std::int32_t row_index) noexcept;
[[nodiscard]] MtpNativeOpResult clear_mtp_state(BorrowedMtpTargetHandles handles,
                                                std::int32_t session_pos,
                                                MtpPrefixStateHandle& state) noexcept;
[[nodiscard]] MtpNativeOpResult trim_mtp_state(BorrowedMtpTargetHandles handles,
                                               std::int32_t token_count,
                                               MtpPrefixStateHandle& state) noexcept;
[[nodiscard]] MtpNativeOpResult sync_mtp_target_inputs(BorrowedMtpTargetHandles handles,
                                                       MtpSyncInputSpecRecord input_spec,
                                                       rust::Slice<const std::int32_t> token_ids,
                                                       rust::Slice<const float> input_embeddings,
                                                       MtpPrefixStateHandle& state,
                                                       MtpScratchHandle& scratch) noexcept;
[[nodiscard]] MtpNativeDraftResult propose_mtp_next_draft(BorrowedMtpTargetHandles handles,
                                                          MtpProposeRequestRecord request,
                                                          MtpPrefixStateHandle& state,
                                                          MtpScratchHandle& scratch) noexcept;
[[nodiscard]] MtpNativeDraftResult propose_mtp_after_row(BorrowedMtpTargetHandles handles,
                                                         MtpProposeAfterRowRequestRecord request,
                                                         MtpPrefixStateHandle& state,
                                                         MtpScratchHandle& scratch) noexcept;
[[nodiscard]] BorrowedLlamaContext* companion_mtp_context(const BorrowedLlamaContext* ctx) noexcept;
[[nodiscard]] MtpNativeOpResult configure_external_mtp_capture(BorrowedLlamaContext* ctx,
                                                               bool enable) noexcept;
[[nodiscard]] MtpCaptureTakeResult take_external_mtp_embeddings(BorrowedLlamaContext* ctx) noexcept;

} // namespace skippy::ffi
