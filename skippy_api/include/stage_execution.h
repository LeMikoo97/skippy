#pragma once

// Pure C++23 stage execution contract dependency checks, single-step planning,
// legacy decode-batch validation, mixed-iteration batch planning, and batched
// frontier/export slice layout planning: the llama-free host half of
// `src/skippy/stage_execution_contract.cpp`, `execution-single.cpp`, and
// `execution-batch.cpp`.
//
// Ownership:
//   StageExecutionError, ExecutionPhaseHint, ExecutionProfileKind,
//   SingleStepKind, StageInputSource, ExportSliceTransferKind,
//   StepTokenCount, MtpDraftBudget, UbatchTokenLimit, ExecutionProfileSelection,
//   CausalReadoutCapabilities, StageExecutionRole
//                                  trivially copyable values
//   AdmittedParameterSet, AdmittedReadoutRequest, StageExecutionContract
//                                  value types owning their validated vectors;
//                                  accessors return spans borrowing `*this`
//                                  (`&`-qualified, deleted on `const&&`)
//   BatchIterationPlan, ExportSlicePlan, LegacyDecodeBatchPlan
//                                  value types owning planned buffers; borrow
//                                  accessors are `&`-qualified and deleted on `const&&`
//   ExecutionDependencyCheckInputs, BatchIterationRequest,
//   BatchIterationItem, CausalReadoutSpec
//                                  non-owning view bundles over caller inputs
//
// Threading: all types have value semantics (`immutable after construction`
// when shared read-only). All validation and planning functions are pure and
// safe to call concurrently.
//
// Nothing here depends on llama.cpp or nlohmann::json.

#include "activation_layout.h"
#include "skippy/narrow.h"
#include "skippy/poison.h"
#include "stage_plan.h"
#include "types.h"

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy {

inline constexpr std::size_t kMaxMtpDraftTokens = 8;
inline constexpr std::size_t kMaxCausalReadoutTokens = 256;
inline constexpr std::int32_t kDefaultPosPerEmbedding = 1;
inline constexpr std::int32_t kMRopePosPerEmbedding = 4;

enum class StageExecutionError : std::uint8_t {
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
};

enum class ExecutionPhaseHint : std::uint8_t {
    Auto = 0,
    Prefill = 1,
    Decode = 2,
};

enum class ExecutionProfileKind : std::uint8_t {
    Decoder = 0,
    DecoderEmbeddings = 1,
    Auxiliary = 2,
};

enum class SingleStepKind : std::uint8_t {
    Prefill = 0,
    Decode = 1,
    Verify = 2,
};

enum class StageInputSource : std::uint8_t {
    Tokens = 0,
    ActivationFrame = 1,
};

enum class ExportSliceTransferKind : std::uint8_t {
    PackedPlanes = 0,
    Strided2D = 1,
};

/// Validated positive token count (`>= 1` and fitting in signed 32-bit batch counts).
class StepTokenCount {
public:
    [[nodiscard]] static constexpr std::expected<StepTokenCount, StageExecutionError>
    make(std::size_t count) noexcept {
        if (count == 0U) return std::unexpected(StageExecutionError::EmptyTokenInput);
        const std::optional<std::int32_t> i32 = narrow<std::int32_t>(count);
        if (!i32.has_value()) return std::unexpected(StageExecutionError::TokenCountOverflow);
        return StepTokenCount{Raw{.count = count, .i32 = *i32}};
    }

    [[nodiscard]] constexpr std::size_t count() const noexcept { return count_; }
    [[nodiscard]] constexpr std::int32_t as_i32() const noexcept { return as_i32_; }
    [[nodiscard]] constexpr std::uint32_t as_u32() const noexcept {
        return static_cast<std::uint32_t>(as_i32_); // bounded by: as_i32_ >= 1
    }

    friend constexpr bool operator==(StepTokenCount, StepTokenCount) = default;
    friend constexpr auto operator<=>(StepTokenCount, StepTokenCount) = default;

private:
    struct Raw {
        std::size_t count;
        std::int32_t i32;
    };

    explicit constexpr StepTokenCount(Raw raw) noexcept : count_(raw.count), as_i32_(raw.i32) {}

    std::size_t count_;
    std::int32_t as_i32_;
};

static_assert(!std::is_default_constructible_v<StepTokenCount>);
static_assert(!std::is_constructible_v<StepTokenCount, std::size_t>);
static_assert(!std::is_constructible_v<StepTokenCount, std::size_t, std::int32_t>);
static_assert(std::is_trivially_copyable_v<StepTokenCount>);

/// Bounded MTP draft token budget in `[0, kMaxMtpDraftTokens]`.
class MtpDraftBudget {
public:
    [[nodiscard]] static constexpr MtpDraftBudget zero() noexcept { return MtpDraftBudget{0U}; }

    [[nodiscard]] static constexpr MtpDraftBudget clamp(std::size_t requested) noexcept {
        return MtpDraftBudget{std::min(requested, kMaxMtpDraftTokens)};
    }

    [[nodiscard]] static constexpr std::expected<MtpDraftBudget, StageExecutionError>
    make(std::size_t requested) noexcept {
        if (requested > kMaxMtpDraftTokens) {
            return std::unexpected(StageExecutionError::OutputCapacityTooSmall);
        }
        return MtpDraftBudget{requested};
    }

    [[nodiscard]] constexpr std::size_t tokens() const noexcept { return tokens_; }

    friend constexpr bool operator==(MtpDraftBudget, MtpDraftBudget) = default;
    friend constexpr auto operator<=>(MtpDraftBudget, MtpDraftBudget) = default;

private:
    explicit constexpr MtpDraftBudget(std::size_t tokens) noexcept : tokens_(tokens) {}
    std::size_t tokens_;
};

static_assert(!std::is_default_constructible_v<MtpDraftBudget>);
static_assert(!std::is_constructible_v<MtpDraftBudget, std::size_t>);
static_assert(std::is_trivially_copyable_v<MtpDraftBudget>);

/// Closed selector for the execution profile realized by a stage graph.
class ExecutionProfileSelection {
public:
    [[nodiscard]] static constexpr ExecutionProfileSelection decoder() noexcept {
        return ExecutionProfileSelection{
            Spec{.kind = ExecutionProfileKind::Decoder, .auxiliary_offset = 0}};
    }

    [[nodiscard]] static constexpr ExecutionProfileSelection decoder_embeddings() noexcept {
        return ExecutionProfileSelection{
            Spec{.kind = ExecutionProfileKind::DecoderEmbeddings, .auxiliary_offset = 0}};
    }

    [[nodiscard]] static constexpr std::expected<ExecutionProfileSelection, StageExecutionError>
    auxiliary(std::int32_t offset) noexcept {
        if (offset < 0) return std::unexpected(StageExecutionError::InvalidAuxiliaryOffset);
        return ExecutionProfileSelection{
            Spec{.kind = ExecutionProfileKind::Auxiliary, .auxiliary_offset = offset}};
    }

    [[nodiscard]] constexpr ExecutionProfileKind kind() const noexcept { return kind_; }
    [[nodiscard]] constexpr std::optional<std::int32_t> auxiliary_offset() const noexcept {
        if (kind_ != ExecutionProfileKind::Auxiliary) return std::nullopt;
        return auxiliary_offset_;
    }

    friend constexpr bool operator==(ExecutionProfileSelection,
                                     ExecutionProfileSelection) = default;

private:
    struct Spec {
        ExecutionProfileKind kind;
        std::int32_t auxiliary_offset;
    };

    explicit constexpr ExecutionProfileSelection(Spec spec) noexcept
        : kind_(spec.kind), auxiliary_offset_(spec.auxiliary_offset) {}

    ExecutionProfileKind kind_;
    std::int32_t auxiliary_offset_;
};

static_assert(!std::is_default_constructible_v<ExecutionProfileSelection>);
static_assert(
    !std::is_constructible_v<ExecutionProfileSelection, ExecutionProfileKind, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ExecutionProfileSelection>);

/// Sorted, deduplicated set of non-empty tensor parameter names.
class AdmittedParameterSet {
public:
    /// Validates a pre-canonicalized (non-empty, strictly sorted, unique) contract parameter list.
    [[nodiscard]] static std::expected<AdmittedParameterSet, StageExecutionError>
    make_admitted(std::span<const std::string_view> names);

    /// Sorts and deduplicates an unordered list of non-empty parameter names.
    [[nodiscard]] static std::expected<AdmittedParameterSet, StageExecutionError>
    canonicalize(std::span<const std::string_view> names);

    /// View into `parameters_`.
    [[nodiscard]] std::span<const TensorId> parameters() const& noexcept { return parameters_; }
    [[nodiscard]] std::span<const TensorId> parameters() const&& SKIPPY_DELETE(
        "a temporary cannot hand out parameter ids it borrows; name the parameter set first");

    [[nodiscard]] bool empty() const noexcept { return parameters_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return parameters_.size(); }

    friend bool operator==(const AdmittedParameterSet&, const AdmittedParameterSet&) = default;

private:
    explicit AdmittedParameterSet(std::vector<TensorId> parameters) noexcept
        : parameters_(std::move(parameters)) {}

    std::vector<TensorId> parameters_;
};

static_assert(!std::is_default_constructible_v<AdmittedParameterSet>);
static_assert(!std::is_constructible_v<AdmittedParameterSet, std::vector<TensorId>>);
static_assert(std::is_nothrow_move_constructible_v<AdmittedParameterSet>);
static_assert(std::is_nothrow_move_assignable_v<AdmittedParameterSet>);
static_assert(std::is_nothrow_destructible_v<AdmittedParameterSet>);

/// Admitted execution contract covering decoder, embedding-input, MTP auxiliary,
/// and borrowed resident tensor profiles.
class StageExecutionContract {
public:
    static constexpr std::int32_t kSupportedVersion = 1;

    struct AuxiliarySpec {
        std::int32_t offset = 0;
        std::span<const std::string_view> parameters;
    };

    struct Spec {
        std::int32_t version = kSupportedVersion;
        LayerRange range{};
        std::span<const std::string_view> decoder;
        std::optional<std::span<const std::string_view>> decoder_embeddings = std::nullopt;
        std::span<const AuxiliarySpec> auxiliary;
        std::optional<std::span<const std::string_view>> borrowed = std::nullopt;
    };

    struct AuxiliaryProfileEntry {
        std::int32_t offset = 0;
        AdmittedParameterSet parameters;

        friend bool operator==(const AuxiliaryProfileEntry&,
                               const AuxiliaryProfileEntry&) = default;
    };

    [[nodiscard]] static std::expected<StageExecutionContract, StageExecutionError>
    make(const Spec& spec);

    [[nodiscard]] std::int32_t version() const noexcept { return version_; }
    [[nodiscard]] LayerRange range() const noexcept { return range_; }

    /// View into `decoder_`.
    [[nodiscard]] std::span<const TensorId> decoder() const& noexcept {
        return decoder_.parameters();
    }
    [[nodiscard]] std::span<const TensorId> decoder() const&& SKIPPY_DELETE(
        "a temporary contract cannot hand out decoder parameters it borrows; name the contract "
        "first");

    /// View into `decoder_embeddings_`.
    [[nodiscard]] std::optional<std::span<const TensorId>> decoder_embeddings() const& noexcept {
        if (!decoder_embeddings_.has_value()) return std::nullopt;
        return decoder_embeddings_->parameters();
    }
    [[nodiscard]] std::optional<std::span<const TensorId>>
    decoder_embeddings() const&& SKIPPY_DELETE(
        "a temporary contract cannot hand out embedding parameters it borrows; name the contract "
        "first");

    /// View into `auxiliary_`.
    [[nodiscard]] std::span<const AuxiliaryProfileEntry> auxiliary() const& noexcept {
        return auxiliary_;
    }
    [[nodiscard]] std::span<const AuxiliaryProfileEntry> auxiliary() const&& SKIPPY_DELETE(
        "a temporary contract cannot hand out auxiliary profiles it borrows; name the contract "
        "first");

    /// View into `borrowed_`.
    [[nodiscard]] std::span<const TensorId> borrowed() const& noexcept {
        return borrowed_.parameters();
    }
    [[nodiscard]] std::span<const TensorId> borrowed() const&& SKIPPY_DELETE(
        "a temporary contract cannot hand out borrowed parameters; name the contract first");

    /// Expected parameter list for `selection`, borrowing storage from `*this`.
    [[nodiscard]] std::expected<std::span<const TensorId>, StageExecutionError>
    expected_parameters(ExecutionProfileSelection selection) const& noexcept;
    [[nodiscard]] std::expected<std::span<const TensorId>, StageExecutionError>
    expected_parameters(ExecutionProfileSelection selection) const&& SKIPPY_DELETE(
        "a temporary contract cannot hand out expected profile parameters; name the contract "
        "first");

    /// Sorted, deduplicated union of all admitted profile and borrowed parameters.
    [[nodiscard]] std::vector<TensorId> resident_union() const;

    friend bool operator==(const StageExecutionContract&, const StageExecutionContract&) = default;

private:
    struct State {
        std::int32_t version = kSupportedVersion;
        LayerRange range{};
        AdmittedParameterSet decoder;
        std::optional<AdmittedParameterSet> decoder_embeddings;
        std::vector<AuxiliaryProfileEntry> auxiliary;
        AdmittedParameterSet borrowed;
    };

    explicit StageExecutionContract(State state) noexcept
        : version_(state.version), range_(state.range), decoder_(std::move(state.decoder)),
          decoder_embeddings_(std::move(state.decoder_embeddings)),
          auxiliary_(std::move(state.auxiliary)), borrowed_(std::move(state.borrowed)) {}

    std::int32_t version_;
    LayerRange range_;
    AdmittedParameterSet decoder_;
    std::optional<AdmittedParameterSet> decoder_embeddings_;
    std::vector<AuxiliaryProfileEntry> auxiliary_;
    AdmittedParameterSet borrowed_;
};

static_assert(!std::is_default_constructible_v<StageExecutionContract>);
static_assert(std::is_nothrow_move_constructible_v<StageExecutionContract>);
static_assert(std::is_nothrow_move_assignable_v<StageExecutionContract>);
static_assert(std::is_nothrow_destructible_v<StageExecutionContract>);

struct ExecutionDependencyCheckInputs {
    LayerRange stage_range{};
    std::optional<std::reference_wrapper<const StageExecutionContract>> contract = std::nullopt;
    ExecutionProfileSelection profile = ExecutionProfileSelection::decoder();
    std::span<const std::string_view> resident_tensor_names;
    std::span<const std::string_view> realized_parameters;
};

/// Validates stage resident closure and realized graph dependencies against an admitted contract.
[[nodiscard]] std::expected<void, StageExecutionError>
validate_execution_dependencies(const ExecutionDependencyCheckInputs& inputs);

/// Model capabilities gating causal token-probability readouts.
struct CausalReadoutCapabilities {
    bool has_decoder = false;
    bool has_encoder = false;
    bool has_causal_attention = false;
    bool is_diffusion = false;
    std::int32_t vocabulary_size = 0;

    [[nodiscard]] constexpr bool supports_causal_readout() const noexcept {
        return has_decoder && !has_encoder && has_causal_attention && !is_diffusion;
    }

    friend constexpr bool operator==(const CausalReadoutCapabilities&,
                                     const CausalReadoutCapabilities&) = default;
};

static_assert(std::is_trivially_copyable_v<CausalReadoutCapabilities>);

/// Caller-supplied selected-token readout span and destination capacity.
struct CausalReadoutSpec {
    std::span<const Token> token_ids;
    std::size_t output_capacity = 0;
};

/// Validated selected-token readout tokens inside vocabulary bounds.
class AdmittedReadoutRequest {
public:
    [[nodiscard]] static std::expected<AdmittedReadoutRequest, StageExecutionError>
    make(const CausalReadoutSpec& spec, const CausalReadoutCapabilities& capabilities);

    /// View into `token_ids_`.
    [[nodiscard]] std::span<const Token> token_ids() const& noexcept { return token_ids_; }
    [[nodiscard]] std::span<const Token> token_ids() const&& SKIPPY_DELETE(
        "a temporary readout request cannot hand out token ids it borrows; name the request first");

    [[nodiscard]] std::size_t token_count() const noexcept { return token_ids_.size(); }

    friend bool operator==(const AdmittedReadoutRequest&, const AdmittedReadoutRequest&) = default;

private:
    explicit AdmittedReadoutRequest(std::vector<Token> token_ids) noexcept
        : token_ids_(std::move(token_ids)) {}

    std::vector<Token> token_ids_;
};

static_assert(!std::is_default_constructible_v<AdmittedReadoutRequest>);
static_assert(!std::is_constructible_v<AdmittedReadoutRequest, std::vector<Token>>);
static_assert(std::is_nothrow_move_constructible_v<AdmittedReadoutRequest>);
static_assert(std::is_nothrow_move_assignable_v<AdmittedReadoutRequest>);
static_assert(std::is_nothrow_destructible_v<AdmittedReadoutRequest>);

/// Stage topology role controlling token-vs-activation input and terminal logits/sampling.
struct StageExecutionRole {
    LayerRange stage_range{};
    bool is_filtered_stage = false;
    bool is_terminal_stage = true;
    bool emits_activation_frame = false;

    [[nodiscard]] constexpr bool requires_activation_input() const noexcept {
        return is_filtered_stage && stage_range.start > 0;
    }

    friend constexpr bool operator==(const StageExecutionRole&,
                                     const StageExecutionRole&) = default;
};

static_assert(std::is_trivially_copyable_v<StageExecutionRole>);

struct SingleStepRequest {
    StageExecutionRole role{};
    SingleStepKind kind = SingleStepKind::Prefill;
    std::size_t token_count = 0;
    std::int32_t session_n_past = 0;
    std::int32_t n_pos_per_embd = kDefaultPosPerEmbedding;
    bool has_positions = false;
    std::size_t position_count = 0;
    bool request_logits = false;
    bool want_predicted_token = false;
    std::size_t output_token_capacity = 0;
    std::size_t requested_mtp_draft_tokens = 0;
    std::optional<ActivationInputValidationRequest> activation_input = std::nullopt;
    std::optional<OutputFramePlanRequest> activation_output = std::nullopt;
};

struct SingleStepPlan {
    StepTokenCount token_count;
    StageInputSource input_source = StageInputSource::Tokens;
    ExecutionPhaseHint phase_hint = ExecutionPhaseHint::Auto;
    bool request_logits = false;
    bool sample_output_token = false;
    bool emits_activation_frame = false;
    MtpDraftBudget mtp_draft_budget{MtpDraftBudget::zero()};
    std::optional<ActivationFrameDescriptor> output_frame = std::nullopt;
};

/// Validates and plans a single-session prefill, decode, or verify execution step.
[[nodiscard]] std::expected<SingleStepPlan, StageExecutionError>
plan_single_step(const SingleStepRequest& request);

struct LegacyDecodeSessionDescriptor {
    std::uint64_t session_handle_id = 0;
    std::uint64_t context_id = 0;
    std::uint64_t stage_model_id = 0;
    SequenceId sequence_id{0};
    std::int32_t session_n_past = 0;
    Token token_id{0};
};

struct LegacyDecodeBatchRequest {
    StageExecutionRole role{};
    std::uint64_t expected_context_id = 0;
    std::uint64_t expected_stage_model_id = 0;
    std::span<const LegacyDecodeSessionDescriptor> sessions;
    std::size_t predicted_token_capacity = 0;
};

class LegacyDecodeBatchPlan {
public:
    [[nodiscard]] static std::expected<LegacyDecodeBatchPlan, StageExecutionError>
    from_parts(std::vector<Token> tokens, std::vector<std::int32_t> positions,
               std::vector<SequenceId> sequence_ids) noexcept;

    [[nodiscard]] std::span<const Token> tokens() const& noexcept { return tokens_; }
    [[nodiscard]] std::span<const Token> tokens() const&& SKIPPY_DELETE(
        "a temporary batch plan cannot hand out tokens it borrows; name the plan first");

    [[nodiscard]] std::span<const std::int32_t> positions() const& noexcept { return positions_; }
    [[nodiscard]] std::span<const std::int32_t> positions() const&& SKIPPY_DELETE(
        "a temporary batch plan cannot hand out positions it borrows; name the plan first");

    [[nodiscard]] std::span<const SequenceId> sequence_ids() const& noexcept {
        return sequence_ids_;
    }
    [[nodiscard]] std::span<const SequenceId> sequence_ids() const&& SKIPPY_DELETE(
        "a temporary batch plan cannot hand out sequence ids it borrows; name the plan first");

    [[nodiscard]] std::size_t request_count() const noexcept { return tokens_.size(); }

private:
    struct State {
        std::vector<Token> tokens;
        std::vector<std::int32_t> positions;
        std::vector<SequenceId> sequence_ids;
    };

    explicit LegacyDecodeBatchPlan(State state) noexcept
        : tokens_(std::move(state.tokens)), positions_(std::move(state.positions)),
          sequence_ids_(std::move(state.sequence_ids)) {}

    std::vector<Token> tokens_;
    std::vector<std::int32_t> positions_;
    std::vector<SequenceId> sequence_ids_;
};

/// Validates and plans a legacy single-token-per-lane sampled decode batch.
[[nodiscard]] std::expected<LegacyDecodeBatchPlan, StageExecutionError>
plan_legacy_decode_batch(const LegacyDecodeBatchRequest& request);

/// Typed ubatch token limit (`unbounded()` or positive `bounded(max_tokens)`).
class UbatchTokenLimit {
public:
    [[nodiscard]] static constexpr UbatchTokenLimit unbounded() noexcept {
        return UbatchTokenLimit{std::nullopt};
    }

    [[nodiscard]] static constexpr std::expected<UbatchTokenLimit, StageExecutionError>
    bounded(std::size_t max_tokens) noexcept {
        return StepTokenCount::make(max_tokens).transform([](StepTokenCount limit) noexcept {
            return UbatchTokenLimit{limit};
        });
    }

    [[nodiscard]] constexpr bool is_unbounded() const noexcept { return !max_tokens_.has_value(); }

    [[nodiscard]] constexpr std::optional<StepTokenCount> max_tokens() const noexcept {
        return max_tokens_;
    }

    [[nodiscard]] constexpr std::expected<StepTokenCount, StageExecutionError>
    admit_total(std::size_t total_tokens) const noexcept {
        const std::expected<StepTokenCount, StageExecutionError> count =
            StepTokenCount::make(total_tokens);
        if (!count.has_value()) return count;
        if (max_tokens_.has_value() && count->count() > max_tokens_->count()) {
            return std::unexpected(StageExecutionError::ExportBatchExceedsUbatch);
        }
        return *count;
    }

    friend constexpr bool operator==(UbatchTokenLimit, UbatchTokenLimit) = default;

private:
    explicit constexpr UbatchTokenLimit(std::optional<StepTokenCount> max_tokens) noexcept
        : max_tokens_(max_tokens) {}

    std::optional<StepTokenCount> max_tokens_;
};

static_assert(!std::is_default_constructible_v<UbatchTokenLimit>);
static_assert(!std::is_constructible_v<UbatchTokenLimit, std::size_t>);
static_assert(!std::is_constructible_v<UbatchTokenLimit, std::optional<StepTokenCount>>);
static_assert(std::is_trivially_copyable_v<UbatchTokenLimit>);

struct BatchStageEnvironment {
    StageExecutionRole role{};
    std::uint64_t context_id = 0;
    std::uint64_t stage_model_id = 0;
    std::int32_t n_pos_per_embd = kDefaultPosPerEmbedding;
    UbatchTokenLimit ubatch_limit{UbatchTokenLimit::unbounded()};
    bool kv_unified = true;
    bool is_recurrent_or_hybrid = false;
    CausalReadoutCapabilities readout_capabilities{};
    std::optional<std::reference_wrapper<const ActivationBoundarySpec>> input_boundary =
        std::nullopt;
    std::optional<std::reference_wrapper<const ActivationBoundarySpec>> output_boundary =
        std::nullopt;
};

struct BatchIterationItem {
    std::uint64_t session_handle_id = 0;
    std::uint64_t context_id = 0;
    std::uint64_t stage_model_id = 0;
    SequenceId sequence_id{0};
    std::int32_t session_n_past = 0;
    std::span<const Token> token_ids;
    std::span<const std::int32_t> positions;
    bool sample_last = false;
    bool sampling_backend_enabled = false;
    std::optional<CausalReadoutSpec> readout = std::nullopt;
    std::optional<std::reference_wrapper<const ActivationFrameDescriptor>> input_desc =
        std::nullopt;
    std::span<const std::uint8_t> input_payload;
    std::optional<OutputFramePlanRequest> output_plan = std::nullopt;
};

struct BatchIterationRequest {
    BatchStageEnvironment env{};
    std::span<const BatchIterationItem> items;
    std::size_t sampled_output_capacity = 0;
};

struct BatchFrontierCopySlice {
    std::size_t request_index = 0;
    std::size_t source_offset_bytes = 0;
    std::size_t destination_offset_bytes = 0;
    std::size_t copy_bytes = 0;

    friend constexpr bool operator==(const BatchFrontierCopySlice&,
                                     const BatchFrontierCopySlice&) = default;
};

struct BatchFrontierPartPlan {
    ActivationIdentity identity = ActivationIdentity::zero();
    ActivationBlockSpec block_spec;
    ActivationPartRank rank;
    TokenAxis token_axis;
    std::array<std::int64_t, kMaxActivationDims> combined_dimensions{};
    std::array<std::uint64_t, kMaxActivationDims> byte_strides{};
    std::size_t total_payload_bytes = 0;
    std::vector<BatchFrontierCopySlice> copy_slices;
    std::vector<SequenceId> sequence_ids;
    std::vector<std::size_t> sequence_offsets;
    std::vector<std::int32_t> sequence_pos_starts;
};

class BatchIterationPlan {
public:
    BatchIterationPlan(const BatchIterationPlan&) = delete;
    BatchIterationPlan& operator=(const BatchIterationPlan&) = delete;
    BatchIterationPlan(BatchIterationPlan&&) noexcept = default;
    BatchIterationPlan& operator=(BatchIterationPlan&&) noexcept = default;
    ~BatchIterationPlan() noexcept = default;

    struct State {
        std::vector<std::size_t> token_offsets;
        std::size_t total_tokens = 0;
        std::vector<Token> flat_tokens;
        std::vector<std::int32_t> flat_positions;
        std::vector<SequenceId> flat_sequence_ids;
        std::vector<std::uint8_t> flat_logits_flags;
        std::vector<std::size_t> sampled_request_indices;
        std::vector<std::int32_t> sampled_batch_rows;
        std::vector<std::size_t> readout_request_indices;
        std::vector<std::int32_t> readout_batch_rows;
        std::vector<std::size_t> retire_backend_sampling_indices;
        std::vector<ActivationFrameDescriptor> planned_outputs;
        std::vector<BatchFrontierPartPlan> frontier_parts;
    };

    [[nodiscard]] std::size_t total_tokens() const noexcept { return state_.total_tokens; }

    [[nodiscard]] std::span<const std::size_t> token_offsets() const& noexcept {
        return state_.token_offsets;
    }
    [[nodiscard]] std::span<const std::size_t> token_offsets() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out offsets it borrows; name the plan first");

    [[nodiscard]] std::span<const Token> flat_tokens() const& noexcept {
        return state_.flat_tokens;
    }
    [[nodiscard]] std::span<const Token> flat_tokens() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out tokens it borrows; name the plan first");

    [[nodiscard]] std::span<const std::int32_t> flat_positions() const& noexcept {
        return state_.flat_positions;
    }
    [[nodiscard]] std::span<const std::int32_t> flat_positions() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out positions it borrows; name the plan "
        "first");

    [[nodiscard]] std::span<const SequenceId> flat_sequence_ids() const& noexcept {
        return state_.flat_sequence_ids;
    }
    [[nodiscard]] std::span<const SequenceId> flat_sequence_ids() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out sequence ids it borrows; name the plan "
        "first");

    [[nodiscard]] std::span<const std::uint8_t> flat_logits_flags() const& noexcept {
        return state_.flat_logits_flags;
    }
    [[nodiscard]] std::span<const std::uint8_t> flat_logits_flags() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out logit flags it borrows; name the plan "
        "first");

    [[nodiscard]] std::span<const std::size_t> sampled_request_indices() const& noexcept {
        return state_.sampled_request_indices;
    }
    [[nodiscard]] std::span<const std::size_t> sampled_request_indices() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out sampled indices it borrows; name the "
        "plan first");

    [[nodiscard]] std::span<const std::int32_t> sampled_batch_rows() const& noexcept {
        return state_.sampled_batch_rows;
    }
    [[nodiscard]] std::span<const std::int32_t> sampled_batch_rows() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out sampled rows it borrows; name the plan "
        "first");

    [[nodiscard]] std::span<const std::size_t> readout_request_indices() const& noexcept {
        return state_.readout_request_indices;
    }
    [[nodiscard]] std::span<const std::size_t> readout_request_indices() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out readout indices it borrows; name the "
        "plan first");

    [[nodiscard]] std::span<const std::int32_t> readout_batch_rows() const& noexcept {
        return state_.readout_batch_rows;
    }
    [[nodiscard]] std::span<const std::int32_t> readout_batch_rows() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out readout rows it borrows; name the plan "
        "first");

    [[nodiscard]] std::span<const std::size_t> retire_backend_sampling_indices() const& noexcept {
        return state_.retire_backend_sampling_indices;
    }
    [[nodiscard]] std::span<const std::size_t>
    retire_backend_sampling_indices() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out sampler retirement indices it borrows; "
        "name the plan first");

    [[nodiscard]] std::span<const ActivationFrameDescriptor> planned_outputs() const& noexcept {
        return state_.planned_outputs;
    }
    [[nodiscard]] std::span<const ActivationFrameDescriptor>
    planned_outputs() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out planned outputs it borrows; name the "
        "plan first");

    [[nodiscard]] std::span<const BatchFrontierPartPlan> frontier_parts() const& noexcept {
        return state_.frontier_parts;
    }
    [[nodiscard]] std::span<const BatchFrontierPartPlan> frontier_parts() const&& SKIPPY_DELETE(
        "a temporary batch iteration plan cannot hand out frontier plans it borrows; name the plan "
        "first");

private:
    explicit BatchIterationPlan(State state) noexcept : state_(std::move(state)) {}

    friend std::expected<BatchIterationPlan, StageExecutionError>
    plan_batch_iteration(const BatchIterationRequest& request);

    State state_;
};

static_assert(!std::is_default_constructible_v<BatchIterationPlan>);
static_assert(!std::is_constructible_v<BatchIterationPlan, BatchIterationPlan::State>);
static_assert(!std::is_copy_constructible_v<BatchIterationPlan>);
static_assert(!std::is_copy_assignable_v<BatchIterationPlan>);
static_assert(std::is_nothrow_move_constructible_v<BatchIterationPlan>);
static_assert(std::is_nothrow_move_assignable_v<BatchIterationPlan>);
static_assert(std::is_nothrow_destructible_v<BatchIterationPlan>);

/// Validates and plans a mixed prefill/decode iteration batch, readout targets,
/// output frame descriptors, and concatenated frontier activation copies.
[[nodiscard]] std::expected<BatchIterationPlan, StageExecutionError>
plan_batch_iteration(const BatchIterationRequest& request);

struct ExportTensorGeometry {
    ActivationBlockSpec block_spec;
    std::array<std::int64_t, kMaxActivationDims> dimensions{};
    std::array<std::uint64_t, kMaxActivationDims> byte_strides{};
};

struct ExportSliceRequest {
    ExportTensorGeometry source_tensor;
    ActivationPartDescriptor destination_part;
    std::size_t batch_total_tokens = 0;
    std::size_t request_token_offset = 0;
    std::size_t request_token_count = 0;
};

struct ExportSliceOp {
    std::size_t source_offset_bytes = 0;
    std::size_t destination_offset_bytes = 0;
    std::size_t row_bytes = 0;
    std::size_t row_count = 1;
    std::size_t source_row_stride_bytes = 0;
    std::size_t destination_row_stride_bytes = 0;

    friend constexpr bool operator==(const ExportSliceOp&, const ExportSliceOp&) = default;
};

class ExportSlicePlan {
public:
    ExportSlicePlan(const ExportSlicePlan&) = delete;
    ExportSlicePlan& operator=(const ExportSlicePlan&) = delete;
    ExportSlicePlan(ExportSlicePlan&&) noexcept = default;
    ExportSlicePlan& operator=(ExportSlicePlan&&) noexcept = default;
    ~ExportSlicePlan() noexcept = default;

    [[nodiscard]] ExportSliceTransferKind kind() const noexcept { return kind_; }

    /// View into `ops_`.
    [[nodiscard]] std::span<const ExportSliceOp> ops() const& noexcept { return ops_; }
    [[nodiscard]] std::span<const ExportSliceOp> ops() const&& SKIPPY_DELETE(
        "a temporary export slice plan cannot hand out copy operations it borrows; name the plan "
        "first");

private:
    ExportSlicePlan(ExportSliceTransferKind kind, std::vector<ExportSliceOp> ops) noexcept
        : kind_(kind), ops_(std::move(ops)) {}

    friend std::expected<ExportSlicePlan, StageExecutionError>
    plan_batched_export_copy(const ExportSliceRequest& request);

    ExportSliceTransferKind kind_;
    std::vector<ExportSliceOp> ops_;
};

static_assert(!std::is_default_constructible_v<ExportSlicePlan>);
static_assert(
    !std::is_constructible_v<ExportSlicePlan, ExportSliceTransferKind, std::vector<ExportSliceOp>>);
static_assert(!std::is_copy_constructible_v<ExportSlicePlan>);
static_assert(!std::is_copy_assignable_v<ExportSlicePlan>);
static_assert(std::is_nothrow_move_constructible_v<ExportSlicePlan>);
static_assert(std::is_nothrow_move_assignable_v<ExportSlicePlan>);
static_assert(std::is_nothrow_destructible_v<ExportSlicePlan>);

/// Validates a live export tensor against one request's slice of a batched iteration
/// and computes the packed or strided-2D transfer operations.
[[nodiscard]] std::expected<ExportSlicePlan, StageExecutionError>
plan_batched_export_copy(const ExportSliceRequest& request);

} // namespace skippy
