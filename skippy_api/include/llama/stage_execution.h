#pragma once

// Native llama.cpp stage execution wrappers over public `llama.h` and `ggml-backend.h`,
// composing pure stage execution planning, activation frame layout validation,
// `ChatSampler`, `SampleExecutor` / `TaskPool`, per-token logprobs/signals, and
// `SessionState`.
//
// Ownership:
//   NativeExecutionError, SampleThreadCap, PosPerEmbedding, NativeBatchRow
//                                  trivially copyable value types
//   NativeExecutionFailure         value owning its diagnostic `message`
//   NativeStageCapabilities        trivially copyable value
//   NativeStageEnvironmentSpec, SingleStepExecutionContext,
//   SingleStepExecutionRequest, NativeBatchLane, LegacyBatchExecutionTarget,
//   NativeIterationItem, BatchExecutionTarget, BatchedExportSliceTarget
//                                  non-owning view bundles borrowing caller handles,
//                                  samplers, session states, and spans for the
//                                  duration of a single call only
//   NativeBatchScratch             move-only owner of reusable flat batch storage;
//                                  view accessors borrow `*this` (`&`-qualified,
//                                  deleted on `const&&`)
//   SingleStepExecutionResult      move-only / value result; `verified_tokens()`
//                                  borrows `*this` (`&`-qualified, deleted on `const&&`)
//   LegacyBatchLaneResult          value owning optional logprobs/signal
//   BatchSampledOutcome            trivially copyable sampled item outcome
//   BatchIterationResult           move-only owner of `BatchIterationPlan` and
//                                  compact sampled outputs; borrow accessors are
//                                  `&`-qualified and deleted on `const&&`
//
// Threading:
//   `NativeBatchScratch`, `SessionState`, and `ChatSampler` are *not thread-affine;
//   serialise calls* per instance. Shared `llama_context` concurrent sampling in
//   `execute_batch_iteration()` requires distinct `SessionState` and `ChatSampler`
//   instances per item and synchronises the context before dispatching workers.

#include "../activation_layout.h"
#include "../sample_executor.h"
#include "../selected_log_probs.h"
#include "../session_state.h"
#include "../stage_execution.h"
#include "../types.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama-stage.h"
#include "llama.h"
#include "llama/chat_sampling.h"
#include "llama/logprobs.h"
#include "llama/prepared_export.h"
#include "llama/signals.h"
#include "skippy/narrow.h"
#include "skippy/poison.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy::llama {

/// Why a native stage execution operation failed.
enum class NativeExecutionError : std::uint8_t {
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
};

/// Native stage execution failure carrying a categorised code, explanation, and
/// optional underlying pure planner rejection (`!plan_status.has_value()`).
struct NativeExecutionFailure {
    NativeExecutionError code = NativeExecutionError::InvalidArgument;
    std::string message;
    std::expected<void, skippy::StageExecutionError> plan_status;

    [[nodiscard]] static NativeExecutionFailure out_of_memory() noexcept {
        return NativeExecutionFailure{
            .code = NativeExecutionError::OutOfMemory,
            .message = {},
            .plan_status = {},
        };
    }
};

static_assert(std::is_nothrow_move_constructible_v<NativeExecutionFailure>);
static_assert(noexcept(NativeExecutionFailure::out_of_memory()));

/// Validated thread cap for concurrent wave sampling (`0` = shared pool auto,
/// `1` = inline on caller thread, `N >= 1` = caller plus up to `N - 1` helpers).
class SampleThreadCap {
public:
    [[nodiscard]] static constexpr SampleThreadCap auto_pool() noexcept {
        return SampleThreadCap{0U};
    }

    [[nodiscard]] static constexpr SampleThreadCap inline_only() noexcept {
        return SampleThreadCap{1U};
    }

    [[nodiscard]] static constexpr std::expected<SampleThreadCap, NativeExecutionError>
    capped(std::uint32_t max_threads) noexcept {
        if (max_threads == 0U) {
            return std::unexpected(NativeExecutionError::InvalidArgument);
        }
        return SampleThreadCap{max_threads};
    }

    [[nodiscard]] static constexpr SampleThreadCap from_raw(std::uint32_t raw_threads) noexcept {
        return SampleThreadCap{raw_threads};
    }

    [[nodiscard]] constexpr std::uint32_t raw() const noexcept { return threads_; }
    [[nodiscard]] constexpr bool is_inline() const noexcept { return threads_ == 1U; }

    friend constexpr bool operator==(SampleThreadCap, SampleThreadCap) = default;
    friend constexpr auto operator<=>(SampleThreadCap, SampleThreadCap) = default;

private:
    explicit constexpr SampleThreadCap(std::uint32_t threads) noexcept : threads_(threads) {}
    std::uint32_t threads_;
};

static_assert(!std::is_default_constructible_v<SampleThreadCap>);
static_assert(!std::is_constructible_v<SampleThreadCap, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<SampleThreadCap>);

/// Validated positive position-sideband width per embedding (`1` or `4` for M-RoPE).
class PosPerEmbedding {
public:
    [[nodiscard]] static constexpr PosPerEmbedding one() noexcept {
        return PosPerEmbedding{skippy::kDefaultPosPerEmbedding};
    }

    [[nodiscard]] static constexpr std::expected<PosPerEmbedding, NativeExecutionError>
    make(std::int32_t dims) noexcept {
        if (dims <= 0) {
            return std::unexpected(NativeExecutionError::InvalidArgument);
        }
        return PosPerEmbedding{dims};
    }

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model handle
    [[nodiscard]] static std::expected<PosPerEmbedding, NativeExecutionError>
    from_model(const llama_model* model) noexcept;
    // NOLINTEND(skippy-no-raw-pointer)

    [[nodiscard]] constexpr std::int32_t as_i32() const noexcept { return dims_; }
    [[nodiscard]] constexpr std::size_t as_size() const noexcept {
        return static_cast<std::size_t>(dims_); // bounded by: make() enforces dims_ > 0
    }

    friend constexpr bool operator==(PosPerEmbedding, PosPerEmbedding) = default;
    friend constexpr auto operator<=>(PosPerEmbedding, PosPerEmbedding) = default;

private:
    explicit constexpr PosPerEmbedding(std::int32_t dims) noexcept : dims_(dims) {}
    std::int32_t dims_;
};

static_assert(!std::is_default_constructible_v<PosPerEmbedding>);
static_assert(!std::is_constructible_v<PosPerEmbedding, std::int32_t>);
static_assert(std::is_trivially_copyable_v<PosPerEmbedding>);

/// Validated non-negative 32-bit batch row index.
class NativeBatchRow {
public:
    [[nodiscard]] static constexpr std::expected<NativeBatchRow, NativeExecutionError>
    make(std::int32_t row) noexcept {
        if (row < 0) {
            return std::unexpected(NativeExecutionError::InvalidArgument);
        }
        return NativeBatchRow{row};
    }

    [[nodiscard]] static constexpr std::expected<NativeBatchRow, NativeExecutionError>
    from_index(std::size_t index) noexcept {
        const std::optional<std::int32_t> narrowed = skippy::narrow<std::int32_t>(index);
        if (!narrowed.has_value()) {
            return std::unexpected(NativeExecutionError::InvalidArgument);
        }
        return NativeBatchRow{*narrowed};
    }

    [[nodiscard]] static constexpr NativeBatchRow zero() noexcept { return NativeBatchRow{0}; }

    [[nodiscard]] constexpr std::int32_t as_i32() const noexcept { return row_; }
    [[nodiscard]] constexpr std::size_t as_size() const noexcept {
        return static_cast<std::size_t>(row_); // bounded by: make() enforces row_ >= 0
    }

    friend constexpr bool operator==(NativeBatchRow, NativeBatchRow) = default;
    friend constexpr auto operator<=>(NativeBatchRow, NativeBatchRow) = default;

private:
    explicit constexpr NativeBatchRow(std::int32_t row) noexcept : row_(row) {}
    std::int32_t row_;
};

static_assert(!std::is_default_constructible_v<NativeBatchRow>);
static_assert(!std::is_constructible_v<NativeBatchRow, std::int32_t>);
static_assert(!std::is_constructible_v<NativeBatchRow, std::size_t>);
static_assert(std::is_trivially_copyable_v<NativeBatchRow>);

/// Observed runtime capabilities extracted from a `llama_model` and `llama_context`.
struct NativeStageCapabilities {
    PosPerEmbedding pos_per_embd{PosPerEmbedding::one()};
    std::uint32_t n_batch = 0;
    std::uint32_t n_ubatch = 0;
    std::uint32_t n_seq_max = 0;
    bool is_recurrent_or_hybrid = false;
    skippy::CausalReadoutCapabilities readout{};
};

/// Caller-owned stage metadata combined with observed native context capabilities
/// to build a `skippy::BatchStageEnvironment`.
struct NativeStageEnvironmentSpec {
    skippy::StageExecutionRole role{};
    std::uint64_t context_id = 0;
    std::uint64_t stage_model_id = 0;
    bool kv_unified = true;
    std::optional<std::reference_wrapper<const skippy::ActivationBoundarySpec>> input_boundary =
        std::nullopt;
    std::optional<std::reference_wrapper<const skippy::ActivationBoundarySpec>> output_boundary =
        std::nullopt;
};

/// Move-only reusable backing arrays for flat `llama_batch` execution.
class NativeBatchScratch {
public:
    NativeBatchScratch() noexcept = default;
    NativeBatchScratch(const NativeBatchScratch&) = delete;
    NativeBatchScratch& operator=(const NativeBatchScratch&) = delete;
    NativeBatchScratch(NativeBatchScratch&& other) noexcept;
    NativeBatchScratch& operator=(NativeBatchScratch&& other) noexcept;
    ~NativeBatchScratch() noexcept = default;

    struct SingleBatchSpec {
        std::span<const skippy::Token> tokens;
        std::span<const std::int32_t> positions;
        PosPerEmbedding pos_per_embd;
        skippy::SequenceId sequence_id{0};
        std::int32_t session_n_past = 0;
        bool request_logits = false;
        bool logits_all = false;
    };

    [[nodiscard]] std::expected<void, NativeExecutionFailure>
    prepare_single(const SingleBatchSpec& spec) noexcept;

    [[nodiscard]] std::expected<void, NativeExecutionFailure>
    prepare_legacy_batch(const skippy::LegacyDecodeBatchPlan& plan) noexcept;

    [[nodiscard]] std::expected<void, NativeExecutionFailure>
    prepare_iteration(const skippy::BatchIterationPlan& plan) noexcept;

    [[nodiscard]] std::size_t token_count() const noexcept { return token_count_; }

    /// View into `tokens_`.
    [[nodiscard]] std::span<const llama_token> tokens() const& noexcept {
        return std::span<const llama_token>{tokens_}.first(token_count_);
    }
    [[nodiscard]] std::span<const llama_token> tokens() const&& SKIPPY_DELETE(
        "a temporary NativeBatchScratch cannot hand out tokens it borrows; name the scratch "
        "first");

    /// View into `positions_`.
    [[nodiscard]] std::span<const llama_pos> positions() const& noexcept { return positions_; }
    [[nodiscard]] std::span<const llama_pos> positions() const&& SKIPPY_DELETE(
        "a temporary NativeBatchScratch cannot hand out positions it borrows; name the scratch "
        "first");

    /// View into `logits_flags_`.
    [[nodiscard]] std::span<const std::int8_t> logits_flags() const& noexcept {
        return std::span<const std::int8_t>{logits_flags_}.first(token_count_);
    }
    [[nodiscard]] std::span<const std::int8_t> logits_flags() const&& SKIPPY_DELETE(
        "a temporary NativeBatchScratch cannot hand out logit flags it borrows; name the scratch "
        "first");

    /// Constructs a non-owning `llama_batch` view into this scratch's owned arrays.
    [[nodiscard]] llama_batch native_batch() & noexcept;
    [[nodiscard]] llama_batch native_batch() &&
        SKIPPY_DELETE(
            "a temporary NativeBatchScratch cannot hand out a llama_batch pointing into it");

private:
    std::vector<llama_token> tokens_;
    std::vector<llama_pos> positions_;
    std::vector<std::int32_t> n_seq_id_;
    std::vector<llama_seq_id> seq_values_;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_batch::seq_id requires array of llama_seq_id* pointers into seq_values_
    std::vector<llama_seq_id*> seq_id_ptrs_;
    std::vector<std::int8_t> logits_flags_;
    std::size_t token_count_ = 0;
};

static_assert(!std::is_copy_constructible_v<NativeBatchScratch>);
static_assert(!std::is_copy_assignable_v<NativeBatchScratch>);
static_assert(std::is_nothrow_move_constructible_v<NativeBatchScratch>);
static_assert(std::is_nothrow_move_assignable_v<NativeBatchScratch>);
static_assert(std::is_nothrow_destructible_v<NativeBatchScratch>);

// NOLINTBEGIN(skippy-no-raw-pointer): non-owning caller handles borrowed for a single call only
/// Target model, context, sequence, and optional execution contract for one single-step call.
struct SingleStepExecutionContext {
    const llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    skippy::SequenceId sequence_id{0};
    skippy::StageExecutionRole role{};
    std::optional<std::reference_wrapper<const skippy::StageExecutionContract>> contract =
        std::nullopt;
    skippy::ExecutionProfileSelection profile = skippy::ExecutionProfileSelection::decoder();
    std::span<const std::string_view> resident_tensor_names;
    std::span<const std::string_view> realized_parameters;
};

/// Inputs for executing one single-session prefill, decode, or verify step.
struct SingleStepExecutionRequest {
    skippy::SingleStepKind kind = skippy::SingleStepKind::Prefill;
    std::span<const skippy::Token> tokens;
    std::span<const std::int32_t> positions;
    bool request_logits = false;
    bool want_predicted_token = false;
    std::size_t requested_mtp_draft_tokens = 0;
    std::optional<skippy::TopLogprobCount> top_logprobs = std::nullopt;
    bool record_signal = false;
    std::optional<skippy::ActivationInputValidationRequest> activation_input = std::nullopt;
    std::optional<skippy::OutputFramePlanRequest> activation_output = std::nullopt;
    ChatSampler* sampler = nullptr;
};
// NOLINTEND(skippy-no-raw-pointer)

/// Outputs produced by `execute_single_step()`.
class SingleStepExecutionResult {
public:
    struct State {
        skippy::SingleStepPlan plan;
        std::optional<skippy::Token> predicted_token = std::nullopt;
        std::optional<skippy::TokenLogprobs> logprobs = std::nullopt;
        std::optional<skippy::TokenSignal> signal = std::nullopt;
        std::optional<skippy::ActivationFrameDescriptor> output_frame = std::nullopt;
        std::vector<std::byte> output_payload;
    };

    explicit SingleStepExecutionResult(State state) noexcept : state_(std::move(state)) {}

    SingleStepExecutionResult(const SingleStepExecutionResult&) = delete;
    SingleStepExecutionResult& operator=(const SingleStepExecutionResult&) = delete;
    SingleStepExecutionResult(SingleStepExecutionResult&&) noexcept = default;
    SingleStepExecutionResult& operator=(SingleStepExecutionResult&&) noexcept = default;
    ~SingleStepExecutionResult() noexcept = default;

    /// View into `state_.plan`.
    [[nodiscard]] const skippy::SingleStepPlan& plan() const& noexcept { return state_.plan; }
    [[nodiscard]] const skippy::SingleStepPlan& plan() const&& SKIPPY_DELETE(
        "a temporary SingleStepExecutionResult cannot hand out a reference to its plan");

    [[nodiscard]] std::optional<skippy::Token> predicted_token() const noexcept {
        return state_.predicted_token;
    }
    [[nodiscard]] const std::optional<skippy::TokenLogprobs>& logprobs() const& noexcept {
        return state_.logprobs;
    }
    [[nodiscard]] const std::optional<skippy::TokenLogprobs>& logprobs() const&& SKIPPY_DELETE(
        "a temporary SingleStepExecutionResult cannot hand out a reference to its logprobs");

    [[nodiscard]] std::optional<skippy::TokenSignal> signal() const noexcept {
        return state_.signal;
    }

    [[nodiscard]] const std::optional<skippy::ActivationFrameDescriptor>&
    output_frame() const& noexcept {
        return state_.output_frame;
    }
    [[nodiscard]] const std::optional<skippy::ActivationFrameDescriptor>&
    output_frame() const&& SKIPPY_DELETE(
        "a temporary SingleStepExecutionResult cannot hand out a reference to its output frame");

    [[nodiscard]] std::span<const std::byte> output_payload() const& noexcept {
        return state_.output_payload;
    }
    [[nodiscard]] std::span<const std::byte> output_payload() const&& SKIPPY_DELETE(
        "a temporary SingleStepExecutionResult cannot hand out its output payload");

private:
    State state_;
};

static_assert(!std::is_copy_constructible_v<SingleStepExecutionResult>);
static_assert(std::is_nothrow_move_constructible_v<SingleStepExecutionResult>);
static_assert(std::is_nothrow_move_assignable_v<SingleStepExecutionResult>);
static_assert(std::is_nothrow_destructible_v<SingleStepExecutionResult>);

// NOLINTBEGIN(skippy-no-raw-pointer): non-owning caller handles borrowed for a single call only
/// One lane in a legacy single-token-per-lane sampled decode batch.
struct NativeBatchLane {
    std::uint64_t session_handle_id = 0;
    std::uint64_t context_id = 0;
    std::uint64_t stage_model_id = 0;
    skippy::SequenceId sequence_id{0};
    skippy::Token token_id{0};
    std::optional<skippy::TopLogprobCount> top_logprobs = std::nullopt;
    bool record_signal = false;
    skippy::SessionState* session_state = nullptr;
    ChatSampler* sampler = nullptr;
};

/// Shared stage/context target for `execute_legacy_decode_batch()`.
struct LegacyBatchExecutionTarget {
    const llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    skippy::StageExecutionRole role{};
    std::uint64_t expected_context_id = 0;
    std::uint64_t expected_stage_model_id = 0;
    SampleThreadCap sample_threads{SampleThreadCap::auto_pool()};
};
// NOLINTEND(skippy-no-raw-pointer)

/// Output for one lane in a legacy decode batch.
struct LegacyBatchLaneResult {
    skippy::Token predicted_token{0};
    std::optional<skippy::TokenLogprobs> logprobs = std::nullopt;
    std::optional<skippy::TokenSignal> signal = std::nullopt;
};

// NOLINTBEGIN(skippy-no-raw-pointer): non-owning caller handles borrowed for a single call only
/// One variable-length request in a mixed prefill/decode iteration batch.
struct NativeIterationItem {
    std::uint64_t session_handle_id = 0;
    std::uint64_t context_id = 0;
    std::uint64_t stage_model_id = 0;
    skippy::SequenceId sequence_id{0};
    std::span<const skippy::Token> tokens;
    std::span<const std::int32_t> positions;
    bool sample_last = false;
    std::optional<skippy::CausalReadoutSpec> readout = std::nullopt;
    std::span<float> readout_scores;
    std::optional<skippy::TopLogprobCount> top_logprobs = std::nullopt;
    bool record_signal = false;
    std::optional<std::reference_wrapper<const skippy::ActivationFrameDescriptor>> input_desc =
        std::nullopt;
    std::span<const std::uint8_t> input_payload;
    std::optional<skippy::OutputFramePlanRequest> output_plan = std::nullopt;
    skippy::SessionState* session_state = nullptr;
    ChatSampler* sampler = nullptr;
};

/// Shared stage/context target for `execute_batch_iteration()`.
struct BatchExecutionTarget {
    const llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    skippy::StageExecutionRole role{};
    std::uint64_t context_id = 0;
    std::uint64_t stage_model_id = 0;
    bool kv_unified = true;
    SampleThreadCap sample_threads{SampleThreadCap::auto_pool()};
    std::optional<std::reference_wrapper<const skippy::ActivationBoundarySpec>> input_boundary =
        std::nullopt;
    std::optional<std::reference_wrapper<const skippy::ActivationBoundarySpec>> output_boundary =
        std::nullopt;
};
// NOLINTEND(skippy-no-raw-pointer)

/// Sampled output item produced by `execute_batch_iteration()`.
struct BatchSampledOutcome {
    std::size_t request_index = 0;
    skippy::Token predicted_token{0};
    bool is_eog = false;

    friend constexpr bool operator==(BatchSampledOutcome, BatchSampledOutcome) = default;
};

static_assert(std::is_trivially_copyable_v<BatchSampledOutcome>);

/// Move-only owner of `BatchIterationPlan` and sampled outputs from `execute_batch_iteration()`.
class BatchIterationResult {
public:
    struct State {
        skippy::BatchIterationPlan plan;
        std::vector<std::size_t> sampled_request_indices;
        std::vector<skippy::Token> predicted_tokens;
        std::vector<BatchSampledOutcome> sampled_outcomes;
        std::vector<std::optional<skippy::TokenLogprobs>> sampled_logprobs;
        std::vector<std::optional<skippy::TokenSignal>> signals;
        std::vector<std::vector<std::byte>> output_payloads;
    };

    explicit BatchIterationResult(State state) noexcept : state_(std::move(state)) {}

    BatchIterationResult(const BatchIterationResult&) = delete;
    BatchIterationResult& operator=(const BatchIterationResult&) = delete;
    BatchIterationResult(BatchIterationResult&&) noexcept = default;
    BatchIterationResult& operator=(BatchIterationResult&&) noexcept = default;
    ~BatchIterationResult() noexcept = default;

    /// View into `state_.plan`.
    [[nodiscard]] const skippy::BatchIterationPlan& plan() const& noexcept { return state_.plan; }
    [[nodiscard]] const skippy::BatchIterationPlan& plan() const&& SKIPPY_DELETE(
        "a temporary BatchIterationResult cannot hand out a reference to its plan");

    /// View into `state_.sampled_request_indices`.
    [[nodiscard]] std::span<const std::size_t> sampled_request_indices() const& noexcept {
        return state_.sampled_request_indices;
    }
    [[nodiscard]] std::span<const std::size_t> sampled_request_indices() const&& SKIPPY_DELETE(
        "a temporary BatchIterationResult cannot hand out sampled indices it borrows");

    /// View into `state_.predicted_tokens`.
    [[nodiscard]] std::span<const skippy::Token> predicted_tokens() const& noexcept {
        return state_.predicted_tokens;
    }
    [[nodiscard]] std::span<const skippy::Token> predicted_tokens() const&& SKIPPY_DELETE(
        "a temporary BatchIterationResult cannot hand out predicted tokens it borrows");

    /// View into `state_.sampled_outcomes`.
    [[nodiscard]] std::span<const BatchSampledOutcome> sampled_outcomes() const& noexcept {
        return state_.sampled_outcomes;
    }
    [[nodiscard]] std::span<const BatchSampledOutcome> sampled_outcomes() const&& SKIPPY_DELETE(
        "a temporary BatchIterationResult cannot hand out sampled outcomes it borrows");

    /// View into `state_.sampled_logprobs`.
    [[nodiscard]] std::span<const std::optional<skippy::TokenLogprobs>>
    sampled_logprobs() const& noexcept {
        return state_.sampled_logprobs;
    }
    [[nodiscard]] std::span<const std::optional<skippy::TokenLogprobs>>
    sampled_logprobs() const&& SKIPPY_DELETE(
        "a temporary BatchIterationResult cannot hand out sampled logprobs it borrows");

    /// View into `state_.signals`.
    [[nodiscard]] std::span<const std::optional<skippy::TokenSignal>> signals() const& noexcept {
        return state_.signals;
    }
    [[nodiscard]] std::span<const std::optional<skippy::TokenSignal>>
    signals() const&& SKIPPY_DELETE(
        "a temporary BatchIterationResult cannot hand out signals it borrows");

    /// View into per-request exported payloads when the stage emitted activation frames.
    [[nodiscard]] std::span<const std::vector<std::byte>> output_payloads() const& noexcept {
        return state_.output_payloads;
    }
    [[nodiscard]] std::span<const std::vector<std::byte>> output_payloads() const&& SKIPPY_DELETE(
        "a temporary BatchIterationResult cannot hand out output payloads it borrows");

private:
    State state_;
};

static_assert(!std::is_copy_constructible_v<BatchIterationResult>);
static_assert(std::is_nothrow_move_constructible_v<BatchIterationResult>);
static_assert(std::is_nothrow_move_assignable_v<BatchIterationResult>);
static_assert(std::is_nothrow_destructible_v<BatchIterationResult>);

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning ggml_tensor handle
/// Inputs for copying one request's slice from a live batched `ggml_tensor` export.
struct BatchedExportSliceTarget {
    const ggml_tensor* source_tensor = nullptr;
    skippy::ActivationPartDescriptor destination_part;
    std::size_t batch_total_tokens = 0;
    std::size_t request_token_offset = 0;
    std::size_t request_token_count = 0;
    std::span<std::byte> destination_payload;
};
// NOLINTEND(skippy-no-raw-pointer)

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context handles
[[nodiscard]] std::expected<NativeStageCapabilities, NativeExecutionFailure>
inspect_stage_capabilities(const llama_model* model, const llama_context* ctx) noexcept;

[[nodiscard]] std::expected<skippy::BatchStageEnvironment, NativeExecutionFailure>
build_batch_stage_environment(const llama_model* model, const llama_context* ctx,
                              const NativeStageEnvironmentSpec& spec) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<void, NativeExecutionFailure>
validate_stage_contract(const skippy::ExecutionDependencyCheckInputs& inputs) noexcept;

[[nodiscard]] std::expected<SingleStepExecutionResult, NativeExecutionFailure>
execute_single_step(const SingleStepExecutionContext& target,
                    const SingleStepExecutionRequest& request, skippy::SessionState& session_state,
                    NativeBatchScratch& scratch) noexcept;

[[nodiscard]] std::expected<std::vector<LegacyBatchLaneResult>, NativeExecutionFailure>
execute_legacy_decode_batch(const LegacyBatchExecutionTarget& target,
                            std::span<const NativeBatchLane> lanes,
                            NativeBatchScratch& scratch) noexcept;

[[nodiscard]] std::expected<BatchIterationResult, NativeExecutionFailure>
execute_batch_iteration(const BatchExecutionTarget& target,
                        std::span<const NativeIterationItem> items,
                        NativeBatchScratch& scratch) noexcept;

/// Metadata attached when serializing live context activation exports into a frame descriptor.
struct ActivationFrameReadoutSpec {
    std::int32_t producer_stage_index = -1;
    skippy::LayerRange layer_range{};
    std::uint32_t token_count = 0;
    std::uint32_t sequence_count = 1;
    skippy::ActivationIdentity frontier_identity = skippy::ActivationIdentity::zero();
};

/// Optional inputs forwarded into `llama_decode_stage`.
// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning ABI descriptors/arrays for one decode call
struct StageDecodeInputs {
    const llama_activation_frame_desc* input_frame = nullptr;
    const void* input_payload = nullptr;
    std::span<const llama_token> mtp_tokens;
    std::span<const float> mtp_embeddings;
    std::uint32_t mtp_n_embd = 0;
    llama_pos mtp_pos_start = 0;
    std::int32_t glm_dsa_phase_hint = -1;
};
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<llama_activation_frame_desc, NativeExecutionFailure>
to_native_activation_frame_desc(const skippy::ActivationFrameDescriptor& src) noexcept;

[[nodiscard]] std::expected<skippy::ActivationFrameDescriptor, NativeExecutionFailure>
from_native_activation_frame_desc(const llama_activation_frame_desc& src) noexcept;

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle
[[nodiscard]] std::expected<void, NativeExecutionFailure>
decode_stage_checked(llama_context* ctx, llama_batch batch, const StageDecodeInputs& inputs,
                     std::size_t token_count) noexcept;

[[nodiscard]] std::expected<void, NativeExecutionFailure>
read_context_activation_frame(llama_context* ctx, const ActivationFrameReadoutSpec& spec,
                              llama_activation_frame_desc& out_desc,
                              std::vector<std::byte>& out_payload) noexcept;

[[nodiscard]] std::expected<void, NativeExecutionFailure>
read_context_activation_frame_into(llama_context* ctx, const ActivationFrameReadoutSpec& spec,
                                   PreparedExport& out_export) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<skippy::ExportSlicePlan, NativeExecutionFailure>
copy_batched_export_tensor(const BatchedExportSliceTarget& target) noexcept;

} // namespace skippy::llama
