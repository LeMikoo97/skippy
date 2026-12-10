#pragma once

// Pure C++23 replay validation, M-RoPE position expansion, glue bounds checks,
// and lock-free turn-state tracking for verifiable inference receipts.
//
// Ownership:
//   ReceiptTensorKind, ReceiptAttentionWindowKind, ReceiptMemoryOp,
//   ReceiptReplayStepKind, ReceiptCaptureMode, ReceiptGlueEvalKind,
//   ReceiptGlueScalarType, ReceiptReplayError
//                                  values
//   ReceiptPosition, ReceiptLayerId, ReceiptCellId, ReceiptStepIndex
//                                  bounded values proven by make() / from_*()
//   ReceiptReplayBatchConfig, ReceiptReplayContextConfig,
//   ReceiptReplaySeqRmStep, ReceiptMemoryEvent, ReceiptGlueColumnBounds,
//   ReceiptGlueValueSpec           values
//   ReceiptReplayDecodeStep        owns its per-token step vectors
//   ReceiptReplayAnchor            borrows `values` span from caller
//   ReceiptTurnStateTracker        move-only owner of `reported_`; borrows
//                                  nothing. `reported_sequences()` returns a
//                                  view into owned storage, valid until the
//                                  next mutating call.
//
// Threading: `ReceiptTurnStateTracker` is *not thread-affine; serialise calls*:
// it may move to another thread, and its owner serialises every call on it.
// All validation functions are pure and safe to call concurrently.
//
// Nothing here depends on llama.cpp.

#include "skippy/poison.h"
#include "types.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace skippy {

/// Per-layer tensor kind reported by the recorder, a replay, or a glue evaluation.
enum class ReceiptTensorKind : std::uint8_t {
    Residual = 0,
    MixingInput = 1,
    MixingStored = 2,
    MixingOutput = 3,
    MatmulInput = 4,
    MatmulOutput = 5,
    ExpertIds = 6,
    Selection = 7,
    SelectionScores = 8,
    Logits = 9,
    MixingState = 10,
    MixingStateOut = 11,
};

/// Which positions an attention op's queries read.
enum class ReceiptAttentionWindowKind : std::uint8_t {
    Causal = 0,
    Sliding = 1,
    Chunked = 2,
};

/// KV-cache memory operations reported by the recorder.
enum class ReceiptMemoryOp : std::uint8_t {
    Clear = 0,
    SeqRm = 1,
    SeqCp = 2,
    SeqKeep = 3,
    SeqShift = 4,
    StateRead = 5,
    Compact = 6,
};

/// Kind of one replay step.
enum class ReceiptReplayStepKind : std::uint8_t {
    Decode = 0,
    SeqRm = 1,
};

/// Receipt capture mode for a context.
enum class ReceiptCaptureMode : std::uint8_t {
    Record = 0,
    Replay = 1,
    Glue = 2,
    Entry = 3,
    Region = 4,
};

/// Evaluation shape for glue/region validation.
enum class ReceiptGlueEvalKind : std::uint8_t {
    Columns = 0,
    Region = 1,
};

/// Scalar type tag carried by opened glue values.
enum class ReceiptGlueScalarType : std::uint8_t {
    F32 = 0,
    I32 = 1,
    Other = 2,
};

/// Why a replay value, schedule, anchor, or glue request was refused.
enum class ReceiptReplayError : std::uint8_t {
    NegativePosition,
    NegativeLayerId,
    CellOutOfRange,
    StepIndexOutOfRange,
    EmptyLayers,
    UnsortedOrDuplicateLayers,
    ContextSizeOverflow,
    MalformedStep,
    BatchTooLarge,
    SequenceOutOfRange,
    KvCellsExceedContext,
    InvalidAnchor,
    ColumnCountOutOfRange,
    PositionOutOfRange,
    NonConsecutiveRegionPositions,
    InvalidGlueValue,
    PositionCountOverflow,
};

/// Non-negative 32-bit token position, proven at construction by `make`.
class ReceiptPosition {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptPosition, ReceiptReplayError>
    make(std::int32_t pos) noexcept {
        if (pos < 0) return std::unexpected(ReceiptReplayError::NegativePosition);
        return ReceiptPosition{pos};
    }

    [[nodiscard]] static constexpr ReceiptPosition zero() noexcept { return ReceiptPosition{0}; }

    [[nodiscard]] constexpr std::int32_t value() const noexcept { return pos_; }

    /// M-RoPE position section for a text token: `[p, p, p, 0]`.
    [[nodiscard]] constexpr std::int32_t section(std::uint32_t section_index) const noexcept {
        return section_index < 3 ? pos_ : 0;
    }

    friend constexpr bool operator==(ReceiptPosition, ReceiptPosition) = default;
    friend constexpr auto operator<=>(ReceiptPosition, ReceiptPosition) = default;

private:
    explicit constexpr ReceiptPosition(std::int32_t pos) noexcept : pos_{pos} {}
    std::int32_t pos_;
};

static_assert(!std::is_default_constructible_v<ReceiptPosition>);
static_assert(!std::is_constructible_v<ReceiptPosition, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptPosition>);

/// Non-negative 32-bit transformer layer identifier, proven by `make`.
class ReceiptLayerId {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptLayerId, ReceiptReplayError>
    make(std::int32_t layer) noexcept {
        if (layer < 0) return std::unexpected(ReceiptReplayError::NegativeLayerId);
        return ReceiptLayerId{layer};
    }

    [[nodiscard]] static constexpr ReceiptLayerId zero() noexcept { return ReceiptLayerId{0}; }

    [[nodiscard]] constexpr std::int32_t value() const noexcept { return layer_; }

    friend constexpr bool operator==(ReceiptLayerId, ReceiptLayerId) = default;
    friend constexpr auto operator<=>(ReceiptLayerId, ReceiptLayerId) = default;

private:
    explicit constexpr ReceiptLayerId(std::int32_t layer) noexcept : layer_{layer} {}
    std::int32_t layer_;
};

static_assert(!std::is_default_constructible_v<ReceiptLayerId>);
static_assert(!std::is_constructible_v<ReceiptLayerId, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptLayerId>);

/// 32-bit KV-cache cell index.
class ReceiptCellId {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptCellId, ReceiptReplayError>
    make(std::int64_t cell) noexcept {
        if (cell < 0 || cell > std::int64_t{std::numeric_limits<std::uint32_t>::max()}) {
            return std::unexpected(ReceiptReplayError::CellOutOfRange);
        }
        return ReceiptCellId{static_cast<std::uint32_t>(cell)}; // bounded by: [0, UINT32_MAX]
    }

    [[nodiscard]] static constexpr ReceiptCellId from_u32(std::uint32_t cell) noexcept {
        return ReceiptCellId{cell};
    }

    [[nodiscard]] static constexpr ReceiptCellId zero() noexcept { return ReceiptCellId{0}; }

    [[nodiscard]] constexpr std::uint32_t value() const noexcept { return cell_; }

    friend constexpr bool operator==(ReceiptCellId, ReceiptCellId) = default;
    friend constexpr auto operator<=>(ReceiptCellId, ReceiptCellId) = default;

private:
    explicit constexpr ReceiptCellId(std::uint32_t cell) noexcept : cell_{cell} {}
    std::uint32_t cell_;
};

static_assert(!std::is_default_constructible_v<ReceiptCellId>);
static_assert(!std::is_constructible_v<ReceiptCellId, std::uint32_t>);
static_assert(!std::is_constructible_v<ReceiptCellId, std::int64_t>);
static_assert(std::is_trivially_copyable_v<ReceiptCellId>);

/// Index of a step within a replay step sequence.
class ReceiptStepIndex {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptStepIndex, ReceiptReplayError>
    make(std::int64_t index) noexcept {
        if (index < 0) return std::unexpected(ReceiptReplayError::StepIndexOutOfRange);
        const auto unsigned_idx = static_cast<std::uint64_t>(index); // bounded by: index >= 0
        if (unsigned_idx > std::numeric_limits<std::size_t>::max()) {
            return std::unexpected(ReceiptReplayError::StepIndexOutOfRange);
        }
        return ReceiptStepIndex{static_cast<std::size_t>(unsigned_idx)}; // bounded by: fits size_t
    }

    [[nodiscard]] static constexpr ReceiptStepIndex from_usize(std::size_t index) noexcept {
        return ReceiptStepIndex{index};
    }

    [[nodiscard]] static constexpr ReceiptStepIndex zero() noexcept { return ReceiptStepIndex{0}; }

    [[nodiscard]] constexpr std::size_t value() const noexcept { return index_; }

    friend constexpr bool operator==(ReceiptStepIndex, ReceiptStepIndex) = default;
    friend constexpr auto operator<=>(ReceiptStepIndex, ReceiptStepIndex) = default;

private:
    explicit constexpr ReceiptStepIndex(std::size_t index) noexcept : index_{index} {}
    std::size_t index_;
};

static_assert(!std::is_default_constructible_v<ReceiptStepIndex>);
static_assert(!std::is_constructible_v<ReceiptStepIndex, std::size_t>);
static_assert(!std::is_constructible_v<ReceiptStepIndex, std::int64_t>);
static_assert(std::is_trivially_copyable_v<ReceiptStepIndex>);

/// Batch and cache limits against which replay steps are validated.
struct ReceiptReplayBatchConfig {
    std::uint32_t n_seq_max = 0;
    std::uint32_t n_batch = 0;
    std::uint32_t n_cells = 0;
};

/// Context sizing parameters used when padding a replay KV cache.
struct ReceiptReplayContextConfig {
    std::uint32_t n_batch = 0;
    std::uint32_t n_ubatch = 0;
    std::uint32_t n_seq_max = 1;
    bool kv_unified = false;
};

/// One decoded ubatch replay step.
struct ReceiptReplayDecodeStep {
    std::vector<Token> tokens;
    std::vector<SequenceId> sequences;
    std::vector<ReceiptPosition> positions;
    std::vector<std::uint8_t> outputs;
    std::vector<ReceiptCellId> cells;
    std::uint32_t n_kv = 0;
    bool has_input = false;
    bool capture = false;
};

/// One sequence-range removal replay step.
struct ReceiptReplaySeqRmStep {
    std::int32_t p0 = 0;
    std::int32_t p1 = -1;
};

using ReceiptReplayStep = std::variant<ReceiptReplayDecodeStep, ReceiptReplaySeqRmStep>;

/// Returns the step kind discriminator of `step`.
[[nodiscard]] constexpr ReceiptReplayStepKind
receipt_replay_step_kind(const ReceiptReplayStep& step) noexcept {
    return std::holds_alternative<ReceiptReplayDecodeStep>(step) ? ReceiptReplayStepKind::Decode
                                                                 : ReceiptReplayStepKind::SeqRm;
}

/// Committed tensor anchor written into a token column during an anchored replay.
struct ReceiptReplayAnchor {
    ReceiptStepIndex step{ReceiptStepIndex::zero()};
    SequenceId seq{0};
    ReceiptPosition pos{ReceiptPosition::zero()};
    ReceiptLayerId layer{ReceiptLayerId::zero()};
    ReceiptTensorKind kind = ReceiptTensorKind::Residual;
    std::int32_t index = 0;
    std::span<const float> values;
};

/// Memory lifecycle event affecting sequence turn boundaries.
struct ReceiptMemoryEvent {
    ReceiptMemoryOp op = ReceiptMemoryOp::Clear;
    std::optional<SequenceId> seq;
    std::optional<SequenceId> seq_dst;
    std::int32_t p0 = 0;
    std::int32_t p1 = -1;
};

/// Column and position bounds for glue or region evaluation requests.
struct ReceiptGlueColumnBounds {
    std::int64_t max_cols = 256;
    std::int64_t max_pos = std::numeric_limits<std::int32_t>::max();
};

/// Pure metadata for one opened value passed to a glue or region evaluation.
struct ReceiptGlueValueSpec {
    ReceiptTensorKind kind = ReceiptTensorKind::MatmulOutput;
    std::int32_t index = 0;
    std::int64_t len = 0;
    ReceiptGlueScalarType scalar_type = ReceiptGlueScalarType::F32;
};

/// Lock-free, move-only tracker of sequences whose recurrent turn state has
/// been reported for their active turn.
class ReceiptTurnStateTracker {
public:
    ReceiptTurnStateTracker() noexcept = default;
    ReceiptTurnStateTracker(const ReceiptTurnStateTracker&) = delete;
    ReceiptTurnStateTracker& operator=(const ReceiptTurnStateTracker&) = delete;
    ReceiptTurnStateTracker(ReceiptTurnStateTracker&& other) noexcept;
    ReceiptTurnStateTracker& operator=(ReceiptTurnStateTracker&& other) noexcept;
    ~ReceiptTurnStateTracker() = default;

    /// View into `reported_`, sorted in ascending `SequenceId` order.
    [[nodiscard]] std::span<const SequenceId> reported_sequences() const& noexcept {
        return reported_;
    }
    [[nodiscard]] std::span<const SequenceId> reported_sequences() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the reported sequences it borrows; name the tracker first");

    /// Marks unseen sequences from `batch_sequences` as reported and returns the
    /// newly starting sequences in first-seen order.
    [[nodiscard]] std::vector<SequenceId> begin_batch(std::span<const SequenceId> batch_sequences);

    /// Updates tracked state in response to a KV-cache / state memory event.
    void apply_memory_event(const ReceiptMemoryEvent& event) noexcept;

    /// Arms `seq` so its next batch begins a new turn and re-reports state.
    void arm_sequence(SequenceId seq) noexcept;

    /// Clears all tracked reported sequences.
    void reset() noexcept;

private:
    std::vector<SequenceId> reported_;
};

static_assert(std::is_nothrow_default_constructible_v<ReceiptTurnStateTracker>);
static_assert(!std::is_copy_constructible_v<ReceiptTurnStateTracker>);
static_assert(!std::is_copy_assignable_v<ReceiptTurnStateTracker>);
static_assert(std::is_nothrow_move_constructible_v<ReceiptTurnStateTracker>);
static_assert(std::is_nothrow_move_assignable_v<ReceiptTurnStateTracker>);
static_assert(std::is_nothrow_destructible_v<ReceiptTurnStateTracker>);

/// Expands `positions` across `max(n_pos_per_embd, 1)` M-RoPE sections, section by section.
[[nodiscard]] std::expected<std::vector<ReceiptPosition>, ReceiptReplayError>
expand_receipt_batch_positions(std::span<const ReceiptPosition> positions,
                               std::uint32_t n_pos_per_embd);

/// Validates that `layers` is non-empty, strictly ascending, and unique.
[[nodiscard]] std::expected<void, ReceiptReplayError>
validate_replay_layers(std::span<const ReceiptLayerId> layers) noexcept;

/// Returns the maximum `n_kv` across decode steps in `steps` (0 if none).
[[nodiscard]] std::uint32_t
required_replay_cells(std::span<const ReceiptReplayStep> steps) noexcept;

/// Pads `max(wanted_cells, n_batch, n_ubatch)` to a multiple of 256 and scales by streams
/// when `!config.kv_unified`, checking against `UINT32_MAX`.
[[nodiscard]] std::expected<std::uint32_t, ReceiptReplayError>
pad_replay_context_cells(std::uint32_t wanted_cells,
                         const ReceiptReplayContextConfig& config) noexcept;

/// Validates `target_seq` and every step against `config`.
[[nodiscard]] std::expected<void, ReceiptReplayError>
validate_replay_steps(SequenceId target_seq, std::span<const ReceiptReplayStep> steps,
                      const ReceiptReplayBatchConfig& config) noexcept;

/// Validates that every anchor has `Residual` or `MixingOutput` kind, non-empty values,
/// points to a `Decode` step, and names a layer present in `sorted_layers`.
[[nodiscard]] std::expected<void, ReceiptReplayError>
validate_replay_anchors(std::span<const ReceiptLayerId> sorted_layers,
                        std::span<const ReceiptReplayStep> steps,
                        std::span<const ReceiptReplayAnchor> anchors) noexcept;

/// Returns the first selection id outside `[0, limit)`, or `std::nullopt` if all fit.
[[nodiscard]] std::optional<std::int32_t>
validate_selection_ids_in_bounds(std::span<const std::int32_t> ids, std::int64_t limit) noexcept;

/// Validates glue/region column count (`1..max_cols`), position bounds (`0 <= pos < max_pos`),
/// and strictly consecutive positions when `kind == ReceiptGlueEvalKind::Region`.
[[nodiscard]] std::expected<void, ReceiptReplayError>
validate_glue_positions(std::span<const std::int32_t> positions, ReceiptGlueEvalKind kind,
                        ReceiptGlueColumnBounds bounds) noexcept;

/// Validates glue/region opened value kinds, non-negative indices/lengths, and scalar types.
[[nodiscard]] std::expected<void, ReceiptReplayError>
validate_glue_values(std::span<const ReceiptGlueValueSpec> values,
                     ReceiptGlueEvalKind kind) noexcept;

} // namespace skippy
