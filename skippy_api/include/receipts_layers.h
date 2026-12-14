#pragma once

// Pure C++23 receipt graph layer classifier, 103-op token-axis table,
// recurrent state `left_slice` planner, and pure attention window/op
// descriptor validation.
//
// Ownership:
//   ReceiptGraphOp             a value: closed 103-op mirror of ggml_op
//   ReceiptClassifyErrorCode   a value
//   ReceiptClassifyFailure     owns error message string
//   ReceiptGraphNodeId         a value: non-sentinel node index proven by make()
//   ReceiptLayerNumber         a value: non-negative layer ordinal proven by make()
//   ReceiptTensorValue         a value: node id paired with readable token axis
//   ReceiptStateSlice          a value: validated state slice layout and sequence axis
//   ReceiptGraphNode           owns node name string and layout/input descriptors
//   ReceiptLayerBounds         a value: layer ordinal and optional entry/exit node ids
//   ReceiptGraphFacts          owns layer bounds and node-id sets
//   ReceiptLayerPlan           owns classified matmuls, stores, states, selections,
//                              mixing inputs/outputs, and unchecked weight ids
//   ReceiptAttentionWindow     a value: window kind and window size
//   ReceiptAttentionOpDesc     a value: descriptor validated by validate_attention_op_desc
//
// Threading: all classifier and attention functions are stateless and operate
// solely on caller-provided inputs; returned plans own their vectors with no
// shared mutable state.
//
// Nothing here depends on llama.cpp.

#include "receipts_values.h"

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace skippy {

/// Closed mirror of `ggml_op` (103 ops in `.deps/llama.cpp/ggml/include/ggml.h`).
/// Any op outside the receipt table is refused by default.
enum class ReceiptGraphOp : std::uint16_t {
    None = 0,
    Dup = 1,
    Add = 2,
    AddId = 3,
    Acc = 4,
    Sub = 5,
    Mul = 6,
    Div = 7,
    Sqr = 8,
    Sqrt = 9,
    Log = 10,
    Sin = 11,
    Cos = 12,
    Sum = 13,
    SumRows = 14,
    Cumsum = 15,
    Mean = 16,
    Argmax = 17,
    CountEqual = 18,
    Repeat = 19,
    RepeatBack = 20,
    Concat = 21,
    SiluBack = 22,
    Norm = 23,
    RmsNorm = 24,
    RmsNormBack = 25,
    GroupNorm = 26,
    L2Norm = 27,
    MulMat = 28,
    MulMatId = 29,
    OutProd = 30,
    Scale = 31,
    Set = 32,
    Cpy = 33,
    Cont = 34,
    Reshape = 35,
    View = 36,
    Permute = 37,
    Transpose = 38,
    GetRows = 39,
    GetRowsBack = 40,
    SetRows = 41,
    Diag = 42,
    SoftMax = 43,
    SoftMaxBack = 44,
    Rope = 45,
    RopeBack = 46,
    Clamp = 47,
    ConvTranspose1d = 48,
    Im2col = 49,
    Im2colBack = 50,
    Im2col3d = 51,
    Col2im1d = 52,
    Conv2d = 53,
    Conv3d = 54,
    Conv2dDw = 55,
    ConvTranspose2d = 56,
    Pool1d = 57,
    Pool2d = 58,
    Pool2dBack = 59,
    Upscale = 60,
    Pad = 61,
    PadReflect1d = 62,
    Roll = 63,
    Arange = 64,
    TimestepEmbedding = 65,
    Argsort = 66,
    TopK = 67,
    LeakyRelu = 68,
    Tri = 69,
    Fill = 70,
    FlashAttnExt = 71,
    FlashAttnBack = 72,
    SsmConv = 73,
    SsmConvUpdate = 74,
    SsmScan = 75,
    WinPart = 76,
    WinUnpart = 77,
    GetRelPos = 78,
    AddRelPos = 79,
    RwkvWkv6 = 80,
    GatedLinearAttn = 81,
    RwkvWkv7 = 82,
    SolveTri = 83,
    GatedDeltaNet = 84,
    GatedDeltaNetAt = 85,
    LightningIndexer = 86,
    Dsv4HcComb = 87,
    Dsv4HcPre = 88,
    Dsv4HcPost = 89,
    TopKMask = 90,
    Unary = 91,
    MapCustom1 = 92,
    MapCustom2 = 93,
    MapCustom3 = 94,
    Custom = 95,
    CrossEntropyLoss = 96,
    CrossEntropyLossBack = 97,
    OptStepAdamw = 98,
    OptStepSgd = 99,
    Glu = 100,
    Sleep = 101,
    SigmoidBack = 102,
};

inline constexpr std::size_t kExpectedGgmlOpCount = 103;
static_assert(std::to_underlying(ReceiptGraphOp::SigmoidBack) + 1U == kExpectedGgmlOpCount);

/// Maximum fraction of a layer's weight bytes that token-mixing regions may read unchecked.
inline constexpr double kMaxUncheckedWeightFraction = 0.01;

/// Why graph classification or attention validation refused a layer or op.
enum class ReceiptClassifyErrorCode : std::uint8_t {
    InvalidNodeId,
    InvalidNodeReference,
    InvalidGraphFacts,
    UnknownGraphOp,
    NegativeLayerNumber,
    NonContiguousLayers,
    NoLayers,
    MissingBlockBoundary,
    InvalidLayerOrder,
    InvalidEntryShape,
    UncommittedExit,
    UncommittedInput,
    BatchedWeightMatmul,
    ContractsOverTokens,
    UncommittedExperts,
    LostTokenAxis,
    UncommittedStateOrder,
    InvalidCacheWriteSource,
    TransposedVCache,
    InvalidCellIndices,
    UncommittedStateSource,
    PerTokenStateCopy,
    UncommittedMixingInput,
    OpaqueGlueInput,
    UnsupportedOp,
    MixingOutputIsView,
    MixingReachesLayerExit,
    TooManyUncheckedWeights,
    StateWrittenNotRead,
    LostStateSequenceAxis,
    AttentionStoreMismatch,
    AttentionOutputUnfollowed,
    AttentionAlibiUnsupported,
    AttentionMaskUnsupported,
    AttentionShapeUnsupported,
    AttentionSinksUnreadable,
};

struct ReceiptClassifyFailure {
    ReceiptClassifyErrorCode code = ReceiptClassifyErrorCode::UnsupportedOp;
    std::string message;
};

/// Canonical ggml name for a `ReceiptGraphOp` (matches `ggml_op_name`).
[[nodiscard]] constexpr std::string_view receipt_graph_op_name(ReceiptGraphOp op) noexcept {
    constexpr std::array<std::string_view, kExpectedGgmlOpCount> kOpNames = {
        "NONE",
        "DUP",
        "ADD",
        "ADD_ID",
        "ACC",
        "SUB",
        "MUL",
        "DIV",
        "SQR",
        "SQRT",
        "LOG",
        "SIN",
        "COS",
        "SUM",
        "SUM_ROWS",
        "CUMSUM",
        "MEAN",
        "ARGMAX",
        "COUNT_EQUAL",
        "REPEAT",
        "REPEAT_BACK",
        "CONCAT",
        "SILU_BACK",
        "NORM",
        "RMS_NORM",
        "RMS_NORM_BACK",
        "GROUP_NORM",
        "L2_NORM",
        "MUL_MAT",
        "MUL_MAT_ID",
        "OUT_PROD",
        "SCALE",
        "SET",
        "CPY",
        "CONT",
        "RESHAPE",
        "VIEW",
        "PERMUTE",
        "TRANSPOSE",
        "GET_ROWS",
        "GET_ROWS_BACK",
        "SET_ROWS",
        "DIAG",
        "SOFT_MAX",
        "SOFT_MAX_BACK",
        "ROPE",
        "ROPE_BACK",
        "CLAMP",
        "CONV_TRANSPOSE_1D",
        "IM2COL",
        "IM2COL_BACK",
        "IM2COL_3D",
        "COL2IM_1D",
        "CONV_2D",
        "CONV_3D",
        "CONV_2D_DW",
        "CONV_TRANSPOSE_2D",
        "POOL_1D",
        "POOL_2D",
        "POOL_2D_BACK",
        "UPSCALE",
        "PAD",
        "PAD_REFLECT_1D",
        "ROLL",
        "ARANGE",
        "TIMESTEP_EMBEDDING",
        "ARGSORT",
        "TOP_K",
        "LEAKY_RELU",
        "TRI",
        "FILL",
        "FLASH_ATTN_EXT",
        "FLASH_ATTN_BACK",
        "SSM_CONV",
        "SSM_CONV_UPDATE",
        "SSM_SCAN",
        "WIN_PART",
        "WIN_UNPART",
        "GET_REL_POS",
        "ADD_REL_POS",
        "RWKV_WKV6",
        "GATED_LINEAR_ATTN",
        "RWKV_WKV7",
        "SOLVE_TRI",
        "GATED_DELTA_NET",
        "GATED_DELTA_NET_AT",
        "LIGHTNING_INDEXER",
        "DSV4_HC_COMB",
        "DSV4_HC_PRE",
        "DSV4_HC_POST",
        "TOP_K_MASK",
        "UNARY",
        "MAP_CUSTOM1",
        "MAP_CUSTOM2",
        "MAP_CUSTOM3",
        "CUSTOM",
        "CROSS_ENTROPY_LOSS",
        "CROSS_ENTROPY_LOSS_BACK",
        "OPT_STEP_ADAMW",
        "OPT_STEP_SGD",
        "GLU",
        "SLEEP",
        "SIGMOID_BACK",
    };
    const std::size_t idx = std::to_underlying(op);
    if (idx >= kOpNames.size()) return "UNKNOWN";
    return kOpNames[idx];
}

/// Converts a raw `ggml_op` integer into `ReceiptGraphOp`, rejecting out-of-range values.
[[nodiscard]] constexpr std::expected<ReceiptGraphOp, ReceiptClassifyErrorCode>
receipt_graph_op_from_u16(std::uint16_t raw) noexcept {
    if (static_cast<std::size_t>(raw) >= kExpectedGgmlOpCount) {
        return std::unexpected(ReceiptClassifyErrorCode::UnknownGraphOp);
    }
    return static_cast<ReceiptGraphOp>(raw);
}

/// Ops whose output column depends on other tokens' columns or persistent state by definition.
[[nodiscard]] constexpr bool receipt_op_mixes_tokens(ReceiptGraphOp op) noexcept {
    switch (op) {
    case ReceiptGraphOp::FlashAttnExt:
    case ReceiptGraphOp::SsmConv:
    case ReceiptGraphOp::SsmConvUpdate:
    case ReceiptGraphOp::SsmScan:
    case ReceiptGraphOp::RwkvWkv6:
    case ReceiptGraphOp::RwkvWkv7:
    case ReceiptGraphOp::GatedLinearAttn:
    case ReceiptGraphOp::GatedDeltaNet:
    case ReceiptGraphOp::GatedDeltaNetAt:
    case ReceiptGraphOp::LightningIndexer: return true;
    default: return false;
    }
}

/// Non-sentinel index into a `std::span<const ReceiptGraphNode>` graph array.
class ReceiptGraphNodeId {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptGraphNodeId, ReceiptClassifyErrorCode>
    make(std::size_t index) noexcept {
        if (index == std::numeric_limits<std::size_t>::max()) {
            return std::unexpected(ReceiptClassifyErrorCode::InvalidNodeId);
        }
        return ReceiptGraphNodeId{index};
    }

    [[nodiscard]] static constexpr ReceiptGraphNodeId zero() noexcept {
        return ReceiptGraphNodeId{0};
    }

    [[nodiscard]] constexpr std::size_t index() const noexcept { return index_; }

    friend constexpr bool operator==(ReceiptGraphNodeId, ReceiptGraphNodeId) = default;
    friend constexpr auto operator<=>(ReceiptGraphNodeId, ReceiptGraphNodeId) = default;

private:
    explicit constexpr ReceiptGraphNodeId(std::size_t index) noexcept : index_(index) {}
    std::size_t index_;
};

static_assert(!std::is_default_constructible_v<ReceiptGraphNodeId>);
static_assert(!std::is_constructible_v<ReceiptGraphNodeId, std::size_t>);
static_assert(std::is_trivially_copyable_v<ReceiptGraphNodeId>);

struct ReceiptGraphNodeIdHash {
    [[nodiscard]] std::size_t operator()(ReceiptGraphNodeId id) const noexcept {
        return std::hash<std::size_t>{}(id.index());
    }
};

using ReceiptNodeIdSet = std::unordered_set<ReceiptGraphNodeId, ReceiptGraphNodeIdHash>;

/// Non-negative layer ordinal proven by `make()`.
class ReceiptLayerNumber {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptLayerNumber, ReceiptClassifyErrorCode>
    make(std::int32_t layer) noexcept {
        if (layer < 0) {
            return std::unexpected(ReceiptClassifyErrorCode::NegativeLayerNumber);
        }
        return ReceiptLayerNumber{layer};
    }

    [[nodiscard]] static constexpr ReceiptLayerNumber zero() noexcept {
        return ReceiptLayerNumber{0};
    }

    [[nodiscard]] constexpr std::int32_t raw() const noexcept { return layer_; }

    friend constexpr bool operator==(ReceiptLayerNumber, ReceiptLayerNumber) = default;
    friend constexpr auto operator<=>(ReceiptLayerNumber, ReceiptLayerNumber) = default;

private:
    explicit constexpr ReceiptLayerNumber(std::int32_t layer) noexcept : layer_(layer) {}
    std::int32_t layer_;
};

static_assert(!std::is_default_constructible_v<ReceiptLayerNumber>);
static_assert(!std::is_constructible_v<ReceiptLayerNumber, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptLayerNumber>);

/// Pure node descriptor mirroring one tensor/op in a compute graph.
struct ReceiptGraphNode {
    ReceiptGraphOp op = ReceiptGraphOp::None;
    ReceiptTensorLayout layout;
    std::optional<ReceiptGraphNodeId> view_src;
    std::array<std::optional<ReceiptGraphNodeId>, 5> src{};
    std::int32_t op_param0 = 0;
    bool is_weight = false;
    bool in_graph = true;
    std::string name;
};

/// Entry/exit boundaries for one transformer or recurrent layer.
struct ReceiptLayerBounds {
    ReceiptLayerNumber layer = ReceiptLayerNumber::zero();
    std::optional<ReceiptGraphNodeId> entry;
    std::optional<ReceiptGraphNodeId> exit;
};

/// External facts about a graph's layers, persistent storage, and inputs.
struct ReceiptGraphFacts {
    std::vector<ReceiptLayerBounds> layers;
    ReceiptNodeIdSet state_storage;
    ReceiptNodeIdSet recurrent_storage;
    ReceiptNodeIdSet client_inputs;
    ReceiptNodeIdSet constant_inputs;
    ReceiptNodeIdSet output_indices;
    ReceiptNodeIdSet cell_indices;
    ReceiptNodeIdSet state_selectors;
    std::int64_t n_tokens = 0;
    std::int64_t n_seqs = 1;
};

/// A per-token (or per-sequence) value with a verified readable axis.
struct ReceiptTensorValue {
    ReceiptGraphNodeId node;
    ReceiptTokenAxis axis;

    friend constexpr bool operator==(const ReceiptTensorValue&,
                                     const ReceiptTensorValue&) = default;
};

/// One weight matmul classified as glue/checkable against GGUF weights.
struct ReceiptMatmulPlan {
    ReceiptGraphNodeId node;
    ReceiptGraphNodeId weight;
    ReceiptTensorValue input;
    ReceiptTensorValue output;
    std::optional<ReceiptTensorValue> ids;
    bool router = false;
};

/// One KV cache write committed as stored rows.
struct ReceiptStorePlan {
    ReceiptGraphNodeId node;
    ReceiptGraphNodeId rows;
    ReceiptTensorValue source;
};

/// Slice of recurrent storage holding the most recent state of each sequence.
struct ReceiptStateSlice {
    ReceiptTensorLayout layout;
    ReceiptTokenAxis axis;

    friend constexpr bool operator==(const ReceiptStateSlice&, const ReceiptStateSlice&) = default;
};

/// Recurrent state read and optionally written back by a token-mixing region.
struct ReceiptStatePlan {
    ReceiptGraphNodeId storage;
    ReceiptTensorValue read;
    std::optional<ReceiptGraphNodeId> write;
    std::optional<ReceiptStateSlice> left;
};

/// Discrete glue selection (`ARGSORT` / `TOP_K`) used by MoE routing.
struct ReceiptSelectionPlan {
    ReceiptGraphNodeId node;
    ReceiptTensorValue scores;
    ReceiptTensorValue output;
};

/// Classified receipt plan for one layer.
struct ReceiptLayerPlan {
    ReceiptLayerNumber layer = ReceiptLayerNumber::zero();
    ReceiptTensorValue entry;
    ReceiptTensorValue exit;
    std::vector<ReceiptMatmulPlan> matmuls;
    std::vector<ReceiptTensorValue> mixing_inputs;
    std::vector<ReceiptStorePlan> stores;
    std::vector<ReceiptTensorValue> mixing_outputs;
    std::vector<ReceiptSelectionPlan> selections;
    std::vector<ReceiptStatePlan> states;
    std::vector<ReceiptGraphNodeId> unchecked_weights;
};

/// Number of columns held by `value` in `nodes`, or `std::nullopt` if `value.node` is out of range.
[[nodiscard]] std::optional<std::int64_t>
receipt_value_columns(std::span<const ReceiptGraphNode> nodes, ReceiptTensorValue value) noexcept;

/// Classifies every computed layer in `facts.layers` into matmuls, mixing regions,
/// recurrent states, selections, and glue.
[[nodiscard]] std::expected<std::vector<ReceiptLayerPlan>, ReceiptClassifyFailure>
classify_receipt_graph(std::span<const ReceiptGraphNode> nodes, const ReceiptGraphFacts& facts);

/// Which positions an attention op's queries attend to.
enum class ReceiptAttentionWindowKind : std::uint8_t {
    Causal = 0,
    Sliding = 1,
    Chunked = 2,
    Unsupported = 255,
};

/// Sliding-window configuration mode from model hyperparameters.
enum class ReceiptSwaType : std::uint8_t {
    None = 0,
    Standard = 1,
    Chunked = 2,
    Unsupported = 3,
};

/// Inputs describing a layer's attention window mask.
struct ReceiptAttentionWindowSpec {
    bool causal = false;
    bool is_swa = false;
    std::int32_t swa_window = 0;
    ReceiptSwaType swa_type = ReceiptSwaType::None;
};

/// Classified attention window kind and size.
struct ReceiptAttentionWindow {
    ReceiptAttentionWindowKind kind = ReceiptAttentionWindowKind::Causal;
    std::int32_t size = 0;

    friend constexpr bool operator==(const ReceiptAttentionWindow&,
                                     const ReceiptAttentionWindow&) = default;
};

/// Pure descriptor of one `FLASH_ATTN_EXT` op for loose attention verification.
struct ReceiptAttentionOpDesc {
    ReceiptLayerNumber layer = ReceiptLayerNumber::zero();
    std::optional<std::size_t> q_input;
    std::optional<std::size_t> k_store;
    std::optional<std::size_t> v_store;
    std::optional<std::size_t> output;
    std::int32_t n_head = 0;
    std::int32_t n_head_kv = 0;
    std::int32_t q_head_dim = 0;
    std::int32_t k_head_dim = 0;
    std::int32_t v_head_dim = 0;
    std::int32_t q_ne3 = 1;
    float scale = 0.0F;
    float max_bias = 0.0F;
    float softcap = 0.0F;
    ReceiptAttentionWindow window{};
    bool has_sinks = false;
    ReceiptScalarType sinks_type = ReceiptScalarType::Other;
    std::int64_t sinks_elements = 0;
    std::optional<std::size_t> output_gate;
    std::int32_t output_rotation_n = 0;
    bool k_quantized = false;
};

/// Maps causal/SWA hyperparameters into a closed `ReceiptAttentionWindow`.
[[nodiscard]] constexpr ReceiptAttentionWindow
classify_attention_window(ReceiptAttentionWindowSpec spec) noexcept {
    if (!spec.causal) {
        return ReceiptAttentionWindow{.kind = ReceiptAttentionWindowKind::Unsupported, .size = 0};
    }
    if (!spec.is_swa) {
        return ReceiptAttentionWindow{.kind = ReceiptAttentionWindowKind::Causal, .size = 0};
    }
    if (spec.swa_window <= 0) {
        return ReceiptAttentionWindow{
            .kind = ReceiptAttentionWindowKind::Unsupported,
            .size = spec.swa_window,
        };
    }
    switch (spec.swa_type) {
    case ReceiptSwaType::Standard:
        return ReceiptAttentionWindow{
            .kind = ReceiptAttentionWindowKind::Sliding,
            .size = spec.swa_window,
        };
    case ReceiptSwaType::Chunked:
        return ReceiptAttentionWindow{
            .kind = ReceiptAttentionWindowKind::Chunked,
            .size = spec.swa_window,
        };
    case ReceiptSwaType::None:
    case ReceiptSwaType::Unsupported:
        return ReceiptAttentionWindow{
            .kind = ReceiptAttentionWindowKind::Unsupported,
            .size = spec.swa_window,
        };
    }
    return ReceiptAttentionWindow{
        .kind = ReceiptAttentionWindowKind::Unsupported,
        .size = spec.swa_window,
    };
}

/// Validates an attention op descriptor against all receipt loose-attention constraints.
[[nodiscard]] std::expected<void, ReceiptClassifyFailure>
validate_attention_op_desc(const ReceiptAttentionOpDesc& desc);

} // namespace skippy
