#pragma once

// Pure C++23 model load, hardware, host-expert, capacity, and stage frontier
// validation configuration: the llama-free half of `src/skippy/model_load_config.cpp`
// and `model_loading.cpp`.
//
// Ownership:
//   TristateOverride, ModelLoadMode, MtpSourceMode, ModelSplitMode,
//   FileLoadMethod, LoadConfigError, ContextCapabilityInputs,
//   ContextCapabilities, HostExpertRange, LaneCount, ContextTokensPerLane,
//   RecurrentRollbackDepth, RuntimeLoadDefaults
//                                  trivially copyable values
//   SelectedBackendDevice          value owning its `name_` string; `name()`
//                                  returns a view into `name_` (valid until move/destroy)
//   StageFrontierValidationInputs  borrows caller spans and string_views
//
// Threading: all functions are pure over their inputs and safe to call concurrently.
//
// Nothing here depends on llama.cpp or nlohmann::json.

#include "skippy/narrow.h"
#include "skippy/poison.h"
#include "stage_plan.h"

#include <compare>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace skippy {

inline constexpr std::int32_t kMaxHostExpertBlockSpan = 4096;
inline constexpr std::uint32_t kDefaultContextTokensPerLane = 512;
inline constexpr std::uint32_t kDefaultRecurrentRollbackDepth = 2;
inline constexpr std::uint32_t kMaxRecurrentRollbackDepth = 64;
inline constexpr std::int32_t kDefaultKvCacheType = 1; // GGML_TYPE_F16

enum class TristateOverride : std::uint8_t {
    Auto,
    ForceFalse,
    ForceTrue,
};

enum class ModelLoadMode : std::uint8_t {
    RuntimeSlice = 0,
    LayerPackage = 1,
    ArtifactSlice = 2,
};

enum class MtpSourceMode : std::uint8_t {
    Disabled = 0,
    Integrated = 1,
    External = 2,
};

enum class ModelSplitMode : std::uint8_t {
    Auto,
    None,
    Layer,
    Row,
    Tensor,
};

enum class FileLoadMethod : std::uint8_t {
    Default,
    Mmap,
    NoMmap,
    Mlock,
    DirectIo,
};

enum class LoadConfigError : std::uint8_t {
    InvalidTristate,
    InvalidLoadMode,
    InvalidMtpSource,
    InvalidSplitMode,
    InvalidHostExpertRange,
    HostExpertSpanTooLarge,
    ZeroLaneCount,
    ZeroContextTokens,
    ContextCapacityOverflow,
    RollbackDepthOutOfRange,
    MissingResidentTensors,
    MissingExecutionContract,
    EmptyResidentName,
    DuplicateResidentName,
    MissingFrontierPair,
    EmptyFrontierEntry,
    DuplicateFrontierIdentity,
    DuplicateFrontierBinding,
    EmptyDeviceName,
};

[[nodiscard]] constexpr std::expected<TristateOverride, LoadConfigError>
parse_tristate_override(std::int32_t raw) noexcept {
    switch (raw) {
    case -1: return TristateOverride::Auto;
    case 0: return TristateOverride::ForceFalse;
    case 1: return TristateOverride::ForceTrue;
    default: return std::unexpected(LoadConfigError::InvalidTristate);
    }
}

[[nodiscard]] constexpr std::expected<ModelLoadMode, LoadConfigError>
parse_model_load_mode(std::int32_t raw) noexcept {
    switch (raw) {
    case 0: return ModelLoadMode::RuntimeSlice;
    case 1: return ModelLoadMode::LayerPackage;
    case 2: return ModelLoadMode::ArtifactSlice;
    default: return std::unexpected(LoadConfigError::InvalidLoadMode);
    }
}

[[nodiscard]] constexpr std::expected<MtpSourceMode, LoadConfigError>
parse_mtp_source_mode(std::int32_t raw) noexcept {
    switch (raw) {
    case 0: return MtpSourceMode::Disabled;
    case 1: return MtpSourceMode::Integrated;
    case 2: return MtpSourceMode::External;
    default: return std::unexpected(LoadConfigError::InvalidMtpSource);
    }
}

[[nodiscard]] constexpr std::expected<ModelSplitMode, LoadConfigError>
parse_model_split_mode(std::int32_t raw) noexcept {
    switch (raw) {
    case -1: return ModelSplitMode::Auto;
    case 0: return ModelSplitMode::None;
    case 1: return ModelSplitMode::Layer;
    case 2: return ModelSplitMode::Row;
    case 3: return ModelSplitMode::Tensor;
    default: return std::unexpected(LoadConfigError::InvalidSplitMode);
    }
}

/// Non-empty, bounded half-open block range `[start, end)` for host-expert CPU placement.
class HostExpertRange {
public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): start precedes end for half-open [start, end) range per prescribed API
    [[nodiscard]] static constexpr std::expected<HostExpertRange, LoadConfigError>
    make(std::int32_t start, std::int32_t end) noexcept {
        if (start < 0 || end <= start) {
            return std::unexpected(LoadConfigError::InvalidHostExpertRange);
        }
        if (end - start > kMaxHostExpertBlockSpan) {
            return std::unexpected(LoadConfigError::HostExpertSpanTooLarge);
        }
        return HostExpertRange{start, end};
    }

    [[nodiscard]] constexpr std::int32_t start() const noexcept { return start_; }
    [[nodiscard]] constexpr std::int32_t end() const noexcept { return end_; }
    [[nodiscard]] constexpr std::int32_t span() const noexcept { return end_ - start_; }
    [[nodiscard]] constexpr LayerRange as_layer_range() const noexcept {
        return LayerRange{.start = start_, .end = end_};
    }

    friend constexpr bool operator==(HostExpertRange, HostExpertRange) = default;

private:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): validated [start, end) pair from make()
    explicit constexpr HostExpertRange(std::int32_t start, std::int32_t end) noexcept
        : start_{start}, end_{end} {}
    std::int32_t start_;
    std::int32_t end_;
};

static_assert(!std::is_default_constructible_v<HostExpertRange>);
static_assert(!std::is_constructible_v<HostExpertRange, std::int32_t, std::int32_t>);
static_assert(std::is_trivially_copyable_v<HostExpertRange>);

/// Positive lane count (`>= 1`).
class LaneCount {
public:
    [[nodiscard]] static constexpr std::expected<LaneCount, LoadConfigError>
    make(std::int32_t lanes) noexcept {
        if (lanes <= 0) return std::unexpected(LoadConfigError::ZeroLaneCount);
        return LaneCount{static_cast<std::uint32_t>(lanes)}; // bounded by: lanes > 0
    }

    [[nodiscard]] static constexpr std::expected<LaneCount, LoadConfigError>
    make(std::uint32_t lanes) noexcept {
        if (lanes == 0U) return std::unexpected(LoadConfigError::ZeroLaneCount);
        return LaneCount{lanes};
    }

    [[nodiscard]] constexpr std::uint32_t get() const noexcept { return count_; }

    friend constexpr bool operator==(LaneCount, LaneCount) = default;
    friend constexpr auto operator<=>(LaneCount, LaneCount) = default;

private:
    explicit constexpr LaneCount(std::uint32_t count) noexcept : count_{count} {}
    std::uint32_t count_;
};

static_assert(!std::is_default_constructible_v<LaneCount>);
static_assert(!std::is_constructible_v<LaneCount, std::int32_t>);
static_assert(!std::is_constructible_v<LaneCount, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<LaneCount>);

/// Positive per-lane context token budget (`>= 1`, default `512`).
class ContextTokensPerLane {
public:
    [[nodiscard]] static constexpr std::expected<ContextTokensPerLane, LoadConfigError>
    make(std::int32_t tokens) noexcept {
        if (tokens <= 0) return std::unexpected(LoadConfigError::ZeroContextTokens);
        return ContextTokensPerLane{static_cast<std::uint32_t>(tokens)}; // bounded by: tokens > 0
    }

    [[nodiscard]] static constexpr std::expected<ContextTokensPerLane, LoadConfigError>
    make(std::uint32_t tokens) noexcept {
        if (tokens == 0U) return std::unexpected(LoadConfigError::ZeroContextTokens);
        return ContextTokensPerLane{tokens};
    }

    [[nodiscard]] static constexpr ContextTokensPerLane default_value() noexcept {
        return ContextTokensPerLane{kDefaultContextTokensPerLane};
    }

    [[nodiscard]] constexpr std::uint32_t get() const noexcept { return tokens_; }

    friend constexpr bool operator==(ContextTokensPerLane, ContextTokensPerLane) = default;
    friend constexpr auto operator<=>(ContextTokensPerLane, ContextTokensPerLane) = default;

private:
    explicit constexpr ContextTokensPerLane(std::uint32_t tokens) noexcept : tokens_{tokens} {}
    std::uint32_t tokens_;
};

static_assert(!std::is_default_constructible_v<ContextTokensPerLane>);
static_assert(!std::is_constructible_v<ContextTokensPerLane, std::int32_t>);
static_assert(!std::is_constructible_v<ContextTokensPerLane, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<ContextTokensPerLane>);

/// Bounded recurrent-state rollback depth (`0..64`, default `2`).
class RecurrentRollbackDepth {
public:
    [[nodiscard]] static constexpr std::expected<RecurrentRollbackDepth, LoadConfigError>
    make(std::int32_t depth) noexcept {
        if (depth < 0) return std::unexpected(LoadConfigError::RollbackDepthOutOfRange);
        const auto unsigned_depth = static_cast<std::uint32_t>(depth); // bounded by: depth >= 0
        if (unsigned_depth > kMaxRecurrentRollbackDepth) {
            return std::unexpected(LoadConfigError::RollbackDepthOutOfRange);
        }
        return RecurrentRollbackDepth{unsigned_depth};
    }

    [[nodiscard]] static constexpr std::expected<RecurrentRollbackDepth, LoadConfigError>
    make(std::uint32_t depth) noexcept {
        if (depth > kMaxRecurrentRollbackDepth) {
            return std::unexpected(LoadConfigError::RollbackDepthOutOfRange);
        }
        return RecurrentRollbackDepth{depth};
    }

    [[nodiscard]] static constexpr RecurrentRollbackDepth default_value() noexcept {
        return RecurrentRollbackDepth{kDefaultRecurrentRollbackDepth};
    }

    [[nodiscard]] static constexpr RecurrentRollbackDepth zero() noexcept {
        return RecurrentRollbackDepth{0U};
    }

    [[nodiscard]] constexpr std::uint32_t get() const noexcept { return depth_; }

    friend constexpr bool operator==(RecurrentRollbackDepth, RecurrentRollbackDepth) = default;
    friend constexpr auto operator<=>(RecurrentRollbackDepth, RecurrentRollbackDepth) = default;

private:
    explicit constexpr RecurrentRollbackDepth(std::uint32_t depth) noexcept : depth_{depth} {}
    std::uint32_t depth_;
};

static_assert(!std::is_default_constructible_v<RecurrentRollbackDepth>);
static_assert(!std::is_constructible_v<RecurrentRollbackDepth, std::int32_t>);
static_assert(!std::is_constructible_v<RecurrentRollbackDepth, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<RecurrentRollbackDepth>);

/// Selected backend device policy: automatic ordering, CPU-only, or an explicit non-empty name.
class SelectedBackendDevice {
public:
    [[nodiscard]] static SelectedBackendDevice auto_device() noexcept {
        return SelectedBackendDevice{std::string{}};
    }

    [[nodiscard]] static SelectedBackendDevice cpu() {
        return SelectedBackendDevice{std::string{"CPU"}};
    }

    [[nodiscard]] static std::expected<SelectedBackendDevice, LoadConfigError>
    named(std::string_view device_name) {
        if (device_name.empty()) return std::unexpected(LoadConfigError::EmptyDeviceName);
        return SelectedBackendDevice{std::string{device_name}};
    }

    /// View into `name_`.
    [[nodiscard]] std::string_view name() const& noexcept { return name_; }
    [[nodiscard]] std::string_view name() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the device name it borrows; name the device first");

    [[nodiscard]] bool is_auto() const noexcept { return name_.empty(); }
    [[nodiscard]] bool is_cpu() const noexcept { return name_ == "CPU" || name_ == "CPU0"; }

    friend bool operator==(const SelectedBackendDevice&, const SelectedBackendDevice&) = default;

private:
    explicit SelectedBackendDevice(std::string name) noexcept : name_{std::move(name)} {}
    std::string name_;
};

static_assert(!std::is_default_constructible_v<SelectedBackendDevice>);
static_assert(!std::is_constructible_v<SelectedBackendDevice, std::string_view>);
static_assert(!std::is_constructible_v<SelectedBackendDevice, std::string>);
static_assert(std::is_nothrow_move_constructible_v<SelectedBackendDevice>);
static_assert(std::is_nothrow_move_assignable_v<SelectedBackendDevice>);
static_assert(std::is_nothrow_destructible_v<SelectedBackendDevice>);

/// Default load configuration mirroring native `skippy_runtime_config_default`.
struct RuntimeLoadDefaults {
    std::int32_t cache_type_k = kDefaultKvCacheType;
    std::int32_t cache_type_v = kDefaultKvCacheType;
    TristateOverride kv_offload = TristateOverride::Auto;
    TristateOverride kv_unified = TristateOverride::Auto;
    TristateOverride swa_full = TristateOverride::Auto;
    TristateOverride kv_lazy_clear = TristateOverride::Auto;
    TristateOverride kv_release_pages = TristateOverride::Auto;
    TristateOverride kv_row_attention = TristateOverride::Auto;
    TristateOverride op_offload = TristateOverride::Auto;
    ModelSplitMode split_mode = ModelSplitMode::Auto;
    RecurrentRollbackDepth recurrent_rollback_tokens{RecurrentRollbackDepth::default_value()};

    friend constexpr bool operator==(const RuntimeLoadDefaults&,
                                     const RuntimeLoadDefaults&) = default;
};

static_assert(std::is_trivially_copyable_v<RuntimeLoadDefaults>);

[[nodiscard]] constexpr bool resolve_tristate(TristateOverride override_value,
                                              bool derived_default) noexcept {
    switch (override_value) {
    case TristateOverride::Auto: return derived_default;
    case TristateOverride::ForceFalse: return false;
    case TristateOverride::ForceTrue: return true;
    }
    return derived_default;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): direct_io and mlock follow native precedence order per prescribed API
[[nodiscard]] constexpr FileLoadMethod
resolve_file_load_method(bool use_direct_io, bool use_mlock,
                         std::optional<bool> mmap_override) noexcept {
    if (use_direct_io) return FileLoadMethod::DirectIo;
    if (use_mlock) return FileLoadMethod::Mlock;
    if (mmap_override.has_value()) {
        return *mmap_override ? FileLoadMethod::Mmap : FileLoadMethod::NoMmap;
    }
    return FileLoadMethod::Default;
}

/// Builds a single tensor buffer-type override regex matching routed experts in `range`.
[[nodiscard]] std::string build_host_expert_regex(HostExpertRange range);

struct ContextCapabilityInputs {
    bool has_encoder = false;
    bool has_decoder = false;
    bool has_cls_head = false;
    bool has_output_head = false;
    bool has_non_empty_pooling = false;

    friend constexpr bool operator==(const ContextCapabilityInputs&,
                                     const ContextCapabilityInputs&) = default;
};

struct ContextCapabilities {
    bool classifier = false;
    bool pooled_embeddings = false;

    friend constexpr bool operator==(const ContextCapabilities&,
                                     const ContextCapabilities&) = default;
};

static_assert(std::is_trivially_copyable_v<ContextCapabilityInputs>);
static_assert(std::is_trivially_copyable_v<ContextCapabilities>);

[[nodiscard]] constexpr ContextCapabilities
derive_context_capabilities(ContextCapabilityInputs inputs) noexcept {
    const bool encoder_decoder = inputs.has_encoder && inputs.has_decoder;
    const bool classifier = inputs.has_cls_head && !inputs.has_output_head;
    const bool pooled_embeddings =
        !encoder_decoder && (classifier || inputs.has_encoder || inputs.has_non_empty_pooling);
    return ContextCapabilities{
        .classifier = classifier,
        .pooled_embeddings = pooled_embeddings,
    };
}

/// Checked total KV capacity across `lanes`.
[[nodiscard]] std::expected<std::uint32_t, LoadConfigError>
compute_total_context_tokens(ContextTokensPerLane per_lane, LaneCount lanes) noexcept;

struct StageFrontierValidationInputs {
    std::int32_t layer_start = 0;
    bool is_terminal_stage = false;
    std::string_view execution_contract;
    std::span<const std::string_view> resident_tensor_names;
    std::span<const std::string_view> import_identities;
    std::span<const std::string_view> import_bindings;
    std::span<const std::string_view> export_identities;
    std::span<const std::string_view> export_bindings;
};

/// Validates stage-load resident tensors, execution contract, and activation frontier pairs.
[[nodiscard]] std::expected<void, LoadConfigError>
validate_stage_load_inputs(const StageFrontierValidationInputs& inputs);

/// Portable fallback thread count when platform topology queries are unavailable.
[[nodiscard]] constexpr std::int32_t
resolve_fallback_thread_count(std::uint32_t hardware_concurrency) noexcept {
    if (hardware_concurrency == 0U) return 4;
    const std::uint32_t selected =
        hardware_concurrency <= 4U ? hardware_concurrency : hardware_concurrency / 2U;
    const auto count =
        static_cast<std::int32_t>(selected); // bounded by: selected <= UINT32_MAX / 2 == INT32_MAX
    return count;
}

/// Host physical CPU core count (performance cores on Apple Silicon), falling
/// back via `resolve_fallback_thread_count(std::thread::hardware_concurrency())`
/// when platform topology queries are unavailable. Always positive (`>= 1`).
[[nodiscard]] std::int32_t physical_core_count() noexcept;

} // namespace skippy
