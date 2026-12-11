#pragma once

// Pure C++23 KV-page descriptors, ISWA composite layout validation, CacheGen
// record layout and splitting, and stage checkpoint envelope validation.
//
// Ownership:
//   KvPageError              a value
//   KvPageCodec              a value
//   KvPageComponentRole      a value
//   KvPageFlagBit            a value
//   CacheGenRecordKind       a value
//   KvLayerBounds            a value
//   KvLayerRange             a value: validated half-open layer range [start, end), proven by
//   make() KvTokenBounds            a value KvTokenRange             a value: overflow-checked
//   [start, start + count), proven by make() PayloadBounds            a value PayloadSlice a value:
//   overflow-checked [offset, offset + bytes), proven by make() KvPageGeometry           a value:
//   per-cache tensor/stride/flag geometry KvPageComponentSpec      a value KvPageComponent a value:
//   validated component (version == 1, Base/Swa role), proven by make() KvPageDescriptor         a
//   value: validated SingleV1 or IswaCompositeV1 descriptor;
//                            `components()` returns a view into `components_` when composite,
//                            valid for the lifetime of the descriptor
//   CacheGenRecordLayout     a value + non-owning `payload` span over caller-owned record bytes
//   CheckpointPartSelection  a value
//   CheckpointEnvelope       a value + non-owning spans over caller-owned checkpoint payload/tokens
//
// Threading: all types are immutable/plain values or non-owning views; safe for
// concurrent read sharing as long as caller-owned buffers outlive the views.
//
// Nothing here depends on llama.cpp.

#include "session_state.h"
#include "skippy/narrow.h"
#include "skippy/poison.h"
#include "types.h"

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace skippy {

/// Why a KV page descriptor, CacheGen record layout, or checkpoint envelope was refused.
enum class KvPageError : std::uint8_t {
    NegativeLayer,
    InvalidLayerRange,
    TokenRangeOverflow,
    InvalidCodec,
    InvalidComponentVersion,
    InvalidComponentRole,
    InvalidComponentLayout,
    PayloadSizeMismatch,
    UnsupportedRecordKind,
    EmptyPayload,
    CheckpointPartsMismatch,
    SessionNotFresh,
    CheckpointPositionMismatch,
    MissingTokens,
};

/// Wire/ABI codec for exported KV pages.
enum class KvPageCodec : std::uint8_t {
    SingleV1 = 1,
    IswaCompositeV1 = 2,
};

/// Role of a component within an ISWA composite KV page.
enum class KvPageComponentRole : std::uint8_t {
    Base = 1,
    Swa = 2,
};

/// Bit flags carried on `KvPageGeometry::flags`.
enum class KvPageFlagBit : std::uint8_t {
    VTransposed = 1U << 0U,
    HasKIdx = 1U << 1U,
    CanonicalPositions = 1U << 2U,
};

/// Encoding kind of one validated CacheGen record.
enum class CacheGenRecordKind : std::uint8_t {
    F16 = 0,
    Exact = 1,
    F16Transposed = 2,
    F32 = 3,
    F32Transposed = 4,
    Q8_0 = 5,
    Q4_0 = 6,
};

/// Parses an ABI integer into `KvPageCodec`.
[[nodiscard]] constexpr std::expected<KvPageCodec, KvPageError>
parse_kv_page_codec(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(KvPageCodec::SingleV1): return KvPageCodec::SingleV1;
    case std::to_underlying(KvPageCodec::IswaCompositeV1): return KvPageCodec::IswaCompositeV1;
    default: return std::unexpected(KvPageError::InvalidCodec);
    }
}

/// Parses an ABI integer into `KvPageComponentRole`.
[[nodiscard]] constexpr std::expected<KvPageComponentRole, KvPageError>
parse_kv_page_component_role(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(KvPageComponentRole::Base): return KvPageComponentRole::Base;
    case std::to_underlying(KvPageComponentRole::Swa): return KvPageComponentRole::Swa;
    default: return std::unexpected(KvPageError::InvalidComponentRole);
    }
}

/// Parses an ABI integer into `CacheGenRecordKind`.
[[nodiscard]] constexpr std::expected<CacheGenRecordKind, KvPageError>
parse_cachegen_record_kind(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(CacheGenRecordKind::F16): return CacheGenRecordKind::F16;
    case std::to_underlying(CacheGenRecordKind::Exact): return CacheGenRecordKind::Exact;
    case std::to_underlying(CacheGenRecordKind::F16Transposed):
        return CacheGenRecordKind::F16Transposed;
    case std::to_underlying(CacheGenRecordKind::F32): return CacheGenRecordKind::F32;
    case std::to_underlying(CacheGenRecordKind::F32Transposed):
        return CacheGenRecordKind::F32Transposed;
    case std::to_underlying(CacheGenRecordKind::Q8_0): return CacheGenRecordKind::Q8_0;
    case std::to_underlying(CacheGenRecordKind::Q4_0): return CacheGenRecordKind::Q4_0;
    default: return std::unexpected(KvPageError::UnsupportedRecordKind);
    }
}

/// Named bounds for `KvLayerRange::make`.
struct KvLayerBounds {
    std::int32_t start = 0;
    std::int32_t end = 0;

    friend constexpr bool operator==(const KvLayerBounds&, const KvLayerBounds&) = default;
};

/// Validated non-negative layer range `[start, end)` with `0 <= start <= end`.
class KvLayerRange {
public:
    [[nodiscard]] static constexpr std::expected<KvLayerRange, KvPageError>
    make(KvLayerBounds bounds) noexcept {
        if (bounds.start < 0 || bounds.end < 0) {
            return std::unexpected(KvPageError::NegativeLayer);
        }
        if (bounds.start > bounds.end) {
            return std::unexpected(KvPageError::InvalidLayerRange);
        }
        return KvLayerRange{bounds};
    }

    [[nodiscard]] constexpr std::int32_t start() const noexcept { return bounds_.start; }
    [[nodiscard]] constexpr std::int32_t end() const noexcept { return bounds_.end; }
    [[nodiscard]] constexpr bool empty() const noexcept { return bounds_.start == bounds_.end; }
    [[nodiscard]] constexpr std::uint32_t count() const noexcept {
        // bounded by: make() enforces 0 <= bounds_.start <= bounds_.end <= INT32_MAX
        return static_cast<std::uint32_t>(bounds_.end - bounds_.start);
    }

    friend constexpr bool operator==(KvLayerRange, KvLayerRange) = default;

private:
    explicit constexpr KvLayerRange(KvLayerBounds bounds) noexcept : bounds_{bounds} {}
    KvLayerBounds bounds_;
};

static_assert(!std::is_default_constructible_v<KvLayerRange>);
static_assert(!std::is_constructible_v<KvLayerRange, KvLayerBounds>);
static_assert(!std::is_constructible_v<KvLayerRange, std::int32_t, std::int32_t>);
static_assert(std::is_trivially_copyable_v<KvLayerRange>);

/// Named bounds for `KvTokenRange::make`.
struct KvTokenBounds {
    std::uint64_t start = 0;
    std::uint64_t count = 0;

    friend constexpr bool operator==(const KvTokenBounds&, const KvTokenBounds&) = default;
};

/// Overflow-checked token span `[start, start + count)`, proven by `make()`.
class KvTokenRange {
public:
    [[nodiscard]] static constexpr std::expected<KvTokenRange, KvPageError>
    make(KvTokenBounds bounds) noexcept {
        if (!checked_add(bounds.start, bounds.count).has_value()) {
            return std::unexpected(KvPageError::TokenRangeOverflow);
        }
        return KvTokenRange{bounds};
    }

    [[nodiscard]] static constexpr KvTokenRange zero() noexcept {
        return KvTokenRange{KvTokenBounds{.start = 0, .count = 0}};
    }

    [[nodiscard]] constexpr std::uint64_t start() const noexcept { return bounds_.start; }
    [[nodiscard]] constexpr std::uint64_t count() const noexcept { return bounds_.count; }
    [[nodiscard]] constexpr std::uint64_t end() const noexcept {
        return bounds_.start + bounds_.count;
    }
    [[nodiscard]] constexpr bool empty() const noexcept { return bounds_.count == 0; }

    friend constexpr bool operator==(KvTokenRange, KvTokenRange) = default;

private:
    explicit constexpr KvTokenRange(KvTokenBounds bounds) noexcept : bounds_{bounds} {}
    KvTokenBounds bounds_;
};

static_assert(!std::is_default_constructible_v<KvTokenRange>);
static_assert(!std::is_constructible_v<KvTokenRange, KvTokenBounds>);
static_assert(!std::is_constructible_v<KvTokenRange, std::uint64_t, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<KvTokenRange>);

/// Named bounds for `PayloadSlice::make`.
struct PayloadBounds {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;

    friend constexpr bool operator==(const PayloadBounds&, const PayloadBounds&) = default;
};

/// Overflow-checked payload span `[offset, offset + bytes)`, proven by `make()`.
class PayloadSlice {
public:
    [[nodiscard]] static constexpr std::expected<PayloadSlice, KvPageError>
    make(PayloadBounds bounds) noexcept {
        if (!checked_add(bounds.offset, bounds.bytes).has_value()) {
            return std::unexpected(KvPageError::PayloadSizeMismatch);
        }
        return PayloadSlice{bounds};
    }

    [[nodiscard]] static constexpr PayloadSlice zero() noexcept {
        return PayloadSlice{PayloadBounds{.offset = 0, .bytes = 0}};
    }

    [[nodiscard]] constexpr std::uint64_t offset() const noexcept { return bounds_.offset; }
    [[nodiscard]] constexpr std::uint64_t bytes() const noexcept { return bounds_.bytes; }
    [[nodiscard]] constexpr std::uint64_t end() const noexcept {
        return bounds_.offset + bounds_.bytes;
    }

    friend constexpr bool operator==(PayloadSlice, PayloadSlice) = default;

private:
    explicit constexpr PayloadSlice(PayloadBounds bounds) noexcept : bounds_{bounds} {}
    PayloadBounds bounds_;
};

static_assert(!std::is_default_constructible_v<PayloadSlice>);
static_assert(!std::is_constructible_v<PayloadSlice, PayloadBounds>);
static_assert(!std::is_constructible_v<PayloadSlice, std::uint64_t, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<PayloadSlice>);

/// Tensor layout and representation flags for one KV cache or component.
struct KvPageGeometry {
    std::uint32_t layer_count = 0;
    std::uint32_t k_type = 0;
    std::uint32_t v_type = 0;
    std::uint32_t k_row_bytes = 0;
    std::uint32_t v_row_bytes = 0;
    std::uint32_t v_element_bytes = 0;
    std::uint32_t k_idx_row_bytes = 0;
    std::uint64_t flags = 0;

    [[nodiscard]] constexpr bool has_flag(KvPageFlagBit bit) const noexcept {
        return (flags & static_cast<std::uint64_t>(std::to_underlying(bit))) != 0;
    }

    friend constexpr bool operator==(const KvPageGeometry&, const KvPageGeometry&) = default;
};

static_assert(std::is_trivially_copyable_v<KvPageGeometry>);

/// Raw specification for `KvPageComponent::make`.
struct KvPageComponentSpec {
    std::uint32_t version = 1;
    std::uint32_t role = 0;
    KvTokenBounds token_range{};
    KvPageGeometry geometry{};
    PayloadBounds payload{};
};

/// One validated component (`Base` or `Swa`, version 1) of a composite KV page.
class KvPageComponent {
public:
    [[nodiscard]] static constexpr std::expected<KvPageComponent, KvPageError>
    make(const KvPageComponentSpec& spec) noexcept {
        if (spec.version != 1U) {
            return std::unexpected(KvPageError::InvalidComponentVersion);
        }
        const auto parsed_role = parse_kv_page_component_role(spec.role);
        if (!parsed_role.has_value()) {
            return std::unexpected(parsed_role.error());
        }
        const auto tokens = KvTokenRange::make(spec.token_range);
        if (!tokens.has_value()) {
            return std::unexpected(tokens.error());
        }
        const auto payload = PayloadSlice::make(spec.payload);
        if (!payload.has_value()) {
            return std::unexpected(payload.error());
        }
        return KvPageComponent{spec.version, *parsed_role, *tokens, spec.geometry, *payload};
    }

    [[nodiscard]] constexpr std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] constexpr KvPageComponentRole role() const noexcept { return role_; }
    [[nodiscard]] constexpr KvTokenRange token_range() const noexcept { return token_range_; }
    [[nodiscard]] constexpr KvPageGeometry geometry() const noexcept { return geometry_; }
    [[nodiscard]] constexpr PayloadSlice payload() const noexcept { return payload_; }

    friend constexpr bool operator==(const KvPageComponent&, const KvPageComponent&) = default;

private:
    constexpr KvPageComponent(std::uint32_t version, KvPageComponentRole role,
                              KvTokenRange token_range, KvPageGeometry geometry,
                              PayloadSlice payload) noexcept
        : version_{version}, role_{role}, token_range_{token_range}, geometry_{geometry},
          payload_{payload} {}

    std::uint32_t version_;
    KvPageComponentRole role_;
    KvTokenRange token_range_;
    KvPageGeometry geometry_;
    PayloadSlice payload_;
};

static_assert(!std::is_default_constructible_v<KvPageComponent>);
static_assert(!std::is_constructible_v<KvPageComponent, KvPageComponentSpec>);
static_assert(std::is_trivially_copyable_v<KvPageComponent>);

/// Named inputs for constructing a single-v1 `KvPageDescriptor`.
struct KvSinglePageSpec {
    KvLayerBounds layer_range{};
    KvTokenBounds token_range{};
    KvPageGeometry geometry{};
    std::uint64_t payload_bytes = 0;
};

/// Named base/SWA component pair for `KvCompositePageSpec`.
struct KvCompositeComponents {
    KvPageComponent base;
    KvPageComponent swa;
};

/// Named inputs for constructing a composite ISWA v2 `KvPageDescriptor`.
struct KvCompositePageSpec {
    KvLayerBounds layer_range{};
    KvTokenBounds token_range{};
    std::uint64_t payload_bytes = 0;
    KvCompositeComponents components;
};

/// Raw ABI-mirrored specification for `KvPageDescriptor::make`.
struct KvPageDescriptorSpec {
    std::uint32_t version = 1;
    KvLayerBounds layer_range{};
    KvTokenBounds token_range{};
    KvPageGeometry geometry{};
    std::uint64_t payload_bytes = 0;
    std::uint32_t codec = std::to_underlying(KvPageCodec::SingleV1);
    std::uint32_t component_count = 0;
    std::array<KvPageComponentSpec, 2> components{};
};

/// Validated descriptor for either a single v1 KV page or a composite ISWA v2 KV page.
class KvPageDescriptor {
public:
    static constexpr std::uint32_t kSingleVersion = 1;
    static constexpr std::uint32_t kCompositeVersion = 2;

    [[nodiscard]] static std::expected<KvPageDescriptor, KvPageError>
    make(const KvPageDescriptorSpec& spec) noexcept;

    [[nodiscard]] static std::expected<KvPageDescriptor, KvPageError>
    make_single(const KvSinglePageSpec& spec) noexcept;

    [[nodiscard]] static std::expected<KvPageDescriptor, KvPageError>
    make_composite(const KvCompositePageSpec& spec) noexcept;

    /// Validates a single-v1 descriptor against an incoming payload length.
    [[nodiscard]] std::expected<void, KvPageError>
    validate_single(std::size_t input_bytes) const noexcept;

    /// Validates all 12 ISWA composite descriptor invariants against `input_bytes`.
    [[nodiscard]] std::expected<void, KvPageError>
    validate_composite(std::size_t input_bytes) const noexcept;

    /// Projects component `index` (`0` = Base, `1` = Swa) into a single-v1 descriptor.
    [[nodiscard]] std::expected<KvPageDescriptor, KvPageError>
    component_page(std::size_t index) const noexcept;

    [[nodiscard]] constexpr std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] constexpr KvPageCodec codec() const noexcept { return codec_; }
    [[nodiscard]] constexpr KvLayerRange layer_range() const noexcept { return layer_range_; }
    [[nodiscard]] constexpr KvTokenRange token_range() const noexcept { return token_range_; }
    [[nodiscard]] constexpr KvPageGeometry geometry() const noexcept { return geometry_; }
    [[nodiscard]] constexpr std::uint64_t payload_bytes() const noexcept { return payload_bytes_; }
    [[nodiscard]] constexpr std::uint32_t component_count() const noexcept {
        return component_count_;
    }

    /// View into `components_` (2 elements when composite, empty when single).
    [[nodiscard]] std::span<const KvPageComponent> components() const& noexcept {
        if (!components_.has_value()) return {};
        return std::span<const KvPageComponent>{*components_};
    }
    [[nodiscard]] std::span<const KvPageComponent> components() const&& SKIPPY_DELETE(
        "a temporary KV page descriptor cannot hand out component views it borrows; name the "
        "descriptor first");

    [[nodiscard]] constexpr std::optional<KvPageComponent> base_component() const noexcept {
        if (!components_.has_value()) return std::nullopt;
        return (*components_)[0];
    }
    [[nodiscard]] constexpr std::optional<KvPageComponent> swa_component() const noexcept {
        if (!components_.has_value()) return std::nullopt;
        return (*components_)[1];
    }

    friend constexpr bool operator==(const KvPageDescriptor&, const KvPageDescriptor&) = default;

private:
    struct State {
        std::uint32_t version = 1;
        KvPageCodec codec = KvPageCodec::SingleV1;
        KvLayerRange layer_range;
        KvTokenRange token_range;
        KvPageGeometry geometry{};
        std::uint64_t payload_bytes = 0;
        std::uint32_t component_count = 0;
        std::optional<std::array<KvPageComponent, 2>> components;
    };

    explicit constexpr KvPageDescriptor(State state) noexcept
        : version_{state.version}, codec_{state.codec}, layer_range_{state.layer_range},
          token_range_{state.token_range}, geometry_{state.geometry},
          payload_bytes_{state.payload_bytes}, component_count_{state.component_count},
          components_{state.components} {}

    std::uint32_t version_;
    KvPageCodec codec_;
    KvLayerRange layer_range_;
    KvTokenRange token_range_;
    KvPageGeometry geometry_;
    std::uint64_t payload_bytes_;
    std::uint32_t component_count_;
    std::optional<std::array<KvPageComponent, 2>> components_;
};

static_assert(!std::is_default_constructible_v<KvPageDescriptor>);
static_assert(!std::is_constructible_v<KvPageDescriptor, KvPageDescriptorSpec>);
static_assert(std::is_trivially_copyable_v<KvPageDescriptor>);

/// Pure CacheGen record metadata and non-owning payload view.
struct CacheGenRecordLayout {
    static constexpr std::uint32_t kAbiVersion = 1;

    std::uint32_t abi_version = kAbiVersion;
    CacheGenRecordKind kind = CacheGenRecordKind::F16;
    std::uint32_t element_bytes = 0;
    std::uint64_t output_offset = 0;
    std::uint64_t decoded_bytes = 0;
    KvTokenRange range = KvTokenRange::zero();
    std::uint64_t total_tokens = 0;
    std::span<const std::byte> payload;

    friend constexpr bool operator==(const CacheGenRecordLayout& lhs,
                                     const CacheGenRecordLayout& rhs) noexcept {
        return lhs.abi_version == rhs.abi_version && lhs.kind == rhs.kind &&
               lhs.element_bytes == rhs.element_bytes && lhs.output_offset == rhs.output_offset &&
               lhs.decoded_bytes == rhs.decoded_bytes && lhs.range == rhs.range &&
               lhs.total_tokens == rhs.total_tokens && lhs.payload.data() == rhs.payload.data() &&
               lhs.payload.size() == rhs.payload.size();
    }
};

static_assert(std::is_trivially_copyable_v<CacheGenRecordLayout>);

/// Validates basic structural invariants of one `CacheGenRecordLayout`.
[[nodiscard]] std::expected<void, KvPageError>
validate_cachegen_record(const CacheGenRecordLayout& record) noexcept;

/// Finds the split index between Base (`output_offset < swa_offset`) and SWA
/// (`output_offset >= swa_offset`) CacheGen records, requiring both halves non-empty.
[[nodiscard]] std::expected<std::size_t, KvPageError>
split_iswa_records(std::span<const CacheGenRecordLayout> records,
                   std::uint64_t swa_offset) noexcept;

/// Which checkpoint components a stage requires or carries.
struct CheckpointPartSelection {
    bool has_kv_page = false;
    bool has_recurrent = false;

    [[nodiscard]] constexpr bool empty() const noexcept { return !has_kv_page && !has_recurrent; }

    friend constexpr bool operator==(const CheckpointPartSelection&,
                                     const CheckpointPartSelection&) = default;
};

static_assert(std::is_trivially_copyable_v<CheckpointPartSelection>);

/// Inputs for `CheckpointEnvelope::make`.
struct CheckpointEnvelopeSpec {
    CheckpointPartSelection needed{};
    SessionPosition session_position = SessionPosition::zero();
    std::uint64_t token_count = 0;
    std::optional<KvPageDescriptor> kv_page;
    std::span<const std::byte> kv_page_payload;
    std::span<const std::byte> recurrent_state;
    std::optional<std::span<const Token>> tokens;
};

/// Validated view bundle of a stage checkpoint ready for import into a fresh session.
class CheckpointEnvelope {
public:
    [[nodiscard]] static std::expected<CheckpointEnvelope, KvPageError>
    make(const CheckpointEnvelopeSpec& spec) noexcept;

    [[nodiscard]] constexpr CheckpointPartSelection carried_parts() const noexcept {
        return carried_;
    }
    [[nodiscard]] constexpr SessionPosition token_count() const noexcept { return token_count_; }
    [[nodiscard]] constexpr std::optional<KvPageDescriptor> kv_page() const noexcept {
        return kv_page_;
    }
    [[nodiscard]] constexpr std::span<const std::byte> kv_page_payload() const noexcept {
        return kv_page_payload_;
    }
    [[nodiscard]] constexpr std::span<const std::byte> recurrent_state() const noexcept {
        return recurrent_state_;
    }
    [[nodiscard]] constexpr std::optional<std::span<const Token>> tokens() const noexcept {
        return tokens_;
    }

private:
    struct State {
        CheckpointPartSelection carried{};
        SessionPosition token_count = SessionPosition::zero();
        std::optional<KvPageDescriptor> kv_page;
        std::span<const std::byte> kv_page_payload;
        std::span<const std::byte> recurrent_state;
        std::optional<std::span<const Token>> tokens;
    };

    explicit constexpr CheckpointEnvelope(State state) noexcept
        : carried_{state.carried}, token_count_{state.token_count}, kv_page_{state.kv_page},
          kv_page_payload_{state.kv_page_payload}, recurrent_state_{state.recurrent_state},
          tokens_{state.tokens} {}

    CheckpointPartSelection carried_;
    SessionPosition token_count_;
    std::optional<KvPageDescriptor> kv_page_;
    std::span<const std::byte> kv_page_payload_;
    std::span<const std::byte> recurrent_state_;
    std::optional<std::span<const Token>> tokens_;
};

static_assert(!std::is_default_constructible_v<CheckpointEnvelope>);
static_assert(!std::is_constructible_v<CheckpointEnvelope, CheckpointEnvelopeSpec>);
static_assert(std::is_trivially_copyable_v<CheckpointEnvelope>);

} // namespace skippy
