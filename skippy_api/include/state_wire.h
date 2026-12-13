#pragma once

// Versioned Skippy wire header wrapping raw `llama_state_seq_{get,set}_data_ext`
// blobs (`S5` in LLAMA-UPGRADE-PATH.md).
//
// Wire layout (16 bytes, little-endian):
//   [0..4)   magic          = "SKST" (0x53, 0x4B, 0x53, 0x54)
//   [4..8)   schema_version = uint32_t LE
//   [8..16)  abi_tag        = uint64_t LE
//   [16..)   raw llama_state_seq_get_data_ext payload
//
// Ownership: pure value/view functions; borrows caller-owned spans for the
// call duration only and makes no allocations. No dependency on llama.cpp.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>

namespace skippy {

inline constexpr std::size_t kStateWireHeaderBytes = 16U;
inline constexpr std::uint32_t kStateWireSchemaVersion = 1U;
inline constexpr std::array<std::byte, 4> kStateWireMagic{
    std::byte{'S'},
    std::byte{'K'},
    std::byte{'S'},
    std::byte{'T'},
};

/// Versioned header metadata carried in front of serialised llama sequence state.
struct StateWireHeader {
    std::uint32_t schema_version = kStateWireSchemaVersion;
    std::uint64_t abi_tag = 0U;

    friend constexpr bool operator==(const StateWireHeader&, const StateWireHeader&) = default;
};

/// Failure reasons when parsing a Skippy state wire blob.
enum class StateWireError : std::uint8_t {
    TruncatedHeader,
    EmptyStatePayload,
    InvalidMagic,
    SchemaVersionMismatch,
    AbiTagMismatch,
};

[[nodiscard]] constexpr std::string_view describe_state_wire_error(StateWireError error) noexcept {
    switch (error) {
    case StateWireError::TruncatedHeader:
        return "sequence state payload is shorter than the Skippy wire header";
    case StateWireError::EmptyStatePayload:
        return "sequence state wire header is followed by an empty state payload";
    case StateWireError::InvalidMagic:
        return "sequence state payload is missing the Skippy wire header magic";
    case StateWireError::SchemaVersionMismatch:
        return "sequence state wire header schema version mismatch";
    case StateWireError::AbiTagMismatch: return "sequence state wire header ABI tag mismatch";
    }
    return "invalid sequence state wire header";
}

namespace detail {

constexpr void write_le_u32(std::span<std::byte, 4> dst, std::uint32_t value) noexcept {
    dst[0] = static_cast<std::byte>(value & 0xFFU);
    dst[1] = static_cast<std::byte>((value >> 8U) & 0xFFU);
    dst[2] = static_cast<std::byte>((value >> 16U) & 0xFFU);
    dst[3] = static_cast<std::byte>((value >> 24U) & 0xFFU);
}

constexpr void write_le_u64(std::span<std::byte, 8> dst, std::uint64_t value) noexcept {
    dst[0] = static_cast<std::byte>(value & 0xFFULL);
    dst[1] = static_cast<std::byte>((value >> 8U) & 0xFFULL);
    dst[2] = static_cast<std::byte>((value >> 16U) & 0xFFULL);
    dst[3] = static_cast<std::byte>((value >> 24U) & 0xFFULL);
    dst[4] = static_cast<std::byte>((value >> 32U) & 0xFFULL);
    dst[5] = static_cast<std::byte>((value >> 40U) & 0xFFULL);
    dst[6] = static_cast<std::byte>((value >> 48U) & 0xFFULL);
    dst[7] = static_cast<std::byte>((value >> 56U) & 0xFFULL);
}

[[nodiscard]] constexpr std::uint32_t read_le_u32(std::span<const std::byte, 4> src) noexcept {
    return std::to_integer<std::uint32_t>(src[0]) | (std::to_integer<std::uint32_t>(src[1]) << 8U) |
           (std::to_integer<std::uint32_t>(src[2]) << 16U) |
           (std::to_integer<std::uint32_t>(src[3]) << 24U);
}

[[nodiscard]] constexpr std::uint64_t read_le_u64(std::span<const std::byte, 8> src) noexcept {
    return std::to_integer<std::uint64_t>(src[0]) | (std::to_integer<std::uint64_t>(src[1]) << 8U) |
           (std::to_integer<std::uint64_t>(src[2]) << 16U) |
           (std::to_integer<std::uint64_t>(src[3]) << 24U) |
           (std::to_integer<std::uint64_t>(src[4]) << 32U) |
           (std::to_integer<std::uint64_t>(src[5]) << 40U) |
           (std::to_integer<std::uint64_t>(src[6]) << 48U) |
           (std::to_integer<std::uint64_t>(src[7]) << 56U);
}

} // namespace detail

/// Mixes a build-time native ABI fingerprint into a base version tag so header
/// ABI drift invalidates persisted state wire blobs even when the version tuple
/// stays unchanged.
[[nodiscard]] constexpr std::uint64_t
compose_state_wire_abi_tag(std::uint64_t version_tag, std::uint64_t abi_fingerprint) noexcept {
    std::uint64_t z = version_tag ^ (abi_fingerprint + 0x9E37'79B9'7F4A'7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58'476D'1CE4'E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D0'49BB'1331'11EBULL;
    return z ^ (z >> 31U);
}

/// Encodes `header` in little-endian wire order into the 16-byte prefix `dst`.
constexpr void encode_state_wire_header(StateWireHeader header,
                                        std::span<std::byte, kStateWireHeaderBytes> dst) noexcept {
    std::ranges::copy(kStateWireMagic, dst.first<4>().begin());
    detail::write_le_u32(dst.subspan<4, 4>(), header.schema_version);
    detail::write_le_u64(dst.subspan<8, 8>(), header.abi_tag);
}

/// Validates the wire header on `wire` against `expected`, returning a view of
/// the raw native payload tail.
[[nodiscard]] constexpr std::expected<std::span<const std::byte>, StateWireError>
parse_state_wire_payload(std::span<const std::byte> wire, StateWireHeader expected) noexcept {
    if (wire.size() < kStateWireHeaderBytes) {
        return std::unexpected(StateWireError::TruncatedHeader);
    }
    const auto header_bytes = wire.first<kStateWireHeaderBytes>();
    if (!std::ranges::equal(header_bytes.first<4>(), kStateWireMagic)) {
        return std::unexpected(StateWireError::InvalidMagic);
    }
    const std::uint32_t schema_version = detail::read_le_u32(header_bytes.subspan<4, 4>());
    if (schema_version != expected.schema_version) {
        return std::unexpected(StateWireError::SchemaVersionMismatch);
    }
    const std::uint64_t abi_tag = detail::read_le_u64(header_bytes.subspan<8, 8>());
    if (abi_tag != expected.abi_tag) {
        return std::unexpected(StateWireError::AbiTagMismatch);
    }
    const std::span<const std::byte> body = wire.subspan(kStateWireHeaderBytes);
    if (body.empty()) {
        return std::unexpected(StateWireError::EmptyStatePayload);
    }
    return body;
}

} // namespace skippy
