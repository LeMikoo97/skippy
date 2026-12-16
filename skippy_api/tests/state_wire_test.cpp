#include "state_wire.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

namespace {

using skippy::kStateWireHeaderBytes;
using skippy::kStateWireSchemaVersion;
using skippy::StateWireError;
using skippy::StateWireHeader;
using ::testing::ElementsAre;

static_assert(skippy::compose_state_wire_abi_tag(1U, 2U) ==
              skippy::compose_state_wire_abi_tag(1U, 2U));
static_assert(skippy::compose_state_wire_abi_tag(1U, 2U) !=
              skippy::compose_state_wire_abi_tag(1U, 3U));
static_assert(skippy::compose_state_wire_abi_tag(1U, 2U) !=
              skippy::compose_state_wire_abi_tag(2U, 2U));

std::vector<std::byte> make_wire_blob(StateWireHeader header, std::span<const std::byte> payload) {
    std::vector<std::byte> wire(kStateWireHeaderBytes + payload.size());
    skippy::encode_state_wire_header(
        header, std::span<std::byte, kStateWireHeaderBytes>{wire.data(), kStateWireHeaderBytes});
    std::ranges::copy(payload, wire.begin() + static_cast<std::ptrdiff_t>(kStateWireHeaderBytes));
    return wire;
}

TEST(StateWire, AbiTagCompositionMixesBothInputs) {
    const std::uint64_t a = skippy::compose_state_wire_abi_tag(0x1122'3344'5566'7788ULL, 100ULL);
    const std::uint64_t b = skippy::compose_state_wire_abi_tag(0x1122'3344'5566'7789ULL, 100ULL);
    const std::uint64_t c = skippy::compose_state_wire_abi_tag(0x1122'3344'5566'7788ULL, 101ULL);
    EXPECT_NE(a, b);
    EXPECT_NE(a, c);
    EXPECT_NE(b, c);
}

TEST(StateWire, EncodeUsesLittleEndianHeaderAndRoundTripsPayload) {
    const StateWireHeader header{
        .schema_version = 0x0102'0304U,
        .abi_tag = 0x0807'0605'0403'0201ULL,
    };
    const std::array<std::byte, 3> payload{std::byte{0xAA}, std::byte{0xBB}, std::byte{0xCC}};
    const std::vector<std::byte> wire = make_wire_blob(header, payload);

    ASSERT_EQ(wire.size(), kStateWireHeaderBytes + payload.size());
    EXPECT_THAT(std::span<const std::byte>{wire}.first<kStateWireHeaderBytes>(),
                ElementsAre(std::byte{'S'}, std::byte{'K'}, std::byte{'S'}, std::byte{'T'},
                            std::byte{0x04}, std::byte{0x03}, std::byte{0x02}, std::byte{0x01},
                            std::byte{0x01}, std::byte{0x02}, std::byte{0x03}, std::byte{0x04},
                            std::byte{0x05}, std::byte{0x06}, std::byte{0x07}, std::byte{0x08}));

    const auto parsed = skippy::parse_state_wire_payload(wire, header);
    ASSERT_TRUE(parsed.has_value());
    EXPECT_EQ(parsed->data(), wire.data() + kStateWireHeaderBytes);
    EXPECT_THAT(*parsed, ElementsAre(std::byte{0xAA}, std::byte{0xBB}, std::byte{0xCC}));
}

TEST(StateWire, RejectsEveryMalformedHeaderAndPayloadShape) {
    const StateWireHeader expected{
        .schema_version = kStateWireSchemaVersion,
        .abi_tag = skippy::compose_state_wire_abi_tag(7U, 0xCAFE'BABEULL),
    };
    const std::array<std::byte, 2> payload{std::byte{0x11}, std::byte{0x22}};

    std::vector<std::byte> bad_magic = make_wire_blob(expected, payload);
    bad_magic[0] = std::byte{'X'};

    const std::vector<std::byte> wrong_schema =
        make_wire_blob(StateWireHeader{.schema_version = expected.schema_version + 1U,
                                       .abi_tag = expected.abi_tag},
                       payload);
    const std::vector<std::byte> wrong_abi =
        make_wire_blob(StateWireHeader{.schema_version = expected.schema_version,
                                       .abi_tag = expected.abi_tag + 1U},
                       payload);
    const std::vector<std::byte> empty_payload = make_wire_blob(expected, {});

    struct Case {
        std::string_view name;
        std::vector<std::byte> wire;
        StateWireError error;
    };

    const std::array<Case, 5> cases = {{
        {
            .name = "truncated",
            .wire = std::vector<std::byte>(kStateWireHeaderBytes - 1U, std::byte{'S'}),
            .error = StateWireError::TruncatedHeader,
        },
        {
            .name = "invalid-magic",
            .wire = std::move(bad_magic),
            .error = StateWireError::InvalidMagic,
        },
        {
            .name = "schema-mismatch",
            .wire = wrong_schema,
            .error = StateWireError::SchemaVersionMismatch,
        },
        {
            .name = "abi-mismatch",
            .wire = wrong_abi,
            .error = StateWireError::AbiTagMismatch,
        },
        {
            .name = "empty-payload",
            .wire = empty_payload,
            .error = StateWireError::EmptyStatePayload,
        },
    }};

    for (const auto& entry : cases) {
        const auto parsed = skippy::parse_state_wire_payload(entry.wire, expected);
        ASSERT_FALSE(parsed.has_value()) << entry.name;
        EXPECT_EQ(parsed.error(), entry.error) << entry.name;
        EXPECT_FALSE(skippy::describe_state_wire_error(entry.error).empty()) << entry.name;
    }
}

} // namespace
