// The forbidden spellings, as lines of C++ that fail the build
// (docs/TYPE_DESIGN.md, TYPE-RULES.md 4). Extend this file when closing
// a finding: the rule, pinned. The llama-side types carry their own pins in
// their headers, where llama.h is on the include path.
//
// The pins are trait- or concept-based rather than raw requires-based: an
// invalid expression in a requires-expression over concrete types is a hard
// error on every toolchain (nothing is substituted, so nothing fails softly),
// and a pin that breaks the build the wrong way protects nothing.

#include "export_buffer.h"
#include "plan_store.h"
#include "seq_range.h"
#include "skippy/failure.h"
#include "skippy/geometry.h"
#include "skippy/narrow.h"
#include "skippy/wire.h"
#include "state_wire.h"
#include "types.h"
#include "workload_error.h"

#include <concepts>
#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

// ---- T6 narrow/checked_*: the only integer-cast spelling ------------------

static_assert(std::is_same_v<decltype(skippy::narrow<std::int32_t>(std::int64_t{})),
                             std::optional<std::int32_t>>);
static_assert(skippy::narrow<std::uint8_t>(300) == std::nullopt); // loss is a value
static_assert(skippy::narrow<std::uint8_t>(255) == std::uint8_t{255});
static_assert(skippy::checked_mul<std::uint32_t>(0x1'0000U, 0x1'0000U) == std::nullopt);
static_assert(skippy::checked_mul<std::uint32_t>(2U, 3U) == 6U);
static_assert(skippy::checked_add<std::uint32_t>(0xFFFF'FFFFU, 1U) == std::nullopt);
static_assert(skippy::checked_add<std::uint32_t>(1U, 2U) == 3U);

// ---- T2 SessionGeometry: parse, don't validate -----------------------------

static_assert(!std::is_default_constructible_v<skippy::SessionGeometry>);
static_assert(!std::is_constructible_v<skippy::SessionGeometry, skippy::TokensPerSequence,
                                       skippy::SequenceCount>);
static_assert(skippy::SessionGeometry::make({512}, {1}).has_value());
static_assert(!skippy::SessionGeometry::make({0}, {1}).has_value());
static_assert(!skippy::SessionGeometry::make({512}, {0}).has_value());
static_assert(!skippy::SessionGeometry::make({512}, {65}).has_value());
static_assert(!skippy::SessionGeometry::make({0x7FFF'FFFF}, {2}).has_value()); // product would wrap
static_assert(skippy::SessionGeometry::make({512}, {2})->total_tokens() == 1024);
static_assert(std::is_trivially_copyable_v<skippy::SessionGeometry>); // a Value (TYPE-RULES.md 3.1)

// ---- T7 WireScalar ---------------------------------------------------------

static_assert(skippy::WireScalar<std::uint32_t>);
static_assert(!skippy::WireScalar<std::string>); // only integral/floating scalars cross the wire

// ---- T9 Failure<Code>: OOM is a code, never text ----------------------------

namespace contracts {
enum class Code { OutOfMemory, Internal };
static_assert(noexcept(skippy::Failure<Code>::out_of_memory()));
static_assert(noexcept(skippy::Failure<Code>::internal(std::declval<std::string_view>())));
static_assert(std::is_nothrow_move_constructible_v<skippy::Failure<Code>>);
} // namespace contracts

// ---- PlanLease: the configs are a borrow behind a pin (TYPE-RULES.md 3.1, 4) --

static_assert(!std::is_copy_constructible_v<skippy::PlanLease>);
static_assert(std::is_nothrow_move_constructible_v<skippy::PlanLease>);
static_assert(std::is_nothrow_destructible_v<skippy::PlanLease>);
// Configs cannot be constructed without the pin they borrow from.
static_assert(!std::is_constructible_v<skippy::PlanLease, std::vector<skippy::StageLoadConfig>>);
// A named lease hands out its configs; a temporary cannot. Through concepts
// because an invalid expression in a concrete requires-expression is a hard
// error, not false (the WorkloadFailure probe below is the same shape).
template <typename T>
concept ConfigsOfLease = requires(T& lease) { lease.configs(); };
template <typename T>
concept ConfigsOfTemporary = requires(T lease) { std::move(lease).configs(); };
static_assert(ConfigsOfLease<skippy::PlanLease>);
static_assert(!ConfigsOfTemporary<skippy::PlanLease>);
// They leave only as a view by value, never as a reference that could be moved from.
static_assert(std::same_as<decltype(std::declval<const skippy::PlanLease&>().configs()),
                           std::span<const skippy::StageLoadConfig>>);

// ---- ExportBuffer: an owner whose move leaves an empty source (3.1, 3.4) ----

static_assert(!std::is_copy_constructible_v<skippy::ExportBuffer>);
static_assert(std::is_nothrow_move_constructible_v<skippy::ExportBuffer>);
static_assert(std::is_nothrow_move_assignable_v<skippy::ExportBuffer>);
static_assert(std::is_nothrow_destructible_v<skippy::ExportBuffer>);

// ---- layout facts the ABI depends on ----------------------------------------

static_assert(std::is_trivially_copyable_v<skippy::Token>);
static_assert(sizeof(skippy::Token) == sizeof(std::int32_t));
static_assert(alignof(skippy::Token) == alignof(std::int32_t));

#include <string>

// A native failure code cannot be constructed without its message, and only
// the two native codes accept one (P1-2; TYPE-RULES §4). The concept probe is
// the indirect form: an explicit non-matching template argument is a hard
// error inside a raw requires-expression, false through a concept.
template <skippy::WorkloadError Code>
concept NativePassCode = requires { skippy::WorkloadFailure::native<Code>(std::string{}); };

static_assert(NativePassCode<skippy::WorkloadError::DecodeFailed>);
static_assert(NativePassCode<skippy::WorkloadError::EncodeFailed>);
static_assert(!NativePassCode<skippy::WorkloadError::EmptyInput>);
static_assert(!NativePassCode<skippy::WorkloadError::InvalidSession>);
static_assert(
    skippy::WorkloadFailure::code_only(skippy::WorkloadError::EmptyInput).message.empty());

// ---- C3: ValidSequenceId / TokenPosition / SequenceTarget / PositionRange --

static_assert(!skippy::ValidSequenceId::parse(-1).has_value());
static_assert(skippy::ValidSequenceId::parse(0).has_value());
static_assert(skippy::ValidSequenceId::parse(skippy::SequenceId{-1}) == std::nullopt);
static_assert(skippy::SequenceTarget::all().is_all());
static_assert(skippy::SequenceTarget::one(skippy::ValidSequenceId::zero()).sequence() ==
              skippy::ValidSequenceId::zero());
static_assert(!skippy::TokenPosition::parse(-1).has_value());
static_assert(skippy::TokenPosition::parse(5).has_value());
static_assert(!skippy::PositionRange::between(*skippy::TokenPosition::parse(5),
                                              *skippy::TokenPosition::parse(4))
                   .has_value());
static_assert(skippy::PositionRange::between(*skippy::TokenPosition::parse(4),
                                             *skippy::TokenPosition::parse(5))
                  .has_value());

// ---- S5: StateWireHeader layout pins ---------------------------------------

static_assert(skippy::kStateWireHeaderBytes == 16U);
static_assert(skippy::kStateWireSchemaVersion == 1U);
static_assert(skippy::kStateWireMagic[0] == std::byte{'S'});
static_assert(skippy::kStateWireMagic[3] == std::byte{'T'});