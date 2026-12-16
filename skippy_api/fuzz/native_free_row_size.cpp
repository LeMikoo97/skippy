// The parser only needs the byte-size seam; ggml's real implementation is
// linked into the llama side and exercised by the probes. This F32-flavoured
// mirror of its contract - same rank bounds, same rejection of negative
// extents and wrapping byte totals - keeps the native-free targets (tests and
// fuzzers) pinned to the parser's typed-error path. One stub, not two.
#include "llama/model_inventory.h"
#include "skippy/narrow.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace skippy::probe {

std::optional<std::uint64_t> row_size_bytes(std::uint32_t /*type*/,
                                            const std::array<std::int64_t, 4>& dimensions,
                                            std::uint32_t rank) {
    if (rank == 0U || rank > 4U) return std::nullopt;
    std::uint64_t bytes = 4; // F32 row element
    for (const std::int64_t dimension : std::span{dimensions}.first(rank)) {
        const auto extent = skippy::narrow<std::uint64_t>(dimension);
        if (!extent) return std::nullopt;
        if (*extent != 0U && bytes > std::numeric_limits<std::uint64_t>::max() / *extent) {
            return std::nullopt;
        }
        bytes *= *extent;
    }
    return bytes;
}

} // namespace skippy::probe
