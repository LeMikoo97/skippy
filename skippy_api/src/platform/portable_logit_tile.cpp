#include "logit_tile.h"

#include <algorithm>
#include <cmath>
#include <ranges>

namespace skippy::platform {

// Pure C++23, on every OS: two passes over one L1-resident tile, each a
// ranges::transform the vectoriser may or may not pack. This is the oracle
// the platform implementations answer to (logit_math_test holds both to the
// double reference) and the fallback the default build forwards to.
void fill_logit_tile_portable(std::span<const float> values, TileShift shift,
                              TileBuffers buffers) noexcept {
    std::ranges::transform(values, buffers.shifted.begin(), [shift](float value) {
        return std::max(value - shift.row_max, shift.shift_floor);
    });
    const std::span<const float> shifted = buffers.shifted.first(values.size());
    std::ranges::transform(shifted, buffers.exp.begin(),
                           [](float value) { return std::exp(value); });
}

} // namespace skippy::platform
