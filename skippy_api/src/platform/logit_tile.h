#ifndef SKIPPY_API_PLATFORM_LOGIT_TILE_H
#define SKIPPY_API_PLATFORM_LOGIT_TILE_H

// The platform seam of the logit tiles (logit_math.cpp): one header, one
// portable implementation that compiles everywhere, and one implementation
// per platform that CMake selects for skippy_core. No shared source carries
// an OS #ifdef; the selection lives in skippy_api/CMakeLists.txt, and what is
// still deferred to other platforms is recorded in cards/PLATFORM.md.

#include <span>

namespace skippy::platform {

/// One tile's shift: every logit becomes `max(value - row_max, shift_floor)`.
/// The floor keeps a masked (-infinity) logit from producing 0 * -inf = NaN.
struct TileShift {
    float row_max;
    float shift_floor;
};

/// One tile's outputs, each holding at least `values.size()` elements.
struct TileBuffers {
    std::span<float> shifted;
    std::span<float> exp;
};

/// Fills one tile: `shifted[i] = max(values[i] - shift.row_max,
/// shift.shift_floor)` then `exp[i] = std::exp(shifted[i])`, for every
/// element of `values`. The implementation is the build's selection
/// (apple_logit_tile.cpp under `if(APPLE)`, default_logit_tile.cpp otherwise).
void fill_logit_tile(std::span<const float> values, TileShift shift, TileBuffers buffers) noexcept;

/// The portable implementation, compiled on every OS: the reference the
/// platform implementations are held to, and the fallback they forward to.
void fill_logit_tile_portable(std::span<const float> values, TileShift shift,
                              TileBuffers buffers) noexcept;

} // namespace skippy::platform

#endif // SKIPPY_API_PLATFORM_LOGIT_TILE_H
