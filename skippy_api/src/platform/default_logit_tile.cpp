#include "logit_tile.h"

namespace skippy::platform {

// Compiled into skippy_core everywhere but Apple: Linux, Windows and the
// core-only bridge (SKIPPY_SYS_CORE_ONLY) all build this one. It forwards to
// the portable tiles until a vector exp backend is chosen and measured on
// those platforms (cards/PLATFORM.md, issue 2).
void fill_logit_tile(std::span<const float> values, TileShift shift, TileBuffers buffers) noexcept {
    fill_logit_tile_portable(values, shift, buffers);
}

} // namespace skippy::platform
