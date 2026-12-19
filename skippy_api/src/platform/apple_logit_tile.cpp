#include "logit_tile.h"

// Compiled into skippy_core only under `if(APPLE)` in CMakeLists.txt; this
// file needs no OS guard of its own because the build never selects it elsewhere.

#include <Accelerate/Accelerate.h>

namespace skippy::platform {

// The float32 shift is the precision floor: ~1.5e-6 against the double
// reference in the adversarial worst case (opposite-sign cancellation over
// 256k logits); standard and peaked rows stay below 1e-6.
void fill_logit_tile(std::span<const float> values, TileShift shift, TileBuffers buffers) noexcept {
    const float neg_max = -shift.row_max;
    const auto count = static_cast<vDSP_Length>(values.size()); // bounded by: the caller's tile
    vDSP_vsadd(values.data(), 1, &neg_max, buffers.shifted.data(), 1, count);
    vDSP_vthr(buffers.shifted.data(), 1, &shift.shift_floor, buffers.shifted.data(), 1, count);
    const auto count_i32 = static_cast<int>(count); // bounded by: the caller's tile
    vvexpf(buffers.exp.data(), buffers.shifted.data(), &count_i32);
}

} // namespace skippy::platform
