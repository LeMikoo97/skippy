#pragma once

#include <span>

namespace skippy::detail {

// L2-normalises `source` into `output` (up to `min(source.size(), output.size())`).
// The two spans may alias identically (in-place) or not at all; partial overlap
// is not supported. A zero vector is copied unchanged. No dependency on any native library.
void normalize_embedding(std::span<const float> source, std::span<float> output) noexcept;

} // namespace skippy::detail
