#ifndef SKIPPY_API_PLATFORM_CPU_TOPOLOGY_H
#define SKIPPY_API_PLATFORM_CPU_TOPOLOGY_H

// The platform seam for host CPU topology (model_load_config.cpp): one header
// and one implementation per OS selected by CMake for skippy_core. No shared
// source carries an OS #ifdef; selection lives in skippy_api/CMakeLists.txt.

#include <cstdint>

namespace skippy::platform {

/// Host physical CPU core count (performance cores on Apple Silicon) when the
/// OS topology query succeeds, falling back to
/// `resolve_fallback_thread_count(std::thread::hardware_concurrency())`. Always
/// positive (`>= 1`).
[[nodiscard]] std::int32_t physical_core_count() noexcept;

} // namespace skippy::platform

#endif // SKIPPY_API_PLATFORM_CPU_TOPOLOGY_H
