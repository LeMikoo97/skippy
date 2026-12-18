#include "cpu_topology.h"
#include "model_load_config.h"

#include <cstdint>
#include <thread>

namespace skippy::platform {

std::int32_t physical_core_count() noexcept {
    return resolve_fallback_thread_count(std::thread::hardware_concurrency());
}

} // namespace skippy::platform
