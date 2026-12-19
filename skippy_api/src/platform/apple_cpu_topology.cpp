#include "cpu_topology.h"
#include "model_load_config.h"

#include <cstddef>
#include <cstdint>
#include <sys/sysctl.h>
#include <thread>

namespace skippy::platform {

std::int32_t physical_core_count() noexcept {
    std::int32_t physical_cores = 0;
    std::size_t length = sizeof(physical_cores);
    if (::sysctlbyname("hw.perflevel0.physicalcpu", &physical_cores, &length, nullptr, 0) == 0 &&
        physical_cores > 0) {
        return physical_cores;
    }
    length = sizeof(physical_cores);
    if (::sysctlbyname("hw.physicalcpu", &physical_cores, &length, nullptr, 0) == 0 &&
        physical_cores > 0) {
        return physical_cores;
    }
    return resolve_fallback_thread_count(std::thread::hardware_concurrency());
}

} // namespace skippy::platform
