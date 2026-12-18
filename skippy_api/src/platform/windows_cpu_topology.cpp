#include "cpu_topology.h"
#include "model_load_config.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <ranges>
#include <thread>
#include <vector>
#include <windows.h>

namespace skippy::platform {
namespace {

[[nodiscard]] std::optional<std::int32_t> query_windows_physical_cores() {
    DWORD buffer_bytes = 0;
    (void)::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_bytes);
    if (::GetLastError() != ERROR_INSUFFICIENT_BUFFER || buffer_bytes == 0U) {
        return std::nullopt;
    }

    std::vector<std::byte> buffer(static_cast<std::size_t>(buffer_bytes));
    if (::GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),
            &buffer_bytes) == FALSE) {
        return std::nullopt;
    }

    const std::size_t valid_bytes = std::min(static_cast<std::size_t>(buffer_bytes), buffer.size());
    constexpr std::size_t kMinHeaderBytes =
        offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    std::size_t offset = 0;
    std::uint32_t core_count = 0;

    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, valid_bytes), [&](std::size_t) noexcept {
            if (offset + kMinHeaderBytes > valid_bytes) return true;
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX record{};
            std::memcpy(&record, buffer.data() + offset,
                        std::min(sizeof(record), valid_bytes - offset));
            if (record.Size < kMinHeaderBytes || record.Size > valid_bytes - offset) return true;
            if (record.Relationship == RelationProcessorCore) ++core_count;
            offset += static_cast<std::size_t>(record.Size);
            return offset >= valid_bytes;
        });

    if (core_count == 0U) return std::nullopt;
    return narrow<std::int32_t>(core_count).value_or(std::numeric_limits<std::int32_t>::max());
}

} // namespace

std::int32_t physical_core_count() noexcept {
    try {
        if (const auto detected = query_windows_physical_cores(); detected.has_value()) {
            return *detected;
        }
    } catch (...) {
        return resolve_fallback_thread_count(std::thread::hardware_concurrency());
    }
    return resolve_fallback_thread_count(std::thread::hardware_concurrency());
}

} // namespace skippy::platform
