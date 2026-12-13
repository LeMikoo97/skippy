#include "cpu_topology.h"
#include "model_load_config.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <ranges>
#include <sched.h>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>

namespace skippy::platform {
namespace {

[[nodiscard]] std::optional<std::uint32_t> parse_cpu_directory_id(std::string_view name) noexcept {
    if (!name.starts_with("cpu")) return std::nullopt;
    const std::string_view suffix = name.substr(3);
    if (suffix.empty()) return std::nullopt;
    const bool all_digits = std::ranges::all_of(
        suffix, [](unsigned char ch) noexcept { return std::isdigit(ch) != 0; });
    if (!all_digits) return std::nullopt;
    std::uint32_t cpu_id = 0;
    const auto [ptr, ec] = std::from_chars(suffix.data(), suffix.data() + suffix.size(), cpu_id);
    if (ec != std::errc{} || ptr != suffix.data() + suffix.size()) return std::nullopt;
    return cpu_id;
}

[[nodiscard]] std::string read_trimmed_line(const std::filesystem::path& file_path) {
    std::ifstream stream(file_path);
    if (!stream.is_open()) return {};
    std::string line;
    if (!std::getline(stream, line)) return {};
    const auto last_non_ws =
        std::ranges::find_if(line | std::views::reverse,
                             [](unsigned char ch) noexcept { return std::isspace(ch) == 0; });
    line.erase(last_non_ws.base(), line.end());
    return line;
}

[[nodiscard]] std::optional<std::int32_t> query_linux_physical_cores() {
    cpu_set_t mask{};
    CPU_ZERO(&mask);
    const bool has_affinity = ::sched_getaffinity(0, sizeof(mask), &mask) == 0;
    std::uint32_t affinity_cpus = 0;
    if (has_affinity) {
        const int count = CPU_COUNT(&mask);
        if (count > 0) affinity_cpus = static_cast<std::uint32_t>(count); // bounded by: count > 0
    }

    std::error_code ec;
    std::filesystem::directory_iterator iter("/sys/devices/system/cpu", ec);
    if (!ec) {
        std::unordered_set<std::string> siblings;
        std::ranges::for_each(
            std::ranges::subrange(iter, std::filesystem::directory_iterator{}),
            [&](const std::filesystem::directory_entry& entry) {
                const std::string filename = entry.path().filename().string();
                const std::optional<std::uint32_t> cpu_id = parse_cpu_directory_id(filename);
                if (!cpu_id.has_value()) return;
                if (has_affinity) {
                    const std::optional<int> bit = narrow<int>(*cpu_id);
                    if (!bit.has_value() || *bit >= CPU_SETSIZE || CPU_ISSET(*bit, &mask) == 0) {
                        return;
                    }
                }
                std::string topology = read_trimmed_line(entry.path() / "topology/thread_siblings");
                if (topology.empty()) {
                    topology = read_trimmed_line(entry.path() / "topology/core_cpus");
                }
                if (!topology.empty()) siblings.insert(std::move(topology));
            });
        if (!siblings.empty()) {
            return narrow<std::int32_t>(siblings.size())
                .value_or(std::numeric_limits<std::int32_t>::max());
        }
    }

    if (affinity_cpus > 0U) {
        return resolve_fallback_thread_count(affinity_cpus);
    }
    return std::nullopt;
}

} // namespace

std::int32_t physical_core_count() noexcept {
    try {
        if (const auto detected = query_linux_physical_cores(); detected.has_value()) {
            return *detected;
        }
    } catch (...) {
        // Fall through to the portable hardware_concurrency fallback on OOM or filesystem error.
    }
    return resolve_fallback_thread_count(std::thread::hardware_concurrency());
}

} // namespace skippy::platform
