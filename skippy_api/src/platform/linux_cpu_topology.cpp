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

struct LinuxAffinity {
    cpu_set_t mask{};
    bool has_mask = false;
    std::uint32_t cpu_count = 0;
};

[[nodiscard]] LinuxAffinity read_linux_affinity() noexcept {
    LinuxAffinity affinity;
    CPU_ZERO(&affinity.mask);
    if (::sched_getaffinity(0, sizeof(affinity.mask), &affinity.mask) != 0) {
        return affinity;
    }
    affinity.has_mask = true;
    const int count = CPU_COUNT(&affinity.mask);
    if (count > 0) {
        affinity.cpu_count = static_cast<std::uint32_t>(count); // bounded by: count > 0
    }
    return affinity;
}

[[nodiscard]] bool cpu_in_affinity(const LinuxAffinity& affinity, std::uint32_t cpu_id) noexcept {
    if (!affinity.has_mask) return true;
    const std::optional<int> bit = narrow<int>(cpu_id);
    return bit.has_value() && *bit < CPU_SETSIZE && CPU_ISSET(*bit, &affinity.mask) != 0;
}

[[nodiscard]] std::string read_cpu_topology_key(const std::filesystem::path& cpu_dir) {
    if (std::string topology = read_trimmed_line(cpu_dir / "topology/thread_siblings");
        !topology.empty()) {
        return topology;
    }
    return read_trimmed_line(cpu_dir / "topology/core_cpus");
}

[[nodiscard]] std::optional<std::int32_t>
count_sysfs_physical_cores(const LinuxAffinity& affinity) {
    std::error_code ec;
    std::filesystem::directory_iterator iter("/sys/devices/system/cpu", ec);
    if (ec) return std::nullopt;

    std::unordered_set<std::string> siblings;
    std::ranges::for_each(std::ranges::subrange(iter, std::filesystem::directory_iterator{}),
                          [&](const std::filesystem::directory_entry& entry) {
                              const std::optional<std::uint32_t> cpu_id =
                                  parse_cpu_directory_id(entry.path().filename().string());
                              if (!cpu_id.has_value() || !cpu_in_affinity(affinity, *cpu_id))
                                  return;
                              if (std::string topology = read_cpu_topology_key(entry.path());
                                  !topology.empty()) {
                                  siblings.insert(std::move(topology));
                              }
                          });
    if (siblings.empty()) return std::nullopt;
    return narrow<std::int32_t>(siblings.size()).value_or(std::numeric_limits<std::int32_t>::max());
}

[[nodiscard]] std::optional<std::int32_t> query_linux_physical_cores() {
    const LinuxAffinity affinity = read_linux_affinity();
    if (const auto sysfs_cores = count_sysfs_physical_cores(affinity); sysfs_cores.has_value()) {
        return sysfs_cores;
    }
    if (affinity.cpu_count > 0U) {
        return resolve_fallback_thread_count(affinity.cpu_count);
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
        return resolve_fallback_thread_count(std::thread::hardware_concurrency());
    }
    return resolve_fallback_thread_count(std::thread::hardware_concurrency());
}

} // namespace skippy::platform
