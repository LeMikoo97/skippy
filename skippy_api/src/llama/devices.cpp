#include "llama/devices.h"

#include "ggml-backend.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

/// Says nothing: a device query is silent, as the staged runtime's was.
// NOLINTNEXTLINE(skippy-no-raw-pointer): llama_log_set requires ggml_log_callback C ABI signature
void silent_log_callback(enum ggml_log_level /*level*/, const char* /*text*/, void* /*user_data*/) {
}

/// `llama_backend_init()`, and `ggml_backend_load_all()` when that registered
/// no backend: once per process, under whichever logger was installed before.
void load_backends_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_log_callback previous_callback = nullptr;
        // NOLINTNEXTLINE(skippy-no-raw-pointer): ggml's opaque log context, handed back unread
        void* previous_user_data = nullptr;
        llama_log_get(&previous_callback, &previous_user_data);

        llama_log_set(silent_log_callback, nullptr);
        llama_backend_init();
        if (ggml_backend_reg_count() == 0) {
            ggml_backend_load_all();
        }
        llama_log_set(previous_callback, previous_user_data);
    });
}

/// The native device type in the facade's words. One the facade does not
/// know - a newer ggml's - reads as an accelerator, as the staged runtime
/// read it.
constexpr BackendDeviceType device_type_of(enum ggml_backend_dev_type type) noexcept {
    switch (type) {
    case GGML_BACKEND_DEVICE_TYPE_CPU: return BackendDeviceType::Cpu;
    case GGML_BACKEND_DEVICE_TYPE_GPU: return BackendDeviceType::Gpu;
    case GGML_BACKEND_DEVICE_TYPE_IGPU: return BackendDeviceType::IntegratedGpu;
    case GGML_BACKEND_DEVICE_TYPE_ACCEL: return BackendDeviceType::Accelerator;
    case GGML_BACKEND_DEVICE_TYPE_META: return BackendDeviceType::Meta;
    }
    return BackendDeviceType::Accelerator;
}

constexpr std::uint64_t caps_of(const ggml_backend_dev_caps& caps) noexcept {
    std::uint64_t out = 0;
    if (caps.async) out |= std::to_underlying(BackendDeviceCap::Async);
    if (caps.host_buffer) out |= std::to_underlying(BackendDeviceCap::HostBuffer);
    if (caps.buffer_from_host_ptr) out |= std::to_underlying(BackendDeviceCap::BufferFromHostPtr);
    if (caps.events) out |= std::to_underlying(BackendDeviceCap::Events);
    return out;
}

/// A device's optional text: ggml leaves it null, or empty, when there is none.
// NOLINTNEXTLINE(skippy-no-raw-pointer): ggml hands a device's description and id out as C strings
std::optional<std::string> optional_text(const char* text) {
    return text == nullptr || text[0] == '\0' ? std::nullopt : std::optional<std::string>{text};
}

} // namespace

std::vector<BackendDeviceInfo> backend_devices() {
    load_backends_once();
    const std::size_t count = ggml_backend_dev_count();
    // One entry per backend ggml registered: a handful, and never a count a
    // file supplied.
    std::vector<BackendDeviceInfo> devices;
    devices.reserve(count);
    // NOLINTNEXTLINE(skippy-no-raw-loops): ggml's device table is index-based
    for (std::size_t index = 0; index < count; ++index) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(ggml_backend_dev_get(index), &props);
        if (props.name == nullptr) continue;
        devices.push_back(BackendDeviceInfo{
            .name = props.name,
            .description = optional_text(props.description),
            .device_id = optional_text(props.device_id),
            .memory_free = props.memory_free,
            .memory_total = props.memory_total,
            .device_type = device_type_of(props.type),
            .caps = caps_of(props.caps),
        });
    }
    return devices;
}

} // namespace skippy::llama
