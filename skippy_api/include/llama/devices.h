#ifndef SKIPPY_API_LLAMA_DEVICES_H
#define SKIPPY_API_LLAMA_DEVICES_H

// Backend device discovery: which ggml devices the process can run on.
//
// Ownership:
//   backend_devices()  owns the vector it returns and copies every name and
//                      id out of ggml; nothing is borrowed from a backend
//
// The first call initialises the backends once per process, silently, the way
// the staged runtime's `skippy_backend_device_*` entry points did: ggml's
// logger is swapped for a silent one around the load and restored afterwards.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace skippy::llama {

enum class BackendDeviceType : std::uint8_t {
    Cpu = 0,
    Gpu = 1,
    IntegratedGpu = 2,
    Accelerator = 3,
    Meta = 4,
};

/// What a device can do, one bit each, in the native order.
enum class BackendDeviceCap : std::uint64_t {
    Async = 1ULL << 0U,
    HostBuffer = 1ULL << 1U,
    BufferFromHostPtr = 1ULL << 2U,
    Events = 1ULL << 3U,
};

/// One ggml backend device.
struct BackendDeviceInfo {
    std::string name;
    /// Absent when the backend describes no hardware behind the name.
    std::optional<std::string> description;
    /// The backend's own id, such as a PCI bus address; absent when unknown.
    std::optional<std::string> device_id;
    std::uint64_t memory_free = 0;
    std::uint64_t memory_total = 0;
    BackendDeviceType device_type = BackendDeviceType::Cpu;
    /// `BackendDeviceCap` bits.
    std::uint64_t caps = 0;
};

/// Every backend device the process can run on, in ggml's order. A device
/// ggml names with a null pointer is left out.
[[nodiscard]] std::vector<BackendDeviceInfo> backend_devices();

} // namespace skippy::llama

#endif // SKIPPY_API_LLAMA_DEVICES_H
