#pragma once

#include <cstdint>

extern "C" {

typedef struct SkippySysRuntimeEventV1 {
    std::uint32_t abi_version;
    std::uint32_t struct_size;
    std::uint32_t category;
    std::uint32_t kind;
    std::uint32_t emitter;
    std::uint32_t reserved0;
    std::uint64_t sequence;
    std::uint64_t timestamp_mono_ns;
    std::uint64_t model_id;
    std::uint64_t stage_id;
    std::uint64_t session_id;
    std::uint64_t progress_current;
    std::uint64_t progress_total;
    std::uint32_t progress_unit;
    std::uint32_t failure_code;
    std::int32_t status;
    std::uint32_t reserved1;
    const char* detail_ptr;
    std::uint64_t detail_len;
    std::uint64_t numeric_summary_0;
    std::uint64_t numeric_summary_1;
    std::uint64_t numeric_summary_2;
    std::uint64_t numeric_summary_3;
} SkippySysRuntimeEventV1;

// NOLINTBEGIN(skippy-no-raw-pointer): C FFI callback and opaque user_data contract with Rust
typedef void (*SkippySysRuntimeEventCallback)(void* user_data,
                                              const SkippySysRuntimeEventV1* event);
// NOLINTEND(skippy-no-raw-pointer)

} // extern "C"

namespace skippy::ffi {

// NOLINTBEGIN(skippy-no-raw-pointer): C FFI reporter view borrowed for the duration of open()
struct BorrowedRuntimeEventReporter {
    SkippySysRuntimeEventCallback callback;
    void* user_data;
};
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::ffi
