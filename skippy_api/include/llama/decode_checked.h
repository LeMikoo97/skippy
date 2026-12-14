#pragma once

// Checked llama_decode wrapper returning a closed status enum (S1 boundary guard).

#include "llama.h"

#include <cstdint>
#include <expected>
#include <string_view>

namespace skippy::llama {

enum class DecodeStatus : std::uint8_t {
    Ok,
    KvSlotExhausted,
    Aborted,
    Failed,
};

[[nodiscard]] constexpr DecodeStatus classify_decode_status(std::int32_t rc) noexcept {
    if (rc == 0) return DecodeStatus::Ok;
    if (rc == 1) return DecodeStatus::KvSlotExhausted;
    if (rc == 2) return DecodeStatus::Aborted;
    return DecodeStatus::Failed;
}

[[nodiscard]] constexpr std::string_view describe_decode_status(DecodeStatus status) noexcept {
    switch (status) {
    case DecodeStatus::Ok: return "ok";
    case DecodeStatus::KvSlotExhausted: return "KV cache slot exhausted during decode";
    case DecodeStatus::Aborted: return "decode aborted";
    case DecodeStatus::Failed: return "native decode failed";
    }
    return "native decode failed";
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context pointer at C ABI
[[nodiscard]] inline std::expected<void, DecodeStatus> decode_checked(llama_context* ctx,
                                                                      llama_batch& batch) noexcept {
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    const std::int32_t rc = llama_decode(ctx, batch);
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif
    const DecodeStatus status = classify_decode_status(rc);
    if (status != DecodeStatus::Ok) {
        return std::unexpected(status);
    }
    return {};
}

} // namespace skippy::llama
