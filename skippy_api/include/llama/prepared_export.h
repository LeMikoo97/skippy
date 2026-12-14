#ifndef SKIPPY_API_LLAMA_PREPARED_EXPORT_H
#define SKIPPY_API_LLAMA_PREPARED_EXPORT_H

/// A stage's export, prepared once and reused across calls: the frame buffer
/// (`skippy::ExportBuffer`, llama-free) plus the descriptor the native call
/// fills in for it.
///
/// The frame a stage produces is sized by the stage's own geometry, so the
/// buffer can be owned by the stage and never reallocated after the first call.
/// This is the façade-side half of a prepared activation token: the native
/// prefill still maps the parts into its own buffers, but we stop allocating a
/// fresh frame per boundary and stop rebuilding a descriptor per call.

#include "export_buffer.h"

#include "llama-stage.h"

#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace skippy::llama {

class PreparedExport {
public:
    PreparedExport() = default;
    /// The descriptor moves with the frame; the source is left as constructed,
    /// so a reused export never reports a frame it handed over.
    PreparedExport(PreparedExport&& other) noexcept
        : desc(std::exchange(other.desc, llama_activation_frame_desc{})),
          frame_(std::move(other.frame_)) {}
    PreparedExport& operator=(PreparedExport&& other) noexcept {
        frame_ = std::move(other.frame_);
        desc = std::exchange(other.desc, llama_activation_frame_desc{});
        return *this;
    }
    PreparedExport(const PreparedExport&) = delete;
    PreparedExport& operator=(const PreparedExport&) = delete;

    [[nodiscard]] std::span<std::byte> reserve(std::size_t needed) {
        return frame_.reserve(needed);
    }
    /// View into `frame_`, as last written by the native call.
    [[nodiscard]] std::span<const std::byte> written() const noexcept { return frame_.written(); }
    void set_written(std::size_t size) noexcept { frame_.set_written(size); }
    [[nodiscard]] std::size_t capacity() const noexcept { return frame_.capacity(); }

    /// Descriptor shaped for this stage's export; written by the native call.
    llama_activation_frame_desc desc{};

private:
    ExportBuffer frame_;
};

// Pins (TYPE-RULES.md 3.4): an owner whose move stays nothrow.
static_assert(!std::is_copy_constructible_v<PreparedExport>);
static_assert(std::is_nothrow_move_constructible_v<PreparedExport>);
static_assert(std::is_nothrow_move_assignable_v<PreparedExport>);
static_assert(std::is_nothrow_destructible_v<PreparedExport>);

} // namespace skippy::llama

#endif // SKIPPY_API_LLAMA_PREPARED_EXPORT_H
