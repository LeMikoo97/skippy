#pragma once

// A stage's export frame buffer: reserved once and reused across calls, so
// the frame a stage produces is never reallocated after the first call.
// The buffer owns its bytes; `written()` is a view into them. Nothing here
// depends on llama.cpp.

#include <algorithm>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace skippy {

class ExportBuffer {
public:
    ExportBuffer() = default;
    /// The frame moves with the buffer; the source is left as it was
    /// constructed, never as a count over storage it no longer owns.
    ExportBuffer(ExportBuffer&& other) noexcept
        : buffer_(std::move(other.buffer_)),
          written_(std::exchange(other.written_, std::size_t{0})) {}
    ExportBuffer& operator=(ExportBuffer&& other) noexcept {
        buffer_ = std::move(other.buffer_);
        written_ = std::exchange(other.written_, std::size_t{0});
        return *this;
    }
    ExportBuffer(const ExportBuffer&) = delete;
    ExportBuffer& operator=(const ExportBuffer&) = delete;

    /// Grows the buffer to `needed` and returns all of it. Capacity is never
    /// released, so a repeated call with the same size performs no allocation.
    [[nodiscard]] std::span<std::byte> reserve(std::size_t needed) {
        if (buffer_.size() < needed) buffer_.resize(needed);
        return std::span<std::byte>{buffer_};
    }

    /// The frame as last produced, trimmed to what the native call reported
    /// and to the buffer: never a span that outruns its storage.
    [[nodiscard]] std::span<const std::byte> written() const noexcept {
        return std::span<const std::byte>{buffer_.data(), std::min(written_, buffer_.size())};
    }

    /// Reports the frame size written by the native call, clamped to the
    /// buffer: a lying descriptor yields a short frame, never a span that
    /// outruns its storage.
    void set_written(std::size_t size) noexcept { written_ = std::min(size, buffer_.size()); }
    [[nodiscard]] std::size_t capacity() const noexcept { return buffer_.size(); }

private:
    std::vector<std::byte> buffer_;
    std::size_t written_ = 0;
};

} // namespace skippy
