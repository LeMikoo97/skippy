#ifndef SKIPPY_API_PLATFORM_FILE_MAPPING_H
#define SKIPPY_API_PLATFORM_FILE_MAPPING_H

// The platform seam for read-only whole-file mapping (include/llama/model_inventory.h):
// one header and one implementation per OS selected by CMake for skippy_core.
// No shared source carries an OS #ifdef; selection lives in skippy_api/CMakeLists.txt.

#include <cstddef>
#include <filesystem>
#include <span>
#include <utility>

namespace skippy::platform {

/// Owns a read-only mapping of the whole file. Only the pages the parser
/// touches fault in, so mapping a multi-gigabyte shard costs the header.
/// A zero-byte regular file is valid (`valid() && size() == 0 && bytes().empty()`),
/// whereas directories, non-regular files, and missing paths stay invalid.
class FileMapping {
public:
    FileMapping() = default;
    explicit FileMapping(const std::filesystem::path& path) noexcept { open(path); }
    ~FileMapping();

    FileMapping(const FileMapping&) = delete;
    FileMapping& operator=(const FileMapping&) = delete;
    FileMapping(FileMapping&& other) noexcept;
    FileMapping& operator=(FileMapping&& other) noexcept;

    bool open(const std::filesystem::path& path) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): read-only mapped view base address
    [[nodiscard]] const std::byte* data() const noexcept {
        return static_cast<const std::byte*>(data_);
    }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
        if (data_ == nullptr || size_ == 0U) return {};
        return std::span<const std::byte>{static_cast<const std::byte*>(data_), size_};
    }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    void adopt(FileMapping& other) noexcept {
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, std::size_t{0});
        valid_ = std::exchange(other.valid_, false);
    }

    // NOLINTNEXTLINE(skippy-no-raw-pointer): OS file-mapping owning cell
    void* data_ = nullptr;
    std::size_t size_ = 0;
    bool valid_ = false;
};

} // namespace skippy::platform

#endif // SKIPPY_API_PLATFORM_FILE_MAPPING_H
