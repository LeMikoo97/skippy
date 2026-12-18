#include "file_mapping.h"
#include "skippy/narrow.h"

#include <cstddef>
#include <filesystem>
#include <windows.h>

namespace skippy::platform {
namespace {

struct HandleGuard {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): Win32 HANDLE owning cell
    HANDLE handle = nullptr;
    ~HandleGuard() {
        if (handle != nullptr && handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(handle);
        }
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): Win32 HANDLE parameter
    explicit HandleGuard(HANDLE h) noexcept : handle(h) {}
    HandleGuard(const HandleGuard&) = delete;
    HandleGuard& operator=(const HandleGuard&) = delete;
    [[nodiscard]] bool valid() const noexcept {
        return handle != nullptr && handle != INVALID_HANDLE_VALUE;
    }
};

} // namespace

FileMapping::~FileMapping() { reset(); }

FileMapping::FileMapping(FileMapping&& other) noexcept { adopt(other); }

FileMapping& FileMapping::operator=(FileMapping&& other) noexcept {
    if (this != &other) {
        reset();
        adopt(other);
    }
    return *this;
}

void FileMapping::reset() noexcept {
    if (data_ != nullptr) {
        ::UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    size_ = 0;
    valid_ = false;
}

bool FileMapping::open(const std::filesystem::path& path) noexcept {
    reset();
    if (path.empty()) return false;

    // Deliberately omit FILE_FLAG_BACKUP_SEMANTICS so opening a directory fails.
    const HandleGuard file{::CreateFileW(path.c_str(), GENERIC_READ,
                                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)};
    if (!file.valid()) return false;
    if (::GetFileType(file.handle) != FILE_TYPE_DISK) return false;

    FILE_STANDARD_INFO info{};
    if (::GetFileInformationByHandleEx(file.handle, FileStandardInfo, &info, sizeof(info)) ==
        FALSE) {
        return false;
    }
    if (info.Directory != FALSE) return false;
    if (info.EndOfFile.QuadPart < 0) return false;
    if (info.EndOfFile.QuadPart == 0) {
        // CreateFileMappingW fails with ERROR_FILE_INVALID on a 0-byte file;
        // an empty regular file is valid with an empty span.
        valid_ = true;
        return true;
    }

    const auto mapped_size = skippy::narrow<std::size_t>(info.EndOfFile.QuadPart);
    if (!mapped_size) return false;

    const HandleGuard mapping{
        ::CreateFileMappingW(file.handle, nullptr, PAGE_READONLY, 0, 0, nullptr)};
    if (!mapping.valid()) return false;

    data_ = ::MapViewOfFile(mapping.handle, FILE_MAP_READ, 0, 0, 0);
    if (data_ == nullptr) return false;

    size_ = *mapped_size;
    valid_ = true;
    return true;
}

} // namespace skippy::platform
