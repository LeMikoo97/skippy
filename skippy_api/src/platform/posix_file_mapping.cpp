#include "file_mapping.h"
#include "skippy/narrow.h"

#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <filesystem>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace skippy::platform {
namespace {

struct FdGuard {
    int fd = -1;
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
    explicit FdGuard(int handle) noexcept : fd(handle) {}
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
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
        ::munmap(data_, size_);
        data_ = nullptr;
    }
    size_ = 0;
    valid_ = false;
}

bool FileMapping::open(const std::filesystem::path& path) noexcept {
    reset();
    if (path.empty()) return false;

    int raw_fd = -1;
    // NOLINTNEXTLINE(skippy-no-raw-loops): POSIX open() EINTR retry loop
    do {
        raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (raw_fd < 0 && errno == EINTR);
    const FdGuard fd{raw_fd};
    if (fd.fd < 0) return false;

    struct stat status{};
    if (::fstat(fd.fd, &status) != 0) return false;
    if (!S_ISREG(status.st_mode)) return false;
    if (status.st_size < 0) return false;
    if (status.st_size == 0) {
        // A zero-byte file opened and statted fine: it maps nothing and is
        // valid, so an empty file digests as the empty digest rather than
        // failing as unmappable.
        valid_ = true;
        return true;
    }

    const auto mapped_size = skippy::narrow<std::size_t>(status.st_size);
    if (!mapped_size) return false;

    data_ = ::mmap(nullptr, *mapped_size, PROT_READ, MAP_PRIVATE, fd.fd, 0);
    if (data_ == MAP_FAILED) {
        data_ = nullptr;
        return false;
    }
    size_ = *mapped_size;
    valid_ = true;
    return true;
}

} // namespace skippy::platform
