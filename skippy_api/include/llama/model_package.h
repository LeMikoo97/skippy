#pragma once

// Native GGUF package inspection and part composition backed by ggml's public
// GGUF C API (`gguf.h` / `ggml.h`).
//
// Ownership:
//   GgufContextPtr    move-only owner of `gguf_context` (`gguf_free`)
//   GgmlContextPtr    move-only owner of `ggml_context` (`ggml_free`)
//   ModelPackageInfo  move-only owner of its `gguf_context` and parsed tensor
//                     metadata; `tensors()` returns a borrowed span into owned storage
//
// Threading: `ModelPackageInfo` is *immutable after construction* (`Send + Sync`
// in Rust). `write_gguf_metadata_from_parts` and `write_gguf_from_parts` own
// all file handles per call and share no mutable state.

#include "../model_package.h"
#include "skippy/poison.h"

#include <cstddef>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

struct ggml_context;
struct gguf_context;

namespace skippy::llama {

struct GgufContextDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): std::unique_ptr hands its deleter the pointer it owns
    void operator()(gguf_context* ctx) const noexcept;
};

struct GgmlContextDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): std::unique_ptr hands its deleter the pointer it owns
    void operator()(ggml_context* ctx) const noexcept;
};

using GgufContextPtr = std::unique_ptr<gguf_context, GgufContextDeleter>;
using GgmlContextPtr = std::unique_ptr<ggml_context, GgmlContextDeleter>;

class ModelPackageInfo {
public:
    [[nodiscard]] static std::expected<ModelPackageInfo, PackageFailure>
    open(const std::filesystem::path& path);

    ModelPackageInfo(const ModelPackageInfo&) = delete;
    ModelPackageInfo& operator=(const ModelPackageInfo&) = delete;
    ModelPackageInfo(ModelPackageInfo&&) noexcept;
    ModelPackageInfo& operator=(ModelPackageInfo&&) noexcept;
    ~ModelPackageInfo();

    [[nodiscard]] std::size_t tensor_count() const noexcept;
    [[nodiscard]] std::expected<PackageTensorInfo, PackageFailure>
    tensor_at(std::size_t index) const;

    /// View into owned tensor metadata; invalidates when this `ModelPackageInfo` is destroyed.
    [[nodiscard]] std::span<const PackageTensorInfo> tensors() const& noexcept;
    void tensors() const&& SKIPPY_DELETE(
        "ModelPackageInfo::tensors borrows the package info; name the owner first");

private:
    ModelPackageInfo(GgufContextPtr ctx, std::vector<PackageTensorInfo> tensors) noexcept;

    // Owning GGUF context declared before parsed tensor metadata.
    GgufContextPtr ctx_;
    std::vector<PackageTensorInfo> tensors_;
};

static_assert(std::is_nothrow_move_constructible_v<ModelPackageInfo>);
static_assert(std::is_nothrow_move_assignable_v<ModelPackageInfo>);
static_assert(!std::is_copy_constructible_v<ModelPackageInfo>);
static_assert(!std::is_copy_assignable_v<ModelPackageInfo>);
static_assert(std::is_nothrow_destructible_v<ModelPackageInfo>);

/// Writes a metadata-only GGUF package referencing tensors across `input_paths`.
[[nodiscard]] std::expected<void, PackageFailure>
write_gguf_metadata_from_parts(std::span<const std::filesystem::path> input_paths,
                               const std::filesystem::path& output_path);

/// Materializes tensors from `input_paths` into one GGUF at `output_path`.
/// When `consume_inputs` is true, unlinks each source part once its last
/// selected tensor has been copied.
[[nodiscard]] std::expected<void, PackageFailure>
write_gguf_from_parts(std::span<const std::filesystem::path> input_paths,
                      const std::filesystem::path& output_path, bool consume_inputs);

} // namespace skippy::llama
