#include "llama/model_package.h"

#include "ggml.h"
#include "gguf.h"
#include "range_collect.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace skippy::llama {

static_assert(sizeof(std::streamoff) >= 8, "64-bit streamoff required for >4 GiB GGUF parts");
static_assert(sizeof(std::size_t) >= 8, "64-bit size_t required for >4 GiB GGUF parts");

// NOLINTNEXTLINE(skippy-no-raw-pointer): deleter implementation frees the owned gguf_context
void GgufContextDeleter::operator()(gguf_context* ctx) const noexcept { gguf_free(ctx); }

// NOLINTNEXTLINE(skippy-no-raw-pointer): deleter implementation frees the owned ggml_context
void GgmlContextDeleter::operator()(ggml_context* ctx) const noexcept { ggml_free(ctx); }

namespace {

constexpr std::size_t kCopyChunkBytes = 1024ULL * 1024ULL;
constexpr std::size_t kTensorMemPadding = 1024ULL * 1024ULL;

[[nodiscard]] std::unexpected<PackageFailure> fail(PackageErrorCode code, std::string message) {
    return std::unexpected(PackageFailure{.code = code, .message = std::move(message)});
}

[[nodiscard]] std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    std::string out;
    out.reserve(u8.size());
    std::ranges::transform(u8, std::back_inserter(out),
                           [](char8_t ch) noexcept { return std::bit_cast<char>(ch); });
    return out;
}

struct ParsedTensorMeta {
    std::string name;
    ggml_type type = GGML_TYPE_COUNT;
    std::uint32_t raw_type = 0;
    std::array<std::int64_t, GGML_MAX_DIMS> ne{};
    std::uint64_t offset = 0;
    std::uint64_t byte_size = 0;
    std::uint64_t element_count = 0;
    std::optional<std::uint32_t> layer_index;
    PackageTensorRole role = PackageTensorRole::Unknown;
};

struct SourcePackage {
    std::filesystem::path path;
    GgufContextPtr ctx;
    std::uint64_t data_offset = 0;
    std::uint32_t alignment = 0;
    std::vector<ParsedTensorMeta> tensors;
};

struct SelectedTensor {
    std::size_t source_index = 0;
    std::uint32_t part_index = 0;
    std::size_t tensor_index = 0;
};

[[nodiscard]] std::optional<std::uint16_t> read_u16_kv(const gguf_context& ctx,
                                                       const std::string& key) noexcept {
    const std::int64_t index = gguf_find_key(&ctx, key.c_str());
    if (index < 0 || gguf_get_kv_type(&ctx, index) != GGUF_TYPE_UINT16) {
        return std::nullopt;
    }
    return gguf_get_val_u16(&ctx, index);
}

[[nodiscard]] std::expected<SourcePackage, PackageFailure>
open_source_package(const std::filesystem::path& path, const std::string& error_prefix) {
    if (path.empty()) {
        return fail(PackageErrorCode::InvalidArgument, "input path must not be empty");
    }
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        return fail(PackageErrorCode::ModelError, error_prefix + ": " + path_to_utf8(path));
    }

    const std::string utf8_path = path_to_utf8(path);
    const gguf_init_params params{.no_alloc = true, .ctx = nullptr};
    GgufContextPtr ctx{gguf_init_from_file(utf8_path.c_str(), params)};
    if (!ctx) {
        return fail(PackageErrorCode::ModelError, error_prefix + ": " + utf8_path);
    }

    const std::int64_t raw_tensor_count = gguf_get_n_tensors(ctx.get());
    const auto tensor_count = skippy::narrow<std::size_t>(raw_tensor_count);
    if (!tensor_count) {
        return fail(PackageErrorCode::ModelError, "GGUF reported negative tensor count");
    }

    const auto data_offset = skippy::narrow<std::uint64_t>(gguf_get_data_offset(ctx.get()));
    const auto alignment = skippy::narrow<std::uint32_t>(gguf_get_alignment(ctx.get()));
    if (!data_offset || !alignment) {
        return fail(PackageErrorCode::ModelError, "GGUF layout metadata exceeds supported bounds");
    }

    std::vector<ParsedTensorMeta> tensors;
    tensors.reserve(*tensor_count);

    for (const std::int64_t tensor_id : std::views::iota(std::int64_t{0}, raw_tensor_count)) {
        // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed C string owned by gguf_context
        const char* const raw_name = gguf_get_tensor_name(ctx.get(), tensor_id);
        if (raw_name == nullptr) {
            return fail(PackageErrorCode::ModelError, "GGUF tensor name is null");
        }
        const std::string_view name_view{raw_name};
        const ggml_type tensor_type = gguf_get_tensor_type(ctx.get(), tensor_id);
        const auto type_u32 = skippy::narrow<std::uint32_t>(std::to_underlying(tensor_type));
        const auto byte_size =
            skippy::narrow<std::uint64_t>(gguf_get_tensor_size(ctx.get(), tensor_id));
        const auto tensor_offset =
            skippy::narrow<std::uint64_t>(gguf_get_tensor_offset(ctx.get(), tensor_id));
        if (!type_u32 || !byte_size || !tensor_offset) {
            return fail(PackageErrorCode::ModelError,
                        "GGUF tensor attributes exceed supported bounds");
        }

        const std::span<const std::int64_t> raw_ne{gguf_get_tensor_ne(ctx.get(), tensor_id),
                                                   GGML_MAX_DIMS};
        std::array<std::int64_t, GGML_MAX_DIMS> dims{};
        std::ranges::copy(raw_ne, dims.begin());

        const auto layer_index = parse_package_layer_index(name_view);
        const auto role = classify_package_tensor_role(name_view, layer_index);
        const auto element_count = checked_package_element_count(dims);

        tensors.push_back(ParsedTensorMeta{
            .name = std::string{name_view},
            .type = tensor_type,
            .raw_type = *type_u32,
            .ne = dims,
            .offset = *tensor_offset,
            .byte_size = *byte_size,
            .element_count = element_count,
            .layer_index = layer_index,
            .role = role,
        });
    }

    return SourcePackage{
        .path = path,
        .ctx = std::move(ctx),
        .data_offset = *data_offset,
        .alignment = *alignment,
        .tensors = std::move(tensors),
    };
}

[[nodiscard]] bool validate_part_split_metadata(const gguf_context& ctx, std::size_t index,
                                                std::size_t part_count,
                                                bool& split_metadata_expected) {
    if (part_count <= 1) {
        return true;
    }
    const bool has_split_no = gguf_find_key(&ctx, "split.no") >= 0;
    const bool has_split_count = gguf_find_key(&ctx, "split.count") >= 0;
    if (has_split_no != has_split_count) {
        return false;
    }
    if (index == 0) {
        split_metadata_expected = has_split_no;
    } else if (has_split_no != split_metadata_expected) {
        return false;
    }
    if (!split_metadata_expected) {
        return true;
    }
    const auto split_no = read_u16_kv(ctx, "split.no");
    const auto split_count = read_u16_kv(ctx, "split.count");
    return split_no && split_count && std::cmp_equal(*split_no, index) &&
           std::cmp_equal(*split_count, part_count);
}

[[nodiscard]] std::expected<std::vector<SourcePackage>, PackageFailure>
open_source_parts(std::span<const std::filesystem::path> input_paths,
                  const std::filesystem::path& output_path, const std::string& open_error_prefix,
                  bool validate_splits) {
    if (input_paths.empty() || output_path.empty()) {
        return fail(PackageErrorCode::InvalidArgument, "input paths and output_path are required");
    }
    if (!skippy::narrow<std::uint32_t>(input_paths.size())) {
        return fail(PackageErrorCode::InvalidArgument, "input part count exceeds uint32");
    }

    std::vector<SourcePackage> sources;
    sources.reserve(input_paths.size());
    bool split_metadata_expected = false;

    for (const std::size_t index : std::views::iota(std::size_t{0}, input_paths.size())) {
        if (input_paths[index].empty()) {
            return fail(PackageErrorCode::InvalidArgument, "input path must not be empty");
        }
        auto opened = open_source_package(input_paths[index], open_error_prefix);
        if (!opened) {
            return std::unexpected(std::move(opened.error()));
        }
        if (validate_splits &&
            !validate_part_split_metadata(*opened->ctx, index, input_paths.size(),
                                          split_metadata_expected)) {
            return fail(PackageErrorCode::InvalidArgument,
                        "input paths must consistently omit split metadata or use exact "
                        "split.no order and split.count");
        }
        sources.push_back(std::move(*opened));
    }

    return sources;
}

[[nodiscard]] std::vector<SelectedTensor>
select_unique_tensors(std::span<const SourcePackage> sources) {
    std::vector<SelectedTensor> selected;
    std::set<std::string> seen_names;

    for (const std::size_t part_index : std::views::iota(std::size_t{0}, sources.size())) {
        const auto part_u32 = skippy::narrow<std::uint32_t>(part_index);
        if (!part_u32) {
            break;
        }
        const auto& source_tensors = sources[part_index].tensors;
        for (const std::size_t tensor_index :
             std::views::iota(std::size_t{0}, source_tensors.size())) {
            if (seen_names.insert(source_tensors[tensor_index].name).second) {
                selected.push_back(SelectedTensor{
                    .source_index = part_index,
                    .part_index = *part_u32,
                    .tensor_index = tensor_index,
                });
            }
        }
    }

    return selected;
}

void clear_split_metadata(gguf_context& ctx) noexcept {
    gguf_remove_key(&ctx, "split.no");
    gguf_remove_key(&ctx, "split.count");
    gguf_remove_key(&ctx, "split.tensors.count");
}

[[nodiscard]] std::expected<GgmlContextPtr, PackageFailure>
populate_output_tensors(gguf_context& out_ctx, std::span<const SourcePackage> sources,
                        std::span<const SelectedTensor> selected) {
    const auto slots = skippy::checked_add(selected.size(), std::size_t{1});
    const auto tensor_bytes =
        slots ? skippy::checked_mul(ggml_tensor_overhead(), *slots) : std::nullopt;
    const auto total_mem =
        tensor_bytes ? skippy::checked_add(*tensor_bytes, kTensorMemPadding) : std::nullopt;
    if (!total_mem) {
        return fail(PackageErrorCode::InternalError, "tensor metadata allocation size overflowed");
    }

    const ggml_init_params ggml_params{
        .mem_size = *total_mem,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    GgmlContextPtr ggml_ctx{ggml_init(ggml_params)};
    if (!ggml_ctx) {
        return fail(PackageErrorCode::InternalError, "failed to allocate tensor metadata context");
    }

    for (const SelectedTensor& item : selected) {
        const ParsedTensorMeta& meta = sources[item.source_index].tensors[item.tensor_index];
        // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed from ggml_ctx for ggml_set_name and gguf_add_tensor
        ggml_tensor* const tensor =
            ggml_new_tensor(ggml_ctx.get(), meta.type, GGML_MAX_DIMS, meta.ne.data());
        if (tensor == nullptr) {
            return fail(PackageErrorCode::InternalError,
                        "failed to allocate output tensor metadata");
        }
        ggml_set_name(tensor, meta.name.c_str());
        gguf_add_tensor(&out_ctx, tensor);
    }

    return ggml_ctx;
}

[[nodiscard]] std::expected<void, PackageFailure> copy_tensor_bytes(std::ifstream& input,
                                                                    std::ofstream& output,
                                                                    std::uint64_t byte_size,
                                                                    std::span<char> buffer) {
    if (byte_size == 0) {
        return {};
    }
    const std::uint64_t chunk_cap = buffer.size();
    const std::uint64_t total_chunks = ((byte_size - 1) / chunk_cap) + 1;

    const bool copied = std::ranges::all_of(
        std::views::iota(std::uint64_t{0}, total_chunks), [&](std::uint64_t chunk_index) {
            const std::uint64_t offset = chunk_index * chunk_cap;
            const std::uint64_t remaining = byte_size - offset;
            const auto chunk_size = skippy::narrow<std::size_t>(std::min(remaining, chunk_cap));
            const auto io_count =
                chunk_size ? skippy::narrow<std::streamsize>(*chunk_size) : std::nullopt;
            if (!io_count) {
                return false;
            }
            input.read(buffer.data(), *io_count);
            if (!input || input.gcount() != *io_count) {
                return false;
            }
            output.write(buffer.data(), *io_count);
            return static_cast<bool>(output);
        });

    if (!copied) {
        return fail(PackageErrorCode::IoError, "failed to copy selected GGUF tensor data");
    }
    return {};
}

[[nodiscard]] std::expected<void, PackageFailure>
copy_one_source_tensor(const SourcePackage& source, const ParsedTensorMeta& meta,
                       std::ofstream& output, std::size_t output_alignment, std::span<char> buffer,
                       std::span<const char> zeroes) {
    const auto absolute_offset = skippy::checked_add(source.data_offset, meta.offset);
    const auto seek_offset =
        absolute_offset ? skippy::narrow<std::streamoff>(*absolute_offset) : std::nullopt;
    if (!seek_offset) {
        return fail(PackageErrorCode::IoError, "tensor source offset overflowed streamoff");
    }

    std::ifstream input{source.path, std::ios::binary};
    if (!input) {
        return fail(PackageErrorCode::IoError, "failed to copy selected GGUF tensor data");
    }
    input.seekg(*seek_offset, std::ios::beg);
    if (!input) {
        return fail(PackageErrorCode::IoError, "failed to copy selected GGUF tensor data");
    }
    if (auto copied = copy_tensor_bytes(input, output, meta.byte_size, buffer); !copied) {
        return std::unexpected(std::move(copied.error()));
    }
    input.close();
    if (input.fail()) {
        return fail(PackageErrorCode::IoError, "failed to copy selected GGUF tensor data");
    }

    const auto size_sz = skippy::narrow<std::size_t>(meta.byte_size);
    if (!size_sz || *size_sz > std::numeric_limits<std::size_t>::max() - output_alignment) {
        return fail(PackageErrorCode::IoError, "tensor alignment padding overflowed size_t");
    }
    const std::size_t padding = package_align_up(*size_sz, output_alignment) - *size_sz;
    if (padding == 0) {
        return {};
    }
    const auto pad_count = skippy::narrow<std::streamsize>(padding);
    if (!pad_count) {
        return fail(PackageErrorCode::IoError, "alignment padding exceeded streamsize");
    }
    output.write(zeroes.data(), *pad_count);
    if (!output) {
        return fail(PackageErrorCode::IoError, "failed to copy selected GGUF tensor data");
    }
    return {};
}

[[nodiscard]] std::expected<void, PackageFailure> copy_source_tensors(
    std::span<const SourcePackage> sources, std::span<const SelectedTensor> selected,
    const std::filesystem::path& output_path, const gguf_context& out_ctx, bool consume_inputs) {
    const std::string output_utf8 = path_to_utf8(output_path);
    if (!gguf_write_to_file(&out_ctx, output_utf8.c_str(), true)) {
        return fail(PackageErrorCode::IoError, "failed to write output GGUF metadata");
    }

    std::ofstream output{output_path, std::ios::binary | std::ios::app};
    if (!output) {
        return fail(PackageErrorCode::IoError, "failed to open output GGUF for tensor copy");
    }

    const std::size_t output_alignment = gguf_get_alignment(&out_ctx);
    std::vector<char> buffer(kCopyChunkBytes);
    std::vector<char> zeroes(output_alignment, '\0');
    std::set<std::size_t> consumed;

    for (const std::size_t index : std::views::iota(std::size_t{0}, selected.size())) {
        const SelectedTensor& item = selected[index];
        const SourcePackage& source = sources[item.source_index];
        const ParsedTensorMeta& meta = source.tensors[item.tensor_index];

        if (auto copied =
                copy_one_source_tensor(source, meta, output, output_alignment, buffer, zeroes);
            !copied) {
            return std::unexpected(std::move(copied.error()));
        }

        if (consume_inputs) {
            const bool more_from_this_source = std::ranges::any_of(
                selected.subspan(index + 1), [&](const SelectedTensor& candidate) noexcept {
                    return candidate.source_index == item.source_index;
                });
            if (!more_from_this_source && consumed.insert(item.source_index).second) {
                std::error_code remove_ec;
                std::filesystem::remove(source.path, remove_ec);
            }
        }
    }

    output.flush();
    output.close();
    if (!output) {
        return fail(PackageErrorCode::IoError, "failed to copy selected GGUF tensor data");
    }

    return {};
}

} // namespace

ModelPackageInfo::ModelPackageInfo(GgufContextPtr ctx,
                                   std::vector<PackageTensorInfo> tensors) noexcept
    : ctx_(std::move(ctx)), tensors_(std::move(tensors)) {}

ModelPackageInfo::ModelPackageInfo(ModelPackageInfo&&) noexcept = default;
ModelPackageInfo& ModelPackageInfo::operator=(ModelPackageInfo&&) noexcept = default;
ModelPackageInfo::~ModelPackageInfo() = default;

std::expected<ModelPackageInfo, PackageFailure>
ModelPackageInfo::open(const std::filesystem::path& path) {
    if (path.empty()) {
        return fail(PackageErrorCode::InvalidArgument, "path is required");
    }
    auto source = open_source_package(path, "failed to open GGUF model metadata");
    if (!source) {
        return std::unexpected(std::move(source.error()));
    }

    auto infos =
        skippy::to_vector(source->tensors | std::views::transform([](const ParsedTensorMeta& meta) {
                              return PackageTensorInfo{
                                  .name = meta.name,
                                  .layer_index = meta.layer_index,
                                  .role = meta.role,
                                  .ggml_type = meta.raw_type,
                                  .byte_size = meta.byte_size,
                                  .element_count = meta.element_count,
                              };
                          }));

    return ModelPackageInfo{std::move(source->ctx), std::move(infos)};
}

std::size_t ModelPackageInfo::tensor_count() const noexcept { return tensors_.size(); }

std::expected<PackageTensorInfo, PackageFailure>
ModelPackageInfo::tensor_at(std::size_t index) const {
    if (index >= tensors_.size()) {
        return fail(PackageErrorCode::InvalidArgument, "tensor index is out of range");
    }
    return tensors_[index];
}

std::span<const PackageTensorInfo> ModelPackageInfo::tensors() const& noexcept { return tensors_; }

std::expected<void, PackageFailure>
write_gguf_metadata_from_parts(std::span<const std::filesystem::path> input_paths,
                               const std::filesystem::path& output_path) {
    auto sources =
        open_source_parts(input_paths, output_path, "failed to open GGUF metadata source", true);
    if (!sources) {
        return std::unexpected(std::move(sources.error()));
    }

    const auto part_count = skippy::narrow<std::uint32_t>(input_paths.size());
    if (!part_count) {
        return fail(PackageErrorCode::InvalidArgument, "input part count exceeds uint32");
    }

    const std::vector<SelectedTensor> selected = select_unique_tensors(*sources);

    GgufContextPtr out_ctx{gguf_init_empty()};
    if (!out_ctx) {
        return fail(PackageErrorCode::InternalError, "failed to allocate output GGUF context");
    }

    gguf_set_kv(out_ctx.get(), sources->front().ctx.get());
    clear_split_metadata(*out_ctx);
    gguf_remove_key(out_ctx.get(), "skippy.package.materialized");
    gguf_set_val_bool(out_ctx.get(), "skippy.package.metadata_only", true);
    gguf_set_val_u32(out_ctx.get(), "skippy.package.part_count", *part_count);
    gguf_set_val_u32(out_ctx.get(), "skippy.package.locator_schema", 1);

    std::vector<std::uint32_t> tensor_parts;
    std::vector<std::uint64_t> tensor_offsets;
    std::vector<std::uint64_t> tensor_sizes;
    std::vector<std::uint32_t> tensor_alignments;
    tensor_parts.reserve(selected.size());
    tensor_offsets.reserve(selected.size());
    tensor_sizes.reserve(selected.size());
    tensor_alignments.reserve(selected.size());

    for (const SelectedTensor& item : selected) {
        const SourcePackage& source = (*sources)[item.source_index];
        const ParsedTensorMeta& meta = source.tensors[item.tensor_index];
        const auto absolute_offset = skippy::checked_add(source.data_offset, meta.offset);
        if (!absolute_offset) {
            return fail(PackageErrorCode::ModelError, "tensor locator offset overflowed uint64");
        }
        tensor_parts.push_back(item.part_index);
        tensor_offsets.push_back(*absolute_offset);
        tensor_sizes.push_back(meta.byte_size);
        tensor_alignments.push_back(source.alignment);
    }

    gguf_set_arr_data(out_ctx.get(), "skippy.package.tensor_part", GGUF_TYPE_UINT32,
                      tensor_parts.data(), tensor_parts.size());
    gguf_set_arr_data(out_ctx.get(), "skippy.package.tensor_offset", GGUF_TYPE_UINT64,
                      tensor_offsets.data(), tensor_offsets.size());
    gguf_set_arr_data(out_ctx.get(), "skippy.package.tensor_size", GGUF_TYPE_UINT64,
                      tensor_sizes.data(), tensor_sizes.size());
    gguf_set_arr_data(out_ctx.get(), "skippy.package.tensor_alignment", GGUF_TYPE_UINT32,
                      tensor_alignments.data(), tensor_alignments.size());

    auto ggml_ctx = populate_output_tensors(*out_ctx, *sources, selected);
    if (!ggml_ctx) {
        return std::unexpected(std::move(ggml_ctx.error()));
    }

    const std::string output_utf8 = path_to_utf8(output_path);
    if (!gguf_write_to_file(out_ctx.get(), output_utf8.c_str(), true)) {
        return fail(PackageErrorCode::IoError, "failed to write metadata-only GGUF");
    }

    return {};
}

std::expected<void, PackageFailure>
write_gguf_from_parts(std::span<const std::filesystem::path> input_paths,
                      const std::filesystem::path& output_path, bool consume_inputs) {
    auto sources =
        open_source_parts(input_paths, output_path, "failed to open GGUF package part", false);
    if (!sources) {
        return std::unexpected(std::move(sources.error()));
    }

    const auto part_count = skippy::narrow<std::uint32_t>(input_paths.size());
    if (!part_count) {
        return fail(PackageErrorCode::InvalidArgument, "input part count exceeds uint32");
    }

    const std::vector<SelectedTensor> selected = select_unique_tensors(*sources);

    GgufContextPtr out_ctx{gguf_init_empty()};
    if (!out_ctx) {
        return fail(PackageErrorCode::InternalError, "failed to allocate output GGUF context");
    }

    gguf_set_kv(out_ctx.get(), sources->front().ctx.get());
    clear_split_metadata(*out_ctx);
    const auto out_alignment = skippy::narrow<std::uint32_t>(gguf_get_alignment(out_ctx.get()));
    if (!out_alignment) {
        return fail(PackageErrorCode::ModelError, "output GGUF alignment exceeds uint32");
    }
    gguf_set_val_u32(out_ctx.get(), GGUF_KEY_GENERAL_ALIGNMENT, *out_alignment);
    gguf_set_val_bool(out_ctx.get(), "skippy.package.materialized", true);
    gguf_set_val_u32(out_ctx.get(), "skippy.package.part_count", *part_count);

    auto ggml_ctx = populate_output_tensors(*out_ctx, *sources, selected);
    if (!ggml_ctx) {
        return std::unexpected(std::move(ggml_ctx.error()));
    }

    return copy_source_tensors(*sources, selected, output_path, *out_ctx, consume_inputs);
}

} // namespace skippy::llama
