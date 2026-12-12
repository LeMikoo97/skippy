#include "llama/laya.h"

#include "ggml-backend.h"
#include "laya_c.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <iterator>
#include <limits>
#include <mutex>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(std::is_standard_layout_v<laya_batch> && std::is_trivially_copyable_v<laya_batch>);
static_assert(std::is_standard_layout_v<laya_c_hparams> &&
              std::is_trivially_copyable_v<laya_c_hparams>);

namespace skippy::llama {

// NOLINTNEXTLINE(skippy-no-raw-pointer): deleter implementation frees the owned laya_model
void LayaModelDeleter::operator()(laya_model* model) const noexcept { laya_c_model_free(model); }

// NOLINTNEXTLINE(skippy-no-raw-pointer): deleter implementation frees the owned laya_context
void LayaContextDeleter::operator()(laya_context* ctx) const noexcept { laya_c_free(ctx); }

namespace {

constexpr std::size_t kErrorBufferBytes = 512;

[[nodiscard]] std::unexpected<LayaFailure> fail(LayaErrorCode code, std::string message) {
    return std::unexpected(LayaFailure{.code = code, .message = std::move(message)});
}

void ensure_backends_loaded() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (ggml_backend_reg_count() == 0) {
            ggml_backend_load_all();
        }
    });
}

[[nodiscard]] std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    std::string out;
    out.reserve(u8.size());
    std::ranges::transform(u8, std::back_inserter(out),
                           [](char8_t ch) noexcept { return std::bit_cast<char>(ch); });
    return out;
}

[[nodiscard]] std::string err_text(std::span<const char> err_buf, std::string_view fallback) {
    const auto nul = std::ranges::find(err_buf, '\0');
    const auto len = skippy::narrow<std::size_t>(std::distance(err_buf.begin(), nul));
    if (!len || *len == 0) {
        return std::string{fallback};
    }
    return std::string{err_buf.data(), *len};
}

// NOLINTBEGIN(skippy-no-raw-pointer): laya_batch C ABI POD fields (TYPE-RULES.md §4)
[[nodiscard]] laya_batch build_laya_batch(const LayaPackedPass& pass) noexcept {
    laya_batch batch{};
    batch.n_tokens =
        static_cast<std::int32_t>(pass.tokens.size()); // bounded by kLayaMaxSequenceTokens
    batch.n_seqs =
        static_cast<std::int32_t>(pass.sequence_count); // bounded by kLayaMaxSequenceTokens
    batch.tokens = pass.tokens.data();
    batch.positions = pass.positions.data();
    batch.seq_id = pass.seq_id.data();
    batch.qtype = pass.qtype.data();
    batch.marker_pos = pass.marker_pos.data();
    batch.marker_mask = pass.marker_mask.data();
    batch.seq_start = pass.seq_start.data();
    return batch;
}
// NOLINTEND(skippy-no-raw-pointer)

} // namespace

LayaModel::LayaModel(LayaModelPtr model, LayaContextPtr context, LayaModelInfo info) noexcept
    : model_(std::move(model)), context_(std::move(context)), info_(info) {}

LayaModel::LayaModel(LayaModel&&) noexcept = default;
LayaModel& LayaModel::operator=(LayaModel&&) noexcept = default;
LayaModel::~LayaModel() = default;

std::expected<LayaModel, LayaFailure> LayaModel::open(const std::filesystem::path& path,
                                                      std::int32_t n_threads,
                                                      std::string_view device) {
    if (path.empty()) {
        return fail(LayaErrorCode::InvalidArgument, "laya model path is required");
    }

    ensure_backends_loaded();

    const std::string path_str = path_to_utf8(path);
    const std::string device_str{device};
    std::array<char, kErrorBufferBytes> err_buf{};

    // NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI output pointer immediately wrapped in LayaModelPtr
    laya_model* raw_model = nullptr;
    const std::int32_t loaded = laya_c_model_load_from_file(
        path_str.c_str(), device_str.c_str(), &raw_model, err_buf.data(), err_buf.size());
    LayaModelPtr model{raw_model};
    if (loaded != 0 || !model) {
        return fail(LayaErrorCode::ModelError, err_text(err_buf, "failed to load laya model"));
    }

    laya_c_hparams hp{};
    if (laya_c_model_hparams(model.get(), &hp) != 0) {
        return fail(LayaErrorCode::ModelError, "failed to read laya model hyperparameters");
    }

    const auto budget = LayaSequenceBudget::make(hp.max_len, hp.head_max_len, hp.n_act);
    if (!budget) {
        return std::unexpected(budget.error());
    }

    err_buf.fill('\0');
    // NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI output pointer immediately wrapped in LayaContextPtr
    laya_context* raw_ctx = nullptr;
    const std::int32_t inited = laya_c_init(model.get(), std::max<std::int32_t>(1, n_threads),
                                            &raw_ctx, err_buf.data(), err_buf.size());
    LayaContextPtr context{raw_ctx};
    if (inited != 0 || !context) {
        return fail(LayaErrorCode::RuntimeError,
                    err_text(err_buf, "failed to initialize laya context"));
    }

    LayaModelInfo info{
        .budget = *budget,
        .max_markers = hp.max_markers,
        .cls_token_id = Token{hp.cls_token_id},
        .sep_token_id = Token{hp.sep_token_id},
        .mask_token_id = Token{hp.mask_token_id},
        .embedding_size = hp.n_embd,
        .layer_count = hp.n_layer,
        .parameter_count = hp.parameter_count,
        .temperature = {},
    };
    std::ranges::copy(hp.temperature, info.temperature.begin());

    return LayaModel{std::move(model), std::move(context), info};
}

std::expected<LayaMemoryInfo, LayaFailure> LayaModel::memory() {
    if (!model_ || !context_) {
        return fail(LayaErrorCode::RuntimeError, "laya model has been moved from");
    }

    const auto max_len = skippy::narrow<std::size_t>(info_.budget.max_len());
    if (!max_len) {
        return fail(LayaErrorCode::InvalidArgument, "invalid laya max_len");
    }
    if (!warmed_up_) {
        std::vector<std::int32_t> tokens(*max_len, std::to_underlying(info_.sep_token_id));
        tokens[0] = std::to_underlying(info_.cls_token_id);
        const std::array<std::int32_t, 1> marker{1};
        const LayaSequenceSpec warmup_seq{
            .token_offset = 0,
            .token_count = *max_len,
            .qtype = LayaQuestionType::Noul,
            .marker_offset = 0,
            .marker_count = 1,
        };
        const std::array<LayaSequenceSpec, 1> sequences{warmup_seq};
        if (auto warmup = read(tokens, marker, sequences); !warmup) {
            return std::unexpected(std::move(warmup).error());
        }
        warmed_up_ = true;
    }

    return LayaMemoryInfo{
        .weights_bytes = static_cast<std::uint64_t>(laya_c_model_weights_bytes(model_.get())),
        .compute_bytes = static_cast<std::uint64_t>(laya_c_context_compute_bytes(context_.get())),
        .host_scratch_bytes = LayaMemoryInfo::host_scratch_bytes_for(*max_len),
        .on_accelerator = laya_c_model_on_accelerator(model_.get()),
    };
}

std::expected<std::vector<std::int32_t>, LayaFailure>
LayaModel::tokenize(std::string_view text) const {
    if (!model_) {
        return fail(LayaErrorCode::RuntimeError, "laya model has been moved from");
    }
    if (text.empty()) {
        return std::vector<std::int32_t>{};
    }

    const std::size_t initial_cap = text.size() > (std::numeric_limits<std::size_t>::max() - 8) / 3
                                        ? std::numeric_limits<std::size_t>::max()
                                        : (text.size() * 3) + 8;
    std::vector<std::int32_t> tokens(initial_cap);
    std::size_t count = 0;
    std::array<char, kErrorBufferBytes> err_buf{};
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): laya_c_tokenize takes explicit byte length text.size()
    std::int32_t status = laya_c_tokenize(model_.get(), text.data(), text.size(), tokens.data(),
                                          tokens.size(), &count, err_buf.data(), err_buf.size());
    if (status == 1) {
        tokens.resize(count);
        err_buf.fill('\0');
        // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): laya_c_tokenize takes explicit byte length text.size()
        status = laya_c_tokenize(model_.get(), text.data(), text.size(), tokens.data(),
                                 tokens.size(), &count, err_buf.data(), err_buf.size());
    }
    if (status != 0) {
        return fail(LayaErrorCode::RuntimeError, err_text(err_buf, "laya tokenization failed"));
    }
    tokens.resize(count);
    return tokens;
}

std::expected<LayaReadResult, LayaFailure>
LayaModel::read(std::span<const std::int32_t> tokens,
                std::span<const std::int32_t> marker_positions,
                std::span<const LayaSequenceSpec> sequences) {
    if (!model_ || !context_) {
        return fail(LayaErrorCode::RuntimeError, "laya model has been moved from");
    }

    auto passes = laya_plan_read_passes(info_.budget, tokens, marker_positions, sequences);
    if (!passes) {
        return std::unexpected(std::move(passes).error());
    }

    const auto n_act_opt = skippy::narrow<std::size_t>(info_.budget.action_classes());
    if (!n_act_opt) {
        return fail(LayaErrorCode::InvalidArgument, "invalid laya action_classes");
    }
    const std::size_t n_act = *n_act_opt;
    const auto total_logits = skippy::checked_mul(sequences.size(), kLayaMaxMarkers);
    const auto total_act = skippy::checked_mul(sequences.size(), n_act);
    if (!total_logits || !total_act) {
        return fail(LayaErrorCode::InvalidArgument, "laya output buffer size overflow");
    }

    LayaReadResult output{
        .logits = std::vector<float>(*total_logits, 0.0F),
        .act_logits = std::vector<float>(*total_act, 0.0F),
    };

    std::vector<float> pass_logits;
    std::vector<float> pass_act;
    std::array<char, kErrorBufferBytes> err_buf{};

    for (const LayaPackedPass& pass : *passes) {
        pass_logits.resize(pass.sequence_count * kLayaMaxMarkers);
        pass_act.resize(pass.sequence_count * n_act);
        const laya_batch batch = build_laya_batch(pass);
        err_buf.fill('\0');
        if (laya_c_encode(context_.get(), &batch, pass_logits.data(), pass_logits.size(),
                          pass_act.data(), pass_act.size(), err_buf.data(), err_buf.size()) != 0) {
            return fail(LayaErrorCode::RuntimeError, err_text(err_buf, "laya forward pass failed"));
        }

        for (const std::size_t s : std::views::iota(std::size_t{0}, pass.sequence_count)) {
            const std::size_t global_seq = pass.first_sequence + s;
            const std::size_t markers = sequences[global_seq].marker_count;
            const auto src_row =
                std::span<const float>{pass_logits}.subspan(s * kLayaMaxMarkers, markers);
            const auto dst_row =
                std::span<float>{output.logits}.subspan(global_seq * kLayaMaxMarkers, markers);
            std::ranges::copy(src_row, dst_row.begin());
        }
        const auto dst_act = std::span<float>{output.act_logits}.subspan(
            pass.first_sequence * n_act, pass.sequence_count * n_act);
        std::ranges::copy(pass_act, dst_act.begin());
    }

    return output;
}

} // namespace skippy::llama
