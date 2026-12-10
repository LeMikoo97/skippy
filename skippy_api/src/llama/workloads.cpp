#include "llama/workloads.h"

#include "llama/batch_limit.h"
#include "normalize.h"
#include "rerank_template.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

constexpr std::size_t kStackEncodeTokens = 512;
constexpr std::size_t kStackPieceBytes = 128;

[[nodiscard]] std::unexpected<BorrowedWorkloadFailure> fail(BorrowedWorkloadErrorCode code,
                                                            std::string message) {
    return std::unexpected(BorrowedWorkloadFailure{.code = code, .message = std::move(message)});
}

[[nodiscard]] constexpr NativePooling to_native_pooling(enum llama_pooling_type pooling) noexcept {
    switch (pooling) {
    case LLAMA_POOLING_TYPE_UNSPECIFIED: return NativePooling::Unspecified;
    case LLAMA_POOLING_TYPE_NONE: return NativePooling::None;
    case LLAMA_POOLING_TYPE_MEAN: return NativePooling::Mean;
    case LLAMA_POOLING_TYPE_CLS: return NativePooling::Cls;
    case LLAMA_POOLING_TYPE_LAST: return NativePooling::Last;
    case LLAMA_POOLING_TYPE_RANK: return NativePooling::Rank;
    }
    return NativePooling::Unspecified;
}

class LlamaBatchGuard {
public:
    explicit LlamaBatchGuard(std::int32_t capacity) noexcept {
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        batch_ = llama_batch_init(capacity, 0, 1);
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif
    }

    ~LlamaBatchGuard() {
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        llama_batch_free(batch_);
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif
    }

    LlamaBatchGuard(const LlamaBatchGuard&) = delete;
    LlamaBatchGuard& operator=(const LlamaBatchGuard&) = delete;
    LlamaBatchGuard(LlamaBatchGuard&&) = delete;
    LlamaBatchGuard& operator=(LlamaBatchGuard&&) = delete;

    [[nodiscard]] llama_batch& get() noexcept { return batch_; }

private:
    llama_batch batch_{};
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context/llama_vocab pointers and output views

[[nodiscard]] std::int32_t decode_batch(llama_context* ctx, llama_batch& batch) noexcept {
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    const std::int32_t status = llama_decode(ctx, batch);
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif
    return status;
}

[[nodiscard]] std::int32_t encode_tokens_batch(llama_context* ctx, llama_token* tokens,
                                               std::int32_t count) noexcept {
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    const llama_batch batch = llama_batch_get_one(tokens, count);
    const std::int32_t status = llama_encode(ctx, batch);
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif
    return status;
}

void clear_context_memory(llama_context* ctx) noexcept {
    if (llama_memory_t memory = llama_get_memory(ctx)) {
        llama_synchronize(ctx);
        llama_memory_clear(memory, true);
    }
}

[[nodiscard]] std::expected<std::int32_t, BorrowedWorkloadFailure>
validate_batch_tokens(const llama_context* ctx, std::span<const Token> token_ids) {
    if (token_ids.empty()) {
        return fail(BorrowedWorkloadErrorCode::InvalidArgument, "at least one token is required");
    }
    const auto count = skippy::narrow<std::int32_t>(token_ids.size());
    if (!count || token_ids.size() > std::size_t{llama_n_batch(ctx)}) {
        return fail(BorrowedWorkloadErrorCode::InvalidArgument,
                    "token count exceeds the model batch capacity");
    }
    return *count;
}

[[nodiscard]] std::expected<const float*, BorrowedWorkloadFailure>
decode_embedding_batch(llama_context* ctx, llama_seq_id seq_id, std::span<const Token> token_ids) {
    const auto count = validate_batch_tokens(ctx, token_ids);
    if (!count) return std::unexpected(count.error());

    clear_context_memory(ctx);

    LlamaBatchGuard batch_guard{*count};
    llama_batch& batch = batch_guard.get();
    if (batch.token == nullptr || batch.pos == nullptr || batch.n_seq_id == nullptr ||
        batch.seq_id == nullptr || batch.logits == nullptr) {
        return fail(BorrowedWorkloadErrorCode::RuntimeError, "failed to allocate llama batch");
    }

    batch.n_tokens = *count;
    for (const std::int32_t index : std::views::iota(std::int32_t{0}, *count)) {
        const auto idx_sz = skippy::narrow<std::size_t>(index);
        if (!idx_sz) {
            return fail(BorrowedWorkloadErrorCode::InvalidArgument, "token index out of range");
        }
        batch.token[index] = std::to_underlying(token_ids[*idx_sz]);
        batch.pos[index] = index;
        batch.n_seq_id[index] = 1;
        batch.seq_id[index][0] = seq_id;
        batch.logits[index] = 1;
    }

    std::int32_t decode_status = 0;
    try {
        decode_status = decode_batch(ctx, batch);
    } catch (const std::exception& failure) {
        return fail(BorrowedWorkloadErrorCode::RuntimeError,
                    failure.what() != nullptr ? failure.what() : "llama_decode threw an exception");
    }
    if (decode_status != 0) {
        return fail(BorrowedWorkloadErrorCode::RuntimeError,
                    "llama_decode failed for non-chat workload");
    }

    const enum llama_pooling_type pooling = llama_pooling_type(ctx);
    const float* const embedding = pooling == LLAMA_POOLING_TYPE_NONE
                                       ? llama_get_embeddings_ith(ctx, *count - 1)
                                       : llama_get_embeddings_seq(ctx, seq_id);
    if (embedding == nullptr) {
        return fail(BorrowedWorkloadErrorCode::RuntimeError, "model produced no workload output");
    }
    return embedding;
}

[[nodiscard]] std::string token_piece(const llama_vocab* vocab, llama_token token) {
    std::array<char, kStackPieceBytes> stack{};
    const auto stack_cap = skippy::narrow<std::int32_t>(stack.size());
    if (!stack_cap) return {};
    std::int32_t length = llama_token_to_piece(vocab, token, stack.data(), *stack_cap, 0, true);
    if (length >= 0) {
        const auto len = skippy::narrow<std::size_t>(length);
        return (len && *len <= stack.size()) ? std::string(stack.data(), *len) : std::string{};
    }
    const auto needed = skippy::narrow<std::size_t>(-static_cast<std::int64_t>(length));
    if (!needed) return {};
    std::string dynamic(*needed, '\0');
    const auto dyn_cap = skippy::narrow<std::int32_t>(dynamic.size());
    if (!dyn_cap) return {};
    length = llama_token_to_piece(vocab, token, dynamic.data(), *dyn_cap, 0, true);
    const auto len = skippy::narrow<std::size_t>(length);
    return (len && *len <= dynamic.size()) ? dynamic.substr(0, *len) : std::string{};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): query precedes document to match the rerank API
[[nodiscard]] std::string build_borrowed_rerank_prompt(const llama_model* model,
                                                       const llama_vocab* vocab,
                                                       std::string_view query,
                                                       std::string_view document) {
    if (const char* const prompt_template = llama_model_chat_template(model, "rerank")) {
        return skippy::detail::render_rerank_template(prompt_template, query, document);
    }

    std::string eos_piece;
    std::string sep_piece;
    if (llama_vocab_get_add_eos(vocab)) {
        eos_piece = token_piece(vocab, llama_vocab_eos(vocab));
    }
    if (llama_vocab_get_add_sep(vocab)) {
        sep_piece = token_piece(vocab, llama_vocab_sep(vocab));
    }
    std::string prompt;
    prompt.reserve(query.size() + eos_piece.size() + sep_piece.size() + document.size());
    prompt.append(query).append(eos_piece).append(sep_piece).append(document);
    return prompt;
}

[[nodiscard]] std::expected<std::vector<Token>, BorrowedWorkloadFailure>
tokenize_rerank_prompt(const llama_vocab* vocab, const std::string& prompt) {
    const auto prompt_len = skippy::narrow<std::int32_t>(prompt.size());
    if (!prompt_len) {
        return fail(BorrowedWorkloadErrorCode::ModelError, "rerank prompt exceeds int32 limit");
    }
    const char* const text_ptr = prompt.empty() ? "" : prompt.data();
    std::int32_t count = llama_tokenize(vocab, text_ptr, *prompt_len, nullptr, 0, true, true);
    if (count == std::numeric_limits<std::int32_t>::min()) {
        return fail(BorrowedWorkloadErrorCode::ModelError, "failed to tokenize rerank input");
    }
    const auto needed = count >= 0 ? skippy::narrow<std::size_t>(count)
                                   : skippy::narrow<std::size_t>(-static_cast<std::int64_t>(count));
    if (!needed || *needed == 0) {
        return fail(BorrowedWorkloadErrorCode::ModelError, "failed to tokenize rerank input");
    }
    const auto cap_i32 = skippy::narrow<std::int32_t>(*needed);
    if (!cap_i32) {
        return fail(BorrowedWorkloadErrorCode::ModelError, "failed to tokenize rerank input");
    }
    std::vector<llama_token> native_tokens(*needed);
    count =
        llama_tokenize(vocab, text_ptr, *prompt_len, native_tokens.data(), *cap_i32, true, true);
    const auto actual = skippy::narrow<std::size_t>(count);
    if (!actual || *actual == 0 || *actual > native_tokens.size()) {
        return fail(BorrowedWorkloadErrorCode::ModelError, "failed to tokenize rerank input");
    }
    native_tokens.resize(*actual);
    return native_tokens | std::views::transform([](llama_token id) { return Token{id}; }) |
           std::ranges::to<std::vector>();
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers from FFI caller

std::expected<WorkloadInfo, BorrowedWorkloadFailure>
borrowed_model_workload_info(const llama_model* model, const llama_context* ctx,
                             bool has_classifier_head) {
    if (model == nullptr || ctx == nullptr) {
        return fail(BorrowedWorkloadErrorCode::InvalidArgument, "model and ctx are required");
    }

    const enum llama_pooling_type pooling = llama_pooling_type(ctx);
    const std::int32_t raw_embd_out = llama_model_n_embd_out(model);
    const std::size_t embedding_dimensions =
        raw_embd_out > 0 ? skippy::narrow<std::size_t>(raw_embd_out).value_or(0) : 0;
    const std::size_t classifier_outputs =
        (has_classifier_head || pooling == LLAMA_POOLING_TYPE_RANK)
            ? std::size_t{llama_model_n_cls_out(model)}
            : 0;

    return make_workload_info(WorkloadProbe{
        .pooling = to_native_pooling(pooling),
        .has_encoder = llama_model_has_encoder(model),
        .has_decoder = llama_model_has_decoder(model),
        .embedding_dimensions = embedding_dimensions,
        .classifier_outputs = classifier_outputs,
    });
}

std::expected<std::size_t, BorrowedWorkloadFailure>
borrowed_session_embed(const llama_model* model, llama_context* ctx, llama_seq_id seq_id,
                       bool has_classifier_head, std::span<const Token> token_ids,
                       std::span<float> output) {
    const auto info = borrowed_model_workload_info(model, ctx, has_classifier_head);
    if (!info) return std::unexpected(info.error());
    if (info->kind != WorkloadKind::Embedding) {
        return fail(BorrowedWorkloadErrorCode::Unsupported,
                    "model does not implement the requested workload");
    }

    const auto token_check = validate_batch_tokens(ctx, token_ids);
    if (!token_check) return std::unexpected(token_check.error());

    const std::int32_t native_dimensions = llama_model_n_embd_out(model);
    const auto dimensions = skippy::narrow<std::size_t>(native_dimensions);
    if (!dimensions || *dimensions == 0) {
        return fail(BorrowedWorkloadErrorCode::ModelError,
                    "model has no embedding output dimensions");
    }
    if (output.size() < *dimensions) {
        return fail(BorrowedWorkloadErrorCode::BufferTooSmall,
                    "embedding output buffer is too small");
    }

    const auto embedding = decode_embedding_batch(ctx, seq_id, token_ids);
    if (!embedding) return std::unexpected(embedding.error());

    skippy::detail::normalize_embedding(*embedding, output.data(), *dimensions);
    return *dimensions;
}

std::expected<BorrowedRerankResult, BorrowedWorkloadFailure> borrowed_session_rerank(
    const llama_model* model, llama_context* ctx, llama_seq_id seq_id, bool has_classifier_head,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): query precedes document to match the rerank API
    std::string_view query, std::string_view document) {
    const auto info = borrowed_model_workload_info(model, ctx, has_classifier_head);
    if (!info) return std::unexpected(info.error());
    if (info->kind != WorkloadKind::Rerank) {
        return fail(BorrowedWorkloadErrorCode::Unsupported,
                    "model does not implement the requested workload");
    }
    if (info->classifier_outputs != 1) {
        return fail(BorrowedWorkloadErrorCode::Unsupported,
                    "rerank API requires a single classifier output");
    }

    const llama_vocab* const vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return fail(BorrowedWorkloadErrorCode::ModelError, "model vocabulary is unavailable");
    }

    const std::string prompt = build_borrowed_rerank_prompt(model, vocab, query, document);
    const auto tokens = tokenize_rerank_prompt(vocab, prompt);
    if (!tokens) return std::unexpected(tokens.error());

    const auto ranks = decode_embedding_batch(ctx, seq_id, *tokens);
    if (!ranks) return std::unexpected(ranks.error());

    return BorrowedRerankResult{.score = (*ranks)[0], .token_count = tokens->size()};
}

std::expected<Token, BorrowedWorkloadFailure>
borrowed_session_encode_prompt(const llama_model* model, llama_context* ctx,
                               bool has_classifier_head, std::span<const Token> token_ids) {
    const auto info = borrowed_model_workload_info(model, ctx, has_classifier_head);
    if (!info) return std::unexpected(info.error());
    if (info->kind != WorkloadKind::EncoderDecoder) {
        return fail(BorrowedWorkloadErrorCode::Unsupported,
                    "model does not implement the requested workload");
    }

    const auto count = validate_batch_tokens(ctx, token_ids);
    if (!count) return std::unexpected(count.error());

    if (token_ids.size() > std::size_t{BatchLimit{*ctx}.ubatch()}) {
        return fail(BorrowedWorkloadErrorCode::InvalidArgument,
                    "encoder input exceeds the physical batch capacity");
    }

    clear_context_memory(ctx);

    std::array<llama_token, kStackEncodeTokens> stack_tokens{};
    std::vector<llama_token> heap_tokens;
    std::span<llama_token> native_tokens;
    constexpr auto to_native = [](Token token) { return std::to_underlying(token); };
    if (token_ids.size() <= stack_tokens.size()) {
        std::ranges::transform(token_ids, stack_tokens.begin(), to_native);
        native_tokens = std::span<llama_token>{stack_tokens}.first(token_ids.size());
    } else {
        heap_tokens.reserve(token_ids.size());
        std::ranges::transform(token_ids, std::back_inserter(heap_tokens), to_native);
        native_tokens = heap_tokens;
    }

    std::int32_t encode_status = 0;
    try {
        encode_status = encode_tokens_batch(ctx, native_tokens.data(), *count);
    } catch (const std::exception& failure) {
        return fail(BorrowedWorkloadErrorCode::RuntimeError,
                    failure.what() != nullptr ? failure.what() : "llama_encode threw an exception");
    }
    if (encode_status != 0) {
        return fail(BorrowedWorkloadErrorCode::RuntimeError,
                    "llama_encode failed for encoder-decoder workload");
    }

    llama_token start = llama_model_decoder_start_token(model);
    if (start == LLAMA_TOKEN_NULL) {
        const llama_vocab* const vocab = llama_model_get_vocab(model);
        if (vocab == nullptr) {
            return fail(BorrowedWorkloadErrorCode::ModelError, "model vocabulary is unavailable");
        }
        start = llama_vocab_bos(vocab);
    }
    if (start == LLAMA_TOKEN_NULL) {
        return fail(BorrowedWorkloadErrorCode::ModelError,
                    "model has no decoder start or BOS token");
    }
    return Token{start};
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
