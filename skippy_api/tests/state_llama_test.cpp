#include "llama/kv_pages.h"
#include "llama/mtp.h"
#include "llama/quiesced_context.h"
#include "llama/resident_prefix.h"
#include "llama/stage_execution.h"
#include "llama/verify_window.h"
#include "llama/workloads.h"
#include "skippy/narrow.h"
#include "state_wire.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama-stage.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using skippy::SequenceId;
using skippy::SessionPosition;
using skippy::Token;
using skippy::llama::BorrowedCheckpointImportSpec;
using skippy::llama::CheckpointImportSpec;
using skippy::llama::GgmlPinnedBuffer;
using skippy::llama::KvPageQuerySpec;
using skippy::llama::ResidentCacheSeqId;
using skippy::llama::ResidentCellSharing;
using skippy::llama::ResidentDropOutcome;
using skippy::llama::ResidentPrefixCache;
using skippy::llama::ResidentPrefixLength;
using skippy::llama::ResidentSaveOutcome;
using skippy::llama::StagedModel;
using skippy::llama::StagedSession;
using skippy::llama::StateErrorCode;
using skippy::llama::StateFailure;
using skippy::llama::StateRangeSpec;
using skippy::llama::VerifyFrameRequest;
using skippy::llama::VerifyRetireSpec;

static_assert(std::is_nothrow_move_constructible_v<StateFailure>);
static_assert(!std::is_copy_constructible_v<GgmlPinnedBuffer>);
static_assert(std::is_nothrow_move_constructible_v<GgmlPinnedBuffer>);
static_assert(std::is_nothrow_move_assignable_v<GgmlPinnedBuffer>);
static_assert(std::is_nothrow_destructible_v<GgmlPinnedBuffer>);
static_assert(!std::is_copy_constructible_v<ResidentPrefixCache>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixCache>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixCache>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixCache>);
static_assert(std::is_trivially_copyable_v<ResidentSaveOutcome>);
static_assert(std::is_trivially_copyable_v<ResidentDropOutcome>);

template <typename Cache>
concept SavePrefixWithoutSharing =
    requires(Cache& cache, llama_context* ctx, SequenceId src, std::int32_t slot,
             SessionPosition pos,
             std::span<const Token> tokens) { cache.save_prefix(ctx, src, slot, pos, tokens); };
static_assert(!SavePrefixWithoutSharing<ResidentPrefixCache>);

template <typename T>
concept BytesFromLvalue = requires(T& buf) { buf.bytes(); };
template <typename T>
concept BytesFromTemporary = requires(T buf) { std::move(buf).bytes(); };
static_assert(BytesFromLvalue<GgmlPinnedBuffer>);
static_assert(!BytesFromTemporary<GgmlPinnedBuffer>);

struct MockBufferState {
    ggml_backend_buffer_type_t returned_buft = nullptr;
    std::size_t returned_size = 0;
    void* returned_base = nullptr;
    bool freed = false;
};

void mock_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr) return;
    if (auto* state = static_cast<MockBufferState*>(buffer->context); state != nullptr) {
        state->freed = true;
    }
}

void* mock_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto* state = static_cast<MockBufferState*>(buffer->context);
    return state->returned_base;
}

ggml_backend_buffer_t mock_alloc_buffer(ggml_backend_buffer_type_t buft, std::size_t /*size*/) {
    auto* state = static_cast<MockBufferState*>(buft->context);
    if (state == nullptr) return nullptr;
    ggml_backend_buffer_i iface{};
    iface.free_buffer = mock_buffer_free;
    iface.get_base = state->returned_base != nullptr ? mock_buffer_get_base : nullptr;
    return ggml_backend_buffer_init(state->returned_buft, iface, state, state->returned_size);
}

void expect_invalid(const auto& result) {
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, StateErrorCode::InvalidArgument);
    EXPECT_FALSE(result.error().message.empty());
}

TEST(StateLlamaTest, ResidentValueTypesEnforceBounds) {
    constexpr std::array<std::pair<std::int32_t, bool>, 5> seq_cases{{
        {-1, false},
        {0, true},
        {127, true},
        {255, true},
        {256, false},
    }};
    std::ranges::for_each(seq_cases, [](const auto& test_case) {
        const auto parsed = ResidentCacheSeqId::make(test_case.first);
        EXPECT_EQ(parsed.has_value(), test_case.second);
        if (parsed.has_value()) {
            EXPECT_EQ(parsed->get(), test_case.first);
        } else {
            EXPECT_EQ(parsed.error(), StateErrorCode::InvalidArgument);
        }
    });

    constexpr std::size_t kMaxI32 =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    constexpr std::array<std::pair<std::size_t, bool>, 4> len_cases{{
        {0, true},
        {1024, true},
        {kMaxI32, true},
        {kMaxI32 + 1, false},
    }};
    std::ranges::for_each(len_cases, [](const auto& test_case) {
        const auto parsed = ResidentPrefixLength::make(test_case.first);
        EXPECT_EQ(parsed.has_value(), test_case.second);
        if (parsed.has_value()) {
            EXPECT_EQ(parsed->as_size(), test_case.first);
            EXPECT_EQ(parsed->as_u64(), static_cast<std::uint64_t>(test_case.first));
        } else {
            EXPECT_EQ(parsed.error(), StateErrorCode::InvalidArgument);
        }
    });
}

TEST(StateLlamaTest, PinnedBufferEnforcesExactTypeSizeAndOwnership) {
    EXPECT_FALSE(GgmlPinnedBuffer::allocate_if_exact(nullptr, 64).has_value());
    EXPECT_FALSE(
        GgmlPinnedBuffer::allocate_if_exact(ggml_backend_cpu_buffer_type(), 0).has_value());

    auto buf = GgmlPinnedBuffer::allocate_if_exact(ggml_backend_cpu_buffer_type(), 64);
    ASSERT_TRUE(buf.has_value());
    ASSERT_TRUE(static_cast<bool>(*buf));
    EXPECT_EQ(buf->size(), 64U);
    EXPECT_EQ(buf->bytes().size(), 64U);
    buf->bytes()[0] = std::byte{0x5A};
    EXPECT_EQ(std::as_const(*buf).bytes()[0], std::byte{0x5A});

    GgmlPinnedBuffer moved(std::move(*buf));
    EXPECT_FALSE(static_cast<bool>(*buf));
    EXPECT_EQ(buf->size(), 0U);
    EXPECT_TRUE(buf->bytes().empty());
    EXPECT_TRUE(static_cast<bool>(moved));
    EXPECT_EQ(moved.size(), 64U);
    EXPECT_EQ(moved.bytes()[0], std::byte{0x5A});

    moved.reset();
    EXPECT_FALSE(static_cast<bool>(moved));
    EXPECT_TRUE(moved.bytes().empty());

    std::array<std::byte, 64> backing{};
    ggml_backend_buffer_type other_buft{};
    ggml_backend_buffer_type pinned_buft{};
    pinned_buft.iface.alloc_buffer = mock_alloc_buffer;

    const std::array<MockBufferState, 3> bad_allocs{{
        {.returned_buft = &other_buft, .returned_size = 64, .returned_base = backing.data()},
        {.returned_buft = &pinned_buft, .returned_size = 32, .returned_base = backing.data()},
        {.returned_buft = &pinned_buft, .returned_size = 64, .returned_base = nullptr},
    }};
    std::ranges::for_each(bad_allocs, [&](MockBufferState state) {
        pinned_buft.context = &state;
        const auto rejected = GgmlPinnedBuffer::allocate_if_exact(&pinned_buft, 64);
        EXPECT_FALSE(rejected.has_value());
        EXPECT_TRUE(state.freed);
    });
}

TEST(StateLlamaTest, ResidentPrefixWrappersRejectEmptyModelsAndSessions) {
    StagedModel empty_model;
    EXPECT_EQ(skippy::llama::memory_cache_capabilities(empty_model), 0U);
    EXPECT_EQ(skippy::llama::kv_pool_cells(empty_model), 0U);
    EXPECT_EQ(skippy::llama::checkpoint_parts(empty_model), 0U);
    const auto null_caps = skippy::llama::context_memory_cache_capabilities(nullptr);
    ASSERT_TRUE(null_caps.has_value());
    EXPECT_EQ(null_caps->raw_bits(), 0U);
    EXPECT_EQ(skippy::llama::context_kv_pool_cells(nullptr), 0U);
    const auto null_parts = skippy::llama::context_checkpoint_parts(nullptr);
    ASSERT_TRUE(null_parts.has_value());
    EXPECT_EQ(null_parts->raw_bits(), 0U);
    expect_invalid(skippy::llama::context_memory_used_attention_cells(nullptr));

    const auto seq_id = ResidentCacheSeqId::make(0);
    const auto prefix_len = ResidentPrefixLength::make(4);
    ASSERT_TRUE(seq_id.has_value());
    ASSERT_TRUE(prefix_len.has_value());

    StagedSession empty_session;
    EXPECT_EQ(skippy::llama::memory_used_cells(empty_session).error().code,
              StateErrorCode::InvalidArgument);

    alignas(64) std::array<std::byte, 64> dummy_storage{};
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());
    expect_invalid(ResidentPrefixCache::create(nullptr, 1));
    expect_invalid(ResidentPrefixCache::create(fake_ctx, 0));
    expect_invalid(ResidentPrefixCache::create(fake_ctx, 129));
}

TEST(StateLlamaTest, KvPagesAndSequenceStateRejectInvalidSessionsAndBorrowedArgs) {
    StagedSession empty_session;
    const StateRangeSpec range{.layer_start = 0, .layer_end = 1};
    const KvPageQuerySpec query{.layers = range, .token_start = 0, .token_count = 2};
    const llama_kv_page_desc page_desc{};
    llama_kv_page_desc out_desc{};
    std::array<std::byte, 16> payload{};
    const std::array<llama_cachegen_record_v1, 1> records{};
    const CheckpointImportSpec checkpoint{};

    expect_invalid(skippy::llama::export_state(empty_session, range));
    expect_invalid(skippy::llama::import_state(empty_session, range, payload));
    expect_invalid(skippy::llama::export_full_state(empty_session, range));
    expect_invalid(skippy::llama::import_full_state(empty_session, range, payload));
    expect_invalid(skippy::llama::export_recurrent_state(empty_session));
    expect_invalid(skippy::llama::import_recurrent_state(empty_session, payload));
    expect_invalid(skippy::llama::export_kv_page(empty_session, query));
    expect_invalid(skippy::llama::export_kv_page_into(empty_session, query, out_desc, payload));
    expect_invalid(skippy::llama::import_kv_page(empty_session, page_desc, payload));
    expect_invalid(skippy::llama::import_cachegen_kv_page(empty_session, page_desc, records));
    expect_invalid(skippy::llama::import_checkpoint(empty_session, checkpoint));

    alignas(64) std::array<std::byte, 64> dummy_storage{};
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());

    expect_invalid(skippy::llama::export_llama_sequence_state(nullptr, 0, false));
    expect_invalid(skippy::llama::export_llama_sequence_state(fake_ctx, -1, true));
    expect_invalid(skippy::llama::import_llama_sequence_state(nullptr, 0, payload, false));
    expect_invalid(skippy::llama::import_llama_sequence_state(fake_ctx, -1, payload, false));
    expect_invalid(skippy::llama::import_llama_sequence_state(fake_ctx, 0, {}, true));

    const StateRangeSpec bad_range{.layer_start = -1, .layer_end = 1};
    const KvPageQuerySpec bad_query{
        .layers = range,
        .token_start = std::numeric_limits<std::uint64_t>::max(),
        .token_count = 2,
    };
    llama_kv_page_desc llama_page_desc{};
    llama_page_desc.version = 1;
    llama_page_desc.layer_start = 0;
    llama_page_desc.layer_end = 1;
    llama_page_desc.token_start = 0;
    llama_page_desc.token_count = 1;
    llama_page_desc.layer_count = 1;
    llama_page_desc.payload_bytes = payload.size();
    llama_page_desc.codec = LLAMA_KV_PAGE_CODEC_ISWA_COMPOSITE_V1;
    llama_page_desc.component_count = 2;
    llama_kv_page_desc llama_out_desc{};
    const std::array<llama_cachegen_record_v1, 1> llama_records{};
    const auto fresh_pos = SessionPosition::zero();
    const auto non_fresh_pos = SessionPosition::make(1);
    ASSERT_TRUE(non_fresh_pos.has_value());

    expect_invalid(skippy::llama::borrowed_state_size(nullptr, SequenceId{0}, range, false));
    expect_invalid(skippy::llama::borrowed_state_size(fake_ctx, SequenceId{-1}, range, false));
    expect_invalid(skippy::llama::borrowed_state_size(fake_ctx, SequenceId{0}, bad_range, true));
    expect_invalid(
        skippy::llama::borrowed_export_state_into(nullptr, SequenceId{0}, range, false, payload));
    expect_invalid(
        skippy::llama::borrowed_export_state_into(fake_ctx, SequenceId{-1}, range, true, payload));
    expect_invalid(skippy::llama::borrowed_export_state(nullptr, SequenceId{0}, range, false));
    expect_invalid(skippy::llama::borrowed_export_state(fake_ctx, SequenceId{0}, bad_range, true));
    expect_invalid(
        skippy::llama::borrowed_import_state(nullptr, SequenceId{0}, range, payload, false));
    expect_invalid(
        skippy::llama::borrowed_import_state(fake_ctx, SequenceId{-1}, range, payload, true));
    expect_invalid(
        skippy::llama::borrowed_import_state(fake_ctx, SequenceId{0}, bad_range, payload, false));
    expect_invalid(skippy::llama::borrowed_import_state(fake_ctx, SequenceId{0}, range, {}, true));

    expect_invalid(skippy::llama::borrowed_recurrent_state_size(nullptr, SequenceId{0}));
    expect_invalid(skippy::llama::borrowed_recurrent_state_size(fake_ctx, SequenceId{-1}));
    expect_invalid(
        skippy::llama::borrowed_export_recurrent_state_into(nullptr, SequenceId{0}, payload));
    expect_invalid(
        skippy::llama::borrowed_export_recurrent_state_into(fake_ctx, SequenceId{-1}, payload));
    expect_invalid(skippy::llama::borrowed_export_recurrent_state(nullptr, SequenceId{0}));
    expect_invalid(skippy::llama::borrowed_export_recurrent_state(fake_ctx, SequenceId{-1}));
    expect_invalid(skippy::llama::borrowed_import_recurrent_state(nullptr, SequenceId{0}, payload));
    expect_invalid(
        skippy::llama::borrowed_import_recurrent_state(fake_ctx, SequenceId{-1}, payload));
    EXPECT_TRUE(
        skippy::llama::borrowed_import_recurrent_state(fake_ctx, SequenceId{0}, {}).has_value());

    expect_invalid(skippy::llama::borrowed_kv_page_layout(nullptr, SequenceId{0}, query));
    expect_invalid(skippy::llama::borrowed_kv_page_layout(fake_ctx, SequenceId{-1}, query));
    expect_invalid(skippy::llama::borrowed_kv_page_layout(fake_ctx, SequenceId{0}, bad_query));
    expect_invalid(skippy::llama::borrowed_export_kv_page_into(nullptr, SequenceId{0}, query,
                                                               llama_out_desc, payload));
    expect_invalid(skippy::llama::borrowed_export_kv_page_into(fake_ctx, SequenceId{-1}, query,
                                                               llama_out_desc, payload));
    expect_invalid(skippy::llama::borrowed_export_kv_page_into(fake_ctx, SequenceId{0}, bad_query,
                                                               llama_out_desc, payload));
    expect_invalid(skippy::llama::borrowed_import_kv_page(nullptr, SequenceId{0}, fresh_pos,
                                                          llama_page_desc, payload));
    expect_invalid(skippy::llama::borrowed_import_kv_page(fake_ctx, SequenceId{-1}, fresh_pos,
                                                          llama_page_desc, payload));
    expect_invalid(skippy::llama::borrowed_import_kv_page(fake_ctx, SequenceId{0}, fresh_pos,
                                                          llama_page_desc, {}));
    expect_invalid(skippy::llama::borrowed_import_kv_page(fake_ctx, SequenceId{0}, *non_fresh_pos,
                                                          llama_page_desc, payload));
    expect_invalid(skippy::llama::borrowed_import_cachegen_kv_page(
        nullptr, SequenceId{0}, fresh_pos, llama_page_desc, llama_records));
    expect_invalid(skippy::llama::borrowed_import_cachegen_kv_page(
        fake_ctx, SequenceId{-1}, fresh_pos, llama_page_desc, llama_records));
    expect_invalid(skippy::llama::borrowed_import_cachegen_kv_page(fake_ctx, SequenceId{0},
                                                                   fresh_pos, llama_page_desc, {}));
    expect_invalid(skippy::llama::borrowed_import_cachegen_kv_page(
        fake_ctx, SequenceId{0}, *non_fresh_pos, llama_page_desc, llama_records));

    expect_invalid(skippy::llama::borrowed_import_checkpoint(nullptr, SequenceId{0}, fresh_pos,
                                                             BorrowedCheckpointImportSpec{}));
    expect_invalid(skippy::llama::borrowed_import_checkpoint(fake_ctx, SequenceId{-1}, fresh_pos,
                                                             BorrowedCheckpointImportSpec{}));
    expect_invalid(skippy::llama::borrowed_import_checkpoint(
        fake_ctx, SequenceId{0}, fresh_pos,
        BorrowedCheckpointImportSpec{.page = &llama_page_desc, .page_payload = {}}));
    expect_invalid(skippy::llama::borrowed_import_checkpoint(
        fake_ctx, SequenceId{0}, fresh_pos,
        BorrowedCheckpointImportSpec{.page = nullptr, .page_payload = payload}));
}

TEST(StateLlamaTest, VerifyWindowRejectsInvalidSessionsAndBorrowedArgs) {
    StagedSession empty_session;
    skippy::llama::VerifyWindowHostState host;
    skippy::SessionState session_state;
    const std::array<Token, 2> tokens{Token{1}, Token{2}};
    const VerifyFrameRequest request{.tokens = tokens};
    const auto pos = SessionPosition::make(1);
    ASSERT_TRUE(pos.has_value());
    const VerifyRetireSpec retire{.token_start = 0, .token_count = 2};

    expect_invalid(skippy::llama::verify_tokens(empty_session, host, session_state, tokens));
    expect_invalid(
        skippy::llama::verify_tokens_frame_sampled(empty_session, host, session_state, request));
    expect_invalid(skippy::llama::trim_session(empty_session, host, session_state, *pos));
    expect_invalid(skippy::llama::retire_verify_checkpoint(empty_session, host, retire));
    expect_invalid(skippy::llama::verify_rollback_counts(empty_session, host));

    alignas(64) std::array<std::byte, 64> dummy_storage{};
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());
    expect_invalid(skippy::llama::borrowed_trim_sequence(nullptr, SequenceId{0}, 0));
    expect_invalid(skippy::llama::borrowed_trim_sequence(fake_ctx, SequenceId{-1}, 0));
    expect_invalid(skippy::llama::borrowed_trim_sequence(fake_ctx, SequenceId{0}, -1));
    expect_invalid(
        skippy::llama::export_recurrent_seq_rolled_back_data(nullptr, SequenceId{0}, 1, 0));
    expect_invalid(
        skippy::llama::export_recurrent_seq_rolled_back_data(fake_ctx, SequenceId{-1}, 1, 0));
    EXPECT_FALSE(skippy::llama::memory_needs_verify_checkpoint(nullptr));
    EXPECT_EQ(skippy::llama::verify_window_inplace_capacity(nullptr), 0U);
}

namespace {

struct StateGgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};

using StateGgufPtr = std::unique_ptr<gguf_context, StateGgufDeleter>;

void fill_state_tensor(ggml_tensor* tensor, void* /*userdata*/) {
    const std::size_t n_elem = static_cast<std::size_t>(ggml_nelements(tensor));
    std::vector<float> values(n_elem, 0.01F);
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

} // namespace

TEST(StateLlamaTest, SequenceStateWireRoundTripAndMismatchRejection) {
    llama_backend_init();

    std::array<const char*, 4> tokens{"<unk>", "<s>", "</s>", "a"};
    const std::array<std::int32_t, 4> token_types{2, 3, 3, 1};
    const std::array<float, 4> scores{};

    StateGgufPtr meta{gguf_init_empty()};
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", 4U);
    gguf_set_val_u32(meta.get(), "llama.context_length", 32U);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 16U);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 32U);
    gguf_set_val_u32(meta.get(), "llama.block_count", 1U);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 1U);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", 1U);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5F);
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(),
                      token_types.size());
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(),
                      scores.size());
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.bos_token_id", 1U);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.eos_token_id", 2U);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.unknown_token_id", 0U);

    llama_model_params mparams = llama_model_default_params();
    std::array<ggml_backend_dev_t, 1> devs{nullptr};
    mparams.devices = devs.data();
    mparams.n_gpu_layers = 0;

    llama_model_ptr model{
        llama_model_init_from_user(meta.get(), fill_state_tensor, nullptr, mparams)};
    ASSERT_NE(model, nullptr);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 32U;
    cparams.n_batch = 16U;
    cparams.n_ubatch = 16U;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    llama_context_ptr ctx{llama_init_from_model(model.get(), cparams)};
    ASSERT_NE(ctx, nullptr);

    llama_batch_ext_ptr batch{llama_batch_ext_init(ctx.get())};
    ASSERT_NE(batch, nullptr);
    const std::int32_t idx = llama_batch_ext_add_token(batch.get(), 0, 1);
    ASSERT_GE(idx, 0);
    const llama_pos p0 = 0;
    ASSERT_TRUE(llama_batch_ext_set_pos(batch.get(), idx, &p0));
    ASSERT_TRUE(llama_batch_ext_set_output_logits(batch.get(), idx, true));
    ASSERT_EQ(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()), 0);

    const StateRangeSpec range{.layer_start = 0, .layer_end = 1};
    const auto wire_size =
        skippy::llama::borrowed_state_size(ctx.get(), SequenceId{0}, range, true);
    ASSERT_TRUE(wire_size.has_value()) << wire_size.error().message;
    ASSERT_GT(*wire_size, skippy::kStateWireHeaderBytes);

    const auto exported =
        skippy::llama::borrowed_export_state(ctx.get(), SequenceId{0}, range, true);
    ASSERT_TRUE(exported.has_value()) << exported.error().message;
    EXPECT_EQ(exported->size(), *wire_size);
    EXPECT_TRUE(std::ranges::equal(std::span<const std::byte>{*exported}.first<4>(),
                                   skippy::kStateWireMagic));

    // S5: Verify the wire ABI tag mixes llama_skippy_abi_fingerprint() with the
    // version tuple so header ABI drift invalidates stale blobs.
    constexpr std::uint64_t kVersionTag =
        (static_cast<std::uint64_t>(LLAMA_SKIPPY_ABI_VERSION_MAJOR) << 32U) |
        (static_cast<std::uint64_t>(LLAMA_SKIPPY_ABI_VERSION_MINOR) << 16U) |
        static_cast<std::uint64_t>(LLAMA_SKIPPY_ABI_VERSION_PATCH);
    const std::uint64_t expected_abi_tag =
        skippy::compose_state_wire_abi_tag(kVersionTag, llama_skippy_abi_fingerprint());
    EXPECT_TRUE(
        skippy::parse_state_wire_payload(
            *exported, skippy::StateWireHeader{.schema_version = skippy::kStateWireSchemaVersion,
                                               .abi_tag = expected_abi_tag})
            .has_value());
    EXPECT_EQ(
        skippy::parse_state_wire_payload(
            *exported, skippy::StateWireHeader{.schema_version = skippy::kStateWireSchemaVersion,
                                               .abi_tag = kVersionTag})
            .error(),
        skippy::StateWireError::AbiTagMismatch);

    // Quiesce + clear, then restore via borrowed_import_state and export_llama_sequence_state.
    skippy::llama::quiesced_memory_clear(skippy::llama::quiesce(*ctx), true);
    const auto imported_pos =
        skippy::llama::borrowed_import_state(ctx.get(), SequenceId{0}, range, *exported, true);
    ASSERT_TRUE(imported_pos.has_value()) << imported_pos.error().message;
    EXPECT_EQ(*imported_pos, 1U);

    const auto seq_exported = skippy::llama::export_llama_sequence_state(ctx.get(), 0, false);
    ASSERT_TRUE(seq_exported.has_value()) << seq_exported.error().message;
    EXPECT_EQ(seq_exported->size(), exported->size());
    skippy::llama::quiesced_memory_clear(skippy::llama::quiesce(*ctx), true);
    const auto seq_imported =
        skippy::llama::import_llama_sequence_state(ctx.get(), 0, *seq_exported, false);
    ASSERT_TRUE(seq_imported.has_value()) << seq_imported.error().message;

    // Reject corrupted magic, schema version mismatch, ABI tag mismatch, and truncated blobs.
    auto bad_magic = *exported;
    bad_magic[0] = std::byte{'X'};
    expect_invalid(
        skippy::llama::borrowed_import_state(ctx.get(), SequenceId{0}, range, bad_magic, true));
    expect_invalid(skippy::llama::import_llama_sequence_state(ctx.get(), 0, bad_magic, false));

    auto bad_version = *exported;
    bad_version[4] = static_cast<std::byte>(std::to_integer<std::uint8_t>(bad_version[4]) + 1U);
    expect_invalid(
        skippy::llama::borrowed_import_state(ctx.get(), SequenceId{0}, range, bad_version, true));
    expect_invalid(skippy::llama::import_llama_sequence_state(ctx.get(), 0, bad_version, false));

    auto bad_abi = *exported;
    bad_abi[8] ^= std::byte{0x01};
    expect_invalid(
        skippy::llama::borrowed_import_state(ctx.get(), SequenceId{0}, range, bad_abi, true));

    expect_invalid(skippy::llama::borrowed_import_state(
        ctx.get(), SequenceId{0}, range,
        std::span<const std::byte>{*exported}.first(skippy::kStateWireHeaderBytes), true));

    // C2: Reject out-of-range ggml types on KV page descriptors before native import.
    llama_kv_page_desc bad_type_desc{};
    bad_type_desc.codec = LLAMA_KV_PAGE_CODEC_SINGLE_V1;
    bad_type_desc.version = 1U;
    bad_type_desc.layer_start = 0;
    bad_type_desc.layer_end = 1;
    bad_type_desc.token_count = 1;
    bad_type_desc.layer_count = 1;
    bad_type_desc.k_type = 0xFFFF'FFFFU;
    expect_invalid(skippy::llama::borrowed_import_kv_page(
        ctx.get(), SequenceId{0}, SessionPosition::zero(), bad_type_desc, bad_magic));
}

namespace {

struct ScopedEnvOverride {
    std::string name;
    std::optional<std::string> previous;

    ScopedEnvOverride(std::string env_name, const char* value) : name(std::move(env_name)) {
        if (const char* existing = std::getenv(name.c_str()); existing != nullptr) {
            previous = existing;
        }
        if (value != nullptr) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvOverride() {
        if (previous.has_value()) {
            setenv(name.c_str(), previous->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnvOverride(const ScopedEnvOverride&) = delete;
    ScopedEnvOverride& operator=(const ScopedEnvOverride&) = delete;
};

struct TempFileGuard {
    std::filesystem::path path;

    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct GgmlCtxDeleter {
    void operator()(ggml_context* ctx) const noexcept {
        if (ctx != nullptr) ggml_free(ctx);
    }
};
using GgmlCtxPtr = std::unique_ptr<ggml_context, GgmlCtxDeleter>;

[[nodiscard]] bool test_device_has_unified_memory(ggml_backend_dev_t dev) noexcept {
    if (dev == nullptr) {
        return false;
    }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return true;
    }
    ggml_backend_reg_t const reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return false;
    }
    using UnifiedMemoryFn = bool (*)(ggml_backend_dev_t);
    auto const unified_memory = reinterpret_cast<UnifiedMemoryFn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_has_unified_memory"));
    return unified_memory != nullptr && unified_memory(dev);
}

[[nodiscard]] std::filesystem::path write_synthetic_mamba_gguf() {
    constexpr std::int64_t kEmbd = 8;
    constexpr std::int64_t kInner = 16;
    constexpr std::int64_t kConv = 4;
    constexpr std::int64_t kState = 4;
    constexpr std::int64_t kDtRank = 2;
    constexpr std::int64_t kVocab = 4;

    StateGgufPtr gguf{gguf_init_empty()};
    std::array<const char*, 4> tokens{"<unk>", "<s>", "</s>", "a"};
    const std::array<std::int32_t, 4> token_types{2, 3, 3, 1};
    const std::array<float, 4> scores{};

    gguf_set_val_str(gguf.get(), "general.architecture", "mamba");
    gguf_set_val_u32(gguf.get(), "mamba.vocab_size", static_cast<std::uint32_t>(kVocab));
    gguf_set_val_u32(gguf.get(), "mamba.context_length", 64U);
    gguf_set_val_u32(gguf.get(), "mamba.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(gguf.get(), "mamba.feed_forward_length", 16U);
    gguf_set_val_u32(gguf.get(), "mamba.block_count", 1U);
    gguf_set_val_u32(gguf.get(), "mamba.attention.head_count", 2U);
    gguf_set_val_u32(gguf.get(), "mamba.attention.head_count_kv", 2U);
    gguf_set_val_f32(gguf.get(), "mamba.attention.layer_norm_rms_epsilon", 1e-5F);
    gguf_set_val_u32(gguf.get(), "mamba.ssm.conv_kernel", static_cast<std::uint32_t>(kConv));
    gguf_set_val_u32(gguf.get(), "mamba.ssm.inner_size", static_cast<std::uint32_t>(kInner));
    gguf_set_val_u32(gguf.get(), "mamba.ssm.state_size", static_cast<std::uint32_t>(kState));
    gguf_set_val_u32(gguf.get(), "mamba.ssm.time_step_rank", static_cast<std::uint32_t>(kDtRank));
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(),
                      token_types.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(),
                      scores.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1U);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2U);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0U);

    const ggml_init_params params{
        .mem_size = 1024ULL * 1024ULL,
        .mem_buffer = nullptr,
        .no_alloc = false,
    };
    GgmlCtxPtr ggml{ggml_init(params)};
    EXPECT_NE(ggml, nullptr);

    auto add_1d = [&](const char* name, std::int64_t n0, float fill) {
        ggml_tensor* tensor = ggml_new_tensor_1d(ggml.get(), GGML_TYPE_F32, n0);
        ggml_set_name(tensor, name);
        auto* data = static_cast<float*>(tensor->data);
        std::fill_n(data, n0, fill);
        gguf_add_tensor(gguf.get(), tensor);
    };
    auto add_2d = [&](const char* name, std::int64_t n0, std::int64_t n1, float fill) {
        ggml_tensor* tensor = ggml_new_tensor_2d(ggml.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(tensor, name);
        auto* data = static_cast<float*>(tensor->data);
        std::fill_n(data, n0 * n1, fill);
        gguf_add_tensor(gguf.get(), tensor);
    };

    add_2d("token_embd.weight", kEmbd, kVocab, 0.01F);
    add_1d("output_norm.weight", kEmbd, 1.0F);
    add_2d("output.weight", kEmbd, kVocab, 0.01F);
    add_1d("blk.0.attn_norm.weight", kEmbd, 1.0F);
    add_2d("blk.0.ssm_in.weight", kEmbd, 2 * kInner, 0.01F);
    add_2d("blk.0.ssm_conv1d.weight", kConv, kInner, 0.01F);
    add_1d("blk.0.ssm_conv1d.bias", kInner, 0.0F);
    add_2d("blk.0.ssm_x.weight", kInner, kDtRank + (2 * kState), 0.01F);
    add_2d("blk.0.ssm_dt.weight", kDtRank, kInner, 0.01F);
    add_1d("blk.0.ssm_dt.bias", kInner, 0.01F);
    add_2d("blk.0.ssm_a", kState, kInner, -0.5F);
    add_1d("blk.0.ssm_d", kInner, 1.0F);
    add_2d("blk.0.ssm_out.weight", kInner, kEmbd, 0.01F);

    const std::filesystem::path path = std::filesystem::temp_directory_path() /
                                       ("skippy-state-mamba-" + std::to_string(getpid()) + ".gguf");
    EXPECT_TRUE(gguf_write_to_file(gguf.get(), path.c_str(), false));
    return path;
}

[[nodiscard]] std::filesystem::path write_synthetic_nomic_bert_gguf() {
    constexpr std::int64_t kEmbd = 8;
    constexpr std::int64_t kFfn = 16;
    constexpr std::int64_t kVocab = 4;

    StateGgufPtr gguf{gguf_init_empty()};
    std::array<const char*, 4> tokens{"<unk>", "<s>", "</s>", "a"};
    const std::array<std::int32_t, 4> token_types{2, 3, 3, 1};
    const std::array<float, 4> scores{};

    gguf_set_val_str(gguf.get(), "general.architecture", "nomic-bert");
    gguf_set_val_u32(gguf.get(), "nomic-bert.vocab_size", static_cast<std::uint32_t>(kVocab));
    gguf_set_val_u32(gguf.get(), "nomic-bert.context_length", 256U);
    gguf_set_val_u32(gguf.get(), "nomic-bert.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(gguf.get(), "nomic-bert.feed_forward_length",
                     static_cast<std::uint32_t>(kFfn));
    gguf_set_val_u32(gguf.get(), "nomic-bert.block_count", 1U);
    gguf_set_val_u32(gguf.get(), "nomic-bert.attention.head_count", 1U);
    gguf_set_val_u32(gguf.get(), "nomic-bert.attention.head_count_kv", 1U);
    gguf_set_val_f32(gguf.get(), "nomic-bert.attention.layer_norm_epsilon", 1e-5F);
    gguf_set_val_bool(gguf.get(), "nomic-bert.attention.causal", false);
    gguf_set_val_u32(gguf.get(), "nomic-bert.pooling_type",
                     static_cast<std::uint32_t>(LLAMA_POOLING_TYPE_MEAN));
    gguf_set_val_u32(gguf.get(), "nomic-bert.rope.dimension_count",
                     static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_f32(gguf.get(), "nomic-bert.rope.freq_base", 10000.0F);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(),
                      token_types.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(),
                      scores.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1U);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2U);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0U);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.token_type_count", 2U);

    const ggml_init_params params{
        .mem_size = 1024ULL * 1024ULL,
        .mem_buffer = nullptr,
        .no_alloc = false,
    };
    GgmlCtxPtr ggml{ggml_init(params)};
    EXPECT_NE(ggml, nullptr);

    auto add_1d = [&](const char* name, std::int64_t n0, float fill) {
        ggml_tensor* tensor = ggml_new_tensor_1d(ggml.get(), GGML_TYPE_F32, n0);
        ggml_set_name(tensor, name);
        auto* data = static_cast<float*>(tensor->data);
        std::fill_n(data, n0, fill);
        gguf_add_tensor(gguf.get(), tensor);
    };
    auto add_2d_pattern = [&](const char* name, std::int64_t n0, std::int64_t n1) {
        ggml_tensor* tensor = ggml_new_tensor_2d(ggml.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(tensor, name);
        auto* data = static_cast<float*>(tensor->data);
        const std::size_t total = static_cast<std::size_t>(n0 * n1);
        for (const std::size_t idx : std::views::iota(std::size_t{0}, total)) {
            data[idx] = 0.02F * static_cast<float>(static_cast<int>(idx % 7U) - 3);
        }
        gguf_add_tensor(gguf.get(), tensor);
    };

    add_2d_pattern("token_embd.weight", kEmbd, kVocab);
    add_1d("token_embd_norm.weight", kEmbd, 1.0F);
    add_1d("token_embd_norm.bias", kEmbd, 0.0F);
    add_2d_pattern("blk.0.attn_qkv.weight", kEmbd, 3 * kEmbd);
    add_2d_pattern("blk.0.attn_output.weight", kEmbd, kEmbd);
    add_1d("blk.0.attn_output_norm.weight", kEmbd, 1.0F);
    add_1d("blk.0.attn_output_norm.bias", kEmbd, 0.0F);
    add_2d_pattern("blk.0.ffn_up.weight", kEmbd, kFfn);
    add_2d_pattern("blk.0.ffn_down.weight", kFfn, kEmbd);
    add_2d_pattern("blk.0.ffn_gate.weight", kEmbd, kFfn);
    add_1d("blk.0.layer_output_norm.weight", kEmbd, 1.0F);
    add_1d("blk.0.layer_output_norm.bias", kEmbd, 0.0F);

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("skippy-state-nomic-bert-" + std::to_string(getpid()) + ".gguf");
    EXPECT_TRUE(gguf_write_to_file(gguf.get(), path.c_str(), false));
    return path;
}

} // namespace

TEST(StateLlamaTest, UnifiedMemoryMetalQueryAndResidentRecurrentVerifyGuard) {
    llama_backend_init();
    if (ggml_backend_reg_count() == 0U) {
        ggml_backend_load_all();
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ASSERT_NE(cpu_dev, nullptr);
    EXPECT_FALSE(test_device_has_unified_memory(cpu_dev));

    ggml_backend_dev_t metal_dev = ggml_backend_dev_by_name("MTL0");
    if (metal_dev != nullptr) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(metal_dev);
        ASSERT_NE(reg, nullptr);
        EXPECT_NE(ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_has_unified_memory"),
                  nullptr);
        EXPECT_TRUE(test_device_has_unified_memory(metal_dev));
    }

    const TempFileGuard gguf_file{write_synthetic_mamba_gguf()};

    skippy::llama::StagedOpenConfig cpu_cfg{};
    cpu_cfg.ctx_size = 64U;
    cpu_cfg.lane_count = 1U;
    cpu_cfg.n_batch = 32U;
    cpu_cfg.n_ubatch = 32U;
    cpu_cfg.n_gpu_layers = 0;
    cpu_cfg.selected_backend_device = "CPU";
    cpu_cfg.recurrent_rollback_tokens = 4U;

    {
        const ScopedEnvOverride env_guard{"SKIPPY_RESIDENT_CELLS", nullptr};
        auto cpu_model = skippy::llama::StagedModel::open(gguf_file.path.string(), cpu_cfg);
        ASSERT_TRUE(cpu_model.has_value()) << cpu_model.error().message;
        auto cpu_cache = ResidentPrefixCache::create(cpu_model->llama_context(), 1U);
        ASSERT_TRUE(cpu_cache.has_value()) << cpu_cache.error().message;
        EXPECT_EQ(cpu_cache->resident_cell_capacity(), 0U);
    }

    const auto exercise_resident_cell_sharing = [](skippy::llama::StagedModel& model) {
        auto cache = ResidentPrefixCache::create(model.llama_context(), 1U);
        ASSERT_TRUE(cache.has_value()) << cache.error().message;
        EXPECT_EQ(cache->resident_cell_capacity(), 4U);
        EXPECT_EQ(cache->resident_cells_available(), 4U);

        const std::array<Token, 4> prompt{Token{1}, Token{3}, Token{3}, Token{3}};
        constexpr std::int32_t kCacheSlotDefault = 2;
        constexpr std::int32_t kCacheSlotVerify = 3;

        auto settled = model.create_session();
        ASSERT_TRUE(settled.has_value()) << settled.error().message;
        skippy::SessionState settled_state;
        skippy::llama::NativeBatchScratch batch_scratch;
        const skippy::llama::SingleStepExecutionContext exec_ctx{
            .model = model.llama_model(),
            .ctx = settled->llama_context(),
            .sequence_id = SequenceId{settled->sequence_id()},
            .role = {.stage_range = {0, 1}, .is_filtered_stage = false, .is_terminal_stage = true},
        };
        const auto prefilled =
            skippy::llama::execute_single_step(exec_ctx,
                                               skippy::llama::SingleStepExecutionRequest{
                                                   .kind = skippy::SingleStepKind::Prefill,
                                                   .tokens = prompt,
                                               },
                                               settled_state, batch_scratch);
        ASSERT_TRUE(prefilled.has_value()) << prefilled.error().message;
        const auto settled_n_past =
            skippy::narrow<std::int32_t>(settled_state.position().as_size());
        ASSERT_TRUE(settled_n_past.has_value());
        ASSERT_TRUE(settled->set_position(*settled_n_past).has_value());

        const skippy::llama::VerifyWindowHostState settled_host;
        EXPECT_FALSE(settled_host.tracker().has_inplace_window());
        EXPECT_EQ(skippy::llama::resident_cell_sharing(settled_host),
                  skippy::llama::ResidentCellSharing::Allow);

        const auto settled_pos = SessionPosition::make(settled->position());
        ASSERT_TRUE(settled_pos.has_value());
        const auto saved_default = skippy::llama::save_resident_prefix(
            *cache, settled_host, settled->llama_context(), SequenceId{settled->sequence_id()},
            kCacheSlotDefault, *settled_pos, prompt);
        ASSERT_TRUE(saved_default.has_value()) << saved_default.error().message;
        EXPECT_TRUE(saved_default->uses_resident_cell);
        EXPECT_GT(saved_default->resident_bytes, 0U);
        EXPECT_TRUE(cache->uses_resident_cell(kCacheSlotDefault));
        EXPECT_EQ(cache->resident_cells_available(), 3U);

        skippy::llama::VerifyWindowHostState verify_host;
        const std::array<Token, 2> verify_window{Token{1}, Token{3}};
        const auto verify_bounds = skippy::VerifyWindowBounds::make(skippy::VerifyWindowSpec{
            .token_start = *settled_pos,
            .token_count = verify_window.size(),
        });
        ASSERT_TRUE(verify_bounds.has_value());
        verify_host.tracker().record_inplace(*verify_bounds, verify_window);
        EXPECT_TRUE(verify_host.tracker().has_inplace_window());
        EXPECT_EQ(skippy::llama::resident_cell_sharing(verify_host),
                  skippy::llama::ResidentCellSharing::HostCopyOnly);

        const auto saved_verify = skippy::llama::save_resident_prefix(
            *cache, verify_host, settled->llama_context(), SequenceId{settled->sequence_id()},
            kCacheSlotVerify, *settled_pos, prompt);
        ASSERT_TRUE(saved_verify.has_value()) << saved_verify.error().message;
        EXPECT_FALSE(saved_verify->uses_resident_cell);
        EXPECT_GT(saved_verify->resident_bytes, 0U);
        EXPECT_FALSE(cache->uses_resident_cell(kCacheSlotVerify));
        EXPECT_EQ(cache->resident_cells_available(), 3U);

        const std::array<std::int32_t, 2> slots_to_drop{kCacheSlotVerify, kCacheSlotDefault};
        const auto drop_outcome = cache->drop_sequences(settled->llama_context(), slots_to_drop);
        ASSERT_TRUE(drop_outcome.has_value()) << drop_outcome.error().message;
        const auto expected_used = skippy::llama::memory_used_cells(*settled);
        EXPECT_EQ(drop_outcome->attention_cells_known, expected_used.has_value());
        EXPECT_EQ(drop_outcome->used_attention_cells, expected_used.value_or(0U));
        EXPECT_EQ(cache->resident_cells_available(), 4U);
    };

    {
        const ScopedEnvOverride env_guard{"SKIPPY_RESIDENT_CELLS", "4"};
        auto cpu_model = skippy::llama::StagedModel::open(gguf_file.path.string(), cpu_cfg);
        ASSERT_TRUE(cpu_model.has_value()) << cpu_model.error().message;
        exercise_resident_cell_sharing(*cpu_model);
    }

    if (metal_dev != nullptr && test_device_has_unified_memory(metal_dev)) {
        skippy::llama::StagedOpenConfig metal_cfg{};
        metal_cfg.ctx_size = 64U;
        metal_cfg.lane_count = 1U;
        metal_cfg.n_batch = 32U;
        metal_cfg.n_ubatch = 32U;
        metal_cfg.n_gpu_layers = 99;
        metal_cfg.selected_backend_device = "MTL0";
        metal_cfg.recurrent_rollback_tokens = 4U;

        {
            const ScopedEnvOverride env_guard{"SKIPPY_RESIDENT_CELLS", "0"};
            auto disabled = skippy::llama::StagedModel::open(gguf_file.path.string(), metal_cfg);
            ASSERT_TRUE(disabled.has_value()) << disabled.error().message;
            auto cache = ResidentPrefixCache::create(disabled->llama_context(), 1U);
            ASSERT_TRUE(cache.has_value()) << cache.error().message;
            EXPECT_EQ(cache->resident_cell_capacity(), 0U);
        }

        const ScopedEnvOverride env_guard{"SKIPPY_RESIDENT_CELLS", nullptr};
        auto model = skippy::llama::StagedModel::open(gguf_file.path.string(), metal_cfg);
        ASSERT_TRUE(model.has_value()) << model.error().message;
        exercise_resident_cell_sharing(*model);
    }
}

TEST(StateLlamaTest, MemorylessEncoderSessionResetsAndEmbedsCleanly) {
    llama_backend_init();
    if (ggml_backend_reg_count() == 0U) {
        ggml_backend_load_all();
    }

    const TempFileGuard gguf_file{write_synthetic_nomic_bert_gguf()};
    skippy::llama::StagedOpenConfig cfg{};
    cfg.ctx_size = 256U;
    cfg.lane_count = 1U;
    cfg.n_batch = 256U;
    cfg.n_ubatch = 256U;
    cfg.n_threads = 1;
    cfg.n_threads_batch = 1;
    cfg.n_gpu_layers = 0;
    cfg.selected_backend_device = "CPU";

    auto model = StagedModel::open(gguf_file.path.string(), cfg);
    ASSERT_TRUE(model.has_value()) << model.error().message;
    llama_context* const ctx = model->llama_context();
    ASSERT_NE(ctx, nullptr);
    ASSERT_EQ(llama_get_memory(ctx), nullptr);

    auto session = model->create_session();
    ASSERT_TRUE(session.has_value()) << session.error().message;

    const auto first_reset = session->reset();
    ASSERT_TRUE(first_reset.has_value()) << first_reset.error().message;

    const std::array<llama_token, 3> tokens{1, 3, 2};
    std::array<float, 8> first_embedding{};
    const auto written = session->embed(tokens, first_embedding);
    ASSERT_TRUE(written.has_value()) << written.error().message;
    EXPECT_EQ(*written, 8U);

    double squared_norm = 0.0;
    for (const float value : first_embedding) {
        ASSERT_TRUE(std::isfinite(value));
        squared_norm += static_cast<double>(value) * static_cast<double>(value);
    }
    EXPECT_NEAR(std::sqrt(squared_norm), 1.0, 1e-4);

    const auto second_reset = session->reset();
    ASSERT_TRUE(second_reset.has_value()) << second_reset.error().message;
    EXPECT_EQ(session->position(), 0);

    std::array<float, 8> second_embedding{};
    const auto second_written = session->embed(tokens, second_embedding);
    ASSERT_TRUE(second_written.has_value()) << second_written.error().message;
    EXPECT_EQ(*second_written, 8U);
    for (const std::size_t idx : std::views::iota(std::size_t{0}, first_embedding.size())) {
        EXPECT_NEAR(first_embedding[idx], second_embedding[idx], 1e-5F);
    }

    const std::array<Token, 6> packed_tokens{
        Token{1}, Token{3}, Token{2}, Token{1}, Token{3}, Token{3},
    };
    const std::array<std::size_t, 2> packed_counts{3U, 3U};
    std::array<float, 16> packed_embeddings{};
    const auto packed_dims = skippy::llama::borrowed_session_embed_batch(
        model->llama_model(), ctx,
        skippy::llama::BorrowedEmbedTarget{.seq_id = session->sequence_id(), .lane_count = 1U},
        packed_tokens, packed_counts, packed_embeddings);
    ASSERT_TRUE(packed_dims.has_value()) << packed_dims.error().message;
    EXPECT_EQ(*packed_dims, 8U);
    for (const std::size_t idx : std::views::iota(std::size_t{0}, first_embedding.size())) {
        EXPECT_NEAR(first_embedding[idx], packed_embeddings[idx], 1e-5F);
    }
    ASSERT_TRUE(session->reset().has_value());

    EXPECT_TRUE(skippy::llama::quiesced_memory_seq_rm(
        skippy::llama::quiesce(*ctx), skippy::SequenceTarget::one(skippy::ValidSequenceId::zero()),
        skippy::PositionRange::all()));
    const auto trimmed = skippy::llama::borrowed_trim_sequence(ctx, SequenceId{0}, 0);
    ASSERT_TRUE(trimmed.has_value()) << trimmed.error().message;
}

[[nodiscard]] std::filesystem::path write_synthetic_mellum_mtp_gguf() {
    constexpr std::int64_t kEmbd = 8;
    constexpr std::int64_t kFfnExp = 16;
    constexpr std::int64_t kExpert = 2;
    constexpr std::int64_t kVocab = 4;

    StateGgufPtr gguf{gguf_init_empty()};
    std::array<const char*, 4> tokens{"<unk>", "<s>", "</s>", "a"};
    const std::array<std::int32_t, 4> token_types{2, 3, 3, 1};
    const std::array<float, 4> scores{};

    gguf_set_val_str(gguf.get(), "general.architecture", "mellum");
    gguf_set_val_u32(gguf.get(), "mellum.vocab_size", static_cast<std::uint32_t>(kVocab));
    gguf_set_val_u32(gguf.get(), "mellum.context_length", 64U);
    gguf_set_val_u32(gguf.get(), "mellum.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(gguf.get(), "mellum.feed_forward_length", static_cast<std::uint32_t>(kFfnExp));
    gguf_set_val_u32(gguf.get(), "mellum.expert_feed_forward_length",
                     static_cast<std::uint32_t>(kFfnExp));
    gguf_set_val_u32(gguf.get(), "mellum.expert_count", static_cast<std::uint32_t>(kExpert));
    gguf_set_val_u32(gguf.get(), "mellum.expert_used_count", 1U);
    gguf_set_val_u32(gguf.get(), "mellum.block_count", 2U);
    gguf_set_val_u32(gguf.get(), "mellum.nextn_predict_layers", 1U);
    gguf_set_val_u32(gguf.get(), "mellum.attention.head_count", 1U);
    gguf_set_val_u32(gguf.get(), "mellum.attention.head_count_kv", 1U);
    gguf_set_val_f32(gguf.get(), "mellum.attention.layer_norm_rms_epsilon", 1e-5F);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(),
                      token_types.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(),
                      scores.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1U);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2U);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0U);

    const ggml_init_params params{
        .mem_size = 2ULL * 1024ULL * 1024ULL,
        .mem_buffer = nullptr,
        .no_alloc = false,
    };
    GgmlCtxPtr ggml{ggml_init(params)};
    EXPECT_NE(ggml, nullptr);

    auto add_1d = [&](const std::string& name, std::int64_t n0, float fill) {
        ggml_tensor* tensor = ggml_new_tensor_1d(ggml.get(), GGML_TYPE_F32, n0);
        ggml_set_name(tensor, name.c_str());
        std::fill_n(static_cast<float*>(tensor->data), n0, fill);
        gguf_add_tensor(gguf.get(), tensor);
    };
    auto add_2d = [&](const std::string& name, std::int64_t n0, std::int64_t n1, float fill) {
        ggml_tensor* tensor = ggml_new_tensor_2d(ggml.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(tensor, name.c_str());
        std::fill_n(static_cast<float*>(tensor->data), n0 * n1, fill);
        gguf_add_tensor(gguf.get(), tensor);
    };
    auto add_3d = [&](const std::string& name, std::int64_t n0, std::int64_t n1, std::int64_t n2,
                      float fill) {
        ggml_tensor* tensor = ggml_new_tensor_3d(ggml.get(), GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(tensor, name.c_str());
        std::fill_n(static_cast<float*>(tensor->data), n0 * n1 * n2, fill);
        gguf_add_tensor(gguf.get(), tensor);
    };

    add_2d("token_embd.weight", kEmbd, kVocab, 0.01F);
    add_1d("output_norm.weight", kEmbd, 1.0F);
    add_2d("output.weight", kEmbd, kVocab, 0.01F);

    for (const int idx : {0, 1}) {
        const std::string prefix = "blk." + std::to_string(idx) + ".";
        add_1d(prefix + "attn_norm.weight", kEmbd, 1.0F);
        add_2d(prefix + "attn_q.weight", kEmbd, kEmbd, 0.01F);
        add_2d(prefix + "attn_k.weight", kEmbd, kEmbd, 0.01F);
        add_2d(prefix + "attn_v.weight", kEmbd, kEmbd, 0.01F);
        add_2d(prefix + "attn_output.weight", kEmbd, kEmbd, 0.01F);
        add_1d(prefix + "attn_q_norm.weight", kEmbd, 1.0F);
        add_1d(prefix + "attn_k_norm.weight", kEmbd, 1.0F);
        add_1d(prefix + "ffn_norm.weight", kEmbd, 1.0F);
        add_2d(prefix + "ffn_gate_inp.weight", kEmbd, kExpert, 0.01F);
        add_3d(prefix + "ffn_gate_exps.weight", kEmbd, kFfnExp, kExpert, 0.01F);
        add_3d(prefix + "ffn_down_exps.weight", kFfnExp, kEmbd, kExpert, 0.01F);
        add_3d(prefix + "ffn_up_exps.weight", kEmbd, kFfnExp, kExpert, 0.01F);
    }
    add_2d("blk.1.nextn.eh_proj.weight", 2 * kEmbd, kEmbd, 0.01F);
    add_1d("blk.1.nextn.enorm.weight", kEmbd, 1.0F);
    add_1d("blk.1.nextn.hnorm.weight", kEmbd, 1.0F);
    add_1d("blk.1.nextn.shared_head_norm.weight", kEmbd, 1.0F);

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("skippy-state-mellum-mtp-" + std::to_string(getpid()) + ".gguf");
    EXPECT_TRUE(gguf_write_to_file(gguf.get(), path.c_str(), false));
    return path;
}

TEST(StateLlamaTest, IntegratedMtpSessionResetClearsSidecarMemory) {
    llama_backend_init();
    if (ggml_backend_reg_count() == 0U) {
        ggml_backend_load_all();
    }

    const TempFileGuard gguf_file{write_synthetic_mellum_mtp_gguf()};

    skippy::llama::StagedOpenConfig cfg{};
    cfg.ctx_size = 64U;
    cfg.lane_count = 1U;
    cfg.n_batch = 32U;
    cfg.n_ubatch = 32U;
    cfg.n_threads = 1;
    cfg.n_threads_batch = 1;
    cfg.n_gpu_layers = 0;
    cfg.mtp_source = skippy::MtpSourceMode::Integrated;
    cfg.selected_backend_device = "CPU";

    auto model = StagedModel::open(gguf_file.path.string(), cfg);
    ASSERT_TRUE(model.has_value()) << model.error().message;

    llama_context* const target_ctx = model->llama_context();
    llama_context* const mtp_ctx = skippy::llama::companion_mtp_context(target_ctx);
    ASSERT_NE(target_ctx, nullptr);
    ASSERT_NE(mtp_ctx, nullptr);

    auto session = model->create_session();
    ASSERT_TRUE(session.has_value()) << session.error().message;
    const SequenceId seq_id{session->sequence_id()};
    const skippy::llama::MtpTargetHandles mtp_handles{
        .target_ctx = target_ctx,
        .mtp_ctx = mtp_ctx,
        .sequence_id = seq_id,
        .is_terminal_stage = true,
    };
    const auto mtp_caps = skippy::llama::inspect_mtp_capabilities(mtp_handles);
    ASSERT_TRUE(mtp_caps.has_value()) << mtp_caps.error().message;
    EXPECT_FALSE(mtp_caps->shares_target_memory());
    ASSERT_TRUE(mtp_caps->target_hidden_width.has_value());

    skippy::llama::VerifyWindowHostState host;
    skippy::SessionState session_state;
    skippy::llama::NativeBatchScratch scratch;
    const skippy::llama::SingleStepExecutionContext exec_ctx{
        .model = model->llama_model(),
        .ctx = target_ctx,
        .sequence_id = seq_id,
        .role = {.stage_range = {0, 1}, .is_filtered_stage = false, .is_terminal_stage = true},
    };
    const std::array<Token, 1> tok0{Token{3}};

    auto mtp_state = skippy::MtpPrefixState::make(*mtp_caps->target_hidden_width);
    ASSERT_TRUE(mtp_state.has_value());

    // Step 1: decode at pos 0 and sync sidecar (simulates warmup_generation_graph).
    ASSERT_TRUE(skippy::llama::execute_single_step(
                    exec_ctx,
                    skippy::llama::SingleStepExecutionRequest{
                        .kind = skippy::SingleStepKind::Decode, .tokens = tok0},
                    session_state, scratch)
                    .has_value());
    ASSERT_TRUE(skippy::llama::sync_target_inputs(
                    mtp_handles,
                    skippy::llama::MtpSyncInput{.token_ids = tok0,
                                                .token_count = 1U,
                                                .token_start = SessionPosition::zero()},
                    *mtp_state, host.mtp_scratch())
                    .has_value());

    // Reset session + host state; sidecar KV cache for seq 0 must also be cleared.
    ASSERT_TRUE(session->reset().has_value());
    session_state.reset();
    host.reset();
    mtp_state->clear(SessionPosition::zero());

    // Step 2: repeat decode at pos 0; before the fix mtp_ctx rejects Y=0 because X=0 remained.
    ASSERT_TRUE(skippy::llama::execute_single_step(
                    exec_ctx,
                    skippy::llama::SingleStepExecutionRequest{
                        .kind = skippy::SingleStepKind::Decode, .tokens = tok0},
                    session_state, scratch)
                    .has_value());
    const auto second_sync = skippy::llama::sync_target_inputs(
        mtp_handles,
        skippy::llama::MtpSyncInput{
            .token_ids = tok0, .token_count = 1U, .token_start = SessionPosition::zero()},
        *mtp_state, host.mtp_scratch());
    ASSERT_TRUE(second_sync.has_value()) << second_sync.error().message;
}

} // namespace
