#include "llama/kv_pages.h"
#include "llama/resident_prefix.h"
#include "llama/verify_window.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

namespace {

using skippy::SequenceId;
using skippy::SessionPosition;
using skippy::Token;
using skippy::llama::CheckpointImportSpec;
using skippy::llama::GgmlPinnedBuffer;
using skippy::llama::KvPageQuerySpec;
using skippy::llama::ResidentCacheSeqId;
using skippy::llama::ResidentPrefixLength;
using skippy::llama::ResidentPrefixSession;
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
static_assert(!std::is_copy_constructible_v<ResidentPrefixSession>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixSession>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixSession>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixSession>);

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

    const std::array<Token, 2> tokens{Token{1}, Token{2}};
    expect_invalid(skippy::llama::reserve_resident_checkpoints(empty_model, 4096));
    expect_invalid(
        skippy::llama::create_session_from_resident_prefix(empty_model, *seq_id, tokens));

    StagedSession empty_session;
    ResidentPrefixSession empty_resident_session;
    EXPECT_FALSE(static_cast<bool>(empty_resident_session));
    EXPECT_EQ(empty_resident_session.native(), nullptr);
    EXPECT_EQ(empty_resident_session.batch_width(), 0U);
    expect_invalid(empty_resident_session.reset());

    const KvPageQuerySpec query{.layers = StateRangeSpec{.layer_start = 0, .layer_end = 1},
                                .token_start = 0,
                                .token_count = 2};
    skippy_kv_page_desc out_desc{};
    std::array<std::byte, 32> scratch{};

    expect_invalid(skippy::llama::save_resident_prefix(empty_session, *seq_id, *prefix_len));
    expect_invalid(skippy::llama::restore_resident_prefix(empty_session, *seq_id, tokens));
    expect_invalid(skippy::llama::export_resident_kv_page(empty_session, *seq_id, query));
    expect_invalid(skippy::llama::export_resident_kv_page_into(empty_session, *seq_id, query,
                                                               out_desc, scratch));
    expect_invalid(skippy::llama::export_resident_recurrent_state(empty_session, *seq_id));
    expect_invalid(
        skippy::llama::export_resident_recurrent_state_into(empty_session, *seq_id, scratch));
    expect_invalid(skippy::llama::resident_prefix_bytes(empty_session, *seq_id));
    expect_invalid(skippy::llama::memory_used_cells(empty_session));
    expect_invalid(skippy::llama::drop_resident_sequence(empty_session, *seq_id));

    expect_invalid(
        skippy::llama::save_resident_prefix(empty_resident_session, *seq_id, *prefix_len));
    expect_invalid(skippy::llama::restore_resident_prefix(empty_resident_session, *seq_id, tokens));
    expect_invalid(skippy::llama::export_resident_kv_page(empty_resident_session, *seq_id, query));
    expect_invalid(skippy::llama::export_resident_recurrent_state(empty_resident_session, *seq_id));
    expect_invalid(skippy::llama::resident_prefix_bytes(empty_resident_session, *seq_id));
    expect_invalid(skippy::llama::memory_used_cells(empty_resident_session));
    expect_invalid(skippy::llama::drop_resident_sequence(empty_resident_session, *seq_id));
}

TEST(StateLlamaTest, KvPagesAndSequenceStateRejectInvalidSessionsAndBorrowedArgs) {
    StagedSession empty_session;
    ResidentPrefixSession empty_resident_session;
    const StateRangeSpec range{.layer_start = 0, .layer_end = 1};
    const KvPageQuerySpec query{.layers = range, .token_start = 0, .token_count = 2};
    const skippy_kv_page_desc page_desc{};
    skippy_kv_page_desc out_desc{};
    std::array<std::byte, 16> payload{};
    const std::array<skippy_cachegen_record_v1, 1> records{};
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

    expect_invalid(skippy::llama::export_state(empty_resident_session, range));
    expect_invalid(skippy::llama::import_checkpoint(empty_resident_session, checkpoint));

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
}

TEST(StateLlamaTest, VerifyWindowRejectsInvalidSessionsAndBorrowedArgs) {
    StagedSession empty_session;
    ResidentPrefixSession empty_resident_session;
    const std::array<Token, 2> tokens{Token{1}, Token{2}};
    const VerifyFrameRequest request{.tokens = tokens};
    const auto pos = SessionPosition::make(1);
    ASSERT_TRUE(pos.has_value());
    const VerifyRetireSpec retire{.token_start = 0, .token_count = 2};

    expect_invalid(skippy::llama::verify_tokens(empty_session, tokens));
    expect_invalid(skippy::llama::verify_tokens_frame_sampled(empty_session, request));
    expect_invalid(skippy::llama::trim_session(empty_session, *pos));
    expect_invalid(skippy::llama::retire_verify_checkpoint(empty_session, retire));
    expect_invalid(skippy::llama::verify_rollback_counts(empty_session));

    expect_invalid(skippy::llama::verify_tokens(empty_resident_session, tokens));
    expect_invalid(skippy::llama::verify_tokens_frame_sampled(empty_resident_session, request));
    expect_invalid(skippy::llama::trim_session(empty_resident_session, *pos));
    expect_invalid(skippy::llama::retire_verify_checkpoint(empty_resident_session, retire));
    expect_invalid(skippy::llama::verify_rollback_counts(empty_resident_session));

    alignas(64) std::array<std::byte, 64> dummy_storage{};
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());
    expect_invalid(skippy::llama::borrowed_trim_sequence(nullptr, SequenceId{0}, 0));
    expect_invalid(skippy::llama::borrowed_trim_sequence(fake_ctx, SequenceId{-1}, 0));
}

} // namespace
