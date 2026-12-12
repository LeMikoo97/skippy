#include "llama/kv_pages.h"
#include "llama/quiesced_context.h"
#include "llama/resident_prefix.h"
#include "llama/verify_window.h"
#include "state_wire.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama-stage.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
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
using skippy::llama::ResidentPrefixCache;
using skippy::llama::ResidentPrefixLength;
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

} // namespace
