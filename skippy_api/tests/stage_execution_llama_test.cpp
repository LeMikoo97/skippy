#include "llama/stage_execution.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ActivationBlockSpec;
using skippy::ActivationBoundarySpec;
using skippy::ActivationFrameDescriptor;
using skippy::ActivationIdentity;
using skippy::ActivationInputValidationRequest;
using skippy::ActivationPartDescriptor;
using skippy::ActivationPartRank;
using skippy::ActivationPartSpec;
using skippy::CausalReadoutSpec;
using skippy::ExecutionDependencyCheckInputs;
using skippy::ExecutionPhaseHint;
using skippy::ExecutionProfileSelection;
using skippy::ExportSliceTransferKind;
using skippy::LayerRange;
using skippy::OutputFramePlanRequest;
using skippy::PromptGeneratedBoundary;
using skippy::SamplerKind;
using skippy::SequenceId;
using skippy::SessionPosition;
using skippy::SessionState;
using skippy::SingleStepKind;
using skippy::StageExecutionContract;
using skippy::StageExecutionError;
using skippy::StageExecutionRole;
using skippy::Token;
using skippy::TokenAxis;
using skippy::TopLogprobCount;
using skippy::llama::BatchedExportSliceTarget;
using skippy::llama::BatchExecutionTarget;
using skippy::llama::BatchIterationResult;
using skippy::llama::BatchSampledOutcome;
using skippy::llama::ChatSampler;
using skippy::llama::ChatSamplerConfig;
using skippy::llama::LegacyBatchExecutionTarget;
using skippy::llama::NativeBatchLane;
using skippy::llama::NativeBatchRow;
using skippy::llama::NativeBatchScratch;
using skippy::llama::NativeExecutionError;
using skippy::llama::NativeExecutionFailure;
using skippy::llama::NativeIterationItem;
using skippy::llama::NativeStageEnvironmentSpec;
using skippy::llama::PosPerEmbedding;
using skippy::llama::SampleThreadCap;
using skippy::llama::SingleStepExecutionContext;
using skippy::llama::SingleStepExecutionRequest;
using skippy::llama::SingleStepExecutionResult;

// ---- T12 Negative Compilation Pins ------------------------------------------

static_assert(!std::is_default_constructible_v<SampleThreadCap>);
static_assert(!std::is_constructible_v<SampleThreadCap, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<SampleThreadCap>);

static_assert(!std::is_default_constructible_v<PosPerEmbedding>);
static_assert(!std::is_constructible_v<PosPerEmbedding, std::int32_t>);
static_assert(std::is_trivially_copyable_v<PosPerEmbedding>);

static_assert(!std::is_default_constructible_v<NativeBatchRow>);
static_assert(!std::is_constructible_v<NativeBatchRow, std::int32_t>);
static_assert(!std::is_constructible_v<NativeBatchRow, std::size_t>);
static_assert(std::is_trivially_copyable_v<NativeBatchRow>);

static_assert(!std::is_copy_constructible_v<NativeBatchScratch>);
static_assert(!std::is_copy_assignable_v<NativeBatchScratch>);
static_assert(std::is_nothrow_move_constructible_v<NativeBatchScratch>);
static_assert(std::is_nothrow_move_assignable_v<NativeBatchScratch>);
static_assert(std::is_nothrow_destructible_v<NativeBatchScratch>);

static_assert(!std::is_copy_constructible_v<SingleStepExecutionResult>);
static_assert(std::is_nothrow_move_constructible_v<SingleStepExecutionResult>);
static_assert(std::is_nothrow_destructible_v<SingleStepExecutionResult>);

static_assert(!std::is_copy_constructible_v<BatchIterationResult>);
static_assert(std::is_nothrow_move_constructible_v<BatchIterationResult>);
static_assert(std::is_nothrow_destructible_v<BatchIterationResult>);
static_assert(std::is_trivially_copyable_v<BatchSampledOutcome>);

static_assert(SampleThreadCap::auto_pool().raw() == 0U);
static_assert(SampleThreadCap::inline_only().is_inline());
static_assert(SampleThreadCap::capped(0U) ==
              std::unexpected(NativeExecutionError::InvalidArgument));
static_assert(PosPerEmbedding::make(0) == std::unexpected(NativeExecutionError::InvalidArgument));
static_assert(NativeBatchRow::make(-1) == std::unexpected(NativeExecutionError::InvalidArgument));

// ---- Borrow Lifetime Negative Concept Checks --------------------------------

template <typename T>
concept ScratchBorrowsOfLvalue = requires(T& s, const T& cs) {
    cs.tokens();
    cs.positions();
    cs.logits_flags();
    s.native_batch();
};
template <typename T>
concept ScratchTokensOfTemp = requires(T s) { std::move(s).tokens(); };
template <typename T>
concept ScratchPositionsOfTemp = requires(T s) { std::move(s).positions(); };
template <typename T>
concept ScratchLogitsOfTemp = requires(T s) { std::move(s).logits_flags(); };
template <typename T>
concept ScratchNativeOfTemp = requires(T s) { std::move(s).native_batch(); };
static_assert(ScratchBorrowsOfLvalue<NativeBatchScratch>);
static_assert(!ScratchTokensOfTemp<NativeBatchScratch>);
static_assert(!ScratchPositionsOfTemp<NativeBatchScratch>);
static_assert(!ScratchLogitsOfTemp<NativeBatchScratch>);
static_assert(!ScratchNativeOfTemp<NativeBatchScratch>);

template <typename T>
concept SingleResultOfLvalue = requires(const T& r) {
    r.plan();
    r.logprobs();
};
template <typename T>
concept SingleResultPlanOfTemp = requires(T r) { std::move(r).plan(); };
template <typename T>
concept SingleResultLogprobsOfTemp = requires(T r) { std::move(r).logprobs(); };
static_assert(SingleResultOfLvalue<SingleStepExecutionResult>);
static_assert(!SingleResultPlanOfTemp<SingleStepExecutionResult>);
static_assert(!SingleResultLogprobsOfTemp<SingleStepExecutionResult>);

template <typename T>
concept BatchResultOfLvalue = requires(const T& r) {
    r.plan();
    r.sampled_request_indices();
    r.predicted_tokens();
    r.sampled_outcomes();
    r.sampled_logprobs();
    r.signals();
};
template <typename T>
concept BatchResultPlanOfTemp = requires(T r) { std::move(r).plan(); };
template <typename T>
concept BatchResultPredOfTemp = requires(T r) { std::move(r).predicted_tokens(); };
template <typename T>
concept BatchResultOutcomesOfTemp = requires(T r) { std::move(r).sampled_outcomes(); };
template <typename T>
concept BatchResultSignalsOfTemp = requires(T r) { std::move(r).signals(); };
static_assert(BatchResultOfLvalue<BatchIterationResult>);
static_assert(!BatchResultPlanOfTemp<BatchIterationResult>);
static_assert(!BatchResultPredOfTemp<BatchIterationResult>);
static_assert(!BatchResultOutcomesOfTemp<BatchIterationResult>);
static_assert(!BatchResultSignalsOfTemp<BatchIterationResult>);

// ---- Synthetic Model & Layout Helpers ---------------------------------------

struct GgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};
using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

struct GgmlCtxDeleter {
    void operator()(ggml_context* ctx) const noexcept {
        if (ctx != nullptr) ggml_free(ctx);
    }
};
using GgmlCtxPtr = std::unique_ptr<ggml_context, GgmlCtxDeleter>;

struct GgmlBackendDeleter {
    void operator()(ggml_backend_t backend) const noexcept {
        if (backend != nullptr) ggml_backend_free(backend);
    }
};
using GgmlBackendPtr = std::unique_ptr<ggml_backend, GgmlBackendDeleter>;

struct GgmlBackendBufferDeleter {
    void operator()(ggml_backend_buffer_t buffer) const noexcept {
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
    }
};
using GgmlBackendBufferPtr = std::unique_ptr<ggml_backend_buffer, GgmlBackendBufferDeleter>;

struct SyntheticModel {
    llama_model_ptr model;
    llama_context_ptr ctx;
    const llama_vocab* vocab = nullptr;
    std::int32_t n_vocab = 0;
};

void fill_synthetic_tensor(ggml_tensor* tensor, void* /*userdata*/) {
    const std::int64_t n_elem = ggml_nelements(tensor);
    std::vector<float> values(static_cast<std::size_t>(n_elem), 0.01F);
    if (std::string_view(tensor->name) == "output.weight") {
        const auto n_embd = static_cast<std::size_t>(tensor->ne[0]);
        const auto n_vocab = static_cast<std::size_t>(tensor->ne[1]);
        std::ranges::for_each(std::views::iota(std::size_t{0}, n_vocab), [&](std::size_t row) {
            const float val = (static_cast<float>(row) + 1.0F) * 0.05F;
            std::fill_n(values.data() + (row * n_embd), n_embd, val);
        });
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

SyntheticModel make_synthetic_model(std::uint32_t n_seq_max = 4U, std::uint32_t n_batch = 16U) {
    llama_backend_init();

    std::array<const char*, 16> tokens{
        "<unk>", "<s>", "</s>", "a", "b",   "{",   "}", "\"",
        ":",     "0",   "1",    " ", "foo", "bar", "x", "y",
    };
    const std::array<std::int32_t, 16> token_types{
        2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    };
    std::array<float, 16> scores{};

    GgufPtr meta{gguf_init_empty()};
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", static_cast<std::uint32_t>(tokens.size()));
    gguf_set_val_u32(meta.get(), "llama.context_length", 64U);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 32U);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 64U);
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
        llama_model_init_from_user(meta.get(), fill_synthetic_tensor, nullptr, mparams)};
    if (!model) return {};

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64U;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.n_seq_max = n_seq_max;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;

    llama_context_ptr ctx{llama_init_from_model(model.get(), cparams)};
    if (!ctx) return {};

    const llama_vocab* const vocab = llama_model_get_vocab(model.get());
    const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);
    return SyntheticModel{
        .model = std::move(model),
        .ctx = std::move(ctx),
        .vocab = vocab,
        .n_vocab = n_vocab,
    };
}

ActivationIdentity make_identity(std::uint8_t seed) {
    std::array<std::uint8_t, skippy::kActivationIdentityBytes> raw{};
    raw.fill(seed);
    const auto id = ActivationIdentity::from_bytes(raw);
    if (!id.has_value()) std::abort();
    return *id;
}

ActivationBoundarySpec make_boundary(std::uint8_t frontier_seed, std::uint8_t part_seed,
                                     std::int64_t hidden) {
    const auto rank = ActivationPartRank::make(2U);
    const auto block = ActivationBlockSpec::make(static_cast<std::uint32_t>(GGML_TYPE_F32), 1U, 4U);
    if (!rank.has_value() || !block.has_value()) std::abort();
    const auto axis = TokenAxis::make(1, *rank);
    if (!axis.has_value()) std::abort();

    const ActivationPartSpec spec{
        .identity = make_identity(part_seed),
        .block_spec = *block,
        .rank = *rank,
        .token_axis = *axis,
        .optional = false,
        .dimensions = {hidden, -1, 0, 0},
    };
    const auto boundary = ActivationBoundarySpec::make(skippy::kActivationBoundaryDescVersion,
                                                       make_identity(frontier_seed),
                                                       std::array<ActivationPartSpec, 1>{spec});
    if (!boundary.has_value()) std::abort();
    return *boundary;
}

ActivationFrameDescriptor make_frame_desc(const ActivationBoundarySpec& boundary,
                                          std::int32_t producer_stage, std::int32_t layer_start,
                                          std::int32_t layer_end, std::uint32_t tokens,
                                          std::int64_t hidden, std::vector<std::uint8_t>& payload) {
    const ActivationPartSpec& spec = boundary.parts()[0];
    const std::array<std::int64_t, skippy::kMaxActivationDims> dims{
        hidden, static_cast<std::int64_t>(tokens), 0, 0};
    const auto layout = skippy::compute_packed_part_layout(spec.block_spec, spec.rank, dims);
    if (!layout.has_value()) std::abort();
    const ActivationPartDescriptor part{
        .identity = spec.identity,
        .block_spec = spec.block_spec,
        .rank = spec.rank,
        .token_axis = spec.token_axis,
        .optional = false,
        .dimensions = dims,
        .byte_strides = layout->byte_strides,
        .payload_offset = 0U,
        .payload_bytes = layout->payload_bytes,
    };
    payload.assign(static_cast<std::size_t>(layout->payload_bytes), std::uint8_t{0x3C});
    return ActivationFrameDescriptor::from_spec({
        .version = skippy::kActivationFrameVersion,
        .producer_stage_index = producer_stage,
        .layer_start = layer_start,
        .layer_end = layer_end,
        .token_count = tokens,
        .sequence_count = 1U,
        .frontier_identity = boundary.frontier_identity(),
        .parts = {part},
        .payload_bytes = layout->payload_bytes,
    });
}

ChatSampler make_greedy_sampler(const llama_vocab& vocab, bool record_logprobs = false) {
    ChatSamplerConfig cfg{};
    cfg.policy.flags.enabled = true;
    cfg.policy.flags.record_logprobs = record_logprobs;
    cfg.policy.temperature = 0.0F;
    auto sampler = ChatSampler::create(vocab, cfg);
    if (!sampler.has_value()) std::abort();
    return std::move(*sampler);
}

TEST(StageExecutionLlamaTest, RejectsNullHandlesInvalidGeometryAndContractMismatches) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    const auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());

    EXPECT_EQ(PosPerEmbedding::from_model(nullptr).error(), NativeExecutionError::InvalidArgument);
    EXPECT_EQ(skippy::llama::inspect_stage_capabilities(nullptr, fake_ctx).error().code,
              NativeExecutionError::InvalidArgument);
    EXPECT_EQ(skippy::llama::inspect_stage_capabilities(fake_model, nullptr).error().code,
              NativeExecutionError::InvalidArgument);
    EXPECT_EQ(skippy::llama::build_batch_stage_environment(nullptr, fake_ctx, {}).error().code,
              NativeExecutionError::InvalidArgument);

    const std::array<std::string_view, 1> ok_params{"blk.0.attn_q"};
    const std::array<std::string_view, 1> wrong_params{"blk.0.other"};
    const auto contract = StageExecutionContract::make({
        .version = StageExecutionContract::kSupportedVersion,
        .range = LayerRange{.start = 0, .end = 1},
        .decoder = ok_params,
        .auxiliary = {},
    });
    ASSERT_TRUE(contract.has_value());
    EXPECT_TRUE(
        skippy::llama::validate_stage_contract(ExecutionDependencyCheckInputs{
                                                   .stage_range = {0, 1},
                                                   .contract = *contract,
                                                   .profile = ExecutionProfileSelection::decoder(),
                                                   .resident_tensor_names = ok_params,
                                                   .realized_parameters = ok_params,
                                               })
            .has_value());
    const auto contract_fail =
        skippy::llama::validate_stage_contract(ExecutionDependencyCheckInputs{
            .stage_range = {0, 1},
            .contract = *contract,
            .profile = ExecutionProfileSelection::decoder(),
            .resident_tensor_names = ok_params,
            .realized_parameters = wrong_params,
        });
    ASSERT_FALSE(contract_fail.has_value());
    EXPECT_EQ(contract_fail.error().code, NativeExecutionError::ContractValidationFailed);
    ASSERT_FALSE(contract_fail.error().plan_status.has_value());
    EXPECT_EQ(contract_fail.error().plan_status.error(),
              StageExecutionError::RealizedDependencyMismatch);

    const SyntheticModel fixture = make_synthetic_model(2U, 4U);
    ASSERT_NE(fixture.model, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);

    const auto caps =
        skippy::llama::inspect_stage_capabilities(fixture.model.get(), fixture.ctx.get());
    ASSERT_TRUE(caps.has_value()) << caps.error().message;
    EXPECT_EQ(caps->pos_per_embd.as_i32(), 1);
    EXPECT_EQ(caps->n_batch, 4U);
    EXPECT_EQ(caps->n_ubatch, 4U);
    EXPECT_EQ(caps->n_seq_max, 2U);
    EXPECT_TRUE(caps->readout.supports_causal_readout());
    EXPECT_EQ(caps->readout.vocabulary_size, fixture.n_vocab);

    NativeBatchScratch scratch;
    SessionState state;
    const std::array<Token, 2> two_tokens{Token{1}, Token{3}};
    const std::array<Token, 5> oversized_tokens{Token{1}, Token{3}, Token{4}, Token{5}, Token{6}};
    const SingleStepExecutionContext exec_ctx{
        .model = fixture.model.get(),
        .ctx = fixture.ctx.get(),
        .sequence_id = SequenceId{0},
        .role = {.stage_range = {0, 1}, .is_filtered_stage = false, .is_terminal_stage = true},
    };

    // Empty tokens rejected by plan_single_step.
    const auto empty_res = skippy::llama::execute_single_step(
        exec_ctx, {.kind = SingleStepKind::Prefill, .tokens = {}}, state, scratch);
    ASSERT_FALSE(empty_res.has_value());
    EXPECT_EQ(empty_res.error().code, NativeExecutionError::PlanRejected);
    ASSERT_FALSE(empty_res.error().plan_status.has_value());
    EXPECT_EQ(empty_res.error().plan_status.error(), StageExecutionError::EmptyTokenInput);

    // Tokens exceeding n_batch rejected before llama_decode.
    const auto over_batch = skippy::llama::execute_single_step(
        exec_ctx, {.kind = SingleStepKind::Prefill, .tokens = oversized_tokens}, state, scratch);
    ASSERT_FALSE(over_batch.has_value());
    EXPECT_EQ(over_batch.error().code, NativeExecutionError::BatchCapacityExceeded);

    // Out-of-bounds sequence id rejected before llama_decode.
    SingleStepExecutionContext bad_seq_ctx = exec_ctx;
    bad_seq_ctx.sequence_id = SequenceId{2};
    const auto bad_seq = skippy::llama::execute_single_step(
        bad_seq_ctx, {.kind = SingleStepKind::Prefill, .tokens = two_tokens}, state, scratch);
    ASSERT_FALSE(bad_seq.has_value());
    EXPECT_EQ(bad_seq.error().code, NativeExecutionError::InvalidArgument);

    // Sampling without sampler rejected.
    const auto no_sampler =
        skippy::llama::execute_single_step(exec_ctx,
                                           {.kind = SingleStepKind::Decode,
                                            .tokens = std::span{two_tokens}.first(1),
                                            .want_predicted_token = true},
                                           state, scratch);
    ASSERT_FALSE(no_sampler.has_value());
    EXPECT_EQ(no_sampler.error().code, NativeExecutionError::InvalidArgument);

    // Reset-required session rejected.
    state.mark_reset_required();
    const auto reset_req = skippy::llama::execute_single_step(
        exec_ctx, {.kind = SingleStepKind::Prefill, .tokens = two_tokens}, state, scratch);
    ASSERT_FALSE(reset_req.has_value());
    EXPECT_EQ(reset_req.error().code, NativeExecutionError::ResetRequired);
    state.reset();

    // Contract mismatch on execute_single_step.
    SingleStepExecutionContext bad_contract_ctx = exec_ctx;
    bad_contract_ctx.contract = *contract;
    bad_contract_ctx.resident_tensor_names = ok_params;
    bad_contract_ctx.realized_parameters = wrong_params;
    const auto bad_contract = skippy::llama::execute_single_step(
        bad_contract_ctx, {.kind = SingleStepKind::Prefill, .tokens = two_tokens}, state, scratch);
    ASSERT_FALSE(bad_contract.has_value());
    EXPECT_EQ(bad_contract.error().code, NativeExecutionError::ContractValidationFailed);

    // Downstream filtered stage without activation input and with valid frame (Unsupported).
    const ActivationBoundarySpec boundary = make_boundary(7U, 9U, 4);
    std::vector<std::uint8_t> frame_payload;
    const ActivationFrameDescriptor valid_frame =
        make_frame_desc(boundary, 0, 0, 1, 2U, 4, frame_payload);
    SingleStepExecutionContext filtered_ctx = exec_ctx;
    filtered_ctx.role = {
        .stage_range = {1, 2}, .is_filtered_stage = true, .is_terminal_stage = true};

    const auto missing_frame = skippy::llama::execute_single_step(
        filtered_ctx, {.kind = SingleStepKind::Prefill, .tokens = two_tokens}, state, scratch);
    ASSERT_FALSE(missing_frame.has_value());
    EXPECT_EQ(missing_frame.error().code, NativeExecutionError::PlanRejected);
    ASSERT_FALSE(missing_frame.error().plan_status.has_value());
    EXPECT_EQ(missing_frame.error().plan_status.error(),
              StageExecutionError::ActivationInputRequired);

    const auto bad_frame =
        skippy::llama::execute_single_step(filtered_ctx,
                                           {.kind = SingleStepKind::Prefill,
                                            .tokens = two_tokens,
                                            .activation_input =
                                                ActivationInputValidationRequest{
                                                    .boundary = boundary,
                                                    .is_source_stage = false,
                                                    .stage_layer_start = 1,
                                                    .expected_token_count = 2U,
                                                    .expected_sequence_count = 1U,
                                                    .input_desc = valid_frame,
                                                    .input_payload = {},
                                                }},
                                           state, scratch);
    ASSERT_FALSE(bad_frame.has_value());
    EXPECT_EQ(bad_frame.error().code, NativeExecutionError::PlanRejected);
    ASSERT_FALSE(bad_frame.error().plan_status.has_value());
    EXPECT_EQ(bad_frame.error().plan_status.error(), StageExecutionError::InvalidActivationLayout);

    // Downstream filtered stage with valid frame passes through llama_decode_stage.
    const auto with_frame =
        skippy::llama::execute_single_step(filtered_ctx,
                                           {.kind = SingleStepKind::Prefill,
                                            .tokens = two_tokens,
                                            .activation_input =
                                                ActivationInputValidationRequest{
                                                    .boundary = boundary,
                                                    .is_source_stage = false,
                                                    .stage_layer_start = 1,
                                                    .expected_token_count = 2U,
                                                    .expected_sequence_count = 1U,
                                                    .input_desc = valid_frame,
                                                    .input_payload = frame_payload,
                                                }},
                                           state, scratch);
    ASSERT_TRUE(with_frame.has_value()) << with_frame.error().message;
    EXPECT_EQ(with_frame->plan().input_source, skippy::StageInputSource::ActivationFrame);
}

TEST(StageExecutionLlamaTest, SingleStepPrefillDecodeAndVerifyComposeSamplerLogprobsSignals) {
    const SyntheticModel fixture = make_synthetic_model(2U, 16U);
    ASSERT_NE(fixture.model, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);
    ASSERT_NE(fixture.vocab, nullptr);

    SessionState state;
    NativeBatchScratch scratch;
    ChatSampler sampler = make_greedy_sampler(*fixture.vocab, /*record_logprobs=*/true);
    const std::array<std::string_view, 1> params{"blk.0.attn_q"};
    const auto contract = StageExecutionContract::make({
        .version = StageExecutionContract::kSupportedVersion,
        .range = LayerRange{.start = 0, .end = 1},
        .decoder = params,
        .auxiliary = {},
    });
    ASSERT_TRUE(contract.has_value());

    const SingleStepExecutionContext target{
        .model = fixture.model.get(),
        .ctx = fixture.ctx.get(),
        .sequence_id = SequenceId{0},
        .role = {.stage_range = {0, 1}, .is_filtered_stage = false, .is_terminal_stage = true},
        .contract = *contract,
        .profile = ExecutionProfileSelection::decoder(),
        .resident_tensor_names = params,
        .realized_parameters = params,
    };

    const auto top3 = TopLogprobCount::make(3U);
    ASSERT_TRUE(top3.has_value());

    // 1. Prefill 2 prompt tokens without sampling, then sample on a 1-token prefill/prompt tail.
    const std::array<Token, 2> prompt{Token{1}, Token{3}};
    sampler.reset(PromptGeneratedBoundary::make(prompt.size()));
    const auto prefill = skippy::llama::execute_single_step(target,
                                                            {
                                                                .kind = SingleStepKind::Prefill,
                                                                .tokens = prompt,
                                                                .request_logits = true,
                                                                .want_predicted_token = true,
                                                                .top_logprobs = *top3,
                                                                .record_signal = true,
                                                                .sampler = &sampler,
                                                            },
                                                            state, scratch);
    ASSERT_TRUE(prefill.has_value()) << prefill.error().message;
    EXPECT_EQ(prefill->plan().phase_hint, ExecutionPhaseHint::Prefill);
    ASSERT_TRUE(prefill->predicted_token().has_value());
    ASSERT_TRUE(prefill->logprobs().has_value());
    EXPECT_EQ(prefill->logprobs()->top_entries().size(), 3U);
    EXPECT_TRUE(std::isfinite(prefill->logprobs()->logprob));
    ASSERT_TRUE(prefill->signal().has_value());
    EXPECT_TRUE(std::isfinite(prefill->signal()->entropy));
    EXPECT_EQ(state.position().value(), 2);
    EXPECT_EQ(state.token_history().size(), 2U);
    EXPECT_EQ(state.pending_logprobs().size(), 1U);
    EXPECT_EQ(state.signal_history().size(), 1U);
    EXPECT_EQ(sampler.accepted_count(), 3U);

    // 2. Sampled single-token decode feeding the predicted token back in.
    const std::array<Token, 1> step_tok{*prefill->predicted_token()};
    const auto decode = skippy::llama::execute_single_step(target,
                                                           {
                                                               .kind = SingleStepKind::Decode,
                                                               .tokens = step_tok,
                                                               .want_predicted_token = true,
                                                               .requested_mtp_draft_tokens = 32U,
                                                               .top_logprobs = *top3,
                                                               .record_signal = true,
                                                               .sampler = &sampler,
                                                           },
                                                           state, scratch);
    ASSERT_TRUE(decode.has_value()) << decode.error().message;
    EXPECT_EQ(decode->plan().phase_hint, ExecutionPhaseHint::Decode);
    EXPECT_EQ(decode->plan().mtp_draft_budget.tokens(), skippy::kMaxMtpDraftTokens);
    ASSERT_TRUE(decode->predicted_token().has_value());
    EXPECT_EQ(state.position().value(), 3);
    EXPECT_EQ(state.token_history().size(), 3U);
    EXPECT_EQ(state.pending_logprobs().size(), 2U);
    EXPECT_EQ(state.signal_history().size(), 2U);
    EXPECT_EQ(sampler.accepted_count(), 4U);

    // 3. Verify step marks sampler verifying and requests logits on every token row.
    const std::array<Token, 2> draft_tokens{Token{4}, Token{5}};
    const auto verify = skippy::llama::execute_single_step(target,
                                                           {
                                                               .kind = SingleStepKind::Verify,
                                                               .tokens = draft_tokens,
                                                               .request_logits = true,
                                                               .want_predicted_token = true,
                                                               .sampler = &sampler,
                                                           },
                                                           state, scratch);
    ASSERT_TRUE(verify.has_value()) << verify.error().message;
    EXPECT_EQ(verify->plan().phase_hint, ExecutionPhaseHint::Auto);
    EXPECT_TRUE(verify->predicted_token().has_value());
    EXPECT_TRUE(sampler.backend_verifying());
    EXPECT_EQ(state.position().value(), 5);
    EXPECT_EQ(scratch.logits_flags().size(), 2U);
    EXPECT_EQ(scratch.logits_flags()[0], 1);
    EXPECT_EQ(scratch.logits_flags()[1], 1);

    // Move scratch and ensure moved-from holds empty spans (ASan safe).
    NativeBatchScratch moved_scratch{std::move(scratch)};
    EXPECT_EQ(scratch.token_count(), 0U);
    EXPECT_TRUE(scratch.tokens().empty());
    EXPECT_TRUE(scratch.logits_flags().empty());
    EXPECT_EQ(moved_scratch.token_count(), 2U);
}

TEST(StageExecutionLlamaTest, LegacyDecodeBatchAndMixedIterationBatchExecuteConcurrently) {
    const SyntheticModel fixture = make_synthetic_model(4U, 16U);
    ASSERT_NE(fixture.model, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);
    ASSERT_NE(fixture.vocab, nullptr);

    const auto top2 = TopLogprobCount::make(2U);
    ASSERT_TRUE(top2.has_value());

    SessionState state0;
    SessionState state1;
    ChatSampler sampler0 = make_greedy_sampler(*fixture.vocab, /*record_logprobs=*/true);
    ChatSampler sampler1 = make_greedy_sampler(*fixture.vocab, /*record_logprobs=*/true);
    NativeBatchScratch scratch;

    // Legacy decode batch validation rejections (mismatched context_id, duplicate lane).
    const std::array<NativeBatchLane, 2> bad_lanes{{
        {.session_handle_id = 1U,
         .context_id = 10U,
         .stage_model_id = 20U,
         .sequence_id = SequenceId{0},
         .token_id = Token{1},
         .session_state = &state0,
         .sampler = &sampler0},
        {.session_handle_id = 2U,
         .context_id = 99U,
         .stage_model_id = 20U,
         .sequence_id = SequenceId{1},
         .token_id = Token{3},
         .session_state = &state1,
         .sampler = &sampler1},
    }};
    const LegacyBatchExecutionTarget legacy_target{
        .model = fixture.model.get(),
        .ctx = fixture.ctx.get(),
        .role = {.stage_range = {0, 1}, .is_filtered_stage = false, .is_terminal_stage = true},
        .expected_context_id = 10U,
        .expected_stage_model_id = 20U,
        .sample_threads = SampleThreadCap::auto_pool(),
    };
    const auto bad_legacy =
        skippy::llama::execute_legacy_decode_batch(legacy_target, bad_lanes, scratch);
    ASSERT_FALSE(bad_legacy.has_value());
    EXPECT_EQ(bad_legacy.error().code, NativeExecutionError::PlanRejected);
    ASSERT_FALSE(bad_legacy.error().plan_status.has_value());
    EXPECT_EQ(bad_legacy.error().plan_status.error(),
              StageExecutionError::MismatchedContextOrStage);

    // Valid concurrent legacy decode batch across two sequences.
    const std::array<NativeBatchLane, 2> good_lanes{{
        {.session_handle_id = 1U,
         .context_id = 10U,
         .stage_model_id = 20U,
         .sequence_id = SequenceId{0},
         .token_id = Token{1},
         .top_logprobs = *top2,
         .record_signal = true,
         .session_state = &state0,
         .sampler = &sampler0},
        {.session_handle_id = 2U,
         .context_id = 10U,
         .stage_model_id = 20U,
         .sequence_id = SequenceId{1},
         .token_id = Token{3},
         .top_logprobs = *top2,
         .record_signal = true,
         .session_state = &state1,
         .sampler = &sampler1},
    }};
    const auto legacy_res =
        skippy::llama::execute_legacy_decode_batch(legacy_target, good_lanes, scratch);
    ASSERT_TRUE(legacy_res.has_value()) << legacy_res.error().message;
    ASSERT_EQ(legacy_res->size(), 2U);
    EXPECT_TRUE((*legacy_res)[0].logprobs.has_value());
    EXPECT_TRUE((*legacy_res)[1].signal.has_value());
    EXPECT_EQ(state0.position().value(), 1);
    EXPECT_EQ(state1.position().value(), 1);

    // Mixed iteration batch: seq 0 runs 2-token prefill+sample+logprobs+signal;
    // seq 1 runs 1-token decode+causal readout (with backend sampler retired if attached).
    ChatSampler readout_lane_sampler =
        make_greedy_sampler(*fixture.vocab, /*record_logprobs=*/false);
    (void)readout_lane_sampler.attach_to_context(*fixture.ctx, 1);

    const std::array<Token, 2> seq0_tokens{Token{4}, Token{5}};
    const std::array<Token, 1> seq1_tokens{Token{6}};
    const std::array<Token, 3> readout_targets{Token{2}, Token{3}, Token{4}};
    std::array<float, 3> readout_scores{};

    const std::array<NativeIterationItem, 2> iter_items{{
        {
            .session_handle_id = 101U,
            .context_id = 10U,
            .stage_model_id = 20U,
            .sequence_id = SequenceId{0},
            .tokens = seq0_tokens,
            .positions = {},
            .sample_last = true,
            .top_logprobs = *top2,
            .record_signal = true,
            .session_state = &state0,
            .sampler = &sampler0,
        },
        {
            .session_handle_id = 102U,
            .context_id = 10U,
            .stage_model_id = 20U,
            .sequence_id = SequenceId{1},
            .tokens = seq1_tokens,
            .positions = {},
            .sample_last = false,
            .readout = CausalReadoutSpec{.token_ids = readout_targets, .output_capacity = 3U},
            .readout_scores = readout_scores,
            .record_signal = true,
            .session_state = &state1,
            .sampler = &readout_lane_sampler,
        },
    }};
    const BatchExecutionTarget iter_target{
        .model = fixture.model.get(),
        .ctx = fixture.ctx.get(),
        .role = {.stage_range = {0, 1}, .is_filtered_stage = false, .is_terminal_stage = true},
        .context_id = 10U,
        .stage_model_id = 20U,
        .kv_unified = true,
        .sample_threads = SampleThreadCap::inline_only(),
    };
    const auto iter_res = skippy::llama::execute_batch_iteration(iter_target, iter_items, scratch);
    ASSERT_TRUE(iter_res.has_value()) << iter_res.error().message;
    EXPECT_EQ(iter_res->plan().total_tokens(), 3U);
    ASSERT_EQ(iter_res->sampled_request_indices().size(), 1U);
    EXPECT_EQ(iter_res->sampled_request_indices()[0], 0U);
    ASSERT_EQ(iter_res->predicted_tokens().size(), 1U);
    ASSERT_EQ(iter_res->sampled_outcomes().size(), 1U);
    EXPECT_EQ(iter_res->sampled_outcomes()[0].request_index, 0U);
    EXPECT_EQ(iter_res->sampled_outcomes()[0].predicted_token, iter_res->predicted_tokens()[0]);
    EXPECT_FALSE(iter_res->sampled_outcomes()[0].is_eog);
    ASSERT_EQ(iter_res->sampled_logprobs().size(), 1U);
    EXPECT_TRUE(iter_res->sampled_logprobs()[0].has_value());
    ASSERT_EQ(iter_res->signals().size(), 2U);
    EXPECT_TRUE(iter_res->signals()[0].has_value());
    EXPECT_TRUE(iter_res->signals()[1].has_value());
    EXPECT_FALSE(readout_lane_sampler.backend_enabled());
    EXPECT_EQ(state0.position().value(), 3);
    EXPECT_EQ(state1.position().value(), 2);
    std::ranges::for_each(readout_scores, [](float log_prob) {
        EXPECT_TRUE(std::isfinite(log_prob));
        EXPECT_LE(log_prob, 0.0F);
    });

    // Verify in-batch EOG classification across sampled outcomes (token 2 = EOS, token 3 =
    // non-EOG).
    ChatSamplerConfig eos_cfg{};
    eos_cfg.policy.flags.enabled = true;
    eos_cfg.policy.temperature = 0.0F;
    eos_cfg.policy.logit_bias.push_back({.token = Token{2}, .bias = 1000.0F});
    auto eos_sampler = ChatSampler::create(*fixture.vocab, eos_cfg);
    ASSERT_TRUE(eos_sampler.has_value()) << eos_sampler.error().message;

    ChatSamplerConfig non_eos_cfg{};
    non_eos_cfg.policy.flags.enabled = true;
    non_eos_cfg.policy.temperature = 0.0F;
    non_eos_cfg.policy.logit_bias.push_back({.token = Token{3}, .bias = 1000.0F});
    auto non_eos_sampler = ChatSampler::create(*fixture.vocab, non_eos_cfg);
    ASSERT_TRUE(non_eos_sampler.has_value()) << non_eos_sampler.error().message;

    const std::array<NativeIterationItem, 2> eog_items{{
        {
            .session_handle_id = 101U,
            .context_id = 10U,
            .stage_model_id = 20U,
            .sequence_id = SequenceId{0},
            .tokens = seq1_tokens,
            .positions = {},
            .sample_last = true,
            .session_state = &state0,
            .sampler = &(*eos_sampler),
        },
        {
            .session_handle_id = 102U,
            .context_id = 10U,
            .stage_model_id = 20U,
            .sequence_id = SequenceId{1},
            .tokens = seq1_tokens,
            .positions = {},
            .sample_last = true,
            .session_state = &state1,
            .sampler = &(*non_eos_sampler),
        },
    }};
    const auto eog_res = skippy::llama::execute_batch_iteration(iter_target, eog_items, scratch);
    ASSERT_TRUE(eog_res.has_value()) << eog_res.error().message;
    ASSERT_EQ(eog_res->sampled_outcomes().size(), 2U);
    EXPECT_EQ(
        eog_res->sampled_outcomes()[0],
        (BatchSampledOutcome{.request_index = 0U, .predicted_token = Token{2}, .is_eog = true}));
    EXPECT_EQ(
        eog_res->sampled_outcomes()[1],
        (BatchSampledOutcome{.request_index = 1U, .predicted_token = Token{3}, .is_eog = false}));

    // Reject duplicate SessionState pointer across items even with distinct session_handle_id.
    const std::array<NativeIterationItem, 2> dup_state_items{{
        iter_items[0],
        {
            .session_handle_id = 999U,
            .context_id = 10U,
            .stage_model_id = 20U,
            .sequence_id = SequenceId{2},
            .tokens = seq1_tokens,
            .positions = {},
            .sample_last = false,
            .session_state = &state0,
        },
    }};
    const auto dup_res =
        skippy::llama::execute_batch_iteration(iter_target, dup_state_items, scratch);
    ASSERT_FALSE(dup_res.has_value());
    EXPECT_EQ(dup_res.error().code, NativeExecutionError::InvalidArgument);
}

TEST(StageExecutionLlamaTest, CopyBatchedExportTensorHandlesPackedAndStridedSlices) {
    llama_backend_init();
    const GgmlBackendPtr cpu_backend{
        ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
    ASSERT_NE(cpu_backend, nullptr);

    const std::size_t mem_bytes = ggml_tensor_overhead() * 4U;
    const ggml_init_params params{
        .mem_size = mem_bytes,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    const GgmlCtxPtr ctx{ggml_init(params)};
    ASSERT_NE(ctx, nullptr);

    // 1. Packed tensor [hidden=2, batch_tokens=3, 1, 1] of F32; slice request at offset=1, count=2.
    ggml_tensor* const packed_tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 3);
    ASSERT_NE(packed_tensor, nullptr);
    // 2. Strided tensor [hidden=4, batch_tokens=3, 1, 1] sliced to destination hidden=2.
    ggml_tensor* const strided_tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    ASSERT_NE(strided_tensor, nullptr);

    const GgmlBackendBufferPtr buf{ggml_backend_alloc_ctx_tensors(ctx.get(), cpu_backend.get())};
    ASSERT_NE(buf, nullptr);

    const std::array<float, 6> packed_src{10.0F, 11.0F, 20.0F, 21.0F, 30.0F, 31.0F};
    ggml_backend_tensor_set(packed_tensor, packed_src.data(), 0, sizeof(packed_src));

    const auto rank2 = ActivationPartRank::make(2U);
    const auto f32_block =
        ActivationBlockSpec::make(static_cast<std::uint32_t>(GGML_TYPE_F32), 1U, 4U);
    ASSERT_TRUE(rank2.has_value());
    ASSERT_TRUE(f32_block.has_value());
    const auto axis1 = TokenAxis::make(1, *rank2);
    ASSERT_TRUE(axis1.has_value());

    const ActivationPartDescriptor dst_part{
        .identity = make_identity(1U),
        .block_spec = *f32_block,
        .rank = *rank2,
        .token_axis = *axis1,
        .optional = false,
        .dimensions = {2, 2, 0, 0},
        .byte_strides = {4U, 8U, 0U, 0U},
        .payload_offset = 0U,
        .payload_bytes = 16U,
    };
    std::array<std::byte, 16> packed_dst{};
    const auto packed_res = skippy::llama::copy_batched_export_tensor(BatchedExportSliceTarget{
        .source_tensor = packed_tensor,
        .destination_part = dst_part,
        .batch_total_tokens = 3U,
        .request_token_offset = 1U,
        .request_token_count = 2U,
        .destination_payload = packed_dst,
    });
    ASSERT_TRUE(packed_res.has_value()) << packed_res.error().message;
    EXPECT_EQ(packed_res->kind(), ExportSliceTransferKind::PackedPlanes);
    std::array<float, 4> packed_floats{};
    std::memcpy(packed_floats.data(), packed_dst.data(), sizeof(packed_floats));
    EXPECT_EQ(packed_floats, (std::array<float, 4>{20.0F, 21.0F, 30.0F, 31.0F}));

    const std::array<float, 12> strided_src{
        1.0F, 2.0F, 99.0F, 99.0F, // token 0
        3.0F, 4.0F, 99.0F, 99.0F, // token 1
        5.0F, 6.0F, 99.0F, 99.0F, // token 2
    };
    ggml_backend_tensor_set(strided_tensor, strided_src.data(), 0, sizeof(strided_src));

    std::array<std::byte, 16> strided_dst{};
    const auto strided_res = skippy::llama::copy_batched_export_tensor(BatchedExportSliceTarget{
        .source_tensor = strided_tensor,
        .destination_part = dst_part,
        .batch_total_tokens = 3U,
        .request_token_offset = 1U,
        .request_token_count = 2U,
        .destination_payload = strided_dst,
    });
    ASSERT_TRUE(strided_res.has_value()) << strided_res.error().message;
    EXPECT_EQ(strided_res->kind(), ExportSliceTransferKind::Strided2D);
    std::array<float, 4> strided_floats{};
    std::memcpy(strided_floats.data(), strided_dst.data(), sizeof(strided_floats));
    EXPECT_EQ(strided_floats, (std::array<float, 4>{3.0F, 4.0F, 5.0F, 6.0F}));

    // Unbuffered tensor, null tensor, and undersized buffer rejections.
    std::vector<std::byte> unbuffered_mem(1024U + ggml_tensor_overhead() * 2U);
    const GgmlCtxPtr unbuffered_ctx{ggml_init(ggml_init_params{
        .mem_size = unbuffered_mem.size(),
        .mem_buffer = unbuffered_mem.data(),
        .no_alloc = false,
    })};
    ASSERT_NE(unbuffered_ctx, nullptr);
    ggml_tensor* const unbuffered_tensor =
        ggml_new_tensor_2d(unbuffered_ctx.get(), GGML_TYPE_F32, 2, 3);
    ASSERT_NE(unbuffered_tensor, nullptr);
    EXPECT_EQ(skippy::llama::copy_batched_export_tensor(BatchedExportSliceTarget{
                                                            .source_tensor = unbuffered_tensor,
                                                            .destination_part = dst_part,
                                                            .batch_total_tokens = 3U,
                                                            .request_token_offset = 0U,
                                                            .request_token_count = 2U,
                                                            .destination_payload = packed_dst,
                                                        })
                  .error()
                  .code,
              NativeExecutionError::ExportCopyFailed);

    EXPECT_EQ(skippy::llama::copy_batched_export_tensor(BatchedExportSliceTarget{
                                                            .source_tensor = nullptr,
                                                            .destination_part = dst_part,
                                                            .batch_total_tokens = 3U,
                                                            .request_token_offset = 0U,
                                                            .request_token_count = 2U,
                                                            .destination_payload = packed_dst,
                                                        })
                  .error()
                  .code,
              NativeExecutionError::InvalidArgument);
    EXPECT_EQ(skippy::llama::copy_batched_export_tensor(
                  BatchedExportSliceTarget{
                      .source_tensor = packed_tensor,
                      .destination_part = dst_part,
                      .batch_total_tokens = 3U,
                      .request_token_offset = 0U,
                      .request_token_count = 2U,
                      .destination_payload = std::span{packed_dst}.first(4),
                  })
                  .error()
                  .code,
              NativeExecutionError::ExportCopyFailed);
}

} // namespace
