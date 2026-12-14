#include "llama/receipts.h"
#include "llama/receipts_runtime.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ReceiptDigestAxis;
using skippy::ReceiptDigestConversion;
using skippy::ReceiptDigestError;
using skippy::ReceiptDigestFlags;
using skippy::ReceiptDigestPlan;
using skippy::llama::GgmlDigestTarget;
using skippy::llama::ReceiptDigestKernelFn;
using skippy::llama::ReceiptNativeErrorCode;

bool mock_buffer_readable(ggml_backend_buffer_t buffer) { return buffer->context != nullptr; }

void* mock_reg_proc_address(ggml_backend_reg_t /*reg*/, const char* name) {
    if (std::strcmp(name, "ggml_backend_buffer_is_host_readable") == 0) {
        return reinterpret_cast<void*>(mock_buffer_readable);
    }
    return nullptr;
}

bool mock_digest_kernel(ggml_backend_t /*backend*/, const std::uint64_t* /*descs*/, int /*n_descs*/,
                        const std::uint32_t* /*cells*/, int /*n_cells*/, std::uint64_t* /*bases*/,
                        void* /*out*/) {
    return true;
}

void* mock_digest_proc_address(ggml_backend_reg_t /*reg*/, const char* name) {
    if (std::strcmp(name, "ggml_backend_receipt_digest") == 0) {
        return reinterpret_cast<void*>(mock_digest_kernel);
    }
    return nullptr;
}

bool mock_buft_not_host(ggml_backend_buffer_type_t /*buft*/) { return false; }

TEST(ReceiptsLlamaTest, HostReadableStorageMirrorsContractAndDoesNotCache) {
    EXPECT_FALSE(skippy::llama::is_buffer_host_readable(nullptr));

    ggml_backend_buffer_t host = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64);
    ASSERT_NE(host, nullptr);
    EXPECT_TRUE(skippy::llama::is_buffer_host_readable(host));
    ggml_backend_buffer_free(host);

    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend_buffer_type buft{};
    ggml_backend_buffer buffer{};
    buffer.buft = &buft;
    EXPECT_FALSE(skippy::llama::is_buffer_host_readable(&buffer));

    buft.device = &dev;
    EXPECT_FALSE(skippy::llama::is_buffer_host_readable(&buffer));

    dev.reg = &reg;
    EXPECT_FALSE(skippy::llama::is_buffer_host_readable(&buffer));

    reg.iface.get_proc_address = mock_reg_proc_address;
    EXPECT_FALSE(skippy::llama::is_buffer_host_readable(&buffer));

    buffer.context = &buffer;
    EXPECT_TRUE(skippy::llama::is_buffer_host_readable(&buffer));

    buffer.context = nullptr;
    EXPECT_FALSE(skippy::llama::is_buffer_host_readable(&buffer));
}

TEST(ReceiptsLlamaTest, LookupDigestProcResolvesRegistryProcOrNull) {
    EXPECT_EQ(skippy::llama::lookup_receipt_digest_proc(nullptr), nullptr);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ASSERT_NE(cpu, nullptr);
    EXPECT_EQ(skippy::llama::lookup_receipt_digest_proc(cpu), nullptr);
    ggml_backend_free(cpu);

    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend backend{};
    EXPECT_EQ(skippy::llama::lookup_receipt_digest_proc(&backend), nullptr);

    backend.device = &dev;
    EXPECT_EQ(skippy::llama::lookup_receipt_digest_proc(&backend), nullptr);

    dev.reg = &reg;
    EXPECT_EQ(skippy::llama::lookup_receipt_digest_proc(&backend), nullptr);

    reg.iface.get_proc_address = mock_digest_proc_address;
    const ReceiptDigestKernelFn found = skippy::llama::lookup_receipt_digest_proc(&backend);
    EXPECT_EQ(found, mock_digest_kernel);
}

TEST(ReceiptsLlamaTest, PlanGgmlDigestsHandlesHostDeviceStoredRowsAndErrors) {
    ggml_backend_device dev{};
    ggml_backend_device other_dev{};
    ggml_backend compute_backend{};
    compute_backend.device = &dev;

    ggml_backend_buffer_type device_buft{};
    device_buft.iface.is_host = mock_buft_not_host;
    device_buft.device = &dev;

    ggml_backend_buffer device_buffer{};
    device_buffer.buft = &device_buft;

    ggml_backend_buffer_type other_buft{};
    other_buft.iface.is_host = mock_buft_not_host;
    other_buft.device = &other_dev;

    ggml_backend_buffer other_buffer{};
    other_buffer.buft = &other_buft;

    ggml_backend_buffer_t host_buffer =
        ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 128);
    ASSERT_NE(host_buffer, nullptr);

    std::array<float, 12> f32_data{};
    std::array<std::int32_t, 8> i32_data{};
    std::array<std::uint8_t, 256> rows_data{};

    ggml_tensor host_tensor{};
    host_tensor.type = GGML_TYPE_F32;
    host_tensor.buffer = host_buffer;
    host_tensor.data = ggml_backend_buffer_get_base(host_buffer);
    host_tensor.ne[0] = 4;
    host_tensor.ne[1] = 2;
    host_tensor.ne[2] = 1;
    host_tensor.ne[3] = 1;
    host_tensor.nb[0] = 4;
    host_tensor.nb[1] = 16;
    host_tensor.nb[2] = 32;
    host_tensor.nb[3] = 32;

    ggml_tensor dev_f32{};
    dev_f32.type = GGML_TYPE_F32;
    dev_f32.buffer = &device_buffer;
    dev_f32.data = f32_data.data();
    dev_f32.ne[0] = 4;
    dev_f32.ne[1] = 3;
    dev_f32.ne[2] = 1;
    dev_f32.ne[3] = 1;
    dev_f32.nb[0] = 4;
    dev_f32.nb[1] = 16;
    dev_f32.nb[2] = 48;
    dev_f32.nb[3] = 48;

    ggml_tensor dev_i32{};
    dev_i32.type = GGML_TYPE_I32;
    dev_i32.buffer = &device_buffer;
    dev_i32.data = i32_data.data();
    dev_i32.ne[0] = 4;
    dev_i32.ne[1] = 2;
    dev_i32.ne[2] = 1;
    dev_i32.ne[3] = 1;
    dev_i32.nb[0] = 4;
    dev_i32.nb[1] = 16;
    dev_i32.nb[2] = 32;
    dev_i32.nb[3] = 32;

    ggml_tensor dev_rows{};
    dev_rows.type = GGML_TYPE_Q8_0;
    dev_rows.buffer = &device_buffer;
    dev_rows.data = rows_data.data();
    dev_rows.ne[0] = 32;
    dev_rows.ne[1] = 4;
    dev_rows.ne[2] = 1;
    dev_rows.ne[3] = 1;
    dev_rows.nb[0] = ggml_type_size(GGML_TYPE_Q8_0);
    dev_rows.nb[1] = 64;
    dev_rows.nb[2] = 256;
    dev_rows.nb[3] = 256;

    const auto axis1 = ReceiptDigestAxis::make(1);
    ASSERT_TRUE(axis1.has_value());
    const std::array<std::uint32_t, 2> cells{1U, 3U};

    {
        const std::array<GgmlDigestTarget, 4> targets{
            GgmlDigestTarget{.tensor = &host_tensor, .axis = *axis1},
            GgmlDigestTarget{.tensor = &dev_f32, .axis = *axis1, .unsigned_zeros = true},
            GgmlDigestTarget{.tensor = &dev_i32, .axis = *axis1, .unsigned_zeros = true},
            GgmlDigestTarget{.rows = &dev_rows},
        };
        const auto plan = skippy::llama::plan_ggml_digests(targets, &compute_backend, cells);
        ASSERT_TRUE(plan.has_value());
        ASSERT_EQ(plan->descriptors().size(), 3U);
        EXPECT_EQ(plan->total_digests(), 7ULL);
        EXPECT_EQ(plan->first_digests()[0], ReceiptDigestPlan::kOnHost);
        EXPECT_EQ(plan->first_digests()[1], 0ULL);
        EXPECT_EQ(plan->first_digests()[2], 3ULL);
        EXPECT_EQ(plan->first_digests()[3], 5ULL);
        // F32 honors unsigned_zeros; I32 does not (reported type is I32).
        EXPECT_EQ(plan->descriptors()[0].flags(),
                  std::to_underlying(ReceiptDigestConversion::Raw) |
                      std::to_underlying(ReceiptDigestFlags::UnsignedZero));
        EXPECT_EQ(plan->descriptors()[1].flags(), std::to_underlying(ReceiptDigestConversion::Raw));
        EXPECT_EQ(plan->descriptors()[2].flags(),
                  std::to_underlying(ReceiptDigestConversion::Raw) |
                      std::to_underlying(ReceiptDigestFlags::CellIndexed));
        EXPECT_EQ(plan->descriptors()[2].segment_bytes(),
                  ggml_row_size(GGML_TYPE_Q8_0, dev_rows.ne[0]));
        EXPECT_EQ(plan->descriptors()[2].column_stride(), 64ULL);
        EXPECT_EQ(plan->descriptors()[2].column_count(), 2ULL);
    }

    {
        const std::array<GgmlDigestTarget, 1> host_only{
            GgmlDigestTarget{.tensor = &host_tensor, .axis = *axis1},
        };
        const auto plan = skippy::llama::plan_ggml_digests(host_only, &compute_backend, cells);
        ASSERT_FALSE(plan.has_value());
        EXPECT_EQ(plan.error(), ReceiptDigestError::HostOnlyTargets);
    }

    {
        ggml_tensor wrong_dev = dev_f32;
        wrong_dev.buffer = &other_buffer;
        const std::array<GgmlDigestTarget, 1> targets{
            GgmlDigestTarget{.tensor = &wrong_dev, .axis = *axis1},
        };
        const auto plan = skippy::llama::plan_ggml_digests(targets, &compute_backend, cells);
        ASSERT_FALSE(plan.has_value());
        EXPECT_EQ(plan.error(), ReceiptDigestError::DeviceMismatch);
    }

    {
        const std::array<GgmlDigestTarget, 1> targets{
            GgmlDigestTarget{.tensor = &dev_f32, .axis = *axis1},
        };
        const auto plan = skippy::llama::plan_ggml_digests(targets, nullptr, cells);
        ASSERT_FALSE(plan.has_value());
        EXPECT_EQ(plan.error(), ReceiptDigestError::DeviceMismatch);
    }

    ggml_backend_buffer_free(host_buffer);
}

TEST(ReceiptsLlamaTest, MeasureStoredRowErrorHandlesF32QuantizedAndInvalidInputs) {
    // F32 exact and perturbed
    {
        const std::array<float, 4> computed{3.0F, -4.0F, 0.0F, 0.0F};
        std::array<float, 4> stored_vals{3.0F, -4.0F, 0.0F, 0.0F};
        const auto exact = skippy::llama::measure_stored_row_error(
            GGML_TYPE_F32, std::as_bytes(std::span{stored_vals}), computed);
        ASSERT_TRUE(exact.has_value());
        EXPECT_DOUBLE_EQ(exact->stored_error, 0.0);
        EXPECT_DOUBLE_EQ(exact->rounding_error, 0.0);
        EXPECT_NEAR(exact->norm, 5.0, 1e-12);

        stored_vals[2] = 3.0F;
        stored_vals[3] = 4.0F;
        const auto shifted = skippy::llama::measure_stored_row_error(
            GGML_TYPE_F32, std::as_bytes(std::span{stored_vals}), computed);
        ASSERT_TRUE(shifted.has_value());
        EXPECT_NEAR(shifted->stored_error, 5.0, 1e-12);
        EXPECT_DOUBLE_EQ(shifted->rounding_error, 0.0);
        EXPECT_NEAR(shifted->norm, 5.0, 1e-12);
    }

    // Q8_0 and Q4_0 roundtrip
    for (enum ggml_type qtype : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        constexpr std::size_t kN = 32;
        std::array<float, kN> computed{};
        for (std::size_t i = 0; i < kN; ++i) {
            computed[i] = static_cast<float>(i) * 0.125F - 2.0F;
        }
        const std::size_t row_bytes = ggml_row_size(qtype, static_cast<std::int64_t>(kN));
        std::vector<std::byte> stored(row_bytes);
        ggml_quantize_chunk(qtype, computed.data(), stored.data(), 0, 1,
                            static_cast<std::int64_t>(kN), nullptr);

        const auto roundtrip = skippy::llama::measure_stored_row_error(qtype, stored, computed);
        ASSERT_TRUE(roundtrip.has_value());
        EXPECT_NEAR(roundtrip->stored_error, roundtrip->rounding_error, 1e-12);
        EXPECT_GT(roundtrip->rounding_error, 0.0);
        EXPECT_GT(roundtrip->norm, 0.0);

        stored.back() =
            static_cast<std::byte>(std::to_integer<std::uint8_t>(stored.back()) ^ 0x55U);
        const auto corrupted = skippy::llama::measure_stored_row_error(qtype, stored, computed);
        ASSERT_TRUE(corrupted.has_value());
        EXPECT_GT(corrupted->stored_error, corrupted->rounding_error);
    }

    // Error cases
    {
        const std::array<float, 4> computed{1.0F, 2.0F, 3.0F, 4.0F};
        const std::array<std::byte, 16> bytes{};
        const auto bad_type_neg = skippy::llama::measure_stored_row_error(-1, bytes, computed);
        ASSERT_FALSE(bad_type_neg.has_value());
        EXPECT_EQ(bad_type_neg.error().code, ReceiptNativeErrorCode::InvalidArgument);

        const auto bad_type_oob =
            skippy::llama::measure_stored_row_error(GGML_TYPE_COUNT, bytes, computed);
        ASSERT_FALSE(bad_type_oob.has_value());
        EXPECT_EQ(bad_type_oob.error().code, ReceiptNativeErrorCode::InvalidArgument);

        const auto empty_computed =
            skippy::llama::measure_stored_row_error(GGML_TYPE_F32, bytes, {});
        ASSERT_FALSE(empty_computed.has_value());
        EXPECT_EQ(empty_computed.error().code, ReceiptNativeErrorCode::InvalidArgument);

        const auto unsupported_i8 =
            skippy::llama::measure_stored_row_error(GGML_TYPE_I8, bytes, computed);
        ASSERT_FALSE(unsupported_i8.has_value());
        EXPECT_EQ(unsupported_i8.error().code, ReceiptNativeErrorCode::Unsupported);

        const auto unaligned_q8 =
            skippy::llama::measure_stored_row_error(GGML_TYPE_Q8_0, bytes, computed);
        ASSERT_FALSE(unaligned_q8.has_value());
        EXPECT_EQ(unaligned_q8.error().code, ReceiptNativeErrorCode::Unsupported);

        const std::array<std::byte, 8> wrong_len{};
        const auto length_mismatch =
            skippy::llama::measure_stored_row_error(GGML_TYPE_F32, wrong_len, computed);
        ASSERT_FALSE(length_mismatch.has_value());
        EXPECT_EQ(length_mismatch.error().code, ReceiptNativeErrorCode::InvalidArgument);
        EXPECT_NE(length_mismatch.error().message.find("16 bytes, not 8"), std::string::npos);
    }
}

TEST(ReceiptsLlamaTest, ReceiptRuntimeSourceReadsConfiguredPinAndDigest) {
    const std::string_view src = skippy::llama::receipt_runtime_source();
    EXPECT_FALSE(src.empty());
    EXPECT_NE(src, "unknown");
    EXPECT_TRUE(src.starts_with("llama.cpp "));
    EXPECT_NE(src.find(" patches "), std::string_view::npos);
}

void noop_ubatch(void* /*user_data*/, const llama_receipt_ubatch* /*ubatch*/) {}
void noop_memory(void* /*user_data*/, const llama_receipt_memory_event* /*event*/) {}
void noop_state(void* /*user_data*/, std::int32_t /*seq*/, const void* /*bytes*/,
                std::size_t /*n_bytes*/) {}

TEST(ReceiptsLlamaTest, ReceiptScratchMoveSemanticsAndReleaseContract) {
    using skippy::llama::ReceiptScratch;

    static_assert(!std::is_copy_constructible_v<ReceiptScratch>);
    static_assert(!std::is_copy_assignable_v<ReceiptScratch>);
    static_assert(std::is_nothrow_move_constructible_v<ReceiptScratch>);
    static_assert(std::is_nothrow_move_assignable_v<ReceiptScratch>);
    static_assert(std::is_nothrow_destructible_v<ReceiptScratch>);

    ReceiptScratch empty;
    EXPECT_FALSE(static_cast<bool>(empty));
    EXPECT_EQ(empty.get(), nullptr);
    EXPECT_TRUE(skippy::llama::release_scratch(empty).has_value());

    auto created = ReceiptScratch::create();
    ASSERT_TRUE(created.has_value()) << created.error().message;
    ASSERT_TRUE(static_cast<bool>(*created));
    llama_receipt_scratch* const raw_ptr = created->get();
    ASSERT_NE(raw_ptr, nullptr);

    ReceiptScratch moved_ctor(std::move(*created));
    EXPECT_EQ(created->get(), nullptr);
    EXPECT_FALSE(static_cast<bool>(*created));
    EXPECT_EQ(moved_ctor.get(), raw_ptr);

    ReceiptScratch moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_EQ(moved_ctor.get(), nullptr);
    EXPECT_EQ(moved_assign.get(), raw_ptr);

    EXPECT_TRUE(skippy::llama::release_scratch(moved_assign).has_value());

    llama_receipt_scratch* const released = moved_assign.release();
    EXPECT_EQ(released, raw_ptr);
    EXPECT_EQ(moved_assign.get(), nullptr);
    EXPECT_FALSE(static_cast<bool>(moved_assign));
    llama_receipt_scratch_free(released);
}

TEST(ReceiptsLlamaTest, ReceiptRuntimeRejectsNullContextAndInvalidArgumentsWithMessage) {
    auto scratch = skippy::llama::ReceiptScratch::create();
    ASSERT_TRUE(scratch.has_value());

    const auto expect_invalid = [](const auto& result) {
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, ReceiptNativeErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    };

    expect_invalid(skippy::llama::set_recorder(nullptr, noop_ubatch, noop_memory, nullptr));
    expect_invalid(skippy::llama::set_state_observer(nullptr, noop_state, nullptr));
    expect_invalid(skippy::llama::flush_recorder(nullptr));
    expect_invalid(skippy::llama::arm_state(nullptr, 0));

    const auto make_step = [](std::uint32_t abi_version, std::uint32_t struct_size,
                              enum llama_receipt_replay_kind kind, std::int32_t p0 = 0,
                              std::int32_t p1 = 0) {
        llama_receipt_replay_step step{};
        step.abi_version = abi_version;
        step.struct_size = struct_size;
        step.kind = kind;
        step.p0 = p0;
        step.p1 = p1;
        return step;
    };
    const auto make_anchor = [](std::uint32_t abi_version, std::uint32_t struct_size) {
        llama_receipt_anchor anchor{};
        anchor.abi_version = abi_version;
        anchor.struct_size = struct_size;
        return anchor;
    };
    const auto make_glue_req = [](std::uint32_t abi_version, std::uint32_t struct_size) {
        llama_receipt_glue_request req{};
        req.abi_version = abi_version;
        req.struct_size = struct_size;
        return req;
    };

    const std::array<std::int32_t, 1> layers{0};
    const std::array<llama_receipt_replay_step, 1> steps{
        make_step(LLAMA_RECEIPT_STRUCT_ABI_VERSION,
                  static_cast<std::uint32_t>(sizeof(llama_receipt_replay_step)),
                  LLAMA_RECEIPT_REPLAY_SEQ_RM, 0, -1)};
    const std::array<llama_receipt_anchor, 1> anchors{
        make_anchor(LLAMA_RECEIPT_STRUCT_ABI_VERSION,
                    static_cast<std::uint32_t>(sizeof(llama_receipt_anchor)))};

    expect_invalid(skippy::llama::replay(nullptr, *scratch, std::nullopt, 0, layers, steps,
                                         noop_ubatch, nullptr));
    expect_invalid(skippy::llama::replay_committed(nullptr, *scratch, std::nullopt, 0, layers,
                                                   steps, noop_ubatch, nullptr));
    expect_invalid(skippy::llama::replay_anchored(nullptr, *scratch, std::nullopt, 0, layers, steps,
                                                  anchors, noop_ubatch, nullptr));

    const std::array<std::uint32_t, 2> cells{0U, 1U};
    const std::array<std::int32_t, 1> pos1{0};
    const std::array<std::int32_t, 2> pos2{0, 1};
    const std::array<std::int32_t, 1> streams1{0};
    const std::array<std::int32_t, 2> streams2{0, 0};

    expect_invalid(skippy::llama::seed_replay(nullptr, *scratch, 0, cells, pos1, 4));
    expect_invalid(skippy::llama::seed_replay(nullptr, *scratch, 0, cells, pos2, 4));
    expect_invalid(skippy::llama::seed_state(nullptr, *scratch, 0, {}));
    expect_invalid(skippy::llama::read_rows(nullptr, 0, 0, cells, noop_ubatch, nullptr));
    expect_invalid(skippy::llama::pin_cells(nullptr, cells, streams1));
    expect_invalid(skippy::llama::pin_cells(nullptr, cells, streams2));
    expect_invalid(skippy::llama::kv_streams(nullptr));

    const llama_receipt_glue_request glue_req =
        make_glue_req(LLAMA_RECEIPT_STRUCT_ABI_VERSION,
                      static_cast<std::uint32_t>(sizeof(llama_receipt_glue_request)));
    expect_invalid(
        skippy::llama::eval_glue(nullptr, *scratch, std::nullopt, nullptr, noop_ubatch, nullptr));
    expect_invalid(
        skippy::llama::eval_glue(nullptr, *scratch, std::nullopt, &glue_req, noop_ubatch, nullptr));
    expect_invalid(
        skippy::llama::eval_region(nullptr, *scratch, std::nullopt, nullptr, noop_ubatch, nullptr));
    expect_invalid(skippy::llama::eval_region(nullptr, *scratch, std::nullopt, &glue_req,
                                              noop_ubatch, nullptr));

    const std::array<std::int32_t, 2> tokens{1, 2};
    expect_invalid(skippy::llama::eval_entry(nullptr, *scratch, {}, {}, noop_ubatch, nullptr));
    expect_invalid(
        skippy::llama::eval_entry(nullptr, *scratch, tokens, pos1, noop_ubatch, nullptr));
    expect_invalid(
        skippy::llama::eval_entry(nullptr, *scratch, tokens, pos2, noop_ubatch, nullptr));
}

TEST(ReceiptsLlamaTest, ReceiptRuntimeRejectsBadAbiVersionAndStructSizeWithoutCrashing) {
    auto scratch = skippy::llama::ReceiptScratch::create();
    ASSERT_TRUE(scratch.has_value());

    const auto expect_abi_rejected = [](const auto& result) {
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, ReceiptNativeErrorCode::InvalidArgument);
        EXPECT_NE(result.error().message.find("ABI version or struct_size"), std::string::npos)
            << result.error().message;
    };

    const std::array<std::int32_t, 1> layers{0};
    const llama_receipt_stage_input valid_stage_input{
        .abi_version = LLAMA_RECEIPT_STRUCT_ABI_VERSION,
        .struct_size = static_cast<std::uint32_t>(sizeof(llama_receipt_stage_input)),
        .ggml_type = GGML_TYPE_F32,
        .width = 16,
    };
    const llama_receipt_stage_input bad_ver_stage_input{
        .abi_version = LLAMA_RECEIPT_STRUCT_ABI_VERSION + 1U,
        .struct_size = valid_stage_input.struct_size,
        .ggml_type = GGML_TYPE_F32,
        .width = 16,
    };
    const llama_receipt_stage_input bad_size_stage_input{
        .abi_version = LLAMA_RECEIPT_STRUCT_ABI_VERSION,
        .struct_size = 4U,
        .ggml_type = GGML_TYPE_F32,
        .width = 16,
    };

    const auto make_step = [](std::uint32_t abi_version, std::uint32_t struct_size,
                              enum llama_receipt_replay_kind kind, std::int32_t p0 = 0,
                              std::int32_t p1 = 0) {
        llama_receipt_replay_step step{};
        step.abi_version = abi_version;
        step.struct_size = struct_size;
        step.kind = kind;
        step.p0 = p0;
        step.p1 = p1;
        return step;
    };
    const auto make_anchor = [](std::uint32_t abi_version, std::uint32_t struct_size) {
        llama_receipt_anchor anchor{};
        anchor.abi_version = abi_version;
        anchor.struct_size = struct_size;
        return anchor;
    };
    const auto make_glue_val = [](std::uint32_t abi_version, std::uint32_t struct_size) {
        llama_receipt_glue_value val{};
        val.abi_version = abi_version;
        val.struct_size = struct_size;
        return val;
    };
    const auto make_glue_req = [](std::uint32_t abi_version, std::uint32_t struct_size,
                                  std::size_t n_values = 0U,
                                  const llama_receipt_glue_value* values = nullptr) {
        llama_receipt_glue_request req{};
        req.abi_version = abi_version;
        req.struct_size = struct_size;
        req.n_values = n_values;
        req.values = values;
        return req;
    };

    const llama_receipt_replay_step valid_step =
        make_step(LLAMA_RECEIPT_STRUCT_ABI_VERSION,
                  static_cast<std::uint32_t>(sizeof(llama_receipt_replay_step)),
                  LLAMA_RECEIPT_REPLAY_SEQ_RM, 0, -1);
    const std::array<llama_receipt_replay_step, 1> bad_ver_steps{
        make_step(0U, valid_step.struct_size, LLAMA_RECEIPT_REPLAY_SEQ_RM)};
    const std::array<llama_receipt_replay_step, 1> bad_size_steps{
        make_step(LLAMA_RECEIPT_STRUCT_ABI_VERSION, 8U, LLAMA_RECEIPT_REPLAY_SEQ_RM)};
    const std::array<llama_receipt_replay_step, 1> valid_steps{valid_step};
    const std::array<llama_receipt_anchor, 1> bad_ver_anchors{
        make_anchor(99U, static_cast<std::uint32_t>(sizeof(llama_receipt_anchor)))};
    const std::array<llama_receipt_anchor, 1> bad_size_anchors{
        make_anchor(LLAMA_RECEIPT_STRUCT_ABI_VERSION, 4U)};

    expect_abi_rejected(skippy::llama::replay(nullptr, *scratch, bad_ver_stage_input, 0, layers,
                                              valid_steps, noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::replay_committed(nullptr, *scratch, bad_size_stage_input, 0,
                                                        layers, valid_steps, noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::replay(nullptr, *scratch, valid_stage_input, 0, layers,
                                              bad_ver_steps, noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::replay_committed(nullptr, *scratch, std::nullopt, 0, layers,
                                                        bad_size_steps, noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::replay_anchored(nullptr, *scratch, std::nullopt, 0, layers,
                                                       valid_steps, bad_ver_anchors, noop_ubatch,
                                                       nullptr));
    expect_abi_rejected(skippy::llama::replay_anchored(nullptr, *scratch, std::nullopt, 0, layers,
                                                       valid_steps, bad_size_anchors, noop_ubatch,
                                                       nullptr));

    const llama_receipt_glue_value bad_ver_val =
        make_glue_val(0U, static_cast<std::uint32_t>(sizeof(llama_receipt_glue_value)));
    const llama_receipt_glue_value bad_size_val =
        make_glue_val(LLAMA_RECEIPT_STRUCT_ABI_VERSION, 4U);
    const llama_receipt_glue_request bad_ver_req =
        make_glue_req(0U, static_cast<std::uint32_t>(sizeof(llama_receipt_glue_request)));
    const llama_receipt_glue_request bad_size_req =
        make_glue_req(LLAMA_RECEIPT_STRUCT_ABI_VERSION, 4U);
    const llama_receipt_glue_request valid_req =
        make_glue_req(LLAMA_RECEIPT_STRUCT_ABI_VERSION,
                      static_cast<std::uint32_t>(sizeof(llama_receipt_glue_request)));
    const llama_receipt_glue_request bad_val_ver_req = make_glue_req(
        LLAMA_RECEIPT_STRUCT_ABI_VERSION,
        static_cast<std::uint32_t>(sizeof(llama_receipt_glue_request)), 1U, &bad_ver_val);
    const llama_receipt_glue_request bad_val_size_req = make_glue_req(
        LLAMA_RECEIPT_STRUCT_ABI_VERSION,
        static_cast<std::uint32_t>(sizeof(llama_receipt_glue_request)), 1U, &bad_size_val);

    expect_abi_rejected(skippy::llama::eval_glue(nullptr, *scratch, bad_ver_stage_input, &valid_req,
                                                 noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::eval_region(nullptr, *scratch, bad_size_stage_input,
                                                   &valid_req, noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::eval_glue(nullptr, *scratch, std::nullopt, &bad_ver_req,
                                                 noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::eval_region(nullptr, *scratch, std::nullopt, &bad_size_req,
                                                   noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::eval_glue(nullptr, *scratch, std::nullopt, &bad_val_ver_req,
                                                 noop_ubatch, nullptr));
    expect_abi_rejected(skippy::llama::eval_region(nullptr, *scratch, std::nullopt,
                                                   &bad_val_size_req, noop_ubatch, nullptr));
}

} // namespace
