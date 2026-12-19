#include "stage_execution.h"

#include "model_load_config.h"

#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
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
using skippy::AdmittedParameterSet;
using skippy::AdmittedReadoutRequest;
using skippy::BatchIterationItem;
using skippy::BatchIterationPlan;
using skippy::BatchIterationRequest;
using skippy::BatchStageEnvironment;
using skippy::CausalReadoutCapabilities;
using skippy::CausalReadoutSpec;
using skippy::ExecutionDependencyCheckInputs;
using skippy::ExecutionPhaseHint;
using skippy::ExecutionProfileKind;
using skippy::ExecutionProfileSelection;
using skippy::ExportSlicePlan;
using skippy::ExportSliceRequest;
using skippy::ExportSliceTransferKind;
using skippy::ExportTensorGeometry;
using skippy::LayerRange;
using skippy::LegacyDecodeBatchPlan;
using skippy::LegacyDecodeBatchRequest;
using skippy::LegacyDecodeSessionDescriptor;
using skippy::MtpDraftBudget;
using skippy::OutputFramePlanRequest;
using skippy::SequenceId;
using skippy::SingleStepKind;
using skippy::SingleStepRequest;
using skippy::StageExecutionContract;
using skippy::StageExecutionError;
using skippy::StageExecutionRole;
using skippy::StageInputSource;
using skippy::StepTokenCount;
using skippy::TensorId;
using skippy::Token;
using skippy::TokenAxis;
using skippy::UbatchTokenLimit;

// ---- T12 Negative Compilation Pins ------------------------------------------

static_assert(!std::is_default_constructible_v<StepTokenCount>);
static_assert(!std::is_constructible_v<StepTokenCount, std::size_t>);
static_assert(!std::is_constructible_v<StepTokenCount, std::size_t, std::int32_t>);
static_assert(std::is_trivially_copyable_v<StepTokenCount>);

static_assert(!std::is_default_constructible_v<MtpDraftBudget>);
static_assert(!std::is_constructible_v<MtpDraftBudget, std::size_t>);
static_assert(std::is_trivially_copyable_v<MtpDraftBudget>);

static_assert(!std::is_default_constructible_v<ExecutionProfileSelection>);
static_assert(
    !std::is_constructible_v<ExecutionProfileSelection, ExecutionProfileKind, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ExecutionProfileSelection>);

static_assert(!std::is_default_constructible_v<AdmittedParameterSet>);
static_assert(!std::is_constructible_v<AdmittedParameterSet, std::vector<TensorId>>);
static_assert(std::is_nothrow_move_constructible_v<AdmittedParameterSet>);
static_assert(std::is_nothrow_destructible_v<AdmittedParameterSet>);

static_assert(!std::is_default_constructible_v<StageExecutionContract>);
static_assert(std::is_nothrow_move_constructible_v<StageExecutionContract>);
static_assert(std::is_nothrow_destructible_v<StageExecutionContract>);

static_assert(!std::is_default_constructible_v<AdmittedReadoutRequest>);
static_assert(!std::is_constructible_v<AdmittedReadoutRequest, std::vector<Token>>);
static_assert(std::is_nothrow_move_constructible_v<AdmittedReadoutRequest>);
static_assert(std::is_nothrow_destructible_v<AdmittedReadoutRequest>);

static_assert(!std::is_default_constructible_v<LegacyDecodeBatchPlan>);
static_assert(std::is_nothrow_move_constructible_v<BatchIterationPlan>);

static_assert(!std::is_default_constructible_v<UbatchTokenLimit>);
static_assert(!std::is_constructible_v<UbatchTokenLimit, std::size_t>);
static_assert(!std::is_constructible_v<UbatchTokenLimit, std::optional<StepTokenCount>>);
static_assert(std::is_trivially_copyable_v<UbatchTokenLimit>);

// ---- Borrow Lifetime Negative Concept Checks --------------------------------

template <typename T>
concept ParametersOfLvalue = requires(const T& holder) { holder.parameters(); };
template <typename T>
concept ParametersOfTemporary = requires(T holder) { std::move(holder).parameters(); };
static_assert(ParametersOfLvalue<AdmittedParameterSet>);
static_assert(!ParametersOfTemporary<AdmittedParameterSet>);

template <typename T>
concept ContractViewsOfLvalue = requires(const T& c) {
    c.decoder();
    c.decoder_embeddings();
    c.auxiliary();
    c.borrowed();
    c.expected_parameters(ExecutionProfileSelection::decoder());
};
template <typename T>
concept ContractDecoderOfTemp = requires(T c) { std::move(c).decoder(); };
template <typename T>
concept ContractEmbeddingsOfTemp = requires(T c) { std::move(c).decoder_embeddings(); };
template <typename T>
concept ContractAuxOfTemp = requires(T c) { std::move(c).auxiliary(); };
template <typename T>
concept ContractBorrowedOfTemp = requires(T c) { std::move(c).borrowed(); };
template <typename T>
concept ContractExpectedOfTemp =
    requires(T c) { std::move(c).expected_parameters(ExecutionProfileSelection::decoder()); };
static_assert(ContractViewsOfLvalue<StageExecutionContract>);
static_assert(!ContractDecoderOfTemp<StageExecutionContract>);
static_assert(!ContractEmbeddingsOfTemp<StageExecutionContract>);
static_assert(!ContractAuxOfTemp<StageExecutionContract>);
static_assert(!ContractBorrowedOfTemp<StageExecutionContract>);
static_assert(!ContractExpectedOfTemp<StageExecutionContract>);

template <typename T>
concept ReadoutTokensOfLvalue = requires(const T& r) { r.token_ids(); };
template <typename T>
concept ReadoutTokensOfTemp = requires(T r) { std::move(r).token_ids(); };
static_assert(ReadoutTokensOfLvalue<AdmittedReadoutRequest>);
static_assert(!ReadoutTokensOfTemp<AdmittedReadoutRequest>);

template <typename T>
concept LegacyTokensOfLvalue = requires(const T& p) { p.tokens(); };
template <typename T>
concept LegacyTokensOfTemp = requires(T p) { std::move(p).tokens(); };
template <typename T>
concept LegacyPositionsOfTemp = requires(T p) { std::move(p).positions(); };
template <typename T>
concept LegacySeqsOfTemp = requires(T p) { std::move(p).sequence_ids(); };
static_assert(LegacyTokensOfLvalue<LegacyDecodeBatchPlan>);
static_assert(!LegacyTokensOfTemp<LegacyDecodeBatchPlan>);
static_assert(!LegacyPositionsOfTemp<LegacyDecodeBatchPlan>);
static_assert(!LegacySeqsOfTemp<LegacyDecodeBatchPlan>);

template <typename T>
concept BatchPlanViewsOfLvalue = requires(const T& p) {
    p.token_offsets();
    p.flat_tokens();
    p.flat_positions();
    p.flat_sequence_ids();
    p.flat_logits_flags();
    p.sampled_request_indices();
    p.sampled_batch_rows();
    p.readout_request_indices();
    p.readout_batch_rows();
    p.retire_backend_sampling_indices();
    p.planned_outputs();
    p.frontier_parts();
};
template <typename T>
concept BatchOffsetsOfTemp = requires(T p) { std::move(p).token_offsets(); };
template <typename T>
concept BatchTokensOfTemp = requires(T p) { std::move(p).flat_tokens(); };
template <typename T>
concept BatchFrontierOfTemp = requires(T p) { std::move(p).frontier_parts(); };
static_assert(BatchPlanViewsOfLvalue<BatchIterationPlan>);
static_assert(!BatchOffsetsOfTemp<BatchIterationPlan>);
static_assert(!BatchTokensOfTemp<BatchIterationPlan>);
static_assert(!BatchFrontierOfTemp<BatchIterationPlan>);

template <typename T>
concept ExportOpsOfLvalue = requires(const T& p) { p.ops(); };
template <typename T>
concept ExportOpsOfTemp = requires(T p) { std::move(p).ops(); };
static_assert(ExportOpsOfLvalue<ExportSlicePlan>);
static_assert(!ExportOpsOfTemp<ExportSlicePlan>);

// ---- Constexpr Value & Bound Pins -------------------------------------------

static_assert(StepTokenCount::make(0U) == std::unexpected(StageExecutionError::EmptyTokenInput));
static_assert(StepTokenCount::make(1U).has_value());
static_assert(MtpDraftBudget::clamp(0U).tokens() == 0U);
static_assert(MtpDraftBudget::clamp(64U).tokens() == skippy::kMaxMtpDraftTokens);
static_assert(MtpDraftBudget::make(9U) ==
              std::unexpected(StageExecutionError::OutputCapacityTooSmall));
static_assert(ExecutionProfileSelection::auxiliary(-1) ==
              std::unexpected(StageExecutionError::InvalidAuxiliaryOffset));
static_assert(ExecutionProfileSelection::auxiliary(2)->auxiliary_offset() == 2);
static_assert(UbatchTokenLimit::bounded(0U) ==
              std::unexpected(StageExecutionError::EmptyTokenInput));
static_assert(UbatchTokenLimit::unbounded().is_unbounded());
static_assert(UbatchTokenLimit::unbounded().admit_total(100U).has_value());
static_assert(UbatchTokenLimit::bounded(2U)->admit_total(3U) ==
              std::unexpected(StageExecutionError::ExportBatchExceedsUbatch));

// ---- Helpers ----------------------------------------------------------------

ActivationIdentity make_identity(std::uint8_t seed) {
    std::array<std::uint8_t, skippy::kActivationIdentityBytes> raw{};
    raw.fill(seed);
    const auto id = ActivationIdentity::from_bytes(raw);
    if (!id.has_value()) std::abort();
    return *id;
}

ActivationPartRank make_rank(std::uint32_t rank) {
    const auto out = ActivationPartRank::make(rank);
    if (!out.has_value()) std::abort();
    return *out;
}

TokenAxis make_axis(std::int32_t axis, ActivationPartRank rank) {
    const auto out = TokenAxis::make(axis, rank);
    if (!out.has_value()) std::abort();
    return *out;
}

ActivationBlockSpec make_f32_block() {
    const auto out = ActivationBlockSpec::make(0U, 1U, 4U);
    if (!out.has_value()) std::abort();
    return *out;
}

UbatchTokenLimit must_batch_limit(std::size_t max_tokens) {
    const auto out = UbatchTokenLimit::bounded(max_tokens);
    if (!out.has_value()) std::abort();
    return *out;
}

ActivationBoundarySpec make_boundary(std::uint8_t frontier_seed, std::uint8_t part_seed,
                                     std::int64_t hidden) {
    const ActivationPartRank rank = make_rank(2U);
    const auto spec = ActivationPartSpec::make({
        .identity = make_identity(part_seed),
        .block_spec = make_f32_block(),
        .rank = rank,
        .token_axis = make_axis(1, rank),
        .optional = false,
        .dimensions = {hidden, -1, 0, 0},
    });
    if (!spec.has_value()) std::abort();
    const auto boundary = ActivationBoundarySpec::make(skippy::kActivationBoundaryDescVersion,
                                                       make_identity(frontier_seed),
                                                       std::array<ActivationPartSpec, 1>{*spec});
    if (!boundary.has_value()) std::abort();
    return *boundary;
}

ActivationFrameDescriptor make_input_frame(const ActivationBoundarySpec& boundary,
                                           std::int32_t layer_start, std::int32_t layer_end,
                                           std::uint32_t tokens, std::int64_t hidden,
                                           std::vector<std::uint8_t>& payload) {
    const ActivationPartSpec& spec = boundary.parts()[0];
    std::array<std::int64_t, skippy::kMaxActivationDims> dims{
        hidden, static_cast<std::int64_t>(tokens), 0, 0};
    const auto layout = skippy::compute_packed_part_layout(spec.block_spec(), spec.rank(), dims);
    if (!layout.has_value()) std::abort();
    const ActivationPartDescriptor part{
        .identity = spec.identity(),
        .block_spec = spec.block_spec(),
        .rank = spec.rank(),
        .token_axis = spec.token_axis(),
        .optional = false,
        .dimensions = dims,
        .byte_strides = layout->byte_strides,
        .payload_offset = 0U,
        .payload_bytes = layout->payload_bytes,
    };
    payload.assign(static_cast<std::size_t>(layout->payload_bytes), std::uint8_t{0x2A});
    return ActivationFrameDescriptor::from_spec({
        .version = skippy::kActivationFrameVersion,
        .layer_start = layer_start,
        .layer_end = layer_end,
        .token_count = tokens,
        .sequence_count = 1U,
        .frontier_identity = boundary.frontier_identity(),
        .parts = {part},
        .payload_bytes = layout->payload_bytes,
    });
}

// ---- Contract Dependency Tests ----------------------------------------------

TEST(StageExecutionContractTest, ValidatesDecoderEmbeddingAuxiliaryAndBorrowedClosure) {
    const std::array<std::string_view, 2> dec{"blk.0.attn_q", "blk.0.ffn_down"};
    const std::array<std::string_view, 2> emb{"blk.0.attn_q", "embd_in"};
    const std::array<std::string_view, 1> mtp0{"mtp.0.proj"};
    const std::array<std::string_view, 1> borrowed{"tok_embd.weight"};
    const std::array<StageExecutionContract::AuxiliarySpec, 1> aux{
        StageExecutionContract::AuxiliarySpec{.offset = 0, .parameters = mtp0}};

    const auto contract = StageExecutionContract::make({
        .version = StageExecutionContract::kSupportedVersion,
        .range = LayerRange{.start = 0, .end = 4},
        .decoder = dec,
        .decoder_embeddings = emb,
        .auxiliary = aux,
        .borrowed = borrowed,
    });
    ASSERT_TRUE(contract.has_value());

    // Unsorted and duplicated resident / realized lists canonicalize before comparison.
    const std::array<std::string_view, 6> unsorted_residents{
        "tok_embd.weight", "mtp.0.proj", "blk.0.ffn_down", "embd_in", "blk.0.attn_q", "embd_in"};
    const std::array<std::string_view, 2> realized_dec{"blk.0.ffn_down", "blk.0.attn_q"};

    EXPECT_TRUE(
        skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
                                                    .stage_range = {0, 4},
                                                    .contract = *contract,
                                                    .profile = ExecutionProfileSelection::decoder(),
                                                    .resident_tensor_names = unsorted_residents,
                                                    .realized_parameters = realized_dec,
                                                })
            .has_value());

    EXPECT_TRUE(skippy::validate_execution_dependencies(
                    ExecutionDependencyCheckInputs{
                        .stage_range = {0, 4},
                        .contract = *contract,
                        .profile = ExecutionProfileSelection::decoder_embeddings(),
                        .resident_tensor_names = unsorted_residents,
                        .realized_parameters = emb,
                    })
                    .has_value());

    const auto aux_sel = ExecutionProfileSelection::auxiliary(0);
    ASSERT_TRUE(aux_sel.has_value());
    EXPECT_TRUE(
        skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
                                                    .stage_range = {0, 4},
                                                    .contract = *contract,
                                                    .profile = *aux_sel,
                                                    .resident_tensor_names = unsorted_residents,
                                                    .realized_parameters = mtp0,
                                                })
            .has_value());
}

TEST(StageExecutionContractTest, RejectsInvalidContractsAndDependencyMismatches) {
    const std::array<std::string_view, 1> ok{"a"};
    const std::array<std::string_view, 2> unsorted{"b", "a"};
    const std::array<std::string_view, 2> dup{"a", "a"};
    const std::array<std::string_view, 2> empty_entry{"a", ""};

    const auto bad_ver = StageExecutionContract::make(
        {.version = 2, .range = {0, 2}, .decoder = ok, .auxiliary = {}});
    ASSERT_FALSE(bad_ver.has_value());
    EXPECT_EQ(bad_ver.error(), StageExecutionError::UnsupportedContractVersion);

    const auto empty_dec =
        StageExecutionContract::make({.range = {0, 2}, .decoder = {}, .auxiliary = {}});
    ASSERT_FALSE(empty_dec.has_value());
    EXPECT_EQ(empty_dec.error(), StageExecutionError::EmptyParameterName);

    const auto empty_param =
        StageExecutionContract::make({.range = {0, 2}, .decoder = empty_entry, .auxiliary = {}});
    ASSERT_FALSE(empty_param.has_value());
    EXPECT_EQ(empty_param.error(), StageExecutionError::EmptyParameterName);

    const auto unsorted_dec =
        StageExecutionContract::make({.range = {0, 2}, .decoder = unsorted, .auxiliary = {}});
    ASSERT_FALSE(unsorted_dec.has_value());
    EXPECT_EQ(unsorted_dec.error(), StageExecutionError::ParametersNotSortedOrUnique);

    const auto dup_dec =
        StageExecutionContract::make({.range = {0, 2}, .decoder = dup, .auxiliary = {}});
    ASSERT_FALSE(dup_dec.has_value());
    EXPECT_EQ(dup_dec.error(), StageExecutionError::ParametersNotSortedOrUnique);

    const std::array<StageExecutionContract::AuxiliarySpec, 1> bad_aux{
        StageExecutionContract::AuxiliarySpec{.offset = 1, .parameters = ok}};
    const auto bad_aux_res =
        StageExecutionContract::make({.range = {0, 2}, .decoder = ok, .auxiliary = bad_aux});
    ASSERT_FALSE(bad_aux_res.has_value());
    EXPECT_EQ(bad_aux_res.error(), StageExecutionError::InvalidAuxiliaryOffset);

    const auto valid_contract =
        StageExecutionContract::make({.range = {0, 4},
                                      .decoder = ok,
                                      .auxiliary = {},
                                      .borrowed = std::array<std::string_view, 1>{"b"}});
    ASSERT_TRUE(valid_contract.has_value());

    const auto missing_contract =
        skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
            .stage_range = {0, 4},
            .contract = std::nullopt,
            .resident_tensor_names = {},
            .realized_parameters = {},
        });
    ASSERT_FALSE(missing_contract.has_value());
    EXPECT_EQ(missing_contract.error(), StageExecutionError::MissingExecutionContract);

    const std::array<std::string_view, 2> full_residents{"a", "b"};
    const auto range_mismatch =
        skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
            .stage_range = {4, 8},
            .contract = *valid_contract,
            .resident_tensor_names = full_residents,
            .realized_parameters = ok,
        });
    ASSERT_FALSE(range_mismatch.has_value());
    EXPECT_EQ(range_mismatch.error(), StageExecutionError::ContractStageRangeMismatch);

    // Missing the borrowed tensor from resident closure fails ResidentSetMismatch.
    const auto resident_mismatch =
        skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
            .stage_range = {0, 4},
            .contract = *valid_contract,
            .resident_tensor_names = ok,
            .realized_parameters = ok,
        });
    ASSERT_FALSE(resident_mismatch.has_value());
    EXPECT_EQ(resident_mismatch.error(), StageExecutionError::ResidentSetMismatch);

    const auto missing_emb = skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
        .stage_range = {0, 4},
        .contract = *valid_contract,
        .profile = ExecutionProfileSelection::decoder_embeddings(),
        .resident_tensor_names = full_residents,
        .realized_parameters = ok,
    });
    ASSERT_FALSE(missing_emb.has_value());
    EXPECT_EQ(missing_emb.error(), StageExecutionError::MissingEmbeddingProfile);

    const auto missing_aux = ExecutionProfileSelection::auxiliary(0);
    ASSERT_TRUE(missing_aux.has_value());
    const auto missing_aux_res =
        skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
            .stage_range = {0, 4},
            .contract = *valid_contract,
            .profile = *missing_aux,
            .resident_tensor_names = full_residents,
            .realized_parameters = ok,
        });
    ASSERT_FALSE(missing_aux_res.has_value());
    EXPECT_EQ(missing_aux_res.error(), StageExecutionError::MissingAuxiliaryProfile);

    const std::array<std::string_view, 1> wrong_realized{"b"};
    const auto realized_mismatch =
        skippy::validate_execution_dependencies(ExecutionDependencyCheckInputs{
            .stage_range = {0, 4},
            .contract = *valid_contract,
            .resident_tensor_names = full_residents,
            .realized_parameters = wrong_realized,
        });
    ASSERT_FALSE(realized_mismatch.has_value());
    EXPECT_EQ(realized_mismatch.error(), StageExecutionError::RealizedDependencyMismatch);
}

// ---- Single-Step & Legacy Decode Batch Tests --------------------------------

TEST(StageExecutionSingleTest, PlansPrefillDecodeVerifyAndEnforcesBounds) {
    const StageExecutionRole terminal_first{
        .stage_range = {0, 8},
        .is_filtered_stage = false,
        .is_terminal_stage = true,
        .emits_activation_frame = false,
    };
    const StageExecutionRole nonterminal_first{
        .stage_range = {0, 4},
        .is_filtered_stage = true,
        .is_terminal_stage = false,
        .emits_activation_frame = true,
    };

    const auto decode_ok = skippy::plan_single_step({
        .role = terminal_first,
        .kind = SingleStepKind::Decode,
        .token_count = 1U,
        .session_n_past = 10,
        .want_predicted_token = true,
        .requested_mtp_draft_tokens = 32U,
    });
    ASSERT_TRUE(decode_ok.has_value());
    EXPECT_EQ(decode_ok->phase_hint, ExecutionPhaseHint::Decode);
    EXPECT_EQ(decode_ok->input_source, StageInputSource::Tokens);
    EXPECT_TRUE(decode_ok->request_logits);
    EXPECT_TRUE(decode_ok->sample_output_token);
    EXPECT_EQ(decode_ok->mtp_draft_budget.tokens(), skippy::kMaxMtpDraftTokens);

    // Non-terminal stage never samples predicted token even if caller requests one.
    const auto nonterminal_decode = skippy::plan_single_step({
        .role = nonterminal_first,
        .kind = SingleStepKind::Decode,
        .token_count = 1U,
        .want_predicted_token = true,
    });
    ASSERT_TRUE(nonterminal_decode.has_value());
    EXPECT_FALSE(nonterminal_decode->sample_output_token);
    EXPECT_TRUE(nonterminal_decode->emits_activation_frame);

    // Rejections across bounds and stage-role invariants.
    const auto empty_step = skippy::plan_single_step(
        {.role = terminal_first, .kind = SingleStepKind::Prefill, .token_count = 0U});
    ASSERT_FALSE(empty_step.has_value());
    EXPECT_EQ(empty_step.error(), StageExecutionError::EmptyTokenInput);

    const auto overflow_step = skippy::plan_single_step(
        {.role = terminal_first,
         .kind = SingleStepKind::Prefill,
         .token_count = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U});
    ASSERT_FALSE(overflow_step.has_value());
    EXPECT_EQ(overflow_step.error(), StageExecutionError::TokenCountOverflow);

    const auto multi_decode = skippy::plan_single_step(
        {.role = terminal_first, .kind = SingleStepKind::Decode, .token_count = 2U});
    ASSERT_FALSE(multi_decode.has_value());
    EXPECT_EQ(multi_decode.error(), StageExecutionError::TokenCountOverflow);

    const auto zero_pos =
        skippy::plan_single_step({.role = terminal_first, .token_count = 2U, .n_pos_per_embd = 0});
    ASSERT_FALSE(zero_pos.has_value());
    EXPECT_EQ(zero_pos.error(), StageExecutionError::ZeroPosDimensions);

    const auto bad_sideband = skippy::plan_single_step(
        {.role = terminal_first, .token_count = 2U, .has_positions = true, .position_count = 1U});
    ASSERT_FALSE(bad_sideband.has_value());
    EXPECT_EQ(bad_sideband.error(), StageExecutionError::InvalidPositionSideband);

    const auto pos_overflow =
        skippy::plan_single_step({.role = terminal_first,
                                  .token_count = 4U,
                                  .session_n_past = std::numeric_limits<std::int32_t>::max() - 1});
    ASSERT_FALSE(pos_overflow.has_value());
    EXPECT_EQ(pos_overflow.error(), StageExecutionError::PositionOverflow);

    const auto small_cap = skippy::plan_single_step({.role = terminal_first,
                                                     .kind = SingleStepKind::Verify,
                                                     .token_count = 4U,
                                                     .output_token_capacity = 3U});
    ASSERT_FALSE(small_cap.has_value());
    EXPECT_EQ(small_cap.error(), StageExecutionError::OutputCapacityTooSmall);

    const StageExecutionRole downstream_stage{
        .stage_range = {4, 8},
        .is_filtered_stage = true,
        .is_terminal_stage = true,
        .emits_activation_frame = false,
    };
    const auto missing_act =
        skippy::plan_single_step({.role = downstream_stage, .token_count = 2U});
    ASSERT_FALSE(missing_act.has_value());
    EXPECT_EQ(missing_act.error(), StageExecutionError::ActivationInputRequired);
}

TEST(StageExecutionSingleTest, LegacyDecodeBatchRejectsDownstreamDuplicatesAndCapacityOverflow) {
    const std::array<LegacyDecodeSessionDescriptor, 2> valid_sessions{{
        {.session_handle_id = 10U,
         .context_id = 1U,
         .stage_model_id = 2U,
         .sequence_id = SequenceId{0},
         .session_n_past = 5,
         .token_id = Token{11}},
        {.session_handle_id = 20U,
         .context_id = 1U,
         .stage_model_id = 2U,
         .sequence_id = SequenceId{1},
         .session_n_past = 9,
         .token_id = Token{22}},
    }};

    const auto ok = skippy::plan_legacy_decode_batch({
        .role = {.stage_range = {0, 8}, .is_filtered_stage = false, .is_terminal_stage = true},
        .expected_context_id = 1U,
        .expected_stage_model_id = 2U,
        .sessions = valid_sessions,
        .predicted_token_capacity = 2U,
    });
    ASSERT_TRUE(ok.has_value());
    EXPECT_EQ(ok->request_count(), 2U);
    EXPECT_EQ(ok->positions()[0], 5);
    EXPECT_EQ(ok->positions()[1], 9);

    const auto invalid_role = skippy::plan_legacy_decode_batch({
        .role = {.stage_range = {4, 8}, .is_filtered_stage = true, .is_terminal_stage = true},
        .expected_context_id = 1U,
        .expected_stage_model_id = 2U,
        .sessions = valid_sessions,
        .predicted_token_capacity = 2U,
    });
    ASSERT_FALSE(invalid_role.has_value());
    EXPECT_EQ(invalid_role.error(), StageExecutionError::InvalidStageRole);

    const std::array<LegacyDecodeSessionDescriptor, 2> dup_sessions{valid_sessions[0],
                                                                    valid_sessions[0]};
    const auto dup_lane = skippy::plan_legacy_decode_batch({
        .expected_context_id = 1U,
        .expected_stage_model_id = 2U,
        .sessions = dup_sessions,
        .predicted_token_capacity = 2U,
    });
    ASSERT_FALSE(dup_lane.has_value());
    EXPECT_EQ(dup_lane.error(), StageExecutionError::DuplicateLaneSession);
}

// ---- Batch Iteration & Frontier/Export Layout Tests -------------------------

TEST(StageExecutionBatchTest, PlansMixedBatchWithMRopePositionsAndCausalReadouts) {
    const std::array<Token, 2> req0_tokens{Token{10}, Token{11}};
    const std::array<Token, 1> req1_tokens{Token{20}};
    const std::array<Token, 2> readout_tokens{Token{3}, Token{7}};

    const BatchStageEnvironment env{
        .role = {.stage_range = {0, 8}, .is_filtered_stage = false, .is_terminal_stage = true},
        .context_id = 100U,
        .stage_model_id = 200U,
        .n_pos_per_embd = skippy::kMRopePosPerEmbedding,
        .ubatch_limit = must_batch_limit(64U),
        .kv_unified = true,
        .readout_capabilities =
            {
                .has_decoder = true,
                .has_encoder = false,
                .has_causal_attention = true,
                .is_diffusion = false,
                .vocabulary_size = 32,
            },
    };
    const std::array<BatchIterationItem, 2> items{{
        {
            .session_handle_id = 1U,
            .context_id = 100U,
            .stage_model_id = 200U,
            .sequence_id = SequenceId{0},
            .session_n_past = 4,
            .token_ids = req0_tokens,
            .positions = {},
            .sample_last = true,
            .input_payload = {},
        },
        {
            .session_handle_id = 2U,
            .context_id = 100U,
            .stage_model_id = 200U,
            .sequence_id = SequenceId{1},
            .session_n_past = 9,
            .token_ids = req1_tokens,
            .positions = {},
            .sample_last = false,
            .sampling_backend_enabled = true,
            .readout = CausalReadoutSpec{.token_ids = readout_tokens, .output_capacity = 2U},
            .input_payload = {},
        },
    }};

    const auto plan = skippy::plan_batch_iteration({
        .env = env,
        .items = items,
        .sampled_output_capacity = 1U,
    });
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->total_tokens(), 3U);
    EXPECT_EQ(plan->token_offsets().size(), 3U);
    EXPECT_EQ(plan->token_offsets()[2], 3U);
    EXPECT_EQ(plan->flat_logits_flags()[0], 0U);
    EXPECT_EQ(plan->flat_logits_flags()[1], 1U);
    EXPECT_EQ(plan->flat_logits_flags()[2], 1U);
    ASSERT_EQ(plan->sampled_batch_rows().size(), 1U);
    EXPECT_EQ(plan->sampled_batch_rows()[0], 1);
    ASSERT_EQ(plan->readout_batch_rows().size(), 1U);
    EXPECT_EQ(plan->readout_batch_rows()[0], 2);
    ASSERT_EQ(plan->retire_backend_sampling_indices().size(), 1U);
    EXPECT_EQ(plan->retire_backend_sampling_indices()[0], 1U);

    // Axis 0..2 carry session_n_past + token_index; axis 3 is zeroed for M-RoPE.
    EXPECT_EQ(plan->flat_positions()[0], 4);
    EXPECT_EQ(plan->flat_positions()[1], 5);
    EXPECT_EQ(plan->flat_positions()[2], 9);
    EXPECT_EQ(plan->flat_positions()[(3U * 3U) + 0U], 0);
    EXPECT_EQ(plan->flat_positions()[(3U * 3U) + 1U], 0);
    EXPECT_EQ(plan->flat_positions()[(3U * 3U) + 2U], 0);
}

TEST(StageExecutionBatchTest, RejectsInvalidReadoutsAndExportBatchPreconditions) {
    const std::array<Token, 1> tok{Token{1}};
    const std::array<Token, 1> bad_vocab_tok{Token{99}};
    const CausalReadoutCapabilities caps{
        .has_decoder = true,
        .has_encoder = false,
        .has_causal_attention = true,
        .is_diffusion = false,
        .vocabulary_size = 16,
    };

    // Mutually exclusive sample_last + readout.
    {
        const std::array<BatchIterationItem, 1> items{{
            {
                .session_handle_id = 1U,
                .sequence_id = SequenceId{0},
                .token_ids = tok,
                .positions = {},
                .sample_last = true,
                .readout = CausalReadoutSpec{.token_ids = tok, .output_capacity = 1U},
                .input_payload = {},
            },
        }};
        const auto conflict = skippy::plan_batch_iteration({
            .env = {.readout_capabilities = caps},
            .items = items,
            .sampled_output_capacity = 1U,
        });
        ASSERT_FALSE(conflict.has_value());
        EXPECT_EQ(conflict.error(), StageExecutionError::ReadoutConflictsWithSampling);
    }

    // Out-of-vocabulary readout token.
    {
        const std::array<BatchIterationItem, 1> items{{
            {
                .session_handle_id = 1U,
                .sequence_id = SequenceId{0},
                .token_ids = tok,
                .positions = {},
                .readout = CausalReadoutSpec{.token_ids = bad_vocab_tok, .output_capacity = 1U},
                .input_payload = {},
            },
        }};
        const auto oov = skippy::plan_batch_iteration({
            .env = {.readout_capabilities = caps},
            .items = items,
        });
        ASSERT_FALSE(oov.has_value());
        EXPECT_EQ(oov.error(), StageExecutionError::ReadoutTokenOutOfVocabulary);
    }

    // Exporting multi-lane batch preconditions: kv_unified, non-recurrent/hybrid, total <=
    // ubatch_limit (with typed unbounded default).
    const std::array<BatchIterationItem, 2> export_items{{
        {.session_handle_id = 1U,
         .sequence_id = SequenceId{0},
         .token_ids = tok,
         .positions = {},
         .input_payload = {}},
        {.session_handle_id = 2U,
         .sequence_id = SequenceId{1},
         .token_ids = tok,
         .positions = {},
         .input_payload = {}},
    }};
    const StageExecutionRole export_role{
        .stage_range = {0, 4},
        .is_filtered_stage = true,
        .is_terminal_stage = false,
        .emits_activation_frame = true,
    };
    const auto unbounded_ok = skippy::plan_batch_iteration({
        .env = {.role = export_role, .kv_unified = true},
        .items = export_items,
    });
    EXPECT_TRUE(unbounded_ok.has_value());

    const auto non_unified = skippy::plan_batch_iteration({
        .env = {.role = export_role, .ubatch_limit = must_batch_limit(8U), .kv_unified = false},
        .items = export_items,
    });
    ASSERT_FALSE(non_unified.has_value());
    EXPECT_EQ(non_unified.error(), StageExecutionError::ExportBatchRequiresUnifiedKv);

    const auto recurrent = skippy::plan_batch_iteration({
        .env = {.role = export_role,
                .ubatch_limit = must_batch_limit(8U),
                .kv_unified = true,
                .is_recurrent_or_hybrid = true},
        .items = export_items,
    });
    ASSERT_FALSE(recurrent.has_value());
    EXPECT_EQ(recurrent.error(), StageExecutionError::ExportBatchDisallowedForRecurrentOrHybrid);

    const auto over_ubatch = skippy::plan_batch_iteration({
        .env = {.role = export_role, .ubatch_limit = must_batch_limit(1U), .kv_unified = true},
        .items = export_items,
    });
    ASSERT_FALSE(over_ubatch.has_value());
    EXPECT_EQ(over_ubatch.error(), StageExecutionError::ExportBatchExceedsUbatch);
}

TEST(StageExecutionBatchTest, PlansBatchedFrontierConcatenationAndExportSliceCopies) {
    const ActivationBoundarySpec boundary = make_boundary(7U, 9U, 4);
    std::vector<std::uint8_t> payload0;
    std::vector<std::uint8_t> payload1;
    const ActivationFrameDescriptor frame0 = make_input_frame(boundary, 0, 4, 2U, 4, payload0);
    const ActivationFrameDescriptor frame1 = make_input_frame(boundary, 0, 4, 1U, 4, payload1);

    const std::array<Token, 2> t0{Token{1}, Token{2}};
    const std::array<Token, 1> t1{Token{3}};
    const std::array<BatchIterationItem, 2> items{{
        {
            .session_handle_id = 1U,
            .sequence_id = SequenceId{0},
            .session_n_past = 10,
            .token_ids = t0,
            .positions = {},
            .input_desc = frame0,
            .input_payload = payload0,
        },
        {
            .session_handle_id = 2U,
            .sequence_id = SequenceId{1},
            .session_n_past = 20,
            .token_ids = t1,
            .positions = {},
            .input_desc = frame1,
            .input_payload = payload1,
        },
    }};

    const auto batch_plan = skippy::plan_batch_iteration({
        .env =
            {
                .role = {.stage_range = {4, 8},
                         .is_filtered_stage = true,
                         .is_terminal_stage = true,
                         .emits_activation_frame = false},
                .ubatch_limit = must_batch_limit(16U),
                .input_boundary = boundary,
            },
        .items = items,
    });
    ASSERT_TRUE(batch_plan.has_value());
    ASSERT_EQ(batch_plan->frontier_parts().size(), 1U);
    const auto& frontier = batch_plan->frontier_parts()[0];
    EXPECT_EQ(frontier.combined_dimensions[0], 4);
    EXPECT_EQ(frontier.combined_dimensions[1], 3);
    EXPECT_EQ(frontier.total_payload_bytes, 48U);
    ASSERT_EQ(frontier.copy_slices.size(), 2U);
    EXPECT_EQ(frontier.copy_slices[0].destination_offset_bytes, 0U);
    EXPECT_EQ(frontier.copy_slices[0].copy_bytes, 32U);
    EXPECT_EQ(frontier.copy_slices[1].destination_offset_bytes, 32U);
    EXPECT_EQ(frontier.copy_slices[1].copy_bytes, 16U);
    EXPECT_EQ(frontier.sequence_pos_starts[0], 10);
    EXPECT_EQ(frontier.sequence_pos_starts[1], 20);

    // Export slice planning: packed vs strided 2D vs invalid packed axis 0.
    const ActivationPartDescriptor dst_part = frame1.parts()[0];
    const auto f32_block = make_f32_block();
    const auto packed = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32_block,
                          .dimensions = {4, 3, 1, 1},
                          .byte_strides = {4U, 16U, 48U, 48U}},
        .destination_part = dst_part,
        .batch_total_tokens = 3U,
        .request_token_offset = 2U,
        .request_token_count = 1U,
    });
    ASSERT_TRUE(packed.has_value());
    EXPECT_EQ(packed->kind(), ExportSliceTransferKind::PackedPlanes);
    ASSERT_EQ(packed->ops().size(), 1U);
    EXPECT_EQ(packed->ops()[0].source_offset_bytes, 32U);
    EXPECT_EQ(packed->ops()[0].row_bytes, 16U);

    // Non-packed inner stride on axis 1 produces Strided2D transfer.
    const auto strided = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32_block,
                          .dimensions = {8, 3, 1, 1},
                          .byte_strides = {4U, 32U, 96U, 96U}},
        .destination_part = dst_part,
        .batch_total_tokens = 3U,
        .request_token_offset = 2U,
        .request_token_count = 1U,
    });
    ASSERT_TRUE(strided.has_value());
    EXPECT_EQ(strided->kind(), ExportSliceTransferKind::Strided2D);
    ASSERT_EQ(strided->ops().size(), 1U);
    EXPECT_EQ(strided->ops()[0].source_offset_bytes, 64U);
    EXPECT_EQ(strided->ops()[0].row_bytes, 16U);
    EXPECT_EQ(strided->ops()[0].source_row_stride_bytes, 32U);

    // Non-packed on token_axis == 0 is rejected.
    const ActivationPartRank rank2 = make_rank(2U);
    ActivationPartDescriptor axis0_part = dst_part;
    axis0_part.token_axis = make_axis(0, rank2);
    axis0_part.byte_strides = {4U, 4U, 0U, 0U};
    axis0_part.payload_bytes = 16U;
    axis0_part.dimensions = {1, 4, 0, 0};
    const auto invalid_axis0 = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32_block,
                          .dimensions = {3, 4, 1, 1},
                          .byte_strides = {8U, 24U, 24U, 24U}},
        .destination_part = axis0_part,
        .batch_total_tokens = 3U,
        .request_token_offset = 0U,
        .request_token_count = 1U,
    });
    ASSERT_FALSE(invalid_axis0.has_value());
    EXPECT_EQ(invalid_axis0.error(), StageExecutionError::InvalidTokenAxis);

    // Packed path must reject non-token dimension mismatches and destination token count
    // mismatches.
    const auto packed_dim0_mismatch = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32_block,
                          .dimensions = {2, 3, 1, 1},
                          .byte_strides = {4U, 16U, 48U, 48U}},
        .destination_part = dst_part,
        .batch_total_tokens = 3U,
        .request_token_offset = 0U,
        .request_token_count = 1U,
    });
    ASSERT_FALSE(packed_dim0_mismatch.has_value());
    EXPECT_EQ(packed_dim0_mismatch.error(), StageExecutionError::ExportTensorShapeMismatch);

    const auto packed_part_tok_mismatch = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32_block,
                          .dimensions = {4, 3, 1, 1},
                          .byte_strides = {4U, 16U, 48U, 48U}},
        .destination_part = frame0.parts()[0], // dimensions[1] == 2 != request_token_count (1)
        .batch_total_tokens = 3U,
        .request_token_offset = 0U,
        .request_token_count = 1U,
    });
    ASSERT_FALSE(packed_part_tok_mismatch.has_value());
    EXPECT_EQ(packed_part_tok_mismatch.error(), StageExecutionError::ExportTensorShapeMismatch);

    const auto strided_part_tok_mismatch = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32_block,
                          .dimensions = {8, 3, 1, 1},
                          .byte_strides = {4U, 32U, 96U, 96U}},
        .destination_part = frame0.parts()[0], // dimensions[1] == 2 != request_token_count (1)
        .batch_total_tokens = 3U,
        .request_token_offset = 0U,
        .request_token_count = 1U,
    });
    ASSERT_FALSE(strided_part_tok_mismatch.has_value());
    EXPECT_EQ(strided_part_tok_mismatch.error(), StageExecutionError::ExportTensorShapeMismatch);
}

TEST(StageExecutionBatchTest, RecomputesCombinedUpperByteStridesAndGuardsPackedRank3Exports) {
    const ActivationPartRank rank3 = make_rank(3U);
    const TokenAxis axis1 = make_axis(1, rank3);
    const ActivationBlockSpec f32 = make_f32_block();
    const auto part_spec = ActivationPartSpec::make({
        .identity = make_identity(0x31),
        .block_spec = f32,
        .rank = rank3,
        .token_axis = axis1,
        .optional = false,
        .dimensions = {4, -1, 2, 1},
    });
    ASSERT_TRUE(part_spec.has_value());
    const auto boundary = ActivationBoundarySpec::make(
        skippy::kActivationBoundaryDescVersion, make_identity(0x30), std::span{&*part_spec, 1U});
    ASSERT_TRUE(boundary.has_value());

    auto make_rank3_frame = [&](std::uint32_t tokens, std::vector<std::uint8_t>& payload) {
        const std::array<std::int64_t, 4> dims{4, static_cast<std::int64_t>(tokens), 2, 1};
        const auto layout = skippy::compute_packed_part_layout(f32, rank3, dims);
        if (!layout.has_value()) std::abort();
        const ActivationPartDescriptor part{
            .identity = part_spec->identity(),
            .block_spec = f32,
            .rank = rank3,
            .token_axis = axis1,
            .optional = false,
            .dimensions = dims,
            .byte_strides = layout->byte_strides,
            .payload_offset = 0U,
            .payload_bytes = layout->payload_bytes,
        };
        payload.assign(static_cast<std::size_t>(layout->payload_bytes), std::uint8_t{0x1B});
        return ActivationFrameDescriptor::from_spec({
            .version = skippy::kActivationFrameVersion,
            .layer_start = 0,
            .layer_end = 4,
            .token_count = tokens,
            .sequence_count = 1U,
            .frontier_identity = boundary->frontier_identity(),
            .parts = {part},
            .payload_bytes = layout->payload_bytes,
        });
    };

    std::vector<std::uint8_t> p0;
    std::vector<std::uint8_t> p1;
    const ActivationFrameDescriptor f0 = make_rank3_frame(2U, p0);
    const ActivationFrameDescriptor f1 = make_rank3_frame(1U, p1);
    const std::array<Token, 2> t0{Token{1}, Token{2}};
    const std::array<Token, 1> t1{Token{3}};
    const std::array<BatchIterationItem, 2> items{{
        {.session_handle_id = 1U,
         .sequence_id = SequenceId{0},
         .token_ids = t0,
         .positions = {},
         .input_desc = f0,
         .input_payload = p0},
        {.session_handle_id = 2U,
         .sequence_id = SequenceId{1},
         .token_ids = t1,
         .positions = {},
         .input_desc = f1,
         .input_payload = p1},
    }};
    const auto plan = skippy::plan_batch_iteration({
        .env = {.role = {.stage_range = {4, 8},
                         .is_filtered_stage = true,
                         .is_terminal_stage = true},
                .input_boundary = *boundary},
        .items = items,
    });
    ASSERT_TRUE(plan.has_value());
    ASSERT_EQ(plan->frontier_parts().size(), 1U);
    const auto& frontier = plan->frontier_parts()[0];
    EXPECT_EQ(frontier.combined_dimensions, (std::array<std::int64_t, 4>{4, 3, 2, 1}));
    // Stride[2] must be recomputed for total_tokens=3: 4 * 4B * 3 = 48B (not req0's 32B).
    EXPECT_EQ(frontier.byte_strides, (std::array<std::uint64_t, 4>{4U, 16U, 48U, 0U}));
    EXPECT_EQ(frontier.total_payload_bytes, 96U);

    // Valid rank-3 packed export vs outer dimension mismatch rejection.
    const ActivationPartDescriptor& dst_rank3 = f0.parts()[0];
    const auto rank3_ok = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32,
                          .dimensions = {4, 3, 2, 1},
                          .byte_strides = {4U, 16U, 48U, 96U}},
        .destination_part = dst_rank3,
        .batch_total_tokens = 3U,
        .request_token_offset = 1U,
        .request_token_count = 2U,
    });
    ASSERT_TRUE(rank3_ok.has_value());
    ASSERT_EQ(rank3_ok->ops().size(), 2U);
    EXPECT_EQ(rank3_ok->ops()[0].source_offset_bytes, 16U);
    EXPECT_EQ(rank3_ok->ops()[1].source_offset_bytes, 64U);

    const auto rank3_outer_mismatch = skippy::plan_batched_export_copy({
        .source_tensor = {.block_spec = f32,
                          .dimensions = {4, 3, 1, 1},
                          .byte_strides = {4U, 16U, 48U, 48U}},
        .destination_part = dst_rank3,
        .batch_total_tokens = 3U,
        .request_token_offset = 1U,
        .request_token_count = 2U,
    });
    ASSERT_FALSE(rank3_outer_mismatch.has_value());
    EXPECT_EQ(rank3_outer_mismatch.error(), StageExecutionError::ExportTensorShapeMismatch);
}

// ---- CPU Topology & Thread Fallback Tests -----------------------------------

TEST(CpuTopologyTest, PhysicalCoreCountIsPositiveAndDeterministic) {
    const std::int32_t first = skippy::physical_core_count();
    const std::int32_t second = skippy::physical_core_count();
    EXPECT_GE(first, 1);
    EXPECT_EQ(first, second);

    struct FallbackCase {
        std::uint32_t hw_concurrency;
        std::int32_t expected;
    };
    for (const auto& tc : std::array<FallbackCase, 5>{{
             {.hw_concurrency = 0U, .expected = 4},
             {.hw_concurrency = 1U, .expected = 1},
             {.hw_concurrency = 4U, .expected = 4},
             {.hw_concurrency = 8U, .expected = 4},
             {.hw_concurrency = 32U, .expected = 16},
         }}) {
        EXPECT_EQ(skippy::resolve_fallback_thread_count(tc.hw_concurrency), tc.expected);
    }
}

} // namespace
