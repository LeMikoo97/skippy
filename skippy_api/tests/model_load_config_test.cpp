#include "model_load_config.h"

#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <regex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ContextCapabilities;
using skippy::ContextCapabilityInputs;
using skippy::ContextTokensPerLane;
using skippy::FileLoadMethod;
using skippy::HostExpertRange;
using skippy::LaneCount;
using skippy::LoadConfigError;
using skippy::ModelLoadMode;
using skippy::ModelSplitMode;
using skippy::MtpSourceMode;
using skippy::RecurrentRollbackDepth;
using skippy::RuntimeLoadDefaults;
using skippy::SelectedBackendDevice;
using skippy::StageFrontierValidationInputs;
using skippy::TristateOverride;

// ---- T12 Negative Compilation Pins ------------------------------------------

static_assert(!std::is_default_constructible_v<HostExpertRange>);
static_assert(!std::is_constructible_v<HostExpertRange, std::int32_t, std::int32_t>);
static_assert(std::is_trivially_copyable_v<HostExpertRange>);

static_assert(!std::is_default_constructible_v<LaneCount>);
static_assert(!std::is_constructible_v<LaneCount, std::int32_t>);
static_assert(!std::is_constructible_v<LaneCount, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<LaneCount>);

static_assert(!std::is_default_constructible_v<ContextTokensPerLane>);
static_assert(!std::is_constructible_v<ContextTokensPerLane, std::int32_t>);
static_assert(!std::is_constructible_v<ContextTokensPerLane, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<ContextTokensPerLane>);

static_assert(!std::is_default_constructible_v<RecurrentRollbackDepth>);
static_assert(!std::is_constructible_v<RecurrentRollbackDepth, std::int32_t>);
static_assert(!std::is_constructible_v<RecurrentRollbackDepth, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<RecurrentRollbackDepth>);

static_assert(!std::is_default_constructible_v<SelectedBackendDevice>);
static_assert(!std::is_constructible_v<SelectedBackendDevice, std::string_view>);
static_assert(!std::is_constructible_v<SelectedBackendDevice, std::string>);
static_assert(std::is_nothrow_move_constructible_v<SelectedBackendDevice>);
static_assert(std::is_nothrow_destructible_v<SelectedBackendDevice>);

// ---- Concept Probes for SelectedBackendDevice::name() -----------------------

template <typename T>
concept DeviceNameOfLvalue = requires(const T& dev) {
    { dev.name() } -> std::same_as<std::string_view>;
};

template <typename T>
concept DeviceNameOfTemporary = requires(T dev) { std::move(dev).name(); };

static_assert(DeviceNameOfLvalue<SelectedBackendDevice>);
static_assert(!DeviceNameOfTemporary<SelectedBackendDevice>);

// ---- Constexpr Enum & Function Pins -----------------------------------------

static_assert(skippy::parse_tristate_override(-1) == TristateOverride::Auto);
static_assert(skippy::parse_tristate_override(0) == TristateOverride::ForceFalse);
static_assert(skippy::parse_tristate_override(1) == TristateOverride::ForceTrue);
static_assert(skippy::parse_tristate_override(2) ==
              std::unexpected(LoadConfigError::InvalidTristate));

static_assert(skippy::parse_model_load_mode(0) == ModelLoadMode::RuntimeSlice);
static_assert(skippy::parse_model_load_mode(2) == ModelLoadMode::ArtifactSlice);
static_assert(skippy::parse_model_load_mode(3) ==
              std::unexpected(LoadConfigError::InvalidLoadMode));

static_assert(skippy::parse_mtp_source_mode(0) == MtpSourceMode::Disabled);
static_assert(skippy::parse_mtp_source_mode(2) == MtpSourceMode::External);
static_assert(skippy::parse_mtp_source_mode(-1) ==
              std::unexpected(LoadConfigError::InvalidMtpSource));

static_assert(skippy::parse_model_split_mode(-1) == ModelSplitMode::Auto);
static_assert(skippy::parse_model_split_mode(3) == ModelSplitMode::Tensor);
static_assert(skippy::parse_model_split_mode(4) ==
              std::unexpected(LoadConfigError::InvalidSplitMode));

static_assert(skippy::resolve_tristate(TristateOverride::Auto, true));
static_assert(!skippy::resolve_tristate(TristateOverride::Auto, false));
static_assert(!skippy::resolve_tristate(TristateOverride::ForceFalse, true));
static_assert(skippy::resolve_tristate(TristateOverride::ForceTrue, false));

static_assert(skippy::resolve_fallback_thread_count(0U) == 4);
static_assert(skippy::resolve_fallback_thread_count(4U) == 4);
static_assert(skippy::resolve_fallback_thread_count(16U) == 8);

TEST(ModelLoadConfigTest, ParsesEnumsAndRejectsInvalidValues) {
    struct TristateCase {
        std::int32_t raw;
        std::expected<TristateOverride, LoadConfigError> expected;
    };
    for (const auto& tc : std::array<TristateCase, 6>{{
             {.raw = -1, .expected = TristateOverride::Auto},
             {.raw = 0, .expected = TristateOverride::ForceFalse},
             {.raw = 1, .expected = TristateOverride::ForceTrue},
             {.raw = -2, .expected = std::unexpected(LoadConfigError::InvalidTristate)},
             {.raw = 2, .expected = std::unexpected(LoadConfigError::InvalidTristate)},
             {.raw = std::numeric_limits<std::int32_t>::max(),
              .expected = std::unexpected(LoadConfigError::InvalidTristate)},
         }}) {
        EXPECT_EQ(skippy::parse_tristate_override(tc.raw), tc.expected);
    }

    EXPECT_EQ(skippy::parse_model_load_mode(0), ModelLoadMode::RuntimeSlice);
    EXPECT_EQ(skippy::parse_model_load_mode(1), ModelLoadMode::LayerPackage);
    EXPECT_EQ(skippy::parse_model_load_mode(2), ModelLoadMode::ArtifactSlice);
    EXPECT_EQ(skippy::parse_model_load_mode(-1), std::unexpected(LoadConfigError::InvalidLoadMode));
    EXPECT_EQ(skippy::parse_model_load_mode(3), std::unexpected(LoadConfigError::InvalidLoadMode));

    EXPECT_EQ(skippy::parse_mtp_source_mode(0), MtpSourceMode::Disabled);
    EXPECT_EQ(skippy::parse_mtp_source_mode(1), MtpSourceMode::Integrated);
    EXPECT_EQ(skippy::parse_mtp_source_mode(2), MtpSourceMode::External);
    EXPECT_EQ(skippy::parse_mtp_source_mode(-1),
              std::unexpected(LoadConfigError::InvalidMtpSource));
    EXPECT_EQ(skippy::parse_mtp_source_mode(3), std::unexpected(LoadConfigError::InvalidMtpSource));

    EXPECT_EQ(skippy::parse_model_split_mode(-1), ModelSplitMode::Auto);
    EXPECT_EQ(skippy::parse_model_split_mode(0), ModelSplitMode::None);
    EXPECT_EQ(skippy::parse_model_split_mode(1), ModelSplitMode::Layer);
    EXPECT_EQ(skippy::parse_model_split_mode(2), ModelSplitMode::Row);
    EXPECT_EQ(skippy::parse_model_split_mode(3), ModelSplitMode::Tensor);
    EXPECT_EQ(skippy::parse_model_split_mode(-2),
              std::unexpected(LoadConfigError::InvalidSplitMode));
    EXPECT_EQ(skippy::parse_model_split_mode(4),
              std::unexpected(LoadConfigError::InvalidSplitMode));
}

TEST(ModelLoadConfigTest, StrongTypesValidateBounds) {
    // HostExpertRange
    const auto valid_range = HostExpertRange::make(4, 12);
    ASSERT_TRUE(valid_range.has_value());
    EXPECT_EQ(valid_range->start(), 4);
    EXPECT_EQ(valid_range->end(), 12);
    EXPECT_EQ(valid_range->span(), 8);

    const auto max_range = HostExpertRange::make(0, 4096);
    ASSERT_TRUE(max_range.has_value());
    EXPECT_EQ(max_range->span(), 4096);

    EXPECT_EQ(HostExpertRange::make(-1, 2),
              std::unexpected(LoadConfigError::InvalidHostExpertRange));
    EXPECT_EQ(HostExpertRange::make(3, 3),
              std::unexpected(LoadConfigError::InvalidHostExpertRange));
    EXPECT_EQ(HostExpertRange::make(5, 2),
              std::unexpected(LoadConfigError::InvalidHostExpertRange));
    EXPECT_EQ(HostExpertRange::make(0, 4097),
              std::unexpected(LoadConfigError::HostExpertSpanTooLarge));

    // LaneCount
    EXPECT_EQ(LaneCount::make(-1), std::unexpected(LoadConfigError::ZeroLaneCount));
    EXPECT_EQ(LaneCount::make(0), std::unexpected(LoadConfigError::ZeroLaneCount));
    EXPECT_EQ(LaneCount::make(0U), std::unexpected(LoadConfigError::ZeroLaneCount));
    ASSERT_TRUE(LaneCount::make(4).has_value());
    EXPECT_EQ(LaneCount::make(4)->get(), 4U);
    ASSERT_TRUE(LaneCount::make(8U).has_value());
    EXPECT_EQ(LaneCount::make(8U)->get(), 8U);

    // ContextTokensPerLane
    EXPECT_EQ(ContextTokensPerLane::default_value().get(), 512U);
    EXPECT_EQ(ContextTokensPerLane::make(0), std::unexpected(LoadConfigError::ZeroContextTokens));
    EXPECT_EQ(ContextTokensPerLane::make(-10), std::unexpected(LoadConfigError::ZeroContextTokens));
    EXPECT_EQ(ContextTokensPerLane::make(0U), std::unexpected(LoadConfigError::ZeroContextTokens));
    ASSERT_TRUE(ContextTokensPerLane::make(2048).has_value());
    EXPECT_EQ(ContextTokensPerLane::make(2048)->get(), 2048U);

    // RecurrentRollbackDepth
    EXPECT_EQ(RecurrentRollbackDepth::default_value().get(), 2U);
    EXPECT_EQ(RecurrentRollbackDepth::zero().get(), 0U);
    EXPECT_EQ(RecurrentRollbackDepth::make(-1),
              std::unexpected(LoadConfigError::RollbackDepthOutOfRange));
    EXPECT_EQ(RecurrentRollbackDepth::make(65),
              std::unexpected(LoadConfigError::RollbackDepthOutOfRange));
    EXPECT_EQ(RecurrentRollbackDepth::make(65U),
              std::unexpected(LoadConfigError::RollbackDepthOutOfRange));
    ASSERT_TRUE(RecurrentRollbackDepth::make(0).has_value());
    ASSERT_TRUE(RecurrentRollbackDepth::make(64U).has_value());
    EXPECT_EQ(RecurrentRollbackDepth::make(64U)->get(), 64U);

    // SelectedBackendDevice
    const auto auto_dev = SelectedBackendDevice::auto_device();
    EXPECT_TRUE(auto_dev.is_auto());
    EXPECT_FALSE(auto_dev.is_cpu());
    EXPECT_EQ(auto_dev.name(), "");

    const auto cpu_dev = SelectedBackendDevice::cpu();
    EXPECT_FALSE(cpu_dev.is_auto());
    EXPECT_TRUE(cpu_dev.is_cpu());
    EXPECT_EQ(cpu_dev.name(), "CPU");

    const auto named_cpu0 = SelectedBackendDevice::named("CPU0");
    ASSERT_TRUE(named_cpu0.has_value());
    EXPECT_TRUE(named_cpu0->is_cpu());
    EXPECT_EQ(named_cpu0->name(), "CPU0");

    const auto named_mtl = SelectedBackendDevice::named("MTL0");
    ASSERT_TRUE(named_mtl.has_value());
    EXPECT_FALSE(named_mtl->is_auto());
    EXPECT_FALSE(named_mtl->is_cpu());
    EXPECT_EQ(named_mtl->name(), "MTL0");

    EXPECT_EQ(SelectedBackendDevice::named(""), std::unexpected(LoadConfigError::EmptyDeviceName));
}

TEST(ModelLoadConfigTest, RuntimeDefaultsAndFileLoadMethodPrecedence) {
    const RuntimeLoadDefaults defaults{};
    EXPECT_EQ(defaults.cache_type_k, 1);
    EXPECT_EQ(defaults.cache_type_v, 1);
    EXPECT_EQ(defaults.kv_offload, TristateOverride::Auto);
    EXPECT_EQ(defaults.kv_unified, TristateOverride::Auto);
    EXPECT_EQ(defaults.swa_full, TristateOverride::Auto);
    EXPECT_EQ(defaults.kv_lazy_clear, TristateOverride::Auto);
    EXPECT_EQ(defaults.kv_release_pages, TristateOverride::Auto);
    EXPECT_EQ(defaults.kv_row_attention, TristateOverride::Auto);
    EXPECT_EQ(defaults.op_offload, TristateOverride::Auto);
    EXPECT_EQ(defaults.split_mode, ModelSplitMode::Auto);
    EXPECT_EQ(defaults.recurrent_rollback_tokens, RecurrentRollbackDepth::default_value());

    struct FileMethodCase {
        bool direct_io;
        bool mlock;
        std::optional<bool> mmap_override;
        FileLoadMethod expected;
    };
    for (const auto& tc : std::array<FileMethodCase, 6>{{
             {.direct_io = true,
              .mlock = true,
              .mmap_override = true,
              .expected = FileLoadMethod::DirectIo},
             {.direct_io = false,
              .mlock = true,
              .mmap_override = false,
              .expected = FileLoadMethod::Mlock},
             {.direct_io = false,
              .mlock = false,
              .mmap_override = true,
              .expected = FileLoadMethod::Mmap},
             {.direct_io = false,
              .mlock = false,
              .mmap_override = false,
              .expected = FileLoadMethod::NoMmap},
             {.direct_io = false,
              .mlock = false,
              .mmap_override = std::nullopt,
              .expected = FileLoadMethod::Default},
             {.direct_io = true,
              .mlock = false,
              .mmap_override = std::nullopt,
              .expected = FileLoadMethod::DirectIo},
         }}) {
        EXPECT_EQ(skippy::resolve_file_load_method(tc.direct_io, tc.mlock, tc.mmap_override),
                  tc.expected);
    }
}

TEST(ModelLoadConfigTest, BuildHostExpertRegexMatchesExpectedBlockTensors) {
    const auto single = HostExpertRange::make(3, 4);
    ASSERT_TRUE(single.has_value());
    EXPECT_EQ(skippy::build_host_expert_regex(*single),
              R"(^blk\.(?:3)\.ffn_(up|down|gate|gate_up)_(ch|)exps)");

    const auto range = HostExpertRange::make(2, 5);
    ASSERT_TRUE(range.has_value());
    const std::string regex_text = skippy::build_host_expert_regex(*range);
    EXPECT_EQ(regex_text, R"(^blk\.(?:2|3|4)\.ffn_(up|down|gate|gate_up)_(ch|)exps)");

    const std::regex compiled(regex_text);
    EXPECT_TRUE(std::regex_search("blk.2.ffn_gate_up_exps.weight", compiled));
    EXPECT_TRUE(std::regex_search("blk.3.ffn_down_chexps.weight", compiled));
    EXPECT_TRUE(std::regex_search("blk.4.ffn_up_exps.bias", compiled));
    EXPECT_FALSE(std::regex_search("blk.1.ffn_up_exps.weight", compiled));
    EXPECT_FALSE(std::regex_search("blk.5.ffn_down_exps.weight", compiled));
    EXPECT_FALSE(std::regex_search("blk.3.attn_q.weight", compiled));
}

TEST(ModelLoadConfigTest, DerivesContextCapabilitiesAndTotalTokens) {
    struct CapabilityCase {
        ContextCapabilityInputs in;
        ContextCapabilities expected;
    };
    for (const auto& tc : std::array<CapabilityCase, 6>{{
             // Standard causal decoder
             {.in = {.has_decoder = true},
              .expected = {.classifier = false, .pooled_embeddings = false}},
             // Encoder-only embedding
             {.in = {.has_encoder = true},
              .expected = {.classifier = false, .pooled_embeddings = true}},
             // Encoder-decoder seq2seq keeps logits, not pooled embeddings
             {.in = {.has_encoder = true, .has_decoder = true, .has_non_empty_pooling = true},
              .expected = {.classifier = false, .pooled_embeddings = false}},
             // Pure classifier without generation head
             {.in = {.has_decoder = true, .has_cls_head = true, .has_output_head = false},
              .expected = {.classifier = true, .pooled_embeddings = true}},
             // Model carrying both cls head and LM output head keeps logits
             {.in = {.has_decoder = true, .has_cls_head = true, .has_output_head = true},
              .expected = {.classifier = false, .pooled_embeddings = false}},
             // Decoder with explicit pooling type
             {.in = {.has_decoder = true, .has_non_empty_pooling = true},
              .expected = {.classifier = false, .pooled_embeddings = true}},
         }}) {
        EXPECT_EQ(skippy::derive_context_capabilities(tc.in), tc.expected);
    }

    const auto ok_total = skippy::compute_total_context_tokens(*ContextTokensPerLane::make(1024),
                                                               *LaneCount::make(4));
    ASSERT_TRUE(ok_total.has_value());
    EXPECT_EQ(*ok_total, 4096U);

    const auto overflow = skippy::compute_total_context_tokens(
        *ContextTokensPerLane::make(0x4000'0000U), *LaneCount::make(4U));
    EXPECT_EQ(overflow, std::unexpected(LoadConfigError::ContextCapacityOverflow));
}

TEST(ModelLoadConfigTest, ValidatesStageLoadInputsAndRejectsEveryBadCase) {
    const std::array<std::string_view, 2> residents{"blk.0.attn_q.weight", "blk.0.attn_k.weight"};
    const std::array<std::string_view, 1> imp_ids{"act.in"};
    const std::array<std::string_view, 1> imp_binds{"inp_0"};
    const std::array<std::string_view, 1> exp_ids{"act.out"};
    const std::array<std::string_view, 1> exp_binds{"out_0"};

    // Valid source stage (layer_start == 0, non-terminal, no imports, non-empty exports)
    EXPECT_TRUE(skippy::validate_stage_load_inputs(StageFrontierValidationInputs{
                                                       .layer_start = 0,
                                                       .is_terminal_stage = false,
                                                       .execution_contract = "contract-v1",
                                                       .resident_tensor_names = residents,
                                                       .import_identities = {},
                                                       .import_bindings = {},
                                                       .export_identities = exp_ids,
                                                       .export_bindings = exp_binds,
                                                   })
                    .has_value());

    // Valid single-stage full range (layer_start == 0, terminal, no imports, no exports)
    EXPECT_TRUE(skippy::validate_stage_load_inputs(StageFrontierValidationInputs{
                                                       .layer_start = 0,
                                                       .is_terminal_stage = true,
                                                       .execution_contract = "contract-v1",
                                                       .resident_tensor_names = residents,
                                                       .import_identities = {},
                                                       .import_bindings = {},
                                                       .export_identities = {},
                                                       .export_bindings = {},
                                                   })
                    .has_value());

    // Valid middle stage (layer_start > 0, non-terminal, imports and exports)
    EXPECT_TRUE(skippy::validate_stage_load_inputs(StageFrontierValidationInputs{
                                                       .layer_start = 8,
                                                       .is_terminal_stage = false,
                                                       .execution_contract = "contract-v1",
                                                       .resident_tensor_names = residents,
                                                       .import_identities = imp_ids,
                                                       .import_bindings = imp_binds,
                                                       .export_identities = exp_ids,
                                                       .export_bindings = exp_binds,
                                                   })
                    .has_value());

    // Valid terminal stage (layer_start > 0, terminal, imports, no exports)
    EXPECT_TRUE(skippy::validate_stage_load_inputs(StageFrontierValidationInputs{
                                                       .layer_start = 16,
                                                       .is_terminal_stage = true,
                                                       .execution_contract = "contract-v1",
                                                       .resident_tensor_names = residents,
                                                       .import_identities = imp_ids,
                                                       .import_bindings = imp_binds,
                                                       .export_identities = {},
                                                       .export_bindings = {},
                                                   })
                    .has_value());

    const std::array<std::string_view, 2> empty_res{"blk.0.w", ""};
    const std::array<std::string_view, 2> dup_res{"blk.0.w", "blk.0.w"};
    const std::array<std::string_view, 2> two_ids{"id0", "id1"};
    const std::array<std::string_view, 2> empty_id{"", "id1"};
    const std::array<std::string_view, 2> dup_ids{"id0", "id0"};
    const std::array<std::string_view, 2> two_binds{"b0", "b1"};
    const std::array<std::string_view, 2> empty_bind{"b0", ""};
    const std::array<std::string_view, 2> dup_binds{"b0", "b0"};

    struct ValidationCase {
        StageFrontierValidationInputs in;
        LoadConfigError expected;
    };
    const std::array<ValidationCase, 12> bad_cases{{
        {.in = {.layer_start = 0,
                .is_terminal_stage = true,
                .execution_contract = "c",
                .resident_tensor_names = {},
                .import_identities = {},
                .import_bindings = {},
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::MissingResidentTensors},
        {.in = {.layer_start = 0,
                .is_terminal_stage = true,
                .execution_contract = {},
                .resident_tensor_names = residents,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::MissingExecutionContract},
        {.in = {.layer_start = 0,
                .is_terminal_stage = true,
                .execution_contract = "c",
                .resident_tensor_names = empty_res,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::EmptyResidentName},
        {.in = {.layer_start = 0,
                .is_terminal_stage = true,
                .execution_contract = "c",
                .resident_tensor_names = dup_res,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::DuplicateResidentName},
        {.in = {.layer_start = 8,
                .is_terminal_stage = true,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::MissingFrontierPair},
        {.in = {.layer_start = 0,
                .is_terminal_stage = false,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::MissingFrontierPair},
        {.in = {.layer_start = 8,
                .is_terminal_stage = false,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = imp_ids,
                .import_bindings = imp_binds,
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::MissingFrontierPair},
        {.in = {.layer_start = 0,
                .is_terminal_stage = false,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = two_ids,
                .export_bindings = exp_binds},
         .expected = LoadConfigError::MissingFrontierPair},
        {.in = {.layer_start = 8,
                .is_terminal_stage = true,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = empty_id,
                .import_bindings = two_binds,
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::EmptyFrontierEntry},
        {.in = {.layer_start = 0,
                .is_terminal_stage = false,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = two_ids,
                .export_bindings = empty_bind},
         .expected = LoadConfigError::EmptyFrontierEntry},
        {.in = {.layer_start = 8,
                .is_terminal_stage = true,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = dup_ids,
                .import_bindings = two_binds,
                .export_identities = {},
                .export_bindings = {}},
         .expected = LoadConfigError::DuplicateFrontierIdentity},
        {.in = {.layer_start = 0,
                .is_terminal_stage = false,
                .execution_contract = "c",
                .resident_tensor_names = residents,
                .import_identities = {},
                .import_bindings = {},
                .export_identities = two_ids,
                .export_bindings = dup_binds},
         .expected = LoadConfigError::DuplicateFrontierBinding},
    }};
    for (const auto& tc : bad_cases) {
        EXPECT_EQ(skippy::validate_stage_load_inputs(tc.in), std::unexpected(tc.expected));
    }
}

TEST(ModelLoadConfigTest, FallbackThreadCountCoversBoundaryValues) {
    struct ThreadCase {
        std::uint32_t hw;
        std::int32_t expected;
    };
    for (const auto& tc : std::array<ThreadCase, 7>{{
             {.hw = 0U, .expected = 4},
             {.hw = 1U, .expected = 1},
             {.hw = 2U, .expected = 2},
             {.hw = 4U, .expected = 4},
             {.hw = 5U, .expected = 2},
             {.hw = 12U, .expected = 6},
             {.hw = std::numeric_limits<std::uint32_t>::max(),
              .expected = std::numeric_limits<std::int32_t>::max()},
         }}) {
        EXPECT_EQ(skippy::resolve_fallback_thread_count(tc.hw), tc.expected);
    }
}

} // namespace
