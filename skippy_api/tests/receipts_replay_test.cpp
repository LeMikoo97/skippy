#include "receipts_replay.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ReceiptAttentionWindowKind;
using skippy::ReceiptCaptureMode;
using skippy::ReceiptCellId;
using skippy::ReceiptGlueColumnBounds;
using skippy::ReceiptGlueEvalKind;
using skippy::ReceiptGlueScalarType;
using skippy::ReceiptGlueValueSpec;
using skippy::ReceiptLayerId;
using skippy::ReceiptMemoryEvent;
using skippy::ReceiptMemoryOp;
using skippy::ReceiptPosition;
using skippy::ReceiptReplayAnchor;
using skippy::ReceiptReplayBatchConfig;
using skippy::ReceiptReplayContextConfig;
using skippy::ReceiptReplayDecodeStep;
using skippy::ReceiptReplayError;
using skippy::ReceiptReplaySeqRmStep;
using skippy::ReceiptReplayStep;
using skippy::ReceiptReplayStepKind;
using skippy::ReceiptStepIndex;
using skippy::ReceiptTensorKind;
using skippy::ReceiptTurnStateTracker;
using skippy::SequenceId;
using skippy::Token;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

static_assert(!std::is_default_constructible_v<ReceiptPosition>);
static_assert(!std::is_constructible_v<ReceiptPosition, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptPosition>);

static_assert(!std::is_default_constructible_v<ReceiptLayerId>);
static_assert(!std::is_constructible_v<ReceiptLayerId, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptLayerId>);

static_assert(!std::is_default_constructible_v<ReceiptCellId>);
static_assert(!std::is_constructible_v<ReceiptCellId, std::uint32_t>);
static_assert(!std::is_constructible_v<ReceiptCellId, std::int64_t>);
static_assert(std::is_trivially_copyable_v<ReceiptCellId>);

static_assert(!std::is_default_constructible_v<ReceiptStepIndex>);
static_assert(!std::is_constructible_v<ReceiptStepIndex, std::size_t>);
static_assert(!std::is_constructible_v<ReceiptStepIndex, std::int64_t>);
static_assert(std::is_trivially_copyable_v<ReceiptStepIndex>);

static_assert(std::to_underlying(ReceiptTensorKind::MixingStateOut) == 11);
static_assert(std::to_underlying(ReceiptAttentionWindowKind::Chunked) == 2);
static_assert(std::to_underlying(ReceiptMemoryOp::Compact) == 6);
static_assert(std::to_underlying(ReceiptReplayStepKind::SeqRm) == 1);
static_assert(std::to_underlying(ReceiptCaptureMode::Region) == 4);

static_assert(std::is_nothrow_default_constructible_v<ReceiptTurnStateTracker>);
static_assert(!std::is_copy_constructible_v<ReceiptTurnStateTracker>);
static_assert(!std::is_copy_assignable_v<ReceiptTurnStateTracker>);
static_assert(std::is_nothrow_move_constructible_v<ReceiptTurnStateTracker>);
static_assert(std::is_nothrow_move_assignable_v<ReceiptTurnStateTracker>);
static_assert(std::is_nothrow_destructible_v<ReceiptTurnStateTracker>);

template <typename T>
concept ReportedSequencesOfLvalue = requires(const T& tracker) { tracker.reported_sequences(); };
template <typename T>
concept ReportedSequencesOfTemporary =
    requires(T tracker) { std::move(tracker).reported_sequences(); };

static_assert(ReportedSequencesOfLvalue<ReceiptTurnStateTracker>);
static_assert(!ReportedSequencesOfTemporary<ReceiptTurnStateTracker>);

ReceiptPosition make_pos(std::int32_t value) {
    const auto res = ReceiptPosition::make(value);
    if (!res.has_value()) std::abort();
    return *res;
}

ReceiptLayerId make_layer(std::int32_t value) {
    const auto res = ReceiptLayerId::make(value);
    if (!res.has_value()) std::abort();
    return *res;
}

ReceiptReplayDecodeStep make_decode_step(std::vector<SequenceId> seqs,
                                         std::vector<ReceiptPosition> pos,
                                         std::vector<ReceiptCellId> cells, std::uint32_t n_kv,
                                         bool capture = true) {
    const std::size_t n = seqs.size();
    return ReceiptReplayDecodeStep{
        .tokens = std::vector<Token>(n, Token{1}),
        .sequences = std::move(seqs),
        .positions = std::move(pos),
        .outputs = std::vector<std::uint8_t>(n, 1),
        .cells = std::move(cells),
        .n_kv = n_kv,
        .has_input = false,
        .capture = capture,
    };
}

template <typename T, typename E> void expect_error(const std::expected<T, E>& res, E expected) {
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error(), expected);
}

TEST(ReceiptsReplay, StrongTypesValidateBoundsAndMropeSections) {
    expect_error(ReceiptPosition::make(-1), ReceiptReplayError::NegativePosition);
    expect_error(ReceiptPosition::make(std::numeric_limits<std::int32_t>::min()),
                 ReceiptReplayError::NegativePosition);
    const ReceiptPosition p = make_pos(42);
    EXPECT_EQ(p.value(), 42);
    EXPECT_EQ(p.section(0), 42);
    EXPECT_EQ(p.section(1), 42);
    EXPECT_EQ(p.section(2), 42);
    EXPECT_EQ(p.section(3), 0);
    EXPECT_EQ(p.section(99), 0);

    expect_error(ReceiptLayerId::make(-1), ReceiptReplayError::NegativeLayerId);
    EXPECT_EQ(make_layer(7).value(), 7);

    expect_error(ReceiptCellId::make(-1), ReceiptReplayError::CellOutOfRange);
    expect_error(ReceiptCellId::make(std::int64_t{std::numeric_limits<std::uint32_t>::max()} + 1),
                 ReceiptReplayError::CellOutOfRange);
    EXPECT_EQ(ReceiptCellId::from_u32(12).value(), 12U);

    expect_error(ReceiptStepIndex::make(-1), ReceiptReplayError::StepIndexOutOfRange);
    EXPECT_EQ(ReceiptStepIndex::from_usize(5).value(), 5U);
}

TEST(ReceiptsReplay, ExpandBatchPositionsProducesSectionMajorMropeLayout) {
    const std::array<ReceiptPosition, 2> pos{make_pos(10), make_pos(20)};

    const auto one = skippy::expand_receipt_batch_positions(pos, 0);
    ASSERT_TRUE(one.has_value());
    EXPECT_THAT(*one, ElementsAre(make_pos(10), make_pos(20)));

    const auto mrope = skippy::expand_receipt_batch_positions(pos, 4);
    ASSERT_TRUE(mrope.has_value());
    EXPECT_THAT(*mrope,
                ElementsAre(make_pos(10), make_pos(20), make_pos(10), make_pos(20), make_pos(10),
                            make_pos(20), ReceiptPosition::zero(), ReceiptPosition::zero()));

    const auto empty = skippy::expand_receipt_batch_positions({}, 4);
    ASSERT_TRUE(empty.has_value());
    EXPECT_THAT(*empty, IsEmpty());
}

TEST(ReceiptsReplay, ValidateLayersRequiresNonEmptyStrictlyAscendingUnique) {
    expect_error(skippy::validate_replay_layers({}), ReceiptReplayError::EmptyLayers);

    const std::array<ReceiptLayerId, 1> single{make_layer(3)};
    EXPECT_TRUE(skippy::validate_replay_layers(single).has_value());

    const std::array<ReceiptLayerId, 3> sorted{make_layer(0), make_layer(2), make_layer(5)};
    EXPECT_TRUE(skippy::validate_replay_layers(sorted).has_value());

    const std::array<ReceiptLayerId, 3> dup{make_layer(0), make_layer(2), make_layer(2)};
    expect_error(skippy::validate_replay_layers(dup),
                 ReceiptReplayError::UnsortedOrDuplicateLayers);

    const std::array<ReceiptLayerId, 2> unsorted{make_layer(5), make_layer(2)};
    expect_error(skippy::validate_replay_layers(unsorted),
                 ReceiptReplayError::UnsortedOrDuplicateLayers);
}

TEST(ReceiptsReplay, RequiredCellsAndContextPaddingMatchUpstreamSemantics) {
    const std::vector<ReceiptReplayStep> steps{
        ReceiptReplaySeqRmStep{0, -1},
        make_decode_step({SequenceId{0}}, {make_pos(0)}, {ReceiptCellId::from_u32(4)}, 12),
        make_decode_step({SequenceId{0}}, {make_pos(1)}, {ReceiptCellId::from_u32(5)}, 300),
        ReceiptReplaySeqRmStep{10, 20},
    };
    EXPECT_EQ(skippy::required_replay_cells(steps), 300U);
    EXPECT_EQ(skippy::required_replay_cells({}), 0U);

    const auto unified = skippy::pad_replay_context_cells(
        300U, ReceiptReplayContextConfig{
                  .n_batch = 64, .n_ubatch = 32, .n_seq_max = 8, .kv_unified = true});
    ASSERT_TRUE(unified.has_value());
    EXPECT_EQ(*unified, 512U);

    const auto per_seq = skippy::pad_replay_context_cells(
        1U, ReceiptReplayContextConfig{
                .n_batch = 32, .n_ubatch = 16, .n_seq_max = 4, .kv_unified = false});
    ASSERT_TRUE(per_seq.has_value());
    EXPECT_EQ(*per_seq, 256U * 4U);

    const auto overflow = skippy::pad_replay_context_cells(
        0x8000'0000U, ReceiptReplayContextConfig{
                          .n_batch = 1, .n_ubatch = 1, .n_seq_max = 2, .kv_unified = false});
    ASSERT_FALSE(overflow.has_value());
    EXPECT_EQ(overflow.error(), ReceiptReplayError::ContextSizeOverflow);
}

TEST(ReceiptsReplay, ValidateReplayStepsAndAnchors) {
    const ReceiptReplayBatchConfig cfg{.n_seq_max = 4, .n_batch = 2, .n_cells = 16};
    const std::vector<ReceiptReplayStep> valid_steps{
        make_decode_step({SequenceId{0}, SequenceId{1}}, {make_pos(0), make_pos(0)},
                         {ReceiptCellId::from_u32(0), ReceiptCellId::from_u32(1)}, 2),
        ReceiptReplaySeqRmStep{0, 1},
    };
    EXPECT_TRUE(skippy::validate_replay_steps(SequenceId{0}, valid_steps, cfg).has_value());
    expect_error(skippy::validate_replay_steps(SequenceId{-1}, valid_steps, cfg),
                 ReceiptReplayError::SequenceOutOfRange);
    expect_error(skippy::validate_replay_steps(SequenceId{4}, valid_steps, cfg),
                 ReceiptReplayError::SequenceOutOfRange);

    auto malformed = make_decode_step({SequenceId{0}}, {make_pos(0)}, {ReceiptCellId::zero()}, 1);
    malformed.cells.clear();
    expect_error(
        skippy::validate_replay_steps(SequenceId{0}, std::array{ReceiptReplayStep{malformed}}, cfg),
        ReceiptReplayError::MalformedStep);

    const auto too_many = make_decode_step(
        {SequenceId{0}, SequenceId{0}, SequenceId{0}}, {make_pos(0), make_pos(1), make_pos(2)},
        {ReceiptCellId::from_u32(0), ReceiptCellId::from_u32(1), ReceiptCellId::from_u32(2)}, 3);
    expect_error(
        skippy::validate_replay_steps(SequenceId{0}, std::array{ReceiptReplayStep{too_many}}, cfg),
        ReceiptReplayError::BatchTooLarge);

    const auto bad_seq =
        make_decode_step({SequenceId{4}}, {make_pos(0)}, {ReceiptCellId::zero()}, 1);
    expect_error(
        skippy::validate_replay_steps(SequenceId{0}, std::array{ReceiptReplayStep{bad_seq}}, cfg),
        ReceiptReplayError::SequenceOutOfRange);

    const auto too_many_kv =
        make_decode_step({SequenceId{0}}, {make_pos(0)}, {ReceiptCellId::zero()}, 17);
    expect_error(skippy::validate_replay_steps(SequenceId{0},
                                               std::array{ReceiptReplayStep{too_many_kv}}, cfg),
                 ReceiptReplayError::KvCellsExceedContext);

    const auto cell_oob =
        make_decode_step({SequenceId{0}}, {make_pos(0)}, {ReceiptCellId::from_u32(16)}, 16);
    expect_error(
        skippy::validate_replay_steps(SequenceId{0}, std::array{ReceiptReplayStep{cell_oob}}, cfg),
        ReceiptReplayError::CellOutOfRange);

    const std::array<ReceiptLayerId, 2> layers{make_layer(1), make_layer(4)};
    const std::array<float, 2> anchor_vals{1.0F, 2.0F};
    const ReceiptReplayAnchor good_anchor{
        .step = ReceiptStepIndex::zero(),
        .seq = SequenceId{0},
        .pos = make_pos(0),
        .layer = make_layer(4),
        .kind = ReceiptTensorKind::MixingOutput,
        .index = 0,
        .values = anchor_vals,
    };
    EXPECT_TRUE(
        skippy::validate_replay_anchors(layers, valid_steps, std::array{good_anchor}).has_value());

    // Wrong kind, empty values, SeqRm step, or non-replayed layer must be rejected.
    ReceiptReplayAnchor bad_kind = good_anchor;
    bad_kind.kind = ReceiptTensorKind::MatmulOutput;
    ReceiptReplayAnchor empty_vals = good_anchor;
    empty_vals.values = {};
    ReceiptReplayAnchor on_seq_rm = good_anchor;
    on_seq_rm.step = ReceiptStepIndex::from_usize(1);
    ReceiptReplayAnchor missing_layer = good_anchor;
    missing_layer.layer = make_layer(2);
    for (const auto& bad : {bad_kind, empty_vals, on_seq_rm, missing_layer}) {
        expect_error(skippy::validate_replay_anchors(layers, valid_steps, std::array{bad}),
                     ReceiptReplayError::InvalidAnchor);
    }
}

TEST(ReceiptsReplay, SelectionIdsAndGlueValidationCoverAllGuards) {
    const std::array<std::int32_t, 3> ok_ids{0, 2, 7};
    EXPECT_EQ(skippy::validate_selection_ids_in_bounds(ok_ids, 8), std::nullopt);
    const std::array<std::int32_t, 4> bad_ids{0, 8, -1, 2};
    EXPECT_EQ(skippy::validate_selection_ids_in_bounds(bad_ids, 8), 8);
    EXPECT_EQ(skippy::validate_selection_ids_in_bounds(bad_ids, 10), -1);

    const ReceiptGlueColumnBounds bounds{.max_cols = 4, .max_pos = 100};
    const std::array<std::int32_t, 3> consecutive{10, 11, 12};
    const std::array<std::int32_t, 3> gapped{10, 12, 13};
    const std::array<std::int32_t, 2> neg{10, -1};
    const std::array<std::int32_t, 2> oob{10, 100};
    EXPECT_TRUE(
        skippy::validate_glue_positions(gapped, ReceiptGlueEvalKind::Columns, bounds).has_value());
    EXPECT_TRUE(skippy::validate_glue_positions(consecutive, ReceiptGlueEvalKind::Region, bounds)
                    .has_value());
    expect_error(skippy::validate_glue_positions(gapped, ReceiptGlueEvalKind::Region, bounds),
                 ReceiptReplayError::NonConsecutiveRegionPositions);
    expect_error(skippy::validate_glue_positions(neg, ReceiptGlueEvalKind::Columns, bounds),
                 ReceiptReplayError::PositionOutOfRange);
    expect_error(skippy::validate_glue_positions(oob, ReceiptGlueEvalKind::Columns, bounds),
                 ReceiptReplayError::PositionOutOfRange);
    expect_error(skippy::validate_glue_positions({}, ReceiptGlueEvalKind::Columns, bounds),
                 ReceiptReplayError::ColumnCountOutOfRange);

    const std::array<ReceiptGlueValueSpec, 3> glue_vals{{
        {ReceiptTensorKind::MatmulOutput, 0, 8, ReceiptGlueScalarType::F32},
        {ReceiptTensorKind::MixingOutput, 0, 8, ReceiptGlueScalarType::F32},
        {ReceiptTensorKind::Selection, 0, 4, ReceiptGlueScalarType::I32},
    }};
    EXPECT_TRUE(skippy::validate_glue_values(glue_vals, ReceiptGlueEvalKind::Columns).has_value());

    const std::array<ReceiptGlueValueSpec, 2> region_vals{{
        {ReceiptTensorKind::MixingInput, 0, 8, ReceiptGlueScalarType::F32},
        {ReceiptTensorKind::MixingState, 0, 16, ReceiptGlueScalarType::F32},
    }};
    expect_error(skippy::validate_glue_values(region_vals, ReceiptGlueEvalKind::Columns),
                 ReceiptReplayError::InvalidGlueValue);
    EXPECT_TRUE(skippy::validate_glue_values(region_vals, ReceiptGlueEvalKind::Region).has_value());

    const std::array<ReceiptGlueValueSpec, 1> bad_sel{{
        {ReceiptTensorKind::Selection, 0, 4, ReceiptGlueScalarType::F32},
    }};
    expect_error(skippy::validate_glue_values(bad_sel, ReceiptGlueEvalKind::Columns),
                 ReceiptReplayError::InvalidGlueValue);
}

TEST(ReceiptsReplay, TurnStateTrackerMatchesStateEventTransitionsAndBorrows) {
    ReceiptTurnStateTracker tracker;
    EXPECT_THAT(tracker.reported_sequences(), IsEmpty());

    const std::array batch1{SequenceId{2}, SequenceId{0}, SequenceId{2}};
    const auto start1 = tracker.begin_batch(batch1);
    EXPECT_THAT(start1, ElementsAre(SequenceId{2}, SequenceId{0}));
    EXPECT_THAT(tracker.reported_sequences(), ElementsAre(SequenceId{0}, SequenceId{2}));

    // Partial SeqRm (p0 > 0 or p1 >= 0) keeps the sequence reported; whole SeqRm clears it.
    tracker.apply_memory_event(ReceiptMemoryEvent{
        .op = ReceiptMemoryOp::SeqRm,
        .seq = SequenceId{0},
        .seq_dst = std::nullopt,
        .p0 = 1,
        .p1 = -1,
    });
    EXPECT_THAT(tracker.reported_sequences(), ElementsAre(SequenceId{0}, SequenceId{2}));

    tracker.apply_memory_event(ReceiptMemoryEvent{
        .op = ReceiptMemoryOp::SeqRm,
        .seq = SequenceId{0},
        .seq_dst = std::nullopt,
        .p0 = 0,
        .p1 = -1,
    });
    EXPECT_THAT(tracker.reported_sequences(), ElementsAre(SequenceId{2}));

    const std::array batch2{SequenceId{0}, SequenceId{1}, SequenceId{2}};
    EXPECT_THAT(tracker.begin_batch(batch2), ElementsAre(SequenceId{0}, SequenceId{1}));
    EXPECT_THAT(tracker.reported_sequences(),
                ElementsAre(SequenceId{0}, SequenceId{1}, SequenceId{2}));

    // SeqCp resets destination sequence, StateRead resets target (or all when nullopt).
    tracker.apply_memory_event(ReceiptMemoryEvent{
        .op = ReceiptMemoryOp::SeqCp,
        .seq = SequenceId{0},
        .seq_dst = SequenceId{1},
        .p0 = 0,
        .p1 = -1,
    });
    EXPECT_THAT(tracker.reported_sequences(), ElementsAre(SequenceId{0}, SequenceId{2}));

    tracker.apply_memory_event(ReceiptMemoryEvent{
        .op = ReceiptMemoryOp::SeqKeep,
        .seq = SequenceId{2},
        .seq_dst = std::nullopt,
        .p0 = 0,
        .p1 = -1,
    });
    EXPECT_THAT(tracker.reported_sequences(), ElementsAre(SequenceId{2}));

    tracker.arm_sequence(SequenceId{2});
    EXPECT_THAT(tracker.reported_sequences(), IsEmpty());

    const std::array batch3{SequenceId{3}, SequenceId{4}};
    EXPECT_THAT(tracker.begin_batch(batch3), ElementsAre(SequenceId{3}, SequenceId{4}));
    tracker.apply_memory_event(ReceiptMemoryEvent{
        .op = ReceiptMemoryOp::StateRead,
        .seq = std::nullopt,
        .seq_dst = std::nullopt,
        .p0 = 0,
        .p1 = -1,
    });
    EXPECT_THAT(tracker.reported_sequences(), IsEmpty());

    // ASan borrow & move stress: grow across reallocations and move between owners.
    for (std::int32_t s = 0; s < 128; ++s) {
        const std::array single{SequenceId{s}};
        (void)tracker.begin_batch(single);
        EXPECT_FALSE(tracker.reported_sequences().empty());
    }
    ReceiptTurnStateTracker moved_ctor{std::move(tracker)};
    EXPECT_THAT(tracker.reported_sequences(), IsEmpty());
    EXPECT_EQ(moved_ctor.reported_sequences().size(), 128U);

    ReceiptTurnStateTracker moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_THAT(moved_ctor.reported_sequences(), IsEmpty());
    EXPECT_EQ(moved_assign.reported_sequences().size(), 128U);
    EXPECT_EQ(moved_assign.reported_sequences().front(), SequenceId{0});
    EXPECT_EQ(moved_assign.reported_sequences().back(), SequenceId{127});

    moved_assign.reset();
    EXPECT_THAT(moved_assign.reported_sequences(), IsEmpty());
}

RC_GTEST_PROP(ReceiptsReplayProp, MropePositionExpansionMatchesSectionFormula, ()) {
    const auto n = *rc::gen::inRange<std::size_t>(0, 32);
    const auto n_sections = *rc::gen::inRange<std::uint32_t>(1, 6);
    std::vector<ReceiptPosition> positions;
    positions.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        positions.push_back(make_pos(*rc::gen::inRange<std::int32_t>(0, 100000)));
    }
    const auto expanded = skippy::expand_receipt_batch_positions(positions, n_sections);
    RC_ASSERT(expanded.has_value());
    RC_ASSERT(expanded->size() == n * n_sections);
    for (std::uint32_t s = 0; s < n_sections; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
            RC_ASSERT((*expanded)[s * n + i].value() == positions[i].section(s));
        }
    }
}

} // namespace
