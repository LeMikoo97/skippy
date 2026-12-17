//! Stress cases for borrows that outlive growth: every test here exists
//! because a span into a container that later reallocates is a dangling
//! pointer, and release builds hide it. The ASAN suite runs these with
//! heap-use-after-free detection; the mocked suite runs them for logic.

#include "export_buffer.h"
#include "plan_store.h"
#include "stage_load.h"
#include "stage_plan.h"

#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using skippy::LayerRange;
using skippy::OwnedProfile;
using skippy::PackageId;
using skippy::PlanId;
using skippy::PlanProfile;
using skippy::ProfileId;
using skippy::StagePlan;
using skippy::TensorSlice;
using skippy::ValueIdentity;

OwnedProfile profile_with(LayerRange range, std::size_t imports, std::size_t exports,
                          std::string id) {
    std::vector<skippy::OwnedValue> import_values;
    import_values.reserve(imports);
    for (std::size_t index = 0; index < imports; ++index) {
        import_values.push_back(skippy::OwnedValue{
            .identity = ValueIdentity{id + ".in." + std::to_string(index)}, .binding = {}});
    }
    std::vector<skippy::OwnedValue> export_values;
    export_values.reserve(exports);
    for (std::size_t index = 0; index < exports; ++index) {
        export_values.push_back(skippy::OwnedValue{
            .identity = ValueIdentity{id + ".out." + std::to_string(index)}, .binding = {}});
    }
    return OwnedProfile{
        .id = ProfileId{std::move(id)},
        .graph_identity = {"graph"},
        .profile_identity = {"profile"},
        .slice_identity = {"slice"},
        .source_snapshot = {"source"},
        .graph_configuration = {"config"},
        .backend = {"metal"},
        .slice_range = range,
        .activation_imports = std::move(import_values),
        .activation_exports = std::move(export_values),
        .request_inputs = {},
        .state_effects = {},
    };
}

StagePlan assembled(std::size_t profile_count, std::size_t values_per_profile) {
    StagePlan plan;
    plan.package = PackageId{"package"};
    plan.id = PlanId{"plan"};
    plan.layer_count = 12;
    plan.range = LayerRange{0, 12};
    plan.execution_contract = "{}";
    for (std::size_t index = 0; index < profile_count; ++index) {
        plan.append(profile_with(LayerRange{0, 12}, values_per_profile, values_per_profile,
                                 "p" + std::to_string(index)));
    }
    return plan;
}

/// One stage `stage_load_config` accepts: `assembled`'s profiles behind a
/// resident tensor sliced into the plan's own arena.
StagePlan loadable() {
    StagePlan plan = assembled(1, 2);
    const std::string resident = "weight";
    const auto offset = static_cast<std::uint32_t>(plan.identity_arena.size());
    plan.identity_arena.append(resident);
    plan.resident_identities.push_back(TensorSlice{
        .slice = {.offset = offset, .length = static_cast<std::uint32_t>(resident.size())}});
    return plan;
}

/// An index holding one plan, as `PlanStore::publish` installs it.
std::shared_ptr<const skippy::PlanIndex> index_of(std::shared_ptr<const StagePlan> plan) {
    auto index = std::make_shared<skippy::PlanIndex>();
    index->by_key.emplace("leased", std::vector<std::shared_ptr<const StagePlan>>{std::move(plan)});
    return index;
}

/// The exact reported shape: four profiles with three imports each, reading
/// the first profile's values only after every append has forced whatever
/// reallocation the growth causes.
TEST(BorrowStress, FourProfilesThreeImportsReadTheFirstLast) {
    StagePlan plan = assembled(4, 3);
    ASSERT_EQ(plan.profiles.size(), 4U);
    const PlanProfile& front = plan.profiles.front();
    const auto imports = plan.activation_imports_of(front);
    ASSERT_EQ(imports.size(), 3U);
    EXPECT_EQ(plan.view(imports.front().identity.slice), "p0.in.0");
    EXPECT_EQ(plan.view(imports.back().identity.slice), "p0.in.2");
    const auto back = plan.activation_imports_of(plan.profiles.back());
    ASSERT_EQ(back.size(), 3U);
    EXPECT_EQ(plan.view(back.front().identity.slice), "p3.in.0");
}

/// Growth that must exceed geometric capacity several times over.
TEST(BorrowStress, ManyProfilesForceRepeatedReallocation) {
    StagePlan plan = assembled(50, 20);
    ASSERT_EQ(plan.profiles.size(), 50U);
    std::size_t total = 0;
    for (const PlanProfile& profile : plan.profiles) {
        total += plan.activation_imports_of(profile).size();
        total += plan.activation_exports_of(profile).size();
    }
    EXPECT_EQ(total, 50U * 40U);
    EXPECT_EQ(plan.view(plan.activation_imports_of(plan.profiles.front()).front().identity.slice),
              "p0.in.0");
    EXPECT_EQ(plan.view(plan.activation_exports_of(plan.profiles[49]).back().identity.slice),
              "p49.out.19");
}

/// clone() replays append across every profile; an earlier profile read via
/// the clone after the replay is the second reported shape.
TEST(BorrowStress, CloneKeepsEarlyProfilesReadable) {
    StagePlan plan = assembled(8, 6);
    StagePlan copy = plan.clone();
    const auto early = copy.activation_imports_of(copy.profiles.front());
    ASSERT_EQ(early.size(), 6U);
    EXPECT_EQ(copy.view(early.front().identity.slice), "p0.in.0");
    EXPECT_EQ(copy.view(copy.activation_exports_of(copy.profiles.back()).back().identity.slice),
              "p7.out.5");
}

/// A chain of plans validated after all growth, reading handoffs end to end.
TEST(BorrowStress, ChainValidationAfterGrowth) {
    StagePlan first = assembled(4, 3);
    first.range = LayerRange{0, 6};
    StagePlan second = assembled(4, 3);
    second.range = LayerRange{6, 12};
    const std::array<StagePlan, 2> chain{std::move(first), std::move(second)};
    const auto failure = skippy::validate_chain(chain);
    // The profiles do not actually hand off frontiers here; the point is
    // that reading every value across a grown chain is memory-safe.
    (void)failure;
}

/// A defaulted move left the source with its old written count over an empty
/// buffer, so the moved-from `written()` built a non-empty span over nullptr.
TEST(BorrowStress, MovedFromExportBufferHoldsNoFrame) {
    skippy::ExportBuffer source;
    (void)source.reserve(64);
    source.set_written(16);

    skippy::ExportBuffer constructed{std::move(source)};
    EXPECT_TRUE(source.written().empty());
    ASSERT_EQ(constructed.written().size(), 16U);

    skippy::ExportBuffer assigned;
    (void)assigned.reserve(8);
    assigned.set_written(8);
    assigned = std::move(constructed);
    EXPECT_TRUE(constructed.written().empty());
    ASSERT_EQ(assigned.written().size(), 16U);
}

/// The configs are a borrow behind a pin; the lease is the only owner of its
/// index here. Publishers replace the store's index from other threads, and
/// the leased views still read the plans they were built from.
TEST(BorrowStress, LeaseOutlivesConcurrentRepublishes) {
    auto plan = std::make_shared<const StagePlan>(loadable());
    auto config = skippy::stage_load_config(*plan, plan->profiles.front().id);
    ASSERT_TRUE(config.has_value());
    skippy::PlanLease lease{index_of(std::move(plan)), {std::move(*config)}};

    skippy::PlanStore store;
    constexpr std::size_t publishers = 4;
    constexpr std::size_t rounds = 16;
    std::vector<std::thread> threads;
    for (std::size_t publisher = 0; publisher < publishers; ++publisher) {
        threads.emplace_back([&store, publisher] {
            for (std::size_t round = 0; round < rounds; ++round) {
                const auto key = std::to_string(publisher) + ":" + std::to_string(round);
                (void)store.publish(key, {std::make_shared<const StagePlan>(loadable())});
            }
        });
    }
    for (std::thread& thread : threads)
        thread.join();
    // Every racing publisher landed: a CAS loser retries onto the winner's index.
    EXPECT_EQ(store.snapshot()->by_key.size(), publishers * rounds);

    ASSERT_EQ(lease.configs().size(), 1U);
    EXPECT_EQ(lease.configs().front().resident_identities.front(), "weight");
    EXPECT_EQ(lease.configs().front().profile_id, "p0");
}

TEST(BorrowStress, NullPinnedLeaseRejectsNonEmptyConfigsAndMoveAssignIsOrderSafe) {
    auto plan = std::make_shared<const StagePlan>(loadable());
    auto config = skippy::stage_load_config(*plan, plan->profiles.front().id);
    ASSERT_TRUE(config.has_value());

    const skippy::PlanLease unpinned{nullptr, {std::move(*config)}};
    EXPECT_TRUE(unpinned.configs().empty());

    auto first_plan = std::make_shared<const StagePlan>(loadable());
    auto first_config = skippy::stage_load_config(*first_plan, first_plan->profiles.front().id);
    ASSERT_TRUE(first_config.has_value());
    skippy::PlanLease target{index_of(std::move(first_plan)), {std::move(*first_config)}};

    auto second_plan = std::make_shared<const StagePlan>(loadable());
    auto second_config = skippy::stage_load_config(*second_plan, second_plan->profiles.front().id);
    ASSERT_TRUE(second_config.has_value());
    skippy::PlanLease source{index_of(std::move(second_plan)), {std::move(*second_config)}};

    target = std::move(source);
    EXPECT_TRUE(source.configs().empty());
    ASSERT_EQ(target.configs().size(), 1U);
    EXPECT_EQ(target.configs().front().resident_identities.front(), "weight");
}

} // namespace
