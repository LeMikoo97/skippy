#include "model_load_config.h"

#include "platform/cpu_topology.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>

namespace skippy {
namespace {

struct FrontierPairView {
    std::span<const std::string_view> identities;
    std::span<const std::string_view> bindings;
    bool required = false;
};

[[nodiscard]] std::expected<void, LoadConfigError> validate_frontier_pair(FrontierPairView pair) {
    if (pair.identities.size() != pair.bindings.size()) {
        return std::unexpected(LoadConfigError::MissingFrontierPair);
    }
    if (pair.required && pair.identities.empty()) {
        return std::unexpected(LoadConfigError::MissingFrontierPair);
    }
    if (pair.identities.empty()) {
        return {};
    }

    std::unordered_set<std::string_view> seen_identities;
    std::unordered_set<std::string_view> seen_bindings;
    seen_identities.reserve(pair.identities.size());
    seen_bindings.reserve(pair.bindings.size());

    std::expected<void, LoadConfigError> status{};
    const auto indices = std::views::iota(std::size_t{0}, pair.identities.size());
    (void)std::ranges::find_if(indices, [&](std::size_t index) {
        const std::string_view identity = pair.identities[index];
        const std::string_view binding = pair.bindings[index];
        if (identity.empty() || binding.empty()) {
            status = std::unexpected(LoadConfigError::EmptyFrontierEntry);
            return true;
        }
        if (!seen_identities.insert(identity).second) {
            status = std::unexpected(LoadConfigError::DuplicateFrontierIdentity);
            return true;
        }
        if (!seen_bindings.insert(binding).second) {
            status = std::unexpected(LoadConfigError::DuplicateFrontierBinding);
            return true;
        }
        return false;
    });
    return status;
}

} // namespace

std::string build_host_expert_regex(HostExpertRange range) {
    std::string pattern;
    const auto span_size = static_cast<std::size_t>(range.span()); // bounded by: range.span() >= 1
    pattern.reserve(std::size_t{64} + (span_size * std::size_t{5}));
    pattern += R"(^blk\.(?:)";
    bool first = true;
    std::ranges::for_each(std::views::iota(range.start(), range.end()), [&](std::int32_t block) {
        if (!first) pattern.push_back('|');
        first = false;
        pattern += std::to_string(block);
    });
    pattern += R"()\.ffn_(up|down|gate|gate_up)_(ch|)exps)";
    return pattern;
}

std::expected<std::uint32_t, LoadConfigError>
compute_total_context_tokens(ContextTokensPerLane per_lane, LaneCount lanes) noexcept {
    const std::optional<std::uint32_t> total =
        checked_mul<std::uint32_t>(per_lane.get(), lanes.get());
    if (!total.has_value()) {
        return std::unexpected(LoadConfigError::ContextCapacityOverflow);
    }
    return *total;
}

std::expected<void, LoadConfigError>
validate_stage_load_inputs(const StageFrontierValidationInputs& inputs) {
    if (inputs.resident_tensor_names.empty()) {
        return std::unexpected(LoadConfigError::MissingResidentTensors);
    }
    if (inputs.execution_contract.empty()) {
        return std::unexpected(LoadConfigError::MissingExecutionContract);
    }

    std::unordered_set<std::string_view> seen_residents;
    seen_residents.reserve(inputs.resident_tensor_names.size());
    std::expected<void, LoadConfigError> resident_status{};
    (void)std::ranges::find_if(inputs.resident_tensor_names, [&](std::string_view name) {
        if (name.empty()) {
            resident_status = std::unexpected(LoadConfigError::EmptyResidentName);
            return true;
        }
        if (!seen_residents.insert(name).second) {
            resident_status = std::unexpected(LoadConfigError::DuplicateResidentName);
            return true;
        }
        return false;
    });

    return resident_status
        .and_then([&] {
            return validate_frontier_pair(FrontierPairView{
                .identities = inputs.import_identities,
                .bindings = inputs.import_bindings,
                .required = inputs.layer_start != 0,
            });
        })
        .and_then([&] {
            return validate_frontier_pair(FrontierPairView{
                .identities = inputs.export_identities,
                .bindings = inputs.export_bindings,
                .required = !inputs.is_terminal_stage,
            });
        });
}

std::int32_t physical_core_count() noexcept { return platform::physical_core_count(); }

} // namespace skippy
