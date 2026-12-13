/**
 * @file gguf_planner_probe.cpp
 * @brief Answers two questions about the native stage planner with one run:
 *        does it accept a plain GGUF as a single-shard package, and what does
 *        planning cost?
 *
 * Usage: skippy_api_planner_probe <model.gguf> [layer_count] [start] [end]
 *
 * The tensor inventory is read straight from the GGUF header; nothing here
 * uses llama to parse it, so a shape bug shows up as a planner rejection
 * rather than a misleading success.
 */

#include "llama/backend.h"
#include "llama/stage_planner.h"
#include "llama/staged.h"
#include "stage_load.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <fstream>
#include <functional>
#include <iostream>
#include <ranges>
#include <string>
#include <vector>

#include "llama/model_inventory.h"
#include "probe_arguments.h"
#include "skippy/narrow.h"

namespace {

using namespace skippy::probe;

template <typename F> double milliseconds(F&& work) {
    const auto start = std::chrono::steady_clock::now();
    work();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

double microseconds(std::size_t iterations, const std::function<void()>& work) {
    const auto start = std::chrono::steady_clock::now();
    std::ranges::for_each(std::views::iota(std::size_t{0}, iterations),
                          [&](const std::size_t) { work(); });
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(stop - start).count() /
           static_cast<double>(iterations);
}

} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity,bugprone-exception-escape): a probe main reads as a script; an unexpected throw terminating with the message is the diagnostic
int main(
    int argc,
    char**
        argv) { // NOLINT(readability-function-cognitive-complexity,bugprone-exception-escape): a probe main reads as a script; an unexpected throw terminating with the message is the diagnostic
    if (argc < 2) {
        std::cerr << "usage: skippy_api_planner_probe <model.gguf> [layer_count] [start] [end]\n";
        return 2;
    }
    const std::string path = argv[1];

    const auto inventory = read_inventory(path);
    if (!inventory) {
        std::cerr << "gguf: " << inventory.error() << "\n";
        return 2;
    }
    const auto parsed_layers =
        argc > 2 ? parse_probe_integer(argv[2], "layer_count", 1)
                 : std::expected<std::int32_t, std::string>{layer_count_from(*inventory)};
    if (!parsed_layers || *parsed_layers < 1) {
        std::cerr << (parsed_layers ? "the model has no layers" : parsed_layers.error()) << "\n";
        return 2;
    }
    const std::int32_t layers = *parsed_layers;
    const auto parsed_start = argc > 3 ? parse_probe_integer(argv[3], "layer_start", 0)
                                       : std::expected<std::int32_t, std::string>{0};
    const auto parsed_end = argc > 4 ? parse_probe_integer(argv[4], "layer_end", 1)
                                     : std::expected<std::int32_t, std::string>{layers};
    if (!parsed_start || !parsed_end) {
        std::cerr << (!parsed_start ? parsed_start.error() : parsed_end.error()) << "\n";
        return 2;
    }
    const auto start = *parsed_start;
    const auto end = *parsed_end;
    if (start >= end || end > layers) {
        std::cerr << "stage range must satisfy 0 <= start < end <= layer_count\n";
        return 2;
    }
    std::cout << "gguf: " << inventory->size() << " tensors, " << layers << " layers\n";

    std::vector<skippy::PackageTensor> tensors;
    tensors.reserve(inventory->size());
    for (const TensorInfo& info : *inventory) {
        skippy::PackageTensor tensor;
        tensor.id = skippy::TensorId{info.name};
        tensor.native_name = info.name;
        const auto ggml_type = skippy::narrow<std::int32_t>(info.type);
        if (!ggml_type) {
            std::cerr << "gguf: tensor ggml_type overflows int32_t: " << info.name << "\n";
            return 2;
        }
        tensor.ggml_type = *ggml_type;
        tensor.dimension_count = info.dimension_count;
        tensor.dimensions = info.dimensions;
        tensor.data_offset = info.offset;
        tensor.stored_length = info.stored_length;
        tensors.push_back(std::move(tensor));
    }

    skippy::StagePlannerInputs inputs;
    const auto package_digest = sha256_of(path);
    inputs.package =
        skippy::PackageId{package_digest ? *package_digest : std::string{"sha256:unavailable"}};
    inputs.shard_paths = {path};
    inputs.tensors = std::move(tensors);
    // "decode" touches KV state, "embed" does not; asking for both shows the
    // per-family state annotations that patch 0004 added.
    inputs.profiles = {
        skippy::ProfileSpec{
            .id = skippy::ProfileId{"decode"},
            .tokens = 512,
            .sequences = 1,
            .outputs = 1,
        },
        skippy::ProfileSpec{
            .id = skippy::ProfileId{"embed"},
            .tokens = 512,
            .sequences = 1,
            .outputs = 512,
        },
    };
    inputs.graph_configuration = skippy::GraphConfigurationId{"probe"};
    inputs.backend = skippy::BackendId{"metal"};

    skippy::llama::StagePlanner planner;
    double create_ms = 0.0;
    create_ms = milliseconds([&] {
        auto created = skippy::llama::StagePlanner::create(inputs);
        if (!created) {
            std::cerr << "planner rejected: " << created.error().message << "\n";
            return;
        }
        planner = std::move(*created);
    });
    if (!planner.valid()) {
        std::cerr << "create: " << create_ms << " ms (failed)\n";
        return 1;
    }
    std::cout << "create: " << create_ms << " ms\n";

    double realize_ms = 0.0;
    auto plan = std::expected<skippy::llama::StagePlanHandle, skippy::PlanFailure>{};
    realize_ms = milliseconds(
        [&] { plan = planner.realize(skippy::LayerRange{.start = start, .end = end}); });
    if (!plan) {
        std::cerr << "realize rejected: " << plan.error().message << "\n";
        std::cerr << "realize: " << realize_ms << " ms (failed)\n";
        return 1;
    }
    std::cout << "realize: " << realize_ms << " ms\n";

    auto range = plan->range();
    if (!range) {
        std::cerr << "describe rejected: " << range.error().message << "\n";
        return 1;
    }
    std::cout << "range: [" << range->start << ", " << range->end << ")\n";

    const double materialize_ms = milliseconds([&] {
        if (const auto value = plan->materialize(); !value) {
            std::cerr << "materialize rejected: " << value.error().message << "\n";
        }
    });
    auto materialized = plan->materialize();
    if (!materialized) {
        std::cerr << "materialize rejected: " << materialized.error().message << "\n";
        return 1;
    }
    std::cout << "materialized: " << materialized->profiles.size() << " profiles, "
              << materialized->resident_identities.size() << " resident tensors, "
              << materialized->execution_contract.size() << " contract bytes\n";

    for (const skippy::PlanProfile& profile : materialized->profiles) {
        const auto semantics = skippy::summarize(*materialized, profile.id);
        if (!semantics) continue;
        std::cout << "profile " << profile.id.value << ": "
                  << materialized->state_effects_of(profile).size() << " state effects, "
                  << semantics->written << " written, layers [" << semantics->first_layer << ", "
                  << semantics->last_layer
                  << "], recurrent=" << (semantics->recurrent ? "yes" : "no")
                  << ", frontier=" << semantics->frontier_values << "\n";
    }

    // Gate for patch 0003: can the native loader open this stage using only
    // what the plan says (closure, contract, boundary identities)?
    if (argc > 4) {
        const auto load =
            skippy::stage_load_config(*materialized, materialized->profiles.front().id);
        if (!load) {
            std::cout << "staged open: config rejected (" << static_cast<int>(load.error())
                      << ")\n";
        } else {
            // The plan borrows its strings from an arena; own() copies them into
            // a StageSpec for StagedModel::open (which configures llama-stage.h).
            const auto spec = skippy::llama::own(*load, skippy::VerifyRollback::native_default());
            const auto start_ms = std::chrono::steady_clock::now();
            const auto staged = skippy::llama::StagedModel::open(path, spec);
            const double open_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - start_ms)
                                       .count();
            if (!staged) {
                std::cout << "staged open: rejected after " << open_ms
                          << " ms: " << staged.error().message << "\n";
            } else {
                std::cout << "staged open: ok in " << open_ms << " ms, layers ["
                          << staged->layers().start << ", " << staged->layers().end << ")\n";
            }
        }
    }

    // Repeat planning through the one-call entry point: the first call pays
    // inventory, identity and realize; the second is a cache hit.
    {
        const auto start = std::chrono::steady_clock::now();
        skippy::llama::LlamaBackend probe_backend;
        auto first_lease = probe_backend.plan_model_stages(
            path, std::array<skippy::LayerRange, 1>{
                      skippy::LayerRange{.start = 0, .end = static_cast<std::int32_t>(layers)},
                  });
        const double first_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        const auto cached_start = std::chrono::steady_clock::now();
        auto second_lease = probe_backend.plan_model_stages(
            path, std::array<skippy::LayerRange, 1>{
                      skippy::LayerRange{.start = 0, .end = static_cast<std::int32_t>(layers)},
                  });
        const double cached_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - cached_start)
                                     .count();
        if (first_lease.has_value() && second_lease.has_value()) {
            std::cout << "plan_model_stages: first " << first_ms << " ms, cached " << cached_ms
                      << " ms\n";
        }
    }

    const double describe_us = microseconds(1000, [&] {
        const auto value = plan->range();
        if (!value) std::abort();
    });
    std::cout << "materialize: " << materialize_ms << " ms\n";
    std::cout << "describe: " << describe_us << " us/call\n";

    return 0;
}
