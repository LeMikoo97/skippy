#include "llama/stage_planner.h"
#include "llama/backend.h"

#include "llama/model_inventory.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

constexpr std::size_t kErrBufSize = 1024;

PlanError code_for(enum llama_stage_plan_status status) noexcept {
    switch (status) {
    case LLAMA_STAGE_PLAN_OK:
    case LLAMA_STAGE_PLAN_RUNTIME_ERROR: return PlanError::BackendFailed;
    case LLAMA_STAGE_PLAN_INVALID_ARGUMENT:
    case LLAMA_STAGE_PLAN_UNSUPPORTED: return PlanError::Rejected;
    }
    return PlanError::BackendFailed;
}

/// Turns a native status and stack error buffer into our value type.
std::expected<void, PlanFailure> check(enum llama_stage_plan_status status,
                                       std::span<const char> err_buf) {
    if (status == LLAMA_STAGE_PLAN_OK) return {};
    const auto nul = std::ranges::find(err_buf, '\0');
    const std::size_t len = std::span<const char>{err_buf.begin(), nul}.size();
    return std::unexpected(PlanFailure{
        .code = code_for(status),
        .message = std::string{err_buf.data(), len},
    });
}

/// A borrowed view of a plan string. The native plan storage is immutable for
/// the plan's lifetime, so the view is valid until the plan is freed — callers
/// copy into owned storage exactly once, which is what the getter loop on the
/// other side of the benchmark does too.
std::expected<std::string_view, PlanFailure> read_view(const llama_stage_plan& plan,
                                                       llama_stage_plan_string_ref_v1 reference) {
    std::array<char, kErrBufSize> err_buf{};
    // NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI out-pointer for string view inside immutable plan
    const char* data = nullptr;
    std::size_t length = 0;
    const auto status = llama_stage_plan_string_v1(&plan, reference, &data, &length, err_buf.data(),
                                                   err_buf.size());
    if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());
    return std::string_view{data, length};
}

std::expected<std::string, PlanFailure> read_string(const llama_stage_plan& plan,
                                                    llama_stage_plan_string_ref_v1 reference) {
    auto view = read_view(plan, reference);
    if (!view.has_value()) return std::unexpected(view.error());
    return std::string{view->data(), view->size()};
}

// Finite domains from the native planner: every value this facade does not
// recognise is rejected, not defaulted. A default is not cosmetic here —
// summarize() derives `recurrent` and write counts from these fields, so an
// unknown kind pretending to be KvKey would silently change plan semantics.
// parse_pooling rejecting out-of-range values is the same pattern.
std::optional<StateKind> state_kind_of(std::int32_t value) noexcept {
    switch (value) {
    case LLAMA_STAGE_PLAN_STATE_KV_KEY: return StateKind::KvKey;
    case LLAMA_STAGE_PLAN_STATE_KV_VALUE: return StateKind::KvValue;
    case LLAMA_STAGE_PLAN_STATE_RECURRENT_CONV: return StateKind::RecurrentConvolution;
    case LLAMA_STAGE_PLAN_STATE_RECURRENT_SSM: return StateKind::RecurrentSsm;
    case LLAMA_STAGE_PLAN_STATE_DERIVED_PERSISTENT: return StateKind::DerivedPersistent;
    default: return std::nullopt;
    }
}

std::optional<StateAccess> access_of(std::int32_t value) noexcept {
    if (value == LLAMA_STAGE_PLAN_STATE_WRITE) return StateAccess::Write;
    if (value == LLAMA_STAGE_PLAN_STATE_READ) return StateAccess::Read;
    return std::nullopt;
}

std::optional<StateResidency> residency_of(std::int32_t value) noexcept {
    if (value == LLAMA_STAGE_PLAN_STATE_PER_STAGE) return StateResidency::PerStage;
    if (value == LLAMA_STAGE_PLAN_STATE_LAYER_LOCAL) return StateResidency::LayerLocal;
    return std::nullopt;
}

namespace {
/// Appends bytes to an arena and returns the slice naming them; the twin of
/// the helper in stage_plan.cpp for the direct-to-plan materialise path.
std::expected<ArenaSlice, PlanFailure> arena_put(std::string& arena, std::string_view bytes) {
    const auto offset = skippy::narrow<std::uint32_t>(arena.size());
    const auto length = skippy::narrow<std::uint32_t>(bytes.size());
    if (!offset.has_value() || !length.has_value()) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "identity arena slice offset or length overflows uint32_t",
        });
    }
    const ArenaSlice slice{
        .offset = *offset,
        .length = *length,
    };
    arena.append(bytes);
    return slice;
}
} // namespace

std::expected<void, PlanFailure>
append_values(const llama_stage_plan& plan, std::size_t profile_index,
              llama_stage_plan_value_kind kind, std::uint64_t count,
              std::vector<FrontierValue>& storage, std::string& arena) {
    const auto bounded_count = skippy::narrow<std::size_t>(count);
    if (!bounded_count.has_value()) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "value count exceeds addressable range",
        });
    }
    for (const std::size_t index : std::views::iota(std::size_t{0}, *bounded_count)) {
        llama_stage_plan_value_desc_v1 desc{};
        desc.abi_version = LLAMA_STAGE_PLAN_VALUE_DESC_V1_ABI_VERSION;
        desc.struct_size = sizeof(desc);
        std::array<char, kErrBufSize> err_buf{};
        const auto status = llama_stage_plan_value_at_v1(&plan, profile_index, kind, index, &desc,
                                                         err_buf.data(), err_buf.size());
        if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());

        auto identity = read_view(plan, desc.identity);
        if (!identity.has_value()) return std::unexpected(identity.error());
        auto binding = read_view(plan, desc.binding);
        if (!binding.has_value()) return std::unexpected(binding.error());
        // Arena put: append the bytes, remember the slice. One arena growth for
        // the whole plan instead of an allocation per identity.
        const auto identity_slice = arena_put(arena, *identity);
        if (!identity_slice.has_value()) return std::unexpected(identity_slice.error());
        const auto binding_slice = arena_put(arena, *binding);
        if (!binding_slice.has_value()) return std::unexpected(binding_slice.error());
        storage.push_back(FrontierValue{
            .identity = ValueIdentitySlice{*identity_slice},
            .binding = ValueBindingSlice{*binding_slice},
        });
    }
    return {};
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): lint card P2-12
std::expected<void, PlanFailure> append_states(const llama_stage_plan& plan,
                                               std::size_t profile_index, std::uint64_t count,
                                               std::vector<StateEffect>& storage) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    const auto bounded_count = skippy::narrow<std::size_t>(count);
    if (!bounded_count.has_value()) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "state effect count exceeds addressable range",
        });
    }
    for (const std::size_t index : std::views::iota(std::size_t{0}, *bounded_count)) {
        llama_stage_plan_state_desc_v1 desc{};
        desc.abi_version = LLAMA_STAGE_PLAN_STATE_DESC_V1_ABI_VERSION;
        desc.struct_size = sizeof(desc);
        std::array<char, kErrBufSize> err_buf{};
        const auto status = llama_stage_plan_state_at_v1(&plan, profile_index, index, &desc,
                                                         err_buf.data(), err_buf.size());
        if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());

        const auto kind = state_kind_of(desc.kind);
        const auto access = access_of(desc.access);
        const auto residency = residency_of(desc.residency);
        // An unrecognised domain value means this facade predates the native
        // planner that produced it; guessing a default would silently change
        // the plan's semantics (summarize derives `recurrent` from the kind),
        // so the plan is rejected and the raw value named.
        if (!kind || !access || !residency) {
            return std::unexpected(PlanFailure{
                .code = PlanError::Rejected,
                .message = "unknown state descriptor: kind=" + std::to_string(desc.kind) +
                           " access=" + std::to_string(desc.access) +
                           " residency=" + std::to_string(desc.residency),
            });
        }

        storage.push_back(StateEffect{
            .kind = *kind,
            .access = *access,
            .layer = desc.layer,
            .residency = *residency,
            .write_ordinal = desc.write_ordinal,
        });
    }
    return {};
}

std::expected<llama_stage_plan_desc_v1, PlanFailure> describe(const llama_stage_plan& plan) {
    llama_stage_plan_desc_v1 desc{};
    desc.abi_version = LLAMA_STAGE_PLAN_DESC_V1_ABI_VERSION;
    desc.struct_size = sizeof(desc);
    std::array<char, kErrBufSize> err_buf{};
    const auto status = llama_stage_plan_describe_v1(&plan, &desc, err_buf.data(), err_buf.size());
    if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());
    return desc;
}

std::vector<llama_stage_planner_tensor_v1> native_tensors(const StagePlannerInputs& inputs) {
    std::vector<llama_stage_planner_tensor_v1> tensors;
    tensors.reserve(inputs.tensors.size());
    for (const PackageTensor& tensor : inputs.tensors) {
        llama_stage_planner_tensor_v1 entry{};
        entry.abi_version = LLAMA_STAGE_PLANNER_TENSOR_V1_ABI_VERSION;
        entry.struct_size = sizeof(entry);
        entry.tensor_id = tensor.id.value.c_str();
        entry.native_name = tensor.native_name.c_str();
        entry.ggml_type = tensor.ggml_type;
        entry.dimension_count = tensor.dimension_count;
        std::ranges::copy(tensor.dimensions, std::begin(entry.dimensions));
        entry.split_no = tensor.split_no;
        entry.data_offset = tensor.data_offset;
        entry.stored_length = tensor.stored_length;
        tensors.push_back(entry);
    }
    return tensors;
}

std::vector<llama_stage_planner_profile_v1> native_profiles(const StagePlannerInputs& inputs) {
    std::vector<llama_stage_planner_profile_v1> profiles;
    profiles.reserve(inputs.profiles.size());
    for (const ProfileSpec& profile : inputs.profiles) {
        llama_stage_planner_profile_v1 entry{};
        entry.abi_version = LLAMA_STAGE_PLANNER_PROFILE_V1_ABI_VERSION;
        entry.struct_size = sizeof(entry);
        entry.profile_id = profile.id.value.c_str();
        entry.n_tokens = profile.tokens;
        entry.n_sequences = profile.sequences;
        entry.n_outputs = profile.outputs;
        entry.n_recurrent_rollback_sequences = profile.recurrent_rollback_sequences;
        profiles.push_back(entry);
    }
    return profiles;
}

} // namespace

// NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI custom deleter for llama_stage_plan*
void StagePlanDeleter::operator()(llama_stage_plan* plan) const noexcept {
    if (plan != nullptr) llama_stage_plan_free(plan);
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI custom deleter for llama_stage_planner*
void StagePlannerDeleter::operator()(llama_stage_planner* planner) const noexcept {
    if (planner != nullptr) llama_stage_planner_free(planner);
}

std::expected<StagePlanner, PlanFailure> StagePlanner::create(const StagePlannerInputs& inputs) {
    return validate_inputs(inputs).and_then([&] -> std::expected<StagePlanner, PlanFailure> {
        const std::vector<std::string>& shard_storage = inputs.shard_paths;
        // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_stage_planner_config_v1 takes const char* const*
        std::vector<const char*> shards;
        shards.reserve(shard_storage.size());
        for (const std::string& path : shard_storage)
            shards.push_back(path.c_str());

        const std::vector<llama_stage_planner_tensor_v1> tensors = native_tensors(inputs);
        const std::vector<llama_stage_planner_profile_v1> profiles = native_profiles(inputs);

        llama_stage_planner_config_v1 config{};
        config.abi_version = LLAMA_STAGE_PLANNER_CONFIG_V1_ABI_VERSION;
        config.struct_size = sizeof(config);
        config.package_id = inputs.package.value.c_str();
        config.shard_paths = shards.data();
        config.shard_count = shards.size();
        config.tensors = tensors.empty() ? nullptr : tensors.data();
        config.tensor_count = tensors.size();
        config.profiles = profiles.empty() ? nullptr : profiles.data();
        config.profile_count = profiles.size();
        config.graph_configuration_id = inputs.graph_configuration.value.c_str();
        config.backend_id = inputs.backend.value.c_str();

        std::array<char, kErrBufSize> err_buf{};
        // NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI out-handle immediately owned by StagePlanner
        llama_stage_planner* planner = nullptr;
        const auto status =
            llama_stage_planner_create_v1(&config, &planner, err_buf.data(), err_buf.size());
        if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());
        if (planner == nullptr) {
            return std::unexpected(PlanFailure{
                .code = PlanError::BackendFailed,
                .message = "planner was accepted but not returned",
            });
        }
        StagePlanner wrapper;
        wrapper.planner_.reset(planner);
        return wrapper;
    });
}

std::expected<StagePlanHandle, PlanFailure> StagePlanner::realize(LayerRange range) const {
    if (planner_ == nullptr) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "planner is not loaded",
        });
    }
    std::array<char, kErrBufSize> err_buf{};
    // NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI out-handle immediately owned by StagePlanHandle
    llama_stage_plan* plan = nullptr;
    const auto status = llama_stage_planner_realize_v1(planner_.get(), range.start, range.end,
                                                       &plan, err_buf.data(), err_buf.size());
    if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());
    if (plan == nullptr) {
        return std::unexpected(PlanFailure{
            .code = PlanError::BackendFailed,
            .message = "realize was accepted but returned no plan",
        });
    }
    return StagePlanHandle{std::unique_ptr<llama_stage_plan, StagePlanDeleter>{plan}};
}

std::expected<LayerRange, PlanFailure> StagePlanHandle::range() const {
    if (plan_ == nullptr) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "plan is not loaded",
        });
    }
    const auto desc = describe(*plan_);
    if (!desc.has_value()) return std::unexpected(desc.error());
    return LayerRange{.start = desc->layer_start, .end = desc->layer_end};
}

std::expected<void, PlanFailure> materialize_profile(const llama_stage_plan& plan,
                                                     std::size_t index, LayerRange range,
                                                     StagePlan& into) {
    llama_stage_plan_profile_desc_v1 desc{};
    desc.abi_version = LLAMA_STAGE_PLAN_PROFILE_DESC_V1_ABI_VERSION;
    desc.struct_size = sizeof(desc);
    std::array<char, kErrBufSize> err_buf{};
    const auto status =
        llama_stage_plan_profile_at_v1(&plan, index, &desc, err_buf.data(), err_buf.size());
    if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());

    PlanProfile profile;
    profile.tokens = desc.n_tokens;
    profile.sequences = desc.n_sequences;
    profile.outputs = desc.n_outputs;
    profile.recurrent_rollback_sequences = desc.n_recurrent_rollback_sequences;
    profile.slice_range = range;

    const auto assign = [&](llama_stage_plan_string_ref_v1 reference, auto& target) {
        auto text = read_string(plan, reference);
        if (!text.has_value()) return false;
        target.value = std::move(*text);
        return true;
    };
    const bool identities_ok = assign(desc.profile_id, profile.id) &&
                               assign(desc.graph_identity, profile.graph_identity) &&
                               assign(desc.profile_identity, profile.profile_identity) &&
                               assign(desc.slice_identity, profile.slice_identity) &&
                               assign(desc.source_snapshot_identity, profile.source_snapshot) &&
                               assign(desc.graph_configuration_id, profile.graph_configuration) &&
                               assign(desc.backend_id, profile.backend);
    if (!identities_ok) {
        return std::unexpected(PlanFailure{
            .code = PlanError::BackendFailed,
            .message = "plan profile identity is unreadable",
        });
    }

    // These are patch 0004's per-family annotations as the facade sees them:
    // which state a stage touches, and what crosses its boundary. Values are
    // appended directly into the plan's flat storage and the profile spans
    // into it, so a profile never allocates its own containers.
    const std::size_t imports = into.activation_imports.size();
    const std::size_t exports = into.activation_exports.size();
    const std::size_t requests = into.request_inputs.size();
    const std::size_t effects = into.state_effects.size();

    if (auto failure = append_values(plan, index, LLAMA_STAGE_PLAN_VALUE_ACTIVATION_IMPORT,
                                     desc.activation_import_count, into.activation_imports,
                                     into.identity_arena);
        !failure.has_value()) {
        return failure;
    }
    if (auto failure = append_values(plan, index, LLAMA_STAGE_PLAN_VALUE_ACTIVATION_EXPORT,
                                     desc.activation_export_count, into.activation_exports,
                                     into.identity_arena);
        !failure.has_value()) {
        return failure;
    }
    if (auto failure =
            append_values(plan, index, LLAMA_STAGE_PLAN_VALUE_REQUEST_INPUT,
                          desc.request_input_count, into.request_inputs, into.identity_arena);
        !failure.has_value()) {
        return failure;
    }
    if (auto failure = append_states(plan, index, desc.state_effect_count, into.state_effects);
        !failure.has_value()) {
        return failure;
    }

    // Positions, not spans: a stored span dangles when a later profile's
    // appends grow the flat vectors (StagePlan::append records the same way).
    profile.activation_imports = ValueRange{
        .offset = skippy::narrow<std::uint32_t>(imports).value_or(0),
        .count =
            skippy::narrow<std::uint32_t>(into.activation_imports.size() - imports).value_or(0),
    };
    profile.activation_exports = ValueRange{
        .offset = skippy::narrow<std::uint32_t>(exports).value_or(0),
        .count =
            skippy::narrow<std::uint32_t>(into.activation_exports.size() - exports).value_or(0),
    };
    profile.request_inputs = ValueRange{
        .offset = skippy::narrow<std::uint32_t>(requests).value_or(0),
        .count = skippy::narrow<std::uint32_t>(into.request_inputs.size() - requests).value_or(0),
    };
    profile.state_effects = ValueRange{
        .offset = skippy::narrow<std::uint32_t>(effects).value_or(0),
        .count = skippy::narrow<std::uint32_t>(into.state_effects.size() - effects).value_or(0),
    };
    into.profiles.push_back(std::move(profile));
    return {};
}

std::expected<StagePlan, PlanFailure> StagePlanHandle::materialize() const {
    if (plan_ == nullptr) {
        return std::unexpected(
            PlanFailure{.code = PlanError::Rejected, .message = "plan is not loaded"});
    }
    const auto desc = describe(*plan_);
    if (!desc.has_value()) return std::unexpected(desc.error());

    StagePlan plan;
    plan.layer_count = desc->layer_count;
    plan.range = LayerRange{.start = desc->layer_start, .end = desc->layer_end};

    auto package = read_string(*plan_, desc->package_id);
    if (!package.has_value()) return std::unexpected(package.error());
    plan.package = PackageId{std::move(*package)};

    auto id = read_string(*plan_, desc->plan_id);
    if (!id.has_value()) return std::unexpected(id.error());
    plan.id = PlanId{std::move(*id)};

    auto contract = read_string(*plan_, desc->execution_contract);
    if (!contract.has_value()) return std::unexpected(contract.error());
    plan.execution_contract = std::move(*contract);

    // Descriptor counts are native-side data: cap them before reserving so a
    // corrupt plan is a typed rejection, not a length_error through the
    // expected boundary. The largest shipped models carry ~2k tensors and a
    // handful of profiles; these bounds are orders of magnitude past that.
    constexpr std::uint64_t kMaxResidentIdentities = 1ULL * 1024U * 1024U;
    constexpr std::uint64_t kMaxProfiles = 256;
    if (desc->resident_tensor_count > kMaxResidentIdentities) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "plan reports an implausible resident count",
        });
    }
    if (desc->profile_count > kMaxProfiles) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "plan reports an implausible profile count",
        });
    }

    const auto resident_count = static_cast<std::size_t>(
        desc->resident_tensor_count); // bounded by: <= kMaxResidentIdentities checked above
    plan.resident_identities.reserve(resident_count);
    for (const std::size_t index : std::views::iota(std::size_t{0}, resident_count)) {
        llama_stage_plan_value_desc_v1 value{};
        value.abi_version = LLAMA_STAGE_PLAN_VALUE_DESC_V1_ABI_VERSION;
        value.struct_size = sizeof(value);
        std::array<char, kErrBufSize> err_buf{};
        const auto status = llama_stage_plan_resident_tensor_at_v1(plan_.get(), index, &value,
                                                                   err_buf.data(), err_buf.size());
        if (auto ok = check(status, err_buf); !ok.has_value()) return std::unexpected(ok.error());
        auto identity = read_view(*plan_, value.identity);
        if (!identity.has_value()) return std::unexpected(identity.error());
        const auto slice = arena_put(plan.identity_arena, *identity);
        if (!slice.has_value()) return std::unexpected(slice.error());
        plan.resident_identities.push_back(TensorSlice{*slice});
    }

    const auto profile_count =
        static_cast<std::size_t>(desc->profile_count); // bounded by: <= kMaxProfiles checked above
    plan.profiles.reserve(profile_count);
    for (const std::size_t index : std::views::iota(std::size_t{0}, profile_count)) {
        if (auto failure = materialize_profile(*plan_, index, plan.range, plan);
            !failure.has_value()) {
            return std::unexpected(failure.error());
        }
    }

    if (auto failure = validate(plan); !failure.has_value()) {
        return std::unexpected(
            PlanFailure{.code = failure.error(), .message = "materialized plan is invalid"});
    }
    return plan;
}

std::expected<std::vector<StageStateEffectRecord>, PlanFailure>
StagePlanHandle::state_effects_with_identities(std::size_t profile_index) const {
    if (plan_ == nullptr) {
        return std::unexpected(
            PlanFailure{.code = PlanError::Rejected, .message = "plan is not loaded"});
    }
    llama_stage_plan_profile_desc_v1 profile{};
    profile.abi_version = LLAMA_STAGE_PLAN_PROFILE_DESC_V1_ABI_VERSION;
    profile.struct_size = sizeof(profile);
    std::array<char, kErrBufSize> err_buf{};
    const auto profile_status = llama_stage_plan_profile_at_v1(plan_.get(), profile_index, &profile,
                                                               err_buf.data(), err_buf.size());
    if (auto ok = check(profile_status, err_buf); !ok.has_value()) {
        return std::unexpected(ok.error());
    }
    constexpr std::uint64_t kMaxStateEffects = 65536;
    if (profile.state_effect_count > kMaxStateEffects) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "profile reports an implausible state effect count",
        });
    }
    const auto count = static_cast<std::size_t>(
        profile.state_effect_count); // bounded by: <= kMaxStateEffects checked above
    std::vector<StageStateEffectRecord> effects;
    effects.reserve(count);
    for (const std::size_t index : std::views::iota(std::size_t{0}, count)) {
        llama_stage_plan_state_desc_v1 desc{};
        desc.abi_version = LLAMA_STAGE_PLAN_STATE_DESC_V1_ABI_VERSION;
        desc.struct_size = sizeof(desc);
        std::array<char, kErrBufSize> state_err_buf{};
        const auto status = llama_stage_plan_state_at_v1(
            plan_.get(), profile_index, index, &desc, state_err_buf.data(), state_err_buf.size());
        if (auto ok = check(status, state_err_buf); !ok.has_value()) {
            return std::unexpected(ok.error());
        }
        const auto kind = state_kind_of(desc.kind);
        const auto access = access_of(desc.access);
        const auto residency = residency_of(desc.residency);
        if (!kind || !access || !residency) {
            return std::unexpected(PlanFailure{
                .code = PlanError::Rejected,
                .message = "unknown state descriptor: kind=" + std::to_string(desc.kind) +
                           " access=" + std::to_string(desc.access) +
                           " residency=" + std::to_string(desc.residency),
            });
        }
        auto identity = read_string(*plan_, desc.identity);
        if (!identity.has_value()) return std::unexpected(identity.error());
        effects.push_back(StageStateEffectRecord{
            .kind = *kind,
            .access = *access,
            .layer = desc.layer,
            .residency = *residency,
            .write_ordinal = desc.write_ordinal,
            .identity = std::move(*identity),
        });
    }
    return effects;
}

namespace {

std::string cache_key(const std::string& path, std::span<const LayerRange> ranges) {
    std::string key = probe::file_stamp(path);
    for (const LayerRange range : ranges) {
        key += "|" + std::to_string(range.start) + "-" + std::to_string(range.end);
    }
    return key;
}

std::expected<std::vector<StageLoadConfig>, PlanFailure>
configs_from(const std::vector<std::shared_ptr<const StagePlan>>& plans) {
    if (plans.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return std::unexpected(
            PlanFailure{.code = PlanError::Rejected, .message = "too many stages"});
    }
    std::vector<StageLoadConfig> configs;
    configs.reserve(plans.size());
    for (const auto& plan : plans) {
        auto config = stage_load_config(*plan, plan->profiles.front().id);
        if (!config.has_value()) {
            return std::unexpected(PlanFailure{.code = config.error(), .message = {}});
        }
        // Bounded by the stage-count check above; this is the native ABI width.
        config->stage_index =
            static_cast<std::int32_t>(configs.size()); // bounded by: plans.size() <= INT32_MAX
        configs.push_back(std::move(*config));
    }
    return configs;
}

} // namespace

std::expected<std::vector<StagePlan>, PlanFailure>
plan_model_plans(LlamaBackend& backend, const std::string& path,
                 std::span<const LayerRange> ranges) {
    // Populate first (idempotent), then copy the plans out of the snapshot.
    // The copies own their values; nothing borrowed escapes this call.
    auto lease = plan_model_stages(backend, path, ranges);
    if (!lease) return std::unexpected(lease.error());
    const std::string key = cache_key(path, ranges);
    const std::shared_ptr<const PlanIndex> snapshot = backend.plan_store().snapshot();
    const auto found = snapshot->by_key.find(key);
    if (found == snapshot->by_key.end()) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = "plan vanished from the store",
        });
    }
    std::vector<StagePlan> plans;
    plans.reserve(found->second.size());
    for (const auto& plan : found->second) {
        plans.push_back(plan->clone()); // plans own their values; spans must not cross
    }
    return plans;
}

std::expected<PlanLease, PlanFailure> plan_model_stages(LlamaBackend& backend,
                                                        const std::string& path,
                                                        std::span<const LayerRange> ranges) {
    if (ranges.empty()) {
        return std::unexpected(
            PlanFailure{.code = PlanError::EmptyChain, .message = "no ranges requested"});
    }
    auto inventory = probe::cached_inventory(path);
    if (!inventory.has_value()) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = inventory.error(),
        });
    }

    StagePlannerInputs inputs;
    auto package_digest = probe::cached_sha256(path);
    if (!package_digest) {
        return std::unexpected(PlanFailure{
            .code = PlanError::Rejected,
            .message = package_digest.error(),
        });
    }
    inputs.package = PackageId{std::move(*package_digest)};
    inputs.shard_paths = {path};
    inputs.tensors.reserve(inventory->size());
    for (const probe::TensorInfo& info : *inventory) {
        const auto ggml_type = skippy::narrow<std::int32_t>(info.type);
        if (!ggml_type.has_value()) {
            return std::unexpected(PlanFailure{
                .code = PlanError::Rejected,
                .message = "tensor ggml_type overflows int32_t",
            });
        }
        inputs.tensors.push_back(PackageTensor{
            .id = TensorId{info.name},
            .native_name = info.name,
            .ggml_type = *ggml_type,
            .dimension_count = info.dimension_count,
            .dimensions = info.dimensions,
            .split_no = 0,
            .data_offset = info.offset,
            .stored_length = info.stored_length,
        });
    }
    // A token budget large enough for any prefill the caller can ask for; the
    // planner only uses it to size the guarded profile.
    inputs.profiles = {
        ProfileSpec{
            .id = ProfileId{"decode"},
            .tokens = 512,
            .sequences = 1,
            .outputs = 512,
        },
    };
    inputs.graph_configuration = GraphConfigurationId{"stage"};
    inputs.backend = BackendId{"metal"};

    const std::string key = cache_key(path, ranges);
    PlanStore& store = backend.plan_store();

    // Fast path: snapshot the index without blocking, build the configs, and
    // pin the snapshot in the lease we return.
    auto snapshot = store.snapshot();
    if (const auto found = snapshot->by_key.find(key); found != snapshot->by_key.end()) {
        auto configs = configs_from(found->second);
        if (!configs) return std::unexpected(configs.error());
        return PlanLease{std::move(snapshot), std::move(*configs)};
    }

    auto planner = StagePlanner::create(inputs);
    if (!planner.has_value()) return std::unexpected(planner.error());

    std::vector<StagePlan> realized;
    realized.reserve(ranges.size());
    for (const LayerRange range : ranges) {
        auto plan = planner->realize(range);
        if (!plan.has_value()) return std::unexpected(plan.error());
        auto materialized = plan->materialize();
        if (!materialized.has_value()) return std::unexpected(materialized.error());
        realized.push_back(std::move(*materialized));
    }

    // Publish under shared ownership, then build the lease from whichever
    // index won the race — ours or the other publisher's.
    std::vector<std::shared_ptr<const StagePlan>> stored;
    stored.reserve(realized.size());
    for (StagePlan& plan : realized) {
        stored.push_back(std::make_shared<const StagePlan>(std::move(plan)));
    }
    std::shared_ptr<const PlanIndex> winner = store.publish(key, stored);
    auto configs = configs_from(winner->by_key.at(key));
    if (!configs) return std::unexpected(configs.error());
    return PlanLease{std::move(winner), std::move(*configs)};
}

std::expected<void, PlanFailure> validate_chain(std::span<const StagePlanHandle> plans) {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_stage_plan_validate_chain_v1 takes const llama_stage_plan* const*
    std::vector<const llama_stage_plan*> native;
    native.reserve(plans.size());
    for (const StagePlanHandle& plan : plans) {
        if (!plan.valid()) {
            return std::unexpected(PlanFailure{
                .code = PlanError::Rejected,
                .message = "chain contains an empty plan",
            });
        }
        native.push_back(plan.native());
    }
    std::array<char, kErrBufSize> err_buf{};
    const auto status = llama_stage_plan_validate_chain_v1(native.data(), native.size(),
                                                           err_buf.data(), err_buf.size());
    return check(status, err_buf);
}

} // namespace skippy::llama
