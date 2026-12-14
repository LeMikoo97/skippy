#include "llama/staged.h"

#include "ggml-backend.h"
#include "host_experts.h"
#include "llama/batch_limit.h"
#include "llama/context_capacity.h"
#include "llama/events_bridge.h"
#include "llama/mtp.h"
#include "llama/quiesced_context.h"
#include "llama/workloads.h"
#include "skippy/narrow.h"
#include "stage-chat.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

constexpr std::size_t kErrBufCap = 512;
constexpr std::size_t kDefaultChatPromptCap = 1024;
constexpr std::size_t kDefaultChatMetadataCap = 512;
constexpr std::size_t kDefaultChatParseCap = 1024;

[[nodiscard]] constexpr int state_status(enum llama_state_status status) noexcept {
    return skippy::narrow<int>(std::to_underlying(status)).value_or(-1);
}

[[nodiscard]] constexpr int chat_status(enum llama_chat_json_status status) noexcept {
    return skippy::narrow<int>(std::to_underlying(status)).value_or(-1);
}

[[nodiscard]] std::unexpected<StagedFailure> fail_staged(int status,
                                                         std::string_view message) noexcept {
    try {
        return std::unexpected(StagedFailure{.status = status, .message = std::string{message}});
    } catch (...) {
        return std::unexpected(StagedFailure{.status = status, .message = {}});
    }
}

[[nodiscard]] std::unexpected<StagedFailure> fail_oom(int status) noexcept {
    return std::unexpected(StagedFailure{.status = status, .message = {}});
}

[[nodiscard]] std::unexpected<StagedFailure> fail_invalid(std::string_view message) noexcept {
    return fail_staged(state_status(LLAMA_STATE_INVALID_ARGUMENT), message);
}

[[nodiscard]] std::unexpected<StagedFailure> fail_runtime(std::string_view message) noexcept {
    return fail_staged(state_status(LLAMA_STATE_RUNTIME_ERROR), message);
}

[[nodiscard]] constexpr enum llama_state_status
to_state_status(BorrowedWorkloadErrorCode code) noexcept {
    switch (code) {
    case BorrowedWorkloadErrorCode::InvalidArgument: return LLAMA_STATE_INVALID_ARGUMENT;
    case BorrowedWorkloadErrorCode::Unsupported: return LLAMA_STATE_UNSUPPORTED;
    case BorrowedWorkloadErrorCode::ModelError:
    case BorrowedWorkloadErrorCode::RuntimeError: return LLAMA_STATE_RUNTIME_ERROR;
    case BorrowedWorkloadErrorCode::BufferTooSmall: return LLAMA_STATE_BUFFER_TOO_SMALL;
    }
    return LLAMA_STATE_RUNTIME_ERROR;
}

[[nodiscard]] StagedFailure to_staged_failure(const BorrowedWorkloadFailure& failure) {
    return StagedFailure{
        .status = state_status(to_state_status(failure.code)),
        .message = failure.message,
    };
}

[[nodiscard]] constexpr std::int32_t to_llama_tristate(TristateOverride value) noexcept {
    switch (value) {
    case TristateOverride::Auto: return LLAMA_TRISTATE_AUTO;
    case TristateOverride::ForceFalse: return LLAMA_TRISTATE_FALSE;
    case TristateOverride::ForceTrue: return LLAMA_TRISTATE_TRUE;
    }
    return LLAMA_TRISTATE_AUTO;
}

[[nodiscard]] constexpr bool has_stage_plan(const StagedOpenConfig& config) noexcept {
    return !config.resident_identities.empty() || !config.execution_contract.empty();
}

[[nodiscard]] constexpr bool is_source_stage(const StagedOpenConfig& config) noexcept {
    return !has_stage_plan(config) || config.import_identities.empty();
}

[[nodiscard]] constexpr bool is_terminal_stage(const StagedOpenConfig& config) noexcept {
    return !has_stage_plan(config) || config.export_identities.empty();
}

[[nodiscard]] std::expected<void, StagedFailure>
validate_frontier(std::span<const std::string> identities, std::span<const std::string> bindings) {
    if (identities.empty() || identities.size() != bindings.size()) {
        return fail_invalid(
            "filtered stage loading requires exact planner frontier identities and bindings");
    }
    const bool has_empty =
        std::ranges::any_of(identities, [](const std::string& v) { return v.empty(); }) ||
        std::ranges::any_of(bindings, [](const std::string& v) { return v.empty(); });
    if (has_empty) {
        return fail_invalid("planner frontier identities and bindings must be non-empty");
    }
    auto has_duplicates = [](std::span<const std::string> values) {
        std::vector<std::string_view> sorted(values.begin(), values.end());
        std::ranges::sort(sorted);
        return std::ranges::adjacent_find(sorted) != sorted.end();
    };
    if (has_duplicates(identities)) {
        return fail_invalid("planner frontier identities must be unique");
    }
    if (has_duplicates(bindings)) {
        return fail_invalid("planner frontier bindings must be unique");
    }
    return {};
}

[[nodiscard]] std::expected<void, StagedFailure>
validate_stage_plan(const StagedOpenConfig& config) {
    if (!has_stage_plan(config)) {
        if (config.layer_start != 0) {
            return fail_staged(state_status(LLAMA_STATE_UNSUPPORTED),
                               "split loading requires an exact graph-admitted resident tensor "
                               "closure");
        }
        return {};
    }
    if (config.resident_identities.empty()) {
        return fail_invalid("filtered stage loading requires explicit resident tensor names");
    }
    if (config.execution_contract.empty()) {
        return fail_invalid("filtered stage loading requires an admitted execution contract");
    }
    if (config.layer_start < 0 || config.layer_start >= config.layer_end) {
        return fail_invalid("layer_start must be non-negative and less than layer_end");
    }
    if (std::ranges::any_of(config.resident_identities,
                            [](const std::string& name) { return name.empty(); })) {
        return fail_invalid("resident tensor names must be non-empty");
    }
    {
        std::vector<std::string_view> sorted(config.resident_identities.begin(),
                                             config.resident_identities.end());
        std::ranges::sort(sorted);
        if (std::ranges::adjacent_find(sorted) != sorted.end()) {
            return fail_invalid("resident tensor names must be unique");
        }
    }
    if (!is_source_stage(config)) {
        if (auto ok = validate_frontier(config.import_identities, config.import_bindings); !ok) {
            return ok;
        }
    }
    if (!is_terminal_stage(config)) {
        if (auto ok = validate_frontier(config.export_identities, config.export_bindings); !ok) {
            return ok;
        }
    }
    return {};
}

// NOLINTBEGIN(skippy-no-raw-pointer): building C string pointer arrays backed by caller vectors
[[nodiscard]] std::vector<const char*> c_string_ptrs(const std::vector<std::string>& values) {
    std::vector<const char*> ptrs;
    ptrs.reserve(values.size());
    std::ranges::transform(values, std::back_inserter(ptrs),
                           [](const std::string& v) noexcept { return v.c_str(); });
    return ptrs;
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::optional<enum llama_pooling_type>
parse_pooling_meta(std::string_view value) noexcept {
    if (value.empty()) return std::nullopt;
    int parsed = 0;
    const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (ec != std::errc{} || ptr != value.data() + value.size()) return std::nullopt;
    switch (parsed) {
    case LLAMA_POOLING_TYPE_UNSPECIFIED:
    case LLAMA_POOLING_TYPE_NONE:
    case LLAMA_POOLING_TYPE_MEAN:
    case LLAMA_POOLING_TYPE_CLS:
    case LLAMA_POOLING_TYPE_LAST:
    case LLAMA_POOLING_TYPE_RANK:
        return static_cast<enum llama_pooling_type>(
            parsed); // bounded by: validated switch over llama_pooling_type enumerators
    default: return std::nullopt;
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed llama_model at llama.cpp C API boundary
[[nodiscard]] enum llama_pooling_type read_model_pooling_type(const llama_model* model) {
    if (model == nullptr) return LLAMA_POOLING_TYPE_UNSPECIFIED;
    std::array<char, 64> arch{};
    if (llama_model_meta_val_str(model, "general.architecture", arch.data(), arch.size()) < 0) {
        return LLAMA_POOLING_TYPE_UNSPECIFIED;
    }
    const std::string key = std::string(arch.data()) + ".pooling_type";
    std::array<char, 32> val{};
    if (llama_model_meta_val_str(model, key.c_str(), val.data(), val.size()) < 0) {
        return LLAMA_POOLING_TYPE_UNSPECIFIED;
    }
    return parse_pooling_meta(std::string_view{val.data()})
        .value_or(LLAMA_POOLING_TYPE_UNSPECIFIED);
}

struct ModelCapabilities {
    bool encoder_decoder = false;
    bool classifier = false;
    bool pooled_embeddings = false;
};

[[nodiscard]] ModelCapabilities inspect_model_capabilities(const llama_model* model) {
    ModelCapabilities caps;
    if (model == nullptr) return caps;
    caps.encoder_decoder = llama_model_has_encoder(model) && llama_model_has_decoder(model);
    caps.classifier = llama_model_has_classifier_head(model);
    const auto pooling = read_model_pooling_type(model);
    caps.pooled_embeddings =
        !caps.encoder_decoder &&
        (caps.classifier || llama_model_has_encoder(model) ||
         (pooling != LLAMA_POOLING_TYPE_NONE && pooling != LLAMA_POOLING_TYPE_UNSPECIFIED));
    return caps;
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<std::pair<std::uint32_t, std::uint32_t>, StagedFailure>
resolve_context_capacity(const StagedOpenConfig& config, std::uint32_t lane_count) noexcept {
    const std::uint32_t per_lane = config.ctx_size > 0U ? config.ctx_size : 512U;
    const std::uint32_t lanes = std::max(lane_count, 1U);
    if (per_lane > std::numeric_limits<std::uint32_t>::max() / lanes) {
        return fail_invalid("ctx_size multiplied by lane_count exceeds the native context range");
    }
    return std::pair<std::uint32_t, std::uint32_t>{per_lane, per_lane * lanes};
}

// NOLINTBEGIN(skippy-no-raw-pointer): ggml_backend_dev_t and llama_model_params at C API boundary
[[nodiscard]] std::expected<void, StagedFailure>
prepare_model_params(const StagedOpenConfig& config, bool is_mtp_draft, llama_model_params& params,
                     std::array<ggml_backend_dev_t, 2>& selected_devices) {
    params = llama_model_default_params();
    params.n_gpu_layers = config.n_gpu_layers;
    if (config.direct_io) {
        params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    } else if (config.mlock) {
        params.load_mode = LLAMA_LOAD_MODE_MLOCK;
    } else if (config.mmap.has_value()) {
        params.load_mode = *config.mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    }
    params.check_tensors = config.check_tensors;
    params.no_host = config.no_host_buffer;
    if (config.main_gpu.has_value()) {
        params.main_gpu = *config.main_gpu;
    }
    switch (config.split_mode) {
    case ModelSplitMode::Auto: break;
    case ModelSplitMode::None: params.split_mode = LLAMA_SPLIT_MODE_NONE; break;
    case ModelSplitMode::Layer: params.split_mode = LLAMA_SPLIT_MODE_LAYER; break;
    case ModelSplitMode::Row: params.split_mode = LLAMA_SPLIT_MODE_ROW; break;
    case ModelSplitMode::Tensor: params.split_mode = LLAMA_SPLIT_MODE_TENSOR; break;
    }
    if (config.disable_repack || has_stage_plan(config)) {
        params.use_extra_bufts = false;
    }
    params.load_mtp = is_mtp_draft ||
                      (is_terminal_stage(config) && config.mtp_source == MtpSourceMode::Integrated);
    params.progress_callback = config.progress_callback;
    params.progress_callback_user_data = config.progress_callback_user_data;

    llama_backend_init();
    if (ggml_backend_reg_count() == 0U) {
        ggml_backend_load_all();
    }
    selected_devices = {nullptr, nullptr};
    if (!config.selected_backend_device.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(config.selected_backend_device.c_str());
        if (dev == nullptr) {
            return fail_invalid("selected backend device is unavailable: " +
                                config.selected_backend_device);
        }
        selected_devices[0] = dev;
        params.devices = selected_devices.data();
    }
    return {};
}

constexpr std::uint32_t kMaxResidentRecurrentCells = 256U;

[[nodiscard]] bool device_has_unified_memory(ggml_backend_dev_t dev) noexcept {
    if (dev == nullptr) {
        return false;
    }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return true;
    }
    ggml_backend_reg_t const reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return false;
    }
    using UnifiedMemoryFn = bool (*)(ggml_backend_dev_t);
    auto const unified_memory = reinterpret_cast<UnifiedMemoryFn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_has_unified_memory"));
    return unified_memory != nullptr && unified_memory(dev);
}

[[nodiscard]] std::vector<ggml_backend_dev_t>
select_auto_model_devices(const StagedOpenConfig& config) {
    if (config.n_gpu_layers == 0 || config.split_mode == ModelSplitMode::Tensor) {
        return {};
    }
    std::vector<ggml_backend_dev_t> gpus;
    std::vector<ggml_backend_dev_t> igpus;
    std::vector<ggml_backend_dev_t> rpc_servers;
    const std::size_t dev_count = ggml_backend_dev_count();
    std::ranges::for_each(std::views::iota(std::size_t{0}, dev_count), [&](std::size_t index) {
        ggml_backend_dev_t const dev = ggml_backend_dev_get(index);
        if (dev == nullptr) {
            return;
        }
        switch (ggml_backend_dev_type(dev)) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: break;
        case GGML_BACKEND_DEVICE_TYPE_GPU: {
            ggml_backend_reg_t const reg = ggml_backend_dev_backend_reg(dev);
            const char* const reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : nullptr;
            if (reg_name != nullptr && std::string_view{reg_name} == "RPC") {
                rpc_servers.push_back(dev);
                break;
            }
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(dev, &props);
            const bool duplicate = std::ranges::any_of(gpus, [&](ggml_backend_dev_t existing) {
                ggml_backend_dev_props existing_props{};
                ggml_backend_dev_get_props(existing, &existing_props);
                return props.device_id != nullptr && existing_props.device_id != nullptr &&
                       std::strcmp(props.device_id, existing_props.device_id) == 0;
            });
            if (!duplicate) {
                gpus.push_back(dev);
            }
            break;
        }
        case GGML_BACKEND_DEVICE_TYPE_IGPU:
            if (igpus.empty() ||
                ggml_backend_dev_backend_reg(dev) == ggml_backend_dev_backend_reg(igpus.back())) {
                igpus.push_back(dev);
            }
            break;
        case GGML_BACKEND_DEVICE_TYPE_META: break;
        }
    });
    std::vector<ggml_backend_dev_t> selected = std::move(rpc_servers);
    if (!gpus.empty()) {
        selected.insert(selected.end(), gpus.begin(), gpus.end());
    } else {
        selected.insert(selected.end(), igpus.begin(), igpus.end());
    }
    return selected;
}

[[nodiscard]] bool on_unified_memory_devices(const StagedOpenConfig& config) noexcept {
    try {
        if (!config.selected_backend_device.empty()) {
            if (config.split_mode == ModelSplitMode::None && config.main_gpu.value_or(0) < 0) {
                return false;
            }
            ggml_backend_dev_t const dev =
                ggml_backend_dev_by_name(config.selected_backend_device.c_str());
            return device_has_unified_memory(dev);
        }
        const std::vector<ggml_backend_dev_t> selected = select_auto_model_devices(config);
        if (selected.empty()) {
            return false;
        }
        if (config.split_mode == ModelSplitMode::None) {
            const std::int32_t raw_main = config.main_gpu.value_or(0);
            if (raw_main < 0) {
                return false;
            }
            const auto index = skippy::narrow<std::size_t>(raw_main);
            return index.has_value() && *index < selected.size() &&
                   device_has_unified_memory(selected[*index]);
        }
        return std::ranges::all_of(selected, device_has_unified_memory);
    } catch (...) {
        return false;
    }
}

struct EnvU32Bound {
    std::uint32_t fallback = 0;
    std::uint32_t max_value = 0;
};

[[nodiscard]] std::uint32_t env_u32(const char* name, EnvU32Bound bound) noexcept {
    const char* const raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return bound.fallback;
    }
    const std::string_view text{raw};
    std::uint32_t parsed = 0;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (ec != std::errc{} || ptr != text.data() + text.size()) {
        return bound.fallback;
    }
    return std::min(parsed, bound.max_value);
}

[[nodiscard]] std::uint32_t resolve_resident_cell_capacity(const llama_model* model,
                                                           const StagedOpenConfig& config,
                                                           std::uint32_t lane_count) noexcept {
    if (model == nullptr || (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model))) {
        return 0U;
    }
    // Four per lane held every checkpoint of the 4-lane rate runs; unified-memory
    // devices (IGPU or Metal with unified memory) avoid discrete device-to-host copies.
    std::uint32_t default_cells = 0U;
    if (config.n_rs_resident > 0U) {
        default_cells = config.n_rs_resident;
    } else if (on_unified_memory_devices(config)) {
        default_cells = 4U * lane_count;
    }
    return env_u32("SKIPPY_RESIDENT_CELLS",
                   EnvU32Bound{.fallback = default_cells, .max_value = kMaxResidentRecurrentCells});
}
// NOLINTEND(skippy-no-raw-pointer)

struct StageGraphConfigStorage {
    std::vector<const char*> residents;
    std::vector<const char*> import_ids;
    std::vector<const char*> import_bindings;
    std::vector<const char*> export_ids;
    std::vector<const char*> export_bindings;
    llama_stage_graph_config native{};
};

[[nodiscard]] StageGraphConfigStorage
build_stage_graph_config(const StagedOpenConfig& config, std::optional<LayerRange> host_placement) {
    StageGraphConfigStorage storage;
    storage.native = llama_stage_graph_config_default();
    storage.native.stage_index = config.stage_index;
    storage.native.layer_start = config.layer_start;
    storage.native.layer_end = config.layer_end;
    storage.native.n_rs_resident = config.n_rs_resident;
    storage.native.execution_contract =
        config.execution_contract.empty() ? nullptr : config.execution_contract.c_str();

    storage.residents = c_string_ptrs(config.resident_identities);
    storage.native.resident_tensor_names =
        storage.residents.empty() ? nullptr : storage.residents.data();
    storage.native.resident_tensor_name_count = storage.residents.size();

    storage.import_ids = c_string_ptrs(config.import_identities);
    storage.import_bindings = c_string_ptrs(config.import_bindings);
    storage.native.activation_import_identities =
        storage.import_ids.empty() ? nullptr : storage.import_ids.data();
    storage.native.activation_import_bindings =
        storage.import_bindings.empty() ? nullptr : storage.import_bindings.data();
    storage.native.activation_import_count = storage.import_ids.size();

    storage.export_ids = c_string_ptrs(config.export_identities);
    storage.export_bindings = c_string_ptrs(config.export_bindings);
    storage.native.activation_export_identities =
        storage.export_ids.empty() ? nullptr : storage.export_ids.data();
    storage.native.activation_export_bindings =
        storage.export_bindings.empty() ? nullptr : storage.export_bindings.data();
    storage.native.activation_export_count = storage.export_ids.size();

    storage.native.glm_dsa_policy_profile =
        skippy::narrow<std::int32_t>(config.glm_dsa_policy_profile)
            .value_or(std::numeric_limits<std::int32_t>::max());
    storage.native.glm_dsa_policy_flags = config.glm_dsa_policy_flags;
    storage.native.glm_dsa_short_prefill_max_tokens =
        skippy::narrow<std::int32_t>(config.glm_dsa_short_prefill_max_tokens)
            .value_or(std::numeric_limits<std::int32_t>::max());
    storage.native.glm_dsa_direct_sparse_decode_max_top_k =
        skippy::narrow<std::int32_t>(config.glm_dsa_direct_sparse_decode_max_top_k)
            .value_or(std::numeric_limits<std::int32_t>::max());
    storage.native.glm_dsa_dense_sparse_mask_max_bytes = config.glm_dsa_dense_sparse_mask_max_bytes;
    storage.native.glm_dsa_compact_flash_min_kv =
        skippy::narrow<std::int32_t>(config.glm_dsa_compact_flash_min_kv)
            .value_or(std::numeric_limits<std::int32_t>::max());
    storage.native.kv_row_attention = to_llama_tristate(config.kv_row_attention);
    if (host_placement.has_value()) {
        storage.native.host_expert_layer_start = host_placement->start;
        storage.native.host_expert_layer_end = host_placement->end;
    }
    return storage;
}

// NOLINTBEGIN(skippy-no-raw-pointer): llama_model and llama_context C API boundary
void apply_context_hardware_params(const StagedOpenConfig& config, llama_context_params& params) {
    if (config.cache_type_k >= 0) {
        const auto type_k = config.cache_type_k;
        params.type_k = static_cast<enum ggml_type>(type_k); // bounded by: type_k >= 0
    }
    if (config.cache_type_v >= 0) {
        const auto type_v = config.cache_type_v;
        params.type_v = static_cast<enum ggml_type>(type_v); // bounded by: type_v >= 0
    }
    if (config.op_offload != TristateOverride::Auto) {
        params.op_offload = config.op_offload == TristateOverride::ForceTrue;
    }
    params.kv_unified = resolve_tristate(config.kv_unified, params.kv_unified);
    params.offload_kqv = resolve_tristate(config.kv_offload, params.offload_kqv);
    params.swa_full = resolve_tristate(config.swa_full, params.swa_full);
    params.flash_attn_type = static_cast<enum llama_flash_attn_type>(config.flash_attn_type);
}

[[nodiscard]] llama_kv_memory_config
make_kv_memory_config(const StagedOpenConfig& config) noexcept {
    return llama_kv_memory_config{
        .kv_lazy_clear = to_llama_tristate(config.kv_lazy_clear),
        .kv_release_pages = to_llama_tristate(config.kv_release_pages),
        .kv_row_attention = to_llama_tristate(config.kv_row_attention),
    };
}

// NOLINTEND(skippy-no-raw-pointer)

// NOLINTBEGIN(skippy-no-raw-pointer): llama_model and llama_context C API boundary
[[nodiscard]] std::expected<void, StagedFailure>
validate_stage_open_bounds(const struct llama_model* model, const StagedOpenConfig& config,
                           std::int32_t n_layer) {
    if (has_stage_plan(config)) {
        if (config.layer_end > n_layer) {
            return fail_invalid("layer_end exceeds model layer count");
        }
        if (is_source_stage(config) != (config.layer_start == 0)) {
            return fail_invalid("admitted activation imports disagree with the source-stage range");
        }
        if (is_terminal_stage(config) != (config.layer_end == n_layer)) {
            return fail_invalid(
                "admitted activation exports disagree with the terminal-stage range");
        }
    }
    if (std::max(config.lane_count, 1U) > 128U) {
        return fail_invalid("lane_count must be in [1, 128]");
    }
    (void)model;
    return {};
}

[[nodiscard]] std::expected<std::unique_ptr<struct llama_context, StagedLlamaContextDeleter>,
                            StagedFailure>
create_integrated_mtp_context(struct llama_model* model, struct llama_context* main_ctx,
                              const StagedOpenConfig& config,
                              const llama_context_params& base_params,
                              const StageGraphConfigStorage& graph_cfg,
                              const llama_kv_memory_config& kv_mem_cfg) {
    if (!is_terminal_stage(config) || config.mtp_source != MtpSourceMode::Integrated ||
        llama_model_n_layer_nextn(model) <= 0) {
        return nullptr;
    }
    llama_context_params mtp_params = base_params;
    mtp_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    mtp_params.embeddings = false;
    // Resident checkpoints hold the target context's state only.
    llama_stage_graph_config mtp_graph_cfg = graph_cfg.native;
    mtp_graph_cfg.n_rs_resident = 0U;
    std::array<char, kErrBufCap> err_buf{};
    std::unique_ptr<struct llama_context, StagedLlamaContextDeleter> mtp_ctx{
        llama_init_from_model_stage(model, mtp_params, &mtp_graph_cfg, err_buf.data(),
                                    err_buf.size())};
    if (!mtp_ctx) {
        const std::string_view msg = err_buf[0] != '\0' ? std::string_view{err_buf.data()}
                                                        : "failed to create MTP draft context";
        return fail_runtime(msg);
    }
    llama_context_apply_kv_memory_config(mtp_ctx.get(), &kv_mem_cfg);
    llama_set_embeddings_nextn(main_ctx, true, false);
    llama_set_embeddings_nextn(mtp_ctx.get(), true, false);
    llama_context_set_mtp_context(main_ctx, mtp_ctx.get());
    return mtp_ctx;
}

[[nodiscard]] std::uint64_t steady_now_ns() noexcept {
    const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
    return skippy::narrow<std::uint64_t>(elapsed_ns).value_or(0U);
}

[[nodiscard]] EventFailureCode failure_code_of_status(int status) noexcept {
    switch (status) {
    case LLAMA_STATE_INVALID_ARGUMENT:
    case LLAMA_STATE_UNSUPPORTED: return EventFailureCode::InvalidArgument;
    case LLAMA_STATE_BUFFER_TOO_SMALL:
    case LLAMA_STATE_RUNTIME_ERROR: return EventFailureCode::RuntimeError;
    default: return EventFailureCode::ModelError;
    }
}

// Lock-free per-call open event emitter forwarding into StagedOpenConfig::runtime_event_callback
// while chaining any caller progress_callback into llama_model_params::progress_callback.
// NOLINTBEGIN(skippy-no-raw-pointer): C callback and opaque caller context pointers borrowed for open()
class StagedOpenEventScope {
public:
    explicit StagedOpenEventScope(const StagedOpenConfig& config) noexcept
        : callback_(config.runtime_event_callback), user_data_(config.runtime_event_user_data),
          stage_id_(skippy::narrow<std::uint64_t>(config.stage_index).value_or(0U)),
          chained_progress_cb_(config.progress_callback),
          chained_progress_user_data_(config.progress_callback_user_data) {}

    [[nodiscard]] bool enabled() const noexcept { return callback_ != nullptr; }

    void set_model_id(std::uint64_t model_id) noexcept {
        model_id_.store(model_id, std::memory_order_release);
    }

    static bool progress_trampoline(float progress, void* opaque) noexcept {
        auto* const self = static_cast<StagedOpenEventScope*>(opaque);
        if (self == nullptr) return true;
        self->emit_progress(progress);
        if (self->chained_progress_cb_ != nullptr) {
            return self->chained_progress_cb_(progress, self->chained_progress_user_data_);
        }
        return true;
    }

    struct LoadObservationInput {
        EventKind kind;
        std::uint64_t model_id = 0U;
        std::uint64_t summary0 = 0U;
        std::uint64_t summary1 = 0U;
        std::string_view detail;
    };

    void emit_started(std::string_view detail) noexcept {
        constexpr EventProgress kNoProgress{};
        constexpr EventNumericSummaries kNoSummaries{};
        dispatch_local(EventCategory::ModelOpen, EventKind::ModelOpenStarted,
                       EventEmitterKind::OpenThread, kNoProgress, EventFailureCode::None, 0, detail,
                       kNoSummaries);
    }

    void emit_progress(float progress) noexcept {
        if (!enabled()) return;
        const float clamped = std::clamp(progress, 0.0F, 1.0F);
        const auto scaled =
            skippy::narrow<std::uint64_t>(std::llround(clamped * 1000.0F)).value_or(0U);
        std::uint64_t prev = last_progress_step_.load(std::memory_order_relaxed);
        const bool advanced = std::ranges::any_of(std::views::iota(0, 64), [&](int) noexcept {
            if (scaled <= prev) return false;
            return last_progress_step_.compare_exchange_weak(
                prev, scaled, std::memory_order_acq_rel, std::memory_order_relaxed);
        });
        if (!advanced) return;
        constexpr EventNumericSummaries kNoSummaries{};
        EventProgress ev_progress{};
        ev_progress.current = scaled;
        ev_progress.total = 1000U;
        ev_progress.unit = EventProgressUnit::Steps;
        dispatch_local(EventCategory::ModelOpen, EventKind::ModelOpenProgress,
                       EventEmitterKind::WorkerThread, ev_progress, EventFailureCode::None, 0, {},
                       kNoSummaries);
    }

    void emit_backend_selected(std::string_view device_name) noexcept {
        if (!enabled() || device_name.empty()) return;
        if (backend_emitted_.exchange(true, std::memory_order_acq_rel)) return;
        constexpr EventProgress kNoProgress{};
        constexpr EventNumericSummaries kNoSummaries{};
        dispatch_local(EventCategory::ModelOpen, EventKind::BackendDeviceSelected,
                       EventEmitterKind::OpenThread, kNoProgress, EventFailureCode::None, 0,
                       device_name, kNoSummaries);
    }

    void emit_model_load_observation(const LoadObservationInput& input) noexcept {
        set_model_id(input.model_id);
        constexpr EventProgress kNoProgress{};
        const EventDispatchSpec spec{
            .category = EventCategory::ModelOpen,
            .kind = input.kind,
            .emitter = EventEmitterKind::OpenThread,
            .ids = EventIds{.model_id = input.model_id, .stage_id = stage_id_},
            .progress = kNoProgress,
            .failure_code = EventFailureCode::None,
            .status = 0,
            .detail = EventDetail::from_bytes(input.detail),
            .summaries = EventNumericSummaries{.s0 = input.summary0, .s1 = input.summary1},
        };
        if (enabled()) {
            dispatch_spec(spec);
            return;
        }
        emit_runtime_event_v1(to_llama_runtime_event_v1(spec));
    }

    void emit_finished(std::string_view detail) noexcept {
        constexpr EventProgress kNoProgress{};
        constexpr EventNumericSummaries kNoSummaries{};
        dispatch_local(EventCategory::ModelOpen, EventKind::ModelOpenFinished,
                       EventEmitterKind::OpenThread, kNoProgress, EventFailureCode::None, 0, detail,
                       kNoSummaries);
    }

    void emit_failure(const StagedFailure& failure) noexcept {
        constexpr EventProgress kNoProgress{};
        constexpr EventNumericSummaries kNoSummaries{};
        dispatch_local(EventCategory::ModelOpen, EventKind::ModelOpenFailedHandled,
                       EventEmitterKind::OpenThread, kNoProgress,
                       failure_code_of_status(failure.status), failure.status, failure.message,
                       kNoSummaries);
    }

    void emit_failure(const std::expected<void, StagedFailure>& result) noexcept {
        if (!result) emit_failure(result.error());
    }

private:
    void dispatch_local(EventCategory category, EventKind kind, EventEmitterKind emitter,
                        EventProgress progress, EventFailureCode failure_code, int status,
                        std::string_view detail, EventNumericSummaries summaries) noexcept {
        if (!enabled()) return;
        dispatch_spec(EventDispatchSpec{
            .category = category,
            .kind = kind,
            .emitter = emitter,
            .ids =
                EventIds{
                    .model_id = model_id_.load(std::memory_order_acquire),
                    .stage_id = stage_id_,
                },
            .progress = progress,
            .failure_code = failure_code,
            .status = status,
            .detail = EventDetail::from_bytes(detail),
            .summaries = summaries,
        });
    }

    void dispatch_spec(const EventDispatchSpec& spec) noexcept {
        llama_runtime_event_v1 native = to_llama_runtime_event_v1(spec);
        native.sequence = sequence_.fetch_add(1U, std::memory_order_relaxed);
        native.timestamp_mono_ns = steady_now_ns();
        callback_(user_data_, &native);
    }

    llama_runtime_event_cb callback_ = nullptr;
    void* user_data_ = nullptr;
    std::uint64_t stage_id_ = 0;
    std::atomic<std::uint64_t> model_id_{0};
    std::atomic<std::uint64_t> sequence_{1};
    std::atomic<std::uint64_t> last_progress_step_{0};
    std::atomic<bool> backend_emitted_{false};
    llama_progress_callback chained_progress_cb_ = nullptr;
    void* chained_progress_user_data_ = nullptr;
};

[[nodiscard]] std::string_view
observable_backend_device_name(const StagedOpenConfig& config) noexcept {
    if (!config.selected_backend_device.empty()) {
        return config.selected_backend_device;
    }
    if (config.n_gpu_layers == 0) {
        return "CPU";
    }
    if (ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        gpu != nullptr) {
        if (const char* name = ggml_backend_dev_name(gpu); name != nullptr && name[0] != '\0') {
            return name;
        }
    }
    return "CPU";
}
struct StagedContextGeometry {
    std::uint32_t lane_count = 1U;
    std::uint32_t per_lane_ctx = 0U;
    std::uint32_t total_ctx_base = 0U;
};

[[nodiscard]] std::expected<llama_context_params, StagedFailure>
build_staged_context_params(const llama_model* model, const StagedOpenConfig& config,
                            const ModelCapabilities& caps,
                            const StagedContextGeometry& geometry) noexcept {
    llama_context_params params = llama_context_default_params();
    params.n_ctx = geometry.total_ctx_base;
    params.n_batch = config.n_batch > 0U ? config.n_batch : geometry.per_lane_ctx;
    params.n_ubatch = config.n_ubatch;
    params.n_threads = config.n_threads > 0 ? config.n_threads : skippy::physical_core_count();
    params.n_threads_batch = config.n_threads_batch > 0 ? config.n_threads_batch : params.n_threads;
    params.n_seq_max = geometry.lane_count;
    params.n_rs_seq = config.recurrent_rollback_tokens;
    params.kv_unified = true;
    apply_context_hardware_params(config, params);
    if (caps.classifier) {
        params.pooling_type = LLAMA_POOLING_TYPE_RANK;
    }
    const bool activation_export_stage = has_stage_plan(config) && !is_terminal_stage(config);
    params.embeddings = caps.pooled_embeddings || activation_export_stage;
    if (caps.pooled_embeddings) {
        if (!params.kv_unified) {
            return fail_invalid("a pooled workload requires a unified KV cache");
        }
        // A pooled stage decodes every embedding input of a packed batch under its
        // own sequence id inside a lane's block of the unified attention pool.
        constexpr std::uint32_t kMaxSequences = 256U;
        const std::uint32_t pack_width =
            std::max(1U, kMaxSequences / std::max(geometry.lane_count, 1U));
        params.n_seq_max = std::max(params.n_seq_max, geometry.lane_count * pack_width);
        // OpenAI documents 8192 tokens per embedding input; reserve batch room up to ctx_size.
        constexpr std::uint32_t kEmbeddingInputTokens = 8192U;
        params.n_batch =
            std::max(params.n_batch, std::min(geometry.per_lane_ctx, kEmbeddingInputTokens));
        params.n_ubatch = params.n_batch;
    }
    if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) {
        params.n_seq_max = std::max({params.n_seq_max, 2U, geometry.lane_count * 2U});
        params.kv_unified = true;
    }
    if (config.kv_pool_tokens > 0U) {
        if (!params.kv_unified) {
            return fail_invalid("kv_pool_tokens requires a unified KV cache");
        }
        if (config.kv_pool_tokens < geometry.per_lane_ctx) {
            return fail_invalid("kv_pool_tokens must be at least ctx_size");
        }
        params.n_ctx = config.kv_pool_tokens;
    }
    if (activation_export_stage && geometry.lane_count > 1U && !params.kv_unified) {
        return fail_invalid("an exporting stage with multiple lanes requires a unified KV cache");
    }
    return params;
}

void emit_staged_model_open_observations(const llama_model* model, const llama_context* mtp_ctx,
                                         const StagedOpenConfig& config, std::int32_t n_layer,
                                         StagedOpenEventScope* event_scope) noexcept {
    const auto native_model_id =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(model));
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    const std::uint64_t n_vocab =
        vocab != nullptr ? skippy::narrow<std::uint64_t>(llama_vocab_n_tokens(vocab)).value_or(0U)
                         : 0U;
    const auto emit_load = [&](EventKind kind, std::uint64_t s0, std::uint64_t s1,
                               std::string_view detail) noexcept {
        if (event_scope != nullptr) {
            event_scope->emit_model_load_observation(StagedOpenEventScope::LoadObservationInput{
                .kind = kind,
                .model_id = native_model_id,
                .summary0 = s0,
                .summary1 = s1,
                .detail = detail,
            });
            return;
        }
        constexpr EventProgress kNoProgress{};
        const EventDispatchSpec spec{
            .category = EventCategory::ModelOpen,
            .kind = kind,
            .emitter = EventEmitterKind::OpenThread,
            .ids = EventIds{.model_id = native_model_id},
            .progress = kNoProgress,
            .failure_code = EventFailureCode::None,
            .status = 0,
            .detail = EventDetail::from_bytes(detail),
            .summaries = EventNumericSummaries{.s0 = s0, .s1 = s1},
        };
        emit_runtime_event_v1(to_llama_runtime_event_v1(spec));
    };

    if (event_scope != nullptr) {
        event_scope->set_model_id(native_model_id);
        event_scope->emit_backend_selected(observable_backend_device_name(config));
    }
    emit_load(EventKind::ModelLoadPhaseChanged, skippy::narrow<std::uint64_t>(n_layer).value_or(0U),
              0U, "execution context ready");
    emit_load(EventKind::ModelLoadTokenizerReady, n_vocab, 0U, "tokenizer ready");
    if (mtp_ctx != nullptr) {
        emit_load(EventKind::ModelLoadAuxComponentReady, 1U, 0U, "mtp draft context ready");
    }
    if (event_scope != nullptr) {
        event_scope->emit_finished("model opened");
    }
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

std::expected<StagedModel, StagedFailure> StagedModel::finish_open(
    std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> model,
    const StagedOpenConfig& config, std::optional<LayerRange> host_placement,
    void*
        event_scope_opaque) { // NOLINT(skippy-no-raw-pointer): internal opaque StagedOpenEventScope*
    auto* const event_scope = static_cast<StagedOpenEventScope*>(event_scope_opaque);
    const auto fail_scoped = [&](const StagedFailure& failure) {
        if (event_scope != nullptr) event_scope->emit_failure(failure);
        return std::unexpected(failure);
    };

    const std::int32_t n_layer = llama_model_n_layer(model.get());
    if (const auto bounds_ok = validate_stage_open_bounds(model.get(), config, n_layer);
        !bounds_ok) {
        return fail_scoped(bounds_ok.error());
    }

    const ModelCapabilities caps = inspect_model_capabilities(model.get());
    const std::uint32_t lane_count = caps.encoder_decoder ? 1U : std::max(config.lane_count, 1U);
    const auto capacity = resolve_context_capacity(config, lane_count);
    if (!capacity) return fail_scoped(capacity.error());
    const auto [per_lane_ctx, total_ctx_base] = *capacity;

    const auto params = build_staged_context_params(model.get(), config, caps,
                                                    StagedContextGeometry{
                                                        .lane_count = lane_count,
                                                        .per_lane_ctx = per_lane_ctx,
                                                        .total_ctx_base = total_ctx_base,
                                                    });
    if (!params) return fail_scoped(params.error());

    StageGraphConfigStorage graph_cfg = build_stage_graph_config(config, host_placement);
    graph_cfg.native.n_rs_resident =
        resolve_resident_cell_capacity(model.get(), config, lane_count);
    std::array<char, kErrBufCap> err_buf{};
    std::unique_ptr<struct llama_context, StagedLlamaContextDeleter> ctx{
        llama_init_from_model_stage(model.get(), *params, &graph_cfg.native, err_buf.data(),
                                    err_buf.size())};
    if (!ctx) {
        const std::string_view msg = err_buf[0] != '\0' ? std::string_view{err_buf.data()}
                                                        : "failed to create llama context";
        return fail_scoped(fail_runtime(msg).error());
    }
    const llama_kv_memory_config kv_mem_cfg = make_kv_memory_config(config);
    llama_context_apply_kv_memory_config(ctx.get(), &kv_mem_cfg);

    auto mtp_ctx = create_integrated_mtp_context(model.get(), ctx.get(), config, *params, graph_cfg,
                                                 kv_mem_cfg);
    if (!mtp_ctx) return fail_scoped(mtp_ctx.error());

    auto templates = ChatTemplates::create(model.get());
    if (!templates) return fail_scoped(templates.error());

    emit_staged_model_open_observations(model.get(), mtp_ctx->get(), config, n_layer, event_scope);

    auto lanes = std::make_shared<StagedLanePool>(lane_count);
    const LayerRange layers = has_stage_plan(config)
                                  ? LayerRange{.start = config.layer_start, .end = config.layer_end}
                                  : LayerRange{.start = 0, .end = n_layer};
    return StagedModel{std::move(model), std::move(ctx), std::move(*mtp_ctx), std::move(*templates),
                       std::move(lanes), layers,         lane_count};
}
// NOLINTEND(skippy-no-raw-pointer)

struct llama_skippy_abi_version staged_abi_version() noexcept { return llama_skippy_abi_version(); }

std::uint64_t staged_abi_fingerprint() noexcept { return llama_skippy_abi_fingerprint(); }

// NOLINTBEGIN(skippy-no-raw-pointer): RAII deleters for C ABI handles
void ChatTemplatesDeleter::operator()(llama_chat_templates_handle* handle) const noexcept {
    if (handle != nullptr) llama_chat_json_templates_free(handle);
}

void StagedLlamaModelDeleter::operator()(llama_model* model) const noexcept {
    if (model != nullptr) llama_model_free(model);
}

void StagedLlamaContextDeleter::operator()(llama_context* ctx) const noexcept {
    if (ctx != nullptr) llama_free(ctx);
}

std::expected<ChatTemplates, StagedFailure>
ChatTemplates::create(const llama_model* model) noexcept {
    if (model == nullptr) {
        return fail_staged(chat_status(LLAMA_CHAT_JSON_INVALID_ARGUMENT),
                           "model is required to initialize chat templates");
    }
    std::unique_ptr<llama_chat_templates_handle, ChatTemplatesDeleter> handle{
        llama_chat_json_templates_init(model)};
    if (!handle) {
        return fail_staged(chat_status(LLAMA_CHAT_JSON_ERROR),
                           "failed to initialize chat templates handle");
    }
    return ChatTemplates{std::move(handle)};
}

std::expected<ChatTemplateJsonOutput, StagedFailure>
ChatTemplates::apply(const llama_model* model, const ChatTemplateJsonRequest& request) & noexcept {
    try {
        const std::string messages{request.messages_json};
        const std::optional<std::string> tools =
            request.tools_json.transform([](std::string_view v) { return std::string{v}; });
        const std::optional<std::string> tool_choice =
            request.tool_choice_json.transform([](std::string_view v) { return std::string{v}; });
        const std::optional<std::string> reasoning_format = request.reasoning_format_name.transform(
            [](std::string_view v) { return std::string{v}; });
        const std::optional<std::string> kwargs = request.chat_template_kwargs_json.transform(
            [](std::string_view v) { return std::string{v}; });
        const std::optional<std::string> tmpl =
            request.chat_template.transform([](std::string_view v) { return std::string{v}; });
        const std::optional<std::string> grammar =
            request.grammar.transform([](std::string_view v) { return std::string{v}; });
        const std::optional<std::string> schema =
            request.json_schema.transform([](std::string_view v) { return std::string{v}; });

        std::string prompt(kDefaultChatPromptCap + messages.size(), '\0');
        std::string metadata(kDefaultChatMetadataCap, '\0');
        std::size_t prompt_bytes = prompt.size();
        std::size_t metadata_bytes = metadata.size();
        std::array<char, kErrBufCap> err_buf{};

        const auto invoke = [&] -> std::int32_t {
            err_buf.fill('\0');
            return llama_chat_json_apply(
                model, handle_.get(), messages.c_str(), tools ? tools->c_str() : nullptr,
                tool_choice ? tool_choice->c_str() : nullptr, request.add_assistant,
                request.enable_thinking.has_value(), request.enable_thinking.value_or(true),
                request.parallel_tool_calls, reasoning_format ? reasoning_format->c_str() : nullptr,
                kwargs ? kwargs->c_str() : nullptr, tmpl ? tmpl->c_str() : nullptr,
                request.use_jinja, grammar ? grammar->c_str() : nullptr,
                schema ? schema->c_str() : nullptr, request.skip_chat_parsing, prompt.data(),
                prompt.size(), &prompt_bytes, metadata.data(), metadata.size(), &metadata_bytes,
                err_buf.data(), err_buf.size());
        };

        std::int32_t rc = invoke();
        if (rc == LLAMA_CHAT_JSON_BUFFER_TOO_SMALL) {
            prompt.resize(std::max<std::size_t>(prompt_bytes, 1U), '\0');
            metadata.resize(std::max<std::size_t>(metadata_bytes, 1U), '\0');
            rc = invoke();
        }
        if (rc != LLAMA_CHAT_JSON_OK) {
            const std::string_view msg = err_buf[0] != '\0' ? std::string_view{err_buf.data()}
                                                            : "llama_chat_json_apply failed";
            return fail_staged(rc, msg);
        }
        prompt.resize(prompt_bytes);
        metadata.resize(metadata_bytes);
        return ChatTemplateJsonOutput{
            .prompt = std::move(prompt),
            .metadata_json = std::move(metadata),
        };
    } catch (const std::bad_alloc&) {
        return fail_oom(chat_status(LLAMA_CHAT_JSON_ERROR));
    } catch (const std::exception& err) {
        return fail_staged(chat_status(LLAMA_CHAT_JSON_ERROR), err.what());
    } catch (...) {
        return fail_oom(chat_status(LLAMA_CHAT_JSON_ERROR));
    }
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): matches ChatTemplates::parse signature (generated_text, metadata_json)
std::expected<std::string, StagedFailure> ChatTemplates::parse(std::string_view generated_text,
                                                               std::string_view metadata_json,
                                                               bool is_partial) noexcept {
    try {
        const std::string generated{generated_text};
        const std::string metadata{metadata_json};
        std::string output(kDefaultChatParseCap + generated.size(), '\0');
        std::size_t out_bytes = output.size();
        std::array<char, kErrBufCap> err_buf{};

        const auto invoke = [&] -> std::int32_t {
            err_buf.fill('\0');
            return llama_chat_json_parse(generated.c_str(), metadata.c_str(), is_partial,
                                         output.data(), output.size(), &out_bytes, err_buf.data(),
                                         err_buf.size());
        };

        std::int32_t rc = invoke();
        if (rc == LLAMA_CHAT_JSON_BUFFER_TOO_SMALL) {
            output.resize(std::max<std::size_t>(out_bytes, 1U), '\0');
            rc = invoke();
        }
        if (rc != LLAMA_CHAT_JSON_OK) {
            const std::string_view msg = err_buf[0] != '\0' ? std::string_view{err_buf.data()}
                                                            : "llama_chat_json_parse failed";
            return fail_staged(rc, msg);
        }
        output.resize(out_bytes);
        return output;
    } catch (const std::bad_alloc&) {
        return fail_oom(chat_status(LLAMA_CHAT_JSON_ERROR));
    } catch (const std::exception& err) {
        return fail_staged(chat_status(LLAMA_CHAT_JSON_ERROR), err.what());
    } catch (...) {
        return fail_oom(chat_status(LLAMA_CHAT_JSON_ERROR));
    }
}
// NOLINTEND(skippy-no-raw-pointer)

StagedOpenConfig StagedOpenConfig::from_stage_spec(const StageSpec& spec) {
    StagedOpenConfig cfg;
    cfg.stage_index = spec.stage_index;
    cfg.layer_start = spec.layers.start;
    cfg.layer_end = spec.layers.end;
    cfg.host_experts = spec.host_experts;
    cfg.recurrent_rollback_tokens = verify_rollback_tokens_of(spec.verify_rollback).value_or(2U);
    cfg.execution_contract = spec.execution_contract;
    cfg.resident_identities = spec.resident_identities;
    cfg.import_identities = spec.import_identities;
    cfg.import_bindings = spec.import_bindings;
    cfg.export_identities = spec.export_identities;
    cfg.export_bindings = spec.export_bindings;
    return cfg;
}

StagedLanePool::StagedLanePool(std::uint32_t lane_count) noexcept
    : lane_count_(std::clamp(lane_count, 1U, 128U)) {}

std::optional<llama_seq_id> StagedLanePool::claim() noexcept {
    std::optional<llama_seq_id> claimed;
    (void)std::ranges::any_of(std::views::iota(0U, lane_count_), [&](std::uint32_t lane) noexcept {
        const std::size_t word = lane / 64U;
        const std::uint64_t bit = std::uint64_t{1} << (lane % 64U);
        if ((allocated_[word].fetch_or(bit, std::memory_order_acquire) & bit) == 0U) {
            claimed = static_cast<llama_seq_id>(lane); // bounded by: lane < lane_count_ <= 128
            return true;
        }
        return false;
    });
    return claimed;
}

void StagedLanePool::release(llama_seq_id seq_id) noexcept {
    if (seq_id < 0 || std::cmp_greater_equal(seq_id, lane_count_)) return;
    const auto lane = static_cast<std::uint32_t>(seq_id); // bounded by: 0 <= seq_id < lane_count_
    const std::size_t word = lane / 64U;
    const std::uint64_t bit = std::uint64_t{1} << (lane % 64U);
    allocated_[word].fetch_and(~bit, std::memory_order_release);
}

StageSpec own(const StageLoadConfig& config, VerifyRollback verify_rollback) {
    StageSpec spec;
    spec.stage_index = config.stage_index;
    spec.verify_rollback = verify_rollback;
    spec.layers = config.layers;
    spec.execution_contract.assign(config.execution_contract);
    spec.resident_identities.reserve(config.resident_identities.size());
    std::ranges::transform(config.resident_identities, std::back_inserter(spec.resident_identities),
                           [](std::string_view value) { return std::string{value}; });
    const auto owned = [](std::span<const std::string_view> values) {
        std::vector<std::string> copy;
        copy.reserve(values.size());
        std::ranges::transform(values, std::back_inserter(copy),
                               [](std::string_view value) { return std::string{value}; });
        return copy;
    };
    spec.import_identities = owned(config.activation_import_identities);
    spec.import_bindings = owned(config.activation_import_bindings);
    spec.export_identities = owned(config.activation_export_identities);
    spec.export_bindings = owned(config.activation_export_bindings);
    return spec;
}

StagedModel::~StagedModel() noexcept {
    if (ctx_ && mtp_ctx_) {
        llama_context_set_mtp_context(ctx_.get(), nullptr);
    }
    const std::uint64_t model_id =
        model_ ? static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(model_.get())) : 0U;
    if (model_id != 0U) {
        emit_runtime_event_v1(to_llama_runtime_event_v1(EventDispatchSpec{
            .category = EventCategory::Unload,
            .kind = EventKind::UnloadStarted,
            .emitter = EventEmitterKind::WorkerThread,
            .ids = EventIds{.model_id = model_id},
        }));
    }
    mtp_ctx_.reset();
    mtp_model_.reset();
    ctx_.reset();
    chat_templates_ = ChatTemplates{};
    model_.reset();
    if (model_id != 0U) {
        emit_runtime_event_v1(to_llama_runtime_event_v1(EventDispatchSpec{
            .category = EventCategory::Unload,
            .kind = EventKind::UnloadCompleted,
            .emitter = EventEmitterKind::WorkerThread,
            .ids = EventIds{.model_id = model_id},
        }));
    }
}

std::expected<StagedModel, StagedFailure> StagedModel::open(const std::string& path,
                                                            const StageSpec& spec) {
    const auto verify_rollback = verify_rollback_tokens_of(spec.verify_rollback);
    if (!verify_rollback) {
        return fail_invalid(verify_rollback.error());
    }
    return open(path, StagedOpenConfig::from_stage_spec(spec));
}

// NOLINTBEGIN(skippy-no-raw-pointer): C API boundary for llama_model_load_from_{file,parts}_stage
std::expected<StagedModel, StagedFailure> StagedModel::open(const std::string& path,
                                                            const StagedOpenConfig& config) {
    StagedOpenEventScope event_scope{config};
    event_scope.emit_started(path);
    if (path.empty()) {
        auto err = fail_invalid("model path is required");
        event_scope.emit_failure(err.error());
        return err;
    }
    if (auto valid = validate_stage_plan(config); !valid) {
        event_scope.emit_failure(valid.error());
        return std::unexpected(valid.error());
    }
    const auto placement = skippy::host_expert_placement(config.host_experts);
    if (!placement) {
        auto err = fail_invalid(skippy::describe(placement.error()));
        event_scope.emit_failure(err.error());
        return err;
    }

    llama_model_params params{};
    std::array<ggml_backend_dev_t, 2> devices{};
    if (auto ok = prepare_model_params(config, false, params, devices); !ok) {
        event_scope.emit_failure(ok.error());
        return std::unexpected(ok.error());
    }
    if (event_scope.enabled()) {
        params.progress_callback = &StagedOpenEventScope::progress_trampoline;
        params.progress_callback_user_data = &event_scope;
    }

    const bool staged = has_stage_plan(config);
    const std::vector<const char*> residents = c_string_ptrs(config.resident_identities);
    const std::int32_t layer_start = staged ? config.layer_start : -1;
    const std::int32_t layer_end = staged ? config.layer_end : -1;
    const std::int32_t host_start = placement->has_value() ? (*placement)->start : -1;
    const std::int32_t host_end = placement->has_value() ? (*placement)->end : -1;
    std::array<char, kErrBufCap> err_buf{};
    std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> model{
        llama_model_load_from_file_stage(path.c_str(), params, layer_start, layer_end,
                                         residents.empty() ? nullptr : residents.data(),
                                         residents.size(), host_start, host_end, err_buf.data(),
                                         err_buf.size())};
    if (!model) {
        const std::string msg =
            err_buf[0] != '\0' ? std::string{err_buf.data()} : "failed to load llama model";
        auto err = fail_runtime(msg);
        event_scope.emit_failure(err.error());
        return err;
    }
    return finish_open(std::move(model), config, *placement, &event_scope);
}

std::expected<StagedModel, StagedFailure>
StagedModel::open_from_parts(std::span<const std::string> paths, const StagedOpenConfig& config) {
    StagedOpenEventScope event_scope{config};
    event_scope.emit_started(paths.empty() ? std::string_view{} : std::string_view{paths.front()});
    if (paths.empty() ||
        std::ranges::any_of(paths, [](const std::string& p) { return p.empty(); })) {
        auto err = fail_invalid("at least one non-empty GGUF part path is required");
        event_scope.emit_failure(err.error());
        return err;
    }
    if (auto valid = validate_stage_plan(config); !valid) {
        event_scope.emit_failure(valid.error());
        return std::unexpected(valid.error());
    }
    const auto placement = skippy::host_expert_placement(config.host_experts);
    if (!placement) {
        auto err = fail_invalid(skippy::describe(placement.error()));
        event_scope.emit_failure(err.error());
        return err;
    }

    llama_model_params params{};
    std::array<ggml_backend_dev_t, 2> devices{};
    if (auto ok = prepare_model_params(config, false, params, devices); !ok) {
        event_scope.emit_failure(ok.error());
        return std::unexpected(ok.error());
    }
    if (event_scope.enabled()) {
        params.progress_callback = &StagedOpenEventScope::progress_trampoline;
        params.progress_callback_user_data = &event_scope;
    }

    std::vector<const char*> part_ptrs;
    part_ptrs.reserve(paths.size());
    std::ranges::transform(paths, std::back_inserter(part_ptrs),
                           [](const std::string& p) noexcept { return p.c_str(); });

    const bool staged = has_stage_plan(config);
    const std::vector<const char*> residents = c_string_ptrs(config.resident_identities);
    const std::int32_t layer_start = staged ? config.layer_start : -1;
    const std::int32_t layer_end = staged ? config.layer_end : -1;
    const std::int32_t host_start = placement->has_value() ? (*placement)->start : -1;
    const std::int32_t host_end = placement->has_value() ? (*placement)->end : -1;
    std::array<char, kErrBufCap> err_buf{};
    std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> model{
        llama_model_load_from_parts_stage(part_ptrs.data(), part_ptrs.size(), params, layer_start,
                                          layer_end, residents.empty() ? nullptr : residents.data(),
                                          residents.size(), host_start, host_end, err_buf.data(),
                                          err_buf.size())};
    if (!model) {
        const std::string msg = err_buf[0] != '\0' ? std::string{err_buf.data()}
                                                   : "failed to load llama model from GGUF parts";
        auto err = fail_runtime(msg);
        event_scope.emit_failure(err.error());
        return err;
    }
    return finish_open(std::move(model), config, *placement, &event_scope);
}

std::expected<void, StagedFailure>
StagedModel::attach_mtp_draft_model(const std::string& path, const StagedOpenConfig& config) {
    if (!is_open() || path.empty()) {
        return fail_invalid("target model, target context, and draft path are required");
    }
    if (config.mtp_source != MtpSourceMode::External) {
        return fail_invalid("MTP draft attachment requires an external MTP source");
    }
    if (mtp_ctx_ != nullptr) {
        return fail_invalid("target model already has an MTP draft context");
    }
    if (auto valid = validate_stage_plan(config); !valid) {
        return std::unexpected(valid.error());
    }
    const auto placement = skippy::host_expert_placement(config.host_experts);
    if (!placement) {
        return fail_invalid(skippy::describe(placement.error()));
    }

    llama_model_params mparams{};
    std::array<ggml_backend_dev_t, 2> devices{};
    if (auto ok = prepare_model_params(config, true, mparams, devices); !ok) {
        return std::unexpected(ok.error());
    }

    const bool staged = has_stage_plan(config);
    const std::vector<const char*> residents = c_string_ptrs(config.resident_identities);
    const std::int32_t layer_start = staged ? config.layer_start : -1;
    const std::int32_t layer_end = staged ? config.layer_end : -1;
    const std::int32_t host_start = placement->has_value() ? (*placement)->start : -1;
    const std::int32_t host_end = placement->has_value() ? (*placement)->end : -1;
    std::array<char, kErrBufCap> err_buf{};
    std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> draft_model{
        llama_model_load_from_file_stage(path.c_str(), mparams, layer_start, layer_end,
                                         residents.empty() ? nullptr : residents.data(),
                                         residents.size(), host_start, host_end, err_buf.data(),
                                         err_buf.size())};
    if (!draft_model) {
        const std::string msg =
            err_buf[0] != '\0' ? std::string{err_buf.data()} : "failed to load MTP draft model";
        return fail_runtime(msg);
    }

    const auto capacity = resolve_context_capacity(config, lane_count_);
    if (!capacity) {
        return std::unexpected(capacity.error());
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cparams.ctx_other = ctx_.get();
    cparams.n_ctx = ContextCapacity{*ctx_}.total_ctx_tokens();
    cparams.n_batch = config.n_batch > 0U ? config.n_batch : capacity->first;
    cparams.n_ubatch = config.n_ubatch;
    cparams.n_threads = config.n_threads > 0 ? config.n_threads : skippy::physical_core_count();
    cparams.n_threads_batch =
        config.n_threads_batch > 0 ? config.n_threads_batch : cparams.n_threads;
    cparams.n_seq_max = lane_count_;
    cparams.kv_unified = true;
    apply_context_hardware_params(config, cparams);
    if (llama_model_is_recurrent(draft_model.get()) || llama_model_is_hybrid(draft_model.get())) {
        cparams.kv_unified = true;
    }

    StageGraphConfigStorage graph_cfg = build_stage_graph_config(config, *placement);
    graph_cfg.native.n_rs_resident = 0U;
    err_buf.fill('\0');
    std::unique_ptr<struct llama_context, StagedLlamaContextDeleter> draft_ctx{
        llama_init_from_model_stage(draft_model.get(), cparams, &graph_cfg.native, err_buf.data(),
                                    err_buf.size())};
    if (!draft_ctx) {
        const std::string msg =
            err_buf[0] != '\0' ? std::string{err_buf.data()} : "failed to create MTP draft context";
        return fail_runtime(msg);
    }
    const llama_kv_memory_config kv_mem_cfg = make_kv_memory_config(config);
    llama_context_apply_kv_memory_config(draft_ctx.get(), &kv_mem_cfg);
    llama_set_embeddings_nextn(ctx_.get(), true, false);
    llama_context_set_mtp_context(ctx_.get(), draft_ctx.get());
    mtp_model_ = std::move(draft_model);
    mtp_ctx_ = std::move(draft_ctx);
    return {};
}
// NOLINTEND(skippy-no-raw-pointer)

std::expected<StagedSession, StagedFailure> StagedModel::create_session() const {
    if (!is_open() || !lanes_) {
        return fail_invalid("an opened model is required");
    }
    const auto seq_id = lanes_->claim();
    if (!seq_id.has_value()) {
        return fail_staged(state_status(LLAMA_STATE_RUNTIME_ERROR),
                           "no free execution lanes remain on model");
    }
    return StagedSession{ctx_.get(), lanes_, *seq_id};
}

std::optional<llama_activation_boundary_desc>
StagedModel::input_activation_boundary() const noexcept {
    if (!ctx_) return std::nullopt;
    llama_activation_boundary_desc desc{};
    if (!llama_context_get_input_activation_boundary(ctx_.get(), &desc)) return std::nullopt;
    return desc;
}

std::optional<llama_activation_boundary_desc>
StagedModel::output_activation_boundary() const noexcept {
    if (!ctx_) return std::nullopt;
    llama_activation_boundary_desc desc{};
    if (!llama_context_get_output_activation_boundary(ctx_.get(), &desc)) return std::nullopt;
    return desc;
}

std::optional<ModelStateFlags> StagedModel::model_state_flags() const noexcept {
    if (!model_) return std::nullopt;
    return ModelStateFlags{
        .is_recurrent = llama_model_is_recurrent(model_.get()),
        .is_hybrid = llama_model_is_hybrid(model_.get()),
        .is_diffusion = llama_model_is_diffusion(model_.get()),
    };
}

std::optional<std::string> StagedModel::meta_val_str(std::string_view key) const {
    if (!model_ || key.empty() || key.contains('\0')) {
        return std::nullopt;
    }
    const std::string key_str{key};
    std::array<char, 256> small_buf{};
    const std::int32_t len =
        llama_model_meta_val_str(model_.get(), key_str.c_str(), small_buf.data(), small_buf.size());
    const auto needed = skippy::narrow<std::size_t>(len);
    if (!needed) {
        return std::nullopt;
    }
    if (*needed < small_buf.size()) {
        return std::string{small_buf.data(), *needed};
    }
    std::string wide(*needed + 1, '\0');
    const std::int32_t reread =
        llama_model_meta_val_str(model_.get(), key_str.c_str(), wide.data(), wide.size());
    const auto actual = skippy::narrow<std::size_t>(reread);
    if (!actual) {
        return std::nullopt;
    }
    wide.resize(std::min(*needed, *actual));
    return wide;
}

std::expected<ChatTemplateJsonOutput, StagedFailure>
StagedModel::apply_chat_template_json(const ChatTemplateJsonRequest& request) const& noexcept {
    if (!model_) {
        return fail_invalid("an opened model is required");
    }
    return chat_templates_.apply(model_.get(), request);
}

std::expected<std::string, StagedFailure>
StagedModel::parse_chat_response_json(std::string_view generated_text,
                                      std::string_view metadata_json, bool is_partial) noexcept {
    return ChatTemplates::parse(generated_text, metadata_json, is_partial);
}

StagedSession::StagedSession(StagedSession&& other) noexcept
    : ctx_(std::exchange(other.ctx_, nullptr)), lanes_(std::move(other.lanes_)),
      seq_id_(std::exchange(other.seq_id_, -1)), position_(std::exchange(other.position_, 0)),
      external_decode_active_(std::exchange(other.external_decode_active_, false)),
      token_history_(std::move(other.token_history_)) {}

StagedSession::~StagedSession() noexcept {
    if (ctx_ != nullptr && seq_id_ >= 0) {
        if (auto lanes = lanes_.lock()) {
            if (!reset().has_value()) {
                // Best-effort lane reset during destruction; lane still returns to pool below.
            }
            lanes->release(seq_id_);
        }
    }
    ctx_ = nullptr;
    seq_id_ = -1;
}

std::expected<std::uint32_t, StagedFailure>
StagedSession::embed(std::span<const llama_token> tokens, std::span<float> output) {
    if (!is_open()) {
        return fail_invalid("an active session is required");
    }
    if (auto cleared = reset(); !cleared.has_value()) {
        return std::unexpected(cleared.error());
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_model handle owned by parent StagedModel
    const struct llama_model* const model = llama_get_model(ctx_);

    std::vector<skippy::Token> token_ids;
    token_ids.reserve(tokens.size());
    std::ranges::transform(tokens, std::back_inserter(token_ids),
                           [](llama_token token) { return skippy::Token{token}; });

    const auto written = borrowed_session_embed(model, ctx_, seq_id_, token_ids, output);
    if (!written.has_value()) {
        return std::unexpected(to_staged_failure(written.error()));
    }
    const auto narrowed = skippy::narrow<std::uint32_t>(*written);
    if (!narrowed.has_value()) {
        return fail_runtime("embedding width exceeds uint32_t range");
    }
    return *narrowed;
}

std::expected<void, StagedFailure> StagedSession::reset() noexcept {
    if (!is_open()) {
        return fail_invalid("session is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id_);
    if (!valid_seq) {
        return fail_invalid("session sequence id must be non-negative");
    }
    const QuiescedContext quiesced = quiesce(*ctx_);
    if (!quiesced_memory_seq_rm(quiesced, skippy::SequenceTarget::one(*valid_seq),
                                skippy::PositionRange::all())) {
        return fail_runtime("failed to reset execution lane");
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning companion MTP context owned by ctx_
    if (struct llama_context* const mtp_ctx = companion_mtp_context(ctx_);
        mtp_ctx != nullptr && mtp_ctx != ctx_) {
        const QuiescedContext quiesced_mtp = quiesce(*mtp_ctx);
        if (!quiesced_memory_seq_rm(quiesced_mtp, skippy::SequenceTarget::one(*valid_seq),
                                    skippy::PositionRange::all())) {
            return fail_runtime("failed to reset MTP sidecar lane");
        }
    }
    position_ = 0;
    external_decode_active_ = false;
    token_history_.clear();
    return {};
}

std::expected<void, StagedFailure> StagedSession::set_position(std::int32_t n_past) noexcept {
    if (!is_open()) {
        return fail_invalid("session is required");
    }
    if (n_past < 0) {
        return fail_invalid("session position must be non-negative");
    }
    position_ = n_past;
    return {};
}

std::expected<void, StagedFailure> StagedSession::begin_external_decode() noexcept {
    if (!is_open()) {
        return fail_invalid("session is required");
    }
    if (external_decode_active_) {
        return fail_invalid("external decode is already active for this session");
    }
    external_decode_active_ = true;
    return {};
}

std::expected<void, StagedFailure> StagedSession::end_external_decode() noexcept {
    if (!is_open()) {
        return fail_invalid("session is required");
    }
    if (!external_decode_active_) {
        return fail_invalid("external decode is not active for this session");
    }
    external_decode_active_ = false;
    return {};
}

std::expected<void, StagedFailure>
StagedSession::restore_token_history(std::span<const llama_token> tokens) noexcept {
    if (!is_open()) {
        return fail_invalid("session is required");
    }
    if (position_ < 0 || !std::cmp_equal(tokens.size(), position_)) {
        return fail_invalid("token history must match the imported session position");
    }
    try {
        token_history_.assign(tokens.begin(), tokens.end());
        return {};
    } catch (const std::bad_alloc&) {
        return fail_oom(state_status(LLAMA_STATE_RUNTIME_ERROR));
    } catch (const std::exception& err) {
        return fail_runtime(err.what());
    } catch (...) {
        return fail_oom(state_status(LLAMA_STATE_RUNTIME_ERROR));
    }
}

std::uint32_t StagedSession::batch_width() const noexcept {
    if (ctx_ == nullptr) return 0;
    return BatchLimit{*ctx_}.batch();
}

} // namespace skippy::llama
