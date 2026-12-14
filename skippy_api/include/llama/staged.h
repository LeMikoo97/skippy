#ifndef SKIPPY_API_LLAMA_STAGED_H
#define SKIPPY_API_LLAMA_STAGED_H

/// Staged models and sessions over the `llama-stage.h`, `llama-state.h`, and
/// `common/stage-chat.h` C ABIs.
///
/// Ownership:
///   ChatTemplates   move-only RAII owner of `llama_chat_templates_handle*`,
///                   freed via `llama_chat_json_templates_free` (synchronised
///                   internally inside libllama via
///                   `llama_chat_templates_handle::mutex`)
///   StagedModel     move-only RAII owner of primary `llama_model*`, primary
///                   `llama_context*`, optional companion MTP `llama_model*` +
///                   `llama_context*`, `ChatTemplates`, and a heap-pinned atomic
///                   `LanePool` shared via `std::shared_ptr` so moves of
///                   `StagedModel` leave session lane-release handles valid
///   StagedSession   move-only lane lease borrowing its parent `StagedModel`'s
///                   `llama_context*` (`ctx_`), releasing its `seq_id_` back to
///                   `LanePool` via `std::weak_ptr` on destruction; the parent
///                   `StagedModel` must outlive every `StagedSession` created
///                   from it while inference runs
///
/// Threading:
///   `LanePool` allocates/releases sequence IDs lock-free with `std::atomic`;
///   `ChatTemplates::apply` delegates to `llama_chat_json_apply` whose handle
///   synchronizes lazy initialization internally; session execution calls on
///   the same `StagedSession` must be serialized by the caller.

#include "llama-stage.h"
#include "llama-state.h"
#include "llama.h"
#include "model_load_config.h"
#include "skippy/poison.h"
#include "stage_load.h"

namespace skippy::llama {
using StageSpec = StageLoadConfig::Spec;
}
#include "stage_plan.h"
#include "verify_rollback.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

struct llama_chat_templates_handle;

namespace skippy::llama {

/// Why a staged operation failed.
struct StagedFailure {
    /// Native status code (`enum llama_state_status` / `enum llama_chat_json_status`) or 0.
    int status = 0;
    /// The backend's own explanation, when it produced one.
    std::string message;
};

/// Native ABI version reported by `llama_skippy_abi_version()`.
[[nodiscard]] struct llama_skippy_abi_version staged_abi_version() noexcept;

/// Native ABI structural fingerprint reported by `llama_skippy_abi_fingerprint()`.
[[nodiscard]] std::uint64_t staged_abi_fingerprint() noexcept;

// NOLINTBEGIN(skippy-no-raw-pointer): RAII deleters and C ABI pointers at the llama.cpp boundary
struct ChatTemplatesDeleter {
    void operator()(llama_chat_templates_handle* handle) const noexcept;
};

struct StagedLlamaModelDeleter {
    void operator()(llama_model* model) const noexcept;
};

struct StagedLlamaContextDeleter {
    void operator()(llama_context* ctx) const noexcept;
};
// NOLINTEND(skippy-no-raw-pointer)

/// Request parameters for `ChatTemplates::apply` / `StagedModel::apply_chat_template_json`.
struct ChatTemplateJsonRequest {
    std::string_view messages_json;
    std::optional<std::string_view> tools_json;
    std::optional<std::string_view> tool_choice_json;
    bool add_assistant = true;
    std::optional<bool> enable_thinking;
    bool parallel_tool_calls = true;
    std::optional<std::string_view> reasoning_format_name;
    std::optional<std::string_view> chat_template_kwargs_json;
    std::optional<std::string_view> chat_template;
    bool use_jinja = true;
    std::optional<std::string_view> grammar;
    std::optional<std::string_view> json_schema;
    bool skip_chat_parsing = false;
};

/// Rendered prompt and parser metadata JSON returned by `llama_chat_json_apply`.
struct ChatTemplateJsonOutput {
    std::string prompt;
    std::string metadata_json;
};

/// Move-only RAII owner of `llama_chat_templates_handle*`
/// (synchronised internally via libllama's handle mutex).
class ChatTemplates {
public:
    ChatTemplates() noexcept = default;
    ChatTemplates(ChatTemplates&&) noexcept = default;
    ChatTemplates& operator=(ChatTemplates&&) noexcept = default;
    ChatTemplates(const ChatTemplates&) = delete;
    ChatTemplates& operator=(const ChatTemplates&) = delete;
    ~ChatTemplates() noexcept = default;

    [[nodiscard]] static std::expected<ChatTemplates, StagedFailure>
    create(const llama_model*
               model // NOLINT(skippy-no-raw-pointer): borrowed llama_model at creation boundary
           ) noexcept;

    [[nodiscard]] std::expected<ChatTemplateJsonOutput, StagedFailure> apply(
        const llama_model*
            model, // NOLINT(skippy-no-raw-pointer): borrowed llama_model when applying template overrides
        const ChatTemplateJsonRequest& request) & noexcept;
    [[nodiscard]] std::expected<ChatTemplateJsonOutput, StagedFailure>
        apply(const llama_model* /*unused*/
              , // NOLINT(skippy-no-raw-pointer): deleted rvalue overload matching apply() signature
              const ChatTemplateJsonRequest&) &&
        SKIPPY_DELETE("a temporary ChatTemplates cannot apply templates");

    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): distinct chat payload fields (generated_text, metadata_json)
    [[nodiscard]] static std::expected<std::string, StagedFailure>
    parse(std::string_view generated_text, std::string_view metadata_json,
          bool is_partial) noexcept;

    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning C handle accessor
    [[nodiscard]] llama_chat_templates_handle* native() const& noexcept { return handle_.get(); }
    void native() const&& SKIPPY_DELETE("a temporary ChatTemplates cannot hand out its handle");

private:
    explicit ChatTemplates(
        std::unique_ptr<llama_chat_templates_handle, ChatTemplatesDeleter> handle) noexcept
        : handle_(std::move(handle)) {}

    std::unique_ptr<llama_chat_templates_handle, ChatTemplatesDeleter> handle_;
};

static_assert(std::is_nothrow_move_constructible_v<ChatTemplates>);
static_assert(std::is_nothrow_move_assignable_v<ChatTemplates>);
static_assert(std::is_nothrow_destructible_v<ChatTemplates>);
static_assert(!std::is_copy_constructible_v<ChatTemplates>);

/// Full configuration for opening a `StagedModel` or attaching an external MTP draft.
struct StagedOpenConfig {
    std::int32_t stage_index = 0;
    std::int32_t layer_start = 0;
    std::int32_t layer_end = 0;
    std::uint32_t ctx_size = 512;
    std::uint32_t lane_count = 1;
    std::uint32_t n_batch = 512;
    std::uint32_t n_ubatch = 512;
    std::int32_t n_threads = 0;
    std::int32_t n_threads_batch = 0;
    std::int32_t n_gpu_layers = 999;
    std::optional<bool> mmap;
    bool mlock = false;
    bool disable_repack = false;
    bool direct_io = false;
    bool check_tensors = false;
    bool no_host_buffer = false;
    std::int32_t cache_type_k = kDefaultKvCacheType;
    std::int32_t cache_type_v = kDefaultKvCacheType;
    std::int32_t flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    ModelLoadMode load_mode = ModelLoadMode::LayerPackage;
    MtpSourceMode mtp_source = MtpSourceMode::Disabled;
    std::string selected_backend_device;
    std::optional<std::int32_t> main_gpu;
    ModelSplitMode split_mode = ModelSplitMode::Auto;
    std::uint32_t glm_dsa_policy_profile = 0;
    std::uint32_t glm_dsa_policy_flags = 0;
    std::uint32_t glm_dsa_short_prefill_max_tokens = 0;
    std::uint32_t glm_dsa_direct_sparse_decode_max_top_k = 0;
    std::uint64_t glm_dsa_dense_sparse_mask_max_bytes = 0;
    std::uint32_t glm_dsa_compact_flash_min_kv = 0;
    TristateOverride kv_offload = TristateOverride::Auto;
    TristateOverride kv_unified = TristateOverride::Auto;
    TristateOverride swa_full = TristateOverride::Auto;
    std::uint32_t kv_pool_tokens = 0;
    TristateOverride kv_lazy_clear = TristateOverride::Auto;
    TristateOverride kv_release_pages = TristateOverride::Auto;
    TristateOverride kv_row_attention = TristateOverride::Auto;
    TristateOverride op_offload = TristateOverride::Auto;
    LayerRange host_experts{};
    std::uint32_t recurrent_rollback_tokens = 2;
    std::uint32_t n_rs_resident = 0;
    std::string execution_contract;
    std::vector<std::string> resident_identities;
    std::vector<std::string> import_identities;
    std::vector<std::string> import_bindings;
    std::vector<std::string> export_identities;
    std::vector<std::string> export_bindings;
    // NOLINTBEGIN(skippy-no-raw-pointer): optional C progress and runtime-event callbacks forwarded during open()
    llama_progress_callback progress_callback = nullptr;
    void* progress_callback_user_data = nullptr;
    llama_runtime_event_cb runtime_event_callback = nullptr;
    void* runtime_event_user_data = nullptr;
    // NOLINTEND(skippy-no-raw-pointer)

    [[nodiscard]] static StagedOpenConfig from_stage_spec(const StageSpec& spec);
};

/// Lock-free fixed-capacity execution lane pool (`[0, lane_count)` up to 128 lanes).
class StagedLanePool {
public:
    explicit StagedLanePool(std::uint32_t lane_count) noexcept;

    [[nodiscard]] std::optional<llama_seq_id> claim() noexcept;
    void release(llama_seq_id seq_id) noexcept;
    [[nodiscard]] std::uint32_t lane_count() const noexcept { return lane_count_; }

private:
    std::uint32_t lane_count_ = 1;
    std::array<std::atomic<std::uint64_t>, 2> allocated_{};
};

/// Architecture state flags queried from an opened `llama_model`.
struct ModelStateFlags {
    bool is_recurrent = false;
    bool is_hybrid = false;
    bool is_diffusion = false;
};

class StagedSession;

/// Owns one loaded stage (or unsplit) model, shared context, optional MTP draft,
/// and chat templates handle.
class StagedModel {
public:
    StagedModel() noexcept = default;
    StagedModel(StagedModel&&) noexcept = default;
    StagedModel& operator=(StagedModel&&) = delete;
    StagedModel(const StagedModel&) = delete;
    StagedModel& operator=(const StagedModel&) = delete;
    ~StagedModel() noexcept;

    /// Opens `path` as the stage described by `spec`.
    [[nodiscard]] static std::expected<StagedModel, StagedFailure> open(const std::string& path,
                                                                        const StageSpec& spec);

    /// Opens `path` using a full `StagedOpenConfig`.
    [[nodiscard]] static std::expected<StagedModel, StagedFailure>
    open(const std::string& path, const StagedOpenConfig& config);

    /// Opens a split GGUF model from `paths` using a full `StagedOpenConfig`.
    [[nodiscard]] static std::expected<StagedModel, StagedFailure>
    open_from_parts(std::span<const std::string> paths, const StagedOpenConfig& config);

    /// Attaches an external `LLAMA_CONTEXT_TYPE_MTP` draft model + context to this model.
    [[nodiscard]] std::expected<void, StagedFailure>
    attach_mtp_draft_model(const std::string& path, const StagedOpenConfig& config);

    [[nodiscard]] std::expected<StagedSession, StagedFailure> create_session() const;

    [[nodiscard]] std::optional<llama_activation_boundary_desc>
    input_activation_boundary() const noexcept;

    [[nodiscard]] std::optional<llama_activation_boundary_desc>
    output_activation_boundary() const noexcept;

    [[nodiscard]] std::optional<ModelStateFlags> model_state_flags() const noexcept;

    [[nodiscard]] std::optional<std::string> meta_val_str(std::string_view key) const;

    [[nodiscard]] std::expected<ChatTemplateJsonOutput, StagedFailure>
    apply_chat_template_json(const ChatTemplateJsonRequest& request) const& noexcept;
    [[nodiscard]] std::expected<ChatTemplateJsonOutput, StagedFailure>
    apply_chat_template_json(const ChatTemplateJsonRequest&) const&& SKIPPY_DELETE(
        "a temporary StagedModel cannot apply chat templates");

    [[nodiscard]] static std::expected<std::string, StagedFailure>
    parse_chat_response_json(std::string_view generated_text, std::string_view metadata_json,
                             bool is_partial) noexcept;

    [[nodiscard]] LayerRange layers() const noexcept { return layers_; }
    [[nodiscard]] std::uint32_t lane_count() const noexcept { return lane_count_; }
    [[nodiscard]] bool is_open() const noexcept { return model_ != nullptr && ctx_ != nullptr; }

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning native handles owned by StagedModel
    [[nodiscard]] const struct llama_model* llama_model() const& noexcept { return model_.get(); }
    void
    llama_model() const&& SKIPPY_DELETE("a temporary StagedModel cannot hand out its llama_model");

    [[nodiscard]] struct llama_context* llama_context() const& noexcept { return ctx_.get(); }
    void llama_context() const&& SKIPPY_DELETE(
        "a temporary StagedModel cannot hand out its llama_context");
    // NOLINTEND(skippy-no-raw-pointer)

private:
    StagedModel(std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> model,
                std::unique_ptr<struct llama_context, StagedLlamaContextDeleter> ctx,
                std::unique_ptr<struct llama_context, StagedLlamaContextDeleter> mtp_ctx,
                ChatTemplates chat_templates, std::shared_ptr<StagedLanePool> lanes,
                LayerRange layers, std::uint32_t lane_count) noexcept
        : model_(std::move(model)), ctx_(std::move(ctx)), mtp_ctx_(std::move(mtp_ctx)),
          chat_templates_(std::move(chat_templates)), lanes_(std::move(lanes)), layers_(layers),
          lane_count_(lane_count) {}

    [[nodiscard]] static std::expected<StagedModel, StagedFailure> finish_open(
        std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> model,
        const StagedOpenConfig& config, std::optional<LayerRange> host_placement,
        // NOLINTNEXTLINE(skippy-no-raw-pointer): internal opaque StagedOpenEventScope* during open
        void* event_scope_opaque = nullptr);

    std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> model_;
    std::unique_ptr<struct llama_context, StagedLlamaContextDeleter> ctx_;
    std::unique_ptr<struct llama_model, StagedLlamaModelDeleter> mtp_model_;
    std::unique_ptr<struct llama_context, StagedLlamaContextDeleter> mtp_ctx_;
    // Synchronised internally via libllama's handle mutex across shared model reads.
    mutable ChatTemplates chat_templates_;
    // Shared with StagedSession (via weak_ptr) so moving StagedModel keeps the
    // atomic lane pool address stable for in-flight sessions.
    std::shared_ptr<StagedLanePool> lanes_;
    LayerRange layers_{};
    std::uint32_t lane_count_ = 1;
};

static_assert(std::is_nothrow_move_constructible_v<StagedModel>);
static_assert(std::is_nothrow_destructible_v<StagedModel>);

/// Owns one execution lane lease (`seq_id`) on a `StagedModel`'s `llama_context`.
class StagedSession {
public:
    StagedSession() noexcept = default;
    StagedSession(StagedSession&& other) noexcept;
    StagedSession& operator=(StagedSession&&) = delete;
    StagedSession(const StagedSession&) = delete;
    StagedSession& operator=(const StagedSession&) = delete;
    ~StagedSession() noexcept;

    /// Embeds `tokens` into `output`, which must hold `dimensions` values.
    [[nodiscard]] std::expected<std::uint32_t, StagedFailure>
    embed(std::span<const llama_token> tokens, std::span<float> output);

    /// Clears recorded tokens and KV state so the session can be re-fed from
    /// position zero.
    [[nodiscard]] std::expected<void, StagedFailure> reset() noexcept;

    [[nodiscard]] std::int32_t position() const noexcept { return position_; }
    [[nodiscard]] std::expected<void, StagedFailure> set_position(std::int32_t n_past) noexcept;
    [[nodiscard]] std::int32_t sequence_id() const noexcept { return seq_id_; }
    [[nodiscard]] std::expected<void, StagedFailure> begin_external_decode() noexcept;
    [[nodiscard]] std::expected<void, StagedFailure> end_external_decode() noexcept;
    [[nodiscard]] std::expected<void, StagedFailure>
    restore_token_history(std::span<const llama_token> tokens) noexcept;

    [[nodiscard]] std::uint32_t batch_width() const noexcept;
    [[nodiscard]] bool is_open() const noexcept { return ctx_ != nullptr && seq_id_ >= 0; }

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context owned by parent StagedModel
    [[nodiscard]] struct llama_context* llama_context() const& noexcept { return ctx_; }
    void llama_context() const&& SKIPPY_DELETE(
        "a temporary StagedSession cannot hand out its llama_context");
    // NOLINTEND(skippy-no-raw-pointer)

private:
    friend class StagedModel;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context owned by parent StagedModel
    StagedSession(struct llama_context* ctx, std::weak_ptr<StagedLanePool> lanes,
                  llama_seq_id seq_id) noexcept
        : ctx_(ctx), lanes_(std::move(lanes)), seq_id_(seq_id) {}

    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context owned by parent StagedModel
    struct llama_context* ctx_ = nullptr;
    std::weak_ptr<StagedLanePool> lanes_;
    llama_seq_id seq_id_ = -1;
    std::int32_t position_ = 0;
    bool external_decode_active_ = false;
    std::vector<llama_token> token_history_;
};

static_assert(std::is_nothrow_move_constructible_v<StagedSession>);
static_assert(std::is_nothrow_destructible_v<StagedSession>);

/// Converts a planned loader config into an owning spec. The verify-rollback
/// policy is a required caller input: it is a parameter so that omitting it
/// at a spec birth site (tools, benchmarks, bridge lanes) is a compile error,
/// not an open-time refusal.
[[nodiscard]] StageSpec own(const StageLoadConfig& config, VerifyRollback verify_rollback);

} // namespace skippy::llama

#endif // SKIPPY_API_LLAMA_STAGED_H
