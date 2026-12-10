#ifndef SKIPPY_API_LLAMA_STAGED_H
#define SKIPPY_API_LLAMA_STAGED_H

/// Staged models: a slice of a model, opened through the skippy ABI.
///
/// This is a second model type, not a flag on the plain one. A plain `Model`
/// wraps `llama_model*` and decodes on a `llama_context*`; a staged model
/// wraps `skippy_model*` and runs workloads on a `skippy_session*`. They share
/// no ownership rules, so keeping them apart keeps both honest.
///
/// Ownership: `StagedModel` owns its `skippy_model` and `StagedSession` its
/// `skippy_session`, each through a `unique_ptr` whose deleter releases the
/// handle through the ABI and frees any error the ABI reports. A session borrows
/// its model, so it is released first.

#include "stage_load.h"

namespace skippy::llama {
using StageSpec = StageLoadConfig::Spec;
}
#include "stage_plan.h"

#include "skippy.h"

#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace skippy::llama {

/// Why a staged operation failed.
struct StagedFailure {
    /// Status the native call returned.
    int status = 0;
    /// The backend's own explanation, when it produced one.
    std::string message;
};

class StagedSession;

/// Releases a staged model through the ABI. A failed release has no caller
/// left to report to; the error the ABI returns is freed either way.
struct StagedModelDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
    void operator()(skippy_model* model) const noexcept;
};

/// Releases a staged session through the ABI, as `StagedModelDeleter` does.
struct StagedSessionDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
    void operator()(skippy_session* session) const noexcept;
};

/// Owns one stage of a model.
class StagedModel {
public:
    StagedModel() = default;
    StagedModel(StagedModel&&) noexcept = default;
    StagedModel& operator=(StagedModel&&) = delete;
    StagedModel(const StagedModel&) = delete;
    StagedModel& operator=(const StagedModel&) = delete;

    /// Opens `path` as the stage described by `spec`.
    [[nodiscard]] static std::expected<StagedModel, StagedFailure> open(const std::string& path,
                                                                        const StageSpec& spec);

    [[nodiscard]] std::expected<StagedSession, StagedFailure> create_session() const;

    [[nodiscard]] LayerRange layers() const noexcept { return layers_; }
    [[nodiscard]] skippy_model* native() const noexcept { return model_.get(); }

private:
    StagedModel(std::unique_ptr<skippy_model, StagedModelDeleter> model, LayerRange layers) noexcept
        : model_(std::move(model)), layers_(layers) {}

    std::unique_ptr<skippy_model, StagedModelDeleter> model_;
    LayerRange layers_{};
};

// Pins (TYPE-RULES.md §3.4): an owner moves without throwing and releases
// without failing.
static_assert(std::is_nothrow_move_constructible_v<StagedModel>);
static_assert(std::is_nothrow_destructible_v<StagedModel>);

/// Owns one session on a stage.
class StagedSession {
public:
    StagedSession() = default;
    StagedSession(StagedSession&&) noexcept = default;
    StagedSession& operator=(StagedSession&&) = delete;
    StagedSession(const StagedSession&) = delete;
    StagedSession& operator=(const StagedSession&) = delete;

    /// Embeds `tokens` into `output`, which must hold `dimensions` values.
    [[nodiscard]] std::expected<std::uint32_t, StagedFailure>
    embed(std::span<const llama_token> tokens, std::span<float> output);

    /// Clears recorded tokens and KV state so the session can be re-fed from
    /// position zero.
    [[nodiscard]] std::expected<void, StagedFailure> reset();

    [[nodiscard]] std::uint32_t batch_width() const noexcept;

    [[nodiscard]] skippy_session* native() const noexcept { return session_.get(); }

private:
    friend class StagedModel;
    explicit StagedSession(std::unique_ptr<skippy_session, StagedSessionDeleter> session) noexcept
        : session_(std::move(session)) {}

    std::unique_ptr<skippy_session, StagedSessionDeleter> session_;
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
