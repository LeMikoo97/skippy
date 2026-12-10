#include "llama/staged.h"

#include "host_experts.h"
#include "llama/batch_limit.h"
#include "llama/workloads.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <iterator>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

/// Owns the native error until the call's scope ends, so no path leaks it —
/// not even the message copy in `check` throwing `std::bad_alloc`.
struct ErrorSlot {
    skippy_error* raw = nullptr; // NOLINT(skippy-no-raw-pointer): owning cell for the ABI's error

    ErrorSlot() = default;
    ErrorSlot(const ErrorSlot&) = delete;
    ErrorSlot& operator=(const ErrorSlot&) = delete;

    ~ErrorSlot() {
        if (raw != nullptr) skippy_error_free(raw);
    }
};

/// Turns a native status into our failure type, copying the error's message
/// before the slot frees it. The copy may throw; the slot still releases.
std::expected<void, StagedFailure> check(enum skippy_status status, ErrorSlot& error) {
    if (status == SKIPPY_STATUS_OK) return {};
    StagedFailure failure{
        .status = static_cast<int>(status), // bounded by: skippy_status enumerators are 0..7
        .message = {},
    };
    if (error.raw != nullptr && error.raw->message != nullptr) failure.message = error.raw->message;
    return std::unexpected(std::move(failure));
}

[[nodiscard]] constexpr enum skippy_status
to_skippy_status(BorrowedWorkloadErrorCode code) noexcept {
    switch (code) {
    case BorrowedWorkloadErrorCode::InvalidArgument: return SKIPPY_STATUS_INVALID_ARGUMENT;
    case BorrowedWorkloadErrorCode::Unsupported: return SKIPPY_STATUS_UNSUPPORTED;
    case BorrowedWorkloadErrorCode::ModelError: return SKIPPY_STATUS_MODEL_ERROR;
    case BorrowedWorkloadErrorCode::RuntimeError: return SKIPPY_STATUS_RUNTIME_ERROR;
    case BorrowedWorkloadErrorCode::BufferTooSmall: return SKIPPY_STATUS_BUFFER_TOO_SMALL;
    }
    return SKIPPY_STATUS_RUNTIME_ERROR;
}

[[nodiscard]] StagedFailure to_staged_failure(const BorrowedWorkloadFailure& failure) {
    return StagedFailure{
        .status = static_cast<int>(
            to_skippy_status(failure.code)), // bounded by: skippy_status enumerators are 0..7
        .message = failure.message,
    };
}

} // namespace

StageSpec own(const StageLoadConfig& config, VerifyRollback verify_rollback) {
    StageSpec spec;
    spec.stage_index = config.stage_index;
    spec.verify_rollback = verify_rollback;
    spec.layers = config.layers;
    spec.execution_contract.assign(config.execution_contract);
    spec.resident_identities.reserve(config.resident_identities.size());
    for (const std::string_view value : config.resident_identities) {
        spec.resident_identities.emplace_back(value);
    }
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

// NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
void StagedModelDeleter::operator()(skippy_model* model) const noexcept {
    if (model == nullptr) return;
    ErrorSlot error;
    skippy_model_free(model, &error.raw);
}

std::expected<StagedModel, StagedFailure> StagedModel::open(const std::string& path,
                                                            const StageSpec& spec) {
    // Verify rollback is a required input, never a default: the caller that
    // knows the speculative plan states none() or in_place(n). Checked first
    // so an omitted policy is refused before any file is touched.
    const auto verify_rollback = verify_rollback_tokens_of(spec.verify_rollback);
    if (!verify_rollback) {
        return std::unexpected(StagedFailure{
            .status = static_cast<int>(SKIPPY_STATUS_INVALID_ARGUMENT),
            .message = verify_rollback.error(),
        });
    }

    std::vector<const char*> residents;
    residents.reserve(spec.resident_identities.size());
    for (const std::string& value : spec.resident_identities)
        residents.push_back(value.c_str());

    std::vector<const char*> imports;
    imports.reserve(spec.import_identities.size());
    for (const std::string& value : spec.import_identities)
        imports.push_back(value.c_str());
    std::vector<const char*> import_bindings;
    import_bindings.reserve(spec.import_bindings.size());
    for (const std::string& value : spec.import_bindings)
        import_bindings.push_back(value.c_str());
    std::vector<const char*> exports;
    exports.reserve(spec.export_identities.size());
    for (const std::string& value : spec.export_identities)
        exports.push_back(value.c_str());
    std::vector<const char*> export_bindings;
    export_bindings.reserve(spec.export_bindings.size());
    for (const std::string& value : spec.export_bindings)
        export_bindings.push_back(value.c_str());

    // The native loader silently drops a placement range that fails its
    // guards, so the facade validates first and refuses to forward one —
    // a caller bug must not look like a decision to keep experts on the
    // accelerator.
    const auto placement = skippy::host_expert_placement(spec.host_experts);
    if (!placement) {
        return std::unexpected(StagedFailure{
            .status = static_cast<int>(SKIPPY_STATUS_INVALID_ARGUMENT),
            .message = std::string(skippy::describe(placement.error())),
        });
    }

    auto config = skippy_runtime_config_default();
    config.stage_index = spec.stage_index;
    config.layer_start = spec.layers.start;
    config.layer_end = spec.layers.end;
    if (placement->has_value()) {
        config.host_expert_layer_start = (*placement)->start;
        config.host_expert_layer_end = (*placement)->end;
    }
    config.recurrent_rollback_tokens = *verify_rollback;
    config.ctx_size = 512;
    config.n_batch = 512;
    config.n_ubatch = 512;
    config.n_gpu_layers = 999;
    config.load_mode = SKIPPY_LOAD_MODE_LAYER_PACKAGE;
    config.execution_contract = spec.execution_contract.c_str();
    config.resident_tensor_names = residents.data();
    config.resident_tensor_name_count = residents.size();
    config.activation_import_identities = imports.empty() ? nullptr : imports.data();
    config.activation_import_identity_count = imports.size();
    config.activation_import_bindings = import_bindings.empty() ? nullptr : import_bindings.data();
    config.activation_export_identities = exports.empty() ? nullptr : exports.data();
    config.activation_export_identity_count = exports.size();
    config.activation_export_bindings = export_bindings.empty() ? nullptr : export_bindings.data();

    ErrorSlot error;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): the ABI returns the handle through an out-parameter; the unique_ptr on the next statement owns it from there
    skippy_model* model = nullptr;
    const skippy_status status = skippy_model_open(path.c_str(), &config, &model, &error.raw);
    std::unique_ptr<skippy_model, StagedModelDeleter> owned{model};
    if (auto ok = check(status, error); !ok.has_value()) return std::unexpected(ok.error());
    return StagedModel{std::move(owned), spec.layers};
}

std::expected<StagedSession, StagedFailure> StagedModel::create_session() const {
    ErrorSlot error;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): the ABI returns the handle through an out-parameter; the unique_ptr on the next statement owns it from there
    skippy_session* session = nullptr;
    const skippy_status status = skippy_session_create(model_.get(), &session, &error.raw);
    std::unique_ptr<skippy_session, StagedSessionDeleter> owned{session};
    if (auto ok = check(status, error); !ok.has_value()) return std::unexpected(ok.error());
    return StagedSession{std::move(owned)};
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
void StagedSessionDeleter::operator()(skippy_session* session) const noexcept {
    if (session == nullptr) return;
    ErrorSlot error;
    skippy_session_free(session, &error.raw);
}

std::expected<std::uint32_t, StagedFailure>
StagedSession::embed(std::span<const llama_token> tokens, std::span<float> output) {
    if (session_ == nullptr) {
        return std::unexpected(StagedFailure{
            .status = static_cast<int>(SKIPPY_STATUS_INVALID_ARGUMENT),
            .message = "an active session is required",
        });
    }
    if (auto cleared = reset(); !cleared.has_value()) {
        return std::unexpected(cleared.error());
    }
    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed llama.cpp handles exposed by skippy_session for workloads
    llama_context* const ctx = skippy_session_llama_context(session_.get());
    const llama_model* const model = ctx != nullptr ? llama_get_model(ctx) : nullptr;
    // NOLINTEND(skippy-no-raw-pointer)
    const llama_seq_id seq_id = skippy_session_sequence_id(session_.get());

    std::vector<skippy::Token> token_ids;
    token_ids.reserve(tokens.size());
    std::ranges::transform(tokens, std::back_inserter(token_ids),
                           [](llama_token token) { return skippy::Token{token}; });

    const auto written = borrowed_session_embed(model, ctx, seq_id, token_ids, output);
    if (!written.has_value()) {
        return std::unexpected(to_staged_failure(written.error()));
    }
    const auto narrowed = skippy::narrow<std::uint32_t>(*written);
    if (!narrowed.has_value()) {
        return std::unexpected(StagedFailure{
            .status = static_cast<int>(SKIPPY_STATUS_MODEL_ERROR),
            .message = "embedding width exceeds uint32_t range",
        });
    }
    return *narrowed;
}

std::expected<void, StagedFailure> StagedSession::reset() {
    ErrorSlot error;
    return check(skippy_session_reset(session_.get(), &error.raw), error);
}

std::uint32_t StagedSession::batch_width() const noexcept {
    if (session_ == nullptr) return 0;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle exposed by skippy_session
    const llama_context* const ctx = skippy_session_llama_context(session_.get());
    return ctx != nullptr ? BatchLimit{*ctx}.batch() : 0;
}

} // namespace skippy::llama
