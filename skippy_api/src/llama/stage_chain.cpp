#include "llama/stage_chain.h"

#include "llama/backend.h"
#include "llama/stage_planner.h"

#include <cstddef>
#include <utility>

namespace skippy::llama {
namespace {

struct ErrorSlot {
    skippy_error* raw = nullptr; // NOLINT(skippy-no-raw-pointer): owning cell for the ABI's error

    ErrorSlot() = default;
    ErrorSlot(const ErrorSlot&) = delete;
    ErrorSlot& operator=(const ErrorSlot&) = delete;

    ~ErrorSlot() {
        if (raw != nullptr) skippy_error_free(raw);
    }
};

StagedFailure failure_from(enum skippy_status status, ErrorSlot& error) {
    const int code = static_cast<int>(status); // bounded by skippy_status (0..7)
    StagedFailure failure{.status = code, .message = {}};
    if (error.raw != nullptr && error.raw->message != nullptr) failure.message = error.raw->message;
    return failure;
}

} // namespace

std::expected<StageChain, StagedFailure> StageChain::open(const std::string& path,
                                                          std::span<const LayerRange> ranges) {
    auto lease = LlamaBackend{}.plan_model_stages(path, ranges);
    if (!lease) {
        return std::unexpected(StagedFailure{.status = 0, .message = lease.error().message});
    }
    // The lease pins the plans the configs borrow from, so it outlives the
    // temporary backend that produced them.

    StageChain chain;
    chain.stages_.reserve(lease->configs().size());
    for (const StageLoadConfig& config : lease->configs()) {
        auto model = StagedModel::open(path, own(config));
        if (!model) return std::unexpected(model.error());
        auto session = model->create_session();
        if (!session) return std::unexpected(session.error());
        chain.stages_.push_back(Stage{
            .model = std::move(*model),
            .session = std::move(*session),
            .out = {},
        });
    }
    return chain;
}

std::expected<void, StagedFailure> StageChain::run_stage(std::size_t index,
                                                         std::span<const llama_token> tokens,
                                                         std::optional<std::size_t> input_stage,
                                                         std::size_t hint) {
    Stage& stage = stages_[index];
    skippy_activation_desc input_desc{};
    if (input_stage.has_value()) input_desc = stages_[*input_stage].out.desc;

    auto buffer = stage.out.reserve(hint);
    std::size_t needed = 0;
    for ([[maybe_unused]] const int attempt : std::views::iota(0, 3)) {
        ErrorSlot error;
        const auto status = skippy_prefill_chunk_frame(
            stage.session.native(), tokens.data(), tokens.size(),
            input_stage.has_value() ? &input_desc : nullptr,
            input_stage.has_value() ? stages_[*input_stage].out.written().data() : nullptr,
            &stage.out.desc, buffer.data(), buffer.size(), &needed, &error.raw);
        if (status == SKIPPY_STATUS_OK) {
            stage.out.set_written(needed);
            return {};
        }
        StagedFailure failure = failure_from(status, error);
        if (status != SKIPPY_STATUS_BUFFER_TOO_SMALL || needed == 0) {
            return std::unexpected(std::move(failure));
        }
        buffer = stage.out.reserve(needed);
    }
    return std::unexpected(
        StagedFailure{.status = 0, .message = "activation frame sizing did not converge"});
}

std::expected<void, StagedFailure> StageChain::reset() {
    for (Stage& stage : stages_) {
        ErrorSlot error;
        const auto status = skippy_session_reset(stage.session.native(), &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return std::unexpected(failure_from(status, error));
        }
    }
    return {};
}

} // namespace skippy::llama
