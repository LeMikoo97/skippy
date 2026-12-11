#include "llama/stage_chain.h"

#include "llama-stage.h"
#include "llama/backend.h"
#include "llama/stage_execution.h"
#include "llama/stage_planner.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {} // namespace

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
    std::expected<void, StagedFailure> open_status{};
    (void)std::ranges::any_of(lease->configs(), [&](const StageLoadConfig& config) {
        // Chain validation opens exactly what a plain native load would, so
        // it carries the native default policy instead of none.
        StageSpec spec = own(config, VerifyRollback::native_default());
        auto model = StagedModel::open(path, spec);
        if (!model) {
            open_status = std::unexpected(model.error());
            return true;
        }
        auto session = model->create_session();
        if (!session) {
            open_status = std::unexpected(session.error());
            return true;
        }
        chain.stages_.push_back(Stage{
            .model = std::move(*model),
            .session = std::move(*session),
            .out = {},
        });
        return false;
    });
    if (!open_status) {
        return std::unexpected(open_status.error());
    }
    return chain;
}

std::expected<void, StagedFailure> StageChain::run_stage(std::size_t index,
                                                         std::span<const llama_token> tokens,
                                                         const PreparedExport* input,
                                                         std::size_t hint) {
    Stage& stage = stages_[index];
    if (stage.session.native() == nullptr || stage.model.native() == nullptr) {
        return std::unexpected(
            StagedFailure{.status = 0, .message = "stage session or model is uninitialized"});
    }
    if (tokens.empty()) {
        return std::unexpected(
            StagedFailure{.status = 0, .message = "stage run requires at least one token"});
    }

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama.cpp handles extracted from active stage
    llama_context* const ctx = skippy_session_llama_context(stage.session.native());
    const llama_model* const model = skippy_model_llama_model(stage.model.native());
    // NOLINTEND(skippy-no-raw-pointer)
    if (ctx == nullptr || model == nullptr) {
        return std::unexpected(
            StagedFailure{.status = 0, .message = "stage llama context or model is unavailable"});
    }
    const std::int32_t seq_id = skippy_session_sequence_id(stage.session.native());
    const std::int32_t n_past = skippy_session_position(stage.session.native());
    const auto token_count_i32 = skippy::narrow<std::int32_t>(tokens.size());
    const auto token_count_u32 = skippy::narrow<std::uint32_t>(tokens.size());
    if (seq_id < 0 || n_past < 0 || !token_count_i32.has_value() || !token_count_u32.has_value() ||
        *token_count_i32 > std::numeric_limits<std::int32_t>::max() - n_past) {
        return std::unexpected(
            StagedFailure{.status = 0, .message = "stage token count or position is invalid"});
    }

    const auto pos_per_embd = PosPerEmbedding::from_model(model);
    if (!pos_per_embd.has_value()) {
        return std::unexpected(
            StagedFailure{.status = 0, .message = "stage position dimensions are unavailable"});
    }

    std::vector<skippy::Token> typed_tokens;
    typed_tokens.reserve(tokens.size());
    std::ranges::transform(tokens, std::back_inserter(typed_tokens),
                           [](llama_token tok) noexcept { return skippy::Token{tok}; });

    NativeBatchScratch scratch;
    if (const auto prep = scratch.prepare_single(NativeBatchScratch::SingleBatchSpec{
            .tokens = typed_tokens,
            .positions = {},
            .pos_per_embd = *pos_per_embd,
            .sequence_id = skippy::SequenceId{seq_id},
            .session_n_past = n_past,
            .request_logits = false,
            .logits_all = false,
        });
        !prep.has_value()) {
        return std::unexpected(StagedFailure{.status = 0, .message = prep.error().message});
    }

    const StageDecodeInputs decode_inputs{
        .input_frame = input == nullptr ? nullptr : &input->desc,
        .input_payload = input == nullptr ? nullptr : input->written().data(),
        .mtp_tokens = {},
        .mtp_embeddings = {},
        .glm_dsa_phase_hint = 1,
    };
    if (const auto decoded =
            decode_stage_checked(ctx, scratch.native_batch(), decode_inputs, tokens.size());
        !decoded.has_value()) {
        return std::unexpected(StagedFailure{.status = 0, .message = decoded.error().message});
    }
    llama_synchronize(ctx);

    skippy_error* error = nullptr;
    const auto pos_status =
        skippy_session_set_position(stage.session.native(), n_past + *token_count_i32, &error);
    if (pos_status != SKIPPY_STATUS_OK) {
        StagedFailure failure{.status = static_cast<int>(pos_status), .message = {}};
        if (error != nullptr) {
            if (error->message != nullptr) failure.message = error->message;
            skippy_error_free(error);
        }
        return std::unexpected(failure);
    }

    (void)stage.out.reserve(hint);
    skippy::ActivationIdentity frontier_id = skippy::ActivationIdentity::zero();
    skippy_activation_boundary_desc boundary{};
    if (skippy_model_output_activation_boundary(stage.model.native(), &boundary)) {
        if (const auto parsed = skippy::ActivationIdentity::from_bytes(boundary.frontier_identity);
            parsed.has_value()) {
            frontier_id = *parsed;
        }
    }
    const auto stage_index_i32 = skippy::narrow<std::int32_t>(index);
    const ActivationFrameReadoutSpec readout_spec{
        .producer_stage_index = stage_index_i32.value_or(-1),
        .layer_range = stage.model.layers(),
        .token_count = *token_count_u32,
        .sequence_count = 1U,
        .frontier_identity = frontier_id,
    };
    if (const auto exported = read_context_activation_frame_into(ctx, readout_spec, stage.out);
        !exported.has_value()) {
        return std::unexpected(StagedFailure{.status = 0, .message = exported.error().message});
    }
    return {};
}

std::optional<StagedFailure> StageChain::reset() {
    std::optional<StagedFailure> failure;
    (void)std::ranges::any_of(stages_, [&](Stage& stage) {
        skippy_error* error = nullptr;
        const auto status = skippy_session_reset(stage.session.native(), &error);
        if (status != SKIPPY_STATUS_OK) {
            StagedFailure err{.status = static_cast<int>(status), .message = {}};
            if (error != nullptr) {
                if (error->message != nullptr) err.message = error->message;
                skippy_error_free(error);
            }
            failure = std::move(err);
            return true;
        }
        return false;
    });
    return failure;
}

} // namespace skippy::llama
