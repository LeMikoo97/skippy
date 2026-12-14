#include "llama/stage_execution.h"

#include "llama/batch_limit.h"
#include "llama/context_capacity.h"
#include "llama/mtp.h"
#include "mtp_draft.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <expected>
#include <iterator>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

[[nodiscard]] std::unexpected<NativeExecutionFailure>
fail_with(NativeExecutionError code, std::string_view message,
          std::expected<void, skippy::StageExecutionError> plan_status = {}) noexcept {
    try {
        return std::unexpected(NativeExecutionFailure{
            .code = code,
            .message = std::string{message},
            .plan_status = plan_status,
        });
    } catch (...) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    }
}

[[nodiscard]] std::unexpected<NativeExecutionFailure>
fail_from_exception(NativeExecutionError code, std::string_view fallback,
                    const std::exception& err) noexcept {
    try {
        std::string_view msg = fallback;
        // NOLINTNEXTLINE(skippy-no-raw-pointer): std::exception::what() returns a C-string ABI pointer
        if (const char* const what = err.what(); what != nullptr) msg = what;
        return std::unexpected(NativeExecutionFailure{
            .code = code,
            .message = std::string{msg},
            .plan_status = {},
        });
    } catch (...) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    }
}

[[nodiscard]] constexpr std::string_view
describe_plan_error(skippy::StageExecutionError err) noexcept {
    switch (err) {
    case skippy::StageExecutionError::MissingExecutionContract:
        return "stage execution contract is missing";
    case skippy::StageExecutionError::UnsupportedContractVersion:
        return "stage execution contract version is unsupported";
    case skippy::StageExecutionError::ContractStageRangeMismatch:
        return "stage execution contract layer range mismatches stage";
    case skippy::StageExecutionError::EmptyParameterName:
        return "stage execution contract contains an empty parameter name";
    case skippy::StageExecutionError::ParametersNotSortedOrUnique:
        return "stage execution contract parameters must be sorted and unique";
    case skippy::StageExecutionError::InvalidAuxiliaryOffset:
        return "stage execution contract auxiliary profile offsets must be dense";
    case skippy::StageExecutionError::MissingAuxiliaryProfile:
        return "stage execution contract lacks the requested auxiliary profile";
    case skippy::StageExecutionError::MissingEmbeddingProfile:
        return "stage execution contract lacks the decoder embedding profile";
    case skippy::StageExecutionError::ResidentSetMismatch:
        return "stage resident tensors do not match the admitted execution contract";
    case skippy::StageExecutionError::RealizedDependencyMismatch:
        return "realized graph dependencies do not match the admitted execution contract";
    case skippy::StageExecutionError::EmptyRequestBatch: return "execution request batch is empty";
    case skippy::StageExecutionError::EmptyTokenInput: return "token input must not be empty";
    case skippy::StageExecutionError::TokenCountOverflow:
        return "token count exceeds execution limits";
    case skippy::StageExecutionError::ZeroPosDimensions:
        return "model position dimensions per embedding must be positive";
    case skippy::StageExecutionError::InvalidStageRole:
        return "stage role cannot execute the requested token-only batch";
    case skippy::StageExecutionError::ActivationInputRequired:
        return "non-source filtered stage requires an activation frame input";
    case skippy::StageExecutionError::DuplicateLaneSession:
        return "batched execution requires unique session handles";
    case skippy::StageExecutionError::MismatchedContextOrStage:
        return "batch item context or stage model id mismatches target";
    case skippy::StageExecutionError::InvalidPositionSideband:
        return "position sideband length does not match token_count * pos_per_embd";
    case skippy::StageExecutionError::PositionOverflow:
        return "session position exceeds 32-bit range";
    case skippy::StageExecutionError::OutputCapacityTooSmall:
        return "output buffer capacity is smaller than required";
    case skippy::StageExecutionError::CausalReadoutUnsupported:
        return "model does not support causal token-probability readouts";
    case skippy::StageExecutionError::ReadoutConflictsWithSampling:
        return "causal readout and last-token sampling are mutually exclusive";
    case skippy::StageExecutionError::InvalidReadoutRequest:
        return "causal readout token selection is empty or exceeds bound";
    case skippy::StageExecutionError::ReadoutTokenOutOfVocabulary:
        return "causal readout token is outside model vocabulary";
    case skippy::StageExecutionError::ExportBatchRequiresUnifiedKv:
        return "batched activation exports require a unified KV cache";
    case skippy::StageExecutionError::ExportBatchDisallowedForRecurrentOrHybrid:
        return "recurrent and hybrid stages cannot batch activation exports";
    case skippy::StageExecutionError::ExportBatchExceedsUbatch:
        return "exporting iteration batch exceeds native microbatch capacity";
    case skippy::StageExecutionError::IncompatibleBatchFrontier:
        return "batched activation frontier descriptors are incompatible";
    case skippy::StageExecutionError::InvalidTokenAxis:
        return "activation export has an invalid token axis";
    case skippy::StageExecutionError::ExportTensorShapeMismatch:
        return "live export tensor shape does not match activation descriptor";
    case skippy::StageExecutionError::InvalidActivationLayout:
        return "activation frame layout validation failed";
    }
    return "stage execution plan rejected";
}

[[nodiscard]] constexpr std::string_view
describe_session_state_error(skippy::SessionStateError err) noexcept {
    switch (err) {
    case skippy::SessionStateError::NegativePosition: return "session position cannot be negative";
    case skippy::SessionStateError::PositionOverflow:
        return "session position exceeds 32-bit range";
    case skippy::SessionStateError::PositionExceedsHistory:
        return "session position exceeds recorded token history";
    case skippy::SessionStateError::HistoryLengthMismatch:
        return "restored token history length mismatches session position";
    case skippy::SessionStateError::ResetRequired:
        return "session requires reset before further execution";
    }
    return "session state transition failed";
}

[[nodiscard]] constexpr std::string_view describe_logprob_error(skippy::LogprobError err) noexcept {
    switch (err) {
    case skippy::LogprobError::EmptyLogits: return "logits row is unavailable for logprobs";
    case skippy::LogprobError::TokenOutOfRange: return "sampled token is outside logits row";
    case skippy::LogprobError::TopCountTooLarge: return "requested top_logprobs exceeds maximum";
    case skippy::LogprobError::NonFiniteLogits:
        return "logits row contains non-finite values or is fully masked";
    }
    return "logprobs computation failed";
}

[[nodiscard]] constexpr std::string_view describe_signal_error(skippy::SignalError err) noexcept {
    switch (err) {
    case skippy::SignalError::EmptyLogits: return "logits row is unavailable for signal";
    case skippy::SignalError::NonFiniteLogits:
        return "logits row contains non-finite values or is fully masked";
    case skippy::SignalError::ZeroWindowSize: return "signal window size must be non-zero";
    case skippy::SignalError::EmptyHistory: return "signal history is empty";
    }
    return "token signal computation failed";
}

[[nodiscard]] std::unexpected<NativeExecutionFailure>
fail_plan(NativeExecutionError code, skippy::StageExecutionError err) noexcept {
    return fail_with(code, describe_plan_error(err), std::unexpected(err));
}

[[nodiscard]] constexpr std::optional<std::int32_t>
session_n_past_i32(const skippy::SessionState& state) noexcept {
    return skippy::narrow<std::int32_t>(state.position().as_size());
}

[[nodiscard]] constexpr llama_token to_native_token(skippy::Token token) noexcept {
    return static_cast<llama_token>(token);
}

[[nodiscard]] constexpr llama_seq_id to_native_seq(skippy::SequenceId seq_id) noexcept {
    return static_cast<llama_seq_id>(seq_id);
}

[[nodiscard]] constexpr std::int32_t glm_dsa_phase_hint_for(skippy::SingleStepKind kind) noexcept {
    switch (kind) {
    case skippy::SingleStepKind::Prefill: return 1;
    case skippy::SingleStepKind::Decode: return 2;
    case skippy::SingleStepKind::Verify: return 3;
    }
    return 0;
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context and ChatSampler handles validated at boundary
[[nodiscard]] std::expected<void, NativeExecutionFailure>
retire_backend_sampler_if_attached(llama_context* ctx, skippy::SequenceId seq_id,
                                   ChatSampler* sampler) noexcept {
    if (sampler == nullptr || !sampler->backend_enabled()) return {};
    try {
        const auto retired = sampler->retire_from_context(*ctx, to_native_seq(seq_id));
        if (!retired.has_value()) {
            return fail_with(NativeExecutionError::SamplingFailed, retired.error().message);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::SamplingFailed,
                                   "failed to retire backend sampler", err);
    } catch (...) {
        return fail_with(NativeExecutionError::SamplingFailed, "failed to retire backend sampler");
    }
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
validate_sequence_bounds(const NativeStageCapabilities& caps, skippy::SequenceId seq_id) noexcept {
    const std::int32_t raw_seq = to_native_seq(seq_id);
    if (raw_seq < 0 || std::cmp_greater_equal(raw_seq, caps.n_seq_max)) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "sequence id is negative or exceeds context sequence capacity");
    }
    return {};
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
run_checked_decode(llama_context* ctx, llama_batch batch, std::size_t token_count,
                   const StageDecodeInputs& inputs = {}) noexcept {
    return decode_stage_checked(ctx, batch, inputs, token_count);
}

struct SampleSlotTarget {
    const llama_model* model = nullptr;
    const llama_vocab* vocab = nullptr;
    llama_context* ctx = nullptr;
    std::size_t request_index = 0;
    NativeBatchRow row{NativeBatchRow::zero()};
    std::optional<skippy::TopLogprobCount> top_logprobs = std::nullopt;
    bool record_signal = false;
    skippy::SessionState* session_state = nullptr;
    ChatSampler* sampler = nullptr;
};

[[nodiscard]] const llama_vocab* model_vocab(const llama_model* model) noexcept {
    return llama_model_get_vocab(model);
}
// NOLINTEND(skippy-no-raw-pointer)

struct SampleSlotValue {
    skippy::Token predicted_token{0};
    std::optional<skippy::TokenLogprobs> logprobs = std::nullopt;
    std::optional<skippy::TokenSignal> signal = std::nullopt;
};

using SampleSlotOutcome = std::expected<SampleSlotValue, NativeExecutionFailure>;

[[nodiscard]] SampleSlotOutcome execute_sample_slot(const SampleSlotTarget& slot) noexcept {
    try {
        SampleSlotValue value{};
        const std::size_t draw_index = slot.session_state->token_history().size();
        const auto sampled =
            slot.sampler->sample_ith(*slot.vocab, *slot.ctx, slot.row.as_i32(), draw_index);
        if (!sampled.has_value()) {
            return fail_with(NativeExecutionError::SamplingFailed, sampled.error().message);
        }
        value.predicted_token = *sampled;

        if (slot.top_logprobs.has_value()) {
            const auto lp = skippy::llama::compute_context_token_logprobs(
                slot.model, slot.ctx, slot.row.as_i32(), *sampled, *slot.top_logprobs);
            if (!lp.has_value()) {
                return fail_with(NativeExecutionError::LogprobsFailed,
                                 describe_logprob_error(lp.error()));
            }
            slot.session_state->record_token_logprobs(*lp);
            value.logprobs = *lp;
        }

        if (slot.record_signal) {
            const auto sig = skippy::llama::compute_context_token_signal(slot.model, slot.ctx,
                                                                         slot.row.as_i32());
            if (!sig.has_value()) {
                return fail_with(NativeExecutionError::SignalFailed,
                                 describe_signal_error(sig.error()));
            }
            slot.session_state->record_token_signal(*sig);
            value.signal = *sig;
        }
        return value;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::SamplingFailed, "sampling slot threw",
                                   err);
    } catch (...) {
        return fail_with(NativeExecutionError::SamplingFailed, "sampling slot failed");
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): RAII wrapper around C ABI thread-local reader token
class ScopedOutputReader {
public:
    explicit ScopedOutputReader(const llama_context& ctx) noexcept
        : previous_(llama_output_reader_enter(&ctx)) {}
    ~ScopedOutputReader() noexcept { llama_output_reader_leave(previous_); }

    ScopedOutputReader(const ScopedOutputReader&) = delete;
    ScopedOutputReader& operator=(const ScopedOutputReader&) = delete;
    ScopedOutputReader(ScopedOutputReader&&) = delete;
    ScopedOutputReader& operator=(ScopedOutputReader&&) = delete;

private:
    const llama_context* previous_ = nullptr;
};
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<std::vector<SampleSlotValue>, NativeExecutionFailure>
sample_slots_across_executor(std::span<const SampleSlotTarget> targets,
                             SampleThreadCap thread_cap) noexcept {
    try {
        std::vector<SampleSlotValue> values;
        if (targets.empty()) return values;
        std::vector<SampleSlotOutcome> outcomes(targets.size(),
                                                SampleSlotOutcome{SampleSlotValue{}});

        std::vector<std::size_t> order(targets.size());
        std::ranges::copy(std::views::iota(std::size_t{0}, targets.size()), order.begin());

        // Samplers attached to the backend context may call `retire_from_context`
        // (mutating `ctx`) when `llama_get_sampled_token_ith` is empty, so run them
        // sequentially before synchronised parallel CPU sampling.
        const auto concurrent_it =
            std::ranges::stable_partition(order, [&](std::size_t slot_idx) noexcept {
                return targets[slot_idx].sampler->backend_enabled();
            });

        std::ranges::for_each(order.begin(), concurrent_it.begin(), [&](std::size_t slot_idx) {
            outcomes[slot_idx] = execute_sample_slot(targets[slot_idx]);
        });

        const std::span<const std::size_t> concurrent_slots{concurrent_it.begin(),
                                                            concurrent_it.end()};
        if (concurrent_slots.size() < 2U || thread_cap.is_inline()) {
            std::ranges::for_each(concurrent_slots, [&](std::size_t slot_idx) {
                const ScopedOutputReader output_reader{*targets[slot_idx].ctx};
                outcomes[slot_idx] = execute_sample_slot(targets[slot_idx]);
            });
        } else {
            skippy::with_sample_executor(
                thread_cap.raw(), [&](const skippy::SampleExecutor& executor) {
                    executor.run(concurrent_slots.size(),
                                 [&](std::size_t offset, bool /*on_helper*/) {
                                     const std::size_t slot_idx = concurrent_slots[offset];
                                     const ScopedOutputReader output_reader{*targets[slot_idx].ctx};
                                     outcomes[slot_idx] = execute_sample_slot(targets[slot_idx]);
                                 });
                });
        }

        const auto failed = std::ranges::find_if(
            outcomes, [](const SampleSlotOutcome& item) noexcept { return !item.has_value(); });
        if (failed != outcomes.end()) {
            return std::unexpected(std::move(failed->error()));
        }

        values.reserve(outcomes.size());
        std::ranges::transform(outcomes, std::back_inserter(values),
                               [](const SampleSlotOutcome& item) noexcept { return *item; });
        return values;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::SamplingFailed,
                                   "concurrent batch sampling failed", err);
    } catch (...) {
        return fail_with(NativeExecutionError::SamplingFailed, "concurrent batch sampling failed");
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context and ggml_tensor handles
[[nodiscard]] std::expected<void, NativeExecutionFailure>
execute_readout_row(llama_context* ctx, NativeBatchRow row, std::size_t vocab_size,
                    std::span<const skippy::Token> selected, std::span<float> out_scores) noexcept {
    if (out_scores.size() < selected.size()) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "causal readout output buffer is smaller than requested token count");
    }
    const float* const logits = llama_get_logits_ith(ctx, row.as_i32());
    if (logits == nullptr) {
        return fail_with(NativeExecutionError::ReadoutFailed,
                         "causal readout logits row is unavailable");
    }
    if (!skippy::detail::selected_log_probabilities(std::span<const float>{logits, vocab_size},
                                                    selected, out_scores)) {
        return fail_with(NativeExecutionError::ReadoutFailed,
                         "causal readout rejected non-finite or out-of-range logits");
    }
    return {};
}

[[nodiscard]] std::expected<skippy::ExportTensorGeometry, NativeExecutionFailure>
export_geometry_from_tensor(const ggml_tensor* tensor) noexcept {
    if (tensor == nullptr) {
        return fail_with(NativeExecutionError::InvalidArgument, "export tensor must not be null");
    }
    const ggml_backend_buffer_t buffer =
        tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == nullptr || tensor->data == nullptr) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "export tensor is not allocated in a ggml backend buffer");
    }
    const auto ggml_type_u32 = skippy::narrow<std::uint32_t>(std::to_underlying(tensor->type));
    const auto block_size = skippy::narrow<std::uint64_t>(ggml_blck_size(tensor->type));
    const auto type_bytes = skippy::narrow<std::uint64_t>(ggml_type_size(tensor->type));
    if (!ggml_type_u32.has_value() || !block_size.has_value() || !type_bytes.has_value()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "export tensor ggml type metadata is invalid");
    }
    const auto block_spec =
        skippy::ActivationBlockSpec::make(*ggml_type_u32, *block_size, *type_bytes);
    if (!block_spec.has_value()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "export tensor block geometry is invalid");
    }
    skippy::ExportTensorGeometry geometry{
        .block_spec = *block_spec,
        .dimensions = {},
        .byte_strides = {},
    };
    std::expected<void, NativeExecutionFailure> stride_ok{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, skippy::kMaxActivationDims), [&](std::size_t dim) {
            geometry.dimensions[dim] = tensor->ne[dim];
            const auto stride = skippy::narrow<std::uint64_t>(tensor->nb[dim]);
            if (!stride.has_value()) {
                stride_ok = fail_with(NativeExecutionError::ExportCopyFailed,
                                      "export tensor stride cannot be negative");
                return true;
            }
            geometry.byte_strides[dim] = *stride;
            return false;
        });
    if (!stride_ok.has_value()) return std::unexpected(std::move(stride_ok).error());
    return geometry;
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<void, NativeExecutionFailure>
validate_step_batch_capacity(const NativeStageCapabilities& caps,
                             const skippy::SingleStepPlan& plan) noexcept {
    if (plan.token_count.count() > std::size_t{caps.n_batch}) {
        return fail_with(NativeExecutionError::BatchCapacityExceeded,
                         "token count exceeds context n_batch");
    }
    if (plan.emits_activation_frame && plan.token_count.count() > std::size_t{caps.n_ubatch}) {
        return fail_with(NativeExecutionError::BatchCapacityExceeded,
                         "exporting step token count exceeds context n_ubatch");
    }
    return {};
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
validate_batch_items_preconditions(const NativeStageCapabilities& caps,
                                   const BatchExecutionTarget& target,
                                   std::span<const NativeIterationItem> items) noexcept {
    if (items.empty()) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::EmptyRequestBatch);
    }
    try {
        std::unordered_set<const skippy::SessionState*> seen_states;
        std::unordered_set<const ChatSampler*> seen_samplers;
        seen_states.reserve(items.size());
        seen_samplers.reserve(items.size());

        std::expected<void, NativeExecutionFailure> status{};
        (void)std::ranges::find_if(items, [&](const NativeIterationItem& item) {
            if (item.session_state == nullptr) {
                status = fail_with(NativeExecutionError::InvalidArgument,
                                   "batch iteration item requires a non-null SessionState");
                return true;
            }
            if (!seen_states.insert(item.session_state).second) {
                status = fail_with(NativeExecutionError::InvalidArgument,
                                   "batch iteration items must reference distinct SessionStates");
                return true;
            }
            if (item.session_state->reset_required()) {
                status = fail_with(NativeExecutionError::ResetRequired,
                                   "session requires reset before further execution");
                return true;
            }
            if (const auto seq_ok = validate_sequence_bounds(caps, item.sequence_id);
                !seq_ok.has_value()) {
                status = seq_ok;
                return true;
            }
            if (item.sampler != nullptr && !seen_samplers.insert(item.sampler).second) {
                status = fail_with(NativeExecutionError::InvalidArgument,
                                   "batch iteration items must reference distinct ChatSamplers");
                return true;
            }
            if (item.sample_last && target.role.is_terminal_stage && item.sampler == nullptr) {
                status = fail_with(NativeExecutionError::InvalidArgument,
                                   "sampled iteration item requires a non-null ChatSampler");
                return true;
            }
            if (item.readout.has_value() &&
                item.readout_scores.size() < item.readout->token_ids.size()) {
                status =
                    fail_with(NativeExecutionError::InvalidArgument,
                              "causal readout output buffer is smaller than requested token count");
                return true;
            }
            if (item.tokens.size() >
                    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
                !skippy::detail::session_position_fits(item.session_state->position().as_size(),
                                                       item.tokens.size())) {
                status = fail_plan(NativeExecutionError::PlanRejected,
                                   skippy::StageExecutionError::PositionOverflow);
                return true;
            }
            return false;
        });
        return status;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::InvalidArgument,
                                   "failed to validate iteration batch items", err);
    } catch (...) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "failed to validate iteration batch items");
    }
}

[[nodiscard]] std::expected<skippy::BatchIterationPlan, NativeExecutionFailure>
build_iteration_plan(const NativeStageCapabilities& caps, const BatchExecutionTarget& target,
                     std::span<const NativeIterationItem> items) noexcept {
    try {
        const skippy::BatchStageEnvironment env{
            .role = target.role,
            .context_id = target.context_id,
            .stage_model_id = target.stage_model_id,
            .n_pos_per_embd = caps.pos_per_embd.as_i32(),
            .n_ubatch = std::size_t{caps.n_ubatch},
            .kv_unified = target.kv_unified,
            .is_recurrent_or_hybrid = caps.is_recurrent_or_hybrid,
            .readout_capabilities = caps.readout,
            .input_boundary = target.input_boundary,
            .output_boundary = target.output_boundary,
        };

        std::vector<skippy::BatchIterationItem> plan_items;
        plan_items.reserve(items.size());
        std::size_t sampled_capacity = 0;
        std::ranges::for_each(items, [&](const NativeIterationItem& item) {
            std::optional<skippy::CausalReadoutSpec> readout_spec = item.readout;
            if (readout_spec.has_value()) {
                readout_spec->output_capacity =
                    std::min(readout_spec->output_capacity, item.readout_scores.size());
            }
            if (item.sample_last && target.role.is_terminal_stage) {
                ++sampled_capacity;
            }
            const std::int32_t session_n_past = session_n_past_i32(*item.session_state).value_or(0);
            plan_items.push_back(skippy::BatchIterationItem{
                .session_handle_id = item.session_handle_id,
                .context_id = item.context_id,
                .stage_model_id = item.stage_model_id,
                .sequence_id = item.sequence_id,
                .session_n_past = session_n_past,
                .token_ids = item.tokens,
                .positions = item.positions,
                .sample_last = item.sample_last,
                .sampling_backend_enabled =
                    item.sampler != nullptr && item.sampler->backend_enabled(),
                .readout = readout_spec,
                .input_desc = item.input_desc,
                .input_payload = item.input_payload,
                .output_plan = item.output_plan,
            });
        });

        auto planned = skippy::plan_batch_iteration(skippy::BatchIterationRequest{
            .env = env,
            .items = plan_items,
            .sampled_output_capacity = sampled_capacity,
        });
        if (!planned.has_value()) {
            return fail_plan(NativeExecutionError::PlanRejected, planned.error());
        }
        return std::move(*planned);
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::PlanRejected,
                                   "failed to plan batch iteration", err);
    } catch (...) {
        return fail_with(NativeExecutionError::PlanRejected, "failed to plan batch iteration");
    }
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
retire_samplers_before_batch_decode(const BatchExecutionTarget& target,
                                    std::span<const NativeIterationItem> items,
                                    const skippy::BatchIterationPlan& plan) noexcept {
    std::expected<void, NativeExecutionFailure> status{};
    (void)std::ranges::find_if(plan.retire_backend_sampling_indices(), [&](std::size_t req_idx) {
        const NativeIterationItem& item = items[req_idx];
        status = retire_backend_sampler_if_attached(target.ctx, item.sequence_id, item.sampler);
        return !status.has_value();
    });
    if (!status.has_value()) return std::unexpected(std::move(status).error());

    (void)std::ranges::find_if(plan.sampled_request_indices(), [&](std::size_t req_idx) {
        const NativeIterationItem& item = items[req_idx];
        if (!item.top_logprobs.has_value() && !item.record_signal) return false;
        status = retire_backend_sampler_if_attached(target.ctx, item.sequence_id, item.sampler);
        return !status.has_value();
    });
    return status;
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
record_batch_decoded_items(std::span<const NativeIterationItem> items) noexcept {
    try {
        std::expected<void, NativeExecutionFailure> status{};
        (void)std::ranges::find_if(items, [&](const NativeIterationItem& item) {
            const auto rec = item.session_state->record_decoded_tokens(item.tokens);
            if (!rec.has_value()) {
                status = fail_with(NativeExecutionError::InvalidArgument,
                                   describe_session_state_error(rec.error()));
                return true;
            }
            if (item.sampler != nullptr) {
                item.sampler->mark_row_valid();
                item.sampler->accept_pending(item.session_state->token_history());
            }
            return false;
        });
        return status;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::DecodeFailed,
                                   "failed to record decoded tokens in session state", err);
    } catch (...) {
        return fail_with(NativeExecutionError::DecodeFailed,
                         "failed to record decoded tokens in session state");
    }
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
run_batch_readouts(const BatchExecutionTarget& target, const NativeStageCapabilities& caps,
                   std::span<const NativeIterationItem> items,
                   const skippy::BatchIterationPlan& plan,
                   std::vector<std::optional<skippy::TokenSignal>>& signals) noexcept {
    const auto vocab_size = skippy::narrow<std::size_t>(caps.readout.vocabulary_size);
    if (!vocab_size.has_value()) {
        return fail_with(NativeExecutionError::ReadoutFailed,
                         "model vocabulary size is unavailable for readout");
    }

    const std::span<const std::size_t> req_indices = plan.readout_request_indices();
    const std::span<const std::int32_t> batch_rows = plan.readout_batch_rows();
    std::expected<void, NativeExecutionFailure> status{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, req_indices.size()), [&](std::size_t slot) {
            const std::size_t req_idx = req_indices[slot];
            const NativeIterationItem& item = items[req_idx];
            const auto row = NativeBatchRow::make(batch_rows[slot]);
            if (!row.has_value()) {
                status = fail_with(NativeExecutionError::ReadoutFailed,
                                   "readout batch row index is negative");
                return true;
            }
            status = execute_readout_row(target.ctx, *row, *vocab_size, item.readout->token_ids,
                                         item.readout_scores);
            if (!status.has_value()) return true;

            if (item.record_signal) {
                const auto sig = skippy::llama::compute_context_token_signal(
                    target.model, target.ctx, row->as_i32());
                if (!sig.has_value()) {
                    status = fail_with(NativeExecutionError::SignalFailed,
                                       describe_signal_error(sig.error()));
                    return true;
                }
                item.session_state->record_token_signal(*sig);
                signals[req_idx] = *sig;
            }
            return false;
        });
    return status;
}

} // namespace

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model handle
std::expected<PosPerEmbedding, NativeExecutionError>
PosPerEmbedding::from_model(const llama_model* model) noexcept {
    if (model == nullptr) {
        return std::unexpected(NativeExecutionError::InvalidArgument);
    }
    const std::int32_t dims = llama_model_n_pos_per_embd(model);
    if (dims <= 0) {
        return std::unexpected(NativeExecutionError::InvalidArgument);
    }
    return PosPerEmbedding{dims};
}
// NOLINTEND(skippy-no-raw-pointer)

NativeBatchScratch::NativeBatchScratch(NativeBatchScratch&& other) noexcept
    : tokens_(std::move(other.tokens_)), positions_(std::move(other.positions_)),
      n_seq_id_(std::move(other.n_seq_id_)), seq_values_(std::move(other.seq_values_)),
      seq_id_ptrs_(std::move(other.seq_id_ptrs_)), logits_flags_(std::move(other.logits_flags_)),
      token_count_(std::exchange(other.token_count_, 0U)) {
    other.seq_id_ptrs_.clear();
}

NativeBatchScratch& NativeBatchScratch::operator=(NativeBatchScratch&& other) noexcept {
    if (this == &other) return *this;
    tokens_ = std::move(other.tokens_);
    positions_ = std::move(other.positions_);
    n_seq_id_ = std::move(other.n_seq_id_);
    seq_values_ = std::move(other.seq_values_);
    seq_id_ptrs_ = std::move(other.seq_id_ptrs_);
    logits_flags_ = std::move(other.logits_flags_);
    token_count_ = std::exchange(other.token_count_, 0U);
    other.seq_id_ptrs_.clear();
    return *this;
}

std::expected<void, NativeExecutionFailure>
NativeBatchScratch::prepare_single(const SingleBatchSpec& spec) noexcept {
    const auto n_tokens = skippy::narrow<std::int32_t>(spec.tokens.size());
    if (spec.tokens.empty() || !n_tokens.has_value()) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "single-step batch requires a positive 32-bit token count");
    }
    const std::size_t count = spec.tokens.size();
    const std::optional<std::size_t> total_pos =
        skippy::checked_mul<std::size_t>(count, spec.pos_per_embd.as_size());
    if (!total_pos.has_value()) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::PositionOverflow);
    }
    if (!spec.positions.empty() && spec.positions.size() != *total_pos) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::InvalidPositionSideband);
    }
    if (spec.positions.empty() &&
        (spec.session_n_past < 0 ||
         (*n_tokens - 1) > std::numeric_limits<std::int32_t>::max() - spec.session_n_past)) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::PositionOverflow);
    }

    try {
        tokens_.resize(count);
        positions_.resize(*total_pos);
        n_seq_id_.assign(count, 1);
        seq_values_.assign(count, to_native_seq(spec.sequence_id));
        seq_id_ptrs_.resize(count);
        logits_flags_.assign(count, 0);

        std::ranges::transform(spec.tokens, tokens_.begin(), to_native_token);
        // NOLINTBEGIN(skippy-no-raw-pointer): llama_batch::seq_id requires array of llama_seq_id*
        std::ranges::for_each(
            std::views::iota(std::size_t{0}, count), [&](std::size_t idx) noexcept {
                seq_id_ptrs_[idx] = &seq_values_[idx];
                if (spec.logits_all || (spec.request_logits && idx + 1U == count)) {
                    logits_flags_[idx] = 1;
                }
            });
        // NOLINTEND(skippy-no-raw-pointer)

        if (!spec.positions.empty()) {
            std::ranges::transform(spec.positions, positions_.begin(),
                                   [](std::int32_t pos) noexcept { return llama_pos{pos}; });
        } else {
            const std::size_t pos_dims = spec.pos_per_embd.as_size();
            const std::span<llama_pos> pos_span{positions_};
            std::ranges::for_each(
                std::views::iota(std::size_t{0}, pos_dims), [&](std::size_t axis) noexcept {
                    const std::span<llama_pos> axis_chunk = pos_span.subspan(axis * count, count);
                    if (axis == 3U) {
                        std::ranges::fill(axis_chunk, llama_pos{0});
                    } else {
                        std::ranges::iota(axis_chunk, spec.session_n_past);
                    }
                });
        }
        token_count_ = count;
        return {};
    } catch (const std::bad_alloc&) {
        token_count_ = 0;
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        token_count_ = 0;
        return fail_from_exception(NativeExecutionError::InvalidArgument,
                                   "failed to prepare single batch", err);
    } catch (...) {
        token_count_ = 0;
        return fail_with(NativeExecutionError::InvalidArgument, "failed to prepare single batch");
    }
}

std::expected<void, NativeExecutionFailure>
NativeBatchScratch::prepare_legacy_batch(const skippy::LegacyDecodeBatchPlan& plan) noexcept {
    const std::size_t count = plan.request_count();
    if (count == 0U || !skippy::narrow<std::int32_t>(count).has_value() ||
        plan.positions().size() != count || plan.sequence_ids().size() != count) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "legacy decode batch plan is empty or malformed");
    }

    try {
        tokens_.resize(count);
        positions_.resize(count);
        n_seq_id_.assign(count, 1);
        seq_values_.resize(count);
        seq_id_ptrs_.resize(count);
        logits_flags_.assign(count, 1);

        std::ranges::transform(plan.tokens(), tokens_.begin(), to_native_token);
        std::ranges::transform(plan.positions(), positions_.begin(),
                               [](std::int32_t pos) noexcept { return llama_pos{pos}; });
        std::ranges::transform(plan.sequence_ids(), seq_values_.begin(), to_native_seq);
        // NOLINTBEGIN(skippy-no-raw-pointer): llama_batch::seq_id requires array of llama_seq_id*
        std::ranges::for_each(
            std::views::iota(std::size_t{0}, count),
            [&](std::size_t idx) noexcept { seq_id_ptrs_[idx] = &seq_values_[idx]; });
        // NOLINTEND(skippy-no-raw-pointer)

        token_count_ = count;
        return {};
    } catch (const std::bad_alloc&) {
        token_count_ = 0;
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        token_count_ = 0;
        return fail_from_exception(NativeExecutionError::InvalidArgument,
                                   "failed to prepare legacy decode batch", err);
    } catch (...) {
        token_count_ = 0;
        return fail_with(NativeExecutionError::InvalidArgument,
                         "failed to prepare legacy decode batch");
    }
}

std::expected<void, NativeExecutionFailure>
NativeBatchScratch::prepare_iteration(const skippy::BatchIterationPlan& plan) noexcept {
    const std::size_t count = plan.total_tokens();
    if (count == 0U || !skippy::narrow<std::int32_t>(count).has_value() ||
        plan.flat_tokens().size() != count || plan.flat_sequence_ids().size() != count ||
        plan.flat_logits_flags().size() != count || plan.flat_positions().size() < count) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "iteration batch plan is empty or malformed");
    }

    try {
        tokens_.resize(count);
        positions_.resize(plan.flat_positions().size());
        n_seq_id_.assign(count, 1);
        seq_values_.resize(count);
        seq_id_ptrs_.resize(count);
        logits_flags_.resize(count);

        std::ranges::transform(plan.flat_tokens(), tokens_.begin(), to_native_token);
        std::ranges::transform(plan.flat_positions(), positions_.begin(),
                               [](std::int32_t pos) noexcept { return llama_pos{pos}; });
        std::ranges::transform(plan.flat_sequence_ids(), seq_values_.begin(), to_native_seq);
        std::ranges::transform(plan.flat_logits_flags(), logits_flags_.begin(),
                               [](std::uint8_t flag) noexcept {
                                   return flag != 0U ? std::int8_t{1} : std::int8_t{0};
                               });
        // NOLINTBEGIN(skippy-no-raw-pointer): llama_batch::seq_id requires array of llama_seq_id*
        std::ranges::for_each(
            std::views::iota(std::size_t{0}, count),
            [&](std::size_t idx) noexcept { seq_id_ptrs_[idx] = &seq_values_[idx]; });
        // NOLINTEND(skippy-no-raw-pointer)

        token_count_ = count;
        return {};
    } catch (const std::bad_alloc&) {
        token_count_ = 0;
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        token_count_ = 0;
        return fail_from_exception(NativeExecutionError::InvalidArgument,
                                   "failed to prepare iteration batch", err);
    } catch (...) {
        token_count_ = 0;
        return fail_with(NativeExecutionError::InvalidArgument,
                         "failed to prepare iteration batch");
    }
}

llama_batch NativeBatchScratch::native_batch() & noexcept {
    const auto n_tokens = skippy::narrow<std::int32_t>(token_count_).value_or(0);
    if (n_tokens <= 0 || tokens_.size() < token_count_ || positions_.size() < token_count_ ||
        n_seq_id_.size() < token_count_ || seq_id_ptrs_.size() < token_count_ ||
        logits_flags_.size() < token_count_) {
        return llama_batch{
            .n_tokens = 0,
            .token = nullptr,
            .embd = nullptr,
            .pos = nullptr,
            .n_seq_id = nullptr,
            .seq_id = nullptr,
            .logits = nullptr,
        };
    }
    return llama_batch{
        .n_tokens = n_tokens,
        .token = tokens_.data(),
        .embd = nullptr,
        .pos = positions_.data(),
        .n_seq_id = n_seq_id_.data(),
        .seq_id = seq_id_ptrs_.data(),
        .logits = logits_flags_.data(),
    };
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context handles
std::expected<NativeStageCapabilities, NativeExecutionFailure>
inspect_stage_capabilities(const llama_model* model, const llama_context* ctx) noexcept {
    if (model == nullptr || ctx == nullptr) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "model and context handles are required");
    }
    const auto pos_dims = PosPerEmbedding::from_model(model);
    if (!pos_dims.has_value()) {
        return fail_with(pos_dims.error(), "failed to read position dimensions from model");
    }

    const BatchLimit limits{*ctx};
    const ContextCapacity capacity{*ctx};
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    const std::int32_t vocab_size = vocab != nullptr ? llama_vocab_n_tokens(vocab) : 0;

    return NativeStageCapabilities{
        .pos_per_embd = *pos_dims,
        .n_batch = limits.batch(),
        .n_ubatch = limits.ubatch(),
        .n_seq_max = capacity.sequences().value,
        .is_recurrent_or_hybrid = llama_model_is_recurrent(model) || llama_model_is_hybrid(model),
        .readout =
            skippy::CausalReadoutCapabilities{
                .has_decoder = llama_model_has_decoder(model),
                .has_encoder = llama_model_has_encoder(model),
                .has_causal_attention = llama_model_has_causal_attn(model),
                .is_diffusion = llama_model_is_diffusion(model),
                .vocabulary_size = vocab_size,
            },
    };
}

std::expected<skippy::BatchStageEnvironment, NativeExecutionFailure>
build_batch_stage_environment(const llama_model* model, const llama_context* ctx,
                              const NativeStageEnvironmentSpec& spec) noexcept {
    auto caps = inspect_stage_capabilities(model, ctx);
    if (!caps.has_value()) return std::unexpected(std::move(caps).error());

    return skippy::BatchStageEnvironment{
        .role = spec.role,
        .context_id = spec.context_id,
        .stage_model_id = spec.stage_model_id,
        .n_pos_per_embd = caps->pos_per_embd.as_i32(),
        .n_ubatch = std::size_t{caps->n_ubatch},
        .kv_unified = spec.kv_unified,
        .is_recurrent_or_hybrid = caps->is_recurrent_or_hybrid,
        .readout_capabilities = caps->readout,
        .input_boundary = spec.input_boundary,
        .output_boundary = spec.output_boundary,
    };
}
// NOLINTEND(skippy-no-raw-pointer)

std::expected<void, NativeExecutionFailure>
validate_stage_contract(const skippy::ExecutionDependencyCheckInputs& inputs) noexcept {
    try {
        const auto valid = skippy::validate_execution_dependencies(inputs);
        if (!valid.has_value()) {
            return fail_plan(NativeExecutionError::ContractValidationFailed, valid.error());
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::ContractValidationFailed,
                                   "stage execution contract check threw", err);
    } catch (...) {
        return fail_with(NativeExecutionError::ContractValidationFailed,
                         "stage execution contract check failed");
    }
}

namespace {

[[nodiscard]] std::expected<void, NativeExecutionFailure>
validate_single_step_preconditions(const SingleStepExecutionContext& target,
                                   const NativeStageCapabilities& caps,
                                   const skippy::SessionState& session_state) noexcept {
    if (session_state.reset_required()) {
        return fail_with(NativeExecutionError::ResetRequired,
                         "session requires reset before further execution");
    }
    if (auto seq_ok = validate_sequence_bounds(caps, target.sequence_id); !seq_ok.has_value()) {
        return std::unexpected(std::move(seq_ok).error());
    }
    if (!target.contract.has_value()) return {};

    auto contract_ok = validate_stage_contract(skippy::ExecutionDependencyCheckInputs{
        .stage_range = target.role.stage_range,
        .contract = target.contract,
        .profile = target.profile,
        .resident_tensor_names = target.resident_tensor_names,
        .realized_parameters = target.realized_parameters,
    });
    if (!contract_ok.has_value()) return std::unexpected(std::move(contract_ok).error());
    return {};
}

[[nodiscard]] std::expected<skippy::SingleStepPlan, NativeExecutionFailure>
plan_and_check_single_step(const SingleStepExecutionContext& target,
                           const SingleStepExecutionRequest& request,
                           const skippy::SessionState& session_state,
                           const NativeStageCapabilities& caps) noexcept {
    const std::optional<std::int32_t> n_past = session_n_past_i32(session_state);
    if (!n_past.has_value()) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::PositionOverflow);
    }

    std::optional<skippy::SingleStepPlan> planned_opt;
    try {
        auto planned = skippy::plan_single_step(skippy::SingleStepRequest{
            .role = target.role,
            .kind = request.kind,
            .token_count = request.tokens.size(),
            .session_n_past = *n_past,
            .n_pos_per_embd = caps.pos_per_embd.as_i32(),
            .has_positions = !request.positions.empty(),
            .position_count = request.positions.size(),
            .request_logits = request.request_logits,
            .want_predicted_token = request.want_predicted_token,
            .output_token_capacity = request.tokens.size(),
            .requested_mtp_draft_tokens = request.requested_mtp_draft_tokens,
            .activation_input = request.activation_input,
            .activation_output = request.activation_output,
        });
        if (!planned.has_value()) {
            return fail_plan(NativeExecutionError::PlanRejected, planned.error());
        }
        planned_opt.emplace(std::move(*planned));
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::PlanRejected,
                                   "failed to plan single execution step", err);
    } catch (...) {
        return fail_with(NativeExecutionError::PlanRejected,
                         "failed to plan single execution step");
    }

    const skippy::SingleStepPlan& planned = *planned_opt;
    if (!skippy::detail::session_position_fits(session_state.position().as_size(),
                                               planned.token_count.count())) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::PositionOverflow);
    }
    if (auto cap_ok = validate_step_batch_capacity(caps, planned); !cap_ok.has_value()) {
        return std::unexpected(std::move(cap_ok).error());
    }
    if (planned.sample_output_token && request.sampler == nullptr) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "a ChatSampler is required when sampling an output token");
    }
    return std::move(*planned_opt);
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
prepare_single_step_samplers(const SingleStepExecutionContext& target,
                             const SingleStepExecutionRequest& request) noexcept {
    if (request.sampler == nullptr) return {};
    if (request.kind == skippy::SingleStepKind::Verify) {
        if (auto ret =
                retire_backend_sampler_if_attached(target.ctx, target.sequence_id, request.sampler);
            !ret.has_value()) {
            return std::unexpected(std::move(ret).error());
        }
        request.sampler->mark_verifying();
        return {};
    }
    if ((request.top_logprobs.has_value() || request.record_signal) &&
        request.sampler->backend_enabled()) {
        return retire_backend_sampler_if_attached(target.ctx, target.sequence_id, request.sampler);
    }
    return {};
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
record_single_step_decoded(const SingleStepExecutionRequest& request,
                           skippy::SessionState& session_state) noexcept {
    try {
        const auto rec = session_state.record_decoded_tokens(request.tokens);
        if (!rec.has_value()) {
            return fail_with(NativeExecutionError::InvalidArgument,
                             describe_session_state_error(rec.error()));
        }
        if (request.sampler != nullptr) {
            request.sampler->mark_row_valid();
            request.sampler->accept_pending(session_state.token_history());
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::DecodeFailed,
                                   "failed to record decoded tokens in session state", err);
    } catch (...) {
        return fail_with(NativeExecutionError::DecodeFailed,
                         "failed to record decoded tokens in session state");
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_vocab handle for single-step completion
[[nodiscard]] std::expected<SingleStepExecutionResult, NativeExecutionFailure>
finalize_single_step_outputs(const SingleStepExecutionContext& target,
                             const SingleStepExecutionRequest& request,
                             skippy::SingleStepPlan planned, const llama_vocab* vocab,
                             NativeBatchRow last_row,
                             skippy::SessionState& session_state) noexcept {
    SingleStepExecutionResult::State result_state{
        .plan = std::move(planned),
        .predicted_token = std::nullopt,
        .logprobs = std::nullopt,
        .signal = std::nullopt,
        .output_frame = std::nullopt,
        .output_payload = {},
    };

    if (result_state.plan.sample_output_token) {
        SampleSlotOutcome sampled = execute_sample_slot(SampleSlotTarget{
            .model = target.model,
            .vocab = vocab,
            .ctx = target.ctx,
            .request_index = 0U,
            .row = last_row,
            .top_logprobs = request.top_logprobs,
            .record_signal = request.record_signal,
            .session_state = &session_state,
            .sampler = request.sampler,
        });
        if (!sampled.has_value()) {
            return std::unexpected(std::move(sampled).error());
        }
        result_state.predicted_token = sampled->predicted_token;
        result_state.logprobs = sampled->logprobs;
        result_state.signal = sampled->signal;
        return SingleStepExecutionResult{std::move(result_state)};
    }

    if (result_state.plan.request_logits && request.record_signal) {
        const auto sig = skippy::llama::compute_context_token_signal(target.model, target.ctx,
                                                                     last_row.as_i32());
        if (!sig.has_value()) {
            return fail_with(NativeExecutionError::SignalFailed,
                             describe_signal_error(sig.error()));
        }
        try {
            session_state.record_token_signal(*sig);
        } catch (const std::bad_alloc&) {
            return std::unexpected(NativeExecutionFailure::out_of_memory());
        } catch (...) {
            return fail_with(NativeExecutionError::SignalFailed,
                             "failed to record token signal in session state");
        }
        result_state.signal = *sig;
    }

    return SingleStepExecutionResult{std::move(result_state)};
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<std::vector<skippy::LegacyDecodeSessionDescriptor>,
                            NativeExecutionFailure>
validate_and_describe_legacy_lanes(const NativeStageCapabilities& caps,
                                   std::span<const NativeBatchLane> lanes) noexcept {
    try {
        std::unordered_set<const skippy::SessionState*> seen_states;
        std::unordered_set<const ChatSampler*> seen_samplers;
        seen_states.reserve(lanes.size());
        seen_samplers.reserve(lanes.size());

        std::vector<skippy::LegacyDecodeSessionDescriptor> descriptors;
        descriptors.reserve(lanes.size());

        std::expected<void, NativeExecutionFailure> lane_ok{};
        (void)std::ranges::find_if(lanes, [&](const NativeBatchLane& lane) {
            if (lane.session_state == nullptr || lane.sampler == nullptr) {
                lane_ok = fail_with(
                    NativeExecutionError::InvalidArgument,
                    "legacy decode batch lane requires non-null SessionState and ChatSampler");
                return true;
            }
            if (!seen_states.insert(lane.session_state).second ||
                !seen_samplers.insert(lane.sampler).second) {
                lane_ok = fail_with(
                    NativeExecutionError::InvalidArgument,
                    "legacy decode batch requires distinct SessionState and ChatSampler per lane");
                return true;
            }
            if (lane.session_state->reset_required()) {
                lane_ok = fail_with(NativeExecutionError::ResetRequired,
                                    "session requires reset before further execution");
                return true;
            }
            const std::optional<std::int32_t> n_past = session_n_past_i32(*lane.session_state);
            if (!n_past.has_value() || !skippy::detail::session_position_fits(
                                           lane.session_state->position().as_size(), 1U)) {
                lane_ok = fail_plan(NativeExecutionError::PlanRejected,
                                    skippy::StageExecutionError::PositionOverflow);
                return true;
            }
            if (auto seq_ok = validate_sequence_bounds(caps, lane.sequence_id);
                !seq_ok.has_value()) {
                lane_ok = std::move(seq_ok);
                return true;
            }
            descriptors.push_back(skippy::LegacyDecodeSessionDescriptor{
                .session_handle_id = lane.session_handle_id,
                .context_id = lane.context_id,
                .stage_model_id = lane.stage_model_id,
                .sequence_id = lane.sequence_id,
                .session_n_past = *n_past,
                .token_id = lane.token_id,
            });
            return false;
        });
        if (!lane_ok.has_value()) return std::unexpected(std::move(lane_ok).error());
        return descriptors;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::InvalidArgument,
                                   "failed to validate legacy decode lanes", err);
    } catch (...) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "failed to validate legacy decode lanes");
    }
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
retire_legacy_lane_samplers(const LegacyBatchExecutionTarget& target,
                            std::span<const NativeBatchLane> lanes) noexcept {
    std::expected<void, NativeExecutionFailure> retire_ok{};
    (void)std::ranges::find_if(lanes, [&](const NativeBatchLane& lane) {
        if (!lane.top_logprobs.has_value() && !lane.record_signal) return false;
        retire_ok = retire_backend_sampler_if_attached(target.ctx, lane.sequence_id, lane.sampler);
        return !retire_ok.has_value();
    });
    return retire_ok;
}

[[nodiscard]] std::expected<void, NativeExecutionFailure>
record_legacy_lane_decoded(std::span<const NativeBatchLane> lanes) noexcept {
    try {
        std::expected<void, NativeExecutionFailure> rec_ok{};
        (void)std::ranges::find_if(lanes, [&](const NativeBatchLane& lane) {
            const std::array<skippy::Token, 1> tok{lane.token_id};
            const auto recorded = lane.session_state->record_decoded_tokens(tok);
            if (!recorded.has_value()) {
                rec_ok = fail_with(NativeExecutionError::InvalidArgument,
                                   describe_session_state_error(recorded.error()));
                return true;
            }
            lane.sampler->mark_row_valid();
            lane.sampler->accept_pending(lane.session_state->token_history());
            return false;
        });
        return rec_ok;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::DecodeFailed,
                                   "failed to record legacy decode tokens", err);
    } catch (...) {
        return fail_with(NativeExecutionError::DecodeFailed,
                         "failed to record legacy decode tokens");
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_vocab handle
[[nodiscard]] std::expected<std::vector<LegacyBatchLaneResult>, NativeExecutionFailure>
collect_legacy_lane_results(const LegacyBatchExecutionTarget& target, const llama_vocab* vocab,
                            std::span<const NativeBatchLane> lanes) noexcept {
    try {
        std::vector<SampleSlotTarget> sample_targets;
        sample_targets.reserve(lanes.size());
        std::ranges::for_each(std::views::iota(std::size_t{0}, lanes.size()), [&](std::size_t idx) {
            const NativeBatchRow row =
                NativeBatchRow::from_index(idx).value_or(NativeBatchRow::zero());
            sample_targets.push_back(SampleSlotTarget{
                .model = target.model,
                .vocab = vocab,
                .ctx = target.ctx,
                .request_index = idx,
                .row = row,
                .top_logprobs = lanes[idx].top_logprobs,
                .record_signal = lanes[idx].record_signal,
                .session_state = lanes[idx].session_state,
                .sampler = lanes[idx].sampler,
            });
        });

        auto outcomes = sample_slots_across_executor(sample_targets, target.sample_threads);
        if (!outcomes.has_value()) return std::unexpected(std::move(outcomes).error());

        std::vector<LegacyBatchLaneResult> results;
        results.reserve(outcomes->size());
        std::ranges::transform(*outcomes, std::back_inserter(results),
                               [](const SampleSlotValue& item) noexcept {
                                   return LegacyBatchLaneResult{
                                       .predicted_token = item.predicted_token,
                                       .logprobs = item.logprobs,
                                       .signal = item.signal,
                                   };
                               });
        return results;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::DecodeFailed,
                                   "legacy decode batch sampling failed", err);
    } catch (...) {
        return fail_with(NativeExecutionError::DecodeFailed, "legacy decode batch sampling failed");
    }
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] bool validate_export_slice_bounds(const skippy::ExportSlicePlan& slice_plan,
                                                std::size_t tensor_nbytes,
                                                std::size_t dst_bytes) noexcept {
    const bool is_strided = slice_plan.kind() == skippy::ExportSliceTransferKind::Strided2D;
    return !std::ranges::any_of(slice_plan.ops(), [&](const skippy::ExportSliceOp& op) noexcept {
        if (op.row_bytes == 0 || (is_strided && op.row_count == 0)) return false;
        const std::size_t stride_count = is_strided ? (op.row_count - 1U) : 0U;
        const std::optional<std::size_t> src_stride_span =
            skippy::checked_mul<std::size_t>(stride_count, op.source_row_stride_bytes);
        const std::optional<std::size_t> dst_stride_span =
            skippy::checked_mul<std::size_t>(stride_count, op.destination_row_stride_bytes);
        if (!src_stride_span.has_value() || !dst_stride_span.has_value()) return true;
        const std::optional<std::size_t> src_end =
            skippy::checked_add<std::size_t>(op.source_offset_bytes, *src_stride_span);
        const std::optional<std::size_t> dst_end =
            skippy::checked_add<std::size_t>(op.destination_offset_bytes, *dst_stride_span);
        if (!src_end.has_value() || !dst_end.has_value()) return true;
        const std::optional<std::size_t> src_total =
            skippy::checked_add<std::size_t>(*src_end, op.row_bytes);
        const std::optional<std::size_t> dst_total =
            skippy::checked_add<std::size_t>(*dst_end, op.row_bytes);
        return !src_total.has_value() || *src_total > tensor_nbytes || !dst_total.has_value() ||
               *dst_total > dst_bytes;
    });
}

[[nodiscard]] std::expected<SingleStepExecutionResult, NativeExecutionFailure>
append_single_step_output_frame(const SingleStepExecutionContext& target, std::size_t token_count,
                                SingleStepExecutionResult finalized) noexcept {
    if (!finalized.plan().emits_activation_frame && !finalized.plan().output_frame.has_value()) {
        return finalized;
    }
    const auto token_u32 = skippy::narrow<std::uint32_t>(token_count);
    if (!token_u32.has_value()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "single-step export token count overflows uint32_t");
    }
    try {
        llama_activation_frame_desc native_out_desc{};
        std::vector<std::byte> native_out_payload;
        const auto frontier_id = finalized.plan().output_frame.has_value()
                                     ? finalized.plan().output_frame->frontier_identity()
                                     : skippy::ActivationIdentity::zero();
        const ActivationFrameReadoutSpec export_spec{
            .producer_stage_index = finalized.plan().output_frame.has_value()
                                        ? finalized.plan().output_frame->producer_stage_index()
                                        : -1,
            .layer_range = target.role.stage_range,
            .token_count = *token_u32,
            .sequence_count = 1U,
            .frontier_identity = frontier_id,
        };
        if (auto exported = read_context_activation_frame(target.ctx, export_spec, native_out_desc,
                                                          native_out_payload);
            !exported.has_value()) {
            return std::unexpected(std::move(exported).error());
        }
        if (native_out_desc.part_count > 0U) {
            auto parsed_desc = from_native_activation_frame_desc(native_out_desc);
            if (!parsed_desc.has_value()) return std::unexpected(std::move(parsed_desc).error());
            SingleStepExecutionResult::State updated{
                .plan = finalized.plan(),
                .predicted_token = finalized.predicted_token(),
                .logprobs = finalized.logprobs(),
                .signal = finalized.signal(),
                .output_frame = std::move(*parsed_desc),
                .output_payload = std::move(native_out_payload),
            };
            return SingleStepExecutionResult{std::move(updated)};
        }
        return finalized;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::ExportCopyFailed,
                                   "failed to export single-step activation frame", err);
    } catch (...) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "failed to export single-step activation frame");
    }
}

[[nodiscard]] std::expected<SingleStepExecutionResult, NativeExecutionFailure>
execute_single_step_impl(const SingleStepExecutionContext& target,
                         const SingleStepExecutionRequest& request,
                         skippy::SessionState& session_state, NativeBatchScratch& scratch) {
    auto caps = inspect_stage_capabilities(target.model, target.ctx);
    if (!caps.has_value()) return std::unexpected(std::move(caps).error());

    if (auto pre_ok = validate_single_step_preconditions(target, *caps, session_state);
        !pre_ok.has_value()) {
        return std::unexpected(std::move(pre_ok).error());
    }

    auto planned = plan_and_check_single_step(target, request, session_state, *caps);
    if (!planned.has_value()) return std::unexpected(std::move(planned).error());

    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_vocab handle from C ABI
    const auto* const vocab = model_vocab(target.model);
    if ((planned->sample_output_token || request.top_logprobs.has_value() ||
         request.record_signal) &&
        (vocab == nullptr || caps->readout.vocabulary_size <= 0)) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "model vocabulary is unavailable for sampling or readout");
    }

    if (auto prep_sampler = prepare_single_step_samplers(target, request);
        !prep_sampler.has_value()) {
        return std::unexpected(std::move(prep_sampler).error());
    }

    const std::optional<std::int32_t> n_past = session_n_past_i32(session_state);
    if (!n_past.has_value()) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::PositionOverflow);
    }
    const bool logits_all =
        request.kind == skippy::SingleStepKind::Verify && planned->request_logits;
    if (auto prep_ok = scratch.prepare_single(NativeBatchScratch::SingleBatchSpec{
            .tokens = request.tokens,
            .positions = request.positions,
            .pos_per_embd = caps->pos_per_embd,
            .sequence_id = target.sequence_id,
            .session_n_past = *n_past,
            .request_logits = planned->request_logits,
            .logits_all = logits_all,
        });
        !prep_ok.has_value()) {
        return std::unexpected(std::move(prep_ok).error());
    }

    std::optional<llama_activation_frame_desc> native_input_desc;
    std::span<const std::byte> native_input_payload;
    if (request.activation_input.has_value() && request.activation_input->input_desc.has_value()) {
        auto converted =
            to_native_activation_frame_desc(request.activation_input->input_desc->get());
        if (!converted.has_value()) return std::unexpected(std::move(converted).error());
        native_input_desc.emplace(*converted);
        native_input_payload = std::as_bytes(request.activation_input->input_payload);
    }

    const StageDecodeInputs decode_inputs{
        .input_frame = native_input_desc.has_value() ? &(*native_input_desc) : nullptr,
        .input_payload = native_input_payload.empty() ? nullptr : native_input_payload.data(),
        .mtp_tokens = {},
        .mtp_embeddings = {},
        .glm_dsa_phase_hint = glm_dsa_phase_hint_for(request.kind),
    };
    if (auto decoded = run_checked_decode(target.ctx, scratch.native_batch(),
                                          planned->token_count.count(), decode_inputs);
        !decoded.has_value()) {
        return std::unexpected(std::move(decoded).error());
    }

    if (planned->request_logits || planned->emits_activation_frame ||
        planned->output_frame.has_value()) {
        llama_synchronize(target.ctx);
    }

    if (auto rec_ok = record_single_step_decoded(request, session_state); !rec_ok.has_value()) {
        return std::unexpected(std::move(rec_ok).error());
    }

    const auto last_row = NativeBatchRow::make(planned->token_count.as_i32() - 1);
    if (!last_row.has_value()) {
        return fail_with(NativeExecutionError::DecodeFailed, "invalid terminal batch row index");
    }

    auto finalized = finalize_single_step_outputs(target, request, std::move(*planned), vocab,
                                                  *last_row, session_state);
    if (!finalized.has_value()) return finalized;

    return append_single_step_output_frame(target, request.tokens.size(), std::move(*finalized));
}

struct MergedBatchFrontier {
    llama_activation_frame_desc desc{};
    std::vector<std::byte> payload;
    bool present = false;
};

[[nodiscard]] std::expected<MergedBatchFrontier, NativeExecutionFailure>
build_merged_batch_frontier(const BatchExecutionTarget& target,
                            const skippy::BatchIterationPlan& plan,
                            std::span<const NativeIterationItem> items) noexcept {
    try {
        MergedBatchFrontier out{};
        if (plan.frontier_parts().empty()) return out;
        if (plan.frontier_parts().size() > LLAMA_ACTIVATION_MAX_PARTS) {
            return fail_with(NativeExecutionError::FrameValidationFailed,
                             "merged batch frontier exceeds LLAMA_ACTIVATION_MAX_PARTS");
        }
        const auto total_tokens_u32 = skippy::narrow<std::uint32_t>(plan.total_tokens());
        const auto seq_count_u32 = skippy::narrow<std::uint32_t>(items.size());
        if (!total_tokens_u32.has_value() || !seq_count_u32.has_value()) {
            return fail_with(NativeExecutionError::FrameValidationFailed,
                             "merged batch token or sequence count overflows uint32_t");
        }
        out.desc.version = LLAMA_ACTIVATION_FRAME_VERSION;
        out.desc.producer_stage_index = -1;
        out.desc.layer_start = target.role.stage_range.start;
        out.desc.layer_end = target.role.stage_range.end;
        out.desc.token_count = *total_tokens_u32;
        out.desc.sequence_count = *seq_count_u32;
        const auto part_count_u32 = skippy::narrow<std::uint32_t>(plan.frontier_parts().size());
        if (!part_count_u32.has_value()) {
            return fail_with(NativeExecutionError::FrameValidationFailed,
                             "merged batch frontier part count overflows uint32_t");
        }
        out.desc.part_count = *part_count_u32;
        if (target.input_boundary.has_value()) {
            const auto frontier_id = target.input_boundary->get().frontier_identity();
            std::ranges::copy(frontier_id.as_bytes(), out.desc.frontier_identity);
        }

        std::size_t total_payload_bytes = 0;
        std::expected<void, NativeExecutionFailure> offset_ok{};
        (void)std::ranges::find_if(
            std::views::iota(std::size_t{0}, plan.frontier_parts().size()),
            [&](std::size_t part_idx) noexcept {
                const skippy::BatchFrontierPartPlan& part = plan.frontier_parts()[part_idx];
                llama_activation_part_desc& dst_part = out.desc.parts[part_idx];
                std::ranges::copy(part.identity.as_bytes(), dst_part.identity);
                dst_part.ggml_type = part.block_spec.ggml_type_id();
                dst_part.rank = part.rank.as_u32();
                dst_part.token_axis = part.token_axis.as_i32();
                dst_part.flags = 0;
                std::ranges::copy(part.combined_dimensions, dst_part.dimensions);
                std::ranges::copy(part.byte_strides, dst_part.byte_strides);
                dst_part.payload_offset = static_cast<std::uint64_t>(total_payload_bytes);
                dst_part.payload_bytes = static_cast<std::uint64_t>(part.total_payload_bytes);
                const auto next_total =
                    skippy::checked_add<std::size_t>(total_payload_bytes, part.total_payload_bytes);
                if (!next_total.has_value()) {
                    offset_ok = fail_with(NativeExecutionError::FrameValidationFailed,
                                          "merged batch frontier payload size overflows size_t");
                    return true;
                }
                total_payload_bytes = *next_total;
                return false;
            });
        if (!offset_ok.has_value()) return std::unexpected(std::move(offset_ok).error());
        out.desc.payload_bytes = static_cast<std::uint64_t>(total_payload_bytes);

        out.payload.resize(total_payload_bytes);

        std::expected<void, NativeExecutionFailure> copy_ok{};
        (void)std::ranges::find_if(
            std::views::iota(std::size_t{0}, plan.frontier_parts().size()),
            [&](std::size_t part_idx) noexcept {
                const skippy::BatchFrontierPartPlan& part = plan.frontier_parts()[part_idx];
                const auto base_dst =
                    static_cast<std::size_t>(out.desc.parts[part_idx].payload_offset);
                return std::ranges::any_of(part.copy_slices, [&](const skippy::
                                                                     BatchFrontierCopySlice&
                                                                         slice) noexcept {
                    const std::span<const std::uint8_t> src_payload =
                        items[slice.request_index].input_payload;
                    const auto src_end = skippy::checked_add<std::size_t>(slice.source_offset_bytes,
                                                                          slice.copy_bytes);
                    const auto dst_offset =
                        skippy::checked_add<std::size_t>(base_dst, slice.destination_offset_bytes);
                    const auto dst_end =
                        dst_offset.has_value()
                            ? skippy::checked_add<std::size_t>(*dst_offset, slice.copy_bytes)
                            : std::nullopt;
                    const auto dst_diff = dst_offset.has_value()
                                              ? skippy::narrow<std::ptrdiff_t>(*dst_offset)
                                              : std::nullopt;
                    if (!src_end.has_value() || *src_end > src_payload.size() ||
                        !dst_end.has_value() || *dst_end > out.payload.size() ||
                        !dst_diff.has_value()) {
                        copy_ok = fail_with(
                            NativeExecutionError::FrameValidationFailed,
                            "merged frontier copy slice exceeds request or batch buffer bounds");
                        return true;
                    }
                    const auto src_bytes = std::as_bytes(
                        src_payload.subspan(slice.source_offset_bytes, slice.copy_bytes));
                    std::ranges::copy(src_bytes, std::next(out.payload.begin(), *dst_diff));
                    return false;
                });
            });
        if (!copy_ok.has_value()) return std::unexpected(std::move(copy_ok).error());
        out.present = true;
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::FrameValidationFailed,
                                   "merged batch frontier build failed", err);
    } catch (...) {
        return fail_with(NativeExecutionError::FrameValidationFailed,
                         "merged batch frontier build failed");
    }
}

[[nodiscard]] std::expected<std::vector<std::vector<std::byte>>, NativeExecutionFailure>
export_batch_iteration_frames(const BatchExecutionTarget& target,
                              const skippy::BatchIterationPlan& plan,
                              std::span<const NativeIterationItem> items) noexcept {
    std::vector<std::vector<std::byte>> output_payloads;
    if (plan.planned_outputs().empty()) return output_payloads;
    const std::size_t export_count = llama_context_activation_export_count(target.ctx);
    if (export_count == 0U) return output_payloads;

    try {
        std::vector<std::pair<llama_activation_part_desc, const ggml_tensor*>> live_exports;
        live_exports.reserve(export_count);
        std::expected<void, NativeExecutionFailure> export_ok{};
        (void)std::ranges::find_if(
            std::views::iota(std::size_t{0}, export_count), [&](std::size_t idx) {
                llama_activation_part_desc native_part{};
                // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_context_activation_export_at C ABI out-pointer
                const ggml_tensor* src_tensor = nullptr;
                if (!llama_context_activation_export_at(target.ctx, idx, &native_part,
                                                        &src_tensor) ||
                    src_tensor == nullptr) {
                    export_ok = fail_with(NativeExecutionError::ExportCopyFailed,
                                          "live activation export tensor is unavailable");
                    return true;
                }
                live_exports.emplace_back(native_part, src_tensor);
                return false;
            });
        if (!export_ok.has_value()) return std::unexpected(std::move(export_ok).error());

        output_payloads.resize(plan.planned_outputs().size());
        std::expected<void, NativeExecutionFailure> slice_ok{};
        (void)std::ranges::find_if(
            std::views::iota(std::size_t{0}, plan.planned_outputs().size()),
            [&](std::size_t req_idx) {
                const skippy::ActivationFrameDescriptor& out_desc = plan.planned_outputs()[req_idx];
                const auto bytes = skippy::narrow<std::size_t>(out_desc.payload_bytes());
                if (!bytes.has_value()) {
                    slice_ok = fail_with(NativeExecutionError::ExportCopyFailed,
                                         "planned output payload size overflows size_t");
                    return true;
                }
                output_payloads[req_idx].resize(*bytes);
                return std::ranges::any_of(
                    out_desc.parts(), [&](const skippy::ActivationPartDescriptor& dst_part) {
                        const auto found =
                            std::ranges::find_if(live_exports, [&](const auto& entry) noexcept {
                                return std::ranges::equal(entry.first.identity,
                                                          dst_part.identity.as_bytes());
                            });
                        if (found == live_exports.end()) {
                            if (dst_part.optional) return false;
                            slice_ok =
                                fail_with(NativeExecutionError::ExportCopyFailed,
                                          "missing required live export part in batch context");
                            return true;
                        }
                        auto copied = copy_batched_export_tensor(BatchedExportSliceTarget{
                            .source_tensor = found->second,
                            .destination_part = dst_part,
                            .batch_total_tokens = plan.total_tokens(),
                            .request_token_offset = plan.token_offsets()[req_idx],
                            .request_token_count = items[req_idx].tokens.size(),
                            .destination_payload = output_payloads[req_idx],
                        });
                        if (!copied.has_value()) {
                            slice_ok = std::unexpected(std::move(copied).error());
                            return true;
                        }
                        return false;
                    });
            });
        if (!slice_ok.has_value()) return std::unexpected(std::move(slice_ok).error());
        return output_payloads;
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::ExportCopyFailed,
                                   "failed to export batch iteration frames", err);
    } catch (...) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "failed to export batch iteration frames");
    }
}

[[nodiscard]] std::expected<BatchIterationResult, NativeExecutionFailure>
sample_and_finalize_batch_iteration(const BatchExecutionTarget& target,
                                    const NativeStageCapabilities& caps,
                                    skippy::BatchIterationPlan plan,
                                    std::span<const NativeIterationItem> items) {
    std::vector<std::optional<skippy::TokenSignal>> signals(items.size());
    if (auto readout_ok = run_batch_readouts(target, caps, items, plan, signals);
        !readout_ok.has_value()) {
        return std::unexpected(std::move(readout_ok).error());
    }

    const std::span<const std::size_t> sampled_req_indices = plan.sampled_request_indices();
    const std::span<const std::int32_t> sampled_rows = plan.sampled_batch_rows();
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_vocab handle from C ABI
    const auto* const vocab = model_vocab(target.model);
    if (!sampled_req_indices.empty() && (vocab == nullptr || caps.readout.vocabulary_size <= 0)) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "model vocabulary is unavailable for batch sampling");
    }

    std::vector<SampleSlotTarget> sample_targets;
    sample_targets.reserve(sampled_req_indices.size());
    std::expected<void, NativeExecutionFailure> target_ok{};
    (void)std::ranges::find_if(std::views::iota(std::size_t{0}, sampled_req_indices.size()),
                               [&](std::size_t slot) {
                                   const std::size_t req_idx = sampled_req_indices[slot];
                                   const auto row = NativeBatchRow::make(sampled_rows[slot]);
                                   if (!row.has_value()) {
                                       target_ok = fail_with(NativeExecutionError::SamplingFailed,
                                                             "sampled batch row index is negative");
                                       return true;
                                   }
                                   const NativeIterationItem& item = items[req_idx];
                                   sample_targets.push_back(SampleSlotTarget{
                                       .model = target.model,
                                       .vocab = vocab,
                                       .ctx = target.ctx,
                                       .request_index = req_idx,
                                       .row = *row,
                                       .top_logprobs = item.top_logprobs,
                                       .record_signal = item.record_signal,
                                       .session_state = item.session_state,
                                       .sampler = item.sampler,
                                   });
                                   return false;
                               });
    if (!target_ok.has_value()) return std::unexpected(std::move(target_ok).error());

    auto outcomes = sample_slots_across_executor(sample_targets, target.sample_threads);
    if (!outcomes.has_value()) return std::unexpected(std::move(outcomes).error());

    std::vector<skippy::Token> predicted_tokens;
    std::vector<BatchSampledOutcome> sampled_outcomes;
    std::vector<std::optional<skippy::TokenLogprobs>> sampled_logprobs;
    predicted_tokens.reserve(outcomes->size());
    sampled_outcomes.reserve(outcomes->size());
    sampled_logprobs.reserve(outcomes->size());

    std::ranges::for_each(
        std::views::iota(std::size_t{0}, outcomes->size()), [&](std::size_t slot) {
            const SampleSlotValue& item = (*outcomes)[slot];
            const std::size_t req_idx = sample_targets[slot].request_index;
            const bool is_eog =
                llama_vocab_is_eog(vocab, llama_token{std::to_underlying(item.predicted_token)});
            predicted_tokens.push_back(item.predicted_token);
            sampled_outcomes.push_back(BatchSampledOutcome{
                .request_index = req_idx,
                .predicted_token = item.predicted_token,
                .is_eog = is_eog,
            });
            sampled_logprobs.push_back(item.logprobs);
            if (item.signal.has_value()) {
                signals[req_idx] = item.signal;
            }
        });

    auto output_payloads = export_batch_iteration_frames(target, plan, items);
    if (!output_payloads.has_value()) {
        return std::unexpected(std::move(output_payloads).error());
    }

    return BatchIterationResult{BatchIterationResult::State{
        .plan = std::move(plan),
        .sampled_request_indices =
            std::vector<std::size_t>(sampled_req_indices.begin(), sampled_req_indices.end()),
        .predicted_tokens = std::move(predicted_tokens),
        .sampled_outcomes = std::move(sampled_outcomes),
        .sampled_logprobs = std::move(sampled_logprobs),
        .signals = std::move(signals),
        .output_payloads = std::move(*output_payloads),
    }};
}

} // namespace

std::expected<SingleStepExecutionResult, NativeExecutionFailure>
execute_single_step(const SingleStepExecutionContext& target,
                    const SingleStepExecutionRequest& request, skippy::SessionState& session_state,
                    NativeBatchScratch& scratch) noexcept {
    try {
        return execute_single_step_impl(target, request, session_state, scratch);
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::DecodeFailed,
                                   "single-step execution failed", err);
    } catch (...) {
        return fail_with(NativeExecutionError::DecodeFailed, "single-step execution failed");
    }
}

std::expected<std::vector<LegacyBatchLaneResult>, NativeExecutionFailure>
execute_legacy_decode_batch(const LegacyBatchExecutionTarget& target,
                            std::span<const NativeBatchLane> lanes,
                            NativeBatchScratch& scratch) noexcept {
    auto caps = inspect_stage_capabilities(target.model, target.ctx);
    if (!caps.has_value()) return std::unexpected(std::move(caps).error());

    if (lanes.empty()) {
        return fail_plan(NativeExecutionError::PlanRejected,
                         skippy::StageExecutionError::EmptyRequestBatch);
    }

    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_vocab handle from C ABI
    const llama_vocab* const vocab = model_vocab(target.model);
    if (vocab == nullptr || caps->readout.vocabulary_size <= 0) {
        return fail_with(NativeExecutionError::InvalidArgument,
                         "model vocabulary is unavailable for legacy decode batch");
    }

    auto descriptors = validate_and_describe_legacy_lanes(*caps, lanes);
    if (!descriptors.has_value()) return std::unexpected(std::move(descriptors).error());

    std::optional<skippy::LegacyDecodeBatchPlan> planned_opt;
    try {
        auto planned = skippy::plan_legacy_decode_batch(skippy::LegacyDecodeBatchRequest{
            .role = target.role,
            .expected_context_id = target.expected_context_id,
            .expected_stage_model_id = target.expected_stage_model_id,
            .sessions = *descriptors,
            .predicted_token_capacity = lanes.size(),
        });
        if (!planned.has_value()) {
            return fail_plan(NativeExecutionError::PlanRejected, planned.error());
        }
        planned_opt.emplace(std::move(*planned));
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::PlanRejected,
                                   "legacy decode batch planning failed", err);
    } catch (...) {
        return fail_with(NativeExecutionError::PlanRejected, "legacy decode batch planning failed");
    }

    const skippy::LegacyDecodeBatchPlan& planned = *planned_opt;
    if (planned.request_count() > std::size_t{caps->n_batch}) {
        return fail_with(NativeExecutionError::BatchCapacityExceeded,
                         "legacy decode batch exceeds context n_batch");
    }
    if (target.role.emits_activation_frame &&
        planned.request_count() > std::size_t{caps->n_ubatch}) {
        return fail_with(NativeExecutionError::BatchCapacityExceeded,
                         "exporting legacy decode batch exceeds context n_ubatch");
    }

    if (auto ret_ok = retire_legacy_lane_samplers(target, lanes); !ret_ok.has_value()) {
        return std::unexpected(std::move(ret_ok).error());
    }
    if (auto prep_ok = scratch.prepare_legacy_batch(planned); !prep_ok.has_value()) {
        return std::unexpected(std::move(prep_ok).error());
    }
    const StageDecodeInputs decode_inputs{
        .mtp_tokens = {},
        .mtp_embeddings = {},
        .glm_dsa_phase_hint = 2,
    };
    if (auto decoded = run_checked_decode(target.ctx, scratch.native_batch(),
                                          planned.request_count(), decode_inputs);
        !decoded.has_value()) {
        return std::unexpected(std::move(decoded).error());
    }

    llama_synchronize_outputs(target.ctx);

    if (auto rec_ok = record_legacy_lane_decoded(lanes); !rec_ok.has_value()) {
        return std::unexpected(std::move(rec_ok).error());
    }
    return collect_legacy_lane_results(target, vocab, lanes);
}

std::expected<BatchIterationResult, NativeExecutionFailure>
execute_batch_iteration(const BatchExecutionTarget& target,
                        std::span<const NativeIterationItem> items,
                        NativeBatchScratch& scratch) noexcept {
    try {
        auto caps = inspect_stage_capabilities(target.model, target.ctx);
        if (!caps.has_value()) return std::unexpected(std::move(caps).error());

        if (auto items_ok = validate_batch_items_preconditions(*caps, target, items);
            !items_ok.has_value()) {
            return std::unexpected(std::move(items_ok).error());
        }

        auto plan = build_iteration_plan(*caps, target, items);
        if (!plan.has_value()) return std::unexpected(std::move(plan).error());

        if (plan->total_tokens() > std::size_t{caps->n_batch}) {
            return fail_with(NativeExecutionError::BatchCapacityExceeded,
                             "iteration batch total tokens exceed context n_batch");
        }

        auto merged = build_merged_batch_frontier(target, *plan, items);
        if (!merged.has_value()) return std::unexpected(std::move(merged).error());

        if (auto retire_ok = retire_samplers_before_batch_decode(target, items, *plan);
            !retire_ok.has_value()) {
            return std::unexpected(std::move(retire_ok).error());
        }
        if (auto prep_ok = scratch.prepare_iteration(*plan); !prep_ok.has_value()) {
            return std::unexpected(std::move(prep_ok).error());
        }
        const StageDecodeInputs decode_inputs{
            .input_frame = merged->present ? &merged->desc : nullptr,
            .input_payload =
                merged->present && !merged->payload.empty() ? merged->payload.data() : nullptr,
            .mtp_tokens = {},
            .mtp_embeddings = {},
            .glm_dsa_phase_hint = 0,
        };
        if (auto decoded = run_checked_decode(target.ctx, scratch.native_batch(),
                                              plan->total_tokens(), decode_inputs);
            !decoded.has_value()) {
            return std::unexpected(std::move(decoded).error());
        }

        llama_synchronize_outputs(target.ctx);

        if (auto rec_ok = record_batch_decoded_items(items); !rec_ok.has_value()) {
            return std::unexpected(std::move(rec_ok).error());
        }

        return sample_and_finalize_batch_iteration(target, *caps, std::move(*plan), items);
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::DecodeFailed,
                                   "batch iteration execution failed", err);
    } catch (...) {
        return fail_with(NativeExecutionError::DecodeFailed, "batch iteration execution failed");
    }
}

std::expected<skippy::ExportSlicePlan, NativeExecutionFailure>
copy_batched_export_tensor(const BatchedExportSliceTarget& target) noexcept {
    auto geometry = export_geometry_from_tensor(target.source_tensor);
    if (!geometry.has_value()) return std::unexpected(std::move(geometry).error());

    const auto part_offset = skippy::narrow<std::size_t>(target.destination_part.payload_offset);
    const auto part_bytes = skippy::narrow<std::size_t>(target.destination_part.payload_bytes);
    if (!part_offset.has_value() || !part_bytes.has_value()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "destination activation part range overflows size_t");
    }
    const std::optional<std::size_t> part_end =
        skippy::checked_add<std::size_t>(*part_offset, *part_bytes);
    if (!part_end.has_value() || *part_end > target.destination_payload.size()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "destination activation payload buffer is too small");
    }

    try {
        auto slice_plan = skippy::plan_batched_export_copy(skippy::ExportSliceRequest{
            .source_tensor = *geometry,
            .destination_part = target.destination_part,
            .batch_total_tokens = target.batch_total_tokens,
            .request_token_offset = target.request_token_offset,
            .request_token_count = target.request_token_count,
        });
        if (!slice_plan.has_value()) {
            return fail_plan(NativeExecutionError::ExportCopyFailed, slice_plan.error());
        }

        const std::size_t tensor_nbytes = ggml_nbytes(target.source_tensor);
        if (!validate_export_slice_bounds(*slice_plan, tensor_nbytes,
                                          target.destination_payload.size())) {
            return fail_with(NativeExecutionError::ExportCopyFailed,
                             "batched export tensor slice exceeds tensor or payload byte bounds");
        }

        const bool is_strided = slice_plan->kind() == skippy::ExportSliceTransferKind::Strided2D;
        std::ranges::for_each(slice_plan->ops(), [&](const skippy::ExportSliceOp& op) noexcept {
            const auto dst_slice = target.destination_payload.subspan(op.destination_offset_bytes);
            if (is_strided) {
                ggml_backend_tensor_get_2d(
                    target.source_tensor, dst_slice.data(), op.source_offset_bytes, op.row_bytes,
                    op.row_count, op.source_row_stride_bytes, op.destination_row_stride_bytes);
            } else {
                ggml_backend_tensor_get(target.source_tensor, dst_slice.data(),
                                        op.source_offset_bytes, op.row_bytes);
            }
        });
        return std::move(*slice_plan);
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::ExportCopyFailed,
                                   "batched export tensor copy failed", err);
    } catch (...) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "batched export tensor copy failed");
    }
}

std::expected<llama_activation_frame_desc, NativeExecutionFailure>
to_native_activation_frame_desc(const skippy::ActivationFrameDescriptor& src) noexcept {
    if (src.parts().size() > LLAMA_ACTIVATION_MAX_PARTS) {
        return fail_with(NativeExecutionError::FrameValidationFailed,
                         "activation frame exceeds LLAMA_ACTIVATION_MAX_PARTS");
    }
    llama_activation_frame_desc dst{};
    dst.version = src.version();
    dst.producer_stage_index = src.producer_stage_index();
    dst.layer_start = src.layer_start();
    dst.layer_end = src.layer_end();
    dst.token_count = src.token_count();
    dst.sequence_count = src.sequence_count();
    dst.part_count =
        static_cast<std::uint32_t>(src.parts().size()); // bounded by: <= LLAMA_ACTIVATION_MAX_PARTS
    dst.reserved = 0U;
    dst.payload_bytes = src.payload_bytes();
    const auto frontier_id = src.frontier_identity();
    std::ranges::copy(frontier_id.as_bytes(), dst.frontier_identity);

    std::ranges::for_each(std::views::iota(std::size_t{0}, src.parts().size()),
                          [&](std::size_t idx) noexcept {
                              const skippy::ActivationPartDescriptor& part = src.parts()[idx];
                              llama_activation_part_desc& out_part = dst.parts[idx];
                              std::ranges::copy(part.identity.as_bytes(), out_part.identity);
                              out_part.ggml_type = part.block_spec.ggml_type_id();
                              out_part.rank = part.rank.as_u32();
                              out_part.token_axis = part.token_axis.as_i32();
                              constexpr std::uint32_t kOptionalPartFlag = 1U;
                              out_part.flags = part.optional ? kOptionalPartFlag : 0U;
                              std::ranges::copy(part.dimensions, out_part.dimensions);
                              std::ranges::copy(part.byte_strides, out_part.byte_strides);
                              out_part.payload_offset = part.payload_offset;
                              out_part.payload_bytes = part.payload_bytes;
                          });
    return dst;
}

std::expected<skippy::ActivationFrameDescriptor, NativeExecutionFailure>
from_native_activation_frame_desc(const llama_activation_frame_desc& src) noexcept {
    if (src.version != LLAMA_ACTIVATION_FRAME_VERSION ||
        src.part_count > LLAMA_ACTIVATION_MAX_PARTS) {
        return fail_with(NativeExecutionError::FrameValidationFailed,
                         "native activation frame descriptor version or part_count is invalid");
    }
    const auto frontier_id = skippy::ActivationIdentity::from_bytes(src.frontier_identity);
    if (!frontier_id.has_value()) {
        return fail_with(NativeExecutionError::FrameValidationFailed,
                         "native activation frame frontier identity is invalid");
    }

    try {
        std::vector<skippy::ActivationPartDescriptor> parts;
        parts.reserve(src.part_count);
        std::expected<void, NativeExecutionFailure> part_ok{};
        (void)std::ranges::find_if(
            std::views::iota(std::uint32_t{0}, src.part_count), [&](std::uint32_t idx) {
                const llama_activation_part_desc& part = src.parts[idx];
                const auto id = skippy::ActivationIdentity::from_bytes(part.identity);
                const auto rank = skippy::ActivationPartRank::make(part.rank);
                if (!id.has_value() || !rank.has_value()) {
                    part_ok = fail_with(NativeExecutionError::FrameValidationFailed,
                                        "native activation part identity or rank is invalid");
                    return true;
                }
                const auto token_axis = skippy::TokenAxis::make(part.token_axis, *rank);
                if (!token_axis.has_value()) {
                    part_ok = fail_with(NativeExecutionError::FrameValidationFailed,
                                        "native activation part token axis is invalid");
                    return true;
                }
                const auto gt = static_cast<ggml_type>(part.ggml_type);
                const auto block_size = skippy::narrow<std::uint64_t>(ggml_blck_size(gt));
                const auto type_bytes = skippy::narrow<std::uint64_t>(ggml_type_size(gt));
                const auto block_spec =
                    (block_size.has_value() && type_bytes.has_value())
                        ? skippy::ActivationBlockSpec::make(part.ggml_type, *block_size,
                                                            *type_bytes)
                        : std::unexpected(skippy::ActivationLayoutError::InvalidBlockSpec);
                if (!block_spec.has_value()) {
                    part_ok = fail_with(NativeExecutionError::FrameValidationFailed,
                                        "native activation part ggml type is invalid");
                    return true;
                }
                constexpr std::uint32_t kOptionalPartFlag = 1U;
                skippy::ActivationPartDescriptor dst{
                    .identity = *id,
                    .block_spec = *block_spec,
                    .rank = *rank,
                    .token_axis = *token_axis,
                    .optional = (part.flags & kOptionalPartFlag) != 0U,
                    .dimensions = {},
                    .byte_strides = {},
                    .payload_offset = part.payload_offset,
                    .payload_bytes = part.payload_bytes,
                };
                std::ranges::copy(part.dimensions, dst.dimensions.begin());
                std::ranges::copy(part.byte_strides, dst.byte_strides.begin());
                parts.push_back(dst);
                return false;
            });
        if (!part_ok.has_value()) return std::unexpected(std::move(part_ok).error());

        return skippy::ActivationFrameDescriptor::from_spec({
            .version = src.version,
            .producer_stage_index = src.producer_stage_index,
            .layer_start = src.layer_start,
            .layer_end = src.layer_end,
            .token_count = src.token_count,
            .sequence_count = src.sequence_count,
            .frontier_identity = *frontier_id,
            .parts = std::move(parts),
            .payload_bytes = src.payload_bytes,
        });
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::FrameValidationFailed,
                                   "failed to parse native activation frame", err);
    } catch (...) {
        return fail_with(NativeExecutionError::FrameValidationFailed,
                         "failed to parse native activation frame");
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle
std::expected<void, NativeExecutionFailure> decode_stage_checked(llama_context* ctx,
                                                                 llama_batch batch,
                                                                 const StageDecodeInputs& inputs,
                                                                 std::size_t token_count) noexcept {
    if (ctx == nullptr) {
        return fail_with(NativeExecutionError::InvalidArgument, "llama context is required");
    }
    std::int32_t decode_rc = 0;
    try {
        decode_rc = llama_decode_stage(
            ctx, batch, inputs.input_frame, inputs.input_payload,
            inputs.mtp_tokens.empty() ? nullptr : inputs.mtp_tokens.data(),
            inputs.mtp_tokens.size(),
            inputs.mtp_embeddings.empty() ? nullptr : inputs.mtp_embeddings.data(),
            inputs.mtp_n_embd, inputs.mtp_pos_start, inputs.glm_dsa_phase_hint);
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::DecodeFailed, "llama_decode_stage threw",
                                   err);
    } catch (...) {
        return fail_with(NativeExecutionError::DecodeFailed, "llama_decode_stage threw");
    }
    if (decode_rc != 0) {
        try {
            return fail_with(NativeExecutionError::DecodeFailed,
                             "llama_decode_stage failed with status " + std::to_string(decode_rc) +
                                 " for " + std::to_string(token_count) + " tokens");
        } catch (...) {
            return std::unexpected(NativeExecutionFailure::out_of_memory());
        }
    }
    return {};
}

namespace {

struct ExternalMtpPartSpec {
    std::int32_t n_embd = 0;
    std::uint32_t token_count = 0U;
    std::size_t ext_mtp_floats = 0U;
    std::size_t total_bytes = 0U;
};

struct ExternalMtpPartOffsets {
    std::size_t offset = 0U;
    std::size_t bytes = 0U;
    std::size_t next_total = 0U;
};

[[nodiscard]] std::expected<ExternalMtpPartOffsets, NativeExecutionFailure>
append_external_mtp_part(const ExternalMtpPartSpec& spec,
                         llama_activation_part_desc& mtp_part) noexcept {
    const auto bytes_opt = skippy::checked_mul<std::size_t>(spec.ext_mtp_floats, sizeof(float));
    if (!bytes_opt.has_value()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "external MTP embedding payload overflows size_t");
    }
    const auto next_total = skippy::checked_add<std::size_t>(spec.total_bytes, *bytes_opt);
    if (!next_total.has_value()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "activation export frame payload overflows size_t");
    }

    const auto embd_u64 = skippy::narrow<std::uint64_t>(spec.n_embd);
    if (!embd_u64.has_value()) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "external MTP embedding width is negative");
    }
    std::ranges::copy(skippy::kMtpInputEmbeddingIdentityBytes, mtp_part.identity);
    mtp_part.ggml_type = static_cast<std::uint32_t>(GGML_TYPE_F32);
    mtp_part.rank = 2U;
    mtp_part.token_axis = 1;
    // NOLINTNEXTLINE(bugprone-signed-bitwise): upstream llama-stage.h shifts unsigned literal by 0
    mtp_part.flags = LLAMA_ACTIVATION_PART_OPTIONAL;
    mtp_part.dimensions[0] = spec.n_embd;
    mtp_part.dimensions[1] = static_cast<std::int64_t>(spec.token_count);
    mtp_part.dimensions[2] = 1;
    mtp_part.dimensions[3] = 1;
    mtp_part.byte_strides[0] = sizeof(float);
    mtp_part.byte_strides[1] = *embd_u64 * sizeof(float);
    mtp_part.byte_strides[2] = 0U;
    mtp_part.byte_strides[3] = 0U;
    mtp_part.payload_offset = static_cast<std::uint64_t>(spec.total_bytes);
    mtp_part.payload_bytes = static_cast<std::uint64_t>(*bytes_opt);
    return ExternalMtpPartOffsets{
        .offset = spec.total_bytes,
        .bytes = *bytes_opt,
        .next_total = *next_total,
    };
}

struct ExternalMtpTakeResult {
    std::span<const float> data;
    std::int32_t n_embd = 0;
};

[[nodiscard]] std::optional<ExternalMtpTakeResult>
take_valid_inkling_external_mtp(llama_context* ctx, std::uint32_t token_count) noexcept {
    const llama_model* const model = llama_get_model(ctx);
    const std::int32_t out_n_embd = model != nullptr ? llama_model_n_embd(model) : 0;
    const auto embd_size = skippy::narrow<std::size_t>(out_n_embd);
    const float* out_data = nullptr;
    std::size_t out_floats = 0U;
    if (model == nullptr || !model_is_inkling(model) ||
        !llama_context_take_external_mtp_embeddings(ctx, &out_data, &out_floats) ||
        out_data == nullptr || out_floats == 0U || token_count == 0U || !embd_size.has_value() ||
        out_floats != *embd_size * std::size_t{token_count}) {
        return std::nullopt;
    }
    return ExternalMtpTakeResult{
        .data = std::span<const float>{out_data, out_floats},
        .n_embd = out_n_embd,
    };
}

[[nodiscard]] std::expected<std::size_t, NativeExecutionFailure> collect_context_activation_exports(
    llama_context* ctx, std::size_t export_count, llama_activation_frame_desc& out_desc,
    std::array<const ggml_tensor*, LLAMA_ACTIVATION_MAX_PARTS>& tensors) noexcept {
    std::size_t total_bytes = 0U;
    std::expected<void, NativeExecutionFailure> collect_ok{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, export_count), [&](std::size_t idx) {
            llama_activation_part_desc& part = out_desc.parts[idx];
            const ggml_tensor* tensor = nullptr;
            if (!llama_context_activation_export_at(ctx, idx, &part, &tensor) ||
                tensor == nullptr) {
                collect_ok = fail_with(NativeExecutionError::ExportCopyFailed,
                                       "live activation export descriptor is unavailable");
                return true;
            }
            const auto part_bytes = skippy::narrow<std::size_t>(part.payload_bytes);
            if (!part_bytes.has_value()) {
                collect_ok = fail_with(NativeExecutionError::ExportCopyFailed,
                                       "activation export part payload exceeds size_t");
                return true;
            }
            part.payload_offset = static_cast<std::uint64_t>(total_bytes);
            const auto next_total = skippy::checked_add<std::size_t>(total_bytes, *part_bytes);
            if (!next_total.has_value()) {
                collect_ok = fail_with(NativeExecutionError::ExportCopyFailed,
                                       "activation export frame payload overflows size_t");
                return true;
            }
            total_bytes = *next_total;
            tensors[idx] = tensor;
            return false;
        });
    if (!collect_ok.has_value()) return std::unexpected(std::move(collect_ok).error());
    return total_bytes;
}

template <typename ReserveFn>
[[nodiscard]] std::expected<void, NativeExecutionFailure>
read_context_activation_frame_impl(llama_context* ctx, const ActivationFrameReadoutSpec& spec,
                                   llama_activation_frame_desc& out_desc,
                                   ReserveFn&& reserve_bytes) noexcept {
    if (ctx == nullptr) {
        return fail_with(NativeExecutionError::InvalidArgument, "llama context is required");
    }

    try {
        out_desc = {};
        out_desc.version = LLAMA_ACTIVATION_FRAME_VERSION;
        out_desc.producer_stage_index = spec.producer_stage_index;
        out_desc.layer_start = spec.layer_range.start;
        out_desc.layer_end = spec.layer_range.end;
        out_desc.token_count = spec.token_count;
        out_desc.sequence_count = spec.sequence_count;
        std::ranges::copy(spec.frontier_identity.as_bytes(), out_desc.frontier_identity);

        const std::size_t export_count = llama_context_activation_export_count(ctx);
        const auto ext_mtp = take_valid_inkling_external_mtp(ctx, spec.token_count);

        const std::size_t total_parts = export_count + (ext_mtp.has_value() ? 1U : 0U);
        if (total_parts == 0U) {
            reserve_bytes(std::size_t{0});
            return {};
        }
        if (total_parts > LLAMA_ACTIVATION_MAX_PARTS) {
            return fail_with(NativeExecutionError::ExportCopyFailed,
                             "live context exports exceed LLAMA_ACTIVATION_MAX_PARTS");
        }
        out_desc.part_count =
            static_cast<std::uint32_t>(total_parts); // bounded by: <= LLAMA_ACTIVATION_MAX_PARTS

        std::array<const ggml_tensor*, LLAMA_ACTIVATION_MAX_PARTS> tensors{};
        const auto total_bytes_res =
            collect_context_activation_exports(ctx, export_count, out_desc, tensors);
        if (!total_bytes_res.has_value()) {
            return std::unexpected(total_bytes_res.error());
        }
        std::size_t total_bytes = *total_bytes_res;

        std::size_t ext_mtp_offset = 0U;
        std::size_t ext_mtp_bytes = 0U;
        if (ext_mtp.has_value()) {
            const auto part_res = append_external_mtp_part(
                ExternalMtpPartSpec{
                    .n_embd = ext_mtp->n_embd,
                    .token_count = spec.token_count,
                    .ext_mtp_floats = ext_mtp->data.size(),
                    .total_bytes = total_bytes,
                },
                out_desc.parts[export_count]);
            if (!part_res.has_value()) {
                return std::unexpected(part_res.error());
            }
            ext_mtp_offset = part_res->offset;
            ext_mtp_bytes = part_res->bytes;
            total_bytes = part_res->next_total;
        }

        out_desc.payload_bytes = static_cast<std::uint64_t>(total_bytes);
        const std::span<std::byte> dst_span = reserve_bytes(total_bytes);
        if (dst_span.size() < total_bytes) {
            return fail_with(NativeExecutionError::ExportCopyFailed,
                             "activation export destination buffer is smaller than required");
        }

        const auto parsed_desc = from_native_activation_frame_desc(out_desc);
        if (!parsed_desc.has_value()) {
            return std::unexpected(parsed_desc.error());
        }

        std::expected<void, NativeExecutionFailure> copy_ok{};
        (void)std::ranges::find_if(
            std::views::iota(std::size_t{0}, export_count), [&](std::size_t idx) {
                const skippy::ActivationPartDescriptor& dst_part = parsed_desc->parts()[idx];
                if (dst_part.payload_bytes == 0U) return false;
                const ggml_tensor* const tensor = tensors[idx];
                const std::size_t axis = dst_part.token_axis.as_index();
                const auto total_tokens = skippy::narrow<std::size_t>(tensor->ne[axis]);
                if (!total_tokens.has_value() || *total_tokens == 0U) {
                    copy_ok = fail_with(NativeExecutionError::ExportCopyFailed,
                                        "live export tensor token axis extent is invalid");
                    return true;
                }
                auto copied = copy_batched_export_tensor(BatchedExportSliceTarget{
                    .source_tensor = tensor,
                    .destination_part = dst_part,
                    .batch_total_tokens = *total_tokens,
                    .request_token_offset = 0U,
                    .request_token_count = *total_tokens,
                    .destination_payload = dst_span,
                });
                if (!copied.has_value()) {
                    copy_ok = std::unexpected(std::move(copied).error());
                    return true;
                }
                return false;
            });
        if (!copy_ok.has_value()) return copy_ok;
        if (ext_mtp.has_value() && ext_mtp_bytes > 0U) {
            std::memcpy(dst_span.subspan(ext_mtp_offset, ext_mtp_bytes).data(),
                        ext_mtp->data.data(), ext_mtp_bytes);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(NativeExecutionFailure::out_of_memory());
    } catch (const std::exception& err) {
        return fail_from_exception(NativeExecutionError::ExportCopyFailed,
                                   "failed to read context activation frame", err);
    } catch (...) {
        return fail_with(NativeExecutionError::ExportCopyFailed,
                         "failed to read context activation frame");
    }
}

} // namespace

std::expected<void, NativeExecutionFailure>
read_context_activation_frame(llama_context* ctx, const ActivationFrameReadoutSpec& spec,
                              llama_activation_frame_desc& out_desc,
                              std::vector<std::byte>& out_payload) noexcept {
    return read_context_activation_frame_impl(ctx, spec, out_desc,
                                              [&](std::size_t needed) -> std::span<std::byte> {
                                                  out_payload.resize(needed);
                                                  return out_payload;
                                              });
}

std::expected<void, NativeExecutionFailure>
read_context_activation_frame_into(llama_context* ctx, const ActivationFrameReadoutSpec& spec,
                                   PreparedExport& out_export) noexcept {
    return read_context_activation_frame_impl(
        ctx, spec, out_export.desc, [&](std::size_t needed) -> std::span<std::byte> {
            const std::span<std::byte> span = out_export.reserve(needed);
            out_export.set_written(needed);
            return span;
        });
}
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
