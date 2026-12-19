#include "stage_execution.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace skippy {
namespace {

[[nodiscard]] StageExecutionError map_layout_error(ActivationLayoutError err) noexcept {
    switch (err) {
    case ActivationLayoutError::InvalidTokenAxis: return StageExecutionError::InvalidTokenAxis;
    case ActivationLayoutError::BufferTooSmall: return StageExecutionError::OutputCapacityTooSmall;
    case ActivationLayoutError::EmptyFrontier:
    case ActivationLayoutError::TooManyParts:
    case ActivationLayoutError::DuplicateIdentity:
    case ActivationLayoutError::InvalidRank:
    case ActivationLayoutError::InvalidBlockSpec:
    case ActivationLayoutError::UnalignedWidth:
    case ActivationLayoutError::DimensionMismatch:
    case ActivationLayoutError::StrideMismatch:
    case ActivationLayoutError::ByteCountOverflow:
    case ActivationLayoutError::UnplannedRequiredPart:
    case ActivationLayoutError::MissingRequiredPart:
    case ActivationLayoutError::PayloadRangeError:
    case ActivationLayoutError::PayloadOverlapOrGap:
    case ActivationLayoutError::ExpectedTokenInput:
    case ActivationLayoutError::MissingActivationInput:
    case ActivationLayoutError::SequenceCountMismatch:
    case ActivationLayoutError::TokenCountMismatch:
    case ActivationLayoutError::StageLayerMismatch:
    case ActivationLayoutError::FrontierIdentityMismatch:
    case ActivationLayoutError::InvalidDescriptorVersion:
    case ActivationLayoutError::UnresolvedDynamicDimension:
        return StageExecutionError::InvalidActivationLayout;
    }
    return StageExecutionError::InvalidActivationLayout;
}

[[nodiscard]] bool has_empty_parameter(std::span<const std::string_view> names) noexcept {
    return std::ranges::any_of(names, [](std::string_view name) noexcept { return name.empty(); });
}

[[nodiscard]] std::vector<TensorId> to_tensor_ids(std::span<const std::string_view> names) {
    std::vector<TensorId> ids;
    ids.reserve(names.size());
    std::ranges::transform(names, std::back_inserter(ids),
                           [](std::string_view name) { return TensorId{std::string{name}}; });
    return ids;
}

[[nodiscard]] ExecutionPhaseHint phase_hint_for(SingleStepKind kind) noexcept {
    switch (kind) {
    case SingleStepKind::Prefill: return ExecutionPhaseHint::Prefill;
    case SingleStepKind::Decode: return ExecutionPhaseHint::Decode;
    case SingleStepKind::Verify: return ExecutionPhaseHint::Auto;
    }
    return ExecutionPhaseHint::Auto;
}

[[nodiscard]] std::expected<StepTokenCount, StageExecutionError>
validate_single_step_geometry(const SingleStepRequest& request) noexcept {
    const std::expected<StepTokenCount, StageExecutionError> token_count =
        StepTokenCount::make(request.token_count);
    if (!token_count.has_value()) return std::unexpected(token_count.error());
    if (request.kind == SingleStepKind::Decode && token_count->count() != 1U) {
        return std::unexpected(StageExecutionError::TokenCountOverflow);
    }
    if (request.n_pos_per_embd <= 0) {
        return std::unexpected(StageExecutionError::ZeroPosDimensions);
    }
    if (request.session_n_past < 0) return std::unexpected(StageExecutionError::PositionOverflow);

    const std::optional<std::size_t> expected_positions = checked_mul<std::size_t>(
        token_count->count(), static_cast<std::size_t>(request.n_pos_per_embd)); // bounded by: > 0
    if (!expected_positions.has_value()) {
        return std::unexpected(StageExecutionError::PositionOverflow);
    }
    if ((!request.has_positions && request.position_count != 0U) ||
        (request.has_positions && request.position_count != *expected_positions)) {
        return std::unexpected(StageExecutionError::InvalidPositionSideband);
    }
    if (!request.has_positions &&
        token_count->as_i32() - 1 >
            std::numeric_limits<std::int32_t>::max() - request.session_n_past) {
        return std::unexpected(StageExecutionError::PositionOverflow);
    }
    if (request.kind == SingleStepKind::Verify &&
        request.output_token_capacity < token_count->count()) {
        return std::unexpected(StageExecutionError::OutputCapacityTooSmall);
    }
    return *token_count;
}

[[nodiscard]] std::expected<void, StageExecutionError>
validate_batch_item_readout(const BatchStageEnvironment& env, const BatchIterationItem& item) {
    if (!item.readout.has_value()) return {};
    if (!env.readout_capabilities.supports_causal_readout()) {
        return std::unexpected(StageExecutionError::CausalReadoutUnsupported);
    }
    if (item.sample_last) {
        return std::unexpected(StageExecutionError::ReadoutConflictsWithSampling);
    }
    return AdmittedReadoutRequest::make(*item.readout, env.readout_capabilities)
        .transform([](const AdmittedReadoutRequest&) noexcept {});
}

[[nodiscard]] std::expected<void, StageExecutionError>
validate_batch_item_positions(const BatchStageEnvironment& env, const BatchIterationItem& item,
                              StepTokenCount step_tokens) noexcept {
    if (item.session_n_past < 0) return std::unexpected(StageExecutionError::PositionOverflow);
    const auto pos_stride = static_cast<std::size_t>(env.n_pos_per_embd); // bounded by: > 0
    const std::optional<std::size_t> expected_positions =
        checked_mul<std::size_t>(step_tokens.count(), pos_stride);
    if (!expected_positions.has_value()) {
        return std::unexpected(StageExecutionError::PositionOverflow);
    }
    if (!item.positions.empty() && item.positions.size() != *expected_positions) {
        return std::unexpected(StageExecutionError::InvalidPositionSideband);
    }
    if (item.positions.empty() &&
        step_tokens.as_i32() - 1 > std::numeric_limits<std::int32_t>::max() - item.session_n_past) {
        return std::unexpected(StageExecutionError::PositionOverflow);
    }
    return {};
}

[[nodiscard]] std::expected<void, StageExecutionError>
validate_batch_item_inputs(const BatchStageEnvironment& env, const BatchIterationItem& item,
                           std::size_t running_tokens,
                           std::unordered_set<std::uint64_t>& seen_sessions) {
    if (item.context_id != env.context_id || item.stage_model_id != env.stage_model_id) {
        return std::unexpected(StageExecutionError::MismatchedContextOrStage);
    }
    if (!seen_sessions.insert(item.session_handle_id).second) {
        return std::unexpected(StageExecutionError::DuplicateLaneSession);
    }
    const std::expected<StepTokenCount, StageExecutionError> step_tokens =
        StepTokenCount::make(item.token_ids.size());
    if (!step_tokens.has_value()) return std::unexpected(step_tokens.error());
    constexpr auto kMaxBatchTokens =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (step_tokens->count() > kMaxBatchTokens - running_tokens) {
        return std::unexpected(StageExecutionError::TokenCountOverflow);
    }

    if (const auto pos_ok = validate_batch_item_positions(env, item, *step_tokens);
        !pos_ok.has_value()) {
        return pos_ok;
    }
    if (const auto readout_ok = validate_batch_item_readout(env, item); !readout_ok.has_value()) {
        return readout_ok;
    }

    const ActivationInputValidationRequest input_req{
        .boundary = env.input_boundary,
        .is_source_stage = !env.role.requires_activation_input(),
        .stage_layer_start = env.role.stage_range.start,
        .expected_token_count = step_tokens->count(),
        .expected_sequence_count = 1U,
        .input_desc = item.input_desc,
        .input_payload = item.input_payload,
    };
    if (const auto valid_in = validate_activation_frame_input(input_req); !valid_in.has_value()) {
        return std::unexpected(map_layout_error(valid_in.error()));
    }
    if (item.input_desc.has_value() && env.input_boundary.has_value() &&
        item.input_desc->get().parts().size() != env.input_boundary->get().parts().size()) {
        return std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
    }
    return {};
}

struct FrontierPlaneGeometry {
    std::size_t inner_bytes = 0;
    std::size_t outer_count = 0;
    std::size_t batch_plane_bytes = 0;
    std::size_t boundary_parts = 0;
};

[[nodiscard]] std::expected<void, StageExecutionError> append_frontier_request_slices(
    const ActivationPartDescriptor& first, const FrontierPlaneGeometry& geom,
    std::span<const BatchIterationItem> items, std::span<const std::size_t> token_offsets,
    std::size_t req_idx, BatchFrontierPartPlan& plan) {
    const BatchIterationItem& item = items[req_idx];
    if (!item.input_desc.has_value() ||
        item.input_desc->get().parts().size() != geom.boundary_parts) {
        return std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
    }
    const ActivationFrameDescriptor& req_desc = item.input_desc->get();
    const std::optional<std::size_t> req_part_idx =
        find_activation_part(req_desc.parts(), first.identity);
    if (!req_part_idx.has_value()) {
        return std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
    }
    const ActivationPartDescriptor& req_part = req_desc.parts()[*req_part_idx];
    const std::optional<std::size_t> req_plane_bytes =
        checked_mul<std::size_t>(geom.inner_bytes, item.token_ids.size());
    if (!req_plane_bytes.has_value()) {
        return std::unexpected(StageExecutionError::InvalidActivationLayout);
    }
    const std::optional<std::size_t> expected_req_bytes =
        checked_mul<std::size_t>(*req_plane_bytes, geom.outer_count);
    if (!expected_req_bytes.has_value() || !batch_parts_compatible(first, req_part) ||
        req_part.payload_bytes != *expected_req_bytes) {
        return std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
    }
    const std::optional<std::size_t> base_src_offset = narrow<std::size_t>(req_part.payload_offset);
    const std::optional<std::size_t> token_offset_bytes =
        checked_mul<std::size_t>(token_offsets[req_idx], geom.inner_bytes);
    if (!base_src_offset.has_value() || !token_offset_bytes.has_value()) {
        return std::unexpected(StageExecutionError::InvalidActivationLayout);
    }

    std::ranges::for_each(
        std::views::iota(std::size_t{0}, geom.outer_count), [&](std::size_t outer) {
            plan.copy_slices.push_back(BatchFrontierCopySlice{
                .request_index = req_idx,
                .source_offset_bytes = *base_src_offset + (outer * *req_plane_bytes),
                .destination_offset_bytes = (outer * geom.batch_plane_bytes) + *token_offset_bytes,
                .copy_bytes = *req_plane_bytes,
            });
        });

    plan.sequence_ids.push_back(item.sequence_id);
    plan.sequence_offsets.push_back(token_offsets[req_idx]);
    plan.sequence_pos_starts.push_back(item.positions.empty() ? item.session_n_past
                                                              : item.positions.front());
    return {};
}

[[nodiscard]] std::expected<BatchFrontierPartPlan, StageExecutionError>
plan_frontier_part(const ActivationFrameDescriptor& first_desc,
                   std::span<const BatchIterationItem> items,
                   std::span<const std::size_t> token_offsets,
                   const ActivationBoundarySpec& boundary, std::size_t part_index) {
    const ActivationIdentity planned_id = boundary.parts()[part_index].identity();
    const std::optional<std::size_t> first_idx =
        find_activation_part(first_desc.parts(), planned_id);
    if (!first_idx.has_value()) {
        return std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
    }
    const ActivationPartDescriptor& first = first_desc.parts()[*first_idx];
    const std::size_t token_axis = first.token_axis.as_index();
    if (token_axis >= first.rank.as_index()) {
        return std::unexpected(StageExecutionError::InvalidTokenAxis);
    }
    const std::optional<std::size_t> inner_bytes =
        narrow<std::size_t>(first.byte_strides[token_axis]);
    if (!inner_bytes.has_value() || *inner_bytes == 0U) {
        return std::unexpected(StageExecutionError::InvalidActivationLayout);
    }
    const std::optional<std::size_t> first_plane_bytes =
        checked_mul<std::size_t>(*inner_bytes, items[0].token_ids.size());
    const std::optional<std::size_t> first_payload_bytes = narrow<std::size_t>(first.payload_bytes);
    if (!first_plane_bytes.has_value() || *first_plane_bytes == 0U ||
        !first_payload_bytes.has_value() || (*first_payload_bytes % *first_plane_bytes) != 0U) {
        return std::unexpected(StageExecutionError::InvalidActivationLayout);
    }
    const std::size_t outer_count = *first_payload_bytes / *first_plane_bytes;
    const std::size_t total_tokens = token_offsets.back();
    const std::optional<std::size_t> batch_plane_bytes =
        checked_mul<std::size_t>(*inner_bytes, total_tokens);
    const std::optional<std::size_t> combined_bytes =
        batch_plane_bytes.has_value() ? checked_mul<std::size_t>(*batch_plane_bytes, outer_count)
                                      : std::nullopt;
    const std::optional<std::int64_t> total_tokens_i64 = narrow<std::int64_t>(total_tokens);
    if (!batch_plane_bytes.has_value() || !combined_bytes.has_value() ||
        !total_tokens_i64.has_value()) {
        return std::unexpected(StageExecutionError::InvalidActivationLayout);
    }

    std::array<std::int64_t, kMaxActivationDims> combined_dimensions = first.dimensions;
    combined_dimensions[token_axis] = *total_tokens_i64;
    const std::expected<PackedPartLayout, ActivationLayoutError> combined_layout =
        compute_packed_part_layout(first.block_spec, first.rank, combined_dimensions);
    if (!combined_layout.has_value()) {
        return std::unexpected(map_layout_error(combined_layout.error()));
    }
    const std::optional<std::size_t> total_payload_bytes =
        narrow<std::size_t>(combined_layout->payload_bytes);
    if (!total_payload_bytes.has_value() || *total_payload_bytes != *combined_bytes) {
        return std::unexpected(StageExecutionError::InvalidActivationLayout);
    }

    BatchFrontierPartPlan plan{
        .identity = first.identity,
        .block_spec = first.block_spec,
        .rank = first.rank,
        .token_axis = first.token_axis,
        .combined_dimensions = combined_dimensions,
        .byte_strides = combined_layout->byte_strides,
        .total_payload_bytes = *total_payload_bytes,
        .copy_slices = {},
        .sequence_ids = {},
        .sequence_offsets = {},
        .sequence_pos_starts = {},
    };
    plan.sequence_ids.reserve(items.size());
    plan.sequence_offsets.reserve(items.size());
    plan.sequence_pos_starts.reserve(items.size());
    plan.copy_slices.reserve(items.size() * outer_count);

    const FrontierPlaneGeometry geom{
        .inner_bytes = *inner_bytes,
        .outer_count = outer_count,
        .batch_plane_bytes = *batch_plane_bytes,
        .boundary_parts = boundary.parts().size(),
    };
    std::expected<void, StageExecutionError> part_status{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, items.size()), [&](std::size_t req_idx) {
            part_status =
                append_frontier_request_slices(first, geom, items, token_offsets, req_idx, plan);
            return !part_status.has_value();
        });
    if (!part_status.has_value()) return std::unexpected(part_status.error());
    return plan;
}

[[nodiscard]] std::expected<std::vector<BatchFrontierPartPlan>, StageExecutionError>
plan_batched_frontier(const BatchStageEnvironment& env, std::span<const BatchIterationItem> items,
                      std::span<const std::size_t> token_offsets) {
    const auto& first_input_desc = items[0].input_desc;
    if (!first_input_desc.has_value()) return std::vector<BatchFrontierPartPlan>{};
    if (!env.input_boundary.has_value()) {
        return std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
    }
    const ActivationFrameDescriptor& first_desc = first_input_desc->get();
    const ActivationBoundarySpec& boundary = env.input_boundary->get();
    if (first_desc.parts().size() != boundary.parts().size()) {
        return std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
    }

    std::vector<BatchFrontierPartPlan> part_plans;
    part_plans.reserve(boundary.parts().size());
    std::expected<void, StageExecutionError> status{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, boundary.parts().size()), [&](std::size_t part_idx) {
            const auto part_plan =
                plan_frontier_part(first_desc, items, token_offsets, boundary, part_idx);
            if (!part_plan.has_value()) {
                status = std::unexpected(part_plan.error());
                return true;
            }
            part_plans.push_back(*part_plan);
            return false;
        });
    if (!status.has_value()) return std::unexpected(status.error());
    return part_plans;
}

struct BatchValidationSummary {
    std::vector<std::size_t> offsets;
    StepTokenCount total_tokens;
    std::size_t sampled_count = 0;
    std::vector<ActivationFrameDescriptor> planned_outputs;
};

[[nodiscard]] std::expected<BatchValidationSummary, StageExecutionError>
validate_batch_items_and_environment(const BatchIterationRequest& request) {
    const BatchStageEnvironment& env = request.env;
    const bool request_logits = env.role.is_terminal_stage;
    const bool request_exports = env.role.emits_activation_frame;

    std::unordered_set<std::uint64_t> seen_sessions;
    seen_sessions.reserve(request.items.size());
    std::vector<std::size_t> offsets;
    offsets.reserve(request.items.size() + 1U);
    offsets.push_back(0U);
    std::size_t raw_total_tokens = 0;
    std::size_t sampled_count = 0;
    std::vector<ActivationFrameDescriptor> planned_outputs;

    std::expected<void, StageExecutionError> validation_status{};
    (void)std::ranges::find_if(request.items, [&](const BatchIterationItem& item) {
        validation_status = validate_batch_item_inputs(env, item, raw_total_tokens, seen_sessions);
        if (!validation_status.has_value()) return true;

        if (item.output_plan.has_value()) {
            const auto planned_out = plan_output_activation_frame(*item.output_plan);
            if (!planned_out.has_value()) {
                validation_status = std::unexpected(map_layout_error(planned_out.error()));
                return true;
            }
            if (request_exports && env.output_boundary.has_value() &&
                planned_out->parts().size() != env.output_boundary->get().parts().size()) {
                validation_status = std::unexpected(StageExecutionError::IncompatibleBatchFrontier);
                return true;
            }
            planned_outputs.push_back(*planned_out);
        }

        raw_total_tokens += item.token_ids.size();
        offsets.push_back(raw_total_tokens);
        if (item.sample_last && request_logits) ++sampled_count;
        return false;
    });
    if (!validation_status.has_value()) return std::unexpected(validation_status.error());

    if (request_exports && request.items.size() > 1U && !env.kv_unified) {
        return std::unexpected(StageExecutionError::ExportBatchRequiresUnifiedKv);
    }
    if (request_exports && request.items.size() > 1U && env.is_recurrent_or_hybrid) {
        return std::unexpected(StageExecutionError::ExportBatchDisallowedForRecurrentOrHybrid);
    }
    const std::expected<StepTokenCount, StageExecutionError> admitted_total =
        request_exports ? env.ubatch_limit.admit_total(raw_total_tokens)
                        : StepTokenCount::make(raw_total_tokens);
    if (!admitted_total.has_value()) {
        return std::unexpected(admitted_total.error());
    }
    if (sampled_count > request.sampled_output_capacity) {
        return std::unexpected(StageExecutionError::OutputCapacityTooSmall);
    }
    return BatchValidationSummary{
        .offsets = std::move(offsets),
        .total_tokens = *admitted_total,
        .sampled_count = sampled_count,
        .planned_outputs = std::move(planned_outputs),
    };
}

void populate_batch_item_layout(const BatchIterationItem& item, std::size_t req_idx,
                                const BatchStageEnvironment& env,
                                BatchIterationPlan::State& state) {
    const std::size_t req_offset = state.token_offsets[req_idx];
    const std::size_t req_tokens = item.token_ids.size();
    const std::size_t total_tokens = state.total_tokens;
    const auto n_pos_per_embd = static_cast<std::size_t>(env.n_pos_per_embd); // bounded by: > 0
    const bool request_logits = env.role.is_terminal_stage;
    const bool request_exports = env.role.emits_activation_frame;

    if (item.readout.has_value() && item.sampling_backend_enabled) {
        state.retire_backend_sampling_indices.push_back(req_idx);
    }

    std::ranges::copy(item.token_ids,
                      state.flat_tokens.begin() + static_cast<std::ptrdiff_t>(req_offset));

    std::ranges::for_each(std::views::iota(std::size_t{0}, req_tokens), [&](std::size_t tok_idx) {
        const std::size_t flat = req_offset + tok_idx;
        state.flat_sequence_ids[flat] = item.sequence_id;
        const bool is_last = tok_idx + 1U == req_tokens;
        const bool wants_logits =
            request_exports ||
            (request_logits && (item.sample_last || item.readout.has_value()) && is_last);
        state.flat_logits_flags[flat] = wants_logits ? std::uint8_t{1} : std::uint8_t{0};

        std::ranges::for_each(
            std::views::iota(std::size_t{0}, n_pos_per_embd), [&](std::size_t axis) {
                const std::size_t dst = (axis * total_tokens) + flat;
                if (!item.positions.empty()) {
                    state.flat_positions[dst] = item.positions[(axis * req_tokens) + tok_idx];
                } else {
                    const std::int32_t pos_val =
                        item.session_n_past +
                        static_cast<std::int32_t>(
                            tok_idx); // bounded by: validated <= INT32_MAX - n_past
                    state.flat_positions[dst] = axis == 3U ? 0 : pos_val;
                }
            });
    });

    const auto last_row = static_cast<std::int32_t>(state.token_offsets[req_idx + 1U] -
                                                    1U); // bounded by: total_tokens <= INT32_MAX
    if (item.sample_last && request_logits) {
        state.sampled_request_indices.push_back(req_idx);
        state.sampled_batch_rows.push_back(last_row);
    }
    if (item.readout.has_value() && request_logits) {
        state.readout_request_indices.push_back(req_idx);
        state.readout_batch_rows.push_back(last_row);
    }
}

struct ExportPayloadRange {
    std::size_t part_base_offset = 0;
    std::size_t part_payload_bytes = 0;
};

[[nodiscard]] std::expected<std::vector<ExportSliceOp>, StageExecutionError>
plan_strided_2d_export(const ExportSliceRequest& request, const ExportPayloadRange& range) {
    const ActivationPartDescriptor& part = request.destination_part;
    const ExportTensorGeometry& tensor = request.source_tensor;
    const std::size_t rank_dims = part.rank.as_index();
    const std::size_t token_axis = part.token_axis.as_index();

    if (tensor.byte_strides[0] != tensor.block_spec.type_bytes() ||
        tensor.dimensions[0] < part.dimensions[0]) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    const bool outer_dims_match = std::ranges::all_of(
        std::views::iota(std::size_t{1}, rank_dims), [&](std::size_t d) noexcept {
            return d == token_axis || tensor.dimensions[d] == part.dimensions[d];
        });
    if (!outer_dims_match) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    const auto row_bytes_u64 = part.block_spec.row_bytes(part.dimensions[0]);
    if (!row_bytes_u64.has_value()) {
        return std::unexpected(map_layout_error(row_bytes_u64.error()));
    }
    const std::optional<std::size_t> row_bytes = narrow<std::size_t>(*row_bytes_u64);
    const std::optional<std::size_t> rows_d1 =
        narrow<std::size_t>(rank_dims > 1U ? part.dimensions[1] : 1);
    const std::optional<std::size_t> d2 =
        narrow<std::size_t>(rank_dims > 2U ? part.dimensions[2] : 1);
    const std::optional<std::size_t> d3 =
        narrow<std::size_t>(rank_dims > 3U ? part.dimensions[3] : 1);
    const std::optional<std::size_t> nb1 = narrow<std::size_t>(tensor.byte_strides[1]);
    const std::optional<std::size_t> nb2 = narrow<std::size_t>(tensor.byte_strides[2]);
    const std::optional<std::size_t> nb3 = narrow<std::size_t>(tensor.byte_strides[3]);
    if (!row_bytes.has_value() || !rows_d1.has_value() || !d2.has_value() || !d3.has_value() ||
        !nb1.has_value() || !nb2.has_value() || !nb3.has_value()) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }

    const std::optional<std::size_t> plane_bytes = checked_mul<std::size_t>(*row_bytes, *rows_d1);
    const std::optional<std::size_t> op_count = checked_mul<std::size_t>(*d2, *d3);
    if (!plane_bytes.has_value() || !op_count.has_value()) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }

    std::vector<ExportSliceOp> ops;
    ops.reserve(*op_count);
    std::size_t dst_cursor = 0;

    std::ranges::for_each(std::views::iota(std::size_t{0}, *d3), [&](std::size_t i3) {
        std::ranges::for_each(std::views::iota(std::size_t{0}, *d2), [&](std::size_t i2) {
            const std::size_t off1 = (token_axis == 1U ? request.request_token_offset : 0U) * *nb1;
            const std::size_t off2 =
                (i2 + (token_axis == 2U ? request.request_token_offset : 0U)) * *nb2;
            const std::size_t off3 =
                (i3 + (token_axis == 3U ? request.request_token_offset : 0U)) * *nb3;
            ops.push_back(ExportSliceOp{
                .source_offset_bytes = off1 + off2 + off3,
                .destination_offset_bytes = range.part_base_offset + dst_cursor,
                .row_bytes = *row_bytes,
                .row_count = *rows_d1,
                .source_row_stride_bytes = *nb1,
                .destination_row_stride_bytes = *row_bytes,
            });
            dst_cursor += *plane_bytes;
        });
    });
    if (dst_cursor != range.part_payload_bytes) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    return ops;
}

struct PackedExportBounds {
    std::size_t part_base_offset = 0;
    std::size_t part_payload_bytes = 0;
    std::size_t inner_bytes = 0;
    std::size_t dst_plane_bytes = 0;
};

[[nodiscard]] std::expected<std::vector<ExportSliceOp>, StageExecutionError>
plan_packed_export(const ExportSliceRequest& request, const PackedExportBounds& bounds) {
    const ActivationPartDescriptor& part = request.destination_part;
    const ExportTensorGeometry& tensor = request.source_tensor;
    const std::size_t rank_dims = part.rank.as_index();
    const std::size_t token_axis = part.token_axis.as_index();

    if (tensor.byte_strides[0] != tensor.block_spec.type_bytes()) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    const bool non_token_dims_match = std::ranges::all_of(
        std::views::iota(std::size_t{0}, rank_dims), [&](std::size_t d) noexcept {
            return d == token_axis || tensor.dimensions[d] == part.dimensions[d];
        });
    if (!non_token_dims_match) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }

    const std::expected<PackedPartLayout, ActivationLayoutError> packed_part =
        compute_packed_part_layout(part.block_spec, part.rank, part.dimensions);
    if (!packed_part.has_value()) {
        return std::unexpected(map_layout_error(packed_part.error()));
    }
    const bool part_strides_match = std::ranges::all_of(
        std::views::iota(std::size_t{0}, rank_dims), [&](std::size_t d) noexcept {
            return part.byte_strides[d] == packed_part->byte_strides[d];
        });
    if (!part_strides_match || part.payload_bytes != packed_part->payload_bytes) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }

    std::size_t expected_outer_count = 1U;
    bool outer_valid = true;
    std::ranges::for_each(
        std::views::iota(token_axis + 1U, rank_dims), [&](std::size_t dim) noexcept {
            const std::optional<std::size_t> extent = narrow<std::size_t>(part.dimensions[dim]);
            const std::optional<std::size_t> prod =
                extent.has_value() ? checked_mul<std::size_t>(expected_outer_count, *extent)
                                   : std::nullopt;
            if (!prod.has_value()) {
                outer_valid = false;
                return;
            }
            expected_outer_count = *prod;
        });
    const std::size_t outer_count = bounds.part_payload_bytes / bounds.dst_plane_bytes;
    if (!outer_valid || outer_count != expected_outer_count) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    const std::optional<std::size_t> base_src_token_offset =
        checked_mul<std::size_t>(request.request_token_offset, bounds.inner_bytes);
    if (!base_src_token_offset.has_value()) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }

    std::vector<ExportSliceOp> ops;
    ops.reserve(outer_count);
    std::expected<void, StageExecutionError> outer_status{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, outer_count), [&](std::size_t outer) {
            std::size_t remainder = outer;
            std::size_t src_offset = *base_src_token_offset;
            (void)std::ranges::find_if(
                std::views::iota(token_axis + 1U, rank_dims), [&](std::size_t dim) noexcept {
                    const std::optional<std::size_t> dim_extent =
                        narrow<std::size_t>(part.dimensions[dim]);
                    const std::optional<std::size_t> dim_stride =
                        narrow<std::size_t>(tensor.byte_strides[dim]);
                    if (!dim_extent.has_value() || *dim_extent == 0U || !dim_stride.has_value()) {
                        outer_status =
                            std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
                        return true;
                    }
                    const std::size_t coord = remainder % *dim_extent;
                    remainder /= *dim_extent;
                    src_offset += coord * *dim_stride;
                    return false;
                });
            if (!outer_status.has_value()) return true;
            ops.push_back(ExportSliceOp{
                .source_offset_bytes = src_offset,
                .destination_offset_bytes =
                    bounds.part_base_offset + (outer * bounds.dst_plane_bytes),
                .row_bytes = bounds.dst_plane_bytes,
                .row_count = 1U,
                .source_row_stride_bytes = 0U,
                .destination_row_stride_bytes = 0U,
            });
            return false;
        });

    if (!outer_status.has_value()) return std::unexpected(outer_status.error());
    return ops;
}

} // namespace

std::expected<AdmittedParameterSet, StageExecutionError>
AdmittedParameterSet::make_admitted(std::span<const std::string_view> names) {
    if (names.empty() || has_empty_parameter(names)) {
        return std::unexpected(StageExecutionError::EmptyParameterName);
    }
    if (!std::ranges::is_sorted(names) || std::ranges::adjacent_find(names) != names.end()) {
        return std::unexpected(StageExecutionError::ParametersNotSortedOrUnique);
    }
    return AdmittedParameterSet{to_tensor_ids(names)};
}

std::expected<AdmittedParameterSet, StageExecutionError>
AdmittedParameterSet::canonicalize(std::span<const std::string_view> names) {
    if (has_empty_parameter(names)) {
        return std::unexpected(StageExecutionError::EmptyParameterName);
    }
    std::vector<std::string_view> sorted(names.begin(), names.end());
    std::ranges::sort(sorted);
    const auto unique_tail = std::ranges::unique(sorted);
    sorted.erase(unique_tail.begin(), unique_tail.end());
    return AdmittedParameterSet{to_tensor_ids(sorted)};
}

std::expected<StageExecutionContract, StageExecutionError>
StageExecutionContract::make(const Spec& spec) {
    if (spec.version != kSupportedVersion) {
        return std::unexpected(StageExecutionError::UnsupportedContractVersion);
    }
    auto decoder = AdmittedParameterSet::make_admitted(spec.decoder);
    if (!decoder.has_value()) return std::unexpected(decoder.error());

    std::optional<AdmittedParameterSet> embeddings;
    if (spec.decoder_embeddings.has_value()) {
        auto parsed = AdmittedParameterSet::make_admitted(*spec.decoder_embeddings);
        if (!parsed.has_value()) return std::unexpected(parsed.error());
        embeddings.emplace(std::move(*parsed));
    }

    std::vector<AuxiliaryProfileEntry> aux_entries;
    aux_entries.reserve(spec.auxiliary.size());
    std::int32_t expected_offset = 0;
    std::expected<void, StageExecutionError> aux_status{};
    (void)std::ranges::find_if(spec.auxiliary, [&](const AuxiliarySpec& aux) {
        if (aux.offset != expected_offset++) {
            aux_status = std::unexpected(StageExecutionError::InvalidAuxiliaryOffset);
            return true;
        }
        auto parsed = AdmittedParameterSet::make_admitted(aux.parameters);
        if (!parsed.has_value()) {
            aux_status = std::unexpected(parsed.error());
            return true;
        }
        aux_entries.push_back(
            AuxiliaryProfileEntry{.offset = aux.offset, .parameters = std::move(*parsed)});
        return false;
    });
    if (!aux_status.has_value()) return std::unexpected(aux_status.error());

    std::expected<AdmittedParameterSet, StageExecutionError> borrowed =
        spec.borrowed.has_value()
            ? AdmittedParameterSet::make_admitted(*spec.borrowed)
            : AdmittedParameterSet::canonicalize(std::span<const std::string_view>{});
    if (!borrowed.has_value()) return std::unexpected(borrowed.error());

    return StageExecutionContract{State{
        .version = spec.version,
        .range = spec.range,
        .decoder = std::move(*decoder),
        .decoder_embeddings = std::move(embeddings),
        .auxiliary = std::move(aux_entries),
        .borrowed = std::move(*borrowed),
    }};
}

std::expected<std::span<const TensorId>, StageExecutionError>
StageExecutionContract::expected_parameters(ExecutionProfileSelection selection) const& noexcept {
    switch (selection.kind()) {
    case ExecutionProfileKind::Decoder: return decoder_.parameters();
    case ExecutionProfileKind::DecoderEmbeddings:
        if (!decoder_embeddings_.has_value()) {
            return std::unexpected(StageExecutionError::MissingEmbeddingProfile);
        }
        return decoder_embeddings_->parameters();
    case ExecutionProfileKind::Auxiliary: {
        const std::optional<std::int32_t> off = selection.auxiliary_offset();
        if (!off.has_value() || *off < 0) {
            return std::unexpected(StageExecutionError::MissingAuxiliaryProfile);
        }
        const auto idx = static_cast<std::size_t>(*off); // bounded by: *off >= 0
        if (idx >= auxiliary_.size()) {
            return std::unexpected(StageExecutionError::MissingAuxiliaryProfile);
        }
        return auxiliary_[idx].parameters.parameters();
    }
    }
    return std::unexpected(StageExecutionError::MissingAuxiliaryProfile);
}

std::vector<TensorId> StageExecutionContract::resident_union() const {
    std::set<TensorId> all(decoder_.parameters().begin(), decoder_.parameters().end());
    if (decoder_embeddings_.has_value()) {
        all.insert(decoder_embeddings_->parameters().begin(),
                   decoder_embeddings_->parameters().end());
    }
    std::ranges::for_each(auxiliary_, [&](const AuxiliaryProfileEntry& entry) {
        all.insert(entry.parameters.parameters().begin(), entry.parameters.parameters().end());
    });
    all.insert(borrowed_.parameters().begin(), borrowed_.parameters().end());
    return {all.begin(), all.end()};
}

std::expected<void, StageExecutionError>
validate_execution_dependencies(const ExecutionDependencyCheckInputs& inputs) {
    if (!inputs.contract.has_value()) {
        return std::unexpected(StageExecutionError::MissingExecutionContract);
    }
    const StageExecutionContract& contract = inputs.contract->get();
    if (contract.version() != StageExecutionContract::kSupportedVersion ||
        contract.range() != inputs.stage_range) {
        return std::unexpected(StageExecutionError::ContractStageRangeMismatch);
    }

    const auto canonical_residents =
        AdmittedParameterSet::canonicalize(inputs.resident_tensor_names);
    if (!canonical_residents.has_value()) {
        return std::unexpected(canonical_residents.error());
    }
    const std::vector<TensorId> expected_union = contract.resident_union();
    if (!std::ranges::equal(canonical_residents->parameters(), expected_union)) {
        return std::unexpected(StageExecutionError::ResidentSetMismatch);
    }

    const auto expected_profile = contract.expected_parameters(inputs.profile);
    if (!expected_profile.has_value()) return std::unexpected(expected_profile.error());

    const auto canonical_realized = AdmittedParameterSet::canonicalize(inputs.realized_parameters);
    if (!canonical_realized.has_value()) return std::unexpected(canonical_realized.error());
    if (canonical_realized->empty() ||
        !std::ranges::equal(canonical_realized->parameters(), *expected_profile)) {
        return std::unexpected(StageExecutionError::RealizedDependencyMismatch);
    }
    return {};
}

std::expected<AdmittedReadoutRequest, StageExecutionError>
AdmittedReadoutRequest::make(const CausalReadoutSpec& spec,
                             const CausalReadoutCapabilities& capabilities) {
    if (!capabilities.supports_causal_readout()) {
        return std::unexpected(StageExecutionError::CausalReadoutUnsupported);
    }
    if (spec.token_ids.empty() || spec.token_ids.size() > kMaxCausalReadoutTokens) {
        return std::unexpected(StageExecutionError::InvalidReadoutRequest);
    }
    if (spec.output_capacity < spec.token_ids.size()) {
        return std::unexpected(StageExecutionError::OutputCapacityTooSmall);
    }
    if (capabilities.vocabulary_size <= 0) {
        return std::unexpected(StageExecutionError::ReadoutTokenOutOfVocabulary);
    }
    const bool in_vocab = std::ranges::all_of(spec.token_ids, [&](Token tok) noexcept {
        const auto raw = std::to_underlying(tok);
        return raw >= 0 && raw < capabilities.vocabulary_size;
    });
    if (!in_vocab) {
        return std::unexpected(StageExecutionError::ReadoutTokenOutOfVocabulary);
    }
    return AdmittedReadoutRequest{std::vector<Token>(spec.token_ids.begin(), spec.token_ids.end())};
}

std::expected<SingleStepPlan, StageExecutionError>
plan_single_step(const SingleStepRequest& request) {
    const std::expected<StepTokenCount, StageExecutionError> token_count =
        validate_single_step_geometry(request);
    if (!token_count.has_value()) return std::unexpected(token_count.error());

    const bool needs_activation = request.role.requires_activation_input();
    if (needs_activation && !request.activation_input.has_value()) {
        return std::unexpected(StageExecutionError::ActivationInputRequired);
    }
    if (request.activation_input.has_value()) {
        if (const auto valid_in = validate_activation_frame_input(*request.activation_input);
            !valid_in.has_value()) {
            return std::unexpected(map_layout_error(valid_in.error()));
        }
    }

    std::optional<ActivationFrameDescriptor> output_frame;
    if (request.activation_output.has_value()) {
        const auto planned = plan_output_activation_frame(*request.activation_output);
        if (!planned.has_value()) return std::unexpected(map_layout_error(planned.error()));
        output_frame.emplace(*planned);
    }

    return SingleStepPlan{
        .token_count = *token_count,
        .input_source =
            needs_activation ? StageInputSource::ActivationFrame : StageInputSource::Tokens,
        .phase_hint = phase_hint_for(request.kind),
        .request_logits = request.request_logits || request.want_predicted_token,
        .sample_output_token = request.want_predicted_token && request.role.is_terminal_stage,
        .emits_activation_frame = request.role.emits_activation_frame,
        .mtp_draft_budget = MtpDraftBudget::clamp(request.requested_mtp_draft_tokens),
        .output_frame = std::move(output_frame),
    };
}

std::expected<LegacyDecodeBatchPlan, StageExecutionError>
LegacyDecodeBatchPlan::from_parts(std::vector<Token> tokens, std::vector<std::int32_t> positions,
                                  std::vector<SequenceId> sequence_ids) noexcept {
    if (tokens.empty() || tokens.size() != positions.size() ||
        tokens.size() != sequence_ids.size()) {
        return std::unexpected(StageExecutionError::EmptyRequestBatch);
    }
    return LegacyDecodeBatchPlan{State{
        .tokens = std::move(tokens),
        .positions = std::move(positions),
        .sequence_ids = std::move(sequence_ids),
    }};
}

std::expected<LegacyDecodeBatchPlan, StageExecutionError>
plan_legacy_decode_batch(const LegacyDecodeBatchRequest& request) {
    if (request.sessions.empty()) return std::unexpected(StageExecutionError::EmptyRequestBatch);
    if (request.predicted_token_capacity < request.sessions.size()) {
        return std::unexpected(StageExecutionError::OutputCapacityTooSmall);
    }
    if (!narrow<std::int32_t>(request.sessions.size()).has_value()) {
        return std::unexpected(StageExecutionError::TokenCountOverflow);
    }
    if (request.role.requires_activation_input()) {
        return std::unexpected(StageExecutionError::InvalidStageRole);
    }

    std::unordered_set<std::uint64_t> seen_sessions;
    seen_sessions.reserve(request.sessions.size());
    std::vector<Token> tokens;
    std::vector<std::int32_t> positions;
    std::vector<SequenceId> sequence_ids;
    tokens.reserve(request.sessions.size());
    positions.reserve(request.sessions.size());
    sequence_ids.reserve(request.sessions.size());

    std::expected<void, StageExecutionError> status{};
    (void)std::ranges::find_if(request.sessions, [&](const LegacyDecodeSessionDescriptor& entry) {
        if (entry.context_id != request.expected_context_id ||
            entry.stage_model_id != request.expected_stage_model_id) {
            status = std::unexpected(StageExecutionError::MismatchedContextOrStage);
            return true;
        }
        if (!seen_sessions.insert(entry.session_handle_id).second) {
            status = std::unexpected(StageExecutionError::DuplicateLaneSession);
            return true;
        }
        if (entry.session_n_past < 0) {
            status = std::unexpected(StageExecutionError::PositionOverflow);
            return true;
        }
        tokens.push_back(entry.token_id);
        positions.push_back(entry.session_n_past);
        sequence_ids.push_back(entry.sequence_id);
        return false;
    });
    if (!status.has_value()) return std::unexpected(status.error());
    return LegacyDecodeBatchPlan::from_parts(std::move(tokens), std::move(positions),
                                             std::move(sequence_ids));
}

std::expected<BatchIterationPlan, StageExecutionError>
plan_batch_iteration(const BatchIterationRequest& request) {
    if (request.items.empty()) return std::unexpected(StageExecutionError::EmptyRequestBatch);
    if (request.env.n_pos_per_embd <= 0) {
        return std::unexpected(StageExecutionError::ZeroPosDimensions);
    }

    auto summary = validate_batch_items_and_environment(request);
    if (!summary.has_value()) return std::unexpected(summary.error());

    auto frontier_parts = plan_batched_frontier(request.env, request.items, summary->offsets);
    if (!frontier_parts.has_value()) return std::unexpected(frontier_parts.error());

    const std::size_t total_tokens = summary->total_tokens.count();
    const auto n_pos_per_embd =
        static_cast<std::size_t>(request.env.n_pos_per_embd); // bounded by: > 0
    const std::optional<std::size_t> total_pos_elems =
        checked_mul<std::size_t>(total_tokens, n_pos_per_embd);
    if (!total_pos_elems.has_value()) {
        return std::unexpected(StageExecutionError::PositionOverflow);
    }

    BatchIterationPlan::State state{
        .token_offsets = std::move(summary->offsets),
        .total_tokens = total_tokens,
        .flat_tokens = std::vector<Token>(total_tokens),
        .flat_positions = std::vector<std::int32_t>(*total_pos_elems),
        .flat_sequence_ids = std::vector<SequenceId>(total_tokens),
        .flat_logits_flags = std::vector<std::uint8_t>(total_tokens, 0U),
        .sampled_request_indices = {},
        .sampled_batch_rows = {},
        .readout_request_indices = {},
        .readout_batch_rows = {},
        .retire_backend_sampling_indices = {},
        .planned_outputs = std::move(summary->planned_outputs),
        .frontier_parts = std::move(*frontier_parts),
    };
    state.sampled_request_indices.reserve(summary->sampled_count);
    state.sampled_batch_rows.reserve(summary->sampled_count);

    std::ranges::for_each(
        std::views::iota(std::size_t{0}, request.items.size()), [&](std::size_t req_idx) {
            populate_batch_item_layout(request.items[req_idx], req_idx, request.env, state);
        });

    return BatchIterationPlan{std::move(state)};
}

std::expected<ExportSlicePlan, StageExecutionError>
plan_batched_export_copy(const ExportSliceRequest& request) {
    const ActivationPartDescriptor& part = request.destination_part;
    const ExportTensorGeometry& tensor = request.source_tensor;
    const std::size_t rank_dims = part.rank.as_index();
    const std::size_t token_axis = part.token_axis.as_index();

    if (token_axis >= rank_dims) {
        return std::unexpected(StageExecutionError::InvalidTokenAxis);
    }
    if (request.request_token_count == 0U) {
        return std::unexpected(StageExecutionError::EmptyTokenInput);
    }
    if (tensor.block_spec != part.block_spec) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    const bool dims_positive = std::ranges::all_of(
        std::views::iota(std::size_t{0}, rank_dims),
        [&](std::size_t d) noexcept { return part.dimensions[d] > 0 && tensor.dimensions[d] > 0; });
    if (!dims_positive ||
        std::cmp_not_equal(part.dimensions[token_axis], request.request_token_count)) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    if (std::cmp_not_equal(tensor.dimensions[token_axis], request.batch_total_tokens) ||
        request.request_token_offset > request.batch_total_tokens ||
        request.request_token_count > request.batch_total_tokens - request.request_token_offset) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }

    const std::optional<std::size_t> inner_bytes =
        narrow<std::size_t>(part.byte_strides[token_axis]);
    if (!inner_bytes.has_value() || *inner_bytes == 0U) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }
    const std::optional<std::size_t> dst_plane_bytes =
        checked_mul<std::size_t>(*inner_bytes, request.request_token_count);
    const std::optional<std::size_t> part_payload_bytes = narrow<std::size_t>(part.payload_bytes);
    const std::optional<std::size_t> part_base_offset = narrow<std::size_t>(part.payload_offset);
    if (!dst_plane_bytes.has_value() || *dst_plane_bytes == 0U || !part_payload_bytes.has_value() ||
        (*part_payload_bytes % *dst_plane_bytes) != 0U || !part_base_offset.has_value()) {
        return std::unexpected(StageExecutionError::ExportTensorShapeMismatch);
    }

    const bool packed_inner = std::ranges::all_of(
        std::views::iota(std::size_t{0}, token_axis + 1U),
        [&](std::size_t d) noexcept { return tensor.byte_strides[d] == part.byte_strides[d]; });
    if (!packed_inner) {
        if (token_axis == 0U) return std::unexpected(StageExecutionError::InvalidTokenAxis);
        auto ops = plan_strided_2d_export(request, ExportPayloadRange{
                                                       .part_base_offset = *part_base_offset,
                                                       .part_payload_bytes = *part_payload_bytes,
                                                   });
        if (!ops.has_value()) return std::unexpected(ops.error());
        return ExportSlicePlan{ExportSliceTransferKind::Strided2D, std::move(*ops)};
    }
    auto ops = plan_packed_export(request, PackedExportBounds{
                                               .part_base_offset = *part_base_offset,
                                               .part_payload_bytes = *part_payload_bytes,
                                               .inner_bytes = *inner_bytes,
                                               .dst_plane_bytes = *dst_plane_bytes,
                                           });
    if (!ops.has_value()) return std::unexpected(ops.error());
    return ExportSlicePlan{ExportSliceTransferKind::PackedPlanes, std::move(*ops)};
}

} // namespace skippy
