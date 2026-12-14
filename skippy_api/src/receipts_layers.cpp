#include "receipts_layers.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace skippy {
namespace {

constexpr int kMaxStateReadHops = 8;

enum class ValueClass : std::uint8_t {
    Constant,
    Clean,
    Taint,
    Opaque,
};

struct ValueInfo {
    ValueClass cls = ValueClass::Opaque;
    std::optional<ReceiptTokenAxis> axis;
    bool foreign = false;
};

struct AxisRule {
    enum class Kind : std::uint8_t { PerToken, Mixes, Unknown };
    Kind kind = Kind::Unknown;
    std::optional<ReceiptTokenAxis> axis;
};

[[nodiscard]] constexpr AxisRule keep_rule(std::optional<ReceiptTokenAxis> axis) noexcept {
    return AxisRule{.kind = AxisRule::Kind::PerToken, .axis = axis};
}

[[nodiscard]] constexpr AxisRule
mixes_rule(std::optional<ReceiptTokenAxis> axis_guess = std::nullopt) noexcept {
    return AxisRule{.kind = AxisRule::Kind::Mixes, .axis = axis_guess};
}

[[nodiscard]] constexpr AxisRule unknown_rule() noexcept {
    return AxisRule{.kind = AxisRule::Kind::Unknown, .axis = std::nullopt};
}

[[nodiscard]] constexpr std::optional<ReceiptTokenAxis> tracked_axis(std::size_t dim) noexcept {
    if (dim > static_cast<std::size_t>(ReceiptTokenAxis::kMaxTrackedAxis)) return std::nullopt;
    const auto res = ReceiptTokenAxis::make(static_cast<std::int32_t>(dim)); // bounded by: dim <= 3
    return res ? std::optional<ReceiptTokenAxis>{*res} : std::nullopt;
}

[[nodiscard]] constexpr bool is_view_op(ReceiptGraphOp op) noexcept {
    return op == ReceiptGraphOp::View || op == ReceiptGraphOp::Reshape ||
           op == ReceiptGraphOp::Permute || op == ReceiptGraphOp::Transpose;
}

[[nodiscard]] constexpr bool is_selection_op(ReceiptGraphOp op) noexcept {
    return op == ReceiptGraphOp::Argsort || op == ReceiptGraphOp::TopK;
}

[[nodiscard]] constexpr bool may_read_other_tokens(ReceiptGraphOp op) noexcept {
    return receipt_op_mixes_tokens(op) || op == ReceiptGraphOp::MulMat ||
           op == ReceiptGraphOp::SoftMax || op == ReceiptGraphOp::Concat;
}

[[nodiscard]] std::expected<void, ReceiptClassifyFailure>
validate_id_in_bounds(std::optional<ReceiptGraphNodeId> id, std::size_t count) {
    if (!id) return {};
    if (id->index() >= count) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::InvalidNodeReference,
            .message = "invalid node reference in receipt graph",
        });
    }
    return {};
}

[[nodiscard]] std::expected<void, ReceiptClassifyFailure>
validate_id_set(const ReceiptNodeIdSet& ids, std::size_t count) {
    std::expected<void, ReceiptClassifyFailure> status;
    std::ranges::for_each(ids, [&](ReceiptGraphNodeId id) {
        if (!status) return;
        status = validate_id_in_bounds(id, count);
    });
    return status;
}

[[nodiscard]] std::expected<void, ReceiptClassifyFailure>
validate_nodes_refs(std::span<const ReceiptGraphNode> nodes) {
    const std::size_t count = nodes.size();
    std::expected<void, ReceiptClassifyFailure> status;
    std::ranges::for_each(nodes, [&](const ReceiptGraphNode& node) {
        if (!status) return;
        status = validate_id_in_bounds(node.view_src, count);
        std::ranges::for_each(node.src, [&](std::optional<ReceiptGraphNodeId> src_id) {
            if (!status) return;
            status = validate_id_in_bounds(src_id, count);
        });
    });
    return status;
}

[[nodiscard]] std::expected<void, ReceiptClassifyFailure>
validate_layer_bounds_refs(std::span<const ReceiptLayerBounds> layers, std::size_t count) {
    std::expected<void, ReceiptClassifyFailure> status;
    std::ranges::for_each(layers, [&](const ReceiptLayerBounds& bounds) {
        if (!status) return;
        status = validate_id_in_bounds(bounds.entry, count).and_then([&] {
            return validate_id_in_bounds(bounds.exit, count);
        });
    });
    return status;
}

[[nodiscard]] std::expected<void, ReceiptClassifyFailure>
validate_graph_inputs(std::span<const ReceiptGraphNode> nodes, const ReceiptGraphFacts& facts) {
    if (facts.n_tokens < 0 || facts.n_seqs <= 0) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::InvalidGraphFacts,
            .message = "receipt graph facts require non-negative n_tokens and positive n_seqs",
        });
    }
    const std::size_t count = nodes.size();
    return validate_nodes_refs(nodes)
        .and_then([&] { return validate_layer_bounds_refs(facts.layers, count); })
        .and_then([&] { return validate_id_set(facts.state_storage, count); })
        .and_then([&] { return validate_id_set(facts.recurrent_storage, count); })
        .and_then([&] { return validate_id_set(facts.client_inputs, count); })
        .and_then([&] { return validate_id_set(facts.constant_inputs, count); })
        .and_then([&] { return validate_id_set(facts.output_indices, count); })
        .and_then([&] { return validate_id_set(facts.cell_indices, count); })
        .and_then([&] { return validate_id_set(facts.state_selectors, count); });
}

class GraphClassifier {
public:
    GraphClassifier(std::span<const ReceiptGraphNode> nodes, const ReceiptGraphFacts& facts)
        : nodes_(nodes), facts_(facts), single_(facts.n_tokens == 1),
          node_pos_(nodes.size(), std::nullopt) {
        std::ranges::for_each(
            std::views::iota(std::size_t{0}, nodes_.size()),
            [&nodes = nodes_, &node_pos = node_pos_, &graph_order = graph_order_](std::size_t i) {
                if (!nodes[i].in_graph) return;
                const auto id = ReceiptGraphNodeId::make(i);
                if (!id) return;
                node_pos[i] = graph_order.size();
                graph_order.push_back(*id);
            });
    }

    [[nodiscard]] std::expected<std::vector<ReceiptLayerPlan>, ReceiptClassifyFailure> run() {
        classify_outside_layers();
        std::vector<ReceiptLayerPlan> plans;
        std::optional<ReceiptLayerNumber> previous;
        std::expected<void, ReceiptClassifyFailure> status;

        std::ranges::for_each(facts_.layers, [&self = *this, &plans, &previous,
                                              &status](const ReceiptLayerBounds& bounds) {
            if (!status) return;
            const auto exit_id = bounds.exit;
            if (exit_id && !self.node_index(*exit_id)) {
                // Boundary past the stage: registered next-layer exit is never computed.
                return;
            }
            if (previous && bounds.layer.raw() != previous->raw() + 1) {
                status = std::unexpected(ReceiptClassifyFailure{
                    .code = ReceiptClassifyErrorCode::NonContiguousLayers,
                    .message = "the graph's layers are not contiguous",
                });
                return;
            }
            previous = bounds.layer;
            auto plan = self.classify_layer(bounds);
            if (!plan) {
                status = std::unexpected(ReceiptClassifyFailure{
                    .code = plan.error().code,
                    .message =
                        "layer " + std::to_string(bounds.layer.raw()) + ": " + plan.error().message,
                });
                return;
            }
            plans.push_back(std::move(*plan));
        });

        if (!status) return std::unexpected(status.error());
        if (plans.empty()) {
            return std::unexpected(ReceiptClassifyFailure{
                .code = ReceiptClassifyErrorCode::NoLayers,
                .message = "the graph has no layers",
            });
        }
        return plans;
    }

private:
    struct RotatedValue {
        ReceiptGraphNodeId value;
        ReceiptTokenAxis axis;
        std::size_t stride = 0;
    };

    struct SourceSummary {
        bool any_taint = false;
        bool any_opaque = false;
        bool any_clean = false;
        std::optional<ReceiptGraphNodeId> opaque_src;
        std::optional<ReceiptGraphNodeId> foreign_src;
    };

    struct SliceCandidate {
        std::optional<ReceiptStateSlice> slice;
        std::size_t offset = 0;
    };

    using ConsumerMap = std::unordered_map<ReceiptGraphNodeId, std::vector<ReceiptGraphNodeId>,
                                           ReceiptGraphNodeIdHash>;

    std::span<const ReceiptGraphNode> nodes_;
    const ReceiptGraphFacts& facts_;
    bool single_ = false;
    std::vector<ReceiptGraphNodeId> graph_order_;
    std::vector<std::optional<std::size_t>> node_pos_;
    std::vector<ValueInfo> outside_;

    bool in_layer_ = false;
    std::optional<ReceiptGraphNodeId> entry_;
    ValueInfo entry_info_{};
    std::unordered_map<ReceiptGraphNodeId, ValueInfo, ReceiptGraphNodeIdHash> local_;
    std::vector<ReceiptMatmulPlan> matmuls_;
    std::vector<ReceiptTensorValue> mixing_inputs_;
    std::vector<ReceiptStorePlan> stores_;
    std::vector<ReceiptTensorValue> mixing_outputs_;
    std::vector<ReceiptSelectionPlan> selections_;
    std::vector<ReceiptStatePlan> states_;
    std::vector<ReceiptGraphNodeId> unchecked_weights_;
    std::expected<void, ReceiptClassifyFailure> status_;

    [[nodiscard]] const ReceiptGraphNode& node_ref(ReceiptGraphNodeId id) const noexcept {
        return nodes_[id.index()];
    }

    [[nodiscard]] ReceiptGraphNodeId root_of(ReceiptGraphNodeId id) const noexcept {
        return node_ref(id).view_src.value_or(id);
    }

    [[nodiscard]] bool is_weight(ReceiptGraphNodeId id) const {
        const auto& n = node_ref(id);
        return !n.view_src.has_value() && n.is_weight && !facts_.constant_inputs.contains(id);
    }

    [[nodiscard]] bool is_state(ReceiptGraphNodeId id) const {
        return facts_.state_storage.contains(root_of(id));
    }

    [[nodiscard]] std::optional<std::size_t> node_index(ReceiptGraphNodeId id) const noexcept {
        return node_pos_[id.index()];
    }

    [[nodiscard]] std::optional<ReceiptTokenAxis> input_axis(ReceiptGraphNodeId id,
                                                             std::int64_t count) const noexcept {
        if (single_ || count == 1) return ReceiptTokenAxis::single();
        const auto ne = node_ref(id).layout.ne();
        std::optional<std::size_t> matched;
        std::ranges::for_each(std::array<std::size_t, 4>{3, 2, 1, 0},
                              [&matched, &ne, count](std::size_t dim) {
                                  if (!matched && ne[dim] == count) matched = dim;
                              });
        return matched ? tracked_axis(*matched) : std::nullopt;
    }

    [[nodiscard]] static ValueInfo uncommitted() noexcept {
        return ValueInfo{.cls = ValueClass::Opaque, .axis = std::nullopt, .foreign = true};
    }

    [[nodiscard]] ValueInfo leaf_info(ReceiptGraphNodeId id) const {
        if (is_weight(id)) {
            return ValueInfo{.cls = ValueClass::Constant, .axis = std::nullopt};
        }
        if (is_state(id)) {
            return ValueInfo{.cls = ValueClass::Opaque, .axis = std::nullopt};
        }
        if (facts_.client_inputs.contains(id)) {
            return ValueInfo{.cls = ValueClass::Clean, .axis = input_axis(id, facts_.n_tokens)};
        }
        if (facts_.constant_inputs.contains(id)) {
            return ValueInfo{.cls = ValueClass::Constant, .axis = std::nullopt};
        }
        if (facts_.output_indices.contains(id)) {
            return ValueInfo{
                .cls = ValueClass::Clean,
                .axis = input_axis(id, node_ref(id).layout.ne()[0]),
            };
        }
        if (facts_.state_selectors.contains(id) || facts_.cell_indices.contains(id)) {
            return ValueInfo{.cls = ValueClass::Opaque, .axis = std::nullopt};
        }
        return uncommitted();
    }

    [[nodiscard]] ValueInfo info(ReceiptGraphNodeId id) const {
        if (in_layer_) {
            const auto entry = entry_;
            if (entry && id == *entry) return entry_info_;
            if (const auto found = local_.find(id); found != local_.end()) {
                return found->second;
            }
        }
        if (const auto idx = node_index(id); idx && *idx < outside_.size()) {
            return outside_[*idx];
        }
        return leaf_info(id);
    }

    void fail(ReceiptClassifyErrorCode code, std::string message) {
        if (status_) {
            status_ = std::unexpected(
                ReceiptClassifyFailure{.code = code, .message = std::move(message)});
        }
    }

    // ---- Token axis rules ----

    [[nodiscard]] AxisRule agree(std::optional<ReceiptTokenAxis> ax, ReceiptGraphNodeId x,
                                 std::optional<ReceiptTokenAxis> ay, ReceiptGraphNodeId y) const {
        const auto& nx = node_ref(x);
        const auto& ny = node_ref(y);
        if (!ax || !ay) {
            const auto other = !ax ? ay : ax;
            return keep_rule(nx.layout.same_shape(ny.layout) ? other : std::nullopt);
        }
        if (ax->is_single() && ay->is_single()) {
            return keep_rule(ReceiptTokenAxis::single());
        }
        if (ax->is_single() || ay->is_single()) {
            const ReceiptTokenAxis axis = ax->is_single() ? *ay : *ax;
            const ReceiptGraphNodeId t = ax->is_single() ? y : x;
            return columns_of(node_ref(t).layout, axis) == 1 ? keep_rule(axis) : mixes_rule(axis);
        }
        const auto dim_x = ax->axis_index();
        const auto dim_y = ay->axis_index();
        if (ax == ay && dim_x && dim_y && nx.layout.ne()[*dim_x] == ny.layout.ne()[*dim_y]) {
            return keep_rule(ax);
        }
        return mixes_rule(ax);
    }

    [[nodiscard]] AxisRule binary_rule(ReceiptGraphNodeId node_id) const {
        const auto& node = node_ref(node_id);
        const auto src0 = node.src[0];
        const auto src1 = node.src[1];
        if (!src0 || !src1) return unknown_rule();
        const ValueInfo xi = info(*src0);
        const ValueInfo yi = info(*src1);
        if (yi.cls == ValueClass::Constant) {
            return keep_rule(xi.axis);
        }
        if (xi.cls == ValueClass::Constant) {
            const auto& ny = node_ref(*src1);
            if (const auto dim = yi.axis ? yi.axis->axis_index() : std::nullopt) {
                if (node.layout.ne()[*dim] != ny.layout.ne()[*dim]) {
                    return mixes_rule(yi.axis);
                }
            }
            if (yi.axis && yi.axis->is_single() &&
                ny.layout.element_count() != node.layout.element_count()) {
                return single_ ? keep_rule(ReceiptTokenAxis::single()) : mixes_rule();
            }
            return keep_rule(yi.axis);
        }
        return agree(xi.axis, *src0, yi.axis, *src1);
    }

    [[nodiscard]] AxisRule along_rows_rule(ReceiptGraphNodeId node_id) const {
        const auto src0 = node_ref(node_id).src[0];
        if (!src0) return unknown_rule();
        const std::optional<ReceiptTokenAxis> axis = info(*src0).axis;
        if (axis && axis->axis_index() == std::size_t{0} && node_ref(*src0).layout.ne()[0] > 1) {
            return mixes_rule(axis);
        }
        return keep_rule(axis);
    }

    [[nodiscard]] AxisRule logical_reshape_rule(ReceiptGraphNodeId src,
                                                std::optional<ReceiptTokenAxis> axis,
                                                ReceiptGraphNodeId out) const {
        const auto dim = axis ? axis->axis_index() : std::nullopt;
        if (!dim) return keep_rule(axis);
        const auto src_ne = node_ref(src).layout.ne();
        const auto out_ne = node_ref(out).layout.ne();
        const std::int64_t n = src_ne[*dim];
        if (n == 1) return keep_rule(ReceiptTokenAxis::single());

        std::optional<std::uint64_t> below = std::uint64_t{1};
        std::ranges::for_each(std::views::iota(std::size_t{0}, *dim),
                              [&below, &src_ne](std::size_t k) {
                                  if (!below) return;
                                  const auto u = narrow<std::uint64_t>(src_ne[k]);
                                  below = u ? checked_mul(*below, *u) : std::nullopt;
                              });
        if (!below) return keep_rule(std::nullopt);

        std::optional<std::uint64_t> prefix = std::uint64_t{1};
        std::optional<ReceiptTokenAxis> found;
        std::ranges::for_each(std::views::iota(std::size_t{0}, std::size_t{4}),
                              [&found, &prefix, &below, &out_ne, n](std::size_t b) {
                                  if (found || !prefix) return;
                                  if (*prefix == *below && out_ne[b] == n) {
                                      found = tracked_axis(b);
                                      return;
                                  }
                                  const auto u = narrow<std::uint64_t>(out_ne[b]);
                                  prefix = u ? checked_mul(*prefix, *u) : std::nullopt;
                              });
        return keep_rule(found);
    }

    struct RotationStrideQuery {
        std::array<std::int64_t, 4> x_ne;
        std::size_t dim = 0;
        std::uint64_t n_u64 = 0;
        std::size_t element_bytes = 0;
    };

    [[nodiscard]] std::optional<std::size_t> compute_rotation_stride(RotationStrideQuery q) const {
        std::optional<std::uint64_t> below = std::uint64_t{1};
        bool outer_not_one = false;
        std::ranges::for_each(std::views::iota(std::size_t{0}, std::size_t{4}),
                              [&below, &outer_not_one, &q](std::size_t b) {
                                  if (outer_not_one) return;
                                  if (b < q.dim) {
                                      const auto u = narrow<std::uint64_t>(q.x_ne[b]);
                                      below = (below && u) ? checked_mul(*below, *u) : std::nullopt;
                                  } else if (b > q.dim && q.x_ne[b] != 1) {
                                      outer_not_one = true;
                                  }
                              });
        if (outer_not_one || !below || (*below % q.n_u64) != 0ULL) return std::nullopt;
        const auto below_sz = narrow<std::size_t>(*below);
        return below_sz ? checked_mul(*below_sz, q.element_bytes) : std::nullopt;
    }

    [[nodiscard]] std::optional<RotatedValue> rotated_value(ReceiptGraphNodeId product_id) const {
        const auto& product = node_ref(product_id);
        if (product.op != ReceiptGraphOp::MulMat || product.view_src.has_value() ||
            !product.layout.is_contiguous()) {
            return std::nullopt;
        }
        const auto rot_opt = product.src[0];
        const auto rows_opt = product.src[1];
        if (!rot_opt || !rows_opt) return std::nullopt;
        const auto& rotation = node_ref(*rot_opt);
        const auto& rows = node_ref(*rows_opt);
        const std::int64_t n = rotation.layout.ne()[0];
        if (n <= 0) return std::nullopt;
        const auto n_u64 = narrow<std::uint64_t>(n);
        const auto n_sq = n_u64 ? checked_mul(*n_u64, *n_u64) : std::nullopt;
        if (!n_sq || info(*rot_opt).cls != ValueClass::Constant || rotation.layout.ne()[1] != n ||
            rotation.layout.element_count() != *n_sq) {
            return std::nullopt;
        }
        const auto x_opt = rows.src[0];
        if ((rows.op != ReceiptGraphOp::Reshape && rows.op != ReceiptGraphOp::Cont) ||
            rows.layout.ne()[0] != n || !x_opt) {
            return std::nullopt;
        }
        const ValueInfo xi = info(*x_opt);
        const auto x_axis = xi.axis;
        if ((xi.cls != ValueClass::Clean && xi.cls != ValueClass::Taint) || !x_axis) {
            return std::nullopt;
        }
        if (x_axis->is_single()) {
            return RotatedValue{.value = *x_opt, .axis = ReceiptTokenAxis::single(), .stride = 0};
        }
        const auto dim = x_axis->axis_index();
        if (!dim) return std::nullopt;
        const auto stride = compute_rotation_stride(RotationStrideQuery{
            .x_ne = node_ref(*x_opt).layout.ne(),
            .dim = *dim,
            .n_u64 = *n_u64,
            .element_bytes = product.layout.element_bytes(),
        });
        if (!stride) return std::nullopt;
        return RotatedValue{.value = *x_opt, .axis = *x_axis, .stride = *stride};
    }

    struct ViewExtentQuery {
        ReceiptTensorLayout layout;
        std::size_t axis_dim = 0;
        std::size_t stride = 0;
        std::size_t n_sz = 0;
        std::size_t offset = 0;
    };

    [[nodiscard]] bool check_view_extent(const ViewExtentQuery& q) const {
        const auto node_ne = q.layout.ne();
        const auto node_nb = q.layout.nb();
        std::optional<std::size_t> extent =
            checked_add(q.offset % q.stride, q.layout.element_bytes());
        const std::optional<std::size_t> stride_n = checked_mul(q.stride, q.n_sz);
        if (!extent || !stride_n || *stride_n == 0U) return false;

        bool invalid = false;
        std::ranges::for_each(
            std::views::iota(std::size_t{0}, std::size_t{4}),
            [&invalid, &extent, &node_ne, &node_nb, axis_dim = q.axis_dim, stride = q.stride,
             sn = *stride_n](std::size_t c) {
                if (invalid || c == axis_dim || node_ne[c] <= 1) return;
                if (node_nb[c] < stride) {
                    const auto span = narrow<std::size_t>(node_ne[c] - 1);
                    const auto add = span ? checked_mul(*span, node_nb[c]) : std::nullopt;
                    extent = (extent && add) ? checked_add(*extent, *add) : std::nullopt;
                    if (!extent) invalid = true;
                } else if ((node_nb[c] % sn) != 0U) {
                    invalid = true;
                }
            });
        return !invalid && extent && *extent <= q.stride;
    }

    [[nodiscard]] static AxisRule match_view_axis(const ReceiptTensorLayout& layout,
                                                  std::size_t stride, std::size_t n_sz,
                                                  std::size_t offset) {
        const auto node_ne = layout.ne();
        const auto node_nb = layout.nb();
        if (stride == 0U || ((offset / stride) % n_sz) != 0U) return mixes_rule();
        const auto n = static_cast<std::int64_t>(n_sz); // bounded by: caller ensures n > 1
        std::optional<std::size_t> b;
        bool subset = false;
        std::ranges::for_each(std::views::iota(std::size_t{0}, std::size_t{4}),
                              [&b, &subset, &node_nb, &node_ne, stride, n](std::size_t c) {
                                  if (node_nb[c] == stride && node_ne[c] == n && !b) {
                                      b = c;
                                  } else if (node_nb[c] == stride && node_ne[c] > 1 &&
                                             node_ne[c] < n) {
                                      subset = true;
                                  }
                              });
        if (!b) return subset ? mixes_rule() : keep_rule(std::nullopt);
        return keep_rule(tracked_axis(*b));
    }

    [[nodiscard]] AxisRule view_rule(ReceiptGraphNodeId node_id) const {
        const auto& node = node_ref(node_id);
        const ReceiptGraphNodeId root_id = root_of(node_id);
        const auto& root = node_ref(root_id);
        std::optional<ReceiptTokenAxis> a = info(root_id).axis;
        std::size_t stride = 0;
        std::optional<RotatedValue> rotated;
        if (!a) {
            rotated = rotated_value(root_id);
            if (rotated) {
                a = rotated->axis;
                stride = rotated->stride;
            }
        }
        if (a && a->is_single()) return keep_rule(ReceiptTokenAxis::single());
        const auto dim_a = a ? a->axis_index() : std::nullopt;
        if (!dim_a || !root.layout.is_contiguous()) return keep_rule(std::nullopt);

        const std::int64_t n =
            rotated ? node_ref(rotated->value).layout.ne()[*dim_a] : root.layout.ne()[*dim_a];
        if (!rotated) stride = root.layout.nb()[*dim_a];
        if (n == 1) return keep_rule(ReceiptTokenAxis::single());
        if (n == 0) {
            std::optional<std::size_t> zero_dim;
            const auto node_ne = node.layout.ne();
            std::ranges::for_each(std::views::iota(std::size_t{0}, std::size_t{4}),
                                  [&zero_dim, &node_ne](std::size_t c) {
                                      if (!zero_dim && node_ne[c] == 0) zero_dim = c;
                                  });
            return zero_dim ? keep_rule(tracked_axis(*zero_dim)) : keep_rule(std::nullopt);
        }

        const auto n_sz = static_cast<std::size_t>(n); // bounded by: n > 1 from layout ne >= 0
        const std::size_t offset = node.view_src ? node.layout.view_offset() : 0U;
        const AxisRule axis_match = match_view_axis(node.layout, stride, n_sz, offset);
        if (axis_match.kind != AxisRule::Kind::PerToken || !axis_match.axis) return axis_match;
        const auto axis_dim = axis_match.axis->axis_index();
        if (!axis_dim || !check_view_extent(ViewExtentQuery{
                             .layout = node.layout,
                             .axis_dim = *axis_dim,
                             .stride = stride,
                             .n_sz = n_sz,
                             .offset = offset,
                         })) {
            return keep_rule(std::nullopt);
        }
        return axis_match;
    }

    [[nodiscard]] static std::optional<ReceiptTokenAxis>
    matmul_guess(std::optional<ReceiptTokenAxis> bi_axis) noexcept {
        if (!bi_axis) return std::nullopt;
        if (bi_axis->is_single() || bi_axis->axis_index() >= std::size_t{1}) return bi_axis;
        return std::nullopt;
    }

    struct ConstantRhsMatmulQuery {
        ReceiptGraphNodeId lhs_id;
        std::optional<ReceiptTokenAxis> ai_axis;
        std::optional<ReceiptTokenAxis> guess;
    };

    [[nodiscard]] AxisRule matmul_constant_rhs_rule(ConstantRhsMatmulQuery q) const {
        if (q.ai_axis && q.ai_axis->axis_index() == std::size_t{0} &&
            node_ref(q.lhs_id).layout.ne()[0] > 1) {
            return mixes_rule(q.guess);
        }
        if (q.ai_axis && q.ai_axis->axis_index() == std::size_t{1}) {
            return keep_rule(node_ref(q.lhs_id).layout.ne()[1] == 1 ? ReceiptTokenAxis::single()
                                                                    : tracked_axis(0));
        }
        return keep_rule(q.ai_axis);
    }

    [[nodiscard]] AxisRule matmul_rule(ReceiptGraphNodeId node_id) const {
        const auto& node = node_ref(node_id);
        const auto src0 = node.src[0];
        const auto src1 = node.src[1];
        if (!src0 || !src1) return unknown_rule();
        const ValueInfo ai = info(*src0);
        const ValueInfo bi = info(*src1);
        const std::optional<ReceiptTokenAxis> guess = matmul_guess(bi.axis);

        if (ai.cls == ValueClass::Constant) {
            const bool contracts = bi.axis && bi.axis->axis_index() == std::size_t{0} &&
                                   node_ref(*src1).layout.ne()[0] > 1;
            return contracts ? mixes_rule(guess) : keep_rule(bi.axis);
        }
        if (bi.cls == ValueClass::Constant) {
            return matmul_constant_rhs_rule(ConstantRhsMatmulQuery{
                .lhs_id = *src0,
                .ai_axis = ai.axis,
                .guess = guess,
            });
        }
        if (ai.axis && ai.axis->is_single() && bi.axis && bi.axis->is_single()) {
            return keep_rule(ReceiptTokenAxis::single());
        }
        if (ai.axis && bi.axis && ai.axis == bi.axis) {
            const auto dim = ai.axis->axis_index();
            if (dim && *dim >= std::size_t{2} &&
                node_ref(*src0).layout.ne()[*dim] == node_ref(*src1).layout.ne()[*dim]) {
                return keep_rule(ai.axis);
            }
        }
        if (ai.axis && bi.axis && columns_of(node_ref(*src0).layout, *ai.axis) == 1 &&
            columns_of(node_ref(*src1).layout, *bi.axis) == 1) {
            return keep_rule(guess);
        }
        return mixes_rule(guess);
    }

    [[nodiscard]] AxisRule get_rows_output_rule(const ReceiptGraphNode& node,
                                                ReceiptGraphNodeId a_id,
                                                std::optional<ReceiptTokenAxis> ai_axis) const {
        const auto dim_a = ai_axis ? ai_axis->axis_index() : std::nullopt;
        if (dim_a && *dim_a != 1U && node_ref(a_id).layout.ne()[*dim_a] > 1) {
            return mixes_rule();
        }
        return keep_rule((single_ || node.layout.ne()[1] == 1) ? ReceiptTokenAxis::single()
                                                               : tracked_axis(1));
    }

    [[nodiscard]] AxisRule get_rows_rule(ReceiptGraphNodeId node_id) const {
        const auto& node = node_ref(node_id);
        const auto src0 = node.src[0];
        const auto src1 = node.src[1];
        if (!src0 || !src1) return unknown_rule();
        const ValueInfo ai = info(*src0);
        const ValueInfo ii = info(*src1);
        if (facts_.output_indices.contains(*src1)) {
            return get_rows_output_rule(node, *src0, ai.axis);
        }
        if (ai.cls == ValueClass::Constant) {
            const auto dim_i = ii.axis ? ii.axis->axis_index() : std::nullopt;
            if (!dim_i) return keep_rule(ii.axis);
            return keep_rule(*dim_i < 3U ? tracked_axis(*dim_i + 1U) : std::nullopt);
        }
        if (ii.cls == ValueClass::Constant) {
            const bool gathers_tokens = ai.axis && ai.axis->axis_index() == std::size_t{1} &&
                                        node_ref(*src0).layout.ne()[1] > 1;
            return gathers_tokens ? mixes_rule() : keep_rule(ai.axis);
        }
        if (ai.axis && ai.axis->is_single() && ii.axis && ii.axis->is_single()) {
            return keep_rule(ReceiptTokenAxis::single());
        }
        if ((ai.axis == tracked_axis(2) && ii.axis == tracked_axis(1)) ||
            (ai.axis == tracked_axis(3) && ii.axis == tracked_axis(2))) {
            return keep_rule(ai.axis);
        }
        const std::optional<ReceiptTokenAxis> guess =
            (ai.axis && ai.axis->axis_index() >= std::size_t{2}) ? ai.axis : std::nullopt;
        return mixes_rule(guess);
    }

    [[nodiscard]] AxisRule concat_rule(ReceiptGraphNodeId node_id) const {
        const auto& node = node_ref(node_id);
        const std::int32_t dim = node.op_param0;
        if (dim < 0 || dim >= 4) return unknown_rule();
        const auto dim_sz = static_cast<std::size_t>(dim); // bounded by: 0 <= dim < 4

        std::optional<ReceiptTokenAxis> axis = ReceiptTokenAxis::single();
        bool first = true;
        bool mixes = false;
        std::ranges::for_each(std::array<std::size_t, 2>{0, 1},
                              [&self = *this, &node, &axis, &first, &mixes, dim_sz](std::size_t i) {
                                  if (mixes) return;
                                  const auto s_opt = node.src[i];
                                  if (!s_opt) return;
                                  const ValueInfo si = self.info(*s_opt);
                                  if (si.cls == ValueClass::Constant) return;
                                  if (si.axis && si.axis->axis_index() == dim_sz &&
                                      self.node_ref(*s_opt).layout.ne()[dim_sz] > 1) {
                                      mixes = true;
                                      return;
                                  }
                                  if (!first && si.axis != axis) {
                                      mixes = true;
                                      return;
                                  }
                                  axis = si.axis;
                                  first = false;
                              });
        return mixes ? mixes_rule() : keep_rule(axis);
    }

    [[nodiscard]] AxisRule repeat_rule(const ReceiptGraphNode& node, ReceiptGraphNodeId x_id,
                                       std::optional<ReceiptTokenAxis> a0) const {
        if (const auto dim = a0 ? a0->axis_index() : std::nullopt) {
            if (node.layout.ne()[*dim] != node_ref(x_id).layout.ne()[*dim]) {
                return mixes_rule(a0);
            }
        }
        if (a0 && a0->is_single() &&
            node_ref(x_id).layout.element_count() != node.layout.element_count() && !single_) {
            return mixes_rule();
        }
        return keep_rule(a0);
    }

    [[nodiscard]] AxisRule glu_rule(ReceiptGraphNodeId node_id,
                                    std::optional<ReceiptTokenAxis> a0) const {
        const auto src0 = node_ref(node_id).src[0];
        if (!src0) return unknown_rule();
        if (const auto src1 = node_ref(node_id).src[1]) {
            const AxisRule both = agree(a0, *src0, info(*src1).axis, *src1);
            if (both.kind != AxisRule::Kind::PerToken) return both;
        }
        return along_rows_rule(node_id);
    }

    [[nodiscard]] AxisRule axis_restricted_rule(ReceiptGraphNodeId x_id,
                                                std::optional<ReceiptTokenAxis> a0,
                                                std::size_t allowed_dim) const {
        if (const auto dim = a0 ? a0->axis_index() : std::nullopt) {
            if (*dim != allowed_dim && node_ref(x_id).layout.ne()[*dim] > 1) {
                return mixes_rule(a0);
            }
        }
        return keep_rule(a0);
    }

    [[nodiscard]] AxisRule pad_rule(const ReceiptGraphNode& node, ReceiptGraphNodeId x_id,
                                    std::optional<ReceiptTokenAxis> a0) const {
        if (const auto dim = a0 ? a0->axis_index() : std::nullopt) {
            if (node.layout.ne()[*dim] != node_ref(x_id).layout.ne()[*dim]) {
                return mixes_rule(a0);
            }
        }
        return keep_rule(a0);
    }

    [[nodiscard]] AxisRule diag_or_tri_rule(ReceiptGraphNodeId x_id,
                                            std::optional<ReceiptTokenAxis> a0) const {
        if (const auto dim = a0 ? a0->axis_index() : std::nullopt) {
            if (*dim <= 1U && node_ref(x_id).layout.ne()[*dim] > 1) return mixes_rule(a0);
        }
        return keep_rule(a0);
    }

    [[nodiscard]] AxisRule sum_rule(ReceiptGraphNodeId x_id,
                                    std::optional<ReceiptTokenAxis> a0) const {
        return (!a0 || columns_of(node_ref(x_id).layout, *a0) > 1)
                   ? mixes_rule()
                   : keep_rule(ReceiptTokenAxis::single());
    }

    [[nodiscard]] AxisRule clean_rule(ReceiptGraphNodeId node_id) const {
        const auto& node = node_ref(node_id);
        const std::optional<ReceiptGraphNodeId> x_opt = node.src[0];
        const std::optional<ReceiptTokenAxis> a0 = x_opt ? info(*x_opt).axis : std::nullopt;
        switch (node.op) {
        case ReceiptGraphOp::Dup:
        case ReceiptGraphOp::Sqr:
        case ReceiptGraphOp::Sqrt:
        case ReceiptGraphOp::Log:
        case ReceiptGraphOp::Sin:
        case ReceiptGraphOp::Cos:
        case ReceiptGraphOp::Unary:
        case ReceiptGraphOp::Scale:
        case ReceiptGraphOp::Clamp:
        case ReceiptGraphOp::LeakyRelu:
        case ReceiptGraphOp::AddId: return keep_rule(a0);
        case ReceiptGraphOp::Cont:
        case ReceiptGraphOp::Cpy:
            if (!x_opt) return unknown_rule();
            return node_ref(*x_opt).layout.same_shape(node.layout)
                       ? keep_rule(a0)
                       : logical_reshape_rule(*x_opt, a0, node_id);
        case ReceiptGraphOp::Add:
        case ReceiptGraphOp::Sub:
        case ReceiptGraphOp::Mul:
        case ReceiptGraphOp::Div: return binary_rule(node_id);
        case ReceiptGraphOp::Glu: return glu_rule(node_id, a0);
        case ReceiptGraphOp::Norm:
        case ReceiptGraphOp::RmsNorm:
        case ReceiptGraphOp::L2Norm:
        case ReceiptGraphOp::SumRows:
        case ReceiptGraphOp::Mean:
        case ReceiptGraphOp::Argsort:
        case ReceiptGraphOp::TopK:
        case ReceiptGraphOp::Cumsum: return along_rows_rule(node_id);
        case ReceiptGraphOp::SoftMax:
            return node.src[1] ? unknown_rule() : along_rows_rule(node_id);
        case ReceiptGraphOp::GroupNorm:
            return x_opt ? axis_restricted_rule(*x_opt, a0, 3U) : unknown_rule();
        case ReceiptGraphOp::Sum: return x_opt ? sum_rule(*x_opt, a0) : unknown_rule();
        case ReceiptGraphOp::Rope:
            return x_opt ? axis_restricted_rule(*x_opt, a0, 2U) : unknown_rule();
        case ReceiptGraphOp::MulMat: return matmul_rule(node_id);
        case ReceiptGraphOp::GetRows: return get_rows_rule(node_id);
        case ReceiptGraphOp::Concat: return concat_rule(node_id);
        case ReceiptGraphOp::Repeat: return x_opt ? repeat_rule(node, *x_opt, a0) : unknown_rule();
        case ReceiptGraphOp::Pad: return x_opt ? pad_rule(node, *x_opt, a0) : unknown_rule();
        case ReceiptGraphOp::Diag:
        case ReceiptGraphOp::Tri: return x_opt ? diag_or_tri_rule(*x_opt, a0) : unknown_rule();
        case ReceiptGraphOp::View:
        case ReceiptGraphOp::Reshape:
        case ReceiptGraphOp::Permute:
        case ReceiptGraphOp::Transpose: return view_rule(node_id);
        default: return unknown_rule();
        }
    }

    [[nodiscard]] std::optional<ReceiptTokenAxis> mixing_axis(ReceiptGraphNodeId node_id) const {
        if (single_) return ReceiptTokenAxis::single();
        const auto& node = node_ref(node_id);
        if (node.op == ReceiptGraphOp::FlashAttnExt) {
            const auto src0 = node.src[0];
            if (!src0) return std::nullopt;
            const std::optional<ReceiptTokenAxis> q = info(*src0).axis;
            if (q == tracked_axis(1)) return tracked_axis(2);
            if (q && q->is_single()) return ReceiptTokenAxis::single();
            return std::nullopt;
        }
        if (receipt_op_mixes_tokens(node.op)) return std::nullopt;
        return clean_rule(node_id).axis;
    }

    // ---- Node classification ----

    [[nodiscard]] std::optional<ReceiptTensorValue>
    validate_expert_ids(const ReceiptGraphNode& node, std::optional<ReceiptTokenAxis> axis) {
        const auto ids_opt = node.src[2];
        if (!ids_opt) {
            fail(ReceiptClassifyErrorCode::UncommittedExperts,
                 "the experts of " + node.name + " come from a value nothing commits");
            return std::nullopt;
        }
        const ValueInfo ii = info(*ids_opt);
        if (ii.cls != ValueClass::Clean) {
            fail(ReceiptClassifyErrorCode::UncommittedExperts,
                 "the experts of " + node.name + " come from a value nothing commits");
            return std::nullopt;
        }
        const bool axis_ok = axis && (axis->axis_index() == std::size_t{2} || axis->is_single());
        const bool ids_ok =
            ii.axis && (ii.axis->axis_index() == std::size_t{1} || ii.axis->is_single());
        if ((!single_ && !(axis_ok && ids_ok)) || !ii.axis) {
            fail(ReceiptClassifyErrorCode::LostTokenAxis,
                 "cannot follow tokens through expert matmul " + node.name);
            return std::nullopt;
        }
        return ReceiptTensorValue{.node = *ids_opt, .axis = *ii.axis};
    }

    ValueInfo weight_matmul(ReceiptGraphNodeId node_id) {
        const auto& node = node_ref(node_id);
        const auto weight_opt = node.src[0];
        const auto x_opt = node.src[1];
        if (!weight_opt || !x_opt) return uncommitted();
        const ReceiptGraphNodeId weight_id = *weight_opt;
        const ReceiptGraphNodeId x_id = *x_opt;
        const ValueInfo xi = info(x_id);
        if (xi.cls == ValueClass::Opaque) {
            if (xi.foreign) {
                fail(ReceiptClassifyErrorCode::UncommittedInput,
                     "weight matmul " + node.name + " reads " + node_ref(x_id).name +
                         ", which nothing commits");
                return uncommitted();
            }
            return ValueInfo{.cls = ValueClass::Taint, .axis = std::nullopt};
        }
        if (xi.cls == ValueClass::Constant) {
            return ValueInfo{.cls = ValueClass::Constant, .axis = std::nullopt};
        }

        std::optional<ReceiptTensorValue> ids;
        const std::optional<ReceiptTokenAxis> axis = xi.axis;
        if (node.op == ReceiptGraphOp::MulMat) {
            const auto& weight = node_ref(weight_id);
            if (weight.layout.ne()[2] > 1 || weight.layout.ne()[3] > 1) {
                fail(ReceiptClassifyErrorCode::BatchedWeightMatmul,
                     "weight matmul " + node.name + " multiplies by a batched weight");
                return uncommitted();
            }
            if (axis && axis->axis_index() == std::size_t{0} && node_ref(x_id).layout.ne()[0] > 1) {
                fail(ReceiptClassifyErrorCode::ContractsOverTokens,
                     "weight matmul " + node.name + " contracts over tokens");
                return uncommitted();
            }
        } else {
            ids = validate_expert_ids(node, axis);
            if (!ids) return uncommitted();
        }
        if (!axis) {
            fail(ReceiptClassifyErrorCode::LostTokenAxis,
                 "cannot follow tokens into weight matmul " + node.name);
            return uncommitted();
        }
        if (in_layer_) {
            matmuls_.push_back(ReceiptMatmulPlan{
                .node = node_id,
                .weight = weight_id,
                .input = ReceiptTensorValue{.node = x_id, .axis = *axis},
                .output = ReceiptTensorValue{.node = node_id, .axis = *axis},
                .ids = ids,
                .router = false,
            });
        }
        return ValueInfo{.cls = ValueClass::Clean, .axis = axis};
    }

    ValueInfo cache_write(ReceiptGraphNodeId node_id) {
        const auto& node = node_ref(node_id);
        const auto src0 = node.src[0];
        const auto src1 = node.src[1];
        const auto src2 = node.src[2];
        if (!src0 || !src1 || !src2) return uncommitted();
        const ReceiptGraphNodeId source_id = *src0;
        const ReceiptGraphNodeId idx_id = *src1;
        const ReceiptGraphNodeId rows_id = *src2;
        const ValueInfo si = info(source_id);
        if (si.cls == ValueClass::Taint && facts_.recurrent_storage.contains(root_of(rows_id))) {
            if (info(idx_id).foreign) {
                fail(ReceiptClassifyErrorCode::UncommittedStateOrder,
                     "state write " + node.name + " orders its rows by " + node_ref(idx_id).name +
                         ", which nothing commits");
                return uncommitted();
            }
            return ValueInfo{.cls = ValueClass::Taint, .axis = std::nullopt};
        }
        if (si.cls != ValueClass::Clean) {
            std::string_view what = ", which is not a per-token value";
            if (si.cls == ValueClass::Taint) {
                what = ", a value computed inside a token-mixing region";
            } else if (si.foreign) {
                what = ", which nothing commits";
            }
            fail(ReceiptClassifyErrorCode::InvalidCacheWriteSource,
                 "cache write " + node.name + " stores " + node_ref(source_id).name +
                     std::string{what});
            return uncommitted();
        }
        if (node_ref(rows_id).layout.ne()[0] == 1) {
            fail(ReceiptClassifyErrorCode::TransposedVCache,
                 "the V cache is stored transposed; receipts need flash attention");
            return uncommitted();
        }
        if (!facts_.cell_indices.contains(idx_id)) {
            fail(ReceiptClassifyErrorCode::InvalidCellIndices,
                 "cache write " + node.name + " uses row indices that are not the tokens' cells");
            return uncommitted();
        }
        if (!si.axis || (si.axis->axis_index() != std::size_t{1} && !si.axis->is_single())) {
            fail(ReceiptClassifyErrorCode::LostTokenAxis,
                 "cannot follow tokens into cache write " + node.name);
            return uncommitted();
        }
        if (in_layer_) {
            stores_.push_back(ReceiptStorePlan{
                .node = node_id,
                .rows = rows_id,
                .source = ReceiptTensorValue{.node = source_id, .axis = *si.axis},
            });
        }
        return ValueInfo{.cls = ValueClass::Opaque, .axis = std::nullopt};
    }

    [[nodiscard]] SourceSummary summarize_sources(const ReceiptGraphNode& node) const {
        SourceSummary summary;
        std::ranges::for_each(std::views::iota(std::size_t{0}, std::size_t{5}),
                              [&self = *this, &node, &summary](std::size_t i) {
                                  const std::optional<ReceiptGraphNodeId> s_opt = node.src[i];
                                  if (!s_opt || (node.op == ReceiptGraphOp::Cpy && i == 1 &&
                                                 !self.is_state(*s_opt))) {
                                      return;
                                  }
                                  const ReceiptGraphNodeId s = *s_opt;
                                  const ValueInfo si = self.info(s);
                                  if (si.foreign && !summary.foreign_src) {
                                      summary.foreign_src = s;
                                  }
                                  switch (si.cls) {
                                  case ValueClass::Taint: summary.any_taint = true; break;
                                  case ValueClass::Opaque:
                                      summary.any_opaque = true;
                                      if (!summary.opaque_src) summary.opaque_src = s;
                                      break;
                                  case ValueClass::Clean: summary.any_clean = true; break;
                                  case ValueClass::Constant: break;
                                  }
                              });
        return summary;
    }

    ValueInfo classify_state_copy(const ReceiptGraphNode& node, ReceiptGraphNodeId src0_id) {
        const ValueInfo source = info(src0_id);
        if (source.foreign) {
            fail(ReceiptClassifyErrorCode::UncommittedStateSource,
                 "state write " + node.name + " stores " + node_ref(src0_id).name +
                     ", which nothing commits");
            return uncommitted();
        }
        if (source.cls == ValueClass::Taint) {
            return ValueInfo{.cls = ValueClass::Taint, .axis = std::nullopt};
        }
        if (source.cls == ValueClass::Clean) {
            fail(ReceiptClassifyErrorCode::PerTokenStateCopy,
                 "a per-token value is copied into persistent state by " + node.name);
            return uncommitted();
        }
        return ValueInfo{.cls = ValueClass::Opaque, .axis = std::nullopt};
    }

    ValueInfo classify_by_rule(ReceiptGraphNodeId node_id, const ReceiptGraphNode& node) {
        if (receipt_op_mixes_tokens(node.op)) {
            return ValueInfo{.cls = ValueClass::Taint, .axis = mixing_axis(node_id)};
        }
        const AxisRule rule = clean_rule(node_id);
        switch (rule.kind) {
        case AxisRule::Kind::PerToken:
            return ValueInfo{
                .cls = ValueClass::Clean,
                .axis = single_ ? std::optional<ReceiptTokenAxis>{ReceiptTokenAxis::single()}
                                : rule.axis,
            };
        case AxisRule::Kind::Mixes:
            return ValueInfo{
                .cls = ValueClass::Taint,
                .axis = single_ ? std::optional<ReceiptTokenAxis>{ReceiptTokenAxis::single()}
                                : rule.axis,
            };
        case AxisRule::Kind::Unknown: break;
        }
        fail(ReceiptClassifyErrorCode::UnsupportedOp,
             "op " + std::string{receipt_graph_op_name(node.op)} + " (node " + node.name +
                 ") is not in the receipt op table");
        return uncommitted();
    }

    ValueInfo classify(ReceiptGraphNodeId node_id) {
        const auto& node = node_ref(node_id);
        const std::optional<ReceiptGraphNodeId> src0 = node.src[0];
        if ((node.op == ReceiptGraphOp::MulMat || node.op == ReceiptGraphOp::MulMatId) && src0 &&
            is_weight(*src0)) {
            return weight_matmul(node_id);
        }
        const std::optional<ReceiptGraphNodeId> src2 = node.src[2];
        if (node.op == ReceiptGraphOp::SetRows && src2 && is_state(*src2)) {
            return cache_write(node_id);
        }
        const std::optional<ReceiptGraphNodeId> src1 = node.src[1];
        if (node.op == ReceiptGraphOp::Cpy && src1 && is_state(*src1)) {
            return src0 ? classify_state_copy(node, *src0) : uncommitted();
        }
        const SourceSummary s = summarize_sources(node);
        if (s.any_taint || (s.any_opaque && s.any_clean && may_read_other_tokens(node.op))) {
            if (s.foreign_src) {
                fail(ReceiptClassifyErrorCode::UncommittedMixingInput,
                     "token-mixing node " + node.name + " reads " + node_ref(*s.foreign_src).name +
                         ", which is neither persistent state nor a value the layer commits");
                return uncommitted();
            }
            return ValueInfo{.cls = ValueClass::Taint, .axis = mixing_axis(node_id)};
        }
        if (s.any_opaque) {
            if (!s.any_clean) {
                return ValueInfo{
                    .cls = ValueClass::Opaque,
                    .axis = std::nullopt,
                    .foreign = s.foreign_src.has_value(),
                };
            }
            const std::string opaque_name = s.opaque_src ? node_ref(*s.opaque_src).name : "";
            fail(ReceiptClassifyErrorCode::OpaqueGlueInput,
                 "glue node " + node.name + " reads " + opaque_name +
                     ", which nothing commits and the client cannot compute");
            return uncommitted();
        }
        if (!s.any_clean) {
            return ValueInfo{.cls = ValueClass::Constant, .axis = std::nullopt};
        }
        return classify_by_rule(node_id, node);
    }

    void classify_outside_layers() {
        outside_.assign(graph_order_.size(), ValueInfo{});
        in_layer_ = false;
        std::ranges::for_each(std::views::iota(std::size_t{0}, graph_order_.size()),
                              [&self = *this](std::size_t i) {
                                  ValueInfo v = self.classify(self.graph_order_[i]);
                                  if (v.cls == ValueClass::Taint) {
                                      v = uncommitted();
                                  }
                                  self.outside_[i] = v;
                              });
        status_ = {};
    }

    // ---- One layer ----

    void collect_weights(ReceiptGraphNodeId id, ReceiptNodeIdSet& weights,
                         ReceiptNodeIdSet& seen) const {
        if (!seen.insert(id).second) return;
        if (is_weight(id)) {
            weights.insert(id);
            return;
        }
        const ValueClass cls = info(id).cls;
        if (cls != ValueClass::Constant && cls != ValueClass::Opaque) return;
        const auto& node = node_ref(id);
        std::ranges::for_each(
            node.src, [&self = *this, &weights, &seen](std::optional<ReceiptGraphNodeId> src_id) {
                if (src_id) self.collect_weights(*src_id, weights, seen);
            });
        if (node.view_src) {
            collect_weights(*node.view_src, weights, seen);
        }
    }

    [[nodiscard]] bool views_rotation(ReceiptGraphNodeId id) const {
        const ReceiptGraphNodeId root_id = root_of(id);
        const auto& node = node_ref(id);
        const auto& root = node_ref(root_id);
        return node.view_src.has_value() && node.layout.view_offset() == 0U &&
               node.layout.is_contiguous() &&
               node.layout.element_count() == root.layout.element_count() &&
               rotated_value(root_id).has_value();
    }

    [[nodiscard]] ReceiptGraphNodeId unwrap_region_view(ReceiptGraphNodeId id,
                                                        std::size_t hops_left) const {
        if (hops_left == 0U) return id;
        const auto& node = node_ref(id);
        const auto src0 = node.src[0];
        if (!is_view_op(node.op) || !src0) return id;
        const ValueInfo src_info = info(*src0);
        if (src_info.cls != ValueClass::Taint) return id;
        if (!src_info.axis.has_value() && views_rotation(id)) return id;
        return unwrap_region_view(*src0, hops_left - 1U);
    }

    [[nodiscard]] std::optional<ReceiptTensorValue> region_output(ReceiptGraphNodeId start) {
        const ReceiptGraphNodeId id = unwrap_region_view(start, nodes_.size());
        const auto& node = node_ref(id);
        const ValueInfo v = info(id);
        if (node.view_src.has_value() && !views_rotation(id)) {
            fail(ReceiptClassifyErrorCode::MixingOutputIsView,
                 "token-mixing output " + node.name + " is a view");
            return std::nullopt;
        }
        if (!v.axis) {
            fail(ReceiptClassifyErrorCode::LostTokenAxis,
                 "cannot follow tokens out of token-mixing output " + node.name);
            return std::nullopt;
        }
        return ReceiptTensorValue{.node = id, .axis = *v.axis};
    }

    struct RegionScanState {
        ReceiptNodeIdSet unchecked;
        ReceiptNodeIdSet layer_weights;
        ReceiptNodeIdSet seen_inputs;
        ReceiptNodeIdSet seen_sources;
        std::vector<ReceiptGraphNodeId> inputs;
    };

    void scan_region_node(ReceiptGraphNodeId node_id, RegionScanState& state) {
        const auto local_it = local_.find(node_id);
        const bool taint = local_it != local_.end() && local_it->second.cls == ValueClass::Taint;
        std::ranges::for_each(
            node_ref(node_id).src,
            [&self = *this, taint, &state](std::optional<ReceiptGraphNodeId> src_opt) {
                if (!src_opt) return;
                const ReceiptGraphNodeId src_id = *src_opt;
                if (self.is_weight(src_id)) {
                    state.layer_weights.insert(src_id);
                }
                if (!taint) return;
                const ValueInfo si = self.info(src_id);
                if (si.cls == ValueClass::Constant || si.cls == ValueClass::Opaque) {
                    self.collect_weights(src_id, state.unchecked, state.seen_sources);
                } else if (si.cls == ValueClass::Clean && state.seen_inputs.insert(src_id).second) {
                    if (!si.axis) {
                        self.fail(ReceiptClassifyErrorCode::LostTokenAxis,
                                  "cannot follow tokens into token-mixing input " +
                                      self.node_ref(src_id).name);
                        return;
                    }
                    state.inputs.push_back(src_id);
                }
            });
    }

    void check_unchecked_weight_budget(const RegionScanState& state) {
        std::size_t total = 0;
        std::size_t hidden = 0;
        std::ranges::for_each(state.layer_weights, [&self = *this, &total](ReceiptGraphNodeId w) {
            total += self.node_ref(w).layout.byte_size();
        });
        std::ranges::for_each(state.unchecked, [&self = *this, &hidden](ReceiptGraphNodeId w) {
            hidden += self.node_ref(w).layout.byte_size();
            self.unchecked_weights_.push_back(w);
        });
        std::ranges::sort(unchecked_weights_,
                          [&self = *this](ReceiptGraphNodeId a, ReceiptGraphNodeId b) {
                              return std::pair{std::string_view{self.node_ref(a).name}, a.index()} <
                                     std::pair{std::string_view{self.node_ref(b).name}, b.index()};
                          });
        if (static_cast<double>(hidden) >
            kMaxUncheckedWeightFraction * static_cast<double>(total)) {
            fail(ReceiptClassifyErrorCode::TooManyUncheckedWeights,
                 "token-mixing ops read " + std::to_string(hidden) + " of the layer's " +
                     std::to_string(total) + " weight bytes, more than receipts leave unchecked");
        }
    }

    void find_regions(std::size_t lo, std::size_t hi, ReceiptGraphNodeId exit_id) {
        RegionScanState state;
        std::ranges::for_each(std::views::iota(lo + 1U, hi + 1U),
                              [&self = *this, &state](std::size_t i) {
                                  self.scan_region_node(self.graph_order_[i], state);
                              });

        std::ranges::stable_sort(state.inputs,
                                 [&self = *this](ReceiptGraphNodeId a, ReceiptGraphNodeId b) {
                                     const auto ia = self.node_index(a);
                                     const auto ib = self.node_index(b);
                                     return std::pair{ia.has_value(), ia.value_or(0U)} <
                                            std::pair{ib.has_value(), ib.value_or(0U)};
                                 });
        std::ranges::for_each(state.inputs, [&self = *this](ReceiptGraphNodeId id) {
            if (const auto axis = self.info(id).axis) {
                self.mixing_inputs_.push_back(ReceiptTensorValue{.node = id, .axis = *axis});
            }
        });

        ReceiptNodeIdSet seen_outputs;
        std::ranges::for_each(matmuls_, [&self = *this, &seen_outputs](const ReceiptMatmulPlan& m) {
            if (self.info(m.input.node).cls != ValueClass::Taint) return;
            const std::optional<ReceiptTensorValue> out = self.region_output(m.input.node);
            if (out && seen_outputs.insert(out->node).second) {
                self.mixing_outputs_.push_back(*out);
            }
        });

        if (info(exit_id).cls == ValueClass::Taint) {
            fail(ReceiptClassifyErrorCode::MixingReachesLayerExit,
                 "token mixing reaches the layer output without a weight matmul");
        }
        check_unchecked_weight_budget(state);
    }

    // ---- Recurrent state planning ----

    [[nodiscard]] std::optional<ReceiptGraphNodeId> read_storage(ReceiptGraphNodeId id,
                                                                 int hops_left) const {
        if (hops_left <= 0) return std::nullopt;
        if (facts_.recurrent_storage.contains(id)) return id;
        const auto& node = node_ref(id);
        if (const auto view_src = node.view_src) return read_storage(*view_src, hops_left - 1);
        const auto src0 = node.src[0];
        if ((node.op == ReceiptGraphOp::GetRows || node.op == ReceiptGraphOp::Cont ||
             node.op == ReceiptGraphOp::Dup) &&
            src0) {
            return read_storage(*src0, hops_left - 1);
        }
        return std::nullopt;
    }

    [[nodiscard]] std::optional<ReceiptTokenAxis>
    sequence_axis(ReceiptGraphNodeId id) const noexcept {
        if (facts_.n_seqs == 1) return ReceiptTokenAxis::single();
        const auto ne = node_ref(id).layout.ne();
        std::optional<std::size_t> matched;
        std::ranges::for_each(std::array<std::size_t, 4>{3, 2, 1, 0},
                              [&matched, &ne](std::size_t dim) {
                                  if (!matched && ne[dim] != 1) matched = dim;
                              });
        if (!matched || ne[*matched] != facts_.n_seqs) return std::nullopt;
        return tracked_axis(*matched);
    }

    [[nodiscard]] std::optional<ReceiptGraphNodeId>
    written_destination(ReceiptGraphNodeId node_id) const {
        const auto& node = node_ref(node_id);
        std::optional<ReceiptGraphNodeId> dst;
        if (node.op == ReceiptGraphOp::Cpy) {
            dst = node.src[1];
        } else if (node.op == ReceiptGraphOp::SetRows) {
            dst = node.src[2];
        }
        if (dst && facts_.recurrent_storage.contains(root_of(*dst))) {
            return dst;
        }
        return std::nullopt;
    }

    struct KeptSliceDims {
        std::array<std::int64_t, 4> ne{1, 1, 1, 1};
        std::array<std::size_t, 4> nb{0, 0, 0, 0};
        std::size_t kept = 0;
        std::optional<std::size_t> axis_dim;
        std::size_t extent = 0;
        bool valid = false;
    };

    struct SliceRowBounds {
        std::size_t row = 0;
        std::size_t element = 0;
    };

    [[nodiscard]] bool append_slice_dim(KeptSliceDims& out, std::optional<std::size_t>& extent,
                                        std::int64_t dim_ne, std::size_t dim_nb,
                                        std::size_t row) const {
        if (dim_ne <= 0) return false;
        if (dim_ne == 1) return true;
        if (dim_nb >= row) {
            if ((dim_nb % row) != 0U) return false;
            if (dim_nb != row || dim_ne != facts_.n_seqs || facts_.n_seqs == 1 || out.axis_dim) {
                return true; // snapshots: the most recent is the first
            }
            out.axis_dim = out.kept;
        } else {
            const auto span = narrow<std::size_t>(dim_ne - 1);
            const auto add = span ? checked_mul(*span, dim_nb) : std::nullopt;
            extent = (extent && add) ? checked_add(*extent, *add) : std::nullopt;
            if (!extent) return false;
        }
        if (out.kept >= 4U) return false;
        out.ne[out.kept] = dim_ne;
        out.nb[out.kept] = dim_nb;
        ++out.kept;
        return true;
    }

    [[nodiscard]] static bool fill_trailing_slice_strides(KeptSliceDims& out, std::size_t element) {
        bool invalid = false;
        std::ranges::for_each(
            std::views::iota(out.kept, std::size_t{4}), [&out, &invalid, element](std::size_t d) {
                if (invalid) return;
                if (d == 0U) {
                    out.nb[d] = element;
                    return;
                }
                const auto prev_ne = narrow<std::size_t>(out.ne[d - 1U]);
                const auto next = prev_ne ? checked_mul(out.nb[d - 1U], *prev_ne) : std::nullopt;
                if (!next) {
                    invalid = true;
                    return;
                }
                out.nb[d] = *next;
            });
        return !invalid;
    }

    [[nodiscard]] KeptSliceDims collect_kept_slice_dims(const ReceiptTensorLayout& dst_layout,
                                                        SliceRowBounds bounds) const {
        KeptSliceDims out;
        std::optional<std::size_t> extent = bounds.element;
        bool valid = true;
        const auto dst_ne = dst_layout.ne();
        const auto dst_nb = dst_layout.nb();

        std::ranges::for_each(std::views::iota(std::size_t{0}, std::size_t{4}),
                              [&self = *this, &out, &extent, &valid, &dst_ne, &dst_nb,
                               row = bounds.row](std::size_t d) {
                                  if (!valid) return;
                                  valid =
                                      self.append_slice_dim(out, extent, dst_ne[d], dst_nb[d], row);
                              });
        if (!valid || !extent || !fill_trailing_slice_strides(out, bounds.element)) return out;
        out.extent = *extent;
        out.valid = true;
        return out;
    }

    [[nodiscard]] SliceCandidate left_slice(ReceiptGraphNodeId dst_id) const {
        const auto& dst = node_ref(dst_id);
        const auto& storage = node_ref(root_of(dst_id));
        const std::size_t row = storage.layout.nb()[1];
        const std::size_t element = storage.layout.element_bytes();
        const std::size_t offset = dst.view_src ? dst.layout.view_offset() : 0U;
        const SliceCandidate empty{.slice = std::nullopt, .offset = offset};

        if (facts_.n_seqs <= 0 || row == 0U || element == 0U ||
            dst.layout.scalar_type() != storage.layout.scalar_type() ||
            dst.layout.nb()[0] != element || storage.layout.ne()[2] != 1 ||
            storage.layout.ne()[3] != 1) {
            return empty;
        }
        const KeptSliceDims dims =
            collect_kept_slice_dims(dst.layout, SliceRowBounds{.row = row, .element = element});
        if (!dims.valid) return empty;

        const auto seq_span = narrow<std::size_t>(facts_.n_seqs - 1);
        const auto seq_bytes = seq_span ? checked_mul(*seq_span, row) : std::nullopt;
        const auto end_base = seq_bytes ? checked_add(offset, *seq_bytes) : std::nullopt;
        const auto end = end_base ? checked_add(*end_base, dims.extent) : std::nullopt;
        const auto row_end = checked_add(offset % row, dims.extent);
        if (!end || !row_end || *row_end > row || *end > storage.layout.byte_size()) {
            return empty;
        }
        std::optional<ReceiptTokenAxis> axis;
        if (facts_.n_seqs == 1) {
            axis = ReceiptTokenAxis::single();
        } else if (dims.axis_dim) {
            axis = tracked_axis(*dims.axis_dim);
        }
        if (!axis) return empty;

        const auto slice_layout =
            ReceiptTensorLayout::make(storage.layout.scalar_type(), element, dims.ne, dims.nb,
                                      offset, storage.layout.block_size());
        if (!slice_layout) return empty;
        return SliceCandidate{
            .slice = ReceiptStateSlice{.layout = *slice_layout, .axis = *axis},
            .offset = offset,
        };
    }

    void record_state_reads(
        ReceiptGraphNodeId node_id,
        std::unordered_map<ReceiptGraphNodeId, std::size_t, ReceiptGraphNodeIdHash>& by_storage,
        std::vector<std::size_t>& write_offsets, ReceiptNodeIdSet& seen) {
        std::ranges::for_each(
            node_ref(node_id).src, [&self = *this, &by_storage, &write_offsets,
                                    &seen](std::optional<ReceiptGraphNodeId> src_opt) {
                if (!self.status_ || !src_opt) return;
                const ReceiptGraphNodeId src_id = *src_opt;
                if (self.info(src_id).cls == ValueClass::Taint || !seen.insert(src_id).second) {
                    return;
                }
                const std::optional<ReceiptGraphNodeId> storage =
                    self.read_storage(src_id, kMaxStateReadHops);
                if (!storage) return;
                const std::optional<ReceiptTokenAxis> axis = self.sequence_axis(src_id);
                if (by_storage.contains(*storage) || !axis) {
                    self.fail(ReceiptClassifyErrorCode::LostStateSequenceAxis,
                              "cannot follow the sequences of state " + self.node_ref(src_id).name);
                    return;
                }
                by_storage[*storage] = self.states_.size();
                write_offsets.push_back(std::numeric_limits<std::size_t>::max());
                self.states_.push_back(ReceiptStatePlan{
                    .storage = *storage,
                    .read = ReceiptTensorValue{.node = src_id, .axis = *axis},
                    .write = std::nullopt,
                    .left = std::nullopt,
                });
            });
    }

    void find_states(std::size_t lo, std::size_t hi) {
        std::unordered_map<ReceiptGraphNodeId, std::size_t, ReceiptGraphNodeIdHash> by_storage;
        std::vector<std::size_t> write_offsets;
        ReceiptNodeIdSet seen;

        std::ranges::for_each(std::views::iota(lo + 1U, hi + 1U), [&self = *this, &by_storage,
                                                                   &write_offsets,
                                                                   &seen](std::size_t i) {
            if (!self.status_) return;
            const ReceiptGraphNodeId node_id = self.graph_order_[i];
            if (self.info(node_id).cls != ValueClass::Taint) return;
            if (const std::optional<ReceiptGraphNodeId> dst = self.written_destination(node_id)) {
                const auto found = by_storage.find(self.root_of(*dst));
                if (found == by_storage.end()) {
                    self.fail(ReceiptClassifyErrorCode::StateWrittenNotRead,
                              "token-mixing node " + self.node_ref(node_id).name +
                                  " writes a state its region did not read");
                    return;
                }
                ReceiptStatePlan& state = self.states_[found->second];
                const SliceCandidate left = self.left_slice(*dst);
                if (!state.write || left.offset < write_offsets[found->second]) {
                    state.write = node_id;
                    state.left = left.slice;
                    write_offsets[found->second] = left.offset;
                }
                return;
            }
            self.record_state_reads(node_id, by_storage, write_offsets, seen);
        });
    }

    // ---- Routers and selections ----

    [[nodiscard]] bool reaches_selection_bfs(const std::vector<ReceiptGraphNodeId>& frontier,
                                             ReceiptNodeIdSet& seen,
                                             const ConsumerMap& consumers) const {
        if (frontier.empty()) return false;
        std::vector<ReceiptGraphNodeId> next;
        bool found_selection = false;
        std::ranges::for_each(frontier, [&self = *this, &consumers, &seen, &next,
                                         &found_selection](ReceiptGraphNodeId t) {
            if (found_selection) return;
            const auto it = consumers.find(t);
            if (it == consumers.end()) return;
            std::ranges::for_each(
                it->second, [&self, &seen, &next, &found_selection](ReceiptGraphNodeId c) {
                    if (found_selection) return;
                    const auto& cn = self.node_ref(c);
                    const bool wm =
                        (cn.op == ReceiptGraphOp::MulMat || cn.op == ReceiptGraphOp::MulMatId) &&
                        cn.src[0] && self.is_weight(*cn.src[0]);
                    const auto local_it = self.local_.find(c);
                    const bool clean =
                        local_it != self.local_.end() && local_it->second.cls == ValueClass::Clean;
                    if (wm || !clean || !seen.insert(c).second) return;
                    if (is_selection_op(cn.op)) {
                        found_selection = true;
                        return;
                    }
                    next.push_back(c);
                });
        });
        if (found_selection) return true;
        return reaches_selection_bfs(next, seen, consumers);
    }

    void find_routers_and_selections(std::size_t lo, std::size_t hi) {
        ConsumerMap consumers;
        std::ranges::for_each(
            std::views::iota(lo + 1U, hi + 1U), [&self = *this, &consumers](std::size_t i) {
                if (!self.status_) return;
                const ReceiptGraphNodeId node_id = self.graph_order_[i];
                const auto& node = self.node_ref(node_id);
                std::ranges::for_each(node.src, [&self, &consumers,
                                                 node_id](std::optional<ReceiptGraphNodeId> s_opt) {
                    if (s_opt && self.local_.contains(*s_opt)) {
                        consumers[*s_opt].push_back(node_id);
                    }
                });
                const auto local_it = self.local_.find(node_id);
                if (is_selection_op(node.op) && local_it != self.local_.end() &&
                    local_it->second.cls == ValueClass::Clean) {
                    const auto src0 = node.src[0];
                    if (!src0) return;
                    const auto scores_axis = self.info(*src0).axis;
                    const auto out_axis = local_it->second.axis;
                    if (!scores_axis || !out_axis) {
                        self.fail(ReceiptClassifyErrorCode::LostTokenAxis,
                                  "cannot follow tokens through selection " + node.name);
                        return;
                    }
                    self.selections_.push_back(ReceiptSelectionPlan{
                        .node = node_id,
                        .scores = ReceiptTensorValue{.node = *src0, .axis = *scores_axis},
                        .output = ReceiptTensorValue{.node = node_id, .axis = *out_axis},
                    });
                }
            });
        if (!status_) return;

        std::ranges::for_each(matmuls_, [&self = *this, &consumers](ReceiptMatmulPlan& m) {
            ReceiptNodeIdSet seen{m.node};
            std::vector<ReceiptGraphNodeId> initial{m.node};
            m.router = self.reaches_selection_bfs(initial, seen, consumers);
        });
    }

    [[nodiscard]] std::expected<ReceiptLayerPlan, ReceiptClassifyFailure>
    classify_layer(const ReceiptLayerBounds& bounds) {
        const auto entry_id = bounds.entry;
        const auto exit_id = bounds.exit;
        if (!entry_id || !exit_id) {
            return std::unexpected(ReceiptClassifyFailure{
                .code = ReceiptClassifyErrorCode::MissingBlockBoundary,
                .message = "no block boundary",
            });
        }
        const std::optional<std::size_t> lo = node_index(*entry_id);
        const std::optional<std::size_t> hi = node_index(*exit_id);
        if (!lo || !hi || *hi <= *lo) {
            return std::unexpected(ReceiptClassifyFailure{
                .code = ReceiptClassifyErrorCode::InvalidLayerOrder,
                .message = "the block exit is not computed after its entry",
            });
        }
        const auto& entry_node = node_ref(*entry_id);
        if (entry_node.layout.ne()[2] != 1 || entry_node.layout.ne()[3] != 1) {
            return std::unexpected(ReceiptClassifyFailure{
                .code = ReceiptClassifyErrorCode::InvalidEntryShape,
                .message = "the block entry is not one row per token",
            });
        }

        status_ = {};
        local_.clear();
        matmuls_.clear();
        mixing_inputs_.clear();
        stores_.clear();
        mixing_outputs_.clear();
        selections_.clear();
        states_.clear();
        unchecked_weights_.clear();

        in_layer_ = true;
        entry_ = *entry_id;
        const std::optional<ReceiptTokenAxis> entry_axis =
            (single_ || entry_node.layout.ne()[1] == 1)
                ? std::optional<ReceiptTokenAxis>{ReceiptTokenAxis::single()}
                : tracked_axis(1);
        if (!entry_axis) {
            in_layer_ = false;
            return std::unexpected(ReceiptClassifyFailure{
                .code = ReceiptClassifyErrorCode::LostTokenAxis,
                .message = "the block entry has no readable token axis",
            });
        }
        entry_info_ = ValueInfo{.cls = ValueClass::Clean, .axis = entry_axis};
        const ReceiptTensorValue entry_value{.node = *entry_id, .axis = *entry_axis};

        std::ranges::for_each(std::views::iota(*lo + 1U, *hi + 1U), [&self = *this](std::size_t i) {
            const ReceiptGraphNodeId node_id = self.graph_order_[i];
            self.local_[node_id] = self.classify(node_id);
        });

        const ValueInfo exit_info = info(*exit_id);
        const auto exit_axis = exit_info.axis;
        if (status_ && (exit_info.cls != ValueClass::Clean || !exit_axis)) {
            fail(ReceiptClassifyErrorCode::UncommittedExit,
                 "the block exit is not a per-token value the client computes");
        }
        if (status_) find_regions(*lo, *hi, *exit_id);
        if (status_) find_states(*lo, *hi);
        if (status_) find_routers_and_selections(*lo, *hi);

        in_layer_ = false;
        entry_.reset();
        if (!status_) return std::unexpected(status_.error());
        if (!exit_axis) {
            return std::unexpected(ReceiptClassifyFailure{
                .code = ReceiptClassifyErrorCode::UncommittedExit,
                .message = "the block exit is not a per-token value the client computes",
            });
        }

        return ReceiptLayerPlan{
            .layer = bounds.layer,
            .entry = entry_value,
            .exit = ReceiptTensorValue{.node = *exit_id, .axis = *exit_axis},
            .matmuls = std::move(matmuls_),
            .mixing_inputs = std::move(mixing_inputs_),
            .stores = std::move(stores_),
            .mixing_outputs = std::move(mixing_outputs_),
            .selections = std::move(selections_),
            .states = std::move(states_),
            .unchecked_weights = std::move(unchecked_weights_),
        };
    }
};

} // namespace

std::optional<std::int64_t> receipt_value_columns(std::span<const ReceiptGraphNode> nodes,
                                                  ReceiptTensorValue value) noexcept {
    if (value.node.index() >= nodes.size()) return std::nullopt;
    return columns_of(nodes[value.node.index()].layout, value.axis);
}

std::expected<std::vector<ReceiptLayerPlan>, ReceiptClassifyFailure>
classify_receipt_graph(std::span<const ReceiptGraphNode> nodes, const ReceiptGraphFacts& facts) {
    const auto valid = validate_graph_inputs(nodes, facts);
    if (!valid) return std::unexpected(valid.error());
    GraphClassifier classifier(nodes, facts);
    return classifier.run();
}

std::expected<void, ReceiptClassifyFailure>
validate_attention_op_desc(const ReceiptAttentionOpDesc& desc) {
    if (!desc.k_store || !desc.v_store || *desc.k_store == *desc.v_store) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::AttentionStoreMismatch,
            .message = "attention reads K or V rows the layer does not store",
        });
    }
    if (!desc.q_input || !desc.output) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::AttentionOutputUnfollowed,
            .message =
                "the attention output passes through other ops before it leaves the token-mixing "
                "region",
        });
    }
    if (desc.max_bias != 0.0F) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::AttentionAlibiUnsupported,
            .message = "attention with positional biases (ALiBi)",
        });
    }
    if (desc.window.kind == ReceiptAttentionWindowKind::Unsupported) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::AttentionMaskUnsupported,
            .message = "an attention mask the check cannot follow",
        });
    }
    if (desc.q_head_dim <= 0 || desc.v_head_dim <= 0 || desc.k_head_dim != desc.q_head_dim ||
        desc.n_head <= 0 || desc.n_head_kv <= 0 || (desc.n_head % desc.n_head_kv) != 0 ||
        desc.q_ne3 != 1) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::AttentionShapeUnsupported,
            .message = "an attention shape the check cannot follow",
        });
    }
    if (desc.has_sinks && (desc.sinks_type != ReceiptScalarType::F32 ||
                           desc.sinks_elements != static_cast<std::int64_t>(desc.n_head))) {
        return std::unexpected(ReceiptClassifyFailure{
            .code = ReceiptClassifyErrorCode::AttentionSinksUnreadable,
            .message = "attention sinks the check cannot read",
        });
    }
    return {};
}

} // namespace skippy
