#include "receipts_layers.h"

#include "receipts_values.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::classify_attention_window;
using skippy::classify_receipt_graph;
using skippy::kExpectedGgmlOpCount;
using skippy::kMaxUncheckedWeightFraction;
using skippy::receipt_graph_op_from_u16;
using skippy::receipt_graph_op_name;
using skippy::receipt_op_mixes_tokens;
using skippy::receipt_value_columns;
using skippy::ReceiptAttentionOpDesc;
using skippy::ReceiptAttentionWindow;
using skippy::ReceiptAttentionWindowKind;
using skippy::ReceiptAttentionWindowSpec;
using skippy::ReceiptClassifyErrorCode;
using skippy::ReceiptClassifyFailure;
using skippy::ReceiptGraphFacts;
using skippy::ReceiptGraphNode;
using skippy::ReceiptGraphNodeId;
using skippy::ReceiptGraphOp;
using skippy::ReceiptLayerBounds;
using skippy::ReceiptLayerNumber;
using skippy::ReceiptLayerPlan;
using skippy::ReceiptScalarType;
using skippy::ReceiptStatePlan;
using skippy::ReceiptSwaType;
using skippy::ReceiptTensorLayout;
using skippy::ReceiptTokenAxis;
using skippy::validate_attention_op_desc;

template <typename T, typename E> consteval bool is_error(std::expected<T, E> res, E expected) {
    return !res.has_value() && res.error() == expected;
}

static_assert(!std::is_default_constructible_v<ReceiptGraphNodeId>);
static_assert(!std::is_constructible_v<ReceiptGraphNodeId, std::size_t>);
static_assert(std::is_trivially_copyable_v<ReceiptGraphNodeId>);
static_assert(ReceiptGraphNodeId::zero().index() == 0U);
static_assert(is_error(ReceiptGraphNodeId::make(std::numeric_limits<std::size_t>::max()),
                       ReceiptClassifyErrorCode::InvalidNodeId));

static_assert(!std::is_default_constructible_v<ReceiptLayerNumber>);
static_assert(!std::is_constructible_v<ReceiptLayerNumber, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptLayerNumber>);
static_assert(ReceiptLayerNumber::zero().raw() == 0);
static_assert(is_error(ReceiptLayerNumber::make(-1),
                       ReceiptClassifyErrorCode::NegativeLayerNumber));
static_assert(ReceiptLayerNumber::make(3).has_value());

static_assert(kExpectedGgmlOpCount == 103U);
static_assert(receipt_graph_op_name(ReceiptGraphOp::None) == "NONE");
static_assert(receipt_graph_op_name(ReceiptGraphOp::SigmoidBack) == "SIGMOID_BACK");
static_assert(receipt_graph_op_from_u16(0).has_value());
static_assert(is_error(receipt_graph_op_from_u16(103), ReceiptClassifyErrorCode::UnknownGraphOp));
static_assert(receipt_op_mixes_tokens(ReceiptGraphOp::FlashAttnExt));
static_assert(receipt_op_mixes_tokens(ReceiptGraphOp::SsmConv));
static_assert(receipt_op_mixes_tokens(ReceiptGraphOp::SsmConvUpdate));
static_assert(receipt_op_mixes_tokens(ReceiptGraphOp::GatedDeltaNetAt));
static_assert(!receipt_op_mixes_tokens(ReceiptGraphOp::MulMat));

constexpr std::int64_t kEmbd = 64;
constexpr std::int64_t kHead = 16;
constexpr std::int64_t kHeads = 4;
constexpr std::int64_t kFf = 128;
constexpr std::int64_t kKv = 32;
constexpr std::int64_t kExpert = 8;
constexpr std::int64_t kConvKeep = 2;
constexpr std::int64_t kConvSnapshots = 3;
constexpr std::int64_t kConvCells = 2;
constexpr std::int64_t kConvCell = 1;

std::size_t scalar_bytes(ReceiptScalarType type) {
    switch (type) {
    case ReceiptScalarType::F32:
    case ReceiptScalarType::I32: return 4U;
    case ReceiptScalarType::F16:
    case ReceiptScalarType::Bf16: return 2U;
    case ReceiptScalarType::Other: return 1U;
    }
    return 4U;
}

ReceiptTensorLayout make_layout(ReceiptScalarType type, std::array<std::int64_t, 4> ne,
                                std::optional<std::array<std::size_t, 4>> nb_opt = std::nullopt,
                                std::size_t view_offset = 0) {
    const std::size_t elem = scalar_bytes(type);
    if (nb_opt) {
        const auto res = ReceiptTensorLayout::make(type, elem, ne, *nb_opt, view_offset);
        EXPECT_TRUE(res.has_value());
        return *res;
    }
    const auto res = ReceiptTensorLayout::make_contiguous(type, elem, ne, view_offset);
    EXPECT_TRUE(res.has_value());
    return *res;
}

class GraphBuilder {
public:
    explicit GraphBuilder(std::int64_t n_tokens, std::int64_t n_seqs = 1) : n_tokens_(n_tokens) {
        facts.n_tokens = n_tokens;
        facts.n_seqs = n_seqs;
    }

    ReceiptGraphNodeId add_leaf(ReceiptScalarType type, std::array<std::int64_t, 4> ne,
                                bool is_weight, std::string name) {
        const auto id = *ReceiptGraphNodeId::make(nodes.size());
        nodes.push_back(ReceiptGraphNode{
            .op = ReceiptGraphOp::None,
            .layout = make_layout(type, ne),
            .view_src = std::nullopt,
            .src = {},
            .op_param0 = 0,
            .is_weight = is_weight,
            .in_graph = false,
            .name = std::move(name),
        });
        return id;
    }

    ReceiptGraphNodeId weight(std::int64_t a, std::int64_t b, std::int64_t c = 1,
                              ReceiptScalarType type = ReceiptScalarType::F32,
                              std::string name = "w") {
        return add_leaf(type, {a, b, c, 1}, true, std::move(name));
    }

    ReceiptGraphNodeId input(ReceiptScalarType type, std::int64_t a, std::int64_t b = 1,
                             std::int64_t c = 1, std::string name = "in") {
        return add_leaf(type, {a, b, c, 1}, false, std::move(name));
    }

    ReceiptGraphNodeId state(std::int64_t row, std::int64_t rows, std::string name = "kv") {
        const ReceiptGraphNodeId id =
            add_leaf(ReceiptScalarType::F16, {row, rows, 1, 1}, false, std::move(name));
        facts.state_storage.insert(id);
        return id;
    }

    ReceiptGraphNodeId recurrent_state(std::int64_t row, std::int64_t rows,
                                       std::string name = "rec") {
        const ReceiptGraphNodeId id =
            add_leaf(ReceiptScalarType::F32, {row, rows, 1, 1}, false, std::move(name));
        facts.state_storage.insert(id);
        facts.recurrent_storage.insert(id);
        return id;
    }

    ReceiptGraphNodeId add_node(ReceiptGraphOp op, ReceiptTensorLayout layout,
                                std::array<std::optional<ReceiptGraphNodeId>, 5> src,
                                std::optional<ReceiptGraphNodeId> view_src = std::nullopt,
                                std::int32_t op_param0 = 0, std::string name = "node",
                                bool in_graph = true) {
        const auto id = *ReceiptGraphNodeId::make(nodes.size());
        nodes.push_back(ReceiptGraphNode{
            .op = op,
            .layout = layout,
            .view_src = view_src,
            .src = src,
            .op_param0 = op_param0,
            .is_weight = false,
            .in_graph = in_graph,
            .name = std::move(name),
        });
        return id;
    }

    ReceiptGraphNodeId scale(ReceiptGraphNodeId x, std::string name = "scale",
                             bool in_graph = true) {
        const auto& l = nodes[x.index()].layout;
        return add_node(ReceiptGraphOp::Scale, make_layout(l.scalar_type(), l.ne()), {x},
                        std::nullopt, 0, std::move(name), in_graph);
    }

    ReceiptGraphNodeId unary(ReceiptGraphOp op, ReceiptGraphNodeId x, std::string name = "op") {
        const auto& l = nodes[x.index()].layout;
        return add_node(op, make_layout(l.scalar_type(), l.ne()), {x}, std::nullopt, 0,
                        std::move(name));
    }

    ReceiptGraphNodeId binary(ReceiptGraphOp op, ReceiptGraphNodeId a, ReceiptGraphNodeId b,
                              std::string name = "bin") {
        const auto& la = nodes[a.index()].layout;
        return add_node(op, make_layout(la.scalar_type(), la.ne()), {a, b}, std::nullopt, 0,
                        std::move(name));
    }

    ReceiptGraphNodeId mul_mat(ReceiptGraphNodeId a, ReceiptGraphNodeId b,
                               std::string name = "mm") {
        const auto& la = nodes[a.index()].layout;
        const auto& lb = nodes[b.index()].layout;
        return add_node(
            ReceiptGraphOp::MulMat,
            make_layout(ReceiptScalarType::F32, {la.ne()[1], lb.ne()[1], lb.ne()[2], lb.ne()[3]}),
            {a, b}, std::nullopt, 0, std::move(name));
    }

    ReceiptGraphNodeId mul_mat_id(ReceiptGraphNodeId a, ReceiptGraphNodeId b,
                                  ReceiptGraphNodeId ids, std::string name = "mm_id") {
        const auto& la = nodes[a.index()].layout;
        const auto& lb = nodes[b.index()].layout;
        const auto& li = nodes[ids.index()].layout;
        return add_node(
            ReceiptGraphOp::MulMatId,
            make_layout(ReceiptScalarType::F32, {la.ne()[1], li.ne()[0], lb.ne()[2], lb.ne()[3]}),
            {a, b, ids}, std::nullopt, 0, std::move(name));
    }

    ReceiptGraphNodeId reshape(ReceiptGraphNodeId x, std::array<std::int64_t, 4> ne,
                               std::string name = "reshape") {
        const auto& lx = nodes[x.index()].layout;
        return add_node(ReceiptGraphOp::Reshape, make_layout(lx.scalar_type(), ne, std::nullopt, 0),
                        {x}, x, 0, std::move(name));
    }

    ReceiptGraphNodeId cont(ReceiptGraphNodeId x, std::array<std::int64_t, 4> ne,
                            std::string name = "cont") {
        const auto& lx = nodes[x.index()].layout;
        return add_node(ReceiptGraphOp::Cont, make_layout(lx.scalar_type(), ne), {x}, std::nullopt,
                        0, std::move(name));
    }

    ReceiptGraphNodeId view(ReceiptGraphNodeId x, std::array<std::int64_t, 4> ne,
                            std::array<std::size_t, 4> nb, std::size_t offset,
                            std::string name = "view") {
        const ReceiptGraphNodeId root = nodes[x.index()].view_src.value_or(x);
        const std::size_t root_offset =
            nodes[x.index()].view_src ? nodes[x.index()].layout.view_offset() + offset : offset;
        const auto& lx = nodes[x.index()].layout;
        return add_node(ReceiptGraphOp::View, make_layout(lx.scalar_type(), ne, nb, root_offset),
                        {x}, root, 0, std::move(name));
    }

    ReceiptGraphNodeId permute(ReceiptGraphNodeId x, std::array<std::size_t, 4> axes,
                               std::string name = "permute") {
        const ReceiptGraphNodeId root = nodes[x.index()].view_src.value_or(x);
        const std::size_t root_offset =
            nodes[x.index()].view_src ? nodes[x.index()].layout.view_offset() : 0U;
        const auto& lx = nodes[x.index()].layout;
        const auto old_ne = lx.ne();
        const auto old_nb = lx.nb();
        std::array<std::int64_t, 4> new_ne{};
        std::array<std::size_t, 4> new_nb{};
        for (std::size_t d = 0; d < 4; ++d) {
            new_ne[axes[d]] = old_ne[d];
            new_nb[axes[d]] = old_nb[d];
        }
        return add_node(ReceiptGraphOp::Permute,
                        make_layout(lx.scalar_type(), new_ne, new_nb, root_offset), {x}, root, 0,
                        std::move(name));
    }

    ReceiptGraphNodeId transpose(ReceiptGraphNodeId x, std::string name = "transpose") {
        return permute(x, {1, 0, 2, 3}, std::move(name));
    }

    ReceiptGraphNodeId rotate(ReceiptGraphNodeId cur, ReceiptGraphNodeId rot) {
        const std::int64_t n = nodes[rot.index()].layout.ne()[0];
        const std::int64_t n_rows =
            static_cast<std::int64_t>(nodes[cur.index()].layout.element_count()) / n;
        const ReceiptGraphNodeId rows = nodes[cur.index()].layout.is_contiguous()
                                            ? reshape(cur, {n, n_rows, 1, 1}, "rot_rows")
                                            : cont(cur, {n, n_rows, 1, 1}, "rot_rows");
        const ReceiptGraphNodeId mm = mul_mat(rot, rows, "rot_mm");
        return reshape(mm, nodes[cur.index()].layout.ne(), "rot_out");
    }

    std::int64_t n_tokens = 0;
    std::int64_t n_tokens_;
    std::vector<ReceiptGraphNode> nodes;
    ReceiptGraphFacts facts;
};

enum class StateWriteMode : std::uint8_t {
    None,
    Cpy,
    SetRows,
    SetRowsUncommittedOrder,
};

enum class RotationMode : std::uint8_t {
    None,
    Constant,
    Weight,
};

struct LayerOptions {
    bool moe = false;
    bool transposed_v = false;
    bool sinks = false;
    bool big_mixing_weight = false;
    bool cross_layer = false;
    bool unknown_op = false;
    bool boundary_past_stage = false;
    bool unnamed_mask = false;
    bool mixing_reads_other_layer = false;
    bool region_reads_other_layer = false;
    bool matmul_of_other_layer = false;
    bool stores_mixing_output = false;
    bool recurrent_rows_write = false;
    bool stores_other_layer = false;
    bool state_write_of_other_layer = false;
    bool big_state_weight = false;
    StateWriteMode conv = StateWriteMode::None;
    RotationMode rotated = RotationMode::None;
    std::int64_t output_rows = -1;
};

std::expected<ReceiptLayerPlan, ReceiptClassifyFailure>
build_and_classify_layer(GraphBuilder& g, const LayerOptions& options) {
    const std::int64_t n = g.n_tokens_;
    const ReceiptGraphNodeId import = g.input(ReceiptScalarType::F32, kEmbd, n, 1, "import");
    const ReceiptGraphNodeId outer = g.scale(import, "outer");
    const ReceiptGraphNodeId entry = g.scale(import, "entry");

    const ReceiptGraphNodeId pos = g.input(ReceiptScalarType::I32, n, 1, 1, "pos");
    g.facts.client_inputs.insert(pos);
    const ReceiptGraphNodeId cells = g.input(ReceiptScalarType::I32, n, 1, 1, "cells");
    g.facts.cell_indices.insert(cells);
    const ReceiptGraphNodeId mask = g.input(ReceiptScalarType::F16, kKv, n, 1, "mask");
    if (!options.unnamed_mask) {
        g.facts.state_selectors.insert(mask);
    }

    ReceiptGraphNodeId cur =
        g.binary(ReceiptGraphOp::Mul, g.unary(ReceiptGraphOp::RmsNorm, entry, "rms"),
                 g.weight(kEmbd, 1, 1, ReceiptScalarType::F32, "attn_norm"), "normed");
    if (options.cross_layer) {
        cur = g.binary(ReceiptGraphOp::Add, cur, outer, "cross_add");
    }
    if (options.unknown_op) {
        cur = g.unary(ReceiptGraphOp::Pool1d, cur, "pool1d");
    }
    if (options.mixing_reads_other_layer) {
        const auto& lcur = g.nodes[cur.index()].layout;
        const auto& lout = g.nodes[outer.index()].layout;
        const ReceiptGraphNodeId both =
            g.add_node(ReceiptGraphOp::Concat,
                       make_layout(ReceiptScalarType::F32, {lcur.ne()[0] + lout.ne()[0], n, 1, 1}),
                       {cur, outer}, std::nullopt, 0, "bad_concat");
        const auto nb1 = g.nodes[both.index()].layout.nb()[1];
        cur =
            g.view(both, {kEmbd, n, 1, 1},
                   {4U, nb1, nb1 * static_cast<std::size_t>(n), nb1 * static_cast<std::size_t>(n)},
                   0U, "bad_concat_view");
    }
    if (options.matmul_of_other_layer) {
        cur = g.binary(ReceiptGraphOp::Add, cur, g.mul_mat(g.weight(kEmbd, kEmbd), outer, "bad_mm"),
                       "bad_mm_add");
    }

    if (options.conv != StateWriteMode::None) {
        const ReceiptGraphNodeId storage =
            g.recurrent_state(kConvKeep * kEmbd, kConvCells * kConvSnapshots, "conv_storage");
        const std::size_t elem = 4U;
        const std::size_t row = g.nodes[storage.index()].layout.nb()[1];
        const ReceiptGraphNodeId state_view =
            g.view(storage, {kConvKeep * kEmbd, 1, 1, 1}, {elem, row, row, row},
                   static_cast<std::size_t>(kConvCell) * row, "state_view");
        const ReceiptGraphNodeId x =
            g.reshape(g.cont(g.transpose(cur, "cur_t"), {n, kEmbd, 1, 1}, "cur_cont"),
                      {n, kEmbd, 1, 1}, "conv_in");
        const ReceiptGraphNodeId state_3d =
            g.reshape(state_view, {kConvKeep, kEmbd, 1, 1}, "state_3d");
        const ReceiptGraphNodeId conv_x =
            g.add_node(ReceiptGraphOp::Concat,
                       make_layout(ReceiptScalarType::F32, {kConvKeep + n, kEmbd, 1, 1}),
                       {state_3d, x}, std::nullopt, 0, "conv_x");
        const auto cx_nb = g.nodes[conv_x.index()].layout.nb();
        if (options.conv == StateWriteMode::Cpy) {
            const ReceiptGraphNodeId last =
                g.view(conv_x, {kConvKeep, kEmbd, 1, 1}, {elem, cx_nb[1], cx_nb[2], cx_nb[3]},
                       static_cast<std::size_t>(n) * elem, "conv_last");
            const ReceiptGraphNodeId dst_view =
                g.view(storage, {kConvKeep * kEmbd, 1, 1, 1}, {elem, row, row, row},
                       static_cast<std::size_t>(kConvCell) * row, "conv_dst");
            g.add_node(ReceiptGraphOp::Cpy,
                       make_layout(ReceiptScalarType::F32, {kConvKeep * kEmbd, 1, 1, 1}),
                       {last, dst_view}, std::nullopt, 0, "state_cpy");
        } else {
            const std::int64_t n_written = std::min(n, kConvSnapshots);
            const ReceiptGraphNodeId windows =
                g.view(conv_x, {kConvKeep, n_written, kEmbd, 1}, {elem, elem, cx_nb[1], cx_nb[2]},
                       static_cast<std::size_t>(n - (n_written - 1)) * elem, "conv_windows");
            const ReceiptGraphNodeId slots =
                g.view(storage, {kConvKeep, kConvSnapshots, kEmbd, 1},
                       {elem, static_cast<std::size_t>(kConvCells) * row,
                        static_cast<std::size_t>(kConvKeep) * elem, row},
                       static_cast<std::size_t>(kConvCell) * row, "conv_slots");
            ReceiptGraphNodeId order = ReceiptGraphNodeId::zero();
            if (options.conv == StateWriteMode::SetRowsUncommittedOrder) {
                order = g.input(ReceiptScalarType::I32, n_written, 1, 1, "uncommitted_order");
            } else {
                const ReceiptGraphNodeId ar =
                    g.add_node(ReceiptGraphOp::Arange,
                               make_layout(ReceiptScalarType::F32, {n_written, 1, 1, 1}), {},
                               std::nullopt, 0, "arange");
                order = g.add_node(ReceiptGraphOp::Cpy,
                                   make_layout(ReceiptScalarType::I32, {n_written, 1, 1, 1}), {ar},
                                   std::nullopt, 0, "cast_order");
                g.nodes[order.index()].src[1] = order; // matches ggml_cast self-ref in src[1]
            }
            g.add_node(ReceiptGraphOp::SetRows,
                       make_layout(ReceiptScalarType::F32, {kConvKeep, kConvSnapshots, kEmbd, 1}),
                       {windows, order, slots}, std::nullopt, 0, "state_set_rows");
        }
        const ReceiptGraphNodeId conv = g.add_node(
            ReceiptGraphOp::SsmConv, make_layout(ReceiptScalarType::F32, {kEmbd, n, 1, 1}),
            {conv_x, g.weight(kConvKeep + 1, kEmbd, 1, ReceiptScalarType::F32, "ssm_conv_w")},
            std::nullopt, 0, "ssm_conv");
        const ReceiptGraphNodeId mixed = g.binary(
            ReceiptGraphOp::Mul, g.reshape(conv, {kEmbd, n, 1, 1}, "conv_2d"), cur, "mixed");
        cur = g.binary(ReceiptGraphOp::Add, cur,
                       g.mul_mat(g.weight(kEmbd, kEmbd, 1, ReceiptScalarType::F32, "conv_out"),
                                 mixed, "conv_out_mm"),
                       "post_conv");
    }

    ReceiptGraphNodeId q =
        g.mul_mat(g.weight(kEmbd, kEmbd, 1, ReceiptScalarType::F32, "wq"), cur, "q_mm");
    ReceiptGraphNodeId k =
        g.mul_mat(g.weight(kEmbd, kHead * kHeads, 1, ReceiptScalarType::F32, "wk"), cur, "k_mm");
    ReceiptGraphNodeId v =
        g.mul_mat(g.weight(kEmbd, kHead * kHeads, 1, ReceiptScalarType::F32, "wv"), cur, "v_mm");
    q = g.add_node(ReceiptGraphOp::Rope, make_layout(ReceiptScalarType::F32, {kHead, kHeads, n, 1}),
                   {g.reshape(q, {kHead, kHeads, n, 1}, "q_3d"), pos}, std::nullopt, 0, "q_rope");
    k = g.add_node(ReceiptGraphOp::Rope, make_layout(ReceiptScalarType::F32, {kHead, kHeads, n, 1}),
                   {g.reshape(k, {kHead, kHeads, n, 1}, "k_3d"), pos}, std::nullopt, 0, "k_rope");

    std::optional<ReceiptGraphNodeId> rot;
    if (options.rotated != RotationMode::None) {
        const ReceiptGraphNodeId r = g.weight(kHead, kHead, 1, ReceiptScalarType::F32, "kv_rot");
        if (options.rotated == RotationMode::Constant) {
            g.facts.constant_inputs.insert(r);
        }
        rot = r;
        q = g.rotate(q, r);
        k = g.rotate(k, r);
        v = g.rotate(v, r);
    }

    const ReceiptGraphNodeId k_cache = g.state(kHead * kHeads, kKv, "k_cache");
    const ReceiptGraphNodeId v_cache = options.transposed_v
                                           ? g.state(1, kHead * kHeads * kKv, "v_cache_t")
                                           : g.state(kHead * kHeads, kKv, "v_cache");
    const ReceiptGraphNodeId k_rows =
        g.view(k, {kHead * kHeads, n, 1, 1},
               {4U, g.nodes[k.index()].layout.nb()[2],
                g.nodes[k.index()].layout.nb()[2] * static_cast<std::size_t>(n),
                g.nodes[k.index()].layout.nb()[2] * static_cast<std::size_t>(n)},
               0U, "k_rows");
    g.add_node(ReceiptGraphOp::SetRows,
               make_layout(ReceiptScalarType::F16, {kHead * kHeads, kKv, 1, 1}),
               {k_rows, cells, k_cache}, std::nullopt, 0, "store_k");

    if (options.transposed_v) {
        const std::int64_t nelem =
            static_cast<std::int64_t>(g.nodes[v.index()].layout.element_count());
        const ReceiptGraphNodeId elem_cells =
            g.input(ReceiptScalarType::I32, nelem, 1, 1, "elem_cells");
        g.facts.cell_indices.insert(elem_cells);
        g.add_node(ReceiptGraphOp::SetRows,
                   make_layout(ReceiptScalarType::F16, {1, kHead * kHeads * kKv, 1, 1}),
                   {g.reshape(v, {1, nelem, 1, 1}, "v_flat"), elem_cells, v_cache}, std::nullopt, 0,
                   "store_v_transposed");
    } else {
        g.add_node(ReceiptGraphOp::SetRows,
                   make_layout(ReceiptScalarType::F16, {kHead * kHeads, kKv, 1, 1}),
                   {v, cells, v_cache}, std::nullopt, 0, "store_v");
    }

    if (options.stores_other_layer) {
        const ReceiptGraphNodeId other_cache = g.state(kEmbd, kKv, "other_cache");
        g.add_node(ReceiptGraphOp::SetRows, make_layout(ReceiptScalarType::F16, {kEmbd, kKv, 1, 1}),
                   {outer, cells, other_cache}, std::nullopt, 0, "store_other");
    }
    if (options.state_write_of_other_layer) {
        const ReceiptGraphNodeId other_state = g.state(kEmbd, n, "other_state");
        g.add_node(ReceiptGraphOp::Cpy, make_layout(ReceiptScalarType::F16, {kEmbd, n, 1, 1}),
                   {outer, other_state}, std::nullopt, 0, "cpy_other_state");
    }

    ReceiptGraphNodeId k_view = g.view(k_cache, {kHead, kHeads, kKv, 1},
                                       {2U, static_cast<std::size_t>(kHead) * 2U,
                                        static_cast<std::size_t>(kHead * kHeads) * 2U,
                                        static_cast<std::size_t>(kHead * kHeads * kKv) * 2U},
                                       0U, "k_view");
    if (options.big_state_weight) {
        k_view = g.binary(ReceiptGraphOp::Mul, k_view,
                          g.weight(kHead, kHeads, kKv, ReceiptScalarType::F32, "big_state_w"),
                          "scaled_k_view");
    }
    const ReceiptGraphNodeId v_base =
        options.transposed_v ? g.state(kHead * kHeads, kKv, "v_cache_read") : v_cache;
    const ReceiptGraphNodeId v_view = g.view(v_base, {kHead, kHeads, kKv, 1},
                                             {2U, static_cast<std::size_t>(kHead) * 2U,
                                              static_cast<std::size_t>(kHead * kHeads) * 2U,
                                              static_cast<std::size_t>(kHead * kHeads * kKv) * 2U},
                                             0U, "v_view");

    const ReceiptGraphNodeId q_perm = g.permute(q, {0, 2, 1, 3}, "q_perm");
    const ReceiptGraphNodeId k_perm = g.permute(k_view, {0, 2, 1, 3}, "k_perm");
    const ReceiptGraphNodeId v_perm = g.permute(v_view, {0, 2, 1, 3}, "v_perm");

    std::array<std::optional<ReceiptGraphNodeId>, 5> fa_srcs = {q_perm, k_perm, v_perm, mask,
                                                                std::nullopt};
    if (options.sinks) {
        fa_srcs[4] = g.weight(kHeads, 1, 1, ReceiptScalarType::F32, "sinks");
    }
    ReceiptGraphNodeId attn = g.add_node(ReceiptGraphOp::FlashAttnExt,
                                         make_layout(ReceiptScalarType::F32, {kHead, kHeads, n, 1}),
                                         fa_srcs, std::nullopt, 0, "flash_attn");

    if (rot) {
        attn = g.rotate(attn, *rot);
    }
    if (options.big_mixing_weight) {
        const ReceiptGraphNodeId big_scale = g.unary(
            ReceiptGraphOp::SumRows,
            g.weight(4 * kFf, kHead * kHeads, 1, ReceiptScalarType::F32, "big_mix_w"), "sum_rows");
        attn = g.binary(ReceiptGraphOp::Mul, attn,
                        g.reshape(big_scale, {kHead, kHeads, 1, 1}, "big_scale_2d"), "scaled_attn");
    }
    if (options.region_reads_other_layer) {
        attn = g.binary(ReceiptGraphOp::Mul, attn,
                        g.reshape(outer, {kHead, kHeads, n, 1}, "outer_3d"), "bad_region_mul");
    }
    if (options.stores_mixing_output || options.recurrent_rows_write) {
        const ReceiptGraphNodeId rows_dst = options.recurrent_rows_write
                                                ? g.recurrent_state(kEmbd, kKv, "rec_rows_dst")
                                                : g.state(kEmbd, kKv, "rows_dst");
        g.add_node(ReceiptGraphOp::SetRows, make_layout(ReceiptScalarType::F16, {kEmbd, kKv, 1, 1}),
                   {g.reshape(attn, {kEmbd, n, 1, 1}, "attn_flat"), cells, rows_dst}, std::nullopt,
                   0, "store_mixing_out");
    }

    cur = g.mul_mat(g.weight(kEmbd, kEmbd, 1, ReceiptScalarType::F32, "wo"),
                    g.reshape(attn, {kEmbd, n, 1, 1}, "attn_2d"), "wo_mm");
    ReceiptGraphNodeId mid = g.binary(ReceiptGraphOp::Add, entry, cur, "mid");
    if (options.output_rows >= 0) {
        const ReceiptGraphNodeId out_ids =
            g.input(ReceiptScalarType::I32, options.output_rows, 1, 1, "out_ids");
        g.facts.output_indices.insert(out_ids);
        mid = g.add_node(ReceiptGraphOp::GetRows,
                         make_layout(ReceiptScalarType::F32, {kEmbd, options.output_rows, 1, 1}),
                         {mid, out_ids}, std::nullopt, 0, "mid_out_rows");
    }
    const std::int64_t rows = g.nodes[mid.index()].layout.ne()[1];

    cur = g.binary(ReceiptGraphOp::Mul, g.unary(ReceiptGraphOp::RmsNorm, mid, "ffn_norm"),
                   g.weight(kEmbd, 1, 1, ReceiptScalarType::F32, "w_ffn_norm"), "ffn_normed");
    if (options.moe) {
        const ReceiptGraphNodeId logits = g.mul_mat(
            g.weight(kEmbd, kExpert, 1, ReceiptScalarType::F32, "w_router"), cur, "router_mm");
        const ReceiptGraphNodeId probs = g.unary(ReceiptGraphOp::SoftMax, logits, "router_probs");
        const ReceiptGraphNodeId selected =
            g.add_node(ReceiptGraphOp::TopK, make_layout(ReceiptScalarType::I32, {2, rows, 1, 1}),
                       {probs}, std::nullopt, 0, "router_topk");
        const ReceiptGraphNodeId exp_weights = g.add_node(
            ReceiptGraphOp::GetRows, make_layout(ReceiptScalarType::F32, {1, 2, rows, 1}),
            {g.reshape(probs, {1, kExpert, rows, 1}, "probs_3d"), selected}, std::nullopt, 0,
            "exp_weights");
        const ReceiptGraphNodeId x = g.reshape(cur, {kEmbd, 1, rows, 1}, "moe_x");
        const ReceiptGraphNodeId gate =
            g.mul_mat_id(g.weight(kEmbd, kFf, kExpert, ReceiptScalarType::F32, "w_gate_exp"), x,
                         selected, "gate_exp");
        const ReceiptGraphNodeId up =
            g.mul_mat_id(g.weight(kEmbd, kFf, kExpert, ReceiptScalarType::F32, "w_up_exp"), x,
                         selected, "up_exp");
        const ReceiptGraphNodeId glu = g.binary(ReceiptGraphOp::Glu, gate, up, "swiglu");
        ReceiptGraphNodeId experts =
            g.mul_mat_id(g.weight(kFf, kEmbd, kExpert, ReceiptScalarType::F32, "w_down_exp"), glu,
                         selected, "down_exp");
        experts = g.binary(ReceiptGraphOp::Mul, experts, exp_weights, "weighted_experts");
        const auto exp_nb = g.nodes[experts.index()].layout.nb();
        const ReceiptGraphNodeId e0 =
            g.view(experts, {kEmbd, rows, 1, 1},
                   {4U, exp_nb[2], exp_nb[2] * static_cast<std::size_t>(rows),
                    exp_nb[2] * static_cast<std::size_t>(rows)},
                   0U, "expert_0");
        const ReceiptGraphNodeId e1 =
            g.view(experts, {kEmbd, rows, 1, 1},
                   {4U, exp_nb[2], exp_nb[2] * static_cast<std::size_t>(rows),
                    exp_nb[2] * static_cast<std::size_t>(rows)},
                   exp_nb[1], "expert_1");
        cur = g.binary(ReceiptGraphOp::Add, e0, e1, "moe_sum");
    } else {
        const ReceiptGraphNodeId gate =
            g.mul_mat(g.weight(kEmbd, kFf, 1, ReceiptScalarType::F32, "w_gate"), cur, "gate_mm");
        const ReceiptGraphNodeId up =
            g.mul_mat(g.weight(kEmbd, kFf, 1, ReceiptScalarType::F32, "w_up"), cur, "up_mm");
        const ReceiptGraphNodeId glu = g.binary(ReceiptGraphOp::Glu, gate, up, "swiglu");
        cur = g.mul_mat(g.weight(kFf, kEmbd, 1, ReceiptScalarType::F32, "w_down"), glu, "down_mm");
    }
    const ReceiptGraphNodeId exit = g.binary(ReceiptGraphOp::Add, mid, cur, "exit");

    g.facts.layers.push_back(ReceiptLayerBounds{
        .layer = ReceiptLayerNumber::zero(),
        .entry = entry,
        .exit = exit,
    });
    if (options.boundary_past_stage) {
        const ReceiptGraphNodeId uncomputed_exit = g.scale(exit, "next_exit", /*in_graph=*/false);
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = *ReceiptLayerNumber::make(1),
            .entry = exit,
            .exit = uncomputed_exit,
        });
    }

    auto plans = classify_receipt_graph(g.nodes, g.facts);
    if (!plans) return std::unexpected(plans.error());
    EXPECT_EQ(plans->size(), 1U);
    return (*plans)[0];
}

void expect_refused(const LayerOptions& options, std::string_view expected_substr,
                    ReceiptClassifyErrorCode expected_code) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{5}}) {
        SCOPED_TRACE(testing::Message() << "n=" << n << " expected=" << expected_substr);
        GraphBuilder g(n);
        const auto res = build_and_classify_layer(g, options);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, expected_code);
        EXPECT_NE(res.error().message.find(expected_substr), std::string::npos)
            << "actual message: " << res.error().message;
    }
}

TEST(ReceiptLayersOpTable, CoversAll103GgmlOpsAndNames) {
    for (std::uint16_t raw = 0; raw < kExpectedGgmlOpCount; ++raw) {
        const auto op = receipt_graph_op_from_u16(raw);
        ASSERT_TRUE(op.has_value());
        const std::string_view name = receipt_graph_op_name(*op);
        EXPECT_FALSE(name.empty());
        EXPECT_NE(name, "UNKNOWN");
    }
    const auto bad_op = receipt_graph_op_from_u16(103);
    ASSERT_FALSE(bad_op.has_value());
    EXPECT_EQ(bad_op.error(), ReceiptClassifyErrorCode::UnknownGraphOp);
    EXPECT_EQ(kMaxUncheckedWeightFraction, 0.01);
}

TEST(ReceiptLayersPositive, DenseAttentionLayer) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{2}, std::int64_t{7}}) {
        SCOPED_TRACE(n);
        GraphBuilder g(n);
        const auto res = build_and_classify_layer(g, {});
        ASSERT_TRUE(res.has_value()) << res.error().message;
        const ReceiptLayerPlan& plan = *res;
        EXPECT_EQ(plan.matmuls.size(), 7U);
        ASSERT_EQ(plan.mixing_inputs.size(), 1U);
        EXPECT_EQ(g.nodes[plan.mixing_inputs[0].node.index()].op, ReceiptGraphOp::Permute);
        EXPECT_EQ(plan.stores.size(), 2U);
        ASSERT_EQ(plan.mixing_outputs.size(), 1U);
        EXPECT_EQ(g.nodes[plan.mixing_outputs[0].node.index()].op, ReceiptGraphOp::FlashAttnExt);
        EXPECT_TRUE(plan.selections.empty());
        EXPECT_TRUE(plan.unchecked_weights.empty());
        for (const auto& m : plan.matmuls) {
            EXPECT_FALSE(m.router);
            EXPECT_EQ(receipt_value_columns(g.nodes, m.input), n);
        }
        EXPECT_EQ(receipt_value_columns(g.nodes, plan.mixing_outputs[0]), n);
        EXPECT_EQ(receipt_value_columns(g.nodes, plan.exit), n);
    }
}

TEST(ReceiptLayersPositive, MoeLayerDetectsRouterAndExpertsAndTopK) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{2}, std::int64_t{7}}) {
        SCOPED_TRACE(n);
        GraphBuilder g(n);
        const auto res = build_and_classify_layer(g, LayerOptions{.moe = true});
        ASSERT_TRUE(res.has_value()) << res.error().message;
        const ReceiptLayerPlan& plan = *res;
        EXPECT_EQ(plan.matmuls.size(), 8U);
        int routers = 0;
        int experts = 0;
        for (const auto& m : plan.matmuls) {
            routers += m.router ? 1 : 0;
            experts += m.ids.has_value() ? 1 : 0;
        }
        EXPECT_EQ(routers, 1);
        EXPECT_EQ(experts, 3);
        ASSERT_EQ(plan.selections.size(), 1U);
        EXPECT_EQ(g.nodes[plan.selections[0].node.index()].op, ReceiptGraphOp::TopK);
    }
}

TEST(ReceiptLayersPositive, AttentionSinksAreListedAsUnchecked) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{2}, std::int64_t{7}}) {
        SCOPED_TRACE(n);
        GraphBuilder g(n);
        const auto res = build_and_classify_layer(g, LayerOptions{.sinks = true});
        ASSERT_TRUE(res.has_value()) << res.error().message;
        EXPECT_EQ(res->unchecked_weights.size(), 1U);
    }
}

TEST(ReceiptLayersPositive, RecurrentStateIsFollowedViaCpyAndSetRows) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{2}, std::int64_t{7}}) {
        for (const StateWriteMode mode : {StateWriteMode::Cpy, StateWriteMode::SetRows}) {
            SCOPED_TRACE(testing::Message() << "n=" << n << " mode=" << static_cast<int>(mode));
            GraphBuilder g(n);
            const auto res = build_and_classify_layer(g, LayerOptions{.conv = mode});
            ASSERT_TRUE(res.has_value()) << res.error().message;
            const ReceiptLayerPlan& plan = *res;
            EXPECT_EQ(plan.stores.size(), 2U);
            EXPECT_EQ(plan.mixing_outputs.size(), 2U);
            ASSERT_EQ(plan.states.size(), 1U);
            const ReceiptStatePlan& state = plan.states[0];
            EXPECT_EQ(receipt_value_columns(g.nodes, state.read), 1);
            ASSERT_TRUE(state.write.has_value());
            EXPECT_EQ(g.nodes[state.write->index()].op,
                      mode == StateWriteMode::Cpy ? ReceiptGraphOp::Cpy : ReceiptGraphOp::SetRows);
            ASSERT_TRUE(state.left.has_value());
            const std::size_t row = g.nodes[state.storage.index()].layout.nb()[1];
            EXPECT_EQ(state.left->axis, ReceiptTokenAxis::single());
            EXPECT_EQ(state.left->layout.view_offset(), static_cast<std::size_t>(kConvCell) * row);
            EXPECT_EQ(state.left->layout.element_count(),
                      static_cast<std::size_t>(kConvKeep * kEmbd));
        }
    }
}

TEST(ReceiptLayersPositive, RotatedCacheConstantIsGlueWhileWeightIsRefused) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{2}, std::int64_t{7}}) {
        SCOPED_TRACE(n);
        GraphBuilder g(n);
        const auto res =
            build_and_classify_layer(g, LayerOptions{.rotated = RotationMode::Constant});
        ASSERT_TRUE(res.has_value()) << res.error().message;
        const ReceiptLayerPlan& plan = *res;
        EXPECT_EQ(plan.matmuls.size(), 7U);
        EXPECT_EQ(plan.mixing_inputs.size(), 1U);
        EXPECT_EQ(plan.stores.size(), 2U);
        EXPECT_EQ(plan.mixing_outputs.size(), 1U);
        EXPECT_TRUE(plan.unchecked_weights.empty());
        EXPECT_EQ(receipt_value_columns(g.nodes, plan.mixing_inputs[0]), n);
        EXPECT_EQ(receipt_value_columns(g.nodes, plan.mixing_outputs[0]), n);
        for (const auto& store : plan.stores) {
            EXPECT_EQ(receipt_value_columns(g.nodes, store.source), n);
        }
    }

    GraphBuilder g(5);
    const auto err = build_and_classify_layer(g, LayerOptions{.rotated = RotationMode::Weight});
    ASSERT_FALSE(err.has_value());
    EXPECT_EQ(err.error().code, ReceiptClassifyErrorCode::LostTokenAxis);
    EXPECT_NE(err.error().message.find("cannot follow tokens into weight matmul"),
              std::string::npos);
}

TEST(ReceiptLayersPositive, BoundaryPastStageAndFinalLayerOutputRows) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{2}, std::int64_t{7}}) {
        GraphBuilder g_stage(n);
        const auto stage_res =
            build_and_classify_layer(g_stage, LayerOptions{.boundary_past_stage = true});
        ASSERT_TRUE(stage_res.has_value()) << stage_res.error().message;

        for (const bool moe : {false, true}) {
            for (const std::int64_t rows : {std::int64_t{0}, std::int64_t{1}}) {
                SCOPED_TRACE(testing::Message() << "n=" << n << " moe=" << moe << " rows=" << rows);
                GraphBuilder g(n);
                const auto res =
                    build_and_classify_layer(g, LayerOptions{.moe = moe, .output_rows = rows});
                ASSERT_TRUE(res.has_value()) << res.error().message;
                EXPECT_EQ(receipt_value_columns(g.nodes, res->exit), rows);
            }
        }
    }
}

TEST(ReceiptLayersPositive, MultiSequenceRecurrentStateLeftSliceTracksSequenceAxis) {
    GraphBuilder g(4, /*n_seqs=*/2);
    const ReceiptGraphNodeId import = g.input(ReceiptScalarType::F32, kEmbd, 4, 1, "import");
    const ReceiptGraphNodeId entry = g.scale(import, "entry");
    const ReceiptGraphNodeId storage = g.recurrent_state(kEmbd, 6, "rec_storage");
    const std::size_t row = g.nodes[storage.index()].layout.nb()[1];
    // Read 2 sequences at offset 0 (first snapshot of 2 rows).
    const ReceiptGraphNodeId state_read =
        g.view(storage, {kEmbd, 2, 1, 1}, {4U, row, row * 2U, row * 2U}, 0U, "state_read");
    const ReceiptGraphNodeId mixed =
        g.add_node(ReceiptGraphOp::SsmScan, make_layout(ReceiptScalarType::F32, {kEmbd, 4, 1, 1}),
                   {entry, state_read}, std::nullopt, 0, "ssm_scan");
    // Write 2 sequences x 3 snapshots: ne = {kEmbd, 2, 3, 1}, nb = {4, row, 2*row, 6*row}
    const ReceiptGraphNodeId state_dst =
        g.view(storage, {kEmbd, 2, 3, 1}, {4U, row, row * 2U, row * 6U}, 0U, "state_dst");
    g.add_node(ReceiptGraphOp::Cpy, make_layout(ReceiptScalarType::F32, {kEmbd, 2, 3, 1}),
               {mixed, state_dst}, std::nullopt, 0, "write_state");
    const ReceiptGraphNodeId gated = g.binary(ReceiptGraphOp::Mul, mixed, entry, "gated");
    const ReceiptGraphNodeId exit =
        g.mul_mat(g.weight(kEmbd, kEmbd, 1, ReceiptScalarType::F32, "wo"), gated, "exit");

    g.facts.layers.push_back(ReceiptLayerBounds{
        .layer = ReceiptLayerNumber::zero(),
        .entry = entry,
        .exit = exit,
    });
    const auto res = classify_receipt_graph(g.nodes, g.facts);
    ASSERT_TRUE(res.has_value()) << res.error().message;
    ASSERT_EQ(res->size(), 1U);
    ASSERT_EQ((*res)[0].states.size(), 1U);
    const ReceiptStatePlan& st = (*res)[0].states[0];
    EXPECT_EQ(receipt_value_columns(g.nodes, st.read), 2);
    ASSERT_TRUE(st.left.has_value());
    EXPECT_EQ(st.left->axis.axis_index(), std::size_t{1});
    EXPECT_EQ(st.left->layout.ne(), (std::array<std::int64_t, 4>{kEmbd, 2, 1, 1}));
}

TEST(ReceiptLayersRefusals, AllFourteenClassifierRefusalPathsAndGuards) {
    expect_refused(LayerOptions{.transposed_v = true}, "transposed",
                   ReceiptClassifyErrorCode::TransposedVCache);
    expect_refused(LayerOptions{.cross_layer = true}, "nothing commits",
                   ReceiptClassifyErrorCode::OpaqueGlueInput);
    expect_refused(LayerOptions{.unknown_op = true}, "not in the receipt op table",
                   ReceiptClassifyErrorCode::UnsupportedOp);
    expect_refused(LayerOptions{.big_mixing_weight = true}, "unchecked",
                   ReceiptClassifyErrorCode::TooManyUncheckedWeights);
    expect_refused(LayerOptions{.big_state_weight = true}, "unchecked",
                   ReceiptClassifyErrorCode::TooManyUncheckedWeights);
    expect_refused(LayerOptions{.unnamed_mask = true}, "neither persistent state",
                   ReceiptClassifyErrorCode::UncommittedMixingInput);
    expect_refused(LayerOptions{.mixing_reads_other_layer = true}, "neither persistent state",
                   ReceiptClassifyErrorCode::UncommittedMixingInput);
    expect_refused(LayerOptions{.region_reads_other_layer = true}, "neither persistent state",
                   ReceiptClassifyErrorCode::UncommittedMixingInput);
    expect_refused(LayerOptions{.matmul_of_other_layer = true}, "which nothing commits",
                   ReceiptClassifyErrorCode::UncommittedInput);
    expect_refused(LayerOptions{.stores_mixing_output = true},
                   "computed inside a token-mixing region",
                   ReceiptClassifyErrorCode::InvalidCacheWriteSource);
    expect_refused(LayerOptions{.recurrent_rows_write = true},
                   "writes a state its region did not read",
                   ReceiptClassifyErrorCode::StateWrittenNotRead);
    expect_refused(LayerOptions{.conv = StateWriteMode::SetRowsUncommittedOrder},
                   "orders its rows by", ReceiptClassifyErrorCode::UncommittedStateOrder);
    expect_refused(LayerOptions{.stores_other_layer = true}, "which nothing commits",
                   ReceiptClassifyErrorCode::InvalidCacheWriteSource);
    expect_refused(LayerOptions{.state_write_of_other_layer = true}, "state write",
                   ReceiptClassifyErrorCode::UncommittedStateSource);
}

TEST(ReceiptLayersRefusals, GraphStructureAndBoundaryGuards) {
    // Empty layers
    {
        GraphBuilder g(2);
        const auto res = classify_receipt_graph(g.nodes, g.facts);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ReceiptClassifyErrorCode::NoLayers);
    }

    // Invalid node reference
    {
        GraphBuilder g(2);
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = *ReceiptGraphNodeId::make(99),
            .exit = std::nullopt,
        });
        const auto res = classify_receipt_graph(g.nodes, g.facts);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ReceiptClassifyErrorCode::InvalidNodeReference);
    }

    // Non-contiguous layers & mixing reaching exit & batched weight & contracts over tokens
    {
        GraphBuilder g(4);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 4, 1, "in");
        const ReceiptGraphNodeId entry0 = g.scale(in, "e0");
        const ReceiptGraphNodeId exit0 = g.scale(entry0, "x0");
        const ReceiptGraphNodeId exit2 = g.scale(exit0, "x2");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry0,
            .exit = exit0,
        });
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = *ReceiptLayerNumber::make(2),
            .entry = exit0,
            .exit = exit2,
        });
        const auto res = classify_receipt_graph(g.nodes, g.facts);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ReceiptClassifyErrorCode::NonContiguousLayers);
    }

    // Batched weight matmul
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId bw =
            g.weight(kEmbd, kEmbd, 2, ReceiptScalarType::F32, "batched_w");
        const ReceiptGraphNodeId mm = g.mul_mat(bw, entry, "batched_mm");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = mm,
        });
        const auto res = classify_receipt_graph(g.nodes, g.facts);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ReceiptClassifyErrorCode::BatchedWeightMatmul);
    }

    // Token mixing reaches layer exit without weight matmul
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId mix = g.add_node(
            ReceiptGraphOp::SsmScan, make_layout(ReceiptScalarType::F32, {kEmbd, 2, 1, 1}), {entry},
            std::nullopt, 0, "mix");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = mix,
        });
        const auto res = classify_receipt_graph(g.nodes, g.facts);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ReceiptClassifyErrorCode::UncommittedExit);
    }
}

void expect_classify_failure(const GraphBuilder& g, ReceiptClassifyErrorCode expected) {
    const auto res = classify_receipt_graph(g.nodes, g.facts);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code, expected);
}

TEST(ReceiptLayersRefusals, RemainingClassifierAndBoundaryGuards) {
    // InvalidGraphFacts
    {
        GraphBuilder neg_tokens(-1, 1);
        expect_classify_failure(neg_tokens, ReceiptClassifyErrorCode::InvalidGraphFacts);

        GraphBuilder zero_seqs(1, 0);
        expect_classify_failure(zero_seqs, ReceiptClassifyErrorCode::InvalidGraphFacts);
    }

    // MissingBlockBoundary
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = std::nullopt,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::MissingBlockBoundary);
    }
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId exit = g.scale(in, "exit");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = std::nullopt,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::MissingBlockBoundary);
    }

    // InvalidLayerOrder
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId first = g.scale(in, "first");
        const ReceiptGraphNodeId second = g.scale(first, "second");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = second,
            .exit = first,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::InvalidLayerOrder);
    }

    // InvalidEntryShape
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 2, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId exit = g.scale(entry, "exit");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::InvalidEntryShape);
    }

    // ContractsOverTokens
    {
        GraphBuilder g(4);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 4, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId transposed = g.transpose(entry, "transposed");
        const ReceiptGraphNodeId exit = g.mul_mat(
            g.weight(4, kEmbd, 1, ReceiptScalarType::F32, "w_contract"), transposed, "mm_contract");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::ContractsOverTokens);
    }

    // UncommittedExperts
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId bad_ids = g.input(ReceiptScalarType::I32, 2, 2, 1, "bad_ids");
        const ReceiptGraphNodeId w_moe =
            g.weight(kEmbd, kEmbd, kExpert, ReceiptScalarType::F32, "w_moe");
        const ReceiptGraphNodeId exit = g.mul_mat_id(w_moe, entry, bad_ids, "moe_mm");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::UncommittedExperts);
    }

    // InvalidCellIndices
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId kv = g.state(kEmbd, 8, "kv");
        const ReceiptGraphNodeId not_cells = g.input(ReceiptScalarType::I32, 2, 1, 1, "not_cells");
        g.add_node(ReceiptGraphOp::SetRows, make_layout(ReceiptScalarType::F16, {kEmbd, 2, 1, 1}),
                   {entry, not_cells, kv}, std::nullopt, 0, "bad_set_rows");
        const ReceiptGraphNodeId exit =
            g.mul_mat(g.weight(kEmbd, kEmbd, 1, ReceiptScalarType::F32, "wo"), entry, "exit");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::InvalidCellIndices);
    }

    // PerTokenStateCopy
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId rec = g.recurrent_state(kEmbd, 4, "rec");
        g.add_node(ReceiptGraphOp::Cpy, make_layout(ReceiptScalarType::F32, {kEmbd, 2, 1, 1}),
                   {entry, rec}, std::nullopt, 0, "bad_state_cpy");
        const ReceiptGraphNodeId exit =
            g.mul_mat(g.weight(kEmbd, kEmbd, 1, ReceiptScalarType::F32, "wo"), entry, "exit");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::PerTokenStateCopy);
    }

    // MixingOutputIsView
    {
        GraphBuilder g(2);
        const ReceiptGraphNodeId in = g.input(ReceiptScalarType::F32, kEmbd, 2, 1, "in");
        const ReceiptGraphNodeId entry = g.scale(in, "entry");
        const ReceiptGraphNodeId mix =
            g.add_node(ReceiptGraphOp::FlashAttnExt,
                       make_layout(ReceiptScalarType::F32, {kHead, kHeads, 2, 1}), {entry},
                       std::nullopt, 0, "attn");
        const ReceiptGraphNodeId inplace = g.add_node(
            ReceiptGraphOp::Scale, make_layout(ReceiptScalarType::F32, {kHead, kHeads, 2, 1}),
            {mix}, mix, 0, "inplace_mix_out");
        const ReceiptGraphNodeId exit =
            g.mul_mat(g.weight(kHead, kEmbd, 1, ReceiptScalarType::F32, "wo"), inplace, "exit");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::MixingOutputIsView);
    }

    // LostStateSequenceAxis
    {
        GraphBuilder g(4, /*n_seqs=*/2);
        const ReceiptGraphNodeId import = g.input(ReceiptScalarType::F32, kEmbd, 4, 1, "import");
        const ReceiptGraphNodeId entry = g.scale(import, "entry");
        const ReceiptGraphNodeId storage = g.recurrent_state(kEmbd, 6, "rec_storage");
        const std::size_t row = g.nodes[storage.index()].layout.nb()[1];
        const ReceiptGraphNodeId state_read =
            g.view(storage, {kEmbd, 3, 1, 1}, {4U, row, row * 3U, row * 3U}, 0U, "bad_state_read");
        const ReceiptGraphNodeId mixed = g.add_node(
            ReceiptGraphOp::SsmScan, make_layout(ReceiptScalarType::F32, {kEmbd, 4, 1, 1}),
            {entry, state_read}, std::nullopt, 0, "ssm_scan");
        const ReceiptGraphNodeId gated = g.binary(ReceiptGraphOp::Mul, mixed, entry, "gated");
        const ReceiptGraphNodeId exit =
            g.mul_mat(g.weight(kEmbd, kEmbd, 1, ReceiptScalarType::F32, "wo"), gated, "exit");
        g.facts.layers.push_back(ReceiptLayerBounds{
            .layer = ReceiptLayerNumber::zero(),
            .entry = entry,
            .exit = exit,
        });
        expect_classify_failure(g, ReceiptClassifyErrorCode::LostStateSequenceAxis);
    }
}

void expect_attention_rejected(const ReceiptAttentionOpDesc& desc,
                               ReceiptClassifyErrorCode expected) {
    const auto res = validate_attention_op_desc(desc);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code, expected);
}

TEST(ReceiptLayersAttention, ClassifiesWindowsAndValidatesOpDesc) {
    EXPECT_EQ(classify_attention_window(ReceiptAttentionWindowSpec{.causal = false}),
              (ReceiptAttentionWindow{.kind = ReceiptAttentionWindowKind::Unsupported, .size = 0}));
    EXPECT_EQ(
        classify_attention_window(ReceiptAttentionWindowSpec{.causal = true, .is_swa = false}),
        (ReceiptAttentionWindow{.kind = ReceiptAttentionWindowKind::Causal, .size = 0}));
    EXPECT_EQ(classify_attention_window(ReceiptAttentionWindowSpec{
                  .causal = true,
                  .is_swa = true,
                  .swa_window = 512,
                  .swa_type = ReceiptSwaType::Standard,
              }),
              (ReceiptAttentionWindow{.kind = ReceiptAttentionWindowKind::Sliding, .size = 512}));
    EXPECT_EQ(classify_attention_window(ReceiptAttentionWindowSpec{
                  .causal = true,
                  .is_swa = true,
                  .swa_window = 256,
                  .swa_type = ReceiptSwaType::Chunked,
              }),
              (ReceiptAttentionWindow{.kind = ReceiptAttentionWindowKind::Chunked, .size = 256}));
    EXPECT_EQ(classify_attention_window(ReceiptAttentionWindowSpec{
                                            .causal = true,
                                            .is_swa = true,
                                            .swa_window = 0,
                                            .swa_type = ReceiptSwaType::Standard,
                                        })
                  .kind,
              ReceiptAttentionWindowKind::Unsupported);

    ReceiptAttentionOpDesc valid{
        .layer = ReceiptLayerNumber::zero(),
        .q_input = 0U,
        .k_store = 0U,
        .v_store = 1U,
        .output = 0U,
        .n_head = 8,
        .n_head_kv = 2,
        .q_head_dim = 64,
        .k_head_dim = 64,
        .v_head_dim = 64,
        .q_ne3 = 1,
        .scale = 0.125F,
        .max_bias = 0.0F,
        .softcap = 30.0F,
        .window = {.kind = ReceiptAttentionWindowKind::Causal, .size = 0},
        .has_sinks = true,
        .sinks_type = ReceiptScalarType::F32,
        .sinks_elements = 8,
        .output_gate = std::nullopt,
        .output_rotation_n = 0,
        .k_quantized = false,
    };
    EXPECT_TRUE(validate_attention_op_desc(valid).has_value());

    auto bad_store = valid;
    bad_store.v_store = bad_store.k_store;
    expect_attention_rejected(bad_store, ReceiptClassifyErrorCode::AttentionStoreMismatch);

    auto bad_out = valid;
    bad_out.output = std::nullopt;
    expect_attention_rejected(bad_out, ReceiptClassifyErrorCode::AttentionOutputUnfollowed);

    auto bad_alibi = valid;
    bad_alibi.max_bias = 1.0F;
    expect_attention_rejected(bad_alibi, ReceiptClassifyErrorCode::AttentionAlibiUnsupported);

    auto bad_mask = valid;
    bad_mask.window.kind = ReceiptAttentionWindowKind::Unsupported;
    expect_attention_rejected(bad_mask, ReceiptClassifyErrorCode::AttentionMaskUnsupported);

    auto bad_shape = valid;
    bad_shape.n_head_kv = 3;
    expect_attention_rejected(bad_shape, ReceiptClassifyErrorCode::AttentionShapeUnsupported);

    auto bad_sinks = valid;
    bad_sinks.sinks_elements = 4;
    expect_attention_rejected(bad_sinks, ReceiptClassifyErrorCode::AttentionSinksUnreadable);
}

} // namespace
