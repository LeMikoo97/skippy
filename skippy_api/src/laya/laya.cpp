#include "laya.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(std::is_standard_layout_v<laya_batch> && std::is_trivially_copyable_v<laya_batch>);
static_assert(std::is_standard_layout_v<laya_c_hparams> &&
              std::is_trivially_copyable_v<laya_c_hparams>);

// ======================================================================
// Reference (PyTorch): laya/common.py -> DecisionModel
//   h        = encoder(input_ids, attention_mask).last_hidden_state
//   h        = h + type_emb(qtype)[:, None, :]
//   for layer in head.layers: h = layer(h, src_key_padding_mask=pad)
//   m        = gather(h, marker_pos)
//   logits   = scorer(m).squeeze(-1); logits.masked_fill(~marker_mask, -1e4)
//   p        = softmax(logits.detach(), -1)
//   k        = marker_mask.sum(-1).clamp(min=2)
//   ent      = -(p * log(p)).sum(-1) / log(k)
//   top2     = p.topk(2, -1).values
//   feats    = [top2[:,0], top2[:,0]-top2[:,1], ent, k/255]
//   pooled   = h[:, 0]
//   act_logits = act_head(cat([pooled, feats], -1))
//
// The encoder is a ModernBERT (mmBERT) body: bidirectional attention with a
// per-layer dense/sliding window pattern, GeGLU FFN, RoPE (NEOX), norm_first
// residual blocks. The decision head is 2 norm_first TransformerEncoderLayers
// (full self-attention + ReLU FFN, like PyTorch nn.TransformerEncoderLayer),
// a scorer and an action head.
// ======================================================================

struct laya_encoder_layer {
    ggml_tensor* attn_norm = nullptr; // layer 0 is identity (may be null)
    ggml_tensor* wqkv = nullptr;
    ggml_tensor* wo = nullptr;
    ggml_tensor* ffn_up = nullptr;
    ggml_tensor* ffn_down = nullptr;
    ggml_tensor* ffn_norm = nullptr;
};

struct laya_head_layer {
    ggml_tensor* attn_norm = nullptr;
    ggml_tensor* attn_norm_b = nullptr;
    ggml_tensor* wqkv = nullptr;
    ggml_tensor* wqkv_b = nullptr;
    ggml_tensor* wo = nullptr;
    ggml_tensor* wo_b = nullptr;
    ggml_tensor* ffn_norm = nullptr;
    ggml_tensor* ffn_norm_b = nullptr;
    ggml_tensor* ffn_up = nullptr;
    ggml_tensor* ffn_up_b = nullptr;
    ggml_tensor* ffn_down = nullptr;
    ggml_tensor* ffn_down_b = nullptr;
};

struct laya_model {
    laya_hparams hparams;

    ggml_context_ptr ctx_meta; // tensor definitions from the gguf header
    gguf_context_ptr ctx_gguf;
    ggml_context_ptr ctx_data; // data context holding the real tensors

    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_ptr buf;

    // self-contained tokenizer data (mmBERT BPE)
    struct pair_hash {
        size_t operator()(const std::pair<std::string, std::string>& p) const {
            return std::hash<std::string>{}(p.first) ^ (std::hash<std::string>{}(p.second) << 1U);
        }
    };
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::pair<std::string, std::string>, uint32_t, pair_hash> merge_rank;
    int32_t bos_id = 2;
    int32_t eos_id = 1;
    int32_t sep_id = 1;
    int32_t mask_id = 4;
    int32_t unk_id = 3;
    int32_t pad_id = 0;

    ggml_tensor* tok_embd = nullptr;
    ggml_tensor* tok_norm = nullptr;
    ggml_tensor* output_norm = nullptr;

    std::vector<laya_encoder_layer> layers;
    ggml_tensor* type_emb = nullptr;
    std::vector<laya_head_layer> head_layers;

    ggml_tensor* scorer_0 = nullptr;
    ggml_tensor* scorer_0_b = nullptr;
    ggml_tensor* scorer_1 = nullptr;
    ggml_tensor* scorer_1_b = nullptr;
    ggml_tensor* scorer_3 = nullptr;
    ggml_tensor* scorer_3_b = nullptr;
    ggml_tensor* act_head_0 = nullptr;
    ggml_tensor* act_head_0_b = nullptr;
    ggml_tensor* act_head_2 = nullptr;
    ggml_tensor* act_head_2_b = nullptr;
};

struct laya_context {
    const laya_model* model = nullptr;

    ggml_backend_t backend = nullptr; // primary compute backend
    ggml_backend_t backend_gpu = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_ptr sched;

    int n_threads = 1;
};

namespace {

void laya_log(std::string_view msg) noexcept {
    std::fputs("laya: ", stderr);
    std::fwrite(msg.data(), 1, msg.size(), stderr);
    std::fputc('\n', stderr);
}

// ---- GGUF helpers ------------------------------------------------------

uint32_t gguf_get_u32(const gguf_context* ctx, const char* key, uint32_t def = 0) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return def;
    }
    return gguf_get_val_u32(ctx, id);
}

float gguf_get_f32(const gguf_context* ctx, const char* key, float def = 0.0F) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return def;
    }
    return gguf_get_val_f32(ctx, id);
}

std::vector<float> gguf_get_arr_f32(const gguf_context* ctx, const char* key) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return {};
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, id) != GGUF_TYPE_FLOAT32) {
        return {};
    }
    const size_t n = gguf_get_arr_n(ctx, id);
    const auto* data = static_cast<const float*>(gguf_get_arr_data(ctx, id));
    return {data, data + n}; // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

constexpr std::string_view kLayaSpace = "\xe2\x96\x81"; // U+2581 (▁)

size_t laya_utf8_len(std::string_view s) noexcept {
    if (s.empty()) {
        return 0;
    }
    const auto lead = static_cast<uint8_t>(s[0]);
    if (lead < 0x80U) {
        return 1;
    }
    if ((lead & 0xE0U) == 0xC0U && s.size() >= 2) {
        return 2;
    }
    if ((lead & 0xF0U) == 0xE0U && s.size() >= 3) {
        return 3;
    }
    if ((lead & 0xF8U) == 0xF0U && s.size() >= 4) {
        return 4;
    }
    return 1;
}

std::vector<std::string> laya_word_to_symbols(const laya_model* model, std::string_view word) {
    std::vector<std::string> syms;
    size_t i = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): variable-length UTF-8 byte advance
    while (i < word.size()) {
        const size_t len = laya_utf8_len(word.substr(i));
        const std::string ch{word.substr(i, len)};
        i += len;

        if (model->token_to_id.contains(ch)) {
            syms.push_back(ch);
            continue;
        }
        std::array<char, 16> buf{};
        for (const unsigned char b : ch) {
            std::snprintf(buf.data(), buf.size(), "<0x%02X>", static_cast<int>(b));
            syms.emplace_back(buf.data());
        }
    }
    return syms;
}

bool laya_merge_best_pair(const laya_model* model, std::vector<std::string>& syms) {
    int64_t best_rank = -1;
    size_t best_i = 0;
    for (const size_t k : std::views::iota(size_t{0}, syms.size() - 1)) {
        const auto it = model->merge_rank.find(std::make_pair(syms[k], syms[k + 1]));
        if (it != model->merge_rank.end() &&
            (best_rank < 0 || std::cmp_less(it->second, best_rank))) {
            best_rank = static_cast<int64_t>(it->second);
            best_i = k;
        }
    }
    if (best_rank < 0) {
        return false;
    }
    const std::string a = syms[best_i];
    const std::string b = syms[best_i + 1];
    std::vector<std::string> merged;
    merged.reserve(syms.size());
    size_t k = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): adjacent-pair merge advances index by 1 or 2
    while (k < syms.size()) {
        if (k + 1 < syms.size() && syms[k] == a && syms[k + 1] == b) {
            merged.push_back(a + b);
            k += 2;
        } else {
            merged.push_back(syms[k]);
            ++k;
        }
    }
    syms.swap(merged);
    return true;
}

// greedy byte-level BPE over the codepoint symbols of one word
void laya_bpe_encode(const laya_model* model, std::string_view word, std::vector<int32_t>& out) {
    std::vector<std::string> syms = laya_word_to_symbols(model, word);
    // NOLINTNEXTLINE(skippy-no-raw-loops): iterative greedy BPE merge until fixpoint
    while (syms.size() > 1 && laya_merge_best_pair(model, syms)) {
    }
    for (const auto& s : syms) {
        const auto it = model->token_to_id.find(s);
        if (it == model->token_to_id.end()) {
            throw std::runtime_error("laya_tokenize: produced unknown symbol: " + s);
        }
        out.push_back(it->second);
    }
}

void laya_read_hparams(const gguf_context* ctx_gguf, laya_hparams& hp) {
    hp.n_embd = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.embedding_length"));
    hp.n_layer = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.block_count"));
    hp.n_head = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.attention.head_count"));
    hp.n_ff = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.feed_forward_length"));
    hp.n_vocab = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.vocab_size"));
    hp.n_qtype = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.n_qtype", 3));
    hp.marker_token_id = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.marker_token_id"));
    hp.max_len = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.max_len", 1024));
    hp.head_max_len = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.head_max_len", 256));
    hp.n_act = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.act_classes", 2));
    hp.n_head_layers = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.head_layers", 2));
    hp.n_swa = static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.attention.sliding_window", 0));
    hp.swa_pattern =
        static_cast<int32_t>(gguf_get_u32(ctx_gguf, "laya.attention.sliding_window_pattern", 0));
    hp.norm_eps = gguf_get_f32(ctx_gguf, "laya.attention.layer_norm_rms_epsilon", 1e-5F);
    hp.rope_freq_base = gguf_get_f32(ctx_gguf, "laya.rope.freq_base", 10000.0F);
    hp.rope_freq_base_swa = gguf_get_f32(ctx_gguf, "laya.rope.freq_base_swa", hp.rope_freq_base);

    if (hp.n_embd == 0 || hp.n_layer == 0 || hp.n_head == 0) {
        throw std::runtime_error("invalid laya hparams (missing encoder dims)");
    }
    if (hp.n_embd % hp.n_head != 0) {
        throw std::runtime_error("n_embd not divisible by n_head");
    }
    hp.n_embd_head = hp.n_embd / hp.n_head;

    hp.temperature = gguf_get_arr_f32(ctx_gguf, "laya.temperature");
    if (hp.temperature.empty()) {
        hp.temperature.assign(static_cast<size_t>(std::max(1, hp.n_qtype)), 1.0F);
    }
    if (std::cmp_less(hp.temperature.size(), hp.n_qtype)) {
        hp.temperature.resize(static_cast<size_t>(hp.n_qtype), hp.temperature.back());
    }
}

void laya_read_vocab(const gguf_context* ctx_gguf, laya_model& model) {
    auto get_special = [&](const char* key, int32_t def) {
        const int64_t id = gguf_find_key(ctx_gguf, key);
        return id < 0 ? def : static_cast<int32_t>(gguf_get_val_u32(ctx_gguf, id));
    };

    model.bos_id = get_special("tokenizer.ggml.bos_token_id", 2);
    model.eos_id = get_special("tokenizer.ggml.eos_token_id", 1);
    model.sep_id = get_special("tokenizer.ggml.seperator_token_id", model.eos_id);
    model.mask_id = get_special("tokenizer.ggml.mask_token_id", 4);
    model.unk_id = get_special("tokenizer.ggml.unknown_token_id", 3);
    model.pad_id = get_special("tokenizer.ggml.padding_token_id", 0);

    const int64_t tid = gguf_find_key(ctx_gguf, "tokenizer.ggml.tokens");
    if (tid < 0) {
        throw std::runtime_error("missing tokenizer.ggml.tokens in GGUF");
    }
    const size_t n_tokens = gguf_get_arr_n(ctx_gguf, tid);
    model.token_to_id.reserve(n_tokens);
    for (const size_t i : std::views::iota(size_t{0}, n_tokens)) {
        model.token_to_id.emplace(gguf_get_arr_str(ctx_gguf, tid, i), static_cast<int32_t>(i));
    }

    const int64_t mid = gguf_find_key(ctx_gguf, "tokenizer.ggml.merges");
    if (mid < 0) {
        return;
    }
    const size_t n_merges = gguf_get_arr_n(ctx_gguf, mid);
    model.merge_rank.reserve(n_merges);
    for (const size_t i : std::views::iota(size_t{0}, n_merges)) {
        const std::string word = gguf_get_arr_str(ctx_gguf, mid, i);
        const size_t pos = word.find(' ', 1);
        if (pos == std::string::npos) {
            continue;
        }
        model.merge_rank.emplace(std::make_pair(word.substr(0, pos), word.substr(pos + 1)),
                                 static_cast<uint32_t>(i));
    }
}

ggml_backend_t laya_select_backend(const char* device) {
    ggml_backend_t backend = nullptr;
    const std::string device_name = device != nullptr ? device : "";
    if (device_name == "auto") {
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    } else if (!device_name.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(device_name.c_str());
        if (dev == nullptr) {
            throw std::runtime_error("laya: no backend device named " + device_name);
        }
        backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            throw std::runtime_error("laya: failed to initialize backend device " + device_name);
        }
    }
    if (backend == nullptr) {
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (backend == nullptr) {
        throw std::runtime_error("failed to initialize a laya backend");
    }
    return backend;
}

void laya_load_weights(const char* fname, const gguf_context* ctx_gguf, laya_model& model,
                       const std::vector<ggml_tensor*>& tensors_data) {
    std::map<std::string, size_t> tensor_offset;
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    for (const int64_t i : std::views::iota(int64_t{0}, n_tensors)) {
        tensor_offset[gguf_get_tensor_name(ctx_gguf, i)] =
            gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, i);
    }

    std::ifstream fin(fname, std::ios::binary);
    if (!fin) {
        throw std::runtime_error("failed to open " + std::string(fname));
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(model.backend);
    model.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_data.get(), buft));
    ggml_backend_buffer_set_usage(model.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> read_buf;
    for (ggml_tensor* cur : tensors_data) {
        if (cur == nullptr) {
            throw std::runtime_error("missing data tensor in ctx_data");
        }
        const auto it_off = tensor_offset.find(cur->name);
        if (it_off == tensor_offset.end()) {
            throw std::runtime_error("missing offset for tensor " + std::string(cur->name));
        }
        fin.seekg(static_cast<std::streamoff>(it_off->second), std::ios::beg);
        if (!fin) {
            throw std::runtime_error("failed to seek for tensor " + std::string(cur->name));
        }
        const size_t num_bytes = ggml_nbytes(cur);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(static_cast<char*>(cur->data), static_cast<std::streamsize>(num_bytes));
        } else {
            read_buf.resize(num_bytes);
            fin.read(reinterpret_cast<char*>(read_buf.data()),
                     static_cast<std::streamsize>(num_bytes));
            ggml_backend_tensor_set(cur, read_buf.data(), 0, num_bytes);
        }
    }
}

void laya_bind_model_tensors(ggml_context* meta, laya_model& model,
                             std::vector<ggml_tensor*>& tensors_data) {
    auto get_tensor = [&](const std::string& name, bool required = true) -> ggml_tensor* {
        ggml_tensor* cur = ggml_get_tensor(meta, name.c_str());
        if (cur == nullptr) {
            if (required) {
                throw std::runtime_error("missing tensor: " + name);
            }
            return nullptr;
        }
        ggml_tensor* data_tensor = ggml_dup_tensor(model.ctx_data.get(), cur);
        ggml_set_name(data_tensor, cur->name);
        tensors_data.push_back(data_tensor);
        return data_tensor;
    };

    const auto& hp = model.hparams;
    model.tok_embd = get_tensor("token_embd.weight");
    model.tok_norm = get_tensor("token_embd_norm.weight", false);
    model.output_norm = get_tensor("output_norm.weight", false);

    model.layers.resize(static_cast<size_t>(hp.n_layer));
    for (const int32_t il : std::views::iota(int32_t{0}, hp.n_layer)) {
        auto& layer = model.layers[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";

        // layer 0 uses an identity attn pre-norm (ModernBERT)
        layer.attn_norm = il == 0 ? nullptr : get_tensor(p + "attn_norm.weight");
        layer.wqkv = get_tensor(p + "attn_qkv.weight");
        layer.wo = get_tensor(p + "attn_output.weight");
        layer.ffn_up = get_tensor(p + "ffn_up.weight");
        layer.ffn_down = get_tensor(p + "ffn_down.weight");
        layer.ffn_norm = get_tensor(p + "ffn_norm.weight");
    }

    model.type_emb = get_tensor("type_emb.weight");

    model.head_layers.resize(static_cast<size_t>(hp.n_head_layers));
    for (const int32_t il : std::views::iota(int32_t{0}, hp.n_head_layers)) {
        auto& layer = model.head_layers[static_cast<size_t>(il)];
        const std::string p = "head." + std::to_string(il) + ".";

        layer.attn_norm = get_tensor(p + "attn_norm.weight");
        layer.attn_norm_b = get_tensor(p + "attn_norm.bias");
        layer.wqkv = get_tensor(p + "attn_qkv.weight");
        layer.wqkv_b = get_tensor(p + "attn_qkv.bias");
        layer.wo = get_tensor(p + "attn_output.weight");
        layer.wo_b = get_tensor(p + "attn_output.bias");
        layer.ffn_norm = get_tensor(p + "ffn_norm.weight");
        layer.ffn_norm_b = get_tensor(p + "ffn_norm.bias");
        layer.ffn_up = get_tensor(p + "ffn_up.weight");
        layer.ffn_up_b = get_tensor(p + "ffn_up.bias");
        layer.ffn_down = get_tensor(p + "ffn_down.weight");
        layer.ffn_down_b = get_tensor(p + "ffn_down.bias");
    }

    model.scorer_0 = get_tensor("scorer.0.weight");
    model.scorer_0_b = get_tensor("scorer.0.bias");
    model.scorer_1 = get_tensor("scorer.1.weight");
    model.scorer_1_b = get_tensor("scorer.1.bias");
    model.scorer_3 = get_tensor("scorer.3.weight");
    model.scorer_3_b = get_tensor("scorer.3.bias");

    model.act_head_0 = get_tensor("act_head.0.weight");
    model.act_head_0_b = get_tensor("act_head.0.bias");
    model.act_head_2 = get_tensor("act_head.2.weight");
    model.act_head_2_b = get_tensor("act_head.2.bias");
}

// ---- graph helpers ------------------------------------------------------

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): ggml layer-norm operand order (cur, w, b)
ggml_tensor* laya_norm(ggml_context* ctx0, ggml_tensor* cur, ggml_tensor* w, ggml_tensor* b,
                       float eps) {
    cur = ggml_norm(ctx0, cur, eps);
    if (w != nullptr) {
        cur = ggml_mul(ctx0, cur, w);
    }
    if (b != nullptr) {
        cur = ggml_add(ctx0, cur, b);
    }
    return cur;
}

// bidirectional multi-head attention without KV cache.
// qkv: {Q, K, V} [n_embd_head, n_head, n_tokens]; mask: [n_tokens, n_tokens, 1, 1]
// returns [n_embd, n_tokens]
ggml_tensor* laya_attn(ggml_context* ctx0, const std::array<ggml_tensor*, 3>& qkv,
                       ggml_tensor* kq_mask, float kq_scale) {
    ggml_tensor* q = ggml_permute(ctx0, qkv[0], 0, 2, 1, 3); // [n_embd_head, n_tokens, n_head, 1]
    ggml_tensor* k = ggml_permute(ctx0, qkv[1], 0, 2, 1, 3);
    ggml_tensor* v = ggml_permute(ctx0, qkv[2], 0, 2, 1, 3);

    ggml_tensor* kq = ggml_mul_mat(ctx0, k, q); // [n_tokens, n_tokens, n_head, 1]
    ggml_prec_set_acc(kq, GGML_PREC_F32);
    kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0F);

    v = ggml_cont(ctx0, ggml_transpose(ctx0, v)); // [n_tokens, n_embd_head, n_head, 1]

    ggml_tensor* kqv = ggml_mul_mat(ctx0, v, kq);           // [n_embd_head, n_tokens, n_head, 1]
    ggml_tensor* cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3); // [n_embd_head, n_head, n_tokens, 1]
    cur = ggml_cont_2d(ctx0, cur, cur->ne[0] * cur->ne[1],
                       cur->ne[2] * cur->ne[3]); // [n_embd, n_tokens]

    return cur;
}

// fused QKV projection + split into per-head views.
// qkv: [3*n_embd, n_tokens] (already projected); b applied by the caller
// returns contiguous per-head tensors [n_embd_head, n_head, n_tokens]
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): dimensions (n_embd_head, n_head, n_tokens)
std::array<ggml_tensor*, 3> laya_qkv_views(ggml_context* ctx0, ggml_tensor* qkv,
                                           int64_t n_embd_head, int64_t n_head, int64_t n_tokens) {
    const int64_t n_embd = n_embd_head * n_head;

    auto block = [&](int64_t offset) -> ggml_tensor* {
        ggml_tensor* t =
            ggml_view_2d(ctx0, qkv, n_embd, n_tokens, qkv->nb[1],
                         static_cast<size_t>(offset) * ggml_row_size(qkv->type, n_embd));
        t = ggml_cont(ctx0, t);
        t = ggml_reshape_3d(ctx0, t, n_embd_head, n_head, n_tokens);
        return t;
    };

    return {block(0), block(1), block(2)};
}

// RoPE (GPT-NeoX) on [n_embd_head, n_head, n_tokens] Q/K tensors.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): RoPE signature matches ggml_rope_ext
void laya_rope(ggml_context* ctx0, std::array<ggml_tensor*, 3>& qkv, ggml_tensor* inp_pos,
               int n_dims, float freq_base, int n_ctx_orig) {
    qkv[0] = ggml_rope_ext(ctx0, qkv[0], inp_pos, nullptr, n_dims, GGML_ROPE_TYPE_NEOX, n_ctx_orig,
                           freq_base, 1.0F, 0.0F, 1.0F, 32.0F, 1.0F);
    qkv[1] = ggml_rope_ext(ctx0, qkv[1], inp_pos, nullptr, n_dims, GGML_ROPE_TYPE_NEOX, n_ctx_orig,
                           freq_base, 1.0F, 0.0F, 1.0F, 32.0F, 1.0F);
}

bool laya_is_swa(int32_t il, int32_t pattern) {
    if (pattern <= 0) {
        return false;
    }
    return il % pattern != 0;
}

std::pair<std::vector<float>, std::vector<float>> laya_build_masks(const laya_batch& batch,
                                                                   int32_t n_swa) {
    const auto n = static_cast<size_t>(batch.n_tokens);
    std::vector<float> mask(n * n, -INFINITY);
    std::vector<float> mask_swa(n * n, -INFINITY);

    const int32_t half = (n_swa / 2) + 1;

    for (const size_t i1 : std::views::iota(size_t{0}, n)) {
        const int32_t s1 = batch.seq_id[i1];
        const int32_t p1 = batch.positions[i1];
        for (const size_t i0 : std::views::iota(size_t{0}, n)) {
            if (batch.seq_id[i0] != s1) {
                continue;
            }
            const int32_t p0 = batch.positions[i0];
            mask[(i1 * n) + i0] = 0.0F;
            if (half <= 0 || std::abs(p1 - p0) <= half) {
                mask_swa[(i1 * n) + i0] = 0.0F;
            }
        }
    }
    return {std::move(mask), std::move(mask_swa)};
}

struct laya_graph {
    ggml_context_ptr ctx;
    ggml_cgraph* gf = nullptr;

    ggml_tensor* inp_tokens = nullptr;
    ggml_tensor* inp_pos = nullptr;
    ggml_tensor* inp_qtype = nullptr;
    ggml_tensor* kq_mask = nullptr;
    ggml_tensor* kq_mask_swa = nullptr;
    ggml_tensor* marker_pos = nullptr;
    ggml_tensor* marker_mask = nullptr;
    ggml_tensor* seq_start = nullptr;

    ggml_tensor* logits = nullptr;
    ggml_tensor* act_logits = nullptr;
};

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): internal output tensor pair
laya_graph laya_graph_build(const laya_model* model, const laya_batch& batch,
                            ggml_tensor* out_logits, ggml_tensor* out_act) {
    const auto& hp = model->hparams;
    const int64_t n_tokens = batch.n_tokens;
    const int64_t n_seqs = batch.n_seqs;

    struct ggml_init_params params = {
        .mem_size = ggml_tensor_overhead() * 16384,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };

    laya_graph g;
    g.ctx.reset(ggml_init(params));
    ggml_context* ctx0 = g.ctx.get();
    g.gf = ggml_new_graph_custom(ctx0, 8192, false);

    const float kq_scale = 1.0F / std::sqrt(static_cast<float>(hp.n_embd_head));
    const int n_ctx_orig = 8192;

    // ---- inputs ----
    g.inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(g.inp_tokens, "inp_tokens");
    ggml_set_input(g.inp_tokens);

    g.inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(g.inp_pos, "inp_pos");
    ggml_set_input(g.inp_pos);

    g.inp_qtype = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(g.inp_qtype, "inp_qtype");
    ggml_set_input(g.inp_qtype);

    g.kq_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(g.kq_mask, "kq_mask");
    ggml_set_input(g.kq_mask);

    g.kq_mask_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, n_tokens);
    ggml_set_name(g.kq_mask_swa, "kq_mask_swa");
    ggml_set_input(g.kq_mask_swa);

    g.marker_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, LAYA_MAX_MARKERS, n_seqs);
    ggml_set_name(g.marker_pos, "marker_pos");
    ggml_set_input(g.marker_pos);

    g.marker_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, LAYA_MAX_MARKERS, n_seqs);
    ggml_set_name(g.marker_mask, "marker_mask");
    ggml_set_input(g.marker_mask);

    g.seq_start = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
    ggml_set_name(g.seq_start, "seq_start");
    ggml_set_input(g.seq_start);

    ggml_tensor* cur = nullptr;
    ggml_tensor* inpL = nullptr;

    // ---- input embeddings + embedding norm ----
    inpL = ggml_cast(ctx0, ggml_get_rows(ctx0, model->tok_embd, g.inp_tokens), GGML_TYPE_F32);
    if (model->tok_norm != nullptr) {
        inpL = laya_norm(ctx0, inpL, model->tok_norm, nullptr, hp.norm_eps);
    }

    // ---- encoder (ModernBERT) ----
    for (const int32_t il : std::views::iota(int32_t{0}, hp.n_layer)) {
        const auto& layer = model->layers[static_cast<size_t>(il)];
        const bool is_swa = hp.n_swa > 0 && laya_is_swa(il, hp.swa_pattern);
        const float freq_base = is_swa ? hp.rope_freq_base_swa : hp.rope_freq_base;

        cur = inpL;
        if (layer.attn_norm != nullptr) {
            cur = laya_norm(ctx0, inpL, layer.attn_norm, nullptr, hp.norm_eps);
        }

        ggml_tensor* qkv_full = ggml_mul_mat(ctx0, layer.wqkv, cur); // [3*n_embd, n_tokens]
        auto qkv = laya_qkv_views(ctx0, qkv_full, hp.n_embd_head, hp.n_head, n_tokens);
        laya_rope(ctx0, qkv, g.inp_pos, hp.n_embd_head, freq_base, n_ctx_orig);

        cur = laya_attn(ctx0, qkv, is_swa ? g.kq_mask_swa : g.kq_mask, kq_scale);
        cur = ggml_mul_mat(ctx0, layer.wo, cur); // attn output projection (Wo)

        ggml_tensor* ffn_inp = ggml_add(ctx0, cur, inpL);

        cur = laya_norm(ctx0, ffn_inp, layer.ffn_norm, nullptr, hp.norm_eps);
        cur = ggml_mul_mat(ctx0, layer.ffn_up, cur);   // [2*n_ff, n_tokens]
        cur = ggml_geglu_erf(ctx0, cur);               // GeGLU with erf GELU, matching PyTorch
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur); // [n_embd, n_tokens]

        inpL = ggml_add(ctx0, cur, ffn_inp);
    }

    if (model->output_norm != nullptr) {
        inpL = laya_norm(ctx0, inpL, model->output_norm, nullptr, hp.norm_eps);
    }

    // ---- type embedding ----
    inpL = ggml_add(ctx0, inpL, ggml_get_rows(ctx0, model->type_emb, g.inp_qtype));
    ggml_set_name(inpL, "type_emb_out");

    // ---- decision head transformer layers (norm_first, full self-attn) ----
    for (const int32_t il : std::views::iota(int32_t{0}, hp.n_head_layers)) {
        const auto& layer = model->head_layers[static_cast<size_t>(il)];

        cur = laya_norm(ctx0, inpL, layer.attn_norm, layer.attn_norm_b, hp.norm_eps);

        ggml_tensor* qkv_full = ggml_mul_mat(ctx0, layer.wqkv, cur);
        if (layer.wqkv_b != nullptr) {
            qkv_full = ggml_add(ctx0, qkv_full, layer.wqkv_b);
        }
        auto qkv = laya_qkv_views(ctx0, qkv_full, hp.n_embd_head, hp.n_head, n_tokens);
        cur = laya_attn(ctx0, qkv, g.kq_mask, kq_scale);

        cur = ggml_mul_mat(ctx0, layer.wo, cur);
        if (layer.wo_b != nullptr) {
            cur = ggml_add(ctx0, cur, layer.wo_b);
        }

        ggml_tensor* res_inp = ggml_add(ctx0, cur, inpL);

        cur = laya_norm(ctx0, res_inp, layer.ffn_norm, layer.ffn_norm_b, hp.norm_eps);
        cur = ggml_mul_mat(ctx0, layer.ffn_up, cur); // [4*d, n_tokens]
        if (layer.ffn_up_b != nullptr) {
            cur = ggml_add(ctx0, cur, layer.ffn_up_b);
        }
        cur = ggml_relu(ctx0, cur);
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur); // [d, n_tokens]
        if (layer.ffn_down_b != nullptr) {
            cur = ggml_add(ctx0, cur, layer.ffn_down_b);
        }

        inpL = ggml_add(ctx0, cur, res_inp);
    }

    // ---- gather hidden states at marker positions ----
    ggml_tensor* marker_pos_flat =
        ggml_reshape_2d(ctx0, g.marker_pos, LAYA_MAX_MARKERS * n_seqs, 1);
    ggml_tensor* markers =
        ggml_get_rows(ctx0, inpL, marker_pos_flat); // [n_embd, n_markers_max * n_seqs]
    markers = ggml_reshape_3d(ctx0, markers, hp.n_embd, LAYA_MAX_MARKERS, n_seqs);
    ggml_set_name(markers, "markers");

    // ---- scorer: LayerNorm -> Linear -> GELU -> Linear(1) ----
    cur = laya_norm(ctx0, markers, model->scorer_0, model->scorer_0_b, hp.norm_eps);
    cur = ggml_mul_mat(ctx0, model->scorer_1, cur);
    if (model->scorer_1_b != nullptr) {
        cur = ggml_add(ctx0, cur, model->scorer_1_b);
    }
    cur = ggml_gelu_erf(ctx0, cur);
    cur = ggml_mul_mat(ctx0, model->scorer_3, cur); // [1, n_markers, n_seqs]
    if (model->scorer_3_b != nullptr) {
        cur = ggml_add(ctx0, cur, model->scorer_3_b);
    }

    ggml_tensor* logits = ggml_reshape_2d(ctx0, cur, LAYA_MAX_MARKERS, n_seqs);
    ggml_set_name(logits, "logits");

    // mask invalid markers with -1e4: logits = where(mask, logits, -1e4)
    {
        ggml_tensor* mask_f = ggml_cast(ctx0, g.marker_mask, GGML_TYPE_F32);
        ggml_tensor* ones = ggml_scale_bias(ctx0, mask_f, 0.0F, 1.0F);
        logits = ggml_add(ctx0, ggml_mul(ctx0, logits, mask_f),
                          ggml_scale(ctx0, ggml_sub(ctx0, ones, mask_f), -1e4F));
        ggml_set_name(logits, "logits_masked");
    }

    ggml_tensor* probs = ggml_soft_max(ctx0, logits);

    // ---- act head features ----
    ggml_tensor* k_f = ggml_cast(ctx0, g.marker_mask, GGML_TYPE_F32);
    ggml_tensor* k = ggml_clamp(ctx0, ggml_sum_rows(ctx0, k_f), 2.0F, FLT_MAX);

    ggml_tensor* p_clamped = ggml_clamp(ctx0, probs, 1e-9F, FLT_MAX);
    ggml_tensor* ent = ggml_div(
        ctx0, ggml_neg(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, probs, ggml_log(ctx0, p_clamped)))),
        ggml_log(ctx0, k));

    ggml_tensor* sort_idx = ggml_argsort(ctx0, probs, GGML_SORT_ORDER_DESC);
    ggml_tensor* top1_idx =
        ggml_cont(ctx0, ggml_view_2d(ctx0, sort_idx, 1, n_seqs, sort_idx->nb[1], 0));
    ggml_tensor* top2_idx =
        ggml_cont(ctx0, ggml_view_2d(ctx0, sort_idx, 1, n_seqs, sort_idx->nb[1], sort_idx->nb[0]));

    ggml_tensor* probs4 = ggml_reshape_4d(ctx0, probs, 1, LAYA_MAX_MARKERS, n_seqs, 1);
    ggml_tensor* b1 = ggml_reshape_4d(ctx0, top1_idx, 1, n_seqs, 1, 1);
    ggml_tensor* b2 = ggml_reshape_4d(ctx0, top2_idx, 1, n_seqs, 1, 1);

    ggml_tensor* top1 = ggml_view_1d(ctx0, ggml_get_rows(ctx0, probs4, b1), n_seqs, 0);
    ggml_tensor* top2 = ggml_view_1d(ctx0, ggml_get_rows(ctx0, probs4, b2), n_seqs, 0);

    ggml_tensor* f0 = ggml_reshape_2d(ctx0, top1, 1, n_seqs);
    ggml_tensor* f1 = ggml_reshape_2d(ctx0, ggml_sub(ctx0, top1, top2), 1, n_seqs);
    ggml_tensor* f2 = ggml_reshape_2d(ctx0, ent, 1, n_seqs);
    ggml_tensor* f3 = ggml_reshape_2d(ctx0, ggml_scale(ctx0, k, 1.0F / 255.0F), 1, n_seqs);

    ggml_tensor* feats =
        ggml_concat(ctx0, ggml_concat(ctx0, ggml_concat(ctx0, f0, f1, 0), f2, 0), f3, 0);

    ggml_tensor* pooled = ggml_get_rows(ctx0, inpL, g.seq_start);
    ggml_tensor* act_in = ggml_concat(ctx0, pooled, feats, 0);

    cur = ggml_mul_mat(ctx0, model->act_head_0, act_in);
    if (model->act_head_0_b != nullptr) {
        cur = ggml_add(ctx0, cur, model->act_head_0_b);
    }
    cur = ggml_gelu_erf(ctx0, cur);
    cur = ggml_mul_mat(ctx0, model->act_head_2, cur);
    if (model->act_head_2_b != nullptr) {
        cur = ggml_add(ctx0, cur, model->act_head_2_b);
    }

    g.act_logits = cur;
    ggml_set_name(g.act_logits, "act_logits");

    g.logits = logits;
    if (out_logits != nullptr && out_act != nullptr) {
        ggml_build_forward_expand(g.gf, ggml_cpy(ctx0, logits, out_logits));
        ggml_build_forward_expand(g.gf, ggml_cpy(ctx0, cur, out_act));
    }

    return g;
}

void laya_c_clear_err(char* err_buf, size_t err_cap) noexcept {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
}

void laya_c_write_err(char* err_buf, size_t err_cap, const char* msg) noexcept {
    if (err_buf != nullptr && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s", msg != nullptr ? msg : "unknown error");
    }
}

} // namespace

// ---- model loading ------------------------------------------------------

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): C ABI parameter order (fname, device)
laya_model* laya_model_load_from_file(const char* fname, const char* device) {
    auto model = std::make_unique<laya_model>();

    struct ggml_context* meta = nullptr;
    struct gguf_init_params params = {
        .no_alloc = true,
        .ctx = &meta,
    };

    model->ctx_gguf.reset(gguf_init_from_file(fname, params));
    if (model->ctx_gguf.get() == nullptr) {
        throw std::runtime_error(std::string("failed to load laya model from ") + fname +
                                 " (does the file exist?)");
    }
    model->ctx_meta.reset(meta);

    const gguf_context* ctx_gguf = model->ctx_gguf.get();
    const int64_t arch_id = gguf_find_key(ctx_gguf, "general.architecture");
    if (arch_id < 0 || std::string_view(gguf_get_val_str(ctx_gguf, arch_id)) != "laya") {
        throw std::runtime_error(R"(not a laya GGUF (general.architecture != "laya"))");
    }

    laya_read_hparams(ctx_gguf, model->hparams);
    laya_read_vocab(ctx_gguf, *model);

    struct ggml_init_params p = {
        .mem_size =
            (static_cast<size_t>(gguf_get_n_tensors(ctx_gguf)) + 1) * ggml_tensor_overhead(),
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    model->ctx_data.reset(ggml_init(p));
    if (model->ctx_data.get() == nullptr) {
        throw std::runtime_error("failed to init ggml data context");
    }

    std::vector<ggml_tensor*> tensors_data;
    laya_bind_model_tensors(meta, *model, tensors_data);
    model->backend = laya_select_backend(device);
    laya_load_weights(fname, ctx_gguf, *model, tensors_data);

    return model.release();
}

void laya_model_free(laya_model* model) {
    if (model == nullptr) {
        return;
    }
    // release the weight buffer before the backend that owns its device
    model->buf.reset();
    if (model->backend != nullptr) {
        ggml_backend_free(model->backend);
    }
    delete model;
}

size_t laya_model_weights_bytes(const laya_model* model) {
    return model->buf.get() != nullptr ? ggml_backend_buffer_get_size(model->buf.get()) : 0;
}

bool laya_model_on_accelerator(const laya_model* model) {
    ggml_backend_dev_t dev =
        model->backend != nullptr ? ggml_backend_get_device(model->backend) : nullptr;
    return dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

size_t laya_context_compute_bytes(const laya_context* ctx) {
    size_t total = 0;
    for (ggml_backend_t backend : {ctx->backend_gpu, ctx->backend_cpu}) {
        if (backend != nullptr) {
            total += ggml_backend_sched_get_buffer_size(ctx->sched.get(), backend);
        }
    }
    return total;
}

const laya_hparams& laya_model_hparams(const laya_model* model) { return model->hparams; }

int64_t laya_model_n_params(const laya_model* model) {
    int64_t n = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): intrusive ggml tensor linked list traversal
    for (ggml_tensor* t = ggml_get_first_tensor(model->ctx_data.get()); t != nullptr;
         t = ggml_get_next_tensor(model->ctx_data.get(), t)) {
        n += ggml_nelements(t);
    }
    return n;
}

int32_t laya_vocab_bos(const laya_model* model) { return model->bos_id; }
int32_t laya_vocab_sep(const laya_model* model) { return model->sep_id; }
int32_t laya_vocab_mask(const laya_model* model) { return model->mask_id; }

std::vector<int32_t> laya_tokenize(const laya_model* model, const std::string& text) {
    std::vector<int32_t> out;
    if (text.empty()) {
        return out;
    }

    std::string norm;
    norm.reserve(text.size() + kLayaSpace.size());
    for (const char c : text) {
        if (c == ' ') {
            norm += kLayaSpace;
        } else {
            norm += c;
        }
    }
    if (!norm.starts_with(kLayaSpace)) {
        norm.insert(0, kLayaSpace);
    }

    size_t pos = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): variable-step Metaspace substring word scan
    while (pos < norm.size()) {
        size_t next = norm.find(kLayaSpace, pos + kLayaSpace.size());
        if (next == std::string::npos) {
            next = norm.size();
        }
        laya_bpe_encode(model, std::string_view{norm}.substr(pos, next - pos), out);
        pos = next;
    }

    return out;
}

laya_context* laya_init(const laya_model* model, int n_threads) {
    auto ctx = std::make_unique<laya_context>();
    ctx->model = model;

    ctx->backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (ctx->backend_cpu == nullptr) {
        throw std::runtime_error("failed to initialize CPU backend");
    }
    ggml_backend_dev_t weights_dev = ggml_backend_get_device(model->backend);
    if (weights_dev != nullptr &&
        ggml_backend_dev_type(weights_dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        ctx->backend_gpu = ggml_backend_dev_init(weights_dev, nullptr);
    }
    ctx->backend = ctx->backend_gpu != nullptr ? ctx->backend_gpu : ctx->backend_cpu;

    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (ctx->backend_gpu != nullptr) {
        backends.push_back(ctx->backend_gpu);
        bufts.push_back(ggml_backend_get_default_buffer_type(ctx->backend_gpu));
    }
    backends.push_back(ctx->backend_cpu);
    bufts.push_back(ggml_backend_get_default_buffer_type(ctx->backend_cpu));
    ctx->sched.reset(ggml_backend_sched_new(backends.data(), bufts.data(),
                                            static_cast<int>(backends.size()), 8192, false, true));
    if (ctx->sched.get() == nullptr) {
        throw std::runtime_error("failed to initialize backend scheduler");
    }

    ctx->n_threads = std::max(1, n_threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto set_n_threads =
        reg != nullptr ? reinterpret_cast<ggml_backend_set_n_threads_t>(
                             ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"))
                       : nullptr;
    if (set_n_threads != nullptr) {
        set_n_threads(ctx->backend_cpu, ctx->n_threads);
    }

    return ctx.release();
}

void laya_free(laya_context* ctx) {
    if (ctx == nullptr) {
        return;
    }
    ctx->sched.reset();
    if (ctx->backend_gpu != nullptr) {
        ggml_backend_free(ctx->backend_gpu);
    }
    if (ctx->backend_cpu != nullptr) {
        ggml_backend_free(ctx->backend_cpu);
    }
    delete ctx;
}

int laya_encode(laya_context* ctx, const laya_batch& batch, laya_result& result) {
    const laya_model* model = ctx->model;

    if (batch.n_tokens <= 0 || batch.n_seqs <= 0) {
        return 1;
    }

    // dedicated output buffers (not reused by the scheduler)
    ggml_context_ptr out_ctx;
    ggml_backend_buffer_ptr out_buf;
    ggml_tensor* out_logits = nullptr;
    ggml_tensor* out_act = nullptr;
    {
        struct ggml_init_params op = {
            .mem_size = 8 * ggml_tensor_overhead(),
            .mem_buffer = nullptr,
            .no_alloc = true,
        };
        out_ctx.reset(ggml_init(op));
        out_logits =
            ggml_new_tensor_2d(out_ctx.get(), GGML_TYPE_F32, LAYA_MAX_MARKERS, batch.n_seqs);
        out_act =
            ggml_new_tensor_2d(out_ctx.get(), GGML_TYPE_F32, model->hparams.n_act, batch.n_seqs);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
        out_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(out_ctx.get(), buft));
    }

    ggml_backend_sched_reset(ctx->sched.get());
    laya_graph g = laya_graph_build(model, batch, out_logits, out_act);

    if (!ggml_backend_sched_alloc_graph(ctx->sched.get(), g.gf)) {
        laya_log("laya_encode: failed to allocate compute graph");
        return 1;
    }

    for (const auto* t : {
             g.inp_tokens,
             g.inp_pos,
             g.inp_qtype,
             g.kq_mask,
             g.kq_mask_swa,
             g.marker_pos,
             g.marker_mask,
             g.seq_start,
         }) {
        if (t->buffer == nullptr) {
            laya_log(std::string("laya_encode: input tensor has no buffer: ") + t->name);
            return 1;
        }
    }

    auto set_input = [&](ggml_tensor* t, const void* data) {
        ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    };

    set_input(g.inp_tokens, batch.tokens);
    set_input(g.inp_pos, batch.positions);
    set_input(g.inp_qtype, batch.qtype);
    set_input(g.marker_pos, batch.marker_pos);
    set_input(g.marker_mask, batch.marker_mask);
    set_input(g.seq_start, batch.seq_start);

    const auto [mask, mask_swa] = laya_build_masks(batch, model->hparams.n_swa);
    set_input(g.kq_mask, mask.data());
    set_input(g.kq_mask_swa, mask_swa.data());

    const auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), g.gf);
    if (status != GGML_STATUS_SUCCESS) {
        laya_log("laya_encode: graph compute failed with status " +
                 std::to_string(static_cast<int>(status)));
        return 1;
    }

    const auto n_seqs_sz = static_cast<size_t>(batch.n_seqs);
    const auto n_act_sz = static_cast<size_t>(model->hparams.n_act);
    result.n_markers_max = LAYA_MAX_MARKERS;
    result.n_seqs = batch.n_seqs;
    result.n_act = model->hparams.n_act;

    result.logits.resize(static_cast<size_t>(LAYA_MAX_MARKERS) * n_seqs_sz);
    result.act_logits.resize(n_act_sz * n_seqs_sz);

    ggml_backend_tensor_get(out_logits, result.logits.data(), 0, ggml_nbytes(out_logits));
    ggml_backend_tensor_get(out_act, result.act_logits.data(), 0, ggml_nbytes(out_act));

    return 0;
}

extern "C" {

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): C ABI parameter order (fname, device)
int32_t laya_c_model_load_from_file(const char* fname, const char* device,
                                    struct laya_model** out_model, char* err_buf, size_t err_cap) {
    laya_c_clear_err(err_buf, err_cap);
    if (fname == nullptr || out_model == nullptr) {
        laya_c_write_err(err_buf, err_cap, "fname and out_model are required");
        return -1;
    }
    *out_model = nullptr;
    try {
        *out_model = laya_model_load_from_file(fname, device != nullptr ? device : "");
        return 0;
    } catch (const std::exception& err) {
        laya_c_write_err(err_buf, err_cap, err.what());
        return -1;
    } catch (...) {
        laya_c_write_err(err_buf, err_cap, "unknown failure loading laya model");
        return -1;
    }
}

void laya_c_model_free(struct laya_model* model) {
    try {
        laya_model_free(model);
    } catch (...) {
        laya_log("laya_c_model_free: unexpected exception during cleanup");
    }
}

int32_t laya_c_model_hparams(const struct laya_model* model, struct laya_c_hparams* out_hp) {
    if (model == nullptr || out_hp == nullptr) {
        return -1;
    }
    try {
        const laya_hparams& hp = laya_model_hparams(model);
        out_hp->max_len = hp.max_len;
        out_hp->head_max_len = hp.head_max_len;
        out_hp->max_markers = LAYA_MAX_MARKERS;
        out_hp->n_act = hp.n_act;
        out_hp->cls_token_id = laya_vocab_bos(model);
        out_hp->sep_token_id = laya_vocab_sep(model);
        out_hp->mask_token_id = laya_vocab_mask(model);
        out_hp->n_embd = hp.n_embd;
        out_hp->n_layer = hp.n_layer;
        out_hp->parameter_count = laya_model_n_params(model);
        for (const size_t i : std::views::iota(size_t{0}, size_t{3})) {
            out_hp->temperature[i] = i < hp.temperature.size() ? hp.temperature[i] : 0.0F;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

size_t laya_c_model_weights_bytes(const struct laya_model* model) {
    if (model == nullptr) {
        return 0;
    }
    try {
        return laya_model_weights_bytes(model);
    } catch (...) {
        return 0;
    }
}

bool laya_c_model_on_accelerator(const struct laya_model* model) {
    if (model == nullptr) {
        return false;
    }
    try {
        return laya_model_on_accelerator(model);
    } catch (...) {
        return false;
    }
}

int32_t laya_c_tokenize(const struct laya_model* model, const char* text, size_t text_len,
                        int32_t* out_tokens, size_t capacity, size_t* out_count, char* err_buf,
                        size_t err_cap) {
    laya_c_clear_err(err_buf, err_cap);
    if (model == nullptr || out_count == nullptr || (text == nullptr && text_len != 0) ||
        (out_tokens == nullptr && capacity != 0)) {
        laya_c_write_err(err_buf, err_cap, "invalid laya tokenize arguments");
        return -1;
    }
    try {
        const std::vector<int32_t> tokens =
            laya_tokenize(model, std::string(text != nullptr ? text : "", text_len));
        *out_count = tokens.size();
        if (tokens.size() > capacity) {
            laya_c_write_err(err_buf, err_cap, "laya token buffer is too small");
            return 1;
        }
        if (!tokens.empty()) {
            std::memcpy(out_tokens, tokens.data(), tokens.size() * sizeof(int32_t));
        }
        return 0;
    } catch (const std::exception& err) {
        laya_c_write_err(err_buf, err_cap, err.what());
        return -1;
    } catch (...) {
        laya_c_write_err(err_buf, err_cap, "unknown failure tokenizing laya input");
        return -1;
    }
}

int32_t laya_c_init(const struct laya_model* model, int32_t n_threads,
                    struct laya_context** out_ctx, char* err_buf, size_t err_cap) {
    laya_c_clear_err(err_buf, err_cap);
    if (model == nullptr || out_ctx == nullptr) {
        laya_c_write_err(err_buf, err_cap, "model and out_ctx are required");
        return -1;
    }
    *out_ctx = nullptr;
    try {
        *out_ctx = laya_init(model, std::max<int32_t>(1, n_threads));
        return 0;
    } catch (const std::exception& err) {
        laya_c_write_err(err_buf, err_cap, err.what());
        return -1;
    } catch (...) {
        laya_c_write_err(err_buf, err_cap, "unknown failure initializing laya context");
        return -1;
    }
}

void laya_c_free(struct laya_context* ctx) {
    try {
        laya_free(ctx);
    } catch (...) {
        laya_log("laya_c_free: unexpected exception during cleanup");
    }
}

size_t laya_c_context_compute_bytes(const struct laya_context* ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    try {
        return laya_context_compute_bytes(ctx);
    } catch (...) {
        return 0;
    }
}

int32_t laya_c_encode(struct laya_context* ctx, const struct laya_batch* batch, float* out_logits,
                      size_t logits_cap, float* out_act_logits, size_t act_logits_cap,
                      char* err_buf, size_t err_cap) {
    laya_c_clear_err(err_buf, err_cap);
    if (batch == nullptr || batch->n_tokens <= 0 || batch->n_seqs <= 0 ||
        batch->tokens == nullptr || batch->positions == nullptr || batch->seq_id == nullptr ||
        batch->qtype == nullptr || batch->marker_pos == nullptr || batch->marker_mask == nullptr ||
        batch->seq_start == nullptr || out_logits == nullptr || ctx == nullptr ||
        ctx->model == nullptr) {
        laya_c_write_err(err_buf, err_cap, "invalid laya encode arguments");
        return -1;
    }
    try {
        const auto n_seqs = static_cast<size_t>(batch->n_seqs);
        const auto n_act = static_cast<size_t>(std::max<int32_t>(0, ctx->model->hparams.n_act));
        if (n_act > 0 && out_act_logits == nullptr) {
            laya_c_write_err(err_buf, err_cap, "invalid laya encode arguments");
            return -1;
        }
        if (logits_cap / LAYA_MAX_MARKERS < n_seqs ||
            (n_act > 0 && act_logits_cap / n_act < n_seqs)) {
            laya_c_write_err(err_buf, err_cap, "laya output buffers are too small");
            return -1;
        }
        laya_result result;
        if (laya_encode(ctx, *batch, result) != 0 || result.n_markers_max != LAYA_MAX_MARKERS ||
            std::cmp_not_equal(result.n_act, n_act) ||
            result.logits.size() != n_seqs * LAYA_MAX_MARKERS ||
            result.act_logits.size() != n_seqs * n_act) {
            laya_c_write_err(err_buf, err_cap, "laya forward pass failed");
            return -1;
        }
        std::memcpy(out_logits, result.logits.data(), result.logits.size() * sizeof(float));
        if (!result.act_logits.empty()) {
            std::memcpy(out_act_logits, result.act_logits.data(),
                        result.act_logits.size() * sizeof(float));
        }
        return 0;
    } catch (const std::exception& err) {
        laya_c_write_err(err_buf, err_cap, err.what());
        return -1;
    } catch (...) {
        laya_c_write_err(err_buf, err_cap, "unknown failure during laya encode");
        return -1;
    }
}

} // extern "C"
