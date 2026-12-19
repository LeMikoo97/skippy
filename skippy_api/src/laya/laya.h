#pragma once

// Internal C++ interface for the standalone ggml Laya decision model.
// Public callers cross the pure-C ABI in "laya_c.h".

#include "laya_c.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace skippy::laya_detail {

struct Model;
struct Context;

struct laya_hparams {
    int32_t n_embd = 0;
    int32_t n_layer = 0;
    int32_t n_head = 0;
    int32_t n_embd_head = 0;
    int32_t n_ff = 0;
    int32_t n_vocab = 0;
    int32_t n_qtype = 0;
    int32_t marker_token_id = 0;
    int32_t max_len = 0;
    int32_t head_max_len = 0;
    int32_t n_act = 0;
    int32_t n_head_layers = 0;
    int32_t n_swa = 0;
    int32_t swa_pattern = 0;
    float norm_eps = 1e-5F;
    float rope_freq_base = 10000.0F;
    float rope_freq_base_swa = 10000.0F;
    std::vector<float> temperature;
};

struct laya_result {
    std::vector<float> logits;
    std::vector<float> act_logits;
    int32_t n_markers_max = 0;
    int32_t n_seqs = 0;
    int32_t n_act = 0;
};

// NOLINTBEGIN(skippy-no-raw-pointer): internal ggml wrapper handles
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): C ABI (fname, device) order
Model* laya_model_load_from_file(const char* fname, const char* device = "auto");
size_t laya_model_weights_bytes(const Model* model);
bool laya_model_on_accelerator(const Model* model);
void laya_model_free(Model* model);
const laya_hparams& laya_model_hparams(const Model* model);
int64_t laya_model_n_params(const Model* model);

std::vector<int32_t> laya_tokenize(const Model* model, const std::string& text);
int32_t laya_vocab_bos(const Model* model);
int32_t laya_vocab_sep(const Model* model);
int32_t laya_vocab_mask(const Model* model);

Context* laya_init(const Model* model, int n_threads);
void laya_free(Context* ctx);
size_t laya_context_compute_bytes(const Context* ctx);
int laya_encode(Context* ctx, const laya_batch& batch, laya_result& result);
std::optional<std::string_view> laya_validate_encode_payloads(const laya_hparams& hp,
                                                              const laya_batch& batch) noexcept;

struct LayaValidationContextDeleter {
    void operator()(laya_context* ctx) const noexcept;
};
using LayaValidationContextPtr = std::unique_ptr<laya_context, LayaValidationContextDeleter>;

// Lightweight context holding only validated hyperparameters for exercising C-ABI
// argument and payload validation in tests without loading a GGUF.
LayaValidationContextPtr laya_make_validation_context(const laya_hparams& hparams);
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::laya_detail
