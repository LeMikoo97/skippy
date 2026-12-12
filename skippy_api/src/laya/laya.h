#pragma once

// Internal C++ interface for the standalone ggml Laya decision model.
// Public callers cross the pure-C ABI in "laya_c.h".

#include "laya_c.h"

#include <cstdint>
#include <string>
#include <vector>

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
laya_model* laya_model_load_from_file(const char* fname, const char* device = "auto");
size_t laya_model_weights_bytes(const laya_model* model);
bool laya_model_on_accelerator(const laya_model* model);
void laya_model_free(laya_model* model);
const laya_hparams& laya_model_hparams(const laya_model* model);
int64_t laya_model_n_params(const laya_model* model);

std::vector<int32_t> laya_tokenize(const laya_model* model, const std::string& text);
int32_t laya_vocab_bos(const laya_model* model);
int32_t laya_vocab_sep(const laya_model* model);
int32_t laya_vocab_mask(const laya_model* model);

laya_context* laya_init(const laya_model* model, int n_threads);
void laya_free(laya_context* ctx);
size_t laya_context_compute_bytes(const laya_context* ctx);
int laya_encode(laya_context* ctx, const laya_batch& batch, laya_result& result);
// NOLINTEND(skippy-no-raw-pointer)
