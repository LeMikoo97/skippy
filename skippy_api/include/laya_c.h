#pragma once

// Pure C ABI surface for the standalone ggml Laya decision model.
// Structs are standard-layout and trivially copyable across C/C++/Rust FFI.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Number of marker (option) slots per sequence; must be >= max options per
// question. Collates marker_pos / marker_mask to this width.
enum { LAYA_MAX_MARKERS = 16 };

#ifdef __cplusplus
extern "C" {
#endif

struct laya_model;
struct laya_context;

// One batched forward pass: n_tokens packed tokens across n_seqs sequences.
// Sequences are packed without padding; separation is handled by an internal
// block-diagonal attention mask built from seq_id/positions.
// NOLINTBEGIN(skippy-no-raw-pointer): pure C ABI pointers and struct fields
struct laya_batch {
    int32_t n_tokens;           // total tokens across all sequences
    int32_t n_seqs;             // number of sequences (questions)
    const int32_t* tokens;      // [n_tokens] token ids
    const int32_t* positions;   // [n_tokens] per-token position
    const int32_t* seq_id;      // [n_tokens] sequence id per token
    const int32_t* qtype;       // [n_tokens] qtype id per token
    const int32_t* marker_pos;  // [LAYA_MAX_MARKERS, n_seqs] absolute token indices
    const int32_t* marker_mask; // [LAYA_MAX_MARKERS, n_seqs] 1 = valid marker
    const int32_t* seq_start;   // [n_seqs] first global token index of each seq
};

struct laya_c_hparams {
    int32_t max_len;
    int32_t head_max_len;
    int32_t max_markers;
    int32_t n_act;
    int32_t cls_token_id;
    int32_t sep_token_id;
    int32_t mask_token_id;
    int32_t n_embd;
    int32_t n_layer;
    int64_t parameter_count;
    float temperature[3];
};

// Exceptions never cross these C ABI boundaries; non-zero return indicates failure.
int32_t laya_c_model_load_from_file(const char* fname, const char* device,
                                    struct laya_model** out_model, char* err_buf, size_t err_cap);
void laya_c_model_free(struct laya_model* model);
int32_t laya_c_model_hparams(const struct laya_model* model, struct laya_c_hparams* out_hp);
size_t laya_c_model_weights_bytes(const struct laya_model* model);
bool laya_c_model_on_accelerator(const struct laya_model* model);
int32_t laya_c_tokenize(const struct laya_model* model, const char* text, size_t text_len,
                        int32_t* out_tokens, size_t capacity, size_t* out_count, char* err_buf,
                        size_t err_cap);
int32_t laya_c_init(const struct laya_model* model, int32_t n_threads,
                    struct laya_context** out_ctx, char* err_buf, size_t err_cap);
void laya_c_free(struct laya_context* ctx);
size_t laya_c_context_compute_bytes(const struct laya_context* ctx);
int32_t laya_c_encode(struct laya_context* ctx, const struct laya_batch* batch, float* out_logits,
                      size_t logits_cap, float* out_act_logits, size_t act_logits_cap,
                      char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
// NOLINTEND(skippy-no-raw-pointer)
