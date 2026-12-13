// The function-pointer seam between skippy_llama and a llama.cpp loaded after
// the process starts (skippy-sys feature `dynamic-loader`).
//
// skippy_llama is compiled against the prepared llama.cpp headers but links
// none of llama.cpp. Every entry point it calls is defined here instead, as an
// extern "C" stub that forwards through an atomic function pointer.
// skippy_sys_bind_dynamic_symbols fills the pointers from the libraries
// skippy-ffi loaded; a call before that prints the symbol's name and aborts,
// so an unbound entry point never jumps through null. There is no mutex: the
// table is written once under release and read under acquire.
//
// The headers are included, so a stub whose signature drifts from the
// declaration skippy_llama was compiled against fails to build. The table is
// exactly the undefined C surface of libskippy_llama.a:
//   nm -u libskippy_llama.a | awk '{print $NF}' | grep -E '^_?(ggml_|llama_|skippy_|whisper_)'
//
// The whisper.cpp entry points skippy_llama's speech recognition calls sit in
// a second table, SKIPPY_SYS_WHISPER_ENTRY_POINTS, and are optional: a runtime
// bundle built without speech recognition exports none of them, which leaves
// speech recognition unsupported (skippy_sys_dynamic_whisper_available) rather
// than failing the bind. build.rs defines SKIPPY_HAS_WHISPER, as CMake does for
// skippy_llama, when it found a whisper.cpp checkout: the table then exists
// exactly when the archive references whisper entry points.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-receipt.h"
#include "llama-stage-plan.h"
#include "llama-stage.h"
#include "llama-state.h"
#include "llama.h"
#include "stage-chat.h"

#ifdef SKIPPY_HAS_WHISPER
#include "whisper.h"
#endif

#include <array>
#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {

// name, return type, parameter list, argument list: one row per entry point
// skippy_llama references, by declaring header then name.
#define SKIPPY_SYS_ENTRY_POINTS(X)                                                                 \
    /* ggml.h */                                                                                   \
    X(ggml_add, struct ggml_tensor*,                                                               \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b), (ctx, a, b))    \
    X(ggml_argsort, struct ggml_tensor*,                                                           \
      (struct ggml_context * ctx, struct ggml_tensor * a, enum ggml_sort_order order),             \
      (ctx, a, order))                                                                             \
    X(ggml_blck_size, int64_t, (enum ggml_type type), (type))                                      \
    X(ggml_build_forward_expand, void, (struct ggml_cgraph * cgraph, struct ggml_tensor * tensor), \
      (cgraph, tensor))                                                                            \
    X(ggml_cast, struct ggml_tensor*,                                                              \
      (struct ggml_context * ctx, struct ggml_tensor * a, enum ggml_type type), (ctx, a, type))    \
    X(ggml_clamp, struct ggml_tensor*,                                                             \
      (struct ggml_context * ctx, struct ggml_tensor * a, float min, float max),                   \
      (ctx, a, min, max))                                                                          \
    X(ggml_concat, struct ggml_tensor*,                                                            \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b, int dim),        \
      (ctx, a, b, dim))                                                                            \
    X(ggml_cont, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),         \
      (ctx, a))                                                                                    \
    X(ggml_cont_2d, struct ggml_tensor*,                                                           \
      (struct ggml_context * ctx, struct ggml_tensor * a, int64_t ne0, int64_t ne1),               \
      (ctx, a, ne0, ne1))                                                                          \
    X(ggml_cpy, struct ggml_tensor*,                                                               \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b), (ctx, a, b))    \
    X(ggml_div, struct ggml_tensor*,                                                               \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b), (ctx, a, b))    \
    X(ggml_dup_tensor, struct ggml_tensor*,                                                        \
      (struct ggml_context * ctx, const struct ggml_tensor* src), (ctx, src))                      \
    X(ggml_free, void, (struct ggml_context * ctx), (ctx))                                         \
    X(ggml_geglu_erf, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),    \
      (ctx, a))                                                                                    \
    X(ggml_gelu_erf, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),     \
      (ctx, a))                                                                                    \
    X(ggml_get_first_tensor, struct ggml_tensor*, (const struct ggml_context* ctx), (ctx))         \
    X(ggml_get_next_tensor, struct ggml_tensor*,                                                   \
      (const struct ggml_context* ctx, struct ggml_tensor* tensor), (ctx, tensor))                 \
    X(ggml_get_rows, struct ggml_tensor*,                                                          \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b), (ctx, a, b))    \
    X(ggml_get_tensor, struct ggml_tensor*, (struct ggml_context * ctx, const char* name),         \
      (ctx, name))                                                                                 \
    X(ggml_get_type_traits, const struct ggml_type_traits*, (enum ggml_type type), (type))         \
    X(ggml_init, struct ggml_context*, (struct ggml_init_params params), (params))                 \
    X(ggml_log, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),          \
      (ctx, a))                                                                                    \
    X(ggml_log_get, void, (ggml_log_callback * log_callback, void** user_data),                    \
      (log_callback, user_data))                                                                   \
    X(ggml_mul, struct ggml_tensor*,                                                               \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b), (ctx, a, b))    \
    X(ggml_mul_mat, struct ggml_tensor*,                                                           \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b), (ctx, a, b))    \
    X(ggml_nbytes, size_t, (const struct ggml_tensor* tensor), (tensor))                           \
    X(ggml_neg, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),          \
      (ctx, a))                                                                                    \
    X(ggml_nelements, int64_t, (const struct ggml_tensor* tensor), (tensor))                       \
    X(ggml_new_graph_custom, struct ggml_cgraph*,                                                  \
      (struct ggml_context * ctx, size_t size, bool grads), (ctx, size, grads))                    \
    X(ggml_new_tensor, struct ggml_tensor*,                                                        \
      (struct ggml_context * ctx, enum ggml_type type, int n_dims, const int64_t* ne),             \
      (ctx, type, n_dims, ne))                                                                     \
    X(ggml_new_tensor_1d, struct ggml_tensor*,                                                     \
      (struct ggml_context * ctx, enum ggml_type type, int64_t ne0), (ctx, type, ne0))             \
    X(ggml_new_tensor_2d, struct ggml_tensor*,                                                     \
      (struct ggml_context * ctx, enum ggml_type type, int64_t ne0, int64_t ne1),                  \
      (ctx, type, ne0, ne1))                                                                       \
    X(ggml_norm, struct ggml_tensor*,                                                              \
      (struct ggml_context * ctx, struct ggml_tensor * a, float eps), (ctx, a, eps))               \
    X(ggml_permute, struct ggml_tensor*,                                                           \
      (struct ggml_context * ctx, struct ggml_tensor * a, int axis0, int axis1, int axis2,         \
       int axis3),                                                                                 \
      (ctx, a, axis0, axis1, axis2, axis3))                                                        \
    X(ggml_prec_set_acc, bool, (struct ggml_tensor * a, enum ggml_prec prec), (a, prec))           \
    X(ggml_quantize_chunk, size_t,                                                                 \
      (enum ggml_type type, const float* src, void* dst, int64_t start, int64_t nrows,             \
       int64_t n_per_row, const float* imatrix),                                                   \
      (type, src, dst, start, nrows, n_per_row, imatrix))                                          \
    X(ggml_quantize_requires_imatrix, bool, (enum ggml_type type), (type))                         \
    X(ggml_relu, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),         \
      (ctx, a))                                                                                    \
    X(ggml_reshape_2d, struct ggml_tensor*,                                                        \
      (struct ggml_context * ctx, struct ggml_tensor * a, int64_t ne0, int64_t ne1),               \
      (ctx, a, ne0, ne1))                                                                          \
    X(ggml_reshape_3d, struct ggml_tensor*,                                                        \
      (struct ggml_context * ctx, struct ggml_tensor * a, int64_t ne0, int64_t ne1, int64_t ne2),  \
      (ctx, a, ne0, ne1, ne2))                                                                     \
    X(ggml_reshape_4d, struct ggml_tensor*,                                                        \
      (struct ggml_context * ctx, struct ggml_tensor * a, int64_t ne0, int64_t ne1, int64_t ne2,   \
       int64_t ne3),                                                                               \
      (ctx, a, ne0, ne1, ne2, ne3))                                                                \
    X(ggml_rope_ext, struct ggml_tensor*,                                                          \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b,                  \
       struct ggml_tensor * c, int n_dims, int mode, int n_ctx_orig, float freq_base,              \
       float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow),   \
      (ctx, a, b, c, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor,     \
       beta_fast, beta_slow))                                                                      \
    X(ggml_row_size, size_t, (enum ggml_type type, int64_t ne), (type, ne))                        \
    X(ggml_scale, struct ggml_tensor*,                                                             \
      (struct ggml_context * ctx, struct ggml_tensor * a, float s), (ctx, a, s))                   \
    X(ggml_scale_bias, struct ggml_tensor*,                                                        \
      (struct ggml_context * ctx, struct ggml_tensor * a, float s, float b), (ctx, a, s, b))       \
    X(ggml_set_input, void, (struct ggml_tensor * tensor), (tensor))                               \
    X(ggml_set_name, struct ggml_tensor*, (struct ggml_tensor * tensor, const char* name),         \
      (tensor, name))                                                                              \
    X(ggml_soft_max, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),     \
      (ctx, a))                                                                                    \
    X(ggml_soft_max_ext, struct ggml_tensor*,                                                      \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * mask, float scale,  \
       float max_bias),                                                                            \
      (ctx, a, mask, scale, max_bias))                                                             \
    X(ggml_sub, struct ggml_tensor*,                                                               \
      (struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b), (ctx, a, b))    \
    X(ggml_sum_rows, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),     \
      (ctx, a))                                                                                    \
    X(ggml_tensor_overhead, size_t, (void), ())                                                    \
    X(ggml_time_us, int64_t, (void), ())                                                           \
    X(ggml_transpose, struct ggml_tensor*, (struct ggml_context * ctx, struct ggml_tensor * a),    \
      (ctx, a))                                                                                    \
    X(ggml_type_name, const char*, (enum ggml_type type), (type))                                  \
    X(ggml_type_size, size_t, (enum ggml_type type), (type))                                       \
    X(ggml_view_1d, struct ggml_tensor*,                                                           \
      (struct ggml_context * ctx, struct ggml_tensor * a, int64_t ne0, size_t offset),             \
      (ctx, a, ne0, offset))                                                                       \
    X(ggml_view_2d, struct ggml_tensor*,                                                           \
      (struct ggml_context * ctx, struct ggml_tensor * a, int64_t ne0, int64_t ne1, size_t nb1,    \
       size_t offset),                                                                             \
      (ctx, a, ne0, ne1, nb1, offset))                                                             \
    /* ggml-alloc.h */                                                                             \
    X(ggml_backend_alloc_ctx_tensors_from_buft, struct ggml_backend_buffer*,                       \
      (struct ggml_context * ctx, ggml_backend_buffer_type_t buft), (ctx, buft))                   \
    /* ggml-backend.h */                                                                           \
    X(ggml_backend_buffer_free, void, (ggml_backend_buffer_t buffer), (buffer))                    \
    X(ggml_backend_buffer_get_base, void*, (ggml_backend_buffer_t buffer), (buffer))               \
    X(ggml_backend_buffer_get_size, size_t, (ggml_backend_buffer_t buffer), (buffer))              \
    X(ggml_backend_buffer_get_type, ggml_backend_buffer_type_t, (ggml_backend_buffer_t buffer),    \
      (buffer))                                                                                    \
    X(ggml_backend_buffer_is_host, bool, (ggml_backend_buffer_t buffer), (buffer))                 \
    X(ggml_backend_buffer_set_usage, void,                                                         \
      (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage), (buffer, usage))       \
    X(ggml_backend_buft_alloc_buffer, ggml_backend_buffer_t,                                       \
      (ggml_backend_buffer_type_t buft, size_t size), (buft, size))                                \
    X(ggml_backend_buft_get_device, ggml_backend_dev_t, (ggml_backend_buffer_type_t buft), (buft)) \
    X(ggml_backend_buft_is_host, bool, (ggml_backend_buffer_type_t buft), (buft))                  \
    X(ggml_backend_dev_backend_reg, ggml_backend_reg_t, (ggml_backend_dev_t device), (device))     \
    X(ggml_backend_dev_by_name, ggml_backend_dev_t, (const char* name), (name))                    \
    X(ggml_backend_dev_by_type, ggml_backend_dev_t, (enum ggml_backend_dev_type type), (type))     \
    X(ggml_backend_dev_count, size_t, (void), ())                                                  \
    X(ggml_backend_dev_get, ggml_backend_dev_t, (size_t index), (index))                           \
    X(ggml_backend_dev_get_props, void,                                                            \
      (ggml_backend_dev_t device, struct ggml_backend_dev_props * props), (device, props))         \
    X(ggml_backend_dev_init, ggml_backend_t, (ggml_backend_dev_t device, const char* params),      \
      (device, params))                                                                            \
    X(ggml_backend_dev_name, const char*, (ggml_backend_dev_t device), (device))                   \
    X(ggml_backend_dev_type, enum ggml_backend_dev_type, (ggml_backend_dev_t device), (device))    \
    X(ggml_backend_free, void, (ggml_backend_t backend), (backend))                                \
    X(ggml_backend_get_default_buffer_type, ggml_backend_buffer_type_t, (ggml_backend_t backend),  \
      (backend))                                                                                   \
    X(ggml_backend_get_device, ggml_backend_dev_t, (ggml_backend_t backend), (backend))            \
    X(ggml_backend_init_by_type, ggml_backend_t,                                                   \
      (enum ggml_backend_dev_type type, const char* params), (type, params))                       \
    X(ggml_backend_load_all, void, (void), ())                                                     \
    X(ggml_backend_reg_count, size_t, (void), ())                                                  \
    X(ggml_backend_reg_get, ggml_backend_reg_t, (size_t index), (index))                           \
    X(ggml_backend_reg_get_proc_address, void*, (ggml_backend_reg_t reg, const char* name),        \
      (reg, name))                                                                                 \
    X(ggml_backend_reg_name, const char*, (ggml_backend_reg_t reg), (reg))                         \
    X(ggml_backend_sched_alloc_graph, bool,                                                        \
      (ggml_backend_sched_t sched, struct ggml_cgraph * graph), (sched, graph))                    \
    X(ggml_backend_sched_free, void, (ggml_backend_sched_t sched), (sched))                        \
    X(ggml_backend_sched_get_buffer_size, size_t,                                                  \
      (ggml_backend_sched_t sched, ggml_backend_t backend), (sched, backend))                      \
    X(ggml_backend_sched_graph_compute, enum ggml_status,                                          \
      (ggml_backend_sched_t sched, struct ggml_cgraph * graph), (sched, graph))                    \
    X(ggml_backend_sched_new, ggml_backend_sched_t,                                                \
      (ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends,              \
       size_t graph_size, bool parallel, bool op_offload),                                         \
      (backends, bufts, n_backends, graph_size, parallel, op_offload))                             \
    X(ggml_backend_sched_reset, void, (ggml_backend_sched_t sched), (sched))                       \
    X(ggml_backend_tensor_get, void,                                                               \
      (const struct ggml_tensor* tensor, void* data, size_t offset, size_t size),                  \
      (tensor, data, offset, size))                                                                \
    X(ggml_backend_tensor_get_2d, void,                                                            \
      (const struct ggml_tensor* tensor, void* data, size_t offset, size_t size, size_t n_copies,  \
       size_t stride_tensor, size_t stride_data),                                                  \
      (tensor, data, offset, size, n_copies, stride_tensor, stride_data))                          \
    X(ggml_backend_tensor_set, void,                                                               \
      (struct ggml_tensor * tensor, const void* data, size_t offset, size_t size),                 \
      (tensor, data, offset, size))                                                                \
    /* gguf.h */                                                                                   \
    X(gguf_add_tensor, void, (struct gguf_context * ctx, const struct ggml_tensor* tensor),        \
      (ctx, tensor))                                                                               \
    X(gguf_find_key, int64_t, (const struct gguf_context* ctx, const char* key), (ctx, key))       \
    X(gguf_free, void, (struct gguf_context * ctx), (ctx))                                         \
    X(gguf_get_alignment, size_t, (const struct gguf_context* ctx), (ctx))                         \
    X(gguf_get_arr_data, const void*, (const struct gguf_context* ctx, int64_t key_id),            \
      (ctx, key_id))                                                                               \
    X(gguf_get_arr_n, size_t, (const struct gguf_context* ctx, int64_t key_id), (ctx, key_id))     \
    X(gguf_get_arr_str, const char*, (const struct gguf_context* ctx, int64_t key_id, size_t i),   \
      (ctx, key_id, i))                                                                            \
    X(gguf_get_arr_type, enum gguf_type, (const struct gguf_context* ctx, int64_t key_id),         \
      (ctx, key_id))                                                                               \
    X(gguf_get_data_offset, size_t, (const struct gguf_context* ctx), (ctx))                       \
    X(gguf_get_kv_type, enum gguf_type, (const struct gguf_context* ctx, int64_t key_id),          \
      (ctx, key_id))                                                                               \
    X(gguf_get_n_tensors, int64_t, (const struct gguf_context* ctx), (ctx))                        \
    X(gguf_get_tensor_name, const char*, (const struct gguf_context* ctx, int64_t tensor_id),      \
      (ctx, tensor_id))                                                                            \
    X(gguf_get_tensor_ne, const int64_t*, (const struct gguf_context* ctx, int64_t tensor_id),     \
      (ctx, tensor_id))                                                                            \
    X(gguf_get_tensor_offset, size_t, (const struct gguf_context* ctx, int64_t tensor_id),         \
      (ctx, tensor_id))                                                                            \
    X(gguf_get_tensor_size, size_t, (const struct gguf_context* ctx, int64_t tensor_id),           \
      (ctx, tensor_id))                                                                            \
    X(gguf_get_tensor_type, enum ggml_type, (const struct gguf_context* ctx, int64_t tensor_id),   \
      (ctx, tensor_id))                                                                            \
    X(gguf_get_val_f32, float, (const struct gguf_context* ctx, int64_t key_id), (ctx, key_id))    \
    X(gguf_get_val_str, const char*, (const struct gguf_context* ctx, int64_t key_id),             \
      (ctx, key_id))                                                                               \
    X(gguf_get_val_u16, uint16_t, (const struct gguf_context* ctx, int64_t key_id), (ctx, key_id)) \
    X(gguf_get_val_u32, uint32_t, (const struct gguf_context* ctx, int64_t key_id), (ctx, key_id)) \
    X(gguf_init_empty, struct gguf_context*, (void), ())                                           \
    X(gguf_init_from_file, struct gguf_context*,                                                   \
      (const char* fname, struct gguf_init_params params), (fname, params))                        \
    X(gguf_remove_key, int64_t, (struct gguf_context * ctx, const char* key), (ctx, key))          \
    X(gguf_set_arr_data, void,                                                                     \
      (struct gguf_context * ctx, const char* key, enum gguf_type type, const void* data,          \
       size_t n),                                                                                  \
      (ctx, key, type, data, n))                                                                   \
    X(gguf_set_kv, void, (struct gguf_context * ctx, const struct gguf_context* src), (ctx, src))  \
    X(gguf_set_val_bool, void, (struct gguf_context * ctx, const char* key, bool val),             \
      (ctx, key, val))                                                                             \
    X(gguf_set_val_u32, void, (struct gguf_context * ctx, const char* key, uint32_t val),          \
      (ctx, key, val))                                                                             \
    X(gguf_write_to_file, bool,                                                                    \
      (const struct gguf_context* ctx, const char* fname, bool only_meta),                         \
      (ctx, fname, only_meta))                                                                     \
    /* llama.h */                                                                                  \
    X(llama_backend_init, void, (void), ())                                                        \
    X(llama_batch_ext_add_embd, int32_t,                                                           \
      (struct llama_batch_ext * batch, llama_seq_id seq_id, struct llama_embd embd),               \
      (batch, seq_id, embd))                                                                       \
    X(llama_batch_ext_add_token, int32_t,                                                          \
      (struct llama_batch_ext * batch, llama_seq_id seq_id, llama_token id), (batch, seq_id, id))  \
    X(llama_batch_ext_clear, void, (struct llama_batch_ext * batch), (batch))                      \
    X(llama_batch_ext_free, void, (struct llama_batch_ext * batch), (batch))                       \
    X(llama_batch_ext_init, struct llama_batch_ext*, (struct llama_context * ctx), (ctx))          \
    X(llama_batch_ext_set_decision_order, bool,                                                    \
      (struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order),              \
      (batch, idx, order))                                                                         \
    X(llama_batch_ext_set_embd_state, bool,                                                        \
      (struct llama_batch_ext * batch, int32_t idx, struct llama_embd embd), (batch, idx, embd))   \
    X(llama_batch_ext_set_output_embd, bool,                                                       \
      (struct llama_batch_ext * batch, int32_t idx, bool value), (batch, idx, value))              \
    X(llama_batch_ext_set_output_logits, bool,                                                     \
      (struct llama_batch_ext * batch, int32_t idx, bool value), (batch, idx, value))              \
    X(llama_batch_ext_set_pos, bool,                                                               \
      (struct llama_batch_ext * batch, int32_t idx, const llama_pos* pos), (batch, idx, pos))      \
    X(llama_batch_free, void, (struct llama_batch batch), (batch))                                 \
    X(llama_batch_get_one, struct llama_batch, (llama_token * tokens, int32_t n_tokens),           \
      (tokens, n_tokens))                                                                          \
    X(llama_batch_init, struct llama_batch, (int32_t n_tokens, int32_t embd, int32_t n_seq_max),   \
      (n_tokens, embd, n_seq_max))                                                                 \
    X(llama_clear_runtime_event_callback, void, (void), ())                                        \
    X(llama_context_default_params, struct llama_context_params, (void), ())                       \
    X(llama_decode, int32_t, (struct llama_context * ctx, struct llama_batch batch), (ctx, batch)) \
    X(llama_emit_runtime_event_v1, void, (const struct llama_runtime_event_v1* event), (event))    \
    X(llama_encode, int32_t, (struct llama_context * ctx, struct llama_batch batch), (ctx, batch)) \
    X(llama_free, void, (struct llama_context * ctx), (ctx))                                       \
    X(llama_get_causal_attn, bool, (const struct llama_context* ctx), (ctx))                       \
    X(llama_get_ctx_other, struct llama_context*, (struct llama_context * ctx), (ctx))             \
    X(llama_get_embeddings_ith, float*, (struct llama_context * ctx, int32_t i), (ctx, i))         \
    X(llama_get_embeddings_nextn_ith, float*, (struct llama_context * ctx, int32_t i), (ctx, i))   \
    X(llama_get_embeddings_nextn_rows, bool,                                                       \
      (struct llama_context * ctx, int64_t row0, int64_t n_rows, float* out),                      \
      (ctx, row0, n_rows, out))                                                                    \
    X(llama_get_embeddings_seq, float*, (struct llama_context * ctx, llama_seq_id seq_id),         \
      (ctx, seq_id))                                                                               \
    X(llama_get_logits_ith, float*, (struct llama_context * ctx, int32_t i), (ctx, i))             \
    X(llama_get_memory, llama_memory_t, (const struct llama_context* ctx), (ctx))                  \
    X(llama_get_model, const struct llama_model*, (const struct llama_context* ctx), (ctx))        \
    X(llama_get_sampled_candidates_ith, llama_token*, (struct llama_context * ctx, int32_t i),     \
      (ctx, i))                                                                                    \
    X(llama_get_sampled_logits_count_ith, uint32_t, (struct llama_context * ctx, int32_t i),       \
      (ctx, i))                                                                                    \
    X(llama_get_sampled_logits_ith, float*, (struct llama_context * ctx, int32_t i), (ctx, i))     \
    X(llama_get_sampled_probs_count_ith, uint32_t, (struct llama_context * ctx, int32_t i),        \
      (ctx, i))                                                                                    \
    X(llama_get_sampled_probs_ith, float*, (struct llama_context * ctx, int32_t i), (ctx, i))      \
    X(llama_get_sampled_token_ith, llama_token, (struct llama_context * ctx, int32_t i), (ctx, i)) \
    X(llama_init_from_model, struct llama_context*,                                                \
      (struct llama_model * model, struct llama_context_params params), (model, params))           \
    X(llama_log_get, void, (ggml_log_callback * log_callback, void** user_data),                   \
      (log_callback, user_data))                                                                   \
    X(llama_log_set, void, (ggml_log_callback log_callback, void* user_data),                      \
      (log_callback, user_data))                                                                   \
    X(llama_memory_clear, void, (llama_memory_t mem, bool data), (mem, data))                      \
    X(llama_memory_seq_rm, bool,                                                                   \
      (llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1),                       \
      (mem, seq_id, p0, p1))                                                                       \
    X(llama_model_chat_template, const char*, (const struct llama_model* model, const char* name), \
      (model, name))                                                                               \
    X(llama_model_decoder_start_token, llama_token, (const struct llama_model* model), (model))    \
    X(llama_model_default_params, struct llama_model_params, (void), ())                           \
    X(llama_model_free, void, (struct llama_model * model), (model))                               \
    X(llama_model_get_vocab, const struct llama_vocab*, (const struct llama_model* model),         \
      (model))                                                                                     \
    X(llama_model_has_causal_attn, bool, (const struct llama_model* model), (model))               \
    X(llama_model_has_classifier_head, bool, (const struct llama_model* model), (model))           \
    X(llama_model_has_decoder, bool, (const struct llama_model* model), (model))                   \
    X(llama_model_has_encoder, bool, (const struct llama_model* model), (model))                   \
    X(llama_model_is_diffusion, bool, (const struct llama_model* model), (model))                  \
    X(llama_model_is_hybrid, bool, (const struct llama_model* model), (model))                     \
    X(llama_model_is_recurrent, bool, (const struct llama_model* model), (model))                  \
    X(llama_model_load_from_file, struct llama_model*,                                             \
      (const char* path_model, struct llama_model_params params), (path_model, params))            \
    X(llama_model_meta_count, int32_t, (const struct llama_model* model), (model))                 \
    X(llama_model_meta_key_by_index, int32_t,                                                      \
      (const struct llama_model* model, int32_t i, char* buf, size_t buf_size),                    \
      (model, i, buf, buf_size))                                                                   \
    X(llama_model_meta_val_str, int32_t,                                                           \
      (const struct llama_model* model, const char* key, char* buf, size_t buf_size),              \
      (model, key, buf, buf_size))                                                                 \
    X(llama_model_meta_val_str_by_index, int32_t,                                                  \
      (const struct llama_model* model, int32_t i, char* buf, size_t buf_size),                    \
      (model, i, buf, buf_size))                                                                   \
    X(llama_model_n_cls_out, uint32_t, (const struct llama_model* model), (model))                 \
    X(llama_model_n_embd, int32_t, (const struct llama_model* model), (model))                     \
    X(llama_model_n_embd_out, int32_t, (const struct llama_model* model), (model))                 \
    X(llama_model_n_layer, int32_t, (const struct llama_model* model), (model))                    \
    X(llama_model_n_layer_nextn, int32_t, (const struct llama_model* model), (model))              \
    X(llama_model_n_params, uint64_t, (const struct llama_model* model), (model))                  \
    X(llama_model_rope_type, enum llama_rope_type, (const struct llama_model* model), (model))     \
    X(llama_model_size, uint64_t, (const struct llama_model* model), (model))                      \
    X(llama_n_batch, uint32_t, (const struct llama_context* ctx), (ctx))                           \
    X(llama_n_ctx, uint32_t, (const struct llama_context* ctx), (ctx))                             \
    X(llama_n_seq_max, uint32_t, (const struct llama_context* ctx), (ctx))                         \
    X(llama_n_ubatch, uint32_t, (const struct llama_context* ctx), (ctx))                          \
    X(llama_pooling_type, enum llama_pooling_type, (const struct llama_context* ctx), (ctx))       \
    X(llama_process, int32_t,                                                                      \
      (struct llama_context * ctx, enum llama_process_type type, struct llama_batch_ext * batch),  \
      (ctx, type, batch))                                                                          \
    X(llama_sampler_accept, void, (struct llama_sampler * smpl, llama_token token), (smpl, token)) \
    X(llama_sampler_apply, void, (struct llama_sampler * smpl, llama_token_data_array * cur_p),    \
      (smpl, cur_p))                                                                               \
    X(llama_sampler_chain_add, void, (struct llama_sampler * chain, struct llama_sampler * smpl),  \
      (chain, smpl))                                                                               \
    X(llama_sampler_chain_default_params, struct llama_sampler_chain_params, (void), ())           \
    X(llama_sampler_chain_get, struct llama_sampler*, (struct llama_sampler * chain, int32_t i),   \
      (chain, i))                                                                                  \
    X(llama_sampler_chain_init, struct llama_sampler*, (struct llama_sampler_chain_params params), \
      (params))                                                                                    \
    X(llama_sampler_chain_n, int32_t, (const struct llama_sampler* chain), (chain))                \
    X(llama_sampler_clone, struct llama_sampler*, (const struct llama_sampler* smpl), (smpl))      \
    X(llama_sampler_free, void, (struct llama_sampler * smpl), (smpl))                             \
    X(llama_sampler_init, struct llama_sampler*,                                                   \
      (struct llama_sampler_i * iface, llama_sampler_context_t ctx), (iface, ctx))                 \
    X(llama_sampler_init_dist, struct llama_sampler*, (uint32_t seed), (seed))                     \
    X(llama_sampler_init_dry, struct llama_sampler*,                                               \
      (const struct llama_vocab* vocab, float dry_multiplier, float dry_base,                      \
       int32_t dry_allowed_length, int32_t dry_penalty_last_n, const char** seq_breakers,          \
       size_t num_breakers),                                                                       \
      (vocab, dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers,      \
       num_breakers))                                                                              \
    X(llama_sampler_init_grammar, struct llama_sampler*,                                           \
      (const struct llama_vocab* vocab, const char* grammar_str, const char* grammar_root),        \
      (vocab, grammar_str, grammar_root))                                                          \
    X(llama_sampler_init_grammar_lazy_patterns, struct llama_sampler*,                             \
      (const struct llama_vocab* vocab, const char* grammar_str, const char* grammar_root,         \
       const char** trigger_patterns, size_t num_trigger_patterns,                                 \
       const llama_token* trigger_tokens, size_t num_trigger_tokens),                              \
      (vocab, grammar_str, grammar_root, trigger_patterns, num_trigger_patterns, trigger_tokens,   \
       num_trigger_tokens))                                                                        \
    X(llama_sampler_init_greedy, struct llama_sampler*, (void), ())                                \
    X(llama_sampler_init_logit_bias, struct llama_sampler*,                                        \
      (int32_t n_vocab, int32_t n_logit_bias, const llama_logit_bias* logit_bias),                 \
      (n_vocab, n_logit_bias, logit_bias))                                                         \
    X(llama_sampler_init_min_p, struct llama_sampler*, (float p, size_t min_keep), (p, min_keep))  \
    X(llama_sampler_init_mirostat, struct llama_sampler*,                                          \
      (int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m),                           \
      (n_vocab, seed, tau, eta, m))                                                                \
    X(llama_sampler_init_mirostat_v2, struct llama_sampler*,                                       \
      (uint32_t seed, float tau, float eta), (seed, tau, eta))                                     \
    X(llama_sampler_init_penalties, struct llama_sampler*,                                         \
      (int32_t n_vocab, int32_t penalty_last_n, float penalty_repeat, float penalty_freq,          \
       float penalty_present),                                                                     \
      (n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present))                    \
    X(llama_sampler_init_temp_ext, struct llama_sampler*, (float t, float delta, float exponent),  \
      (t, delta, exponent))                                                                        \
    X(llama_sampler_init_top_k, struct llama_sampler*, (int32_t k), (k))                           \
    X(llama_sampler_init_top_n_sigma, struct llama_sampler*, (float n), (n))                       \
    X(llama_sampler_init_top_p, struct llama_sampler*, (float p, size_t min_keep), (p, min_keep))  \
    X(llama_sampler_init_typical, struct llama_sampler*, (float p, size_t min_keep),               \
      (p, min_keep))                                                                               \
    X(llama_sampler_init_xtc, struct llama_sampler*,                                               \
      (float p, float t, size_t min_keep, uint32_t seed), (p, t, min_keep, seed))                  \
    X(llama_sampler_name, const char*, (const struct llama_sampler* smpl), (smpl))                 \
    X(llama_sampler_reset, void, (struct llama_sampler * smpl), (smpl))                            \
    X(llama_set_causal_attn, void, (struct llama_context * ctx, bool causal_attn),                 \
      (ctx, causal_attn))                                                                          \
    X(llama_set_ctx_state_src, bool, (struct llama_context * ctx, struct llama_context * ctx_src), \
      (ctx, ctx_src))                                                                              \
    X(llama_set_embeddings_nextn, void, (struct llama_context * ctx, bool value, bool masked),     \
      (ctx, value, masked))                                                                        \
    X(llama_set_embeddings_nextn_dev, bool, (struct llama_context * ctx, bool value),              \
      (ctx, value))                                                                                \
    X(llama_set_embeddings_nextn_rows, bool,                                                       \
      (struct llama_context * ctx, int64_t row0, int64_t n_rows, const float* data),               \
      (ctx, row0, n_rows, data))                                                                   \
    X(llama_set_nextn_layer_offset, void, (struct llama_context * ctx, int32_t offset),            \
      (ctx, offset))                                                                               \
    X(llama_set_runtime_event_callback, void, (llama_runtime_event_cb cb, void* user_data),        \
      (cb, user_data))                                                                             \
    X(llama_set_sampler, bool,                                                                     \
      (struct llama_context * ctx, llama_seq_id seq_id, struct llama_sampler * smpl),              \
      (ctx, seq_id, smpl))                                                                         \
    X(llama_state_seq_get_data_ext, size_t,                                                        \
      (struct llama_context * ctx, uint8_t* dst, size_t size, llama_seq_id seq_id,                 \
       llama_state_seq_flags flags),                                                               \
      (ctx, dst, size, seq_id, flags))                                                             \
    X(llama_state_seq_get_size_ext, size_t,                                                        \
      (struct llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags),              \
      (ctx, seq_id, flags))                                                                        \
    X(llama_state_seq_set_data_ext, size_t,                                                        \
      (struct llama_context * ctx, const uint8_t* src, size_t size, llama_seq_id dest_seq_id,      \
       llama_state_seq_flags flags),                                                               \
      (ctx, src, size, dest_seq_id, flags))                                                        \
    X(llama_synchronize, void, (struct llama_context * ctx), (ctx))                                \
    X(llama_token_to_piece, int32_t,                                                               \
      (const struct llama_vocab* vocab, llama_token token, char* buf, int32_t length,              \
       int32_t lstrip, bool special),                                                              \
      (vocab, token, buf, length, lstrip, special))                                                \
    X(llama_tokenize, int32_t,                                                                     \
      (const struct llama_vocab* vocab, const char* text, int32_t text_len, llama_token* tokens,   \
       int32_t n_tokens_max, bool add_special, bool parse_special),                                \
      (vocab, text, text_len, tokens, n_tokens_max, add_special, parse_special))                   \
    X(llama_vocab_bos, llama_token, (const struct llama_vocab* vocab), (vocab))                    \
    X(llama_vocab_eos, llama_token, (const struct llama_vocab* vocab), (vocab))                    \
    X(llama_vocab_get_add_eos, bool, (const struct llama_vocab* vocab), (vocab))                   \
    X(llama_vocab_get_add_sep, bool, (const struct llama_vocab* vocab), (vocab))                   \
    X(llama_vocab_get_suppress_tokens, const llama_token*,                                         \
      (const struct llama_vocab* vocab, int32_t* n_suppress_tokens), (vocab, n_suppress_tokens))   \
    X(llama_vocab_is_eog, bool, (const struct llama_vocab* vocab, llama_token token),              \
      (vocab, token))                                                                              \
    X(llama_vocab_n_tokens, int32_t, (const struct llama_vocab* vocab), (vocab))                   \
    X(llama_vocab_sep, llama_token, (const struct llama_vocab* vocab), (vocab))                    \
    /* llama-receipt.h */                                                                          \
    X(llama_receipt_arm_state, enum llama_receipt_status,                                          \
      (struct llama_context * ctx, int32_t seq, char* err_buf, size_t err_cap),                    \
      (ctx, seq, err_buf, err_cap))                                                                \
    X(llama_receipt_eval_entry, enum llama_receipt_status,                                         \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch,                   \
       const int32_t* tokens, const int32_t* pos, int32_t n_cols,                                  \
       llama_receipt_ubatch_fn on_result, void* user_data, char* err_buf, size_t err_cap),         \
      (stage_ctx, scratch, tokens, pos, n_cols, on_result, user_data, err_buf, err_cap))           \
    X(llama_receipt_eval_glue, enum llama_receipt_status,                                          \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch,                   \
       const struct llama_receipt_stage_input* stage_input,                                        \
       const struct llama_receipt_glue_request* request, llama_receipt_ubatch_fn on_result,        \
       void* user_data, char* err_buf, size_t err_cap),                                            \
      (stage_ctx, scratch, stage_input, request, on_result, user_data, err_buf, err_cap))          \
    X(llama_receipt_eval_region, enum llama_receipt_status,                                        \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch,                   \
       const struct llama_receipt_stage_input* stage_input,                                        \
       const struct llama_receipt_glue_request* request, llama_receipt_ubatch_fn on_result,        \
       void* user_data, char* err_buf, size_t err_cap),                                            \
      (stage_ctx, scratch, stage_input, request, on_result, user_data, err_buf, err_cap))          \
    X(llama_receipt_flush_recorder, enum llama_receipt_status,                                     \
      (struct llama_context * ctx, char* err_buf, size_t err_cap), (ctx, err_buf, err_cap))        \
    X(llama_receipt_kv_streams, enum llama_receipt_status,                                         \
      (struct llama_context * stage_ctx, uint32_t* out_streams, char* err_buf, size_t err_cap),    \
      (stage_ctx, out_streams, err_buf, err_cap))                                                  \
    X(llama_receipt_pin_cells, enum llama_receipt_status,                                          \
      (struct llama_context * stage_ctx, const uint32_t* cells, const int32_t* streams,            \
       size_t n_cells, char* err_buf, size_t err_cap),                                             \
      (stage_ctx, cells, streams, n_cells, err_buf, err_cap))                                      \
    X(llama_receipt_read_rows, enum llama_receipt_status,                                          \
      (struct llama_context * stage_ctx, int32_t layer, int32_t seq, const uint32_t* cells,        \
       size_t n_cells, llama_receipt_ubatch_fn on_rows, void* user_data, char* err_buf,            \
       size_t err_cap),                                                                            \
      (stage_ctx, layer, seq, cells, n_cells, on_rows, user_data, err_buf, err_cap))               \
    X(llama_receipt_release_scratch, enum llama_receipt_status,                                    \
      (struct llama_receipt_scratch * scratch, char* err_buf, size_t err_cap),                     \
      (scratch, err_buf, err_cap))                                                                 \
    X(llama_receipt_replay, enum llama_receipt_status,                                             \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch,                   \
       const struct llama_receipt_stage_input* stage_input, int32_t seq, const int32_t* layers,    \
       size_t n_layers, const struct llama_receipt_replay_step* steps, size_t n_steps,             \
       llama_receipt_ubatch_fn on_capture, void* user_data, char* err_buf, size_t err_cap),        \
      (stage_ctx, scratch, stage_input, seq, layers, n_layers, steps, n_steps, on_capture,         \
       user_data, err_buf, err_cap))                                                               \
    X(llama_receipt_replay_anchored, enum llama_receipt_status,                                    \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch,                   \
       const struct llama_receipt_stage_input* stage_input, int32_t seq, const int32_t* layers,    \
       size_t n_layers, const struct llama_receipt_replay_step* steps, size_t n_steps,             \
       const struct llama_receipt_anchor* anchors, size_t n_anchors,                               \
       llama_receipt_ubatch_fn on_capture, void* user_data, char* err_buf, size_t err_cap),        \
      (stage_ctx, scratch, stage_input, seq, layers, n_layers, steps, n_steps, anchors, n_anchors, \
       on_capture, user_data, err_buf, err_cap))                                                   \
    X(llama_receipt_replay_committed, enum llama_receipt_status,                                   \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch,                   \
       const struct llama_receipt_stage_input* stage_input, int32_t seq, const int32_t* layers,    \
       size_t n_layers, const struct llama_receipt_replay_step* steps, size_t n_steps,             \
       llama_receipt_ubatch_fn on_capture, void* user_data, char* err_buf, size_t err_cap),        \
      (stage_ctx, scratch, stage_input, seq, layers, n_layers, steps, n_steps, on_capture,         \
       user_data, err_buf, err_cap))                                                               \
    X(llama_receipt_scratch_free, void, (struct llama_receipt_scratch * scratch), (scratch))       \
    X(llama_receipt_scratch_new, struct llama_receipt_scratch*, (void), ())                        \
    X(llama_receipt_seed_replay, enum llama_receipt_status,                                        \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch, int32_t seq,      \
       const uint32_t* cells, const int32_t* pos, size_t n_seeded, uint32_t n_cells,               \
       char* err_buf, size_t err_cap),                                                             \
      (stage_ctx, scratch, seq, cells, pos, n_seeded, n_cells, err_buf, err_cap))                  \
    X(llama_receipt_seed_state, enum llama_receipt_status,                                         \
      (struct llama_context * stage_ctx, struct llama_receipt_scratch * scratch, int32_t seq,      \
       const void* bytes, size_t n_bytes, char* err_buf, size_t err_cap),                          \
      (stage_ctx, scratch, seq, bytes, n_bytes, err_buf, err_cap))                                 \
    X(llama_receipt_set_recorder, enum llama_receipt_status,                                       \
      (struct llama_context * ctx, llama_receipt_ubatch_fn on_ubatch,                              \
       llama_receipt_memory_fn on_memory, void* user_data, char* err_buf, size_t err_cap),         \
      (ctx, on_ubatch, on_memory, user_data, err_buf, err_cap))                                    \
    X(llama_receipt_set_state_observer, enum llama_receipt_status,                                 \
      (struct llama_context * ctx, llama_receipt_state_fn on_state, void* user_data,               \
       bool* out_recurrent, char* err_buf, size_t err_cap),                                        \
      (ctx, on_state, user_data, out_recurrent, err_buf, err_cap))                                 \
    /* llama-stage.h */                                                                            \
    X(llama_context_activation_export_at, bool,                                                    \
      (const struct llama_context* ctx, size_t index, struct llama_activation_part_desc* out_part, \
       const struct ggml_tensor** out_tensor),                                                     \
      (ctx, index, out_part, out_tensor))                                                          \
    X(llama_context_activation_export_count, size_t, (const struct llama_context* ctx), (ctx))     \
    X(llama_context_get_input_activation_boundary, bool,                                           \
      (const struct llama_context* ctx, struct llama_activation_boundary_desc* out_desc),          \
      (ctx, out_desc))                                                                             \
    X(llama_context_get_output_activation_boundary, bool,                                          \
      (const struct llama_context* ctx, struct llama_activation_boundary_desc* out_desc),          \
      (ctx, out_desc))                                                                             \
    X(llama_context_mtp_context, struct llama_context*, (const struct llama_context* ctx), (ctx))  \
    X(llama_context_set_external_mtp_capture, void, (struct llama_context * ctx, bool enable),     \
      (ctx, enable))                                                                               \
    X(llama_context_set_mtp_context, void,                                                         \
      (struct llama_context * ctx, struct llama_context * mtp_ctx), (ctx, mtp_ctx))                \
    X(llama_context_take_external_mtp_embeddings, bool,                                            \
      (struct llama_context * ctx, const float** out_data, size_t* out_floats),                    \
      (ctx, out_data, out_floats))                                                                 \
    X(llama_decode_stage, int32_t,                                                                 \
      (struct llama_context * ctx, struct llama_batch batch,                                       \
       const struct llama_activation_frame_desc* input_frame, const void* input_payload,           \
       const llama_token* mtp_tokens, size_t n_mtp_tokens, const float* mtp_embeddings,            \
       uint32_t mtp_n_embd, llama_pos mtp_pos_start, int32_t glm_dsa_phase_hint),                  \
      (ctx, batch, input_frame, input_payload, mtp_tokens, n_mtp_tokens, mtp_embeddings,           \
       mtp_n_embd, mtp_pos_start, glm_dsa_phase_hint))                                             \
    X(llama_init_from_model_stage, struct llama_context*,                                          \
      (struct llama_model * model, struct llama_context_params params,                             \
       const struct llama_stage_graph_config* stage_cfg, char* err_buf, size_t err_cap),           \
      (model, params, stage_cfg, err_buf, err_cap))                                                \
    X(llama_model_load_from_file_stage, struct llama_model*,                                       \
      (const char* path, struct llama_model_params params, int32_t layer_start, int32_t layer_end, \
       const char* const* resident_tensors, size_t n_resident, int32_t host_expert_start,          \
       int32_t host_expert_end, char* err_buf, size_t err_cap),                                    \
      (path, params, layer_start, layer_end, resident_tensors, n_resident, host_expert_start,      \
       host_expert_end, err_buf, err_cap))                                                         \
    X(llama_model_load_from_parts_stage, struct llama_model*,                                      \
      (const char* const* paths, size_t n_paths, struct llama_model_params params,                 \
       int32_t layer_start, int32_t layer_end, const char* const* resident_tensors,                \
       size_t n_resident, int32_t host_expert_start, int32_t host_expert_end, char* err_buf,       \
       size_t err_cap),                                                                            \
      (paths, n_paths, params, layer_start, layer_end, resident_tensors, n_resident,               \
       host_expert_start, host_expert_end, err_buf, err_cap))                                      \
    X(llama_model_n_pos_per_embd, int32_t, (const struct llama_model* model), (model))             \
    X(llama_output_reader_enter, const struct llama_context*, (const struct llama_context* ctx),   \
      (ctx))                                                                                       \
    X(llama_output_reader_leave, void, (const struct llama_context* previous), (previous))         \
    X(llama_skippy_abi_fingerprint, uint64_t, (void), ())                                          \
    X(llama_skippy_abi_version, struct llama_skippy_abi_version, (void), ())                       \
    X(llama_stage_graph_config_default, struct llama_stage_graph_config, (void), ())               \
    X(llama_synchronize_outputs, void, (struct llama_context * ctx), (ctx))                        \
    /* common/stage-chat.h */                                                                      \
    X(llama_chat_json_apply, int32_t,                                                              \
      (const struct llama_model* model, struct llama_chat_templates_handle* templates_handle,      \
       const char* messages_json, const char* tools_json, const char* tool_choice_json,            \
       bool add_assistant, bool override_enable_thinking, bool enable_thinking,                    \
       bool parallel_tool_calls, const char* reasoning_format_name,                                \
       const char* chat_template_kwargs_json, const char* chat_template, bool use_jinja,           \
       const char* grammar, const char* json_schema, bool skip_chat_parsing, char* output_text,    \
       size_t output_text_capacity, size_t* out_text_bytes, char* output_metadata_json,            \
       size_t output_metadata_json_capacity, size_t* out_metadata_json_bytes, char* err_buf,       \
       size_t err_cap),                                                                            \
      (model, templates_handle, messages_json, tools_json, tool_choice_json, add_assistant,        \
       override_enable_thinking, enable_thinking, parallel_tool_calls, reasoning_format_name,      \
       chat_template_kwargs_json, chat_template, use_jinja, grammar, json_schema,                  \
       skip_chat_parsing, output_text, output_text_capacity, out_text_bytes, output_metadata_json, \
       output_metadata_json_capacity, out_metadata_json_bytes, err_buf, err_cap))                  \
    X(llama_chat_json_parse, int32_t,                                                              \
      (const char* generated_text, const char* metadata_json, bool is_partial,                     \
       char* output_message_json, size_t output_message_json_capacity,                             \
       size_t* out_message_json_bytes, char* err_buf, size_t err_cap),                             \
      (generated_text, metadata_json, is_partial, output_message_json,                             \
       output_message_json_capacity, out_message_json_bytes, err_buf, err_cap))                    \
    X(llama_chat_json_templates_free, void, (struct llama_chat_templates_handle * handle),         \
      (handle))                                                                                    \
    X(llama_chat_json_templates_init, struct llama_chat_templates_handle*,                         \
      (const struct llama_model* model), (model))                                                  \
    /* llama-stage-plan.h */                                                                       \
    X(llama_stage_plan_describe_v1, enum llama_stage_plan_status,                                  \
      (const struct llama_stage_plan* plan, struct llama_stage_plan_desc_v1* out_desc,             \
       char* err_buf, size_t err_cap),                                                             \
      (plan, out_desc, err_buf, err_cap))                                                          \
    X(llama_stage_plan_free, void, (struct llama_stage_plan * plan), (plan))                       \
    X(llama_stage_plan_profile_at_v1, enum llama_stage_plan_status,                                \
      (const struct llama_stage_plan* plan, size_t index,                                          \
       struct llama_stage_plan_profile_desc_v1* out_desc, char* err_buf, size_t err_cap),          \
      (plan, index, out_desc, err_buf, err_cap))                                                   \
    X(llama_stage_plan_resident_tensor_at_v1, enum llama_stage_plan_status,                        \
      (const struct llama_stage_plan* plan, size_t index,                                          \
       struct llama_stage_plan_value_desc_v1* out_desc, char* err_buf, size_t err_cap),            \
      (plan, index, out_desc, err_buf, err_cap))                                                   \
    X(llama_stage_plan_state_at_v1, enum llama_stage_plan_status,                                  \
      (const struct llama_stage_plan* plan, size_t profile_index, size_t index,                    \
       struct llama_stage_plan_state_desc_v1* out_desc, char* err_buf, size_t err_cap),            \
      (plan, profile_index, index, out_desc, err_buf, err_cap))                                    \
    X(llama_stage_plan_string_v1, enum llama_stage_plan_status,                                    \
      (const struct llama_stage_plan* plan, struct llama_stage_plan_string_ref_v1 reference,       \
       const char** out_data, size_t* out_length, char* err_buf, size_t err_cap),                  \
      (plan, reference, out_data, out_length, err_buf, err_cap))                                   \
    X(llama_stage_plan_validate_chain_v1, enum llama_stage_plan_status,                            \
      (const struct llama_stage_plan* const* plans, size_t plan_count, char* err_buf,              \
       size_t err_cap),                                                                            \
      (plans, plan_count, err_buf, err_cap))                                                       \
    X(llama_stage_plan_value_at_v1, enum llama_stage_plan_status,                                  \
      (const struct llama_stage_plan* plan, size_t profile_index,                                  \
       enum llama_stage_plan_value_kind kind, size_t index,                                        \
       struct llama_stage_plan_value_desc_v1* out_desc, char* err_buf, size_t err_cap),            \
      (plan, profile_index, kind, index, out_desc, err_buf, err_cap))                              \
    X(llama_stage_planner_create_v1, enum llama_stage_plan_status,                                 \
      (const struct llama_stage_planner_config_v1* config,                                         \
       struct llama_stage_planner** out_planner, char* err_buf, size_t err_cap),                   \
      (config, out_planner, err_buf, err_cap))                                                     \
    X(llama_stage_planner_free, void, (struct llama_stage_planner * planner), (planner))           \
    X(llama_stage_planner_realize_v1, enum llama_stage_plan_status,                                \
      (const struct llama_stage_planner* planner, int32_t layer_start, int32_t layer_end,          \
       struct llama_stage_plan** out_plan, char* err_buf, size_t err_cap),                         \
      (planner, layer_start, layer_end, out_plan, err_buf, err_cap))                               \
    /* llama-state.h */                                                                            \
    X(llama_attention_seq_cp, enum llama_state_status,                                             \
      (struct llama_context * ctx, llama_seq_id src_seq_id, llama_seq_id dst_seq_id, llama_pos p0, \
       llama_pos p1, char* err_buf, size_t err_cap),                                               \
      (ctx, src_seq_id, dst_seq_id, p0, p1, err_buf, err_cap))                                     \
    X(llama_attention_seq_pos_max, llama_pos,                                                      \
      (const struct llama_context* ctx, llama_seq_id seq_id), (ctx, seq_id))                       \
    X(llama_attention_seq_rm, bool,                                                                \
      (struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1),               \
      (ctx, seq_id, p0, p1))                                                                       \
    X(llama_context_apply_kv_memory_config, void,                                                  \
      (struct llama_context * ctx, const struct llama_kv_memory_config* config), (ctx, config))    \
    X(llama_context_checkpoint_parts, uint32_t, (const struct llama_context* ctx), (ctx))          \
    X(llama_context_kv_unified, bool, (const struct llama_context* ctx), (ctx))                    \
    X(llama_context_memory_cache_capabilities, uint32_t, (const struct llama_context* ctx), (ctx)) \
    X(llama_context_pinned_host_buft, ggml_backend_buffer_type_t,                                  \
      (const struct llama_context* ctx), (ctx))                                                    \
    X(llama_context_resident_cell_capacity, uint32_t, (const struct llama_context* ctx), (ctx))    \
    X(llama_kv_page_export, enum llama_state_status,                                               \
      (struct llama_context * ctx, llama_seq_id seq_id, int32_t layer_start, int32_t layer_end,    \
       uint64_t token_start, uint64_t token_count, struct llama_kv_page_desc* out_desc,            \
       void* output, size_t output_capacity, size_t* out_bytes, char* err_buf, size_t err_cap),    \
      (ctx, seq_id, layer_start, layer_end, token_start, token_count, out_desc, output,            \
       output_capacity, out_bytes, err_buf, err_cap))                                              \
    X(llama_kv_page_export_component, enum llama_state_status,                                     \
      (struct llama_context * ctx, llama_seq_id seq_id, enum llama_kv_page_component_role role,    \
       int32_t layer_start, int32_t layer_end, uint64_t token_start, uint64_t token_count,         \
       struct llama_kv_page_desc* out_desc, void* output, size_t output_capacity,                  \
       size_t* out_bytes, char* err_buf, size_t err_cap),                                          \
      (ctx, seq_id, role, layer_start, layer_end, token_start, token_count, out_desc, output,      \
       output_capacity, out_bytes, err_buf, err_cap))                                              \
    X(llama_kv_page_import, enum llama_state_status,                                               \
      (struct llama_context * ctx, llama_seq_id seq_id, const struct llama_kv_page_desc* desc,     \
       const void* input, size_t input_bytes, char* err_buf, size_t err_cap),                      \
      (ctx, seq_id, desc, input, input_bytes, err_buf, err_cap))                                   \
    X(llama_kv_page_import_cachegen_v1, enum llama_state_status,                                   \
      (struct llama_context * ctx, llama_seq_id seq_id, const struct llama_kv_page_desc* desc,     \
       const struct llama_cachegen_record_v1* records, size_t record_count, char* err_buf,         \
       size_t err_cap),                                                                            \
      (ctx, seq_id, desc, records, record_count, err_buf, err_cap))                                \
    X(llama_kv_page_import_chunks, enum llama_state_status,                                        \
      (struct llama_context * ctx, llama_seq_id seq_id, const struct llama_kv_page_desc* desc,     \
       const struct llama_kv_page_chunk* chunks, size_t chunk_count, char* err_buf,                \
       size_t err_cap),                                                                            \
      (ctx, seq_id, desc, chunks, chunk_count, err_buf, err_cap))                                  \
    X(llama_kv_pool_cells, uint32_t, (const struct llama_context* ctx), (ctx))                     \
    X(llama_memory_has_attention, bool, (const struct llama_context* ctx), (ctx))                  \
    X(llama_memory_has_recurrent, bool, (const struct llama_context* ctx), (ctx))                  \
    X(llama_memory_needs_verify_checkpoint, bool, (const struct llama_context* ctx), (ctx))        \
    X(llama_memory_used_attention_cells, bool,                                                     \
      (const struct llama_context* ctx, uint64_t* out_cells), (ctx, out_cells))                    \
    X(llama_recurrent_one_cell_size, size_t, (const struct llama_context* ctx), (ctx))             \
    X(llama_recurrent_seq_can_share_cell, bool,                                                    \
      (const struct llama_context* ctx, llama_seq_id src_seq_id, llama_seq_id dst_seq_id),         \
      (ctx, src_seq_id, dst_seq_id))                                                               \
    X(llama_recurrent_seq_cp, enum llama_state_status,                                             \
      (struct llama_context * ctx, llama_seq_id src_seq_id, llama_seq_id dst_seq_id,               \
       char* err_buf, size_t err_cap),                                                             \
      (ctx, src_seq_id, dst_seq_id, err_buf, err_cap))                                             \
    X(llama_recurrent_seq_get_data, enum llama_state_status,                                       \
      (struct llama_context * ctx, llama_seq_id seq_id, void* output, size_t output_capacity,      \
       size_t* out_bytes, char* err_buf, size_t err_cap),                                          \
      (ctx, seq_id, output, output_capacity, out_bytes, err_buf, err_cap))                         \
    X(llama_recurrent_seq_get_range, enum llama_state_status,                                      \
      (struct llama_context * ctx, llama_seq_id seq_id, size_t offset, void* output, size_t bytes, \
       char* err_buf, size_t err_cap),                                                             \
      (ctx, seq_id, offset, output, bytes, err_buf, err_cap))                                      \
    X(llama_recurrent_seq_get_rolled_back_data, enum llama_state_status,                           \
      (struct llama_context * ctx, llama_seq_id seq_id, uint32_t rollback_tokens,                  \
       llama_pos snapshot_pos, void* output, size_t output_capacity, size_t* out_bytes,            \
       char* err_buf, size_t err_cap),                                                             \
      (ctx, seq_id, rollback_tokens, snapshot_pos, output, output_capacity, out_bytes, err_buf,    \
       err_cap))                                                                                   \
    X(llama_recurrent_seq_get_size, size_t, (struct llama_context * ctx, llama_seq_id seq_id),     \
      (ctx, seq_id))                                                                               \
    X(llama_recurrent_seq_pos_max, llama_pos,                                                      \
      (const struct llama_context* ctx, llama_seq_id seq_id), (ctx, seq_id))                       \
    X(llama_recurrent_seq_rm, bool,                                                                \
      (struct llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1),               \
      (ctx, seq_id, p0, p1))                                                                       \
    X(llama_recurrent_seq_set_data, enum llama_state_status,                                       \
      (struct llama_context * ctx, llama_seq_id dest_seq_id, const void* input,                    \
       size_t input_bytes, char* err_buf, size_t err_cap),                                         \
      (ctx, dest_seq_id, input, input_bytes, err_buf, err_cap))                                    \
    X(llama_recurrent_seq_write_exact, enum llama_state_status,                                    \
      (struct llama_context * ctx, llama_seq_id seq_id, void* output, size_t output_bytes,         \
       char* err_buf, size_t err_cap),                                                             \
      (ctx, seq_id, output, output_bytes, err_buf, err_cap))                                       \
    X(llama_verify_window_inplace_capacity, uint32_t, (const struct llama_context* ctx), (ctx))

#ifdef SKIPPY_HAS_WHISPER
// The speech recognition half of skippy_llama, optional in a bound runtime:
// every whisper entry point libskippy_llama.a references, or none of it.
#define SKIPPY_SYS_WHISPER_ENTRY_POINTS(X)                                                         \
    X(whisper_context_default_params, struct whisper_context_params, (void), ())                   \
    X(whisper_free, void, (struct whisper_context * ctx), (ctx))                                   \
    X(whisper_free_state, void, (struct whisper_state * state), (state))                           \
    X(whisper_full_default_params, struct whisper_full_params,                                     \
      (enum whisper_sampling_strategy strategy), (strategy))                                       \
    X(whisper_full_get_segment_no_speech_prob_from_state, float,                                   \
      (struct whisper_state * state, int i_segment), (state, i_segment))                           \
    X(whisper_full_get_segment_t0_from_state, int64_t,                                             \
      (struct whisper_state * state, int i_segment), (state, i_segment))                           \
    X(whisper_full_get_segment_t1_from_state, int64_t,                                             \
      (struct whisper_state * state, int i_segment), (state, i_segment))                           \
    X(whisper_full_get_segment_text_from_state, const char*,                                       \
      (struct whisper_state * state, int i_segment), (state, i_segment))                           \
    X(whisper_full_lang_id_from_state, int, (struct whisper_state * state), (state))               \
    X(whisper_full_n_segments_from_state, int, (struct whisper_state * state), (state))            \
    X(whisper_full_with_state, int,                                                                \
      (struct whisper_context * ctx, struct whisper_state * state,                                 \
       struct whisper_full_params params, const float* samples, int n_samples),                    \
      (ctx, state, params, samples, n_samples))                                                    \
    X(whisper_init_from_file_with_params_no_state, struct whisper_context*,                        \
      (const char* path_model, struct whisper_context_params params), (path_model, params))        \
    X(whisper_init_state, struct whisper_state*, (struct whisper_context * ctx), (ctx))            \
    X(whisper_is_multilingual, int, (struct whisper_context * ctx), (ctx))                         \
    X(whisper_lang_id, int, (const char* lang), (lang))                                            \
    X(whisper_lang_str, const char*, (int id), (id))                                               \
    X(whisper_log_set, void, (ggml_log_callback log_callback, void* user_data),                    \
      (log_callback, user_data))                                                                   \
    X(whisper_model_n_audio_layer, int, (struct whisper_context * ctx), (ctx))                     \
    X(whisper_model_n_mels, int, (struct whisper_context * ctx), (ctx))                            \
    X(whisper_model_n_text_layer, int, (struct whisper_context * ctx), (ctx))                      \
    X(whisper_model_n_vocab, int, (struct whisper_context * ctx), (ctx))
#else
// Without a whisper.cpp checkout libskippy_llama.a references no whisper entry
// point, so there is none to declare: an empty table, and never an available one.
#define SKIPPY_SYS_WHISPER_ENTRY_POINTS(X)
#endif

// Laya (skippy_laya) is statically compiled into skippy-sys and calls ggml/gguf
// directly through the bound dynamic runtime, so it becomes available as soon as
// the mandatory ggml/gguf entry points in SKIPPY_SYS_ENTRY_POINTS succeed.
//
// DiffusionGemma system-one entry points are optional in an external bound
// runtime: every llama_diffusion_* entry point or none of it.
#define SKIPPY_SYS_DIFFUSION_ENTRY_POINTS(X)                                                       \
    X(llama_diffusion_canvas_length, int32_t, (const struct llama_model* model), (model))          \
    X(llama_diffusion_set_phase, void,                                                             \
      (struct llama_model * model, enum llama_diffusion_phase phase, int32_t P, int32_t off),      \
      (model, phase, P, off))                                                                      \
    X(llama_diffusion_set_sc, void,                                                                \
      (struct llama_model * model, const float* sc_logits, float use_sc, float temp_inv,           \
       bool enabled),                                                                              \
      (model, sc_logits, use_sc, temp_inv, enabled))

#define SKIPPY_SYS_COUNT(name, result, parameters, arguments) +1
constexpr std::size_t kEntryPointCount = 0 SKIPPY_SYS_ENTRY_POINTS(SKIPPY_SYS_COUNT);
constexpr std::size_t kWhisperEntryPointCount = 0 SKIPPY_SYS_WHISPER_ENTRY_POINTS(SKIPPY_SYS_COUNT);
constexpr std::size_t kDiffusionEntryPointCount =
    0 SKIPPY_SYS_DIFFUSION_ENTRY_POINTS(SKIPPY_SYS_COUNT);

#define SKIPPY_SYS_TARGET(name, result, parameters, arguments)                                     \
    using name##_fn = result(*) parameters;                                                        \
    std::atomic<name##_fn> name##_target{nullptr};
SKIPPY_SYS_ENTRY_POINTS(SKIPPY_SYS_TARGET)
SKIPPY_SYS_WHISPER_ENTRY_POINTS(SKIPPY_SYS_TARGET)
SKIPPY_SYS_DIFFUSION_ENTRY_POINTS(SKIPPY_SYS_TARGET)

using ggml_backend_set_buffer_event_callback_fn =
    void (*)(ggml_backend_buffer_event_callback_t callback, void* user_data);
std::atomic<ggml_backend_set_buffer_event_callback_fn>
    ggml_backend_set_buffer_event_callback_target{nullptr};

using llama_set_trace_span_callback_fn = void (*)(llama_trace_span_callback callback,
                                                  void* user_data);
std::atomic<llama_set_trace_span_callback_fn> llama_set_trace_span_callback_target{nullptr};

using llama_set_trace_tag_fn = void (*)(uint64_t tag);
std::atomic<llama_set_trace_tag_fn> llama_set_trace_tag_target{nullptr};

using llama_trace_current_span_id_fn = uint64_t (*)();
std::atomic<llama_trace_current_span_id_fn> llama_trace_current_span_id_target{nullptr};

using ggml_abort_fn = void (*)(const char* file, int line, const char* fmt, ...);
std::atomic<ggml_abort_fn> ggml_abort_target{nullptr};

/// Set by a bind that resolved every whisper entry point. Stored release after
/// the pointers it speaks for; loaded acquire before they are read.
std::atomic<bool> g_whisper_available{false};
/// Set by a bind that resolved every laya_c_* entry point.
std::atomic<bool> g_laya_available{false};
/// Set by a bind that resolved every llama_diffusion_* entry point.
std::atomic<bool> g_diffusion_available{false};
/// Set by a bind that resolved all llama runtime-event entry points.
std::atomic<bool> g_runtime_events_available{false};

/// The one exit of a stub called before its entry point was bound. Never
/// returns: a null function pointer is not something to call through.
[[noreturn]] void abort_unbound(const char* name) noexcept {
    std::fprintf(stderr,
                 "skippy-sys: '%s' was called before the native runtime was bound; load a Skippy "
                 "native runtime (skippy_ffi::load_native_runtime_libraries) first\n",
                 name);
    std::fflush(stderr);
    std::abort();
}

#define SKIPPY_SYS_STUB(name, result, parameters, arguments)                                       \
    extern "C" result name parameters {                                                            \
        const name##_fn target = name##_target.load(std::memory_order_acquire);                    \
        if (target == nullptr) {                                                                   \
            abort_unbound(#name);                                                                  \
        }                                                                                          \
        return target arguments;                                                                   \
    }

} // namespace

// At namespace scope: C linkage is external linkage, which an anonymous
// namespace would take away.
SKIPPY_SYS_ENTRY_POINTS(SKIPPY_SYS_STUB)
SKIPPY_SYS_WHISPER_ENTRY_POINTS(SKIPPY_SYS_STUB)
SKIPPY_SYS_DIFFUSION_ENTRY_POINTS(SKIPPY_SYS_STUB)

extern "C" void
ggml_backend_set_buffer_event_callback(ggml_backend_buffer_event_callback_t callback,
                                       void* user_data) {
    const ggml_backend_set_buffer_event_callback_fn target =
        ggml_backend_set_buffer_event_callback_target.load(std::memory_order_acquire);
    if (target != nullptr) {
        target(callback, user_data);
    }
}

extern "C" void llama_set_trace_span_callback(llama_trace_span_callback callback, void* user_data) {
    const llama_set_trace_span_callback_fn target =
        llama_set_trace_span_callback_target.load(std::memory_order_acquire);
    if (target != nullptr) {
        target(callback, user_data);
    }
}

extern "C" void llama_set_trace_tag(uint64_t tag) {
    const llama_set_trace_tag_fn target =
        llama_set_trace_tag_target.load(std::memory_order_acquire);
    if (target != nullptr) {
        target(tag);
    }
}

extern "C" uint64_t llama_trace_current_span_id() {
    const llama_trace_current_span_id_fn target =
        llama_trace_current_span_id_target.load(std::memory_order_acquire);
    return target != nullptr ? target() : 0;
}

extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    const ggml_abort_fn target = ggml_abort_target.load(std::memory_order_acquire);
    if (target == nullptr) {
        abort_unbound("ggml_abort");
    }
    std::array<char, 2048> message{};
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(message.data(), message.size(), fmt, args);
    va_end(args);
    target(file, line, "%s", message.data());
    std::abort();
}

extern "C" bool skippy_sys_bind_dynamic_symbols(const void* (*lookup)(const char* name,
                                                                      const void* ctx),
                                                const void* ctx) noexcept {
    // Resolve everything first: every entry point binds or none does, so a
    // partially bound table is never observable.
#define SKIPPY_SYS_RESOLVE(name, result, parameters, arguments)                                    \
    const name##_fn name##_resolved =                                                              \
        reinterpret_cast<name##_fn>(const_cast<void*>(lookup(#name, ctx)));
    SKIPPY_SYS_ENTRY_POINTS(SKIPPY_SYS_RESOLVE)
    const auto ggml_abort_resolved =
        reinterpret_cast<ggml_abort_fn>(const_cast<void*>(lookup("ggml_abort", ctx)));

    const char* missing[kEntryPointCount + 2] = {};
    std::size_t missing_count = 0;
#define SKIPPY_SYS_NOTE_MISSING(name, result, parameters, arguments)                               \
    if (name##_resolved == nullptr) {                                                              \
        missing[missing_count++] = #name;                                                          \
    }
    SKIPPY_SYS_ENTRY_POINTS(SKIPPY_SYS_NOTE_MISSING)
    if (ggml_abort_resolved == nullptr) {
        missing[missing_count++] = "ggml_abort";
    }
    if (missing_count != 0) {
        std::fputs("skippy-sys: the loaded native runtime is missing llama.cpp entry points "
                   "skippy_api needs:",
                   stderr);
        for (const char* name : missing) {
            if (name != nullptr) {
                std::fprintf(stderr, " %s", name);
            }
        }
        std::fputc('\n', stderr);
        std::fflush(stderr);
        g_laya_available.store(false, std::memory_order_release);
        g_runtime_events_available.store(false, std::memory_order_release);
        return false;
    }

#ifdef SKIPPY_EXPECTED_ABI_FINGERPRINT
    const uint64_t runtime_fingerprint = llama_skippy_abi_fingerprint_resolved();
    if (runtime_fingerprint != SKIPPY_EXPECTED_ABI_FINGERPRINT) {
        std::fprintf(stderr,
                     "skippy-sys: native runtime ABI fingerprint 0x%016llx does not match "
                     "expected 0x%016llx\n",
                     static_cast<unsigned long long>(runtime_fingerprint),
                     static_cast<unsigned long long>(SKIPPY_EXPECTED_ABI_FINGERPRINT));
        std::fflush(stderr);
        g_laya_available.store(false, std::memory_order_release);
        g_runtime_events_available.store(false, std::memory_order_release);
        return false;
    }
#endif

#define SKIPPY_SYS_STORE(name, result, parameters, arguments)                                      \
    name##_target.store(name##_resolved, std::memory_order_release);
    SKIPPY_SYS_ENTRY_POINTS(SKIPPY_SYS_STORE)
    ggml_abort_target.store(ggml_abort_resolved, std::memory_order_release);
    g_laya_available.store(true, std::memory_order_release);

    // whisper.cpp binds all or nothing as well, but nothing is not a failure:
    // a runtime bundle built without speech recognition exports none of it.
    // Every pointer is stored either way, so a bind that follows one with
    // whisper leaves no pointer of the earlier runtime behind.
#define SKIPPY_SYS_WHISPER_RESOLVE(name, result, parameters, arguments)                            \
    const name##_fn name##_resolved =                                                              \
        reinterpret_cast<name##_fn>(const_cast<void*>(lookup(#name, ctx)));
    SKIPPY_SYS_WHISPER_ENTRY_POINTS(SKIPPY_SYS_WHISPER_RESOLVE)

    std::size_t whisper_missing_count = 0;
#define SKIPPY_SYS_WHISPER_NOTE_MISSING(name, result, parameters, arguments)                       \
    if (name##_resolved == nullptr) {                                                              \
        ++whisper_missing_count;                                                                   \
    }
    SKIPPY_SYS_WHISPER_ENTRY_POINTS(SKIPPY_SYS_WHISPER_NOTE_MISSING)
    // A build without the whisper table has none to offer, whatever was bound.
    const bool whisper_complete = kWhisperEntryPointCount != 0 && whisper_missing_count == 0;

#define SKIPPY_SYS_WHISPER_STORE(name, result, parameters, arguments)                              \
    name##_target.store(whisper_complete ? name##_resolved : nullptr, std::memory_order_release);
    SKIPPY_SYS_WHISPER_ENTRY_POINTS(SKIPPY_SYS_WHISPER_STORE)
    // Published after the pointers it speaks for; the acquire in
    // skippy_sys_dynamic_whisper_available orders it before their reads.
    g_whisper_available.store(whisper_complete, std::memory_order_release);

#define SKIPPY_SYS_DIFFUSION_RESOLVE(name, result, parameters, arguments)                          \
    const name##_fn name##_resolved =                                                              \
        reinterpret_cast<name##_fn>(const_cast<void*>(lookup(#name, ctx)));
    SKIPPY_SYS_DIFFUSION_ENTRY_POINTS(SKIPPY_SYS_DIFFUSION_RESOLVE)

    std::size_t diffusion_missing_count = 0;
#define SKIPPY_SYS_DIFFUSION_NOTE_MISSING(name, result, parameters, arguments)                     \
    if (name##_resolved == nullptr) {                                                              \
        ++diffusion_missing_count;                                                                 \
    }
    SKIPPY_SYS_DIFFUSION_ENTRY_POINTS(SKIPPY_SYS_DIFFUSION_NOTE_MISSING)
    const bool diffusion_complete = kDiffusionEntryPointCount != 0 && diffusion_missing_count == 0;

#define SKIPPY_SYS_DIFFUSION_STORE(name, result, parameters, arguments)                            \
    name##_target.store(diffusion_complete ? name##_resolved : nullptr, std::memory_order_release);
    SKIPPY_SYS_DIFFUSION_ENTRY_POINTS(SKIPPY_SYS_DIFFUSION_STORE)
    g_diffusion_available.store(diffusion_complete, std::memory_order_release);

    const auto buffer_event_resolved = reinterpret_cast<ggml_backend_set_buffer_event_callback_fn>(
        const_cast<void*>(lookup("ggml_backend_set_buffer_event_callback", ctx)));
    ggml_backend_set_buffer_event_callback_target.store(buffer_event_resolved,
                                                        std::memory_order_release);

    const auto trace_span_cb_resolved = reinterpret_cast<llama_set_trace_span_callback_fn>(
        const_cast<void*>(lookup("llama_set_trace_span_callback", ctx)));
    llama_set_trace_span_callback_target.store(trace_span_cb_resolved, std::memory_order_release);

    const auto trace_tag_resolved = reinterpret_cast<llama_set_trace_tag_fn>(
        const_cast<void*>(lookup("llama_set_trace_tag", ctx)));
    llama_set_trace_tag_target.store(trace_tag_resolved, std::memory_order_release);

    const auto trace_current_span_resolved = reinterpret_cast<llama_trace_current_span_id_fn>(
        const_cast<void*>(lookup("llama_trace_current_span_id", ctx)));
    llama_trace_current_span_id_target.store(trace_current_span_resolved,
                                             std::memory_order_release);

    g_runtime_events_available.store(
        llama_set_runtime_event_callback_target.load(std::memory_order_acquire) != nullptr &&
            llama_clear_runtime_event_callback_target.load(std::memory_order_acquire) != nullptr &&
            llama_emit_runtime_event_v1_target.load(std::memory_order_acquire) != nullptr,
        std::memory_order_release);
    return true;
}

/// Whether the bound runtime exports the whisper entry points: true after a
/// bind that resolved all of them, false before any bind, after one that found
/// any of them missing, and in a build that has none.
extern "C" bool skippy_sys_dynamic_whisper_available() noexcept {
    return g_whisper_available.load(std::memory_order_acquire);
}

/// Whether the bound runtime exports the Laya C ABI entry points.
extern "C" bool skippy_sys_dynamic_laya_available() noexcept {
    return g_laya_available.load(std::memory_order_acquire);
}

/// Whether the bound runtime exports the DiffusionGemma system-one entry points.
extern "C" bool skippy_sys_dynamic_diffusion_available() noexcept {
    return g_diffusion_available.load(std::memory_order_acquire);
}

/// Whether the bound runtime exports the `llama_*runtime_event*` hooks.
extern "C" bool skippy_sys_dynamic_runtime_events_available() noexcept {
    return g_runtime_events_available.load(std::memory_order_acquire);
}
