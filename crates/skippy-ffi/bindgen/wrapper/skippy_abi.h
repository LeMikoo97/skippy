#ifndef SKIPPY_FFI_BINDGEN_SKIPPY_ABI_WRAPPER_H
#define SKIPPY_FFI_BINDGEN_SKIPPY_ABI_WRAPPER_H

/*
 * Narrow bindgen entry point for Skippy's patched llama.cpp C11/C++17
 * capability surface (stage planning/loading, state checkpoints/KV memory,
 * execution receipts, and JSON chat template/parser bridge).
 *
 * Cast-form uint32_t bitflag macros cannot be translated by bindgen directly;
 * bridge them through `static const` definitions initialized from the header
 * macros so the C headers remain the single source of truth.
 *
 * This file is an input to deterministic binding regeneration; keep it free
 * of platform conditionals so committed bindings stay identical across
 * macOS, Linux, and Windows toolchains.
 */

#include "llama-stage.h"
#include "llama-state.h"
#include "llama-stage-plan.h"
#include "llama-receipt.h"
#include "stage-chat.h"

#include <stdint.h>

static const uint32_t llama_ffi_bridge_activation_part_optional =
    LLAMA_ACTIVATION_PART_OPTIONAL;
static const uint32_t llama_ffi_bridge_glm_dsa_policy_direct_sparse_attn =
    LLAMA_GLM_DSA_POLICY_DIRECT_SPARSE_ATTN;
static const uint32_t llama_ffi_bridge_glm_dsa_policy_direct_sparse_prefill =
    LLAMA_GLM_DSA_POLICY_DIRECT_SPARSE_PREFILL;
static const uint32_t llama_ffi_bridge_glm_dsa_policy_disable_compact_flash_attn =
    LLAMA_GLM_DSA_POLICY_DISABLE_COMPACT_FLASH_ATTN;
static const uint32_t llama_ffi_bridge_glm_dsa_policy_unproven_large_direct_sparse_prefill =
    LLAMA_GLM_DSA_POLICY_UNPROVEN_LARGE_DIRECT_SPARSE_PREFILL;

#endif /* SKIPPY_FFI_BINDGEN_SKIPPY_ABI_WRAPPER_H */
