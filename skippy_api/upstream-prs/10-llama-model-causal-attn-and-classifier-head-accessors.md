# PR 10: llama: add llama_model_has_causal_attn and llama_model_has_classifier_head

## Summary

Add two read-only `LLAMA_API` query functions to `include/llama.h` and `src/llama-model.cpp`: `llama_model_has_causal_attn(const struct llama_model *)` and `llama_model_has_classifier_head(const struct llama_model *)`.

## Why

- `include/llama.h` already exposes `llama_model_has_encoder()` and `llama_model_has_decoder()`, as well as `llama_model_n_cls_out()` and `llama_get_causal_attn(ctx)`.
- Embedders and downstream C/FFI runtimes currently have no public read-only way on `llama_model` to check whether a model defaults to causal attention (`hparams.causal_attn`) or carries a classifier head (`cls`/`cls_out`) without a vocabulary output head (`output == nullptr`) before allocating a context or constructing batches.

## Files touched

- `include/llama.h`
- `src/llama-model.cpp`

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Compiled in full CPU build (`-DGGML_METAL=OFF -DLLAMA_BUILD_SERVER=ON`).

## Risk

Very low. Pure null-safe read-only getters returning `bool` over existing `llama_model` fields.
