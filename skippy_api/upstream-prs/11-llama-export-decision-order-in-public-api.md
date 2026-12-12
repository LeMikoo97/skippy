# PR 11: llama: expose llama_decision_order and llama_batch_ext_set_decision_order in llama.h

## Summary

Move `enum llama_decision_order` and `LLAMA_API bool llama_batch_ext_set_decision_order(...)` from the staging header `src/llama-ext.h` into the `extern "C"` public API section of `include/llama.h`.

## Why

- `struct llama_batch_ext` and its builder setters (`llama_batch_ext_add`, `llama_batch_ext_set_pos`, `llama_batch_ext_set_output_embd`, etc.) are already declared in `include/llama.h`.
- `enum llama_decision_order` and `llama_batch_ext_set_decision_order` (introduced for Clef / `vllm-decision2` in upstream PR #29831) are implemented in `src/llama-batch.cpp` as plain C symbols, but remained in `src/llama-ext.h`, preventing pure-C / external FFI consumers of `include/llama.h` from driving decision-head batches without including internal C++ headers.

## Upstream PR #29831 Status

- Upstream PR `ggml-org/llama.cpp#29831` already merged `enum llama_decision_order`, `llama_batch_ext_set_decision_order()`, and `clef`/`vllm-decision2` support into `918fe468d`, placing the declarations in `src/llama-ext.h` (`tools/server/server-decision.cpp` includes `src/llama-ext.h`).
- This PR is a header-promotion follow-up moving only the `llama_decision_order` enum and `llama_batch_ext_set_decision_order()` declaration to `include/llama.h`.

## Files touched

- `include/llama.h`
- `src/llama-ext.h`

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Compiled in full CPU build (`-DGGML_METAL=OFF -DLLAMA_BUILD_SERVER=ON`), including `tools/server/server-decision.cpp`.

## Risk

Moderate (policy, not technical). Upstream `skills/code-review/SKILL.md` notes that experimental APIs stay in `src/llama-ext.h` until stabilised. Upstream maintainers may prefer keeping `llama_decision_order` in `src/llama-ext.h` until the broader `llama_batch_ext` / decision-head API is finalised.
