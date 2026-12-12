# PR 03: ggml-cuda: retain fatal diagnostics in abort message

## Summary

Include `msg`, device index, function name, source file/line, and failing CUDA statement in the `GGML_ABORT(...)` format string inside `ggml_cuda_error()`.

## Why

- Callers or host runtimes can temporarily suppress or filter `GGML_LOG_ERROR` callbacks during device discovery.
- When `ggml_cuda_error()` aborts via `GGML_ABORT("CUDA error")`, the generic abort string loses the underlying CUDA error string and call-site location if log callbacks were filtered.
- Passing the full diagnostic directly to `GGML_ABORT()` preserves the failure cause in crash logs and abort handlers.

## Files touched

- `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_error`)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Note: CUDA compilation requires an NVIDIA CUDA toolkit host; verified by inspection against `ggml_cuda_error(stmt, func, file, line, msg)` in `918fe468d`.

## Risk

Very low. Formats existing parameters already logged on the three lines immediately preceding `GGML_ABORT()`.
