# PR 04: ggml-metal: let GGML_METAL_CAPTURE_DIR choose where a capture is written

## Summary

Allow the `GGML_METAL_CAPTURE_DIR` environment variable to override the hardcoded `/tmp` directory used when writing `perf-metal-<pid>.gputrace` captures in `ggml_metal_graph_compute()`.

## Why

- Metal GPU captures embed every buffer referenced by the compute graph, including model weights.
- Traces for large models (for example, 30B+ parameters) reach tens of gigabytes, which frequently exceeds `/tmp` capacity (or tmpfs limits).
- Falling back to `/tmp` when `GGML_METAL_CAPTURE_DIR` is unset or empty preserves existing behaviour.

## Files touched

- `ggml/src/ggml-metal/ggml-metal-context.m` (`ggml_metal_graph_compute`)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Note: Metal `.m` compilation requires macOS with `-DGGML_METAL=ON`; verified by patch check and code inspection against `918fe468d`.

## Risk

Very low. Single `getenv("GGML_METAL_CAPTURE_DIR")` check guarded behind `ctx->capture_started` when capture mode is explicitly enabled.
