# PR 08: ggml-metal: convolve a decode's rows in full threadgroups

## Summary

Dispatch `kernel_ssm_conv_f32_f32` and `kernel_ssm_conv_f32_f32_4` in threadgroups of up to 256 threads along the row dimension (`ir`), bounds-checking `ir >= args.ne01`, instead of dispatching one 1-thread threadgroup per row/token/sequence.

## Why

- A decode `ssm_conv` previously dispatched `(ne01, ne1, ne02)` threadgroups of size `(1, 1, 1)` — e.g. 131,072 single-thread threadgroups per layer for `qwen35` at 16 sequences, each performing a single four-tap dot product.
- Measuring `qwen35` 16-sequence decode on M3 Ultra with the conv path removed saved 5.1 ms off a 22.8 ms step (vs 0.8 ms on GB10 CUDA, where the kernel already packs 128 rows per block).
- Packing up to 256 rows per threadgroup reduces threadgroup dispatch overhead and improves memory coalescing across neighbouring rows.

## Files touched

- `ggml/src/ggml-metal/ggml-metal-ops.cpp` (`ggml_metal_op_ssm_conv`)
- `ggml/src/ggml-metal/kernels/ssm.metal` (`kernel_ssm_conv_f32_f32`, `kernel_ssm_conv_f32_f32_4`)
- `tests/test-backend-ops.cpp` (adds partial-threadgroup decode eval case `{4, 1000, 3, 1}` and 16-sequence perf case `{4, 8192, 16, 1}`)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Note: Metal kernel execution requires `-DGGML_METAL=ON` on macOS; `test-backend-ops.cpp` and `ggml-metal` hunks checked against `918fe468d`.

## Risk

Low. Adds an explicit `if (ir >= args.ne01) return;` guard and caps `nth` with `ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)`.
