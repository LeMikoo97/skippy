# PR 05: ggml-cuda: initialise devices without optional NVML headers

## Summary

Guard `<nvml.h>` inclusion, dynamic `nvml.dll`/`libnvidia-ml.so.1` symbol loading, and NVML brand queries in `ggml_cuda_init()` behind `#if __has_include(<nvml.h>)` (`GGML_CUDA_HAS_NVML`).

## Why

- Some CUDA toolkit distributions (notably SBSA / minimal container SDKs) omit `<nvml.h>` even when the CUDA runtime headers and compiler are installed.
- `ggml-cuda.cu` only uses NVML to query `nvmlDeviceGetBrand` for selecting `prefer_fp32_acc` on fast-BF16 hardware, and already falls back to `false` when NVML cannot be loaded at runtime (with `GGML_CUDA_CC_GB10` handled before the NVML check).
- Guarding NVML with `__has_include(<nvml.h>)` unblocks builds without `<nvml.h>` while keeping identical runtime fallback behaviour.

## Files touched

- `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_init` and top-level includes)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz (and stacks cleanly on PR 03).
- Note: CUDA compilation requires an NVIDIA CUDA toolkit host; verified by patch check and inspection against `918fe468d`.

## Risk

Low. Behaviour is unchanged whenever `<nvml.h>` is present; when absent, `should_use_fp32_acc` matches the existing `!nvml_initialized` fallback path.
