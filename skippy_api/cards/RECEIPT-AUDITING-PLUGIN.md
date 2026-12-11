# DESIGN & REFACTOR CARD — Uniform Receipt Auditing Plugin (`DigestExecutor` + `BackendNumericContract` + `ReceiptTap`)

*Spawned during Wave R4 (`feat/skippy-api-r1-r2`, audited against `ms/0025` + open PR #345 Metal + open PR #343 ROCm + `origin/metal-digest-nopatch` `c3b5fdf4`). Companion to `cards/LLAMA-UPGRADE-PATH.md` and `cards/KEEP-INTERNAL-REDUCTION.md`.*

## Strategic Decision (Locked In)

- **Let the authors land PR #345 (Metal) and PR #343 (ROCm) first**, then use their measured rounding profiles and hardware findings to build a backend-agnostic **Receipt Auditing Plugin** that eliminates all `ggml` BLAKE3 digest kernel patches (`0` lines in `ggml-metal` and `ggml-cuda`) and replaces receipt-specific compute `#ifdef`s with clean upstreamable `GGML_PREC_F32` fixes.
- Iterate on this design and settle Metal/ROCm digest choices via interleaved A/B benchmarks before removing the kernel patches.

## Root-Cause Audit of Current Kernel Touches

1. **On-GPU BLAKE3 Digest Kernels (`ms/0025` `receipt-digest.cu` + PR #345 `0029` `receipt_digest.metal`):**
   - Exist solely for ~270x bandwidth reduction (`0.8 MiB/tok` raw values vs `~3 KiB/tok` 32-byte digests for an 18-layer `Qwen3-4B` stage) and pipelining.
   - **Apple Silicon (Metal UMA):** PR #345 touches **zero** compute/matmul/attention kernels; its only `ggml` patch is 950 LOC of Metal BLAKE3. The `-11.3%` to `-15.8%` CPU baseline penalty in PR #345 was caused by a bug in `receipts_readback.cpp:1015` (allocating ~2.5 GiB `copy.pageable`, synchronously stalling the decode thread, and single-threaded `memcpy` + hashing), **not** CPU BLAKE3 speed. `origin/metal-digest-nopatch` (`c3b5fdf4`) proved Metal BLAKE3 moves cleanly out of `ggml-metal` via `MTLResourceStorageModeShared` no-copy wrapping, **but** regresses by introducing a synchronous `ggml_backend_synchronize` + `[cmd waitUntilCompleted]` + global `g_lock` on the decode thread.
   - **Discrete GPUs (CUDA / ROCm / Vulkan):** PCIe async DMA + CPU BLAKE3 fails serving budgets at scale (`+13%` prefill on RTX 5090 PCIe 5.0 x16, `+27%` on RTX 5060 Ti PCIe 4.0 x4). Hashing must stay on GPU, **but out of `ggml`** (compiled in `skippy_api` behind a 3-line backend stream getter + `ggml_backend_event_t`).
2. **Compute Kernel Precision & Rounding Overrides (PR #343 ROCm `0029`/`0030`):**
   - **Two real upstream `llama.cpp` correctness bugs:** AMD `fattn-mma-f16.cuh` and `fattn-tile.cuh` silently ignore `ggml_prec_get_acc(dst) == GGML_PREC_F32`, and RDNA3 `v_wmma_*` has 1-ULP `0.0 * stale_V` sensitivity across concurrent lanes (`155/160 -> 160/160` honest turns). This is an upstreamable `GGML_PREC_F32` correctness fix, not a receipt-specific hack.
   - **`-44.0%` `Q4_K_M` prefill cliff (`1,108 -> 620 tok/s` on `gfx1151`):** Caused by `mmq.cu:495` routing `Q6_K` at `ne11 > 256` from MMQ to `hipblasSgemm(F32)`. Keeping `Q6_K` on MMQ (`Q8MulF32`, int32 + F32 scales) when `GGML_PREC_F32` is requested fixes the cliff cleanly and is upstreamable.
3. **Mid-Graph Capture (`ms/0025`):**
   - `ggml_backend_sched_eval_callback` **cannot** replace serving capture because `ggml-backend.cpp:2420-2450` splits the graph and calls `ggml_backend_synchronize` on every callback node (~70 stalls/token). Serving needs only `ggml_set_output(t)` + one post-ubatch observer; `eval_callback` belongs strictly to offline `replay_anchored` / `eval_glue` / `eval_region`.

---

## Three-Seam Uniform Auditing API

1. **Seam 1 — `ReceiptTap` (Graph Observation):**
   - Generic `GraphExecutionObserver` on `llama_context` (`on_graph_built`, `on_reserve_graph`, `on_ubatch_computed`) + `MemoryLifecycleObserver` / `CellPlacementConstraint` on `llama_kv_cache`.
   - Offline replay/glue uses `ggml_backend_sched_set_eval_callback` strictly inside `ScratchReplayContext`.
2. **Seam 2 — `DigestExecutor` (Pluggable Commitment Engine Outside `llama.cpp`):**
   - Move-only typed C++23 strategy interface consuming `skippy::ReceiptDigestPlan`:
     - `CpuZeroCopyUma` (Apple Silicon UMA & coherent APUs): fused NEON/AVX-512 `F16/BF16 -> F32` + `-0.0f -> +0.0f` + `blake3` directly over `MTLResourceStorageModeShared` (`0 B` staging, `0` GPU shader LOC; optionally paired with 2-buffer `sched` workspace ping-pong for async overlap).
     - `OutOfTreeGpuStream` (CUDA / HIP, optional Metal): lives in `skippy_api/src/platform/{cuda,hip,metal}/` (not `.deps/llama.cpp`), synchronised via `ggml_backend_event_t` + a 3-line backend stream/queue getter (`MTLSharedEvent` on Metal — zero decode-thread `waitUntilCompleted`).
     - `AsyncDmaCpu`: debug / host-memory fallback only; rejected by `BackendNumericContract` when D2H exceeds PCIe budget.
3. **Seam 3 — `BackendNumericContract` (Fail-Closed Precision, Rounding & Qualification Policy):**
   - Shared between `skippy_api` (node startup) and `crates/skippy-receipts` (`coverage::unauditable`), declaring `matmul_precision`, `attention_precision`, `requires_masked_v_invariance`, `activation_profiles`, `head_profiles`, `cache_types_allowed`, and `forbidden_env_overrides`.
   - **Load-time 2-token synthetic micro-probe:** Before advertising `receipts = true`, verify (a) `GGML_PREC_F32` matmuls at `ne11 = 300` against the declared profiles (`< 1e-4`), and (b) masked `GGML_OP_FLASH_ATTN_EXT` with `GGML_PREC_F32` & injected `NaN`/large `V` in masked slots for both F32-acc tolerance and **bit-exact invariance**. Fail closed on any driver/OS/backend drift.
   - **Binding seal:** Embed the qualified `(GPU, OS, env)` contract ID into signed `TurnBinding` instead of matching `"MTL0"` / `"ROCm0"` string prefixes.

---

## Benchmarks Required Before Deleting Kernel Patches

1. **Apple Silicon M6 (`Qwen3-4B-Q4_K_M` & `Q8_0`, 1K/2K prefill + 192-tok decode, interleaved A/B):**
   - Arm 0: Receipts off.
   - Arm 1: `CpuZeroCopyUma` (fused NEON `F16->F32` + `-0.0f` + 8-thread `blake3` over shared UMA).
   - Arm 2: `OutOfTreeMetalDigest` (`c3b5fdf4` refactored with async `MTLSharedEvent`, no decode-thread stall, no global mutex).
   - **Gate:** If `CpuZeroCopyUma` holds prefill `<= 5%` and decode `<= 2%` with `0 MB` extra RSS, drop Metal GPU BLAKE3 completely; otherwise ship `OutOfTreeMetalDigest` out-of-tree.
2. **ROCm `gfx1151` (`Qwen3-4B-Q4_K_M`, interleaved A/B):**
   - Test `Q6_K` staying on MMQ (`ne11 > 256` under `GGML_PREC_F32`) + upstreamable `fattn` `GGML_PREC_F32` fix: confirm prefill recovers from `-44.0%` to `< 10%` while passing `160/160` audits.
