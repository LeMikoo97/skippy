# REDUCTION CARD — Minimising `KEEP-LLAMA-INTERNAL` & Post-Wave-R4 Patches (Wave R5)

*Spawned during Wave R4 (`feat/skippy-api-r1-r2`, audited at `decf9a0a`). Companion to `cards/LLAMA-UPGRADE-PATH.md`, `cards/MODEL-PLUGIN-SPI.md`, and `UPSTREAM.md`. Exhaustively classifies every patch remaining in `llama_cpp/patches/` after Wave R4 retires `include/skippy/*` and `src/skippy/*`, and orders Wave R5 reduction cards without silently trading away performance, memory efficiency, security, or stability.*

## Source-of-Truth Discrepancies Caught at `decf9a0a`

1. **`RETIREMENT.md` summary table vs row tags (`RETIREMENT.md:9-15` vs `38-149`):** Summary says `19 RETIRE-FULL + 35 RETIRE-HOST-HALF + 48 KEEP-LLAMA-INTERNAL + 5 UPSTREAM-FIX = 107` (`88` remaining), while row tags sum to `17 RETIRE-FULL + 32 RETIRE-HOST-HALF + 53 KEEP-LLAMA-INTERNAL + 5 UPSTREAM-FIX = 107` (`90` remaining — `0005`, `0022`, `0024`, `0032`, `0067`, `ms/0009` were switched in rows during R4-3B-D without updating lines 9–15).
2. **`ms/0009` (`KEEP-LLAMA-INTERNAL` at `RETIREMENT.md:133`) is `RETIRE-FULL`:** Touches only `include/skippy/{common,sampling}.h` and `src/skippy/sampling{,_internal}.{h,cpp}` (`+15/-1`); deletes cleanly with Wave R4 Slice 3C-2.
3. **`0015` and `ms/0016` (`RETIRE-HOST-HALF`) empty out to `0` non-`skippy` lines** once Wave R4 retires `src/skippy/*` (`ms/0016` only deletes `llama_model_init_from_user_with_selection` added by `0003`/`0005`).
4. **`0053` (`RETIRE-FULL` at `RETIREMENT.md:90`) is `KEEP-LLAMA-INTERNAL` / `llama-state`:** Patches `src/llama-state.cpp (+33/-1)` (`cache: restore composite attention occupancy reporting`) with `0` `skippy` hunks. **Do not delete `0053`** without folding it into `llama-state.cpp`.

---

## Bottom-Line Reduction Math

Covering all **91** distinct non-`RETIRE-FULL` diffs (`53` KEEP + `5` UPSTREAM + `32` RHH + `0053`) plus **`81` `generated/*.patch` shards**:

| Stage | Hand-Maintained Patches | `generated/*.patch` | Notes |
|---|---:|---:|---|
| **Post-R4 baseline** (effective non-empty) | **88** *(91 raw minus `0015`, `ms/0009`, `ms/0016`)* | **81** | Zero `include/skippy/*`, `src/skippy/*`, or `skippy_*` bindings |
| **Wave R5-A: Movable out now (0 perf cost)** | **79** (`-12` raw / `-9` net) | **81** | Evict test-only (`0018`, `0029`, `0044`, `0057`, `0061`), `0056` chat bridge, `0076` unused `common/sampling`, `ms/0008` Whisper CMake, `ms/0005` `tools/laya` (`0` `llama_*` calls); shrink `0005` by ~1,700 LOC |
| **Wave R5-B: High-likelihood upstream PRs** | **65–69** | **81** | 8 trivial fixes + 5 upstream-model/chat/sched fixes + 3 thin C accessors |
| **Wave R5-C: Subsystem consolidation (`R5-5` — Done)** | **41** (`20` core + `21` `ms`) | **81** | Squashed 66 core patches (`0001`–`0066`) into **20** patches (**9** atomic subsystem patches `S1a`, `S1b`, `S2`, `S3a`, `S3b`, `S4`, `S5a`, `S5b`, `S5c` + **11** standalone patches), byte-identical `.deps/llama.cpp` `HEAD^{tree}` (`8c8856212c43c7a515c40812609e8052b5c21510`) |
| **Irreducible floor WITH stage-slicing + custom models** | **~11–13** | **81** | After Medium PRs upstream (KV chunking/reclaim, Metal row-list FA, `ssm_conv_update`, mixed ubatch) |
| **Irreducible floor WITHOUT stage-slicing & custom models** | **3–7** | **0** | Drops `S1`, all `81` generated shards, `CMAKE_DISABLE_PRECOMPILE_HEADERS`, and custom model patches; leaves `llama-state`/KV-page, CacheGen GPU, Receipts (+ optional timing/GDN/KV-pool if un-upstreamed) |

---

## Exhaustive Disposition Summary

### Core `KEEP-LLAMA-INTERNAL` (39) + `UPSTREAM-FIX` (5)
- **Movable out now (`6`):**
  - `0018` (`test-graph-contract-fixture.h` / MiMo2 synthetic fixture — move/drop with `0006`)
  - `0029` (`tests/test-flash-attn-rows-perf.cpp` — 100% public `ggml.h`/`ggml-backend.h`, move to `skippy_api/benchmarks/`)
  - `0044` (`test-skippy-kv-page-export.cpp` — move coverage to `skippy_api/tests/state_llama_test.cpp`)
  - `0056` (`common/stage-chat.cpp` + `test-skippy-chat.cpp` + 12-line `common_chat_tool_choice_parse_oaicompat` overload)
  - `0057` (2-line fix in `test-skippy-cachegen-import.cpp` — move to `skippy_api/tests/state_llama_test.cpp`)
  - `0061` (1-line fix in `test-skippy-recurrent-state-roundtrip.cpp` — move to `skippy_api/tests/state_llama_test.cpp`)
- **High-likelihood upstream PRs (`9` + `0005` hunks):**
  - `UPSTREAM-FIX` (`5`): `0009` (server RNG), `0011` (literal grammar triggers), `0048` (headerless NVML CUDA init), `0062` (Vulkan `BINARY_DIR`), `0065` (`top_p` 4x prefix growth).
  - `KEEP` (`4`): `0017` (CUDA abort diagnostics), `0028` (`GGML_METAL_CAPTURE_DIR`), `0051` (LoRA primal input), `0078` (Metal full-threadgroup SSM decode rows).
  - `0005` split: retire ~1,700 LOC `common/` residue in Wave R4; upstream `ggml_backend_sched_split_graph` dynamic sizing, `common/chat*` parser fixes, and `mtmd` `power_floor`/non-causal fixes; keep `CMAKE_DISABLE_PRECOMPILE_HEADERS` (`S1a`) and CacheGen CUDA/Metal (`S2c`).
- **Subsystem consolidation & Medium/Low upstream PRs (`28`):**
  - `S1` Stage-slicing (`0003` — upstream `llama_model_load_from_parts` separately, `0016`).
  - `S2c` CacheGen (`0052`, `0005` CacheGen kernels).
  - `S3a` KV pool chunking/lazy zeroing/reclaim (`0026`, `0033` — upstream `ggml_backend_buffer_has_memset` High, `0034`, `0036`, `0039` — Medium upstream PR 4a).
  - `S3b` Metal row-list FA (`0025`, `0027`, `0030`, `0031`, `0038`, `0040` — Medium upstream PR 4b).
  - `S4a`/`S4b` Tracing & GPU timing (`0022`, `0024` — inline into `llama-kv-cache.cpp`/`llama-trace.cpp`, `0032`, `0045`, `0060`, `0066`, `0067` — Low-Medium upstream PR 6a).
  - `S5b` GDN snapshots (`0071`, `0072`, `0073` — Low-Medium upstream PR 6b).
  - `S5c` Fused `ggml_ssm_conv_update` (`0078`, `0079`, `0080`, `0081`, `0082` — Medium upstream PR 5a).

### `model_support` `KEEP-LLAMA-INTERNAL` (14)
- **Retire empty (`1`):** `ms/0009` (100% `include/skippy/*` + `src/skippy/*`).
- **High-likelihood upstream PRs (`4`):** `ms/0006` + `ms/0022` (`muse-glimmer` parser), `ms/0019` (`minimax-m3` indexer), `ms/0023` (`granite-switch` + `minimax-m3` hunks; `granite-swa` -> `S1a`).
- **Stage-slicing hooks on upstream models (`4` -> `S1b`):** `ms/0002` (`kimi-k3`), `ms/0012` (`metis16`), `ms/0017` (`dflash`/`inkling2`/`zonos3` etc.), `ms/0018` (`gemma4` shared KV pruning).
- **Custom/proprietary models & extensions (`5` -> `S6`):** `ms/0003` (`diffusion-gemma`), `ms/0007` (`qwen3-moe` native MTP — Medium upstream), `ms/0015` + `ms/0021` (`dspine` drafter), `ms/0020` (`inkling` parser, pairs with `ms/0001`).

### Shrunk `RETIRE-HOST-HALF` Halves (32 + `0053`)
- **Empty / droppable (`3`):** `0015` (empty), `ms/0016` (empty/fold into `S1a`), `0076` (unused `common/sampling` — upstream or drop).
- **Movable out now (`2`):**
  - `ms/0008` (`whisper.cpp` CMake `WHOLE_ARCHIVE` into `libllama` — build `libwhisper.{dylib,so}` / `whisper.dll` against `libggml` out-of-tree in `scripts/build-llama.sh` + `package-native-runtime.sh`, 0 perf cost).
  - `ms/0005` (`tools/laya/*` calls **0** `llama_*` symbols — pure `ggml`/`gguf`; move into `skippy_api` as `skippy_laya`, leaving at most ~60 lines if `llama-quantize` needs `LLM_ARCH_LAYA`).
- **High-likelihood upstream accessors (`2`):** `0010` (`llama_model_has_{causal_attn,classifier_head}`), `ms/0011` (`llama_batch_ext_set_decision_order`, upstream #29831).
- **Subsystem consolidation (`26`):** `S1` (`0004`, `0035`, `0055`, `0058`, `0059`, `0063`, `ms/0010`), `S2a` (`0001`, `0002`, `0014`, `0023`, `0050`), `S2b` (`0020`, `0053`, `0064`, `0070`), `S2d` (`ms/0025`), `S3a` (`0046`), `S5a` (`0068` Medium upstream, `0069`, `0074`, `0075`, `0077`), `S6` (`ms/0001`, `ms/0004`, `ms/0014`).

---

## Ordered Wave R5 Reduction Cards

1. **`R5-0` — Reconcile `RETIREMENT.md` & Finish Post-R4 Dead Patch Deletion:** Fix `RETIREMENT.md` summary vs rows, reclassify `0053` -> `KEEP-LLAMA-INTERNAL`, delete `0015`, `ms/0009`, `ms/0016` once Wave R4 finishes.
2. **`R5-1` — Evict Test-Only & Chat-Bridge Patches (`0018`, `0029`, `0044`, `0056`, `0057`, `0061`, `0005` `common/` residue, decide `0076`):** Move `test-flash-attn-rows-perf.cpp` to `skippy_api/benchmarks/` and state/CacheGen/recurrent/chat tests to `skippy_api/tests/`.
3. **`R5-2` — Externalise `whisper.cpp` Dynamic Bundling (`ms/0008` — Done):** Deleted `ms/0008`; `scripts/build-llama.sh` builds `whisper` out-of-tree against the built `ggml` targets and `scripts/package-native-runtime.sh` packages sibling `libwhisper.{dylib,so}` / `whisper.dll` beside `libllama`, preserving single `ggml` and 0 perf cost.
4. **`R5-3` — Externalise `tools/laya` & `diffusion-gemma` to `ggml`-Direct (`ms/0005`, `ms/0003`/`0004`):** **`R5-3a` done**: extracted `tools/laya/laya.{h,cpp}` (and removed `llama-laya-cli`) out of `llama.cpp` into `skippy_api/src/laya/` (`skippy_laya`, linked directly against `ggml` with `0` `llama_*` calls) and pure-C POD `skippy_api/include/laya_c.h` (`A3`), shrinking `ms/0005` strictly to the minimal `LLM_ARCH_LAYA` enum/quant mapping (`~2,200` LOC removed). `diffusion-gemma` (`ms/0003`/`0004`, `create_memory() == nullptr`) remains for `R5-3b`. *(Decision A3: do NOT delete `dspine`/`metis16`/`kimi-k3` or other model patches — retain them pending plugin layering and team Slack sign-off.)*
5. **`R5-4` — Submit Batch 1–3 High-Likelihood Upstream PRs (`11` staged + `4` excluded — Staged):** Staged and CPU-verified in [`skippy_api/upstream-prs/`](../upstream-prs/) and tracked in [`UPSTREAM.md`](../UPSTREAM.md#wave-r5-4-staged-upstream-pr-queue) (record PR URLs on submit).
6. **`R5-5` — Squash & Organise Remaining Fork Patches by Subsystem (`66 -> 20` core patches; `87 -> 41` total — Done):** Collapsed 55 incremental core patches into 9 atomic subsystem patches (`S1a` -> `0001`, `S1b` -> `0013`, `S2` -> `0011`, `S3a` -> `0009`, `S3b` -> `0010`, `S4` -> `0007`, `S5a` -> `0016`, `S5b` -> `0017`, `S5c` -> `0019`) alongside the 11 standalone upstream/SPI patches (`0002` ex-`0007`, `0003` ex-`0009`, `0004` ex-`0012`, `0005` ex-`0020`, `0006` ex-`0034`, `0008` ex-`0031`, `0012` ex-`0037`, `0014` ex-`0046`, `0015` ex-`0049`, `0018` ex-`0061`, `0020` ex-`0066`), verified with `just llama-prepare` (0 fuzz / 0 3-way across all core patches) and byte-identical `.deps/llama.cpp` `HEAD^{tree}` (`8c8856212c43c7a515c40812609e8052b5c21510`). Exact old->new mapping recorded in [`RETIREMENT.md`](../RETIREMENT.md#core-subsystem-squash-r5-5-66---20-core-patches).
7. **`R5-6` — Submit Batch 4–5 Medium-Likelihood Upstream PRs:** KV chunking/reclaim (`S3a`), Metal row-list FA (`S3b`), `ggml_ssm_conv_update` (`S5c`), and mixed prefill+decode ubatch (`0016`, `S5a`), backed by `skippy_api/benchmarks/flash_attn_rows_perf.cpp` and `test-skippy-kv-release-compact` A/B numbers.
