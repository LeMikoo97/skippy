# Upstream opportunities

The ledger for work that belongs in llama.cpp rather than in this façade.
"Never modify llama.cpp from here" (AGENTS.md) means discoveries need a home
that survives the PR that found them — this is that home. The patch queue
(`llama_cpp/patches`) is where an upstream-shaped change lands once it
is accepted into our runtime; this file tracks everything before that.

Rules:

- Append an entry when you flag something upstream-shaped while porting,
  benchmarking, or fuzzing. Record the *evidence* (missing symbol, measured
  cost, sanitizer trace), not just the wish.
- Cross-reference the `benchmarks/cases.txt` row when one exists
  (`blocked-upstream` acceptance).
- Update Status when something is filed, fixed upstream, or folded into the
  patch queue. Do not delete entries — closed entries are the record of what
  we already asked for.
- When a finding is security-shaped, say plainly what was proven versus what
  is suspected, and keep the repro bytes or the method.

## Verified findings against the pinned upstream

### gguf.cpp validates tensor dimensions by overflowing them first

Status: **live in our pin** (llama.cpp `7c1b680d5`, build `b11313`) — known
upstream as CVE-2026-33298 / GHSA-96jg-mvhq-q7q7, with the gguf-layer residue
tracked in ggml-org/llama.cpp#27203.

What was proven by execution (2026-10-19 sweep, method below):

- `gguf_init_from_reader` (`ggml/src/gguf.cpp` ~line 701) guards tensor
  representability with `ggml_nelements(...) > 0 && (INT64_MAX/ne[1] <= ne[0]
  || ...)`. `ggml_nelements` (`ggml.c:1289`) multiplies all four dims as
  `int64_t` — signed overflow, UB, and it happens *inside* the check that is
  supposed to catch it.
- Dims `{2^32, 2^32, 2^16, 2^16}` (product 2^96) wrap to 0: the `> 0`
  precondition is false, the whole guard is skipped, and the file **parses**,
  yielding a tensor that claims ~7.9e21 GiB of F32 data with zero-length
  computed strides. UBSan fires at `ggml.c:1289` on the way in.
- The model-load path is protected by a second layer
  (`llama_model_loader::get_tensor` compares file dims against
  architecture-expected shapes), which is presumably why the advisory scopes
  the residual to consumers of raw `gguf_init_from_file`.

Our side: `read_tensors` rejects extents past `INT64_MAX` and extent products
that wrap (`tests/inventory_parser_test.cpp`,
`RejectsDimensionsWhoseProductWrapsToZero`), so the planner never sees the
shape. Action item: when the pin moves, re-run the sweep below and confirm the
gguf layer rejects the wrap corpus; if it still parses, keep our guard and
consider re-reporting to ggml-org/llama.cpp#27203 with the wrap-to-zero repro.

## API gaps that force façade-side duplication

### No public accessor for tensor source locations

The inventory parser (`include/llama/model_inventory.h`) exists because
`skippy_stage_planner_create_v1` needs an exact tensor closure — names,
absolute file offsets, stored lengths — *before* any model exists, and the
public C ABI exposes none of it (`tensor_source_locations` is internal to the
loader). A `skippy_model_tensor_source_locations_v1`-shaped entry point (or
equivalent public gguf accessors that survive the loader boundary) would let
`model_inventory.cpp` shrink to a thin call and retire our parser, its caps,
and its fuzz corpus for planning purposes.

Evidence: the parser is ~200 lines of untrusted-input handling with its own
defect history (uncapped reserves, unbounded array recursion, missing stream
checks — all fixed, all ASan-covered). The planner probe is the only witness
that file-derived values match native expectations.

Status: open. Blocked-upstream in spirit; no manifest row because no
benchmark case exists for "parse the header" in isolation.

### No prepared activation-export token (patch 0009 native half)

`PreparedExport` removes our per-hop allocation and descriptor rebuild, but
llama still maps parts internally per hop. Closing the last gap needs an ABI
entry point (`skippy_session_prepare_export_token_v1`-shaped) plus per-family
work in the patch queue.

Manifest: `benchmarks/cases.txt` row `0009 B stage_boundary blocked-upstream`.

### No owned request recipe for encoder stages (patch 0003)

BERT's `attention.mask.0` has no way to be staged as an owned request input,
so encoder models cannot take the two-stage path yet.

Manifest: row `0003 B stage_open_encoder blocked-upstream`.

## Performance worth asking llama for

### Chain-validation scope must match before timing

The facade benchmark validates a local vector of materialized plans; it does
not exercise `PlanStore`. Native validation additionally re-derives guarded
profile identity and checks semantic snapshots, live graph/tensor pointers and
state effects. The facade's metadata check has fewer obligations, so their
timings do not establish an optimization or a cache benefit. The success-polarity
fix makes both valid-fixture setup calls succeed, but cannot establish equivalent
rejection semantics. Align the obligations or prove an immutable validated-token
contract before attaching a timing verdict.

Manifest: class A row `stage_validate`, pending equivalent validation scope.

### Per-decode fixed cost in the Metal path

~0.83 ms of fixed dispatch overhead per decode call regardless of work size.
Seen in the stage-chain profiling; removal needs backend-internal batching of
the dispatch, not façade work.

### Small matrices under-fill the GPU

384-wide matrices reach ~20–29 % of peak on a 40-core GPU. An embedding/rerank
workload is permanently narrow; worth an upstream look at narrow-matrix tiling
on Metal.

### Linux vector `exp` follow-up for `logit_math`

Moved to `cards/PLATFORM.md` (issue 2): the non-Apple `logit_tile` backend is
façade platform work behind `src/platform/logit_tile.h`, not a request to
llama.cpp.

## Hardening observations (non-vulnerabilities)

- **O(n²) duplicate detection** in `gguf.cpp`: duplicate KV keys and duplicate
  tensor names are checked with an inner loop over all previous entries. Counts
  are bounded only by file size, so a metadata-heavy GGUF of a few hundred MB
  costs billions of string comparisons — quadratic CPU from untrusted input,
  not memory unsafety. A hash set fixes the class.
- **No in-tree fuzz corpus for `gguf_init_from_file`** that we could find. Ours
  (below) is cheap to regenerate and caught a live CVE class on first contact.

## Verification log

2026-10-19, pin `7c1b680d5` (b11313), out-of-tree build in `/tmp` so the
checkout stays clean:

```bash
cmake -S .deps/llama.cpp -B /tmp/llama-gguf-asan \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -g' \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -g'
cmake --build /tmp/llama-gguf-asan --target ggml -j8
```

Driver: one `gguf_init_from_file` per file, `no_alloc = true`, free on
success, report parsed/rejected; any ASan/UBSan report is the finding.
Corpus (95 files, generator kept in /tmp/gguf-fuzz): every-byte truncations of
a valid one-tensor GGUF, implausible string/array/tensor/metadata counts,
unknown metadata and tensor types, 64-deep array nesting, duplicate names and
keys, negative and zero dims, hostile alignment values, and the wrap-to-zero
dim products above.

Result: zero crashes, zero ASan reports, all cases rejected with diagnostics
except the wrap-to-zero family — which parses and trips UBSan at
`ggml.c:1289` (the entry above). Data-section truncations (metadata complete)
legitimately parse because `no_alloc` never reads data.

## Wave R5-4 Staged Upstream PR Queue

Target upstream base: ggml-org/llama.cpp `918fe468dbaae80bcdaf975c1b368023f2578ead` (`b12843`).
All staged patches and briefs live under `skippy_api/upstream-prs/`, contain zero Skippy-internal symbols (`skippy_*`, `llama_trace_*`, `llama-stage`) or AI commit trailers, apply cleanly onto `918fe468d` (`git apply --check` with 0 fuzz / 0 3-way), and apply cleanly together as a stack.

### Staged PRs (11)

| # | Staged Patch & Brief | Source Patch | Upstream Files | Apply & Compile Proof | Readiness |
|---|---|---|---|---|---|
| 01 | [`01-server-secure-rng-for-generated-ids.patch`](upstream-prs/01-server-secure-rng-for-generated-ids.patch) ([brief](upstream-prs/01-server-secure-rng-for-generated-ids.md)) | `0002-server-use-a-secure-RNG-for-generated-IDs.patch` | `tools/server/server-common.cpp` | Clean apply + CPU server build (`llama-server`) | Ready |
| 02 | [`02-grammar-match-literal-lazy-triggers-without-regex.patch`](upstream-prs/02-grammar-match-literal-lazy-triggers-without-regex.patch) ([brief](upstream-prs/02-grammar-match-literal-lazy-triggers-without-regex.md)) | `0003-grammar-match-literal-lazy-triggers-without-regex.patch` | `src/llama-grammar.cpp`, `tests/CMakeLists.txt`, `tests/test-grammar-trigger-patterns.cpp` | Clean apply + CPU build + `test-grammar-trigger-patterns` passed | Ready |
| 03 | [`03-ggml-cuda-retain-fatal-diagnostics.patch`](upstream-prs/03-ggml-cuda-retain-fatal-diagnostics.patch) ([brief](upstream-prs/03-ggml-cuda-retain-fatal-diagnostics.md)) | `0004-skippy-retain-fatal-CUDA-diagnostics-during-quiet-de.patch` | `ggml/src/ggml-cuda/ggml-cuda.cu` | Clean apply onto `918fe468d` (CUDA host build not run on macOS) | Ready (run CUDA CI on submit) |
| 04 | [`04-ggml-metal-capture-dir.patch`](upstream-prs/04-ggml-metal-capture-dir.patch) ([brief](upstream-prs/04-ggml-metal-capture-dir.md)) | `0005-ggml-metal-let-GGML_METAL_CAPTURE_DIR-choose-where-a.patch` | `ggml/src/ggml-metal/ggml-metal-context.m` | Clean apply onto `918fe468d` (CPU check ran with `-DGGML_METAL=OFF`) | Ready (run Metal build on submit) |
| 05 | [`05-ggml-cuda-init-without-optional-nvml-headers.patch`](upstream-prs/05-ggml-cuda-init-without-optional-nvml-headers.patch) ([brief](upstream-prs/05-ggml-cuda-init-without-optional-nvml-headers.md)) | `0006-cuda-retain-device-initialization-without-optional-N.patch` | `ggml/src/ggml-cuda/ggml-cuda.cu` | Clean apply onto `918fe468d` + stacks on PR 03 (CUDA host build not run on macOS) | Ready (run CUDA/SBSA CI on submit) |
| 06 | [`06-build-shorten-vulkan-shader-generator-paths.patch`](upstream-prs/06-build-shorten-vulkan-shader-generator-paths.patch) ([brief](upstream-prs/06-build-shorten-vulkan-shader-generator-paths.md)) | `0014-build-shorten-Vulkan-shader-generator-build-paths.patch` | `ggml/src/ggml-vulkan/CMakeLists.txt` | Clean apply onto `918fe468d` (Vulkan SDK build not run) | Ready (run Windows/Vulkan CI on submit) |
| 07 | [`07-llama-grow-top-p-sorted-prefix-in-steps.patch`](upstream-prs/07-llama-grow-top-p-sorted-prefix-in-steps.patch) ([brief](upstream-prs/07-llama-grow-top-p-sorted-prefix-in-steps.md)) | `0015-llama-grow-top_p-s-sorted-prefix-in-steps.patch` (renamed test to upstream tests/test-top-p-growth.cpp, clean `tests/CMakeLists.txt` context) | `src/llama-sampler.cpp`, `tests/CMakeLists.txt`, upstream tests/test-top-p-growth.cpp | Clean apply + CPU build + `test-top-p-growth` passed (`ok`) | Ready |
| 08 | [`08-ggml-metal-convolve-decode-rows-in-full-threadgroups.patch`](upstream-prs/08-ggml-metal-convolve-decode-rows-in-full-threadgroups.patch) ([brief](upstream-prs/08-ggml-metal-convolve-decode-rows-in-full-threadgroups.md)) | `0018-ggml-metal-convolve-a-decode-s-rows-in-full-threadgr.patch` | `ggml/src/ggml-metal/ggml-metal-ops.cpp`, `ggml/src/ggml-metal/kernels/ssm.metal`, `tests/test-backend-ops.cpp` | Clean apply onto `918fe468d` (Metal kernel execution not run in CPU check) | Ready (run Metal `test-backend-ops` on submit) |
| 09 | [`09-common-muse-glimmer-implicit-reasoning-and-turn-boundaries.patch`](upstream-prs/09-common-muse-glimmer-implicit-reasoning-and-turn-boundaries.patch) ([brief](upstream-prs/09-common-muse-glimmer-implicit-reasoning-and-turn-boundaries.md)) | `model_support/0006-fix-muse-glimmer-parse-implicit-reasoning-continuati.patch` + `model_support/0019-muse-glimmer-retain-token-aware-turn-boundaries.patch` | `common/parsers/muse-glimmer.cpp`, `tests/test-chat.cpp` | Clean apply + CPU build + `test-chat` passed (`[chat] All tests passed!`) | Ready |
| 10 | [`10-llama-model-causal-attn-and-classifier-head-accessors.patch`](upstream-prs/10-llama-model-causal-attn-and-classifier-head-accessors.patch) ([brief](upstream-prs/10-llama-model-causal-attn-and-classifier-head-accessors.md)) | `0001-feat-skippy-define-live-stage-slicing-ABI-planning-e.patch` (ex-`0008` hunk) | `include/llama.h`, `src/llama-model.cpp` | Clean apply + CPU build (`libllama`) | Ready |
| 11 | [`11-llama-export-decision-order-in-public-api.patch`](upstream-prs/11-llama-export-decision-order-in-public-api.patch) ([brief](upstream-prs/11-llama-export-decision-order-in-public-api.md)) | `model_support/0009-skippy-add-clef-joint-decision-reads.patch` | `include/llama.h`, `src/llama-ext.h` | Clean apply + CPU build (`libllama`, `server-decision.cpp`) | Ready with policy note: PR `#29831` already merged implementation & `src/llama-ext.h` staging declaration; upstream `skills/code-review/SKILL.md` keeps WIP APIs in `llama-ext.h` until stable |

### Excluded Candidates (4)

- **`0008-ggml-metal-classify-empty-command-buffers-as-other-w.patch`**: Excluded — modifies `ggml/src/ggml-metal/ggml-metal-timing.cpp` and `tests/test-skippy-tracing-metal.cpp`, neither of which exists in unpatched upstream `918fe468d` (both are introduced by Skippy patch `0007-skippy-report-native-trace-spans-GPU-command-timing-.patch`, ex-`0014`).
- **`0012-lora-retain-the-primal-activation-for-adapter-deltas.patch`**: Excluded — already fixed upstream at `918fe468d` (`src/llama-graph.cpp:1871`: `ggml_tensor * cur_mm = build_hadamard_input(w, cur);`). `0012` only repaired a regression introduced when Skippy patch `0001-feat-skippy-define-live-stage-slicing-ABI-planning-e.patch` (`S1a`, ex-`0004`) extended `build_lora_mm`.
- **`model_support/0016-minimax-m3-load-indexer-tensors-by-attention-role.patch`**: Excluded — upstream `918fe468d` (`src/models/minimax-m3.cpp:90-95`) already loads indexer tensors under `if (hparams.is_indexer_full(i))` outside the dense/MoE `if`/`else` branch, and requires indexer metadata keys in `load_arch_hparams`. `0016` only fixed a regression from Skippy patch `0001` (`S1a`, ex-`0004`), which had moved indexer tensors inside the MoE `else` branch.
- **`model_support/0020-models-preserve-checkpoint-layouts-and-head-scales.patch`**: Excluded — all three hunks depend on Skippy patch `0001` (`S1a`, ex-`0004`) changes absent from `918fe468d`:
  - `src/models/granite-swa.cpp`: inspects `ml.metadata` for Skippy's metadata-only stage-carrier GGUFs.
  - `src/models/granite-switch.cpp`: depends on `ml->metadata` and `LLM_TENSOR_ATTN_QKV` `"lora_a_q"` introduced by `0001` (`S1a`, ex-`0004`); upstream `918fe468d` (`src/models/granite-switch.cpp:115-120`) already loads split `LLM_TENSOR_ATTN_Q` `"lora_a"`/`"lora_b"` tensors (and `"lora_a_q"` does not appear in upstream `918fe468d`).
  - `src/models/minimax-m3.cpp`: adjusts `indexer_present`, which was added by `0001` (`S1a`, ex-`0004`) and does not exist in `918fe468d`.

### Verification Summary (Wave R5-4)

- **Clean apply check:** All 11 staged patches applied cleanly onto unpatched `918fe468dbaae80bcdaf975c1b368023f2578ead` individually and in sequence (`git apply --check` with 0 fuzz / 0 3-way; 15 files, +106/-28).
- **Upstream CPU compile check:** Configured and built all 11 staged patches together against `918fe468d` in `.deps/llama-build/upstream-pr-check` with `-DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON` (exited 0, `llama-server` and `llama-cli` linked cleanly).
- **Upstream unit tests run:** Built with `-DLLAMA_BUILD_TESTS=ON` and ran `test-grammar-trigger-patterns` (exited 0), `test-top-p-growth` (`ok`, exited 0), and `test-chat` (`[chat] All tests passed!`, exited 0).
- **Cleanup:** Removed `.deps/llama-build/upstream-pr-check` and ran `just llama-prepare` (`LLAMA_STAGE_USE_SCCACHE=0`), restoring `.deps/llama.cpp` to `90f04abc4`.
