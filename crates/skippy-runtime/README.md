# skippy-runtime

Safe Rust wrapper around the experimental skippy C ABI.

This crate owns Rust-side model/session wrappers and converts raw ABI buffers
into typed runtime structures.

## Architecture Role

`skippy-runtime` is the safe model/session layer used by mesh, servers,
diagnostic prompt clients, benchmarks, correctness checks, and slicing tools.
It does not own TCP transport, mesh lifecycle, or telemetry export.

```mermaid
flowchart TB
    Host["embedding application<br/>embedded serving + lifecycle"] --> R["skippy-runtime"]
    P["bench / prompt / correctness<br/>tokenization and local checks"] --> R
    S["skippy-serving<br/>prefill/decode requests"] --> R
    G["Single or multipart GGUF"] --> R
    R --> PS["package selector<br/>manifest + selected parts<br/>direct GGUF identities"]
    PS --> R
    R --> F["skippy-ffi"]
    F --> L["llama_cpp<br/>stage ABI"]
```

For inference, the runtime opens a stage view, creates a session, runs prefill
or decode for that stage's layer range, and returns either an activation frame
for downstream stages or a predicted token on the final stage. KV page
state export/import also passes through this crate for runtimes that expose
native exact-cache movement.

## Responsibilities

- open staged model views from GGUF files or admitted GGUF package parts
- create runtime sessions
- tokenize and detokenize through llama
- run prefill/decode calls
- set llama.cpp context options needed by staged serving, including K/V cache
  type selection for upstream-supported cache types and selected backend device
  placement
- expose activation frames with descriptors and payloads
- select layer-package parts from local or Hugging Face package refs
- validate package ABI/manifest compatibility before loading or composing parts
- expose declared `mmproj` projector artifacts from package manifests for
  multimodal serving
- compose materialized package stages for tools that need a concrete GGUF path
- open selected package parts directly through the ABI for server runtime loads

## Shared speculative verification and draft API

- **Shared target verification:** `StageModel::supports_shared_verification`
  reports whether a complete Dense causal target supports batched speculative
  verification. `StageSession::verify_batch_sampled` validates equal-width
  windows (`VerifyWidth`, `VerifyBatchPlan`) and verifies multiple independent
  lanes in one native forward while keeping per-lane sampler, checkpoint, and
  rollback ownership separate.
- **Strategy-agnostic draft API:** `draft` (re-exported at the crate root)
  defines `DraftKind` (`DFlash`, `Standalone`, `External`), `DraftProposal`
  (zero-cost conversion to/from `DFlashProposal`), `DraftBatchRequest`,
  `DraftBatchOutput`, the `DraftProposer` trait, `AttachedDFlashProposer`, and
  `StageSession::propose_draft_batch`.
- **DFlash execution policy & batched ingest:** `DFlashExecutionPolicy` parses
  `FeatureCaptureMode::Auto` and `ReadoutMode::Auto` once at draft attachment
  (both enabled by default when supported; opt out with
  `SKIPPY_DFLASH_DEVICE_FEATURES=0` or `SKIPPY_DFLASH_GPU_READOUT=0`). Verified
  feature rows are ingested for accepted tokens only (`DeviceFeatures::ingest_batch`
  or coalesced host `DraftBatch`), stale draft rows collapse to one
  `llama_memory_seq_rm` via `dirty_from`, and head-layout planning shares
  equal-width blocks for selector/convolution heads, ragged blocks for
  independent-row heads, and independent forwards for Markov heads.
- **Off-GPU-mutex ANE drafting:** `StageSession::{dflash_uses_ane, dflash_prepare_ane_propose, dflash_finish_ane_propose}`
  splits Core ML ANE execution into a self-contained `AneProposalJob` /
  `AneProposalOutcome` so ANE inference runs outside the target GPU runtime lock.

Keep service lifecycle, transport, and telemetry in higher-level crates.
