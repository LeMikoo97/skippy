# skippy-ane

`skippy-ane` owns Skippy's integration with Apple Neural Engine through Core ML.
Its first workload is a paired DFlash drafter, initially validated with Qwen3.6.
The crate owns the workload's model conversion, Core ML execution, and hardware
placement check.
`skippy-runtime` owns speculative decoding, target execution, and verification.

```mermaid
flowchart LR
    draft[Paired draft GGUF] --> convert
    target[Target GGUF] --> convert
    subgraph ane[skippy-ane]
        subgraph dflash[DFlash workload]
            convert[conversion library] --> package[Core ML package + compiled model]
            convert --> embeddings[Target embeddings + manifest]
            runtime[Stateful draft runtime] --> coreml[Core ML adapter]
        end
    end
    cli[skippy-ane-convert CLI] --> convert
    package --> coreml
    embeddings --> runtime
    skippy[skippy-runtime speculative decoding] --> runtime
    runtime --> skippy
    coreml --> hardware[Apple Neural Engine]
    skippy --> verify[Target verification]
```

The `dflash` module keeps its converter and runtime together because they share
a model profile and package contract. The converter derives layer dimensions,
feature taps, vocabulary, RoPE, and decoder behavior from the paired GGUFs.
It generates standard and Laguna DFlash graphs, including optional attention
and FFN post norms and per-layer output scaling. Conversion rejects draft
tensors whose operations are not implemented by the Core ML graph. The
supported graph still requires a separate V projection and ordinary RoPE;
attention sinks, learned RoPE frequencies, sliding window attention, reduced
vocabularies, and DSpark/DFlash2/LiliCorr variants need additional graph work.
RoPE scaling and output-logit metadata that the graph cannot reproduce fail
conversion explicitly. Thus `general.architecture = dflash` alone does not
guarantee ANE compatibility. The compiled package records the profile and
source hashes, and an explicit ANE
request fails loading if they do not match. Packages produced before profile
format version 2 must be regenerated.

Skippy can request conversion at model load with
`--draft-device ANE` and `--speculative-strategy dflash`. The
private compiled package stays alive for the loaded model. Conversion or
hardware placement failure fails that model load; this path currently needs a
single-stage target GGUF.

`dflash::conversion` is available as
a Rust library and through `skippy-ane-convert`; `dflash::AneDraft` is the macOS
runtime entry point. Its `coreml` module contains the DFlash graph's Core ML
inputs, outputs, and state handling. A future ANE workload can have a peer
module with its own package and runtime contract. Shared Core ML code belongs
at the crate level only when more than one workload uses it.

Convert from the workspace root with `just dflash-ane-convert`. The executable
is `skippy-ane-convert`; it accepts `--draft`, `--target`, `--out`,
`--embeddings-out`, `--context`, and `--rows`. Rust callers can use the same
conversion without a child process:

```rust,no_run
use skippy_ane::{
    DFlashHeadMode, WeightQuant,
    dflash::conversion::{ConversionOptions, convert},
};

let options = ConversionOptions {
    draft: "draft.gguf".into(),
    target: "target.gguf".into(),
    out: "draft.mlmodelc".into(),
    embeddings_out: None,
    context: 512,
    rows: 7,
    extra_propose_rows: vec![16],
    head_mode: DFlashHeadMode::BodyOnly,
    body_quant: WeightQuant::Int8PerChannel,
    keep_package: false,
};
convert(&options)?;
# Ok::<(), anyhow::Error>(())
```

The `conversion` feature is enabled by default. On macOS, `skippy-runtime`
uses it to convert the paired GGUFs during model load.

See [the ANE guide](../../evals/dflash_ane/README.md) for package requirements
and runtime selection.

## FFN hybrid prefill (`ffn_prefill`)

`ffn_prefill` compiles a dense SwiGLU transformer FFN block (`rms_norm` ->
`gate_proj` + `silu` -> `up_proj` + `mul` -> `down_proj` + residual add) over a
static `[1, hidden_size, 1, tile_tokens]` FP16 prompt tile and schedules
dispatches through `Arc<AneScheduler>` (`AneWorkload::CoreMlGraph`,
`AnePriority::Interactive`) without holding scheduler locks across Core ML.
When `AneScheduler` returns `AneAssignment::CpuFallback`, `AneFfnPrefill` runs
the portable FP32 CPU reference path on the same weights.

Core ML's ANE placement cost model keeps tiny FFN matrices (observed at
`hidden_size <= 512`) on CPU (`0/3` ANE ops); production widths such as
`hidden_size >= 1024` (e.g., `1024x2048` and Qwen3.6's `2048x6144`) place `3/3`
linear `conv` projections on ANE.

## Batched speculative target verifier (`target_verifier`)

`target_verifier` compiles a dense transformer decoder with stateful `MLState`
KV caches (`k{i}`, `v{i}`), explicit `write` masks, RoPE tables, and causal
verification masks for fixed `[1, hidden_size, 1, window_tokens]` windows.
`AneTargetVerifier` schedules dispatches via `Arc<AneScheduler>`
(`AneWorkload::CoreMlGraph`, `AnePriority::Interactive`) with portable FP32 CPU
fallback (syncing `MLState` if CPU fallback runs mid-sequence) and supports
`prefill`, `verify_window`, logical KV `rollback` (masking and overwriting
rejected slots), and `reset`.
