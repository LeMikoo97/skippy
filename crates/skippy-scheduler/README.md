# skippy-scheduler

`skippy-scheduler` provides iteration-level scheduling policy for concurrent
Skippy staged serving. It admits and preempts sequences, budgets prefill and
decode work against runtime memory, and produces shared iteration plans for
`skippy-serving` to execute through the native Skippy ABI.

The crate owns scheduling policy only; model execution and transport remain in
the Skippy runtime and server crates.

## Scheduler lab

Run the deterministic scheduler-only workload suite in release mode:

```bash
just with-lld cargo bench -p skippy-scheduler --features scheduler-lab --bench scheduler_lab
```

The lab drives the production `Scheduler` directly without loading a model or
native runtime. Synthetic request arrivals, prompt/decode lengths, prefix hits,
and a configurable virtual prefill/decode cost model produce queue wait, TTFT,
inter-token gap, throughput, batch-size, and token-occupancy measurements. The
reported times are modeled scheduler outcomes rather than hardware inference
claims; use them to compare policy changes under an identical cost model.

The `radix-fcfs` and `radix-cache-aware` scenarios seed the production
`UnifiedRadixCache`, probe it without changing LRU recency, and run the same
request trace with and without cache-affinity ordering. Affinity is retained as
a per-stage vector so split stages can score their own hits independently.

## Cache-aware admission

Equal-priority waiting work is ranked by estimated prefill work saved minus
restore cost. Each scheduler turn adds an aging credit, so a cold request
eventually outranks newly arriving hot-prefix requests. Explicit request
priority remains the primary ordering key, so aging bounds starvation only
within one priority level. The KV-enabled server path applies the same policy to
restore/prefill runtime operations and alternates those operations with live
decode work at operation boundaries; one native restore plus suffix-prefill may
still delay decode for the duration of that operation. Once work reaches the
native iteration scheduler, live decode rows are reserved first and remaining
token capacity is filled by prefill or recompute rows. Sampled outputs carry
explicit work indexes, so non-logit prefill rows cannot shift decode results.

After priority, an ephemeral waiting-request radix groups prompts within a
four-turn cache-plus-aging score band by weighted DFS order. Heavier
shared-prefix subtrees run together, allowing the first cold request to
materialize reusable KV before its peers execute, while materially older or
more valuable work remains ahead. The server refreshes materialized affinity
immediately before each selection; an epoch or match change replaces the stale
enqueue-time score and is emitted as stale-fallback telemetry. New arrivals may
re-rank the remaining queue. This request radix is scheduling-only and never
changes unified-cache recency.

## Speculative scheduling and adaptive block sizing

- **`step_plan` verify windows:** `GeneratingRequest` carries a typed
  `GenerationMode` (`SingleToken` or `VerifyWindow`), `StepLimits` carries
  `VerifyBatchCapability`, `StepShape` tracks `verify_requests` and
  `verify_rows`, and `StepCostTerms::per_verify_row` prices verification rows
  without altering single-token plans when `verify_rows == 0`.
- **Typed speculative policies (`speculative`):** `SpeculativeBlockPolicy`
  holds instance-owned cost regression, per-position conditional acceptance,
  and 8-window-per-lane cohort width alignment (no process-global `OnceLock`
  registries). `AdaptiveBlockSession` tracks per-request load epochs and
  probes (`limit == 0` is a strict no-op; load transitions preserve acceptance
  while skipping cross-load timings). `DraftPlan::new` plans ragged multi-lane
  draft batches, `VerifyBatchSelection::select_with_singleton_skip` selects
  equal-width verify batches with starvation-free singleton-head skipping and
  per-session FIFO ordering, and `speculative_gather_window` caps speculative
  coalescing waits at 300 microseconds.

## ANE work-unit planning and coordinator (`ane_plan`, `ane_scheduler`)

Re-exported from `skippy-ane-scheduler` (built on the generic `skippy-offload`
crate) so callers depending on `skippy-scheduler::ane_plan` or
`skippy-scheduler::ane_scheduler` share the single offload implementation.

## License

Licensed under Apache-2.0.
