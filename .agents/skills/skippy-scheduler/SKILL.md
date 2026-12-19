---
name: skippy-scheduler
description: Use when changing Skippy's iteration scheduling, load-time context/lane sizing, component capacity admission, or L1/L3 cache eviction and persistence policy — to route every decision through View + CostModel (+ observe()) + Policy -> validated Plan / Decision without bypassing policy seams or violating the crate DAG.
---

# Scheduling, resource sizing, and cache policy seams

Every scheduling, admission, eviction, persistence, or load-time capacity
decision in Skippy follows one pattern:

```text
View + CostModel (+ observe()) + Policy -> validated Plan / Decision
```

Never replace a policy seam with ad-hoc imperative loops, `Option<bool>`
side-channels, or lock-held disk I/O. Construct the validated plan/decision at
the seam using `#[must_use]` fallible constructors; runtime executors only
execute what the plan admits.

## Seam map

### `step_plan` (`crates/skippy-scheduler/src/step_plan/`)

- **View & offers**: `StepView::new` / `StepView::new_with_captures`,
  `CacheCaptureOffer` (`CacheCaptureUrgency::{Background, TurnEnd, Shutdown}`,
  `CacheCaptureKind::{Full, Delta}`).
- **Validated plan**: `StepPlan::new` / `StepPlan::capture`, with
  `StepClass::CacheCapture` for prefix-cache capture steps.
- **Cost model**: `StepCostModel` (`OnlineStepCost` + `CacheIoCostTerms` +
  `predict_capture`, `observe_capture`, `predict_restore`, `observe_restore`,
  `restore_beats_prefill`).
- **Policy**: `SetupAwarePartition` under `StallCap` (implementing
  `StepPolicy`).
- **Invariants**: Never bypass `StepPolicy` with `preferred: bool`, and never
  hold `&mut RuntimeState` across L3 disk I/O.

### `resource_plan` (`crates/skippy-scheduler/src/resource_plan/`)

Re-exported at `skippy_coordinator::resource_plan`.

- **View**: `ResourceView` (`ContextConstraint`, `LaneConstraint`,
  `LayerSpan`, `DraftMemorySpec`).
- **Cost model**: `MemoryCostModel` (`StaticMemoryCost`, `OnlineMemoryCost`).
- **Policy**: `FitAutoPolicy` (`OverrideVerification`, `DecodeLatencyCap`
  reading `StepCostTerms`).
- **Decision**: `ResourceDecision` (`FitVerdict::{VerifiedFit, UnverifiedOverride}`,
  `to_memory_components()`).
- **Invariants**: Never return static breakdown numbers alongside a measured
  rejection, and never loop auto-lane fallback outside the policy.

### `capacity` & `cache_policy` (`crates/skippy-scheduler/src/{capacity,cache_policy}.rs`)

- `plan_component_capacity` and `rank_eviction_candidates` over
  `EvictableCacheEntry` (`retention_priority` + `recompute_cost / units`
  density).
- Reuse the same ranker across L1 eviction, L3 eviction, and shutdown flush
  selection (inverted: retain the highest value density within the flush
  budget).

## Crate DAG and config placement

- `skippy-scheduler` depends on `skippy-runtime`
  (`crates/skippy-scheduler/Cargo.toml`), never the reverse. Any shared unit or
  planning type (`LaneCount`, `TargetRows`, `VerifyWidth`, `DraftLen`,
  `VerifyBatchPlan`) lives in `skippy-runtime` (or `skippy-protocol`) with
  private inner fields and `#[must_use]` fallible/plan constructors, and is
  re-exported by `skippy-scheduler`.
- Annotate every fallible or validated plan/decision constructor and pure query
  with `#[must_use]` so discarded plans or outcomes fail under `-D warnings`.
- `skippy-scheduler` lists `skippy-cache` under `[dev-dependencies]` (both
  crates have `publish = ["crates-io"]`). Never add `skippy-scheduler` as a
  dependency of `skippy-cache`.
- Inject `skippy_cache::L3EvictionRanker` from `skippy-serving` / `skippy-api`
  wrapping `skippy_scheduler::rank_eviction_candidates`.
- Put new cache persistence configuration on
  `skippy_protocol::CachePersistencePolicy` (`StageKvCacheConfig.persistence`),
  never as scattered bare flags.

## Verification gates

Mirroring `crates/skippy-scheduler/AGENTS.md`, run serially from the repo root:

- `cargo fmt --all -- --check`
- `cargo clippy -p skippy-scheduler -p skippy-coordinator -p skippy-protocol -p skippy-cache --all-targets --no-deps -- -D warnings`
- `cargo test -p skippy-scheduler`
- `just with-lld cargo bench -p skippy-scheduler --features scheduler-lab --bench scheduler_lab`
