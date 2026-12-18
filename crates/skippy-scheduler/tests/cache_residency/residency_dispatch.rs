use std::borrow::Cow;
use std::collections::VecDeque;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::{Arc, mpsc};

use serde_json::json;
use skippy_cache::{
    ExactStatePayload, L2Origin, L2Tier, L3CacheManager, L3Tier, StoreLimits, UnifiedRadixCache,
    l2_cache_key, segment_digest,
};
use skippy_scheduler::{
    CacheAffinity, CacheAwareCandidate, PriorityPassovers, StageCacheAffinity,
    order_cache_aware_candidates,
};

use super::clock::{MonotonicClock, SampleRing, Ticks, summarize_slice};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "residency-model-v1";
const STATE_ID: &str = "residency-state-v1";
const NAMESPACE: &str = "residency-mixed-kv";
const DIRECT_SEGMENT_CAP: usize = 1024 * 1024;
const BATCH_SIZE: usize = 8;

/// Validated cold-burst traffic percentage (10-20%).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BurstPercent(usize);

impl BurstPercent {
    pub(crate) fn new(pct: usize) -> Self {
        assert!(
            (10..=20).contains(&pct),
            "cold_burst_pct must be within 10..=20, got {pct}"
        );
        Self(pct)
    }

    fn get(self) -> usize {
        self.0
    }
}

pub(crate) struct ResidencyDispatchParams {
    pub(crate) mode: &'static str,
    pub(crate) hot_entries: usize,
    pub(crate) cold_entries: usize,
    pub(crate) entry_bytes: usize,
    pub(crate) total_requests: usize,
    pub(crate) warmup_requests: usize,
    pub(crate) cold_burst_pct: BurstPercent,
    pub(crate) post_burst_window: usize,
    pub(crate) thresholds: ThresholdSpec,
}

impl ResidencyDispatchParams {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            hot_entries: 8,
            cold_entries: 4,
            entry_bytes: 16 * 1024,
            total_requests: 80,
            warmup_requests: 16,
            cold_burst_pct: BurstPercent::new(15),
            post_burst_window: 6,
            thresholds: ThresholdSpec {
                max_p99_p50_ratio: None,
                max_p99_inflation_pct: None,
                min_throughput_delta_pct: None,
                strict_enforcement: false,
            }
            .with_env_overrides(),
        }
    }

    pub(crate) fn full_hardware(topology: &CacheTopology) -> Self {
        // Keep each hot entry <= DIRECT_SEGMENT_CAP (1 MiB) by scaling
        // `hot_entries` so `L2Tier` returns single-segment contiguous
        // `Cow::Borrowed` views with zero hot-path reconstruction.
        let hot_budget = topology.working_set_for_pct(50);
        let min_entries = hot_budget.div_ceil(DIRECT_SEGMENT_CAP).max(16);
        let entry_bytes =
            ((hot_budget / min_entries) / 4096 * 4096).clamp(64 * 1024, DIRECT_SEGMENT_CAP);
        Self {
            mode: "full-hardware",
            hot_entries: min_entries,
            cold_entries: 12,
            entry_bytes,
            total_requests: 480,
            warmup_requests: 64,
            cold_burst_pct: BurstPercent::new(15),
            post_burst_window: 8,
            thresholds: ThresholdSpec {
                max_p99_p50_ratio: Some(3.5),
                max_p99_inflation_pct: Some(0.0),
                min_throughput_delta_pct: Some(10.0),
                strict_enforcement: true,
            }
            .with_env_overrides(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TaskTier {
    HotResident,
    ColdSpilled,
}

#[derive(Clone)]
struct MixedTask {
    id: usize,
    tier: TaskTier,
    hot_slot: Option<usize>,
    tokens: [i32; 2],
    l2_key: String,
    after_cold_burst: bool,
}

struct QueuedMixedTask {
    task: MixedTask,
    enqueued_turn: u64,
    passover_mark: u64,
    arrive_ticks: Ticks,
}

struct ResidencyFixture {
    _tempdir: ScopedTempDir,
    _radix: UnifiedRadixCache<String, ()>,
    l2: Arc<L2Tier>,
    l3: Arc<L3Tier>,
    hot_payloads: Vec<ExactStatePayload>,
    workload: Vec<MixedTask>,
    entry_bytes: usize,
    cache_line_bytes: usize,
}

impl ResidencyFixture {
    fn build(params: &ResidencyDispatchParams, cache_line_bytes: usize) -> Self {
        let tempdir = ScopedTempDir::new("residency-dispatch-l3");
        // Cap L2 tightly to `hot_entries * entry_bytes` so cold promotions from
        // L3 evict resident L2 entries and expose real post-burst hit-rate decay.
        let l2_budget = (params.hot_entries as u64).saturating_mul(params.entry_bytes as u64);
        let l2 = Arc::new(L2Tier::new(l2_budget));
        let l3_budget = (params.cold_entries as u64)
            .saturating_mul(params.entry_bytes as u64)
            .saturating_mul(4)
            .max(4 * 1024 * 1024);
        let manager = L3CacheManager::acquire(tempdir.path(), StoreLimits::new(l3_budget, 0))
            .expect("open L3CacheManager for residency test");
        let l3 = Arc::new(manager.tier(STATE_ID.to_string(), params.entry_bytes));
        let mut radix = UnifiedRadixCache::<String, ()>::new();
        let mut hot_payloads = Vec::with_capacity(params.hot_entries);

        for idx in 0..params.hot_entries {
            let tokens = [1i32, 100 + idx as i32];
            let data = deterministic_bytes(idx as u64, params.entry_bytes);
            let digest = segment_digest(&data);
            let payload = ExactStatePayload::full_state(data);
            let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &tokens);
            l2.admit_payload(
                key.clone(),
                tokens.len() as u64,
                &digest,
                &payload,
                None,
                L2Origin::Direct,
            )
            .expect("admit hot KV entry");
            radix
                .insert_resident(NAMESPACE, &tokens, params.entry_bytes as u64, key.clone())
                .expect("index hot KV entry in radix");
            let hit = l2.get(&key).expect("hot entry hits L2");
            let rebuilt = hit.to_payload();
            if let ExactStatePayload::FullState { bytes } = &rebuilt {
                assert!(
                    matches!(bytes.as_cow().expect("borrowed hot KV"), Cow::Borrowed(_)),
                    "hot KV entry must borrow contiguously without heap reconstruction"
                );
            }
            hot_payloads.push(rebuilt);
        }

        for idx in 0..params.cold_entries {
            let tokens = [2i32, 1000 + idx as i32];
            let data = deterministic_bytes(10_000 + idx as u64, params.entry_bytes);
            let payload = ExactStatePayload::full_state(data);
            l3.spill(NAMESPACE, &tokens, &payload, None, None)
                .expect("spill cold KV entry to L3");
        }

        let workload = build_mixed_workload(params);
        Self {
            _tempdir: tempdir,
            _radix: radix,
            l2,
            l3,
            hot_payloads,
            workload,
            entry_bytes: params.entry_bytes,
            cache_line_bytes: cache_line_bytes.max(64),
        }
    }

    fn warmup(&self, warmup_requests: usize) {
        for idx in 0..warmup_requests {
            let slot = idx % self.hot_payloads.len();
            black_box(touch_payload_cache_lines(
                &self.hot_payloads[slot],
                self.cache_line_bytes,
            ));
        }
    }

    /// Zero-allocation hot KV read pass over the borrowed L2 payload.
    fn execute_hot_task(&self, task: &MixedTask) -> u64 {
        let slot = task.hot_slot.expect("hot task carries resident slot");
        touch_payload_cache_lines(&self.hot_payloads[slot], self.cache_line_bytes)
    }
}

/// Shared cold-tier restore executed identically by both arms: locate and load
/// from durable `L3Tier`, fault fresh backing pages, and promote into `L2Tier`.
fn restore_cold_from_l3(l3: &L3Tier, l2: &L2Tier, task: &MixedTask) -> (u64, u64) {
    let location = l3
        .locate_longest(NAMESPACE, &task.tokens, 1)
        .expect("locate cold L3 entry")
        .expect("cold L3 entry exists");
    let fill = l3.load(&location).expect("load cold L3 entry");
    let (bytes, _) = fill
        .payload
        .full_state_bytes_timed()
        .expect("cold full-state bytes");
    let mut backing = vec![0u8; bytes.len()];
    backing.copy_from_slice(bytes.as_ref());
    let mut acc = 0u64;
    for page in backing.chunks(4096) {
        acc = acc.wrapping_add(u64::from(page[0]));
    }
    let evictions = l2
        .admit_payload(
            task.l2_key.clone(),
            fill.token_count,
            &location.manifest_key,
            &fill.payload,
            None,
            L2Origin::FromL3,
        )
        .expect("promote warmed cold entry into L2Tier");
    (black_box(acc), evictions.len() as u64)
}

pub(crate) fn run(params: ResidencyDispatchParams) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let fixture_fifo = ResidencyFixture::build(&params, topology.cache_line_bytes);
    let fifo_arm = run_fifo_residency_blind(&fixture_fifo, &clock, &params);

    let fixture_aware = ResidencyFixture::build(&params, topology.cache_line_bytes);
    let aware_arm = run_residency_aware_async(&fixture_aware, &clock, &params);

    let delta = DeltaSummary::compare(&fifo_arm, &aware_arm);
    let violations = params.thresholds.evaluate(&delta);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "residency_blind_dispatch".to_string(),
        mode: params.mode.to_string(),
        topology,
        arms: vec![fifo_arm, aware_arm],
        deltas: vec![delta],
        thresholds: params.thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

struct HotWindowStats {
    ring: SampleRing,
    post_burst_ns: Vec<u64>,
    steady_ns: Vec<u64>,
    hot_completed: u64,
    post_burst_l2_resident: u64,
    post_burst_checked: u64,
}

impl HotWindowStats {
    fn new(capacity: usize) -> Self {
        Self {
            ring: SampleRing::new(NonZeroUsize::new(capacity.max(1)).expect("non-zero ring")),
            post_burst_ns: Vec::with_capacity(capacity),
            steady_ns: Vec::with_capacity(capacity),
            hot_completed: 0,
            post_burst_l2_resident: 0,
            post_burst_checked: 0,
        }
    }

    fn record_hot(&mut self, task: &MixedTask, latency_ns: u64, l2_resident_after: bool) {
        self.ring.record(latency_ns);
        self.hot_completed += 1;
        if task.after_cold_burst {
            self.post_burst_ns.push(latency_ns);
            self.post_burst_checked += 1;
            if l2_resident_after {
                self.post_burst_l2_resident += 1;
            }
        } else {
            self.steady_ns.push(latency_ns);
        }
    }

    fn post_burst_metrics(&self, wall_ns: u64) -> (u64, u64, f64, f64) {
        let post = summarize_slice(
            &self.post_burst_ns,
            wall_ns,
            self.post_burst_ns.len() as u64,
        );
        let steady = summarize_slice(&self.steady_ns, wall_ns, self.steady_ns.len() as u64);
        let decay_ratio = if steady.p50_ns == 0 {
            0.0
        } else {
            (post.p99_ns as f64) / (steady.p50_ns as f64)
        };
        let post_hit_rate = if self.post_burst_checked == 0 {
            100.0
        } else {
            (self.post_burst_l2_resident as f64) * 100.0 / (self.post_burst_checked as f64)
        };
        (steady.p50_ns, post.p99_ns, decay_ratio, post_hit_rate)
    }
}

fn run_fifo_residency_blind(
    fixture: &ResidencyFixture,
    clock: &MonotonicClock,
    params: &ResidencyDispatchParams,
) -> ArmReport {
    fixture.warmup(params.warmup_requests);
    let mut stats = HotWindowStats::new(fixture.workload.len());
    let mut cold_completed = 0u64;
    let mut l2_evictions = 0u64;

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for batch in fixture.workload.chunks(BATCH_SIZE) {
        let batch_arrive = clock.now();
        for task in batch {
            match task.tier {
                TaskTier::ColdSpilled => {
                    let (_, evicted) = restore_cold_from_l3(&fixture.l3, &fixture.l2, task);
                    l2_evictions += evicted;
                    cold_completed += 1;
                }
                TaskTier::HotResident => {
                    let checksum = fixture.execute_hot_task(task);
                    let finish = clock.now();
                    black_box(checksum);
                    let resident = fixture.l2.peek(&task.l2_key).is_some();
                    stats.record_hot(task, clock.delta_ns(batch_arrive, finish), resident);
                }
            }
        }
    }
    let wall_end = clock.now();
    let wall_ns = clock.delta_ns(wall_start, wall_end);
    let bytes_moved =
        (stats.hot_completed + cold_completed).saturating_mul(fixture.entry_bytes as u64);
    let counter_snapshot = counters.finish(bytes_moved, wall_ns);
    let latency = stats.ring.summarize(wall_ns, stats.hot_completed);
    let (steady_p50_ns, post_p99_ns, decay_ratio, post_l2_hit_pct) =
        stats.post_burst_metrics(wall_ns);

    ArmReport {
        arm: "fifo_residency_blind".to_string(),
        working_set_bytes: fixture.hot_payloads.len() * fixture.entry_bytes,
        latency,
        counters: counter_snapshot,
        detail: json!({
            "hot_tasks_completed": stats.hot_completed,
            "cold_tasks_completed": cold_completed,
            "l2_evictions_by_cold": l2_evictions,
            "post_burst_l2_hit_rate_pct": post_l2_hit_pct,
            "steady_hot_p50_ns": steady_p50_ns,
            "post_burst_hot_p99_ns": post_p99_ns,
            "post_burst_decay_ratio": decay_ratio,
            "end_to_end_wall_ns": wall_ns,
        }),
    }
}

struct StagedWarmResult {
    task_id: usize,
    l2_key: String,
    evictions: u64,
}

fn spawn_async_cold_stager(
    l3: Arc<L3Tier>,
    l2: Arc<L2Tier>,
) -> (
    mpsc::Sender<MixedTask>,
    mpsc::Receiver<StagedWarmResult>,
    std::thread::JoinHandle<()>,
) {
    let (stage_tx, stage_rx) = mpsc::channel::<MixedTask>();
    let (done_tx, done_rx) = mpsc::channel::<StagedWarmResult>();
    let handle = std::thread::spawn(move || {
        apply_thread_placement(ThreadRole::ColdStaging);
        while let Ok(task) = stage_rx.recv() {
            let (_, evictions) = restore_cold_from_l3(&l3, &l2, &task);
            let _ = done_tx.send(StagedWarmResult {
                task_id: task.id,
                l2_key: task.l2_key,
                evictions,
            });
        }
    });
    (stage_tx, done_rx, handle)
}

struct ResidencyTurnState<'a> {
    fixture: &'a ResidencyFixture,
    clock: &'a MonotonicClock,
    queue: VecDeque<QueuedMixedTask>,
    passovers: PriorityPassovers,
    stage_tx: mpsc::Sender<MixedTask>,
    stats: HotWindowStats,
    cold_staged: u64,
}

fn run_residency_aware_async(
    fixture: &ResidencyFixture,
    clock: &MonotonicClock,
    params: &ResidencyDispatchParams,
) -> ArmReport {
    fixture.warmup(params.warmup_requests);
    let (stage_tx, done_rx, staging_handle) =
        spawn_async_cold_stager(Arc::clone(&fixture.l3), Arc::clone(&fixture.l2));

    let mut state = ResidencyTurnState {
        fixture,
        clock,
        queue: VecDeque::new(),
        passovers: PriorityPassovers::default(),
        stage_tx,
        stats: HotWindowStats::new(fixture.workload.len()),
        cold_staged: 0,
    };
    let mut cold_completed = 0u64;
    let mut l2_evictions = 0u64;

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut turn = 0u64;

    for batch in fixture.workload.chunks(BATCH_SIZE) {
        let arrive = clock.now();
        for task in batch {
            let priority = task_priority(task.tier);
            state.queue.push_back(QueuedMixedTask {
                task: task.clone(),
                enqueued_turn: turn,
                passover_mark: state.passovers.mark(priority),
                arrive_ticks: arrive,
            });
        }
        dispatch_residency_turn(&mut state, turn);
        drain_staged_ready(
            &done_rx,
            &fixture.l2,
            &mut cold_completed,
            &mut l2_evictions,
        );
        turn += 1;
    }

    while !state.queue.is_empty() {
        dispatch_residency_turn(&mut state, turn);
        turn += 1;
    }
    let hot_wall_ns = clock.delta_ns(wall_start, clock.now());

    // Wait for all asynchronously staged cold restores before closing wall time.
    drop(state.stage_tx);
    staging_handle
        .join()
        .expect("async cold staging worker joined");
    drain_staged_ready(
        &done_rx,
        &fixture.l2,
        &mut cold_completed,
        &mut l2_evictions,
    );
    let end_to_end_wall_ns = clock.delta_ns(wall_start, clock.now());

    let bytes_moved =
        (state.stats.hot_completed + cold_completed).saturating_mul(fixture.entry_bytes as u64);
    let counter_snapshot = counters.finish(bytes_moved, end_to_end_wall_ns);
    let latency = state
        .stats
        .ring
        .summarize(hot_wall_ns, state.stats.hot_completed);
    let (steady_p50_ns, post_p99_ns, decay_ratio, post_l2_hit_pct) =
        state.stats.post_burst_metrics(hot_wall_ns);

    ArmReport {
        arm: "residency_aware_async_staging".to_string(),
        working_set_bytes: fixture.hot_payloads.len() * fixture.entry_bytes,
        latency,
        counters: counter_snapshot,
        detail: json!({
            "hot_tasks_completed": state.stats.hot_completed,
            "cold_tasks_staged": state.cold_staged,
            "cold_tasks_completed": cold_completed,
            "l2_evictions_by_cold": l2_evictions,
            "l2_hits_after_staging": fixture.l2.stats().hits,
            "post_burst_l2_hit_rate_pct": post_l2_hit_pct,
            "steady_hot_p50_ns": steady_p50_ns,
            "post_burst_hot_p99_ns": post_p99_ns,
            "post_burst_decay_ratio": decay_ratio,
            "hot_wall_ns": hot_wall_ns,
            "end_to_end_wall_ns": end_to_end_wall_ns,
        }),
    }
}

fn dispatch_residency_turn(state: &mut ResidencyTurnState<'_>, turn: u64) {
    let items: Vec<QueuedMixedTask> = state.queue.drain(..).collect();
    let affinities: Vec<CacheAffinity> = items
        .iter()
        .map(|queued| task_affinity(queued.task.tier))
        .collect();
    let order = order_cache_aware_candidates(
        items.iter().enumerate().map(|(index, queued)| {
            let priority = task_priority(queued.task.tier);
            CacheAwareCandidate {
                index,
                priority,
                affinity: &affinities[index],
                prompt_tokens: &queued.task.tokens,
                enqueued_turn: queued.enqueued_turn,
                order: queued.task.id as u64,
                passed_over: state.passovers.passed_over(priority, queued.passover_mark),
            }
        }),
        turn,
        4096,
        false,
    );

    let mut slots: Vec<Option<QueuedMixedTask>> = items.into_iter().map(Some).collect();
    let mut dispatched = 0usize;
    for idx in order {
        let Some(queued) = slots[idx].take() else {
            continue;
        };
        if dispatched >= BATCH_SIZE {
            state.queue.push_back(queued);
            continue;
        }
        dispatched += 1;
        let priority = task_priority(queued.task.tier);
        state.passovers.record_selection(priority);
        match queued.task.tier {
            TaskTier::HotResident => {
                let checksum = state.fixture.execute_hot_task(&queued.task);
                let finish = state.clock.now();
                black_box(checksum);
                let resident = state.fixture.l2.peek(&queued.task.l2_key).is_some();
                state.stats.record_hot(
                    &queued.task,
                    state.clock.delta_ns(queued.arrive_ticks, finish),
                    resident,
                );
            }
            TaskTier::ColdSpilled => {
                state
                    .stage_tx
                    .send(queued.task)
                    .expect("enqueue async cold stage");
                state.cold_staged += 1;
            }
        }
    }
}

fn drain_staged_ready(
    done_rx: &mpsc::Receiver<StagedWarmResult>,
    l2: &L2Tier,
    cold_completed: &mut u64,
    l2_evictions: &mut u64,
) {
    while let Ok(staged) = done_rx.try_recv() {
        if let Some(hit) = l2.get(&staged.l2_key) {
            black_box((staged.task_id, hit.token_count));
        }
        *l2_evictions += staged.evictions;
        *cold_completed += 1;
    }
}

fn task_priority(tier: TaskTier) -> u64 {
    match tier {
        TaskTier::HotResident => 1,
        TaskTier::ColdSpilled => 0,
    }
}

fn task_affinity(tier: TaskTier) -> CacheAffinity {
    match tier {
        TaskTier::HotResident => CacheAffinity::from_stage(StageCacheAffinity {
            stage_index: 0,
            matched_tokens: 4096,
            prefill_cost_per_token: 4,
            restore_cost: 0,
            cache_epoch: 1,
        }),
        TaskTier::ColdSpilled => CacheAffinity::from_stage(StageCacheAffinity {
            stage_index: 0,
            matched_tokens: 0,
            prefill_cost_per_token: 4,
            restore_cost: 16_384,
            cache_epoch: 0,
        }),
    }
}

fn build_mixed_workload(params: &ResidencyDispatchParams) -> Vec<MixedTask> {
    let burst_period = (100 / params.cold_burst_pct.get()).max(4);
    let burst_len = 2usize;
    let mut workload = Vec::with_capacity(params.total_requests);
    let mut cold_seq = 0usize;
    let mut hot_seq = 0usize;
    let mut post_burst_remaining = 0usize;

    for id in 0..params.total_requests {
        let pos_in_cycle = id % (burst_period * burst_len);
        let is_cold = pos_in_cycle < burst_len;
        if is_cold {
            let idx = cold_seq % params.cold_entries;
            cold_seq += 1;
            let tokens = [2i32, 1000 + idx as i32];
            let l2_key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &tokens);
            workload.push(MixedTask {
                id,
                tier: TaskTier::ColdSpilled,
                hot_slot: None,
                tokens,
                l2_key,
                after_cold_burst: false,
            });
            post_burst_remaining = params.post_burst_window;
        } else {
            let idx = hot_seq % params.hot_entries;
            hot_seq += 1;
            let tokens = [1i32, 100 + idx as i32];
            let l2_key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &tokens);
            let after_cold_burst = post_burst_remaining > 0;
            post_burst_remaining = post_burst_remaining.saturating_sub(1);
            workload.push(MixedTask {
                id,
                tier: TaskTier::HotResident,
                hot_slot: Some(idx),
                tokens,
                l2_key,
                after_cold_burst,
            });
        }
    }
    workload
}

fn touch_payload_cache_lines(payload: &ExactStatePayload, cache_line_bytes: usize) -> u64 {
    let ExactStatePayload::FullState { bytes } = payload else {
        return 0;
    };
    let slice = bytes.as_cow().expect("borrowed hot payload");
    let stride = cache_line_bytes.max(64);
    let mut acc = 0u64;
    for chunk in slice.chunks(stride) {
        if chunk.len() >= 8 {
            let word = u64::from_le_bytes(chunk[..8].try_into().expect("8-byte word"));
            acc = acc.wrapping_add(word ^ (acc >> 11));
        }
    }
    acc
}
