use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use serde_json::json;
use skippy_cache::{CacheBlobStore, ExactStatePayload};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{
    AlignedArena, CacheTopology, ThreadRole, apply_thread_placement, fill_deterministic_bytes,
};

const BLOCK_COUNTS: [usize; 3] = [2, 4, 8];
const DIRECT_SEGMENT_CAP: usize = 1024 * 1024;

pub(crate) struct SetAliasingParams {
    pub(crate) mode: &'static str,
    pub(crate) combined_working_set_bytes: usize,
    pub(crate) block_align_bytes: usize,
    pub(crate) warmup_waves: usize,
    pub(crate) measured_waves: usize,
    pub(crate) inner_sweeps_per_wave: usize,
    pub(crate) thresholds: ThresholdSpec,
}

impl SetAliasingParams {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            combined_working_set_bytes: 256 * 1024,
            block_align_bytes: 64 * 1024,
            warmup_waves: 4,
            measured_waves: 16,
            inner_sweeps_per_wave: 2,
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
        // Keep combined active working set strictly at 55% of LLC (50-60%
        // target) so regressions reflect conflict misses rather than capacity.
        let combined = topology.working_set_for_pct(55);
        let align = (combined / 2).next_power_of_two().max(DIRECT_SEGMENT_CAP);
        Self {
            mode: "full-hardware",
            combined_working_set_bytes: combined,
            block_align_bytes: align,
            warmup_waves: 24,
            measured_waves: 160,
            inner_sweeps_per_wave: 8,
            thresholds: ThresholdSpec {
                max_p99_p50_ratio: Some(3.0),
                max_p99_inflation_pct: Some(50.0),
                min_throughput_delta_pct: Some(-25.0),
                strict_enforcement: true,
            }
            .with_env_overrides(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DispatchStrategy {
    FifoWorkStealing,
    StaggeredColorAware,
}

struct KvArenaSet {
    arenas: Vec<AlignedArena>,
    window_bytes: usize,
    set_stride_bytes: usize,
    cache_line_bytes: usize,
    color_step_bytes: usize,
    blob_store_blocks: usize,
    shared_low_bits: u32,
}

impl KvArenaSet {
    fn allocate(
        block_count: usize,
        combined_working_set_bytes: usize,
        block_align_bytes: usize,
        cache_line_bytes: usize,
    ) -> Self {
        let line = cache_line_bytes.max(64);
        let set_stride_bytes = 16 * 1024usize;
        let window_bytes = ((combined_working_set_bytes / block_count) / set_stride_bytes
            * set_stride_bytes)
            .max(set_stride_bytes);
        // Sub-stride cache-line color offset: distinct mod `set_stride_bytes`
        // for every block in N = 2, 4, 8 on both 64 B and 128 B cache-line CPUs.
        let color_step_bytes = line;
        let max_color_offset = block_count.saturating_mul(color_step_bytes);
        let arena_bytes = (window_bytes + max_color_offset + line).max(block_align_bytes);
        let align = block_align_bytes.next_power_of_two();

        let mut arenas = Vec::with_capacity(block_count);
        for idx in 0..block_count {
            let mut arena = AlignedArena::new_zeroed(arena_bytes, align);
            fill_deterministic_bytes(arena.as_mut_slice(), idx as u64);
            arenas.push(arena);
        }

        // Exercise Skippy's actual `CacheBlobStore` on power-of-2 KV blocks.
        let probe_block_size = block_align_bytes.clamp(4096, DIRECT_SEGMENT_CAP);
        let mut blobs = CacheBlobStore::new(probe_block_size);
        let mut blob_store_blocks = 0usize;
        for idx in 0..block_count {
            let mut bytes = vec![0u8; probe_block_size];
            bytes[0] = (idx as u8).wrapping_add(1);
            let payload = ExactStatePayload::full_state(bytes);
            let (stored, stats) = payload.dedupe_into(&mut blobs);
            blob_store_blocks = blob_store_blocks.saturating_add(stats.new_block_count);
            let _ = stored.release_from(&mut blobs);
        }

        let shared_low_bits = arenas
            .iter()
            .map(|arena| arena.addr().trailing_zeros())
            .min()
            .unwrap_or(0);

        Self {
            arenas,
            window_bytes,
            set_stride_bytes,
            cache_line_bytes: line,
            color_step_bytes,
            blob_store_blocks,
            shared_low_bits,
        }
    }

    /// Touches the exact same number of cache lines (`steps * inner_sweeps`)
    /// per block in both arms. In FIFO mode every block starts at offset 0 so
    /// congruent power-of-2 base addresses collide on the same cache sets; in
    /// staggered color-aware mode each block is shifted by a distinct sub-page
    /// cache-line color offset.
    fn sweep_task(
        &self,
        block_idx: usize,
        strategy: DispatchStrategy,
        inner_sweeps: usize,
        wave: usize,
    ) -> u64 {
        let stride = self.set_stride_bytes;
        let steps = (self.window_bytes / stride).max(1);
        let color_offset = match strategy {
            DispatchStrategy::FifoWorkStealing => 0,
            DispatchStrategy::StaggeredColorAware => {
                (block_idx * self.color_step_bytes) % self.set_stride_bytes
            }
        };
        let slice = self.arenas[block_idx].as_slice();
        let mut acc = (wave ^ block_idx) as u64;
        for _ in 0..inner_sweeps {
            for step in 0..steps {
                let off = color_offset + step * stride;
                let word = u64::from_le_bytes(
                    slice[off..off + 8].try_into().expect("aligned 8-byte word"),
                );
                acc = acc.wrapping_add(word ^ (acc >> 13));
            }
        }
        black_box(acc)
    }
}

pub(crate) fn run(params: SetAliasingParams) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let mut arms = Vec::with_capacity(BLOCK_COUNTS.len() * 2);
    let mut deltas = Vec::with_capacity(BLOCK_COUNTS.len());
    let mut violations = Vec::new();

    for &block_count in &BLOCK_COUNTS {
        let arena_set = Arc::new(KvArenaSet::allocate(
            block_count,
            params.combined_working_set_bytes,
            params.block_align_bytes,
            topology.cache_line_bytes,
        ));
        let workers = block_count.min(topology.logical_cpus).max(2);

        let fifo = measure_strategy(
            &arena_set,
            &clock,
            &params,
            workers,
            DispatchStrategy::FifoWorkStealing,
            format!("fifo_work_stealing_n{block_count}"),
        );
        let staggered = measure_strategy(
            &arena_set,
            &clock,
            &params,
            workers,
            DispatchStrategy::StaggeredColorAware,
            format!("staggered_color_aware_n{block_count}"),
        );
        let delta = DeltaSummary::compare(&fifo, &staggered);
        violations.extend(params.thresholds.evaluate(&delta));
        deltas.push(delta);
        arms.push(fifo);
        arms.push(staggered);
    }

    let passed = violations.is_empty();
    let report = BenchmarkReport {
        schema: 1,
        test: "cache_set_aliasing".to_string(),
        mode: params.mode.to_string(),
        topology,
        arms,
        deltas,
        thresholds: params.thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_strategy(
    arenas: &Arc<KvArenaSet>,
    clock: &MonotonicClock,
    params: &SetAliasingParams,
    workers: usize,
    strategy: DispatchStrategy,
    arm_name: String,
) -> ArmReport {
    let total_waves = params.warmup_waves + params.measured_waves;
    let block_count = arenas.arenas.len();
    let tasks_per_wave = block_count * 4;
    let next_task = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(Barrier::new(workers));
    let end_barrier = Arc::new(Barrier::new(workers));
    let inner_sweeps = params.inner_sweeps_per_wave;

    let schedule: Arc<[usize]> = build_task_schedule(block_count, tasks_per_wave, strategy).into();

    let mut handles = Vec::with_capacity(workers - 1);
    for worker_id in 1..workers {
        let arenas = Arc::clone(arenas);
        let next_task = Arc::clone(&next_task);
        let start_barrier = Arc::clone(&start_barrier);
        let end_barrier = Arc::clone(&end_barrier);
        let schedule = Arc::clone(&schedule);
        handles.push(std::thread::spawn(move || {
            apply_thread_placement(ThreadRole::Worker(worker_id));
            for wave in 0..total_waves {
                start_barrier.wait();
                drain_wave_tasks(&arenas, &schedule, &next_task, strategy, inner_sweeps, wave);
                end_barrier.wait();
            }
        }));
    }

    let capacity = NonZeroUsize::new(params.measured_waves.max(1)).expect("non-zero ring");
    let mut ring = SampleRing::new(capacity);
    let mut counters: Option<HardwareCounterSession> = None;
    let mut wall_start = clock.now();

    for wave in 0..total_waves {
        if wave == params.warmup_waves {
            counters = Some(HardwareCounterSession::start());
            wall_start = clock.now();
        }
        next_task.store(0, Ordering::Release);
        start_barrier.wait();
        let t0 = clock.now();
        drain_wave_tasks(arenas, &schedule, &next_task, strategy, inner_sweeps, wave);
        end_barrier.wait();
        let t1 = clock.now();
        if wave >= params.warmup_waves {
            ring.record(clock.delta_ns(t0, t1));
        }
    }

    let wall_end = clock.now();
    for handle in handles {
        handle.join().expect("aliasing worker joined");
    }

    let wall_ns = clock.delta_ns(wall_start, wall_end);
    let total_ops = (params.measured_waves * tasks_per_wave) as u64;
    let lines_per_task = (arenas.window_bytes / arenas.set_stride_bytes).max(1);
    let touched_per_task = lines_per_task
        .saturating_mul(arenas.cache_line_bytes)
        .saturating_mul(inner_sweeps) as u64;
    let bytes_moved = touched_per_task.saturating_mul(total_ops);
    let counter_snapshot = counters
        .expect("counters started")
        .finish(bytes_moved, wall_ns);
    let latency = ring.summarize(wall_ns, total_ops);

    ArmReport {
        arm: arm_name,
        working_set_bytes: arenas.window_bytes * block_count,
        latency,
        counters: counter_snapshot,
        detail: json!({
            "block_count": block_count,
            "workers": workers,
            "per_block_window_bytes": arenas.window_bytes,
            "set_stride_bytes": arenas.set_stride_bytes,
            "shared_low_addr_bits": arenas.shared_low_bits,
            "color_step_bytes": arenas.color_step_bytes,
            "blob_store_blocks_verified": arenas.blob_store_blocks,
        }),
    }
}

fn drain_wave_tasks(
    arenas: &KvArenaSet,
    schedule: &[usize],
    next_task: &AtomicUsize,
    strategy: DispatchStrategy,
    inner_sweeps: usize,
    wave: usize,
) {
    loop {
        let slot = next_task.fetch_add(1, Ordering::Relaxed);
        if slot >= schedule.len() {
            break;
        }
        let block_idx = schedule[slot];
        black_box(arenas.sweep_task(block_idx, strategy, inner_sweeps, wave));
    }
}

fn build_task_schedule(
    block_count: usize,
    tasks_per_wave: usize,
    strategy: DispatchStrategy,
) -> Vec<usize> {
    match strategy {
        DispatchStrategy::FifoWorkStealing => {
            (0..tasks_per_wave).map(|i| i % block_count).collect()
        }
        DispatchStrategy::StaggeredColorAware => {
            // Coprime permutation across rounds with no adjacent duplicates.
            let step = if block_count > 2 { 3 } else { 1 };
            let mut out = Vec::with_capacity(tasks_per_wave);
            for idx in 0..tasks_per_wave {
                let round = idx / block_count;
                let pos = idx % block_count;
                let mut block = (pos * step + round * 2) % block_count;
                if out.last().copied() == Some(block) && block_count > 1 {
                    block = (block + 1) % block_count;
                }
                out.push(block);
            }
            out
        }
    }
}
