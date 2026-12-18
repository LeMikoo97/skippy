use std::collections::{HashMap, HashSet, VecDeque};
use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use serde::Deserialize;
use serde_json::json;
use skippy_cache::{
    ExactStatePayload, L2Origin, L2Tier, L3CacheManager, L3Tier, StoreLimits, UnifiedRadixCache,
    l2_cache_key, segment_digest,
};
use skippy_scheduler::{
    CacheAffinity, CacheAwareCandidate, PriorityPassovers, StageCacheAffinity,
    order_cache_aware_candidates,
};

use super::clock::{MonotonicClock, SampleRing, Ticks};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "mooncake-model-v1";
const STATE_ID: &str = "mooncake-state-v1";
const NAMESPACE: &str = "mooncake-replay";
const WAVE_SIZE: usize = 8;

/// Standard Mooncake JSONL trace record (compatible with `ci/inference-pr-trace.jsonl`
/// and upstream Mooncake `conversation_trace.jsonl` / `toolagent_trace.jsonl`).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct MooncakeRecord {
    #[serde(default)]
    pub(crate) timestamp: u64,
    #[serde(default)]
    pub(crate) session_id: Option<String>,
    pub(crate) input_length: usize,
    #[serde(default)]
    pub(crate) output_length: usize,
    #[serde(default)]
    pub(crate) hash_ids: Vec<u64>,
}

impl MooncakeRecord {
    fn token_path(&self, fallback_id: usize) -> Vec<i32> {
        if self.hash_ids.is_empty() {
            return vec![1, (fallback_id as i32).saturating_add(10)];
        }
        // Map 64-bit Mooncake block hashes into positive non-zero i32 prefix
        // coordinates for `UnifiedRadixCache` and `L3Tier`.
        self.hash_ids
            .iter()
            .map(|&hash| ((hash & 0x7fff_ffff) as i32).max(1))
            .collect()
    }
}

pub(crate) struct MooncakeReplayParams {
    pub(crate) mode: &'static str,
    pub(crate) trace_path: PathBuf,
    pub(crate) max_requests: usize,
    pub(crate) block_bytes: usize,
    pub(crate) l2_budget_blocks: usize,
    pub(crate) thresholds: ThresholdSpec,
}

impl MooncakeReplayParams {
    pub(crate) fn ci_smoke() -> Self {
        let trace_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ci/inference-pr-trace.jsonl");
        Self {
            mode: "ci-smoke",
            trace_path,
            max_requests: 64,
            block_bytes: 8 * 1024,
            l2_budget_blocks: 16,
            thresholds: ThresholdSpec {
                max_p99_p50_ratio: None,
                max_p99_inflation_pct: None,
                min_throughput_delta_pct: None,
                strict_enforcement: false,
            }
            .with_env_overrides(),
        }
    }

    pub(crate) fn full_hardware() -> Self {
        let trace_path = std::env::var("SKIPPY_BENCH_MOONCAKE_TRACE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../evals/skippy-cache-mooncake-trace.jsonl")
            });
        let max_requests = std::env::var("SKIPPY_BENCH_MOONCAKE_MAX_REQUESTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(512);
        Self {
            mode: "full-hardware",
            trace_path,
            max_requests,
            block_bytes: 32 * 1024,
            // Bound L2 to ~24 blocks so multi-turn sessions spill to L3 and
            // revisit older sessions through genuine L3 -> L2 restores.
            l2_budget_blocks: 24,
            thresholds: ThresholdSpec {
                max_p99_p50_ratio: None,
                max_p99_inflation_pct: None,
                min_throughput_delta_pct: None,
                strict_enforcement: false,
            }
            .with_env_overrides(),
        }
    }
}

#[derive(Debug)]
struct TraceSummary {
    requests: usize,
    unique_blocks: usize,
    total_blocks: usize,
    total_input_tokens: usize,
    block_reuse_pct: f64,
}

fn load_mooncake_trace(path: &Path, max_requests: usize) -> (Vec<MooncakeRecord>, TraceSummary) {
    let file = std::fs::File::open(path)
        .unwrap_or_else(|err| panic!("open Mooncake trace {}: {err}", path.display()));
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    let mut seen_blocks = HashSet::new();
    let mut total_blocks = 0usize;
    let mut total_input_tokens = 0usize;

    for (line_no, line) in reader.lines().enumerate() {
        let line = line.expect("read Mooncake trace line");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: MooncakeRecord = serde_json::from_str(trimmed).unwrap_or_else(|err| {
            panic!(
                "parse Mooncake trace {}:{}: {err}",
                path.display(),
                line_no + 1
            )
        });
        for &h in &rec.hash_ids {
            seen_blocks.insert(h);
        }
        total_blocks += rec.hash_ids.len();
        total_input_tokens += rec.input_length;
        records.push(rec);
        if records.len() >= max_requests {
            break;
        }
    }
    assert!(
        !records.is_empty(),
        "Mooncake trace {} contained no records",
        path.display()
    );
    let block_reuse_pct = if total_blocks == 0 {
        0.0
    } else {
        ((total_blocks.saturating_sub(seen_blocks.len())) as f64) * 100.0 / (total_blocks as f64)
    };
    let summary = TraceSummary {
        requests: records.len(),
        unique_blocks: seen_blocks.len(),
        total_blocks,
        total_input_tokens,
        block_reuse_pct,
    };
    (records, summary)
}

#[derive(Clone)]
struct ReplayRequest {
    id: usize,
    tokens: Vec<i32>,
    l2_key: String,
    payload_bytes: usize,
}

fn prepare_requests(records: &[MooncakeRecord], block_bytes: usize) -> Vec<ReplayRequest> {
    records
        .iter()
        .enumerate()
        .map(|(id, rec)| {
            let tokens = rec.token_path(id);
            let blocks = tokens.len().clamp(1, 8);
            let payload_bytes = (blocks * block_bytes).min(1024 * 1024);
            let l2_key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &tokens);
            let _ = (rec.timestamp, &rec.session_id, rec.output_length);
            ReplayRequest {
                id,
                tokens,
                l2_key,
                payload_bytes,
            }
        })
        .collect()
}

pub(crate) fn run(params: MooncakeReplayParams) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let (records, trace_summary) = load_mooncake_trace(&params.trace_path, params.max_requests);
    let requests = prepare_requests(&records, params.block_bytes);

    let fifo = run_fifo_replay(&requests, &params, &topology, &clock, &trace_summary);
    let aware = run_residency_aware_replay(&requests, &params, &topology, &clock, &trace_summary);
    let delta = DeltaSummary::compare(&fifo, &aware);
    let violations = params.thresholds.evaluate(&delta);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "mooncake_trace_replay".to_string(),
        mode: params.mode.to_string(),
        topology,
        arms: vec![fifo, aware],
        deltas: vec![delta],
        thresholds: params.thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

#[derive(Default)]
struct TierCounters {
    l1_l2_hits: u64,
    l3_hits: u64,
    cold_misses: u64,
    l2_evictions: u64,
    l3_spills: u64,
    bytes_moved: u64,
}

fn open_tiers(
    tempdir: &ScopedTempDir,
    params: &MooncakeReplayParams,
) -> (UnifiedRadixCache<String, ()>, Arc<L2Tier>, Arc<L3Tier>) {
    let l2_budget = (params.l2_budget_blocks as u64).saturating_mul(params.block_bytes as u64);
    let l2 = Arc::new(L2Tier::new(l2_budget.max(1024 * 1024)));
    let l3_budget = (l2_budget.saturating_mul(16)).max(16 * 1024 * 1024);
    let manager = L3CacheManager::acquire(tempdir.path(), StoreLimits::new(l3_budget, 0))
        .expect("acquire L3CacheManager for Mooncake replay");
    let l3 = Arc::new(manager.tier_for_model(
        MODEL_ID.to_string(),
        STATE_ID.to_string(),
        params.block_bytes.max(4096),
    ));
    (UnifiedRadixCache::new(), l2, l3)
}

fn run_fifo_replay(
    requests: &[ReplayRequest],
    params: &MooncakeReplayParams,
    topology: &CacheTopology,
    clock: &MonotonicClock,
    trace_summary: &TraceSummary,
) -> ArmReport {
    let tempdir = ScopedTempDir::new("mooncake-fifo");
    let (mut radix, l2, l3) = open_tiers(&tempdir, params);
    let mut ring = SampleRing::new(NonZeroUsize::new(requests.len().max(1)).expect("non-zero"));
    let mut counts = TierCounters::default();
    let mut payload_cache: HashMap<usize, (String, ExactStatePayload)> = HashMap::new();

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for wave in requests.chunks(WAVE_SIZE) {
        let wave_arrive = clock.now();
        for req in wave {
            let l2_hit = radix
                .peek_resident(NAMESPACE, &req.tokens)
                .and_then(|hit| l2.get(&hit.value));
            if let Some(hit) = l2_hit {
                let rebuilt = hit.to_payload();
                black_box(touch_payload(&rebuilt, topology.cache_line_bytes));
                counts.l1_l2_hits += 1;
                counts.bytes_moved += hit.payload.byte_len();
            } else if let Some(loc) = l3
                .locate_longest(NAMESPACE, &req.tokens, 1)
                .expect("locate Mooncake L3")
            {
                let fill = l3.load(&loc).expect("load Mooncake L3");
                black_box(touch_payload(&fill.payload, topology.cache_line_bytes));
                let _ = l2.admit_payload(
                    req.l2_key.clone(),
                    fill.token_count,
                    &loc.manifest_key,
                    &fill.payload,
                    None,
                    L2Origin::FromL3,
                );
                let _ = radix.insert_resident(
                    NAMESPACE,
                    &req.tokens,
                    fill.payload_bytes,
                    req.l2_key.clone(),
                );
                counts.l3_hits += 1;
                counts.bytes_moved += fill.payload_bytes;
            } else {
                let (digest, payload) = payload_cache.entry(req.id).or_insert_with(|| {
                    let bytes = deterministic_bytes(req.id as u64 + 1, req.payload_bytes);
                    let digest = segment_digest(&bytes);
                    (digest, ExactStatePayload::full_state(bytes))
                });
                if let Ok(evicted) = l2.admit_payload(
                    req.l2_key.clone(),
                    req.tokens.len() as u64,
                    digest,
                    payload,
                    None,
                    L2Origin::Direct,
                ) {
                    counts.l2_evictions += evicted.len() as u64;
                }
                let _ = radix.insert_resident(
                    NAMESPACE,
                    &req.tokens,
                    req.payload_bytes as u64,
                    req.l2_key.clone(),
                );
                let _ = l3.spill(NAMESPACE, &req.tokens, payload, None, None);
                counts.cold_misses += 1;
                counts.l3_spills += 1;
                counts.bytes_moved += req.payload_bytes as u64;
            }
            ring.record(clock.delta_ns(wave_arrive, clock.now()));
        }
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    build_arm_report(
        "mooncake_fifo_residency_blind",
        params,
        trace_summary,
        ring.summarize(wall_ns, requests.len() as u64),
        counters.finish(counts.bytes_moved, wall_ns),
        &counts,
        wall_ns,
    )
}

enum BgJob {
    RestoreL3 {
        req: ReplayRequest,
        manifest_key: String,
        loc: skippy_cache::L3Location,
    },
    SpillCold {
        req: ReplayRequest,
        payload: ExactStatePayload,
    },
}

struct BgOutcome {
    l3_hit: bool,
    spilled: bool,
    evictions: u64,
    bytes: u64,
    tokens: Vec<i32>,
    l2_key: String,
}

fn spawn_mooncake_bg_worker(
    l2: Arc<L2Tier>,
    l3: Arc<L3Tier>,
) -> (
    mpsc::Sender<BgJob>,
    mpsc::Receiver<BgOutcome>,
    std::thread::JoinHandle<()>,
) {
    let (tx, rx) = mpsc::channel::<BgJob>();
    let (done_tx, done_rx) = mpsc::channel::<BgOutcome>();
    let handle = std::thread::spawn(move || {
        apply_thread_placement(ThreadRole::ColdStaging);
        while let Ok(job) = rx.recv() {
            match job {
                BgJob::RestoreL3 {
                    req,
                    manifest_key,
                    loc,
                } => {
                    if let Ok(fill) = l3.load(&loc) {
                        let evictions = l2
                            .admit_payload(
                                req.l2_key.clone(),
                                fill.token_count,
                                &manifest_key,
                                &fill.payload,
                                None,
                                L2Origin::FromL3,
                            )
                            .map_or(0, |e| e.len() as u64);
                        let _ = done_tx.send(BgOutcome {
                            l3_hit: true,
                            spilled: false,
                            evictions,
                            bytes: fill.payload_bytes,
                            tokens: req.tokens,
                            l2_key: req.l2_key,
                        });
                    }
                }
                BgJob::SpillCold { req, payload } => {
                    let spilled = l3
                        .spill(NAMESPACE, &req.tokens, &payload, None, None)
                        .is_ok();
                    let _ = done_tx.send(BgOutcome {
                        l3_hit: false,
                        spilled,
                        evictions: 0,
                        bytes: req.payload_bytes as u64,
                        tokens: req.tokens,
                        l2_key: req.l2_key,
                    });
                }
            }
        }
    });
    (tx, done_rx, handle)
}

struct QueuedMooncakeReq {
    req: ReplayRequest,
    enqueued_turn: u64,
    passover_mark: u64,
    arrive: Ticks,
}

fn run_residency_aware_replay(
    requests: &[ReplayRequest],
    params: &MooncakeReplayParams,
    topology: &CacheTopology,
    clock: &MonotonicClock,
    trace_summary: &TraceSummary,
) -> ArmReport {
    let tempdir = ScopedTempDir::new("mooncake-aware");
    let (mut radix, l2, l3) = open_tiers(&tempdir, params);
    let (bg_tx, done_rx, bg_handle) = spawn_mooncake_bg_worker(Arc::clone(&l2), Arc::clone(&l3));

    let mut ring = SampleRing::new(NonZeroUsize::new(requests.len().max(1)).expect("non-zero"));
    let mut counts = TierCounters::default();
    let mut passovers = PriorityPassovers::default();
    let mut queue = VecDeque::<QueuedMooncakeReq>::new();

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();

    for (turn, wave) in requests.chunks(WAVE_SIZE).enumerate() {
        let wave_arrive = clock.now();
        for req in wave {
            let is_hot = radix
                .peek_resident(NAMESPACE, &req.tokens)
                .is_some_and(|hit| l2.peek(&hit.value).is_some());
            let prio = u64::from(is_hot);
            queue.push_back(QueuedMooncakeReq {
                req: req.clone(),
                enqueued_turn: turn as u64,
                passover_mark: passovers.mark(prio),
                arrive: wave_arrive,
            });
        }
        drain_aware_wave(
            &mut queue,
            turn as u64,
            &mut radix,
            &l2,
            &l3,
            &bg_tx,
            &mut passovers,
            topology.cache_line_bytes,
            clock,
            &mut ring,
            &mut counts,
        );
        drain_bg_outcomes(&done_rx, &mut radix, &mut counts);
    }

    let hot_wall_ns = clock.delta_ns(wall_start, clock.now());
    drop(bg_tx);
    bg_handle.join().expect("mooncake bg worker joined");
    drain_bg_outcomes(&done_rx, &mut radix, &mut counts);
    let end_to_end_wall_ns = clock.delta_ns(wall_start, clock.now());

    build_arm_report(
        "mooncake_residency_aware_async",
        params,
        trace_summary,
        ring.summarize(hot_wall_ns, requests.len() as u64),
        counters.finish(counts.bytes_moved, end_to_end_wall_ns),
        &counts,
        end_to_end_wall_ns,
    )
}

#[allow(clippy::too_many_arguments)]
fn drain_aware_wave(
    queue: &mut VecDeque<QueuedMooncakeReq>,
    turn: u64,
    radix: &mut UnifiedRadixCache<String, ()>,
    l2: &L2Tier,
    l3: &L3Tier,
    bg_tx: &mpsc::Sender<BgJob>,
    passovers: &mut PriorityPassovers,
    cache_line_bytes: usize,
    clock: &MonotonicClock,
    ring: &mut SampleRing,
    counts: &mut TierCounters,
) {
    let items: Vec<QueuedMooncakeReq> = queue.drain(..).collect();
    let scored: Vec<(u64, CacheAffinity)> = items
        .iter()
        .map(|q| {
            let matched = radix
                .peek_resident(NAMESPACE, &q.req.tokens)
                .filter(|hit| l2.peek(&hit.value).is_some())
                .map_or(0, |hit| hit.matched_tokens);
            let prio = u64::from(matched > 0);
            let affinity = CacheAffinity::from_stage(StageCacheAffinity {
                stage_index: 0,
                matched_tokens: matched * 512,
                prefill_cost_per_token: 4,
                restore_cost: if matched > 0 { 0 } else { 8192 },
                cache_epoch: 1,
            });
            (prio, affinity)
        })
        .collect();

    let order = order_cache_aware_candidates(
        items
            .iter()
            .enumerate()
            .map(|(index, q)| CacheAwareCandidate {
                index,
                priority: scored[index].0,
                affinity: &scored[index].1,
                prompt_tokens: &q.req.tokens,
                enqueued_turn: q.enqueued_turn,
                order: q.req.id as u64,
                passed_over: passovers.passed_over(scored[index].0, q.passover_mark),
            }),
        turn,
        4096,
        true,
    );

    let mut slots: Vec<Option<QueuedMooncakeReq>> = items.into_iter().map(Some).collect();
    for idx in order {
        let Some(q) = slots[idx].take() else {
            continue;
        };
        passovers.record_selection(scored[idx].0);
        let l2_hit = radix
            .peek_resident(NAMESPACE, &q.req.tokens)
            .and_then(|hit| l2.get(&hit.value));
        if let Some(hit) = l2_hit {
            let rebuilt = hit.to_payload();
            black_box(touch_payload(&rebuilt, cache_line_bytes));
            counts.l1_l2_hits += 1;
            counts.bytes_moved += hit.payload.byte_len();
            ring.record(clock.delta_ns(q.arrive, clock.now()));
        } else if let Some(loc) = l3
            .locate_longest(NAMESPACE, &q.req.tokens, 1)
            .expect("locate Mooncake L3")
        {
            let manifest_key = loc.manifest_key.clone();
            let _ = bg_tx.send(BgJob::RestoreL3 {
                req: q.req,
                manifest_key,
                loc,
            });
            ring.record(clock.delta_ns(q.arrive, clock.now()));
        } else {
            let bytes = deterministic_bytes(q.req.id as u64 + 1, q.req.payload_bytes);
            let digest = segment_digest(&bytes);
            let payload = ExactStatePayload::full_state(bytes);
            if let Ok(evicted) = l2.admit_payload(
                q.req.l2_key.clone(),
                q.req.tokens.len() as u64,
                &digest,
                &payload,
                None,
                L2Origin::Direct,
            ) {
                counts.l2_evictions += evicted.len() as u64;
            }
            let _ = radix.insert_resident(
                NAMESPACE,
                &q.req.tokens,
                q.req.payload_bytes as u64,
                q.req.l2_key.clone(),
            );
            let _ = bg_tx.send(BgJob::SpillCold {
                req: q.req,
                payload,
            });
            counts.cold_misses += 1;
            ring.record(clock.delta_ns(q.arrive, clock.now()));
        }
    }
}

fn drain_bg_outcomes(
    done_rx: &mpsc::Receiver<BgOutcome>,
    radix: &mut UnifiedRadixCache<String, ()>,
    counts: &mut TierCounters,
) {
    while let Ok(out) = done_rx.try_recv() {
        if out.l3_hit {
            counts.l3_hits += 1;
            let _ = radix.insert_resident(NAMESPACE, &out.tokens, out.bytes, out.l2_key);
        }
        if out.spilled {
            counts.l3_spills += 1;
        }
        counts.l2_evictions += out.evictions;
        counts.bytes_moved += out.bytes;
    }
}

fn touch_payload(payload: &ExactStatePayload, cache_line_bytes: usize) -> u64 {
    let ExactStatePayload::FullState { bytes } = payload else {
        return 0;
    };
    let slice = bytes.as_cow().expect("mooncake payload bytes");
    let stride = cache_line_bytes.max(64);
    let mut acc = 0u64;
    for chunk in slice.chunks(stride) {
        if chunk.len() >= 8 {
            acc = acc.wrapping_add(u64::from_le_bytes(chunk[..8].try_into().expect("8B")));
        }
    }
    acc
}

fn build_arm_report(
    arm: &str,
    params: &MooncakeReplayParams,
    trace: &TraceSummary,
    latency: super::metrics::LatencySummary,
    counters: super::counters::HardwareCounterSnapshot,
    counts: &TierCounters,
    end_to_end_wall_ns: u64,
) -> ArmReport {
    ArmReport {
        arm: arm.to_string(),
        working_set_bytes: params.l2_budget_blocks * params.block_bytes,
        latency,
        counters,
        detail: json!({
            "trace_source": params.trace_path.display().to_string(),
            "requests_replayed": trace.requests,
            "unique_blocks": trace.unique_blocks,
            "total_blocks": trace.total_blocks,
            "total_input_tokens": trace.total_input_tokens,
            "prefix_block_reuse_pct": trace.block_reuse_pct,
            "l1_l2_hits": counts.l1_l2_hits,
            "l3_hits": counts.l3_hits,
            "cold_misses": counts.cold_misses,
            "l2_evictions": counts.l2_evictions,
            "l3_spills": counts.l3_spills,
            "end_to_end_wall_ns": end_to_end_wall_ns,
        }),
    }
}
