//! Typed speculative scheduling policies: adaptive block sizing, ragged draft
//! batch formation, and equal-width verification batch selection.
//!
//! All state is instance-owned inside [`SpeculativeBlockPolicy`] rather than
//! process-global `OnceLock` registries, so tests and concurrent runtimes never
//! share mutable state implicitly.

use std::collections::HashMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::step_plan::VerifyBatchCapability;
pub use crate::step_plan::VerifyWidthCapacity;

/// Positions tracked for per-position acceptance; longer blocks reuse the last.
const MAX_TRACKED_POSITIONS: usize = 16;
/// Weight kept per new observation by the decayed estimates.
const DECAY: f64 = 0.97;
/// Prior acceptance and its weight in pseudo-observations.
const PRIOR_ACCEPTANCE: f64 = 0.6;
const PRIOR_WEIGHT: f64 = 2.0;
/// Every this many windows, the choice is nudged to keep the cost fit spread.
const EXPLORE_EVERY: u64 = 8;
const EXPLORE_STEP: usize = 2;
/// Measured serial steps needed before serial decoding may be chosen.
pub const MIN_SERIAL_SAMPLES: f64 = 2.0;
/// Weight, in windows, a request gives the shared acceptance it starts from.
const SEED_ACCEPTANCE_WEIGHT: f64 = 4.0;
/// Keep a concurrent cohort on one width long enough to share verification
/// and collect costs before selecting another width.
const ALIGNED_WINDOWS_PER_LANE: u64 = 8;
/// Serial tokens between speculative probes when adaptive sizing pauses drafting.
pub const ADAPTIVE_PROBE_INTERVAL: u64 = 16;
/// Draft count used when probing out of a paused serial phase.
pub const ADAPTIVE_PROBE_DRAFTS: usize = 2;
/// Upper bound on speculative gather coalesce window for in-band drafts.
pub const SPECULATIVE_COALESCE_WINDOW_CAP: Duration = Duration::from_micros(300);
/// Default upper bound on verification gather wait when peers are drafting on
/// an off-primary accelerator (e.g. second GPU, NPU, or ANE).
pub const DEFAULT_OFF_PRIMARY_GATHER_CAP: Duration = Duration::from_millis(10);
/// Additive jitter margin applied on top of predicted off-primary draft ETA so
/// normal tail variance above an EWMA mean does not prematurely fire a
/// singleton verify right before a peer arrives.
pub const OFF_PRIMARY_ETA_JITTER_MARGIN: Duration = Duration::from_millis(1);

pub use skippy_offload::{
    AdaptivePauseToken, DraftExecutionMode, OffloadQueueEta as OffPrimaryQueueEta,
};

/// Execution domain separating independent speculative cost models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpeculativeCostDomain {
    #[default]
    LocalSerial,
    SharedInBand,
    OffPrimaryWave,
    SplitStageZero,
}

impl SpeculativeCostDomain {
    /// Returns `true` for shared-cohort domains where `serial_micros` and
    /// `verify_micros` measure amortised per-lane service compute rather than
    /// raw single-lane wall-clock elapsed time.
    pub const fn is_service_cost(self) -> bool {
        matches!(self, Self::SharedInBand | Self::OffPrimaryWave)
    }
}

/// Typed key partitioning learned speculative cost and acceptance by model,
/// execution domain, and lane concurrency.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpeculativeBucketKey {
    pub model: SpeculativeModelKey,
    pub domain: SpeculativeCostDomain,
    pub lanes: NonZeroUsize,
}

impl SpeculativeBucketKey {
    pub const fn new(
        model: SpeculativeModelKey,
        domain: SpeculativeCostDomain,
        lanes: NonZeroUsize,
    ) -> Self {
        Self {
            model,
            domain,
            lanes,
        }
    }
}

/// Configurable wave gather caps, jitter margins, and alignment epochs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativeWaveConfig {
    pub in_band_coalesce_cap: Duration,
    pub off_primary_gather_cap: Duration,
    pub eta_jitter_margin: Duration,
    pub aligned_windows_per_lane: NonZeroU64,
}

impl Default for SpeculativeWaveConfig {
    fn default() -> Self {
        Self {
            in_band_coalesce_cap: SPECULATIVE_COALESCE_WINDOW_CAP,
            off_primary_gather_cap: DEFAULT_OFF_PRIMARY_GATHER_CAP,
            eta_jitter_margin: OFF_PRIMARY_ETA_JITTER_MARGIN,
            aligned_windows_per_lane: NonZeroU64::new(ALIGNED_WINDOWS_PER_LANE)
                .expect("ALIGNED_WINDOWS_PER_LANE is non-zero"),
        }
    }
}

/// Partitioning strategy across concurrent speculative verification waves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WavePartitionMode {
    /// Flush immediately as a single-lane streaming wave without waiting for peers.
    StreamingSingle,
    /// Partition compatible lanes into two ping-pong waves (`ceil(c / 2)`) so one
    /// wave verifies on the primary device while the peer wave drafts off-primary.
    #[default]
    PingPongHalf,
    /// Gather all compatible lanes into a single full-cohort verification barrier.
    FullCohort,
}

/// Typed cohort wave partition derived from a [`SpeculativeWavePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CohortWavePartition {
    FullCohort,
    MultiWave(NonZeroUsize),
    StreamingSingle,
}

impl CohortWavePartition {
    /// Overlap-wave divisor to record for multi-lane cohorts, or `None` for
    /// [`Self::StreamingSingle`] so singleton streaming cannot overwrite the
    /// off-primary batcher's wave divisor.
    pub const fn cohort_waves(self) -> Option<NonZeroUsize> {
        match self {
            Self::FullCohort => Some(NonZeroUsize::MIN),
            Self::MultiWave(waves) => Some(waves),
            Self::StreamingSingle => None,
        }
    }
}

/// Row-scaling cost model for primary-device verification forwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyRowCostModel {
    /// Linear marginal cost per verified token row (`per_row * total_rows`).
    DenseLinear { per_row: Duration },
    /// Concave MoE expert-fanout saturation (`saturation_cost * (1 - exp(-total_rows / tau))`).
    MoeConcave {
        tau: NonZeroU32,
        saturation_cost: Duration,
    },
}

impl VerifyRowCostModel {
    pub const ZERO_LINEAR: Self = Self::DenseLinear {
        per_row: Duration::ZERO,
    };

    pub const fn is_measured(self) -> bool {
        match self {
            Self::DenseLinear { per_row } => !per_row.is_zero(),
            Self::MoeConcave {
                saturation_cost, ..
            } => !saturation_cost.is_zero(),
        }
    }

    pub fn rows_cost_micros(self, total_rows: usize) -> f64 {
        if total_rows == 0 {
            return 0.0;
        }
        match self {
            Self::DenseLinear { per_row } => {
                (total_rows as f64) * (per_row.as_secs_f64() * 1_000_000.0)
            }
            Self::MoeConcave {
                tau,
                saturation_cost,
            } => {
                if saturation_cost.is_zero() {
                    return 0.0;
                }
                let frac = 1.0 - (-(total_rows as f64) / f64::from(tau.get())).exp();
                (saturation_cost.as_secs_f64() * 1_000_000.0) * frac
            }
        }
    }
}

/// Primary-device verification and output-head projection cost profile.
///
/// Models one primary verification wave of `k` lanes (each verifying `w` rows)
/// as `verify_base + verify_per_lane * k + row_model(k * w)` plus batched
/// output-head projection `head_project_base + head_project_per_lane * k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimaryVerifyCostProfile {
    verify_base: Duration,
    verify_per_lane: Duration,
    row_model: VerifyRowCostModel,
    head_project_base: Duration,
    head_project_per_lane: Duration,
}

impl Default for PrimaryVerifyCostProfile {
    fn default() -> Self {
        Self::UNMEASURED
    }
}

impl PrimaryVerifyCostProfile {
    pub const UNMEASURED: Self = Self {
        verify_base: Duration::ZERO,
        verify_per_lane: Duration::ZERO,
        row_model: VerifyRowCostModel::ZERO_LINEAR,
        head_project_base: Duration::ZERO,
        head_project_per_lane: Duration::ZERO,
    };

    pub const fn from_measurements(
        verify_base: Duration,
        verify_per_lane: Duration,
        row_model: VerifyRowCostModel,
        head_project_base: Duration,
        head_project_per_lane: Duration,
    ) -> Self {
        Self {
            verify_base,
            verify_per_lane,
            row_model,
            head_project_base,
            head_project_per_lane,
        }
    }

    pub const fn verify_base(self) -> Duration {
        self.verify_base
    }

    pub const fn verify_per_lane(self) -> Duration {
        self.verify_per_lane
    }

    pub const fn row_model(self) -> VerifyRowCostModel {
        self.row_model
    }

    pub const fn head_project_base(self) -> Duration {
        self.head_project_base
    }

    pub const fn head_project_per_lane(self) -> Duration {
        self.head_project_per_lane
    }

    /// True when at least one primary verification or projection cost term is non-zero.
    pub const fn is_measured(self) -> bool {
        !self.verify_base.is_zero()
            || !self.verify_per_lane.is_zero()
            || self.row_model.is_measured()
            || !self.head_project_base.is_zero()
            || !self.head_project_per_lane.is_zero()
    }

    fn fixed_overhead_micros(self) -> f64 {
        self.verify_base
            .saturating_add(self.head_project_base)
            .as_secs_f64()
            * 1_000_000.0
    }

    pub fn wave_cost_micros(self, lanes: usize, width: usize) -> f64 {
        let per_lane = self
            .verify_per_lane
            .saturating_add(self.head_project_per_lane)
            .as_secs_f64()
            * 1_000_000.0;
        let total_rows = lanes.saturating_mul(width);
        self.fixed_overhead_micros()
            + (lanes as f64) * per_lane
            + self.row_model.rows_cost_micros(total_rows)
    }
}

/// Whether the primary device has other ready work alongside the verify cohort.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrimaryDeviceActivity {
    #[default]
    Busy,
    OtherwiseIdle,
}

/// Compatible-width verification cohort visibility for [`plan_verify_gather`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerifyCohortSnapshot {
    /// Verification row width (`drafts + 1`) of the cohort head, if any.
    pub head_width: Option<NonZeroUsize>,
    /// Queued verifications compatible with `head_width` that can batch together.
    pub compatible_queued: usize,
    /// Maximum compatible-width lanes permitted in one primary verification forward.
    pub max_compatible_queued: Option<VerifyWidthCapacity>,
    /// Off-primary drafts currently in flight compatible with `head_width`.
    pub compatible_in_flight: usize,
    /// Optional explicit count of speculating lanes sharing `head_width`.
    pub compatible_speculating: Option<usize>,
    /// Whether the primary device has no other work ready besides this verify cohort.
    pub primary_activity: PrimaryDeviceActivity,
}

/// Scheduler-visible snapshot used to size a verification wave and gather wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffPrimaryDraftSnapshot {
    pub speculating_lanes: usize,
    pub queued_verifications: usize,
    pub in_flight_off_primary: usize,
    pub next_completion_eta: Option<Duration>,
    pub queue_eta: Option<OffPrimaryQueueEta>,
    pub off_primary_max_batch_lanes: NonZeroUsize,
    pub max_verify_lanes: NonZeroUsize,
    pub base_decode_window: Duration,
    pub wave_config: SpeculativeWaveConfig,
    pub cohort: Option<VerifyCohortSnapshot>,
    pub verify_cost: PrimaryVerifyCostProfile,
}

/// Pure wave-cohort gather decision for the next verification forward.
///
/// Fields are sealed behind validated constructors so inconsistent states such
/// as `PingPongHalf` with `overlap_waves == 1` (`MultiWave(1)`) are
/// unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativeWavePlan {
    verify_target: NonZeroUsize,
    gather_window: Duration,
    overlap_waves: NonZeroUsize,
    partition_mode: WavePartitionMode,
}

impl SpeculativeWavePlan {
    /// Single-lane streaming plan (`cohort_lanes <= 1`, `verify_target = 1`, `overlap_waves = 1`).
    pub const fn streaming_single(gather_window: Duration) -> Self {
        Self {
            verify_target: NonZeroUsize::MIN,
            gather_window,
            overlap_waves: NonZeroUsize::MIN,
            partition_mode: WavePartitionMode::StreamingSingle,
        }
    }

    /// Single-wave full-cohort barrier (`overlap_waves = 1`).
    /// Degrades to [`Self::streaming_single`] when `verify_target == 1`.
    pub const fn full_cohort(verify_target: NonZeroUsize, gather_window: Duration) -> Self {
        if verify_target.get() <= 1 {
            Self::streaming_single(gather_window)
        } else {
            Self {
                verify_target,
                gather_window,
                overlap_waves: NonZeroUsize::MIN,
                partition_mode: WavePartitionMode::FullCohort,
            }
        }
    }

    /// Multi-wave overlap plan (`overlap_waves >= 2`). Returns `None` if
    /// `overlap_waves < 2` or if `partition_mode == WavePartitionMode::FullCohort`.
    pub const fn multi_wave(
        verify_target: NonZeroUsize,
        gather_window: Duration,
        overlap_waves: NonZeroUsize,
        partition_mode: WavePartitionMode,
    ) -> Option<Self> {
        if overlap_waves.get() < 2 {
            return None;
        }
        match partition_mode {
            WavePartitionMode::FullCohort => None,
            WavePartitionMode::PingPongHalf | WavePartitionMode::StreamingSingle => Some(Self {
                verify_target,
                gather_window,
                overlap_waves,
                partition_mode,
            }),
        }
    }

    /// Constructs a valid plan from `(verify_target, gather_window, overlap_waves)`.
    /// Selects `PingPongHalf` when `overlap_waves >= 2`, `FullCohort` when
    /// `overlap_waves == 1 && verify_target >= 2`, and `StreamingSingle` otherwise.
    pub const fn from_wave_counts(
        verify_target: NonZeroUsize,
        gather_window: Duration,
        overlap_waves: NonZeroUsize,
    ) -> Self {
        if overlap_waves.get() >= 2 {
            Self {
                verify_target,
                gather_window,
                overlap_waves,
                partition_mode: WavePartitionMode::PingPongHalf,
            }
        } else {
            Self::full_cohort(verify_target, gather_window)
        }
    }

    /// Returns a copy of this plan with an updated `gather_window`.
    pub const fn with_gather_window(mut self, gather_window: Duration) -> Self {
        self.gather_window = gather_window;
        self
    }

    pub const fn verify_target(&self) -> NonZeroUsize {
        self.verify_target
    }

    pub const fn gather_window(&self) -> Duration {
        self.gather_window
    }

    pub const fn overlap_waves(&self) -> NonZeroUsize {
        self.overlap_waves
    }

    pub const fn partition_mode(&self) -> WavePartitionMode {
        self.partition_mode
    }

    /// Returns [`CohortWavePartition::MultiWave`] whenever `overlap_waves >= 2`
    /// (including `N = 2` `1 + 1` ping-pong with `verify_target == 1`), reserving
    /// [`CohortWavePartition::StreamingSingle`] strictly for `cohort_lanes <= 1`.
    pub const fn cohort_wave_partition(&self) -> CohortWavePartition {
        if self.overlap_waves.get() >= 2 {
            CohortWavePartition::MultiWave(self.overlap_waves)
        } else {
            match self.partition_mode {
                WavePartitionMode::FullCohort => CohortWavePartition::FullCohort,
                WavePartitionMode::PingPongHalf => {
                    CohortWavePartition::MultiWave(self.overlap_waves)
                }
                WavePartitionMode::StreamingSingle => CohortWavePartition::StreamingSingle,
            }
        }
    }
}

/// Duration in microseconds of one off-primary draft batch dispatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct BatchDraftCostMicros(f64);

impl BatchDraftCostMicros {
    pub const ZERO: Self = Self(0.0);

    pub fn new(micros: f64) -> Self {
        if micros.is_finite() && micros > 0.0 {
            Self(micros)
        } else {
            Self::ZERO
        }
    }

    pub fn from_duration(duration: Duration) -> Self {
        Self::new(duration.as_secs_f64() * 1_000_000.0)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Amortised per-lane cost in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct PerLaneCostMicros(f64);

impl PerLaneCostMicros {
    pub const ZERO: Self = Self(0.0);

    pub fn new(micros: f64) -> Self {
        if micros.is_finite() && micros > 0.0 {
            Self(micros)
        } else {
            Self::ZERO
        }
    }

    pub const fn get(self) -> f64 {
        self.0
    }

    pub fn saturating_add(self, other: Self) -> Self {
        Self::new(self.0 + other.0)
    }

    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }
}

/// Shared off-primary batched-dispatch timing math used by both
/// [`plan_verify_gather`] and [`OffPrimaryCycleContext::effective_cycle_micros`].
pub struct OffPrimaryWaveTiming;

impl OffPrimaryWaveTiming {
    pub const fn batch_dispatches(lanes: usize, batch_lanes: NonZeroUsize) -> usize {
        lanes.div_ceil(batch_lanes.get())
    }

    pub const fn dispatches_for_lanes(
        lanes: usize,
        batch_lanes: NonZeroUsize,
        slots: NonZeroUsize,
    ) -> usize {
        Self::batch_dispatches(lanes, batch_lanes).div_ceil(slots.get())
    }

    pub fn wave_draft_micros(
        lanes: usize,
        batch_lanes: NonZeroUsize,
        slots: NonZeroUsize,
        batch_cost: BatchDraftCostMicros,
    ) -> f64 {
        (Self::dispatches_for_lanes(lanes, batch_lanes, slots) as f64) * batch_cost.get()
    }

    pub fn per_lane_draft_micros(
        wave_lanes: NonZeroUsize,
        batch_lanes: NonZeroUsize,
        slots: NonZeroUsize,
        batch_cost: BatchDraftCostMicros,
    ) -> PerLaneCostMicros {
        let wave_us = Self::wave_draft_micros(wave_lanes.get(), batch_lanes, slots, batch_cost);
        PerLaneCostMicros::new(wave_us / wave_lanes.get() as f64)
    }
}

const fn effective_off_primary_slots(queue_eta: OffPrimaryQueueEta) -> usize {
    match (queue_eta.effective_model_slots, queue_eta.device_slots) {
        (Some(model), Some(device)) => {
            let m = model.get();
            let d = device.get();
            if m < d { m } else { d }
        }
        (Some(model), None) => model.get(),
        (None, Some(device)) => device.get(),
        (None, None) => 1,
    }
}

fn nth_completion_eta(
    needed: usize,
    queue_eta: OffPrimaryQueueEta,
    next_completion_eta: Option<Duration>,
    max_batch_lanes: NonZeroUsize,
) -> Option<Duration> {
    if needed == 0 {
        return Some(Duration::ZERO);
    }
    let slots = effective_off_primary_slots(queue_eta);
    let batch = max_batch_lanes.get();
    let first = queue_eta
        .earliest_remaining
        .or(queue_eta.ewma_service_time)
        .or(next_completion_eta)?;
    let lanes_per_wave = slots.saturating_mul(batch);
    let in_parallel = queue_eta
        .active_dispatches
        .min(slots)
        .max(1)
        .saturating_mul(batch);
    let extra_waves = needed.saturating_sub(in_parallel).div_ceil(lanes_per_wave);
    let wave_service = queue_eta.ewma_service_time.unwrap_or(first);
    Some(first.saturating_add(
        wave_service.saturating_mul(u32::try_from(extra_waves).unwrap_or(u32::MAX)),
    ))
}

fn gather_wait_for_target(
    snapshot: &OffPrimaryDraftSnapshot,
    target: usize,
    queued: usize,
    in_flight: usize,
    base_window: Duration,
    primary_otherwise_idle: bool,
) -> (Option<Duration>, Duration) {
    if queued >= target || in_flight == 0 {
        return (Some(Duration::ZERO), Duration::ZERO);
    }
    let needed = (target - queued).min(in_flight);
    let expected = if let Some(queue_eta) = snapshot.queue_eta {
        nth_completion_eta(
            needed,
            queue_eta,
            snapshot.next_completion_eta,
            snapshot.off_primary_max_batch_lanes,
        )
    } else {
        let needed_waves = needed.div_ceil(snapshot.off_primary_max_batch_lanes.get());
        let needed_u32 = u32::try_from(needed_waves).unwrap_or(u32::MAX);
        snapshot
            .next_completion_eta
            .map(|eta| eta.saturating_mul(needed_u32))
    };
    let cap = snapshot.wave_config.off_primary_gather_cap.max(base_window);
    let raw_wait = expected.map_or(base_window, |expected| {
        expected
            .saturating_add(expected / 4)
            .saturating_add(snapshot.wave_config.eta_jitter_margin)
            .clamp(base_window, cap)
    });
    let wait = if primary_otherwise_idle && snapshot.verify_cost.is_measured() {
        let saved_launches = target.saturating_sub(queued.max(1)) as f64;
        let marginal_gain_us =
            (saved_launches * snapshot.verify_cost.fixed_overhead_micros()).max(0.0);
        let marginal_gain =
            Duration::try_from_secs_f64(marginal_gain_us / 1_000_000.0).unwrap_or(Duration::MAX);
        raw_wait.min(marginal_gain)
    } else {
        raw_wait
    };
    (expected, wait)
}

struct CohortCostEval<'a> {
    snapshot: &'a OffPrimaryDraftSnapshot,
    cohort_lanes: usize,
    head_width: usize,
    slots: NonZeroUsize,
    max_batch_lanes: NonZeroUsize,
    draft_batch_cost: BatchDraftCostMicros,
    queued: usize,
    in_flight: usize,
    base_window: Duration,
    primary_otherwise_idle: bool,
}

impl<'a> CohortCostEval<'a> {
    fn draft_wave_us(&self, lanes: usize) -> f64 {
        OffPrimaryWaveTiming::wave_draft_micros(
            lanes,
            self.max_batch_lanes,
            self.slots,
            self.draft_batch_cost,
        )
    }

    fn gather_wait(&self, target: usize) -> (Option<Duration>, Duration) {
        gather_wait_for_target(
            self.snapshot,
            target,
            self.queued,
            self.in_flight,
            self.base_window,
            self.primary_otherwise_idle,
        )
    }

    fn cycle_cost_us(
        &self,
        target: usize,
        expected_wait: Option<Duration>,
        raw_wait: Duration,
    ) -> (f64, f64) {
        let num_waves = self.cohort_lanes.div_ceil(target);
        let (steady_cycle_us, primary_verify_us) = if num_waves <= 1 {
            let draft_us = self.draft_wave_us(target);
            let verify_us = self
                .snapshot
                .verify_cost
                .wave_cost_micros(target, self.head_width);
            (draft_us + verify_us, verify_us)
        } else if num_waves == 2 {
            let peer = self.cohort_lanes.saturating_sub(target).max(1);
            let d1 = self.draft_wave_us(target);
            let d2 = self.draft_wave_us(peer);
            let v1 = self
                .snapshot
                .verify_cost
                .wave_cost_micros(target, self.head_width);
            let v2 = self
                .snapshot
                .verify_cost
                .wave_cost_micros(peer, self.head_width);
            (v1.max(d2) + v2.max(d1), v1 + v2)
        } else {
            let full_waves = self.cohort_lanes / target;
            let rem = self.cohort_lanes % target;
            let total_verify = (full_waves as f64)
                * self
                    .snapshot
                    .verify_cost
                    .wave_cost_micros(target, self.head_width)
                + if rem > 0 {
                    self.snapshot
                        .verify_cost
                        .wave_cost_micros(rem, self.head_width)
                } else {
                    0.0
                };
            let total_batches = full_waves
                .saturating_mul(OffPrimaryWaveTiming::batch_dispatches(
                    target,
                    self.max_batch_lanes,
                ))
                .saturating_add(OffPrimaryWaveTiming::batch_dispatches(
                    rem,
                    self.max_batch_lanes,
                ));
            let total_draft =
                (total_batches.div_ceil(self.slots.get()) as f64) * self.draft_batch_cost.get();
            (total_verify.max(total_draft), total_verify)
        };
        let idle_penalty_us =
            if self.primary_otherwise_idle && self.queued < target && self.in_flight > 0 {
                let expected_us = expected_wait.unwrap_or(raw_wait).as_secs_f64() * 1_000_000.0;
                let saved_launches = target.saturating_sub(self.queued.max(1)) as f64;
                let marginal_gain_us =
                    saved_launches * self.snapshot.verify_cost.fixed_overhead_micros();
                (expected_us - marginal_gain_us).max(0.0)
            } else {
                0.0
            };
        (steady_cycle_us + idle_penalty_us, primary_verify_us)
    }
}

/// Plans target lane count, wave partition mode, and bounded gather wait for
/// speculative verification.
///
/// For `InBand` drafting, compatible lanes coalesce into one wave bounded by
/// `wave_config.in_band_coalesce_cap`. For `OffPrimary` drafting with `>= 2`
/// compatible lanes, candidate wave partitions (`StreamingSingle`, `PingPongHalf`,
/// `FullCohort`) are evaluated against off-primary queue capacity (`effective_model_slots`)
/// and primary verification/head-projection cost when measured (defaulting to
/// `PingPongHalf` when unmeasured). Gather wait is zero when the target is met or
/// no compatible-width peer is in flight, and is bounded by marginal batching gain
/// when `primary_otherwise_idle`.
pub fn plan_verify_gather(
    mode: DraftExecutionMode,
    snapshot: OffPrimaryDraftSnapshot,
) -> SpeculativeWavePlan {
    let one = NonZeroUsize::MIN;
    let max_lanes = snapshot.max_verify_lanes.get();
    let base_window = snapshot
        .base_decode_window
        .min(snapshot.wave_config.in_band_coalesce_cap);
    let cohort = snapshot.cohort;
    let max_compatible = cohort
        .and_then(|co| co.max_compatible_queued)
        .map_or(max_lanes, |cap| cap.max_lanes().get().min(max_lanes))
        .max(1);

    match mode {
        DraftExecutionMode::InBand => {
            let queued = cohort.map_or(snapshot.queued_verifications, |co| co.compatible_queued);
            let cohort_lanes = cohort.and_then(|co| co.compatible_speculating).map_or_else(
                || snapshot.speculating_lanes.max(queued),
                |cs| cs.max(queued),
            );
            let target = cohort_lanes.max(1).min(max_compatible);
            let gather_window = if queued >= target {
                Duration::ZERO
            } else {
                base_window
            };
            SpeculativeWavePlan::full_cohort(
                NonZeroUsize::new(target).unwrap_or(one),
                gather_window,
            )
        }
        DraftExecutionMode::OffPrimary => {
            let queued = cohort.map_or(snapshot.queued_verifications, |co| co.compatible_queued);
            let in_flight =
                cohort.map_or(snapshot.in_flight_off_primary, |co| co.compatible_in_flight);
            let cohort_lanes = cohort.and_then(|co| co.compatible_speculating).map_or_else(
                || snapshot.speculating_lanes.max(queued),
                |cs| cs.max(queued),
            );
            if cohort_lanes <= 1 {
                return SpeculativeWavePlan::streaming_single(Duration::ZERO);
            }
            let primary_otherwise_idle = cohort
                .is_some_and(|co| co.primary_activity == PrimaryDeviceActivity::OtherwiseIdle);
            let k_half = cohort_lanes.div_ceil(2).min(max_compatible).max(1);
            if !snapshot.verify_cost.is_measured() {
                let (_, gather_window) = gather_wait_for_target(
                    &snapshot,
                    k_half,
                    queued,
                    in_flight,
                    base_window,
                    primary_otherwise_idle,
                );
                let overlap_waves =
                    NonZeroUsize::new(cohort_lanes.div_ceil(k_half).max(1)).unwrap_or(one);
                return SpeculativeWavePlan::from_wave_counts(
                    NonZeroUsize::new(k_half).unwrap_or(one),
                    gather_window,
                    overlap_waves,
                );
            }

            let eval = CohortCostEval {
                snapshot: &snapshot,
                cohort_lanes,
                head_width: cohort
                    .and_then(|co| co.head_width)
                    .map_or(1, NonZeroUsize::get),
                slots: NonZeroUsize::new(snapshot.queue_eta.map_or(1, effective_off_primary_slots))
                    .unwrap_or(one),
                max_batch_lanes: snapshot.off_primary_max_batch_lanes,
                draft_batch_cost: snapshot
                    .queue_eta
                    .and_then(|eta| eta.ewma_service_time.or(eta.earliest_remaining))
                    .or(snapshot.next_completion_eta)
                    .map_or(
                        BatchDraftCostMicros::ZERO,
                        BatchDraftCostMicros::from_duration,
                    ),
                queued,
                in_flight,
                base_window,
                primary_otherwise_idle,
            };
            let k_slots = eval
                .slots
                .get()
                .min(cohort_lanes)
                .min(max_compatible)
                .max(1);
            let k_full = cohort_lanes.min(max_compatible).max(1);
            let mut candidates = [(WavePartitionMode::PingPongHalf, k_half); 4];
            let mut candidate_len = 1usize;
            for (mode, target) in [
                (WavePartitionMode::FullCohort, k_full),
                (WavePartitionMode::StreamingSingle, 1usize),
                (WavePartitionMode::PingPongHalf, k_slots),
            ] {
                if !candidates[..candidate_len]
                    .iter()
                    .any(|&(_, existing)| existing == target)
                {
                    candidates[candidate_len] = (mode, target);
                    candidate_len += 1;
                }
            }
            let mut best: Option<(f64, f64, Duration, WavePartitionMode, usize)> = None;
            for &(partition_mode, target) in &candidates[..candidate_len] {
                let (expected_wait, gather_window) = eval.gather_wait(target);
                let (cost_us, primary_verify_us) =
                    eval.cycle_cost_us(target, expected_wait, gather_window);
                let replace = match best {
                    None => true,
                    Some((best_cost, best_verify, best_wait, _, best_target)) => {
                        if cost_us + 1e-6 < best_cost {
                            true
                        } else if (cost_us - best_cost).abs() <= 1e-6 {
                            // Prefer lower primary-GPU verification work (larger batched wave)
                            // on tied steady-cycle cost so off-primary bottlenecks never shatter
                            // cohorts into unbatched singleton GPU forwards.
                            if primary_verify_us + 1e-6 < best_verify {
                                true
                            } else if (primary_verify_us - best_verify).abs() <= 1e-6 {
                                if !primary_otherwise_idle && target != best_target {
                                    target > best_target
                                } else {
                                    gather_window < best_wait
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                };
                if replace {
                    best = Some((
                        cost_us,
                        primary_verify_us,
                        gather_window,
                        partition_mode,
                        target,
                    ));
                }
            }
            let (_, _, gather_window, partition_mode, target) =
                best.expect("at least one partition candidate");
            let verify_target = NonZeroUsize::new(target).unwrap_or(one);
            let overlap_waves =
                NonZeroUsize::new(cohort_lanes.div_ceil(target).max(1)).unwrap_or(one);
            if overlap_waves.get() >= 2 {
                SpeculativeWavePlan::multi_wave(
                    verify_target,
                    gather_window,
                    overlap_waves,
                    match partition_mode {
                        WavePartitionMode::FullCohort => WavePartitionMode::PingPongHalf,
                        other => other,
                    },
                )
                .expect("overlap_waves >= 2 yields valid multi-wave plan")
            } else {
                SpeculativeWavePlan::full_cohort(verify_target, gather_window)
            }
        }
    }
}

/// Cap the speculative gather window to `SPECULATIVE_COALESCE_WINDOW_CAP`.
pub fn speculative_gather_window(decode_window: Duration) -> Duration {
    decode_window.min(SPECULATIVE_COALESCE_WINDOW_CAP)
}

/// Draft coalescing yields immediately when verification work is already queued.
pub const fn should_yield_draft_coalesce(pending_verifications: usize) -> bool {
    pending_verifications > 0
}

/// Typed key identifying a draft model within [`SpeculativeBlockPolicy`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpeculativeModelKey(Arc<Path>);

impl SpeculativeModelKey {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self(Arc::from(path.as_ref()))
    }

    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for SpeculativeModelKey {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl From<PathBuf> for SpeculativeModelKey {
    fn from(path: PathBuf) -> Self {
        Self(Arc::from(path.into_boxed_path()))
    }
}

impl From<&Path> for SpeculativeModelKey {
    fn from(path: &Path) -> Self {
        Self(Arc::from(path))
    }
}

impl From<Arc<Path>> for SpeculativeModelKey {
    fn from(path: Arc<Path>) -> Self {
        Self(path)
    }
}

/// Active concurrency load key `(lanes, generation_epoch)` used to avoid mixing
/// cross-load wall-clock timings into the same regression bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpeculativeLoad {
    pub lanes: NonZeroUsize,
    pub generation: u64,
}

impl SpeculativeLoad {
    pub const fn new(lanes: NonZeroUsize, generation: u64) -> Self {
        Self { lanes, generation }
    }
}

/// Speculative block-sizing decision for one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockChoice {
    /// Decode a single token serially without drafting.
    SerialDecode,
    /// Propose this many draft tokens for the next verification window.
    Draft(NonZeroUsize),
}

impl BlockChoice {
    pub const fn draft_count(self) -> usize {
        match self {
            Self::SerialDecode => 0,
            Self::Draft(count) => count.get(),
        }
    }

    pub const fn draft_tokens(self) -> Option<NonZeroUsize> {
        match self {
            Self::SerialDecode => None,
            Self::Draft(count) => Some(count),
        }
    }

    pub const fn is_serial(self) -> bool {
        matches!(self, Self::SerialDecode)
    }
}

/// Whether concurrent lanes align their speculative block widths on shared epochs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindowAlignment {
    #[default]
    Independent,
    CohortAligned,
}

/// Whether verification batch selection may skip a singleton queue head to
/// form a multi-lane batch behind it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SingletonPolicy {
    #[default]
    PreserveHeadOrder,
    AllowSkipOnce,
}

/// Invalid draft/acceptance counts for a completed speculative verify window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidDraftOutcome {
    AcceptedExceedsDrafts {
        drafts: NonZeroUsize,
        accepted: usize,
    },
    VerifyRowsOverflow {
        drafts: NonZeroUsize,
    },
}

impl fmt::Display for InvalidDraftOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::AcceptedExceedsDrafts { drafts, accepted } => {
                write!(
                    f,
                    "accepted drafts ({accepted}) exceeded drafted tokens ({drafts})"
                )
            }
            Self::VerifyRowsOverflow { drafts } => {
                write!(f, "verify rows overflow for drafted tokens ({drafts})")
            }
        }
    }
}

impl std::error::Error for InvalidDraftOutcome {}

/// Validated draft and acceptance counts for one completed verify window,
/// enforcing `accepted <= drafts` and non-overflowing `verify_rows = drafts + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DraftOutcome {
    drafts: NonZeroUsize,
    accepted: usize,
}

impl DraftOutcome {
    pub const fn new(drafts: NonZeroUsize, accepted: usize) -> Result<Self, InvalidDraftOutcome> {
        if accepted > drafts.get() {
            return Err(InvalidDraftOutcome::AcceptedExceedsDrafts { drafts, accepted });
        }
        if drafts.checked_add(1).is_none() {
            return Err(InvalidDraftOutcome::VerifyRowsOverflow { drafts });
        }
        Ok(Self { drafts, accepted })
    }

    pub const fn drafts(self) -> NonZeroUsize {
        self.drafts
    }

    pub const fn accepted(self) -> usize {
        self.accepted
    }

    /// Committed tokens produced by this window (`accepted + 1` anchor/bonus token).
    pub const fn committed(self) -> NonZeroUsize {
        match NonZeroUsize::new(self.accepted + 1) {
            Some(committed) => committed,
            None => unreachable!(),
        }
    }

    /// Verification rows evaluated for this window (`drafts + 1`).
    pub const fn verify_rows(self) -> NonZeroUsize {
        match self.drafts.checked_add(1) {
            Some(rows) => rows,
            None => unreachable!(),
        }
    }
}

/// Validation failure when constructing [`SpeculativeCycleCosts`] or [`VerifyObservation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyObservationError {
    InvalidOutcome(InvalidDraftOutcome),
    InvalidTiming { field: &'static str },
}

impl fmt::Display for VerifyObservationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOutcome(err) => err.fmt(f),
            Self::InvalidTiming { field } => {
                write!(
                    f,
                    "speculative timing field '{field}' must be finite and non-negative"
                )
            }
        }
    }
}

impl std::error::Error for VerifyObservationError {}

impl From<InvalidDraftOutcome> for VerifyObservationError {
    fn from(err: InvalidDraftOutcome) -> Self {
        Self::InvalidOutcome(err)
    }
}

fn validate_non_negative_micros(
    value: f64,
    field: &'static str,
) -> Result<f64, VerifyObservationError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(VerifyObservationError::InvalidTiming { field })
    }
}

/// Additional per-lane speculative cycle costs beyond raw verify and draft service.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeculativeCycleCosts {
    off_primary_queue_micros: f64,
    head_project_micros: f64,
    coalesce_wait_micros: f64,
    repair_micros: f64,
}

impl SpeculativeCycleCosts {
    pub const ZERO: Self = Self {
        off_primary_queue_micros: 0.0,
        head_project_micros: 0.0,
        coalesce_wait_micros: 0.0,
        repair_micros: 0.0,
    };

    pub fn new(
        off_primary_queue_micros: f64,
        head_project_micros: f64,
        coalesce_wait_micros: f64,
        repair_micros: f64,
    ) -> Result<Self, VerifyObservationError> {
        Ok(Self {
            off_primary_queue_micros: validate_non_negative_micros(
                off_primary_queue_micros,
                "off_primary_queue_micros",
            )?,
            head_project_micros: validate_non_negative_micros(
                head_project_micros,
                "head_project_micros",
            )?,
            coalesce_wait_micros: validate_non_negative_micros(
                coalesce_wait_micros,
                "coalesce_wait_micros",
            )?,
            repair_micros: validate_non_negative_micros(repair_micros, "repair_micros")?,
        })
    }

    pub const fn off_primary_queue_micros(self) -> f64 {
        self.off_primary_queue_micros
    }

    pub const fn head_project_micros(self) -> f64 {
        self.head_project_micros
    }

    pub const fn coalesce_wait_micros(self) -> f64 {
        self.coalesce_wait_micros
    }

    pub const fn repair_micros(self) -> f64 {
        self.repair_micros
    }
}

impl Default for SpeculativeCycleCosts {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Off-primary slot capacity, batch width, and wave-overlap context for adaptive block selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OffPrimaryCycleContext {
    /// Effective concurrent draft slots available for this model on the off-primary device.
    pub effective_model_slots: NonZeroUsize,
    /// Number of overlap waves across active lanes (`>= 2` for ping-pong, `1` for barrier).
    pub overlap_waves: NonZeroUsize,
    /// Active multi-lane off-primary batch width capped to the cohort size.
    pub batch_lanes: NonZeroUsize,
}

impl OffPrimaryCycleContext {
    /// Default cycle context matching legacy `mode`/`lanes` semantics.
    pub const fn default_for(mode: DraftExecutionMode, lanes: NonZeroUsize) -> Self {
        let two = NonZeroUsize::new(2).expect("2 is non-zero");
        let overlap_waves = match (mode, lanes.get() >= 2) {
            (DraftExecutionMode::OffPrimary, true) => two,
            _ => NonZeroUsize::MIN,
        };
        Self {
            effective_model_slots: NonZeroUsize::MIN,
            overlap_waves,
            batch_lanes: NonZeroUsize::MIN,
        }
    }

    /// Effective per-lane cycle duration combining primary verify work and
    /// off-primary batched draft service under this context's wave overlap.
    pub fn effective_cycle_micros(
        self,
        lanes: NonZeroUsize,
        primary_cycle: PerLaneCostMicros,
        off_primary_queue: PerLaneCostMicros,
        batch_draft_cost: BatchDraftCostMicros,
    ) -> PerLaneCostMicros {
        let overlapped = lanes.get() >= 2 && self.overlap_waves.get() >= 2;
        let wave_lanes = if overlapped {
            NonZeroUsize::new(lanes.get().div_ceil(self.overlap_waves.get()))
                .unwrap_or(NonZeroUsize::MIN)
        } else {
            lanes
        };
        let draft_per_lane = OffPrimaryWaveTiming::per_lane_draft_micros(
            wave_lanes,
            self.batch_lanes,
            self.effective_model_slots,
            batch_draft_cost,
        );
        let off_primary_cycle = off_primary_queue.saturating_add(draft_per_lane);
        let combined = if overlapped {
            off_primary_cycle.max(primary_cycle)
        } else {
            off_primary_cycle.saturating_add(primary_cycle)
        };
        combined.max(PerLaneCostMicros::new(1.0))
    }
}

impl Default for OffPrimaryCycleContext {
    fn default() -> Self {
        Self {
            effective_model_slots: NonZeroUsize::MIN,
            overlap_waves: NonZeroUsize::MIN,
            batch_lanes: NonZeroUsize::MIN,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct DecayedMean {
    weight: f64,
    sum: f64,
}

impl DecayedMean {
    fn observe(&mut self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        self.weight = self.weight * DECAY + 1.0;
        self.sum = self.sum * DECAY + value;
    }

    fn mean(self) -> f64 {
        if self.weight > 0.0 {
            self.sum / self.weight
        } else {
            0.0
        }
    }

    fn measured(self, min_samples: f64) -> bool {
        self.weight >= min_samples * DECAY.powi(2)
    }
}

/// Decayed least-squares fit of `time = intercept + slope * rows`, plus mean
/// draft, serial, and full-cycle off-primary overhead costs.
#[derive(Clone, Debug, Default)]
pub struct BlockCost {
    weight: f64,
    sum_rows: f64,
    sum_time: f64,
    sum_rows_sq: f64,
    sum_rows_time: f64,
    draft: DecayedMean,
    serial: DecayedMean,
    off_primary_queue: DecayedMean,
    head_project: DecayedMean,
    coalesce_wait: DecayedMean,
    repair: DecayedMean,
}

impl BlockCost {
    pub fn observe_serial(&mut self, micros: f64) {
        self.serial.observe(micros);
    }

    pub fn serial_measured(&self) -> bool {
        self.serial.measured(MIN_SERIAL_SAMPLES)
    }

    pub fn serial_micros(&self) -> Option<f64> {
        self.serial_measured().then(|| self.serial.mean())
    }

    pub fn observe_verify(&mut self, rows: NonZeroUsize, micros: f64) {
        if !micros.is_finite() || micros < 0.0 {
            return;
        }
        let rows = rows.get() as f64;
        self.weight = self.weight * DECAY + 1.0;
        self.sum_rows = self.sum_rows * DECAY + rows;
        self.sum_time = self.sum_time * DECAY + micros;
        self.sum_rows_sq = self.sum_rows_sq * DECAY + rows * rows;
        self.sum_rows_time = self.sum_rows_time * DECAY + rows * micros;
    }

    pub fn observe_draft(&mut self, micros: f64) {
        self.draft.observe(micros);
    }

    pub fn observe_cycle_costs(&mut self, costs: SpeculativeCycleCosts) {
        self.off_primary_queue
            .observe(costs.off_primary_queue_micros());
        self.head_project.observe(costs.head_project_micros());
        self.coalesce_wait.observe(costs.coalesce_wait_micros());
        self.repair.observe(costs.repair_micros());
    }

    pub fn draft_micros(&self) -> f64 {
        self.draft.mean()
    }

    pub fn off_primary_queue_micros(&self) -> f64 {
        self.off_primary_queue.mean()
    }

    pub fn head_project_micros(&self) -> f64 {
        self.head_project.mean()
    }

    pub fn coalesce_wait_micros(&self) -> f64 {
        self.coalesce_wait.mean()
    }

    pub fn repair_micros(&self) -> f64 {
        self.repair.mean()
    }

    pub fn verify_micros(&self, rows: usize) -> Option<f64> {
        if self.weight <= 0.0 {
            return None;
        }
        let mean_rows = self.sum_rows / self.weight;
        let mean_time = self.sum_time / self.weight;
        let variance = self.sum_rows_sq / self.weight - mean_rows * mean_rows;
        if variance < 1e-6 {
            return None;
        }
        let covariance = self.sum_rows_time / self.weight - mean_rows * mean_time;
        let slope = (covariance / variance).max(0.0);
        let intercept = (mean_time - slope * mean_rows).max(0.0);
        Some((intercept + slope * rows as f64).max(1.0))
    }

    /// Decayed mean verification time once at least two verify windows have
    /// been observed, used when `max_drafts <= 2` has zero row variance.
    pub fn mean_verify_micros(&self) -> Option<f64> {
        (self.weight >= MIN_SERIAL_SAMPLES * DECAY.powi(2))
            .then(|| (self.sum_time / self.weight).max(1.0))
    }
}

/// Per-position conditional acceptance: probability draft `i` is accepted given
/// draft `i - 1` was accepted.
#[derive(Clone, Copy, Debug)]
pub struct Acceptance {
    accepted: [f64; MAX_TRACKED_POSITIONS],
    reached: [f64; MAX_TRACKED_POSITIONS],
}

impl Default for Acceptance {
    fn default() -> Self {
        Self {
            accepted: [PRIOR_ACCEPTANCE * PRIOR_WEIGHT; MAX_TRACKED_POSITIONS],
            reached: [PRIOR_WEIGHT; MAX_TRACKED_POSITIONS],
        }
    }
}

impl Acceptance {
    /// Records a validated draft/acceptance outcome for one verify window.
    pub fn observe(&mut self, outcome: DraftOutcome) {
        let drafts = outcome.drafts().get();
        let accepted = outcome.accepted();
        let reached = (accepted + 1).min(drafts).min(MAX_TRACKED_POSITIONS);
        for position in 0..reached {
            self.reached[position] = self.reached[position] * DECAY + 1.0;
            let hit = if position < accepted { 1.0 } else { 0.0 };
            self.accepted[position] = self.accepted[position] * DECAY + hit;
        }
    }

    /// Caps per-position evidence so a new request adapts quickly to its own text.
    pub fn capped(mut self) -> Self {
        for (accepted, reached) in self.accepted.iter_mut().zip(self.reached.iter_mut()) {
            if *reached > SEED_ACCEPTANCE_WEIGHT {
                let scale = SEED_ACCEPTANCE_WEIGHT / *reached;
                *accepted *= scale;
                *reached = SEED_ACCEPTANCE_WEIGHT;
            }
        }
        self
    }

    fn conditional(&self, position: usize) -> f64 {
        let position = position.min(MAX_TRACKED_POSITIONS - 1);
        (self.accepted[position] / self.reached[position]).clamp(0.0, 1.0)
    }

    /// Expected committed tokens for `drafts`: accepted prefix plus the target's
    /// guaranteed bonus/correction token.
    pub fn expected_tokens(&self, drafts: usize) -> f64 {
        let mut survive = 1.0;
        let mut expected = 1.0;
        for position in 0..drafts {
            survive *= self.conditional(position);
            expected += survive;
        }
        expected
    }
}

/// Chooses the block length maximising expected committed tokens per microsecond.
/// Returns [`BlockChoice::SerialDecode`] only when measured serial decoding beats
/// every block length (or when `max_drafts == 0`).
pub fn choose_block(
    cost: &BlockCost,
    acceptance: &Acceptance,
    max_drafts: usize,
    window_index: u64,
) -> BlockChoice {
    choose_block_with_mode(
        cost,
        acceptance,
        max_drafts,
        window_index,
        NonZeroUsize::MIN,
        DraftExecutionMode::InBand,
    )
}

/// Load- and execution-mode-aware block length selection.
///
/// Under concurrent load (`lanes > 1`), initial warmup probes stay within
/// `{min(max_drafts, 2), min(max_drafts, 4)}` (and hold `max_drafts` steady
/// when `max_drafts <= 2` so `w2` cohorts do not fracture) before the verify
/// cost slope is measured. When `mode == DraftExecutionMode::OffPrimary` with
/// `lanes >= 2` and `>= 2` overlap waves, draft service overlaps peer verify.
pub fn choose_block_with_mode(
    cost: &BlockCost,
    acceptance: &Acceptance,
    max_drafts: usize,
    window_index: u64,
    lanes: NonZeroUsize,
    mode: DraftExecutionMode,
) -> BlockChoice {
    choose_block_with_context(
        cost,
        acceptance,
        max_drafts,
        window_index,
        lanes,
        mode,
        OffPrimaryCycleContext::default_for(mode, lanes),
    )
}

fn cycle_step_micros(
    cost: &BlockCost,
    verify_micros: f64,
    lanes: NonZeroUsize,
    mode: DraftExecutionMode,
    domain: SpeculativeCostDomain,
    context: OffPrimaryCycleContext,
) -> f64 {
    let (coalesce_wait, off_primary_queue) = if domain.is_service_cost() {
        // Shared service-cost domains compare amortised per-lane compute against
        // amortised `serial_micros` (`lock_hold / batch_size`). Intra-wave dispatch
        // queueing and peer-wave verify waits are already modeled by
        // `OffPrimaryWaveTiming::per_lane_draft_micros` and wave overlap.
        (0.0, 0.0)
    } else {
        (cost.coalesce_wait_micros(), cost.off_primary_queue_micros())
    };
    let primary_cycle = PerLaneCostMicros::new(
        verify_micros + cost.head_project_micros() + cost.repair_micros() + coalesce_wait,
    );
    match mode {
        DraftExecutionMode::InBand => (cost.draft_micros() + primary_cycle.get()).max(1.0),
        DraftExecutionMode::OffPrimary => context
            .effective_cycle_micros(
                lanes,
                primary_cycle,
                PerLaneCostMicros::new(off_primary_queue),
                BatchDraftCostMicros::new(cost.draft_micros()),
            )
            .get(),
    }
}

/// Full-cycle, slot-capacity-, and wave-overlap-aware block length selection
/// under [`SpeculativeCostDomain::LocalSerial`].
pub fn choose_block_with_context(
    cost: &BlockCost,
    acceptance: &Acceptance,
    max_drafts: usize,
    window_index: u64,
    lanes: NonZeroUsize,
    mode: DraftExecutionMode,
    context: OffPrimaryCycleContext,
) -> BlockChoice {
    choose_block_for_domain_with_context(
        cost,
        acceptance,
        max_drafts,
        window_index,
        lanes,
        mode,
        SpeculativeCostDomain::LocalSerial,
        context,
    )
}

/// Full-cycle, domain-, slot-capacity-, and wave-overlap-aware block length selection.
#[allow(clippy::too_many_arguments)]
pub fn choose_block_for_domain_with_context(
    cost: &BlockCost,
    acceptance: &Acceptance,
    max_drafts: usize,
    window_index: u64,
    lanes: NonZeroUsize,
    mode: DraftExecutionMode,
    domain: SpeculativeCostDomain,
    context: OffPrimaryCycleContext,
) -> BlockChoice {
    let Some(max_drafts_nz) = NonZeroUsize::new(max_drafts) else {
        return BlockChoice::SerialDecode;
    };
    let draft_choice =
        |count: usize| BlockChoice::Draft(NonZeroUsize::new(count).expect("draft count >= 1"));
    let fixed_point_verify = (max_drafts <= 2)
        .then(|| {
            cost.verify_micros(max_drafts + 1)
                .or_else(|| cost.mean_verify_micros())
        })
        .flatten();
    if cost.verify_micros(1).is_none() && fixed_point_verify.is_none() {
        if lanes.get() > 1 {
            if max_drafts <= 2 {
                return BlockChoice::Draft(max_drafts_nz);
            }
            let (low, high) = (max_drafts.min(2), max_drafts.min(4));
            return draft_choice(if window_index.is_multiple_of(2) {
                high
            } else {
                low
            });
        }
        return draft_choice(if window_index.is_multiple_of(2) {
            max_drafts
        } else {
            max_drafts.div_ceil(2)
        });
    }
    let serial_rate = cost.serial_micros().map_or(0.0, |serial| 1.0 / serial);
    let mut best = (BlockChoice::SerialDecode, serial_rate);
    for drafts in 1..=max_drafts {
        let verify = cost.verify_micros(drafts + 1).or_else(|| {
            (max_drafts <= 2 && drafts == max_drafts)
                .then(|| cost.mean_verify_micros())
                .flatten()
        });
        let Some(verify) = verify else {
            continue;
        };
        let step_micros = cycle_step_micros(cost, verify, lanes, mode, domain, context);
        let rate = acceptance.expected_tokens(drafts) / step_micros;
        if rate > best.1 {
            best = (draft_choice(drafts), rate);
        }
    }
    let BlockChoice::Draft(chosen) = best.0 else {
        return BlockChoice::SerialDecode;
    };
    if window_index % EXPLORE_EVERY != EXPLORE_EVERY - 1 {
        return BlockChoice::Draft(chosen);
    }
    let explore_up = (window_index / EXPLORE_EVERY).is_multiple_of(2);
    let nudged = if explore_up {
        (chosen.get() + EXPLORE_STEP).min(max_drafts)
    } else {
        chosen.get().saturating_sub(EXPLORE_STEP).max(1)
    };
    draft_choice(nudged)
}

#[derive(Clone, Debug, Default)]
struct SharedBlockModel {
    cost: BlockCost,
    acceptance: Acceptance,
    windows: u64,
    choices: HashMap<(usize, DraftExecutionMode, bool, OffPrimaryCycleContext), (u64, BlockChoice)>,
}

/// Instance-owned adaptive block policy shared across active sessions of a
/// serving engine (replacing process-global `OnceLock` state).
#[derive(Clone, Debug, Default)]
pub struct SpeculativeBlockPolicy {
    models: HashMap<SpeculativeBucketKey, SharedBlockModel>,
}

impl SpeculativeBlockPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new per-request adaptive session seeded from this policy's
    /// shared model acceptance in [`SpeculativeCostDomain::LocalSerial`].
    pub fn start_session(
        &self,
        model: SpeculativeModelKey,
        load: SpeculativeLoad,
        alignment: WindowAlignment,
    ) -> AdaptiveBlockSession {
        self.start_session_for_domain(model, SpeculativeCostDomain::LocalSerial, load, alignment)
    }

    /// Creates a new per-request adaptive session scoped to `domain`.
    pub fn start_session_for_domain(
        &self,
        model: SpeculativeModelKey,
        domain: SpeculativeCostDomain,
        load: SpeculativeLoad,
        alignment: WindowAlignment,
    ) -> AdaptiveBlockSession {
        let bucket = SpeculativeBucketKey::new(model.clone(), domain, load.lanes);
        let acceptance = self
            .models
            .get(&bucket)
            .map(|shared| shared.acceptance.capped())
            .unwrap_or_default();
        AdaptiveBlockSession {
            model,
            domain,
            load,
            alignment,
            execution_mode: DraftExecutionMode::InBand,
            cycle_context: None,
            acceptance,
            windows: 0,
            paused: false,
            serial_since_probe: 0,
            probes: 0,
        }
    }

    fn entry_mut_bucket(&mut self, bucket: &SpeculativeBucketKey) -> &mut SharedBlockModel {
        self.models.entry(bucket.clone()).or_default()
    }

    /// Returns an epoch-aligned concurrent block choice for `(model, lanes, max_drafts)`.
    pub fn aligned_block(
        &mut self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
        max_drafts: usize,
    ) -> BlockChoice {
        self.aligned_block_for_mode(model, lanes, max_drafts, DraftExecutionMode::InBand)
    }

    /// Returns an epoch-aligned concurrent block choice accounting for draft execution mode.
    pub fn aligned_block_for_mode(
        &mut self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
        max_drafts: usize,
        mode: DraftExecutionMode,
    ) -> BlockChoice {
        let bucket =
            SpeculativeBucketKey::new(model.clone(), SpeculativeCostDomain::LocalSerial, lanes);
        self.aligned_block_for_bucket(&bucket, max_drafts, mode)
    }

    /// Returns an epoch-aligned concurrent block choice for `bucket`.
    pub fn aligned_block_for_bucket(
        &mut self,
        bucket: &SpeculativeBucketKey,
        max_drafts: usize,
        mode: DraftExecutionMode,
    ) -> BlockChoice {
        self.aligned_block_for_bucket_with_config(
            bucket,
            max_drafts,
            mode,
            SpeculativeWaveConfig::default(),
        )
    }

    /// Returns an epoch-aligned concurrent block choice for `bucket` using
    /// `wave_config.aligned_windows_per_lane`.
    pub fn aligned_block_for_bucket_with_config(
        &mut self,
        bucket: &SpeculativeBucketKey,
        max_drafts: usize,
        mode: DraftExecutionMode,
        wave_config: SpeculativeWaveConfig,
    ) -> BlockChoice {
        self.aligned_block_for_bucket_with_context(
            bucket,
            max_drafts,
            mode,
            wave_config,
            OffPrimaryCycleContext::default_for(mode, bucket.lanes),
        )
    }

    /// Returns an epoch-aligned concurrent block choice for `bucket` using
    /// explicit off-primary slot/wave cycle context.
    pub fn aligned_block_for_bucket_with_context(
        &mut self,
        bucket: &SpeculativeBucketKey,
        max_drafts: usize,
        mode: DraftExecutionMode,
        wave_config: SpeculativeWaveConfig,
        context: OffPrimaryCycleContext,
    ) -> BlockChoice {
        if max_drafts == 0 {
            return BlockChoice::SerialDecode;
        }
        let lanes = bucket.lanes;
        let shared = self.entry_mut_bucket(bucket);
        let cost_ready = shared.cost.verify_micros(1).is_some()
            || (max_drafts <= 2 && shared.cost.mean_verify_micros().is_some());
        let windows_per_lane = if cost_ready {
            wave_config.aligned_windows_per_lane.get()
        } else {
            2
        };
        let epoch_len = (lanes.get() as u64).saturating_mul(windows_per_lane);
        let epoch = shared.windows / epoch_len.max(1);
        let cache_key = (max_drafts, mode, cost_ready, context);
        if let Some(&(cached_epoch, choice)) = shared.choices.get(&cache_key)
            && cached_epoch == epoch
        {
            return choice;
        }
        let choice = choose_block_for_domain_with_context(
            &shared.cost,
            &shared.acceptance,
            max_drafts,
            epoch,
            lanes,
            mode,
            bucket.domain,
            context,
        );
        shared.choices.insert(cache_key, (epoch, choice));
        choice
    }

    /// Records a measured serial step for `(model, lanes)`.
    pub fn observe_serial(
        &mut self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
        micros: f64,
    ) {
        let bucket =
            SpeculativeBucketKey::new(model.clone(), SpeculativeCostDomain::LocalSerial, lanes);
        self.observe_serial_bucket(&bucket, micros);
    }

    /// Records a measured serial step directly against `bucket`.
    pub fn observe_serial_bucket(&mut self, bucket: &SpeculativeBucketKey, micros: f64) {
        self.entry_mut_bucket(bucket).cost.observe_serial(micros);
    }

    /// Records a verify window directly against `bucket`.
    pub fn observe_bucket(
        &mut self,
        bucket: &SpeculativeBucketKey,
        observation: VerifyObservation,
    ) {
        let shared = self.entry_mut_bucket(bucket);
        shared.acceptance.observe(observation.outcome());
        shared.windows += 1;
        if bucket.lanes == observation.load().lanes {
            shared
                .cost
                .observe_verify(observation.verify_rows(), observation.verify_micros());
            shared.cost.observe_draft(observation.draft_micros());
            shared.cost.observe_cycle_costs(observation.cycle_costs());
            shared.choices.retain(|_, (_, choice)| !choice.is_serial());
        }
    }

    /// Returns the learned cost model for `(model, lanes)` if present.
    pub fn cost(&self, model: &SpeculativeModelKey, lanes: NonZeroUsize) -> Option<&BlockCost> {
        self.cost_for_bucket(&SpeculativeBucketKey::new(
            model.clone(),
            SpeculativeCostDomain::LocalSerial,
            lanes,
        ))
    }

    /// Returns the learned cost model for `bucket` if present.
    pub fn cost_for_bucket(&self, bucket: &SpeculativeBucketKey) -> Option<&BlockCost> {
        self.models.get(bucket).map(|m| &m.cost)
    }

    /// Returns the aggregate acceptance model for `(model, lanes)` if present.
    pub fn acceptance(
        &self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
    ) -> Option<&Acceptance> {
        self.acceptance_for_bucket(&SpeculativeBucketKey::new(
            model.clone(),
            SpeculativeCostDomain::LocalSerial,
            lanes,
        ))
    }

    /// Returns the aggregate acceptance model for `bucket` if present.
    pub fn acceptance_for_bucket(&self, bucket: &SpeculativeBucketKey) -> Option<&Acceptance> {
        self.models.get(bucket).map(|m| &m.acceptance)
    }
}

/// Per-request adaptive block-sizing state driven against a [`SpeculativeBlockPolicy`].
#[derive(Clone, Debug)]
pub struct AdaptiveBlockSession {
    model: SpeculativeModelKey,
    domain: SpeculativeCostDomain,
    load: SpeculativeLoad,
    alignment: WindowAlignment,
    execution_mode: DraftExecutionMode,
    cycle_context: Option<OffPrimaryCycleContext>,
    acceptance: Acceptance,
    windows: u64,
    paused: bool,
    serial_since_probe: u64,
    probes: u64,
}

/// Validated outcome and timings of one completed speculative verify window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyObservation {
    load: SpeculativeLoad,
    outcome: DraftOutcome,
    verify_micros: f64,
    draft_micros: f64,
    cycle_costs: SpeculativeCycleCosts,
}

impl VerifyObservation {
    pub fn new(
        load: SpeculativeLoad,
        outcome: DraftOutcome,
        verify_micros: f64,
        draft_micros: f64,
        cycle_costs: SpeculativeCycleCosts,
    ) -> Result<Self, VerifyObservationError> {
        Ok(Self {
            load,
            outcome,
            verify_micros: validate_non_negative_micros(verify_micros, "verify_micros")?,
            draft_micros: validate_non_negative_micros(draft_micros, "draft_micros")?,
            cycle_costs,
        })
    }

    pub const fn load(self) -> SpeculativeLoad {
        self.load
    }

    pub const fn outcome(self) -> DraftOutcome {
        self.outcome
    }

    pub const fn verify_rows(self) -> NonZeroUsize {
        self.outcome.verify_rows()
    }

    pub const fn verify_micros(self) -> f64 {
        self.verify_micros
    }

    pub const fn draft_micros(self) -> f64 {
        self.draft_micros
    }

    pub const fn cycle_costs(self) -> SpeculativeCycleCosts {
        self.cycle_costs
    }
}

impl AdaptiveBlockSession {
    pub fn with_execution_mode(mut self, mode: DraftExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }

    pub fn with_cycle_context(mut self, context: OffPrimaryCycleContext) -> Self {
        self.cycle_context = Some(context);
        self
    }

    pub fn set_cycle_context(&mut self, context: Option<OffPrimaryCycleContext>) {
        self.cycle_context = context;
    }

    pub fn cycle_context(&self) -> OffPrimaryCycleContext {
        self.cycle_context.unwrap_or_else(|| {
            OffPrimaryCycleContext::default_for(self.execution_mode, self.load.lanes)
        })
    }

    pub fn execution_mode(&self) -> DraftExecutionMode {
        self.execution_mode
    }

    pub fn domain(&self) -> SpeculativeCostDomain {
        self.domain
    }

    pub fn bucket_key(&self) -> SpeculativeBucketKey {
        SpeculativeBucketKey::new(self.model.clone(), self.domain, self.load.lanes)
    }

    pub fn load(&self) -> SpeculativeLoad {
        self.load
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Mints a zero-sized capability token authorizing DFlash feature-capture
    /// suspension iff this adaptive session is currently paused.
    #[allow(clippy::disallowed_methods)]
    pub const fn pause_token(&self) -> Option<AdaptivePauseToken<'_>> {
        if self.paused {
            Some(skippy_offload::device::__adaptive_pause_seal::mint_for_adaptive_pause())
        } else {
            None
        }
    }

    pub fn probes(&self) -> u64 {
        self.probes
    }

    pub fn serial_since_probe(&self) -> u64 {
        self.serial_since_probe
    }

    pub fn expected_tokens(&self, drafts: usize) -> f64 {
        self.acceptance.expected_tokens(drafts)
    }

    pub fn update_load(&mut self, load: SpeculativeLoad) {
        if self.load == load {
            return;
        }
        self.load = load;
        self.windows = 0;
        self.serial_since_probe = 0;
        self.paused = false;
    }

    /// Chooses how many draft tokens to propose for the next window (bounded by `limit`).
    ///
    /// When `limit == 0` (e.g. a forced single-token tail), this is a strict
    /// no-op: no pause, probe, serial counter, or aligned-epoch entry is mutated.
    pub fn next_drafts(
        &mut self,
        policy: &mut SpeculativeBlockPolicy,
        limit: usize,
    ) -> BlockChoice {
        if limit == 0 {
            return BlockChoice::SerialDecode;
        }
        let bucket = self.bucket_key();
        let serial_measured = policy
            .cost_for_bucket(&bucket)
            .is_some_and(BlockCost::serial_measured);
        if self.windows > 0 && !serial_measured {
            self.paused = false;
            return BlockChoice::SerialDecode;
        }
        let context = self.cycle_context();
        let chosen =
            if self.alignment == WindowAlignment::CohortAligned && self.load.lanes.get() > 1 {
                policy.aligned_block_for_bucket_with_context(
                    &bucket,
                    limit,
                    self.execution_mode,
                    SpeculativeWaveConfig::default(),
                    context,
                )
            } else {
                let shared = policy.entry_mut_bucket(&bucket);
                choose_block_for_domain_with_context(
                    &shared.cost,
                    &self.acceptance,
                    limit,
                    self.windows,
                    self.load.lanes,
                    self.execution_mode,
                    self.domain,
                    context,
                )
            };
        if let BlockChoice::Draft(drafts) = chosen {
            self.paused = false;
            self.serial_since_probe = 0;
            return BlockChoice::Draft(drafts);
        }
        self.serial_since_probe += 1;
        if self.serial_since_probe >= ADAPTIVE_PROBE_INTERVAL {
            self.serial_since_probe = 0;
            self.paused = false;
            let probe = if self.probes.is_multiple_of(2) {
                ADAPTIVE_PROBE_DRAFTS.min(limit)
            } else {
                limit
            };
            self.probes += 1;
            BlockChoice::Draft(NonZeroUsize::new(probe).expect("limit >= 1"))
        } else {
            // Unpause one step ahead of the probe so split-stage callers
            // capture features for the upcoming probe window.
            self.paused = self.serial_since_probe + 1 < ADAPTIVE_PROBE_INTERVAL;
            BlockChoice::SerialDecode
        }
    }

    /// Records a completed verify window.
    ///
    /// Acceptance is text-dependent rather than load-dependent, so it is always
    /// observed even when `observation.load() != self.load`. Cross-load wall-clock
    /// timings are skipped when the load changed mid-window.
    pub fn record_verify(
        &mut self,
        policy: &mut SpeculativeBlockPolicy,
        observation: VerifyObservation,
    ) {
        self.acceptance.observe(observation.outcome());
        self.windows += 1;
        let same_load = self.load == observation.load();
        if !same_load {
            self.load = observation.load();
        }
        let bucket = self.bucket_key();
        let shared = policy.entry_mut_bucket(&bucket);
        shared.acceptance.observe(observation.outcome());
        shared.windows += 1;
        if same_load {
            shared
                .cost
                .observe_verify(observation.verify_rows(), observation.verify_micros());
            shared.cost.observe_draft(observation.draft_micros());
            shared.cost.observe_cycle_costs(observation.cycle_costs());
            // Clear cached serial choices so paused cohorts re-evaluate after a probe.
            shared.choices.retain(|_, (_, choice)| !choice.is_serial());
        }
    }

    /// Records a measured serial step under `current_load`.
    pub fn record_serial_compute(
        &mut self,
        policy: &mut SpeculativeBlockPolicy,
        current_load: SpeculativeLoad,
        micros: f64,
    ) {
        self.load = current_load;
        let bucket = self.bucket_key();
        policy.observe_serial_bucket(&bucket, micros);
    }
}

/// One queued draft candidate for ragged multi-lane draft batch formation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftCandidate<S> {
    pub session: S,
    pub max_tokens: usize,
}

/// Pure ragged draft batch plan: up to `max_lanes`, at most one item per
/// unique session, preserving per-session FIFO order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftPlan<S> {
    selected: Vec<DraftCandidate<S>>,
    deferred: Vec<DraftCandidate<S>>,
}

impl<S: Copy + Eq> DraftPlan<S> {
    pub fn new(
        candidates: impl IntoIterator<Item = DraftCandidate<S>>,
        max_lanes: NonZeroUsize,
    ) -> Self {
        let cap = max_lanes.get();
        let mut selected = Vec::with_capacity(cap);
        let mut deferred = Vec::new();
        for candidate in candidates {
            if selected.len() < cap
                && !selected
                    .iter()
                    .any(|picked: &DraftCandidate<S>| picked.session == candidate.session)
            {
                selected.push(candidate);
            } else {
                deferred.push(candidate);
            }
        }
        Self { selected, deferred }
    }

    pub fn selected(&self) -> &[DraftCandidate<S>] {
        &self.selected
    }

    pub fn deferred(&self) -> &[DraftCandidate<S>] {
        &self.deferred
    }
}

/// One queued verification candidate for equal-width batch selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyCandidate<S> {
    pub session: S,
    pub width: NonZeroUsize,
}

enum SelectionMask {
    Inline(u64),
    Heap(Vec<u64>),
}

impl SelectionMask {
    fn new(len: usize) -> Self {
        if len <= 64 {
            Self::Inline(0)
        } else {
            Self::Heap(vec![0; len.div_ceil(64)])
        }
    }

    fn set(&mut self, index: usize) {
        match self {
            Self::Inline(bits) => *bits |= 1u64 << index,
            Self::Heap(words) => words[index / 64] |= 1u64 << (index % 64),
        }
    }

    fn is_set(&self, index: usize) -> bool {
        match self {
            Self::Inline(bits) => (*bits & (1u64 << index)) != 0,
            Self::Heap(words) => (words[index / 64] & (1u64 << (index % 64))) != 0,
        }
    }
}

/// Pure equal-width verification batch selection anchored on the queue head.
///
/// Never allows a later operation for a session whose earlier operation was
/// skipped to overtake the earlier operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyBatchSelection<S> {
    width: Option<NonZeroUsize>,
    selected: Vec<VerifyCandidate<S>>,
    deferred: Vec<VerifyCandidate<S>>,
}

impl<S: Copy + Eq> VerifyBatchSelection<S> {
    pub fn new(
        candidates: impl IntoIterator<Item = VerifyCandidate<S>>,
        capability: VerifyBatchCapability,
    ) -> Self {
        let mut iter = candidates.into_iter();
        let Some(head) = iter.next() else {
            return Self {
                width: None,
                selected: Vec::new(),
                deferred: Vec::new(),
            };
        };
        let width = head.width;
        let max_batch = capability.max_lanes_for_width(width).max_lanes().get();
        let mut selected = Vec::with_capacity(max_batch);
        let mut deferred: Vec<VerifyCandidate<S>> = Vec::new();
        selected.push(head);

        for candidate in iter {
            let blocked = selected.iter().any(|c| c.session == candidate.session)
                || deferred.iter().any(|c| c.session == candidate.session);
            if selected.len() < max_batch && candidate.width == width && !blocked {
                selected.push(candidate);
            } else {
                // Any skipped session stays blocked so a later compatible op
                // for the same session cannot overtake its earlier op.
                deferred.push(candidate);
            }
        }
        Self {
            width: Some(width),
            selected,
            deferred,
        }
    }

    pub fn select_with_singleton_skip(
        candidates: &[VerifyCandidate<S>],
        capability: VerifyBatchCapability,
        singleton_policy: SingletonPolicy,
    ) -> (Self, bool) {
        let head = Self::new(candidates.iter().copied(), capability);
        if singleton_policy == SingletonPolicy::PreserveHeadOrder
            || head.selected.len() != 1
            || candidates.len() <= 1
        {
            return (head, false);
        }
        for start in 1..candidates.len() {
            let anchor = candidates[start];
            if candidates[..start]
                .iter()
                .any(|c| c.session == anchor.session)
            {
                continue;
            }
            let max_batch = capability
                .max_lanes_for_width(anchor.width)
                .max_lanes()
                .get();
            if max_batch >= 2 {
                let mut picked = SelectionMask::new(candidates.len());
                picked.set(start);
                let mut selected = Vec::with_capacity(max_batch);
                selected.push(anchor);
                for (offset, candidate) in candidates[start + 1..].iter().enumerate() {
                    let index = start + 1 + offset;
                    let blocked = candidates[..index]
                        .iter()
                        .any(|c| c.session == candidate.session);
                    if selected.len() < max_batch && candidate.width == anchor.width && !blocked {
                        picked.set(index);
                        selected.push(*candidate);
                    }
                }
                if selected.len() >= 2 {
                    let deferred = candidates
                        .iter()
                        .enumerate()
                        .filter_map(|(index, candidate)| {
                            (!picked.is_set(index)).then_some(*candidate)
                        })
                        .collect();
                    return (
                        Self {
                            width: Some(anchor.width),
                            selected,
                            deferred,
                        },
                        true,
                    );
                }
            }
        }
        (head, false)
    }

    pub fn width(&self) -> Option<NonZeroUsize> {
        self.width
    }

    pub fn selected(&self) -> &[VerifyCandidate<S>] {
        &self.selected
    }

    pub fn deferred(&self) -> &[VerifyCandidate<S>] {
        &self.deferred
    }

    pub fn can_share(&self) -> bool {
        self.selected.len() > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    #[test]
    fn limit_zero_is_a_strict_no_op() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let load = SpeculativeLoad::new(nz(2), 1);
        let mut session = policy.start_session(key.clone(), load, WindowAlignment::CohortAligned);
        // Train serial to be faster than speculative so limit > 0 would pause.
        for _ in 0..4 {
            session.record_serial_compute(&mut policy, load, 50.0);
        }
        session.record_verify(
            &mut policy,
            VerifyObservation::new(
                load,
                DraftOutcome::new(nz(1), 0).unwrap(),
                500.0,
                200.0,
                SpeculativeCycleCosts::ZERO,
            )
            .unwrap(),
        );
        session.record_verify(
            &mut policy,
            VerifyObservation::new(
                load,
                DraftOutcome::new(nz(4), 0).unwrap(),
                900.0,
                200.0,
                SpeculativeCycleCosts::ZERO,
            )
            .unwrap(),
        );

        assert_eq!(
            session.next_drafts(&mut policy, 0),
            BlockChoice::SerialDecode
        );
        assert!(!session.is_paused());
        assert_eq!(session.serial_since_probe(), 0);
        assert_eq!(session.probes(), 0);
        assert!(
            !policy
                .models
                .get(&SpeculativeBucketKey::new(
                    key,
                    SpeculativeCostDomain::LocalSerial,
                    nz(2),
                ))
                .unwrap()
                .choices
                .keys()
                .any(|&(limit, _, _, _)| limit == 0)
        );
    }

    #[test]
    fn load_churn_preserves_acceptance_observation_while_skipping_cross_load_timing() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let load_a = SpeculativeLoad::new(nz(1), 1);
        let load_b = SpeculativeLoad::new(nz(4), 2);
        let mut session = policy.start_session(key.clone(), load_a, WindowAlignment::CohortAligned);
        let before = session.expected_tokens(4);

        // Load changed from load_a to load_b mid-window, with full acceptance.
        session.record_verify(
            &mut policy,
            VerifyObservation::new(
                load_b,
                DraftOutcome::new(nz(4), 4).unwrap(),
                1_234.0,
                456.0,
                SpeculativeCycleCosts::ZERO,
            )
            .unwrap(),
        );

        assert_eq!(session.load(), load_b);
        assert!(
            session.expected_tokens(4) > before,
            "session acceptance must update despite load churn"
        );
        let shared_cost = policy.cost(&key, nz(4)).unwrap();
        assert_eq!(shared_cost.draft_micros(), 0.0);
        assert!(shared_cost.verify_micros(5).is_none());
        let shared_acc = policy.acceptance(&key, nz(4)).unwrap();
        assert!(shared_acc.expected_tokens(4) > Acceptance::default().expected_tokens(4));
    }

    #[test]
    fn epoch_alignment_shares_width_and_clears_paused_choice_after_probe() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let load = SpeculativeLoad::new(nz(2), 1);
        let mut a = policy.start_session(key.clone(), load, WindowAlignment::CohortAligned);
        let mut b = policy.start_session(key.clone(), load, WindowAlignment::CohortAligned);

        // Same epoch produces identical width for both lanes (bounded during cold warmup).
        let wa = a.next_drafts(&mut policy, 8);
        let wb = b.next_drafts(&mut policy, 8);
        assert_eq!(wa, wb);
        assert_eq!(wa, BlockChoice::Draft(nz(4)));

        // Force a cached serial choice, then verify a probe clears it.
        let paused_key = (
            8,
            DraftExecutionMode::InBand,
            false,
            OffPrimaryCycleContext::default_for(DraftExecutionMode::InBand, nz(2)),
        );
        let bucket = SpeculativeBucketKey::new(key, SpeculativeCostDomain::LocalSerial, nz(2));
        policy
            .entry_mut_bucket(&bucket)
            .choices
            .insert(paused_key, (0, BlockChoice::SerialDecode));
        a.record_verify(
            &mut policy,
            VerifyObservation::new(
                load,
                DraftOutcome::new(nz(2), 2).unwrap(),
                120.0,
                40.0,
                SpeculativeCycleCosts::ZERO,
            )
            .unwrap(),
        );
        assert!(
            !policy
                .models
                .get(&bucket)
                .unwrap()
                .choices
                .contains_key(&paused_key)
        );
    }

    #[test]
    fn draft_plan_admits_ragged_unique_sessions_in_fifo_order() {
        let plan = DraftPlan::new(
            [
                DraftCandidate {
                    session: 1,
                    max_tokens: 8,
                },
                DraftCandidate {
                    session: 1,
                    max_tokens: 4,
                },
                DraftCandidate {
                    session: 2,
                    max_tokens: 3,
                },
                DraftCandidate {
                    session: 3,
                    max_tokens: 6,
                },
            ],
            nz(2),
        );
        assert_eq!(
            plan.selected(),
            &[
                DraftCandidate {
                    session: 1,
                    max_tokens: 8
                },
                DraftCandidate {
                    session: 2,
                    max_tokens: 3
                },
            ]
        );
        assert_eq!(
            plan.deferred(),
            &[
                DraftCandidate {
                    session: 1,
                    max_tokens: 4
                },
                DraftCandidate {
                    session: 3,
                    max_tokens: 6
                },
            ]
        );
    }

    #[test]
    fn verify_selection_anchors_width_respects_cap_and_preserves_session_fifo() {
        let cap = VerifyBatchCapability {
            max_lanes: nz(4),
            max_tokens: nz(12),
        };
        // Width 5 => max_lanes_for_width(5) == 2.
        // Session 2 has an incompatible width 3 first, then a width 5 later;
        // session 2's later width-5 op must NOT overtake its earlier width-3 op.
        let sel = VerifyBatchSelection::new(
            [
                VerifyCandidate {
                    session: 1,
                    width: nz(5),
                },
                VerifyCandidate {
                    session: 2,
                    width: nz(3),
                },
                VerifyCandidate {
                    session: 2,
                    width: nz(5),
                },
                VerifyCandidate {
                    session: 3,
                    width: nz(5),
                },
                VerifyCandidate {
                    session: 4,
                    width: nz(5),
                },
            ],
            cap,
        );
        assert_eq!(sel.width(), Some(nz(5)));
        assert!(sel.can_share());
        assert_eq!(
            sel.selected(),
            &[
                VerifyCandidate {
                    session: 1,
                    width: nz(5)
                },
                VerifyCandidate {
                    session: 3,
                    width: nz(5)
                },
            ]
        );
        assert_eq!(
            sel.deferred(),
            &[
                VerifyCandidate {
                    session: 2,
                    width: nz(3)
                },
                VerifyCandidate {
                    session: 2,
                    width: nz(5)
                },
                VerifyCandidate {
                    session: 4,
                    width: nz(5)
                },
            ]
        );
    }

    #[test]
    fn gather_window_caps_at_300us_and_yields_to_verifications() {
        assert_eq!(
            speculative_gather_window(Duration::from_millis(5)),
            Duration::from_micros(300)
        );
        assert_eq!(
            speculative_gather_window(Duration::from_micros(120)),
            Duration::from_micros(120)
        );
        assert!(!should_yield_draft_coalesce(0));
        assert!(should_yield_draft_coalesce(1));
    }

    #[test]
    fn singleton_skip_batches_later_matching_width_without_starvation_or_fifo_break() {
        let cap = VerifyBatchCapability {
            max_lanes: nz(4),
            max_tokens: nz(32),
        };
        let queue = [
            VerifyCandidate {
                session: 1,
                width: nz(3),
            },
            VerifyCandidate {
                session: 2,
                width: nz(5),
            },
            VerifyCandidate {
                session: 1,
                width: nz(5),
            },
            VerifyCandidate {
                session: 3,
                width: nz(5),
            },
        ];
        let (selection, skipped) = VerifyBatchSelection::select_with_singleton_skip(
            &queue,
            cap,
            SingletonPolicy::AllowSkipOnce,
        );
        assert!(skipped);
        assert_eq!(selection.width(), Some(nz(5)));
        assert_eq!(
            selection.selected(),
            &[
                VerifyCandidate {
                    session: 2,
                    width: nz(5)
                },
                VerifyCandidate {
                    session: 3,
                    width: nz(5)
                },
            ]
        );
        assert_eq!(
            selection.deferred(),
            &[
                VerifyCandidate {
                    session: 1,
                    width: nz(3)
                },
                VerifyCandidate {
                    session: 1,
                    width: nz(5)
                },
            ]
        );

        let (forced_head, skipped_again) = VerifyBatchSelection::select_with_singleton_skip(
            selection.deferred(),
            cap,
            SingletonPolicy::PreserveHeadOrder,
        );
        assert!(!skipped_again);
        assert_eq!(forced_head.width(), Some(nz(3)));
        assert_eq!(
            forced_head.selected(),
            &[VerifyCandidate {
                session: 1,
                width: nz(3)
            }]
        );
    }

    #[test]
    fn plan_verify_gather_sizes_waves_and_bounds_off_primary_waits() {
        let base = Duration::from_micros(300);
        let cap = DEFAULT_OFF_PRIMARY_GATHER_CAP;
        let cases = [
            // (mode, speculating, queued, in_flight, eta_us, expected_target, expected_waves, expected_wait_us)
            (DraftExecutionMode::InBand, 4, 1, 0, None, 4, 1, 300),
            (DraftExecutionMode::InBand, 4, 4, 0, None, 4, 1, 0),
            (
                DraftExecutionMode::OffPrimary,
                1,
                1,
                0,
                Some(1_200),
                1,
                1,
                0,
            ),
            (
                DraftExecutionMode::OffPrimary,
                4,
                1,
                2,
                Some(1_200),
                2,
                2,
                2_500,
            ),
            (
                DraftExecutionMode::OffPrimary,
                4,
                1,
                2,
                Some(0),
                2,
                2,
                1_000,
            ),
            (
                DraftExecutionMode::OffPrimary,
                4,
                2,
                2,
                Some(1_200),
                2,
                2,
                0,
            ),
            (
                DraftExecutionMode::OffPrimary,
                4,
                1,
                0,
                Some(1_200),
                2,
                2,
                0,
            ),
            (
                DraftExecutionMode::OffPrimary,
                4,
                1,
                3,
                Some(10_000),
                2,
                2,
                10_000,
            ),
            (
                DraftExecutionMode::OffPrimary,
                6,
                1,
                3,
                Some(1_500),
                3,
                2,
                4_750,
            ),
        ];
        for (mode, spec, queued, in_flight, eta_us, exp_target, exp_waves, exp_wait_us) in cases {
            let plan = plan_verify_gather(
                mode,
                OffPrimaryDraftSnapshot {
                    speculating_lanes: spec,
                    queued_verifications: queued,
                    in_flight_off_primary: in_flight,
                    next_completion_eta: eta_us.map(Duration::from_micros),
                    queue_eta: None,
                    off_primary_max_batch_lanes: nz(1),
                    max_verify_lanes: nz(8),
                    base_decode_window: Duration::from_millis(2),
                    wave_config: SpeculativeWaveConfig::default(),
                    cohort: None,
                    verify_cost: PrimaryVerifyCostProfile::default(),
                },
            );
            assert_eq!(
                (
                    plan.verify_target.get(),
                    plan.overlap_waves.get(),
                    plan.gather_window
                ),
                (exp_target, exp_waves, Duration::from_micros(exp_wait_us)),
                "case mode={mode:?} spec={spec} queued={queued} in_flight={in_flight} eta={eta_us:?}"
            );
            assert!(plan.gather_window <= cap.max(base));
        }
    }

    #[test]
    fn plan_verify_gather_accounts_for_queue_capacity_and_service_ewma() {
        let cases = [
            // (device_slots, effective_model_slots, active, earliest_us, ewma_us, speculating, queued, in_flight, expected_wait_us)
            // slots=1, needed=2: first=1200 + 1*1000 = 2200 -> 2200 + 550 + 1000 = 3750
            (Some(1), None, 1, Some(1_200), Some(1_000), 6, 1, 3, 3_750),
            // slots=2, needed=2, active=2: both run in parallel -> extra_waves=0 -> 1200 + 300 + 1000 = 2500
            (Some(2), None, 2, Some(1_200), Some(1_000), 6, 1, 3, 2_500),
            // slots=2, needed=3, active=2: extra_waves=(3-2).div_ceil(2)=1 -> 2200 + 550 + 1000 = 3750
            (Some(2), None, 2, Some(1_200), Some(1_000), 8, 1, 4, 3_750),
            // idle active=0 falls back to ewma_service_time: first=1000, in_parallel=1, extra=(2-1).div_ceil(1)=1 -> 2000 -> 3500
            (Some(1), None, 0, None, Some(1_000), 6, 1, 3, 3_500),
            // missing EWMA falls back to earliest_remaining: first=1200, extra=1 -> 2400 -> 4000
            (Some(1), None, 1, Some(1_200), None, 6, 1, 3, 4_000),
            // device_slots=4 bounded by effective_model_slots=1 -> serializes needed=2 -> 3750
            (
                Some(4),
                Some(1),
                1,
                Some(1_200),
                Some(1_000),
                6,
                1,
                3,
                3_750,
            ),
            // device_slots=4 bounded by effective_model_slots=2 -> needed=2 fits in 1 wave -> 2500; needed=3 -> 3750
            (
                Some(4),
                Some(2),
                2,
                Some(1_200),
                Some(1_000),
                6,
                1,
                3,
                2_500,
            ),
            (
                Some(4),
                Some(2),
                2,
                Some(1_200),
                Some(1_000),
                8,
                1,
                4,
                3_750,
            ),
        ];
        for (
            slots,
            model_slots,
            active,
            earliest_us,
            ewma_us,
            spec,
            queued,
            in_flight,
            exp_wait_us,
        ) in cases
        {
            let plan = plan_verify_gather(
                DraftExecutionMode::OffPrimary,
                OffPrimaryDraftSnapshot {
                    speculating_lanes: spec,
                    queued_verifications: queued,
                    in_flight_off_primary: in_flight,
                    next_completion_eta: None,
                    queue_eta: Some(OffPrimaryQueueEta {
                        device_slots: slots.map(nz),
                        effective_model_slots: model_slots.map(nz),
                        active_dispatches: active,
                        queued_dispatches: in_flight.saturating_sub(active),
                        earliest_remaining: earliest_us.map(Duration::from_micros),
                        ewma_service_time: ewma_us.map(Duration::from_micros),
                    }),
                    off_primary_max_batch_lanes: nz(1),
                    max_verify_lanes: nz(8),
                    base_decode_window: Duration::from_millis(2),
                    wave_config: SpeculativeWaveConfig::default(),
                    cohort: None,
                    verify_cost: PrimaryVerifyCostProfile::default(),
                },
            );
            assert_eq!(plan.gather_window, Duration::from_micros(exp_wait_us));
        }
    }

    #[test]
    fn concurrent_warmup_bounds_block_width_and_off_primary_credits_overlap() {
        let cost = BlockCost::default();
        let acceptance = Acceptance::default();
        assert_eq!(
            choose_block_with_mode(&cost, &acceptance, 15, 0, nz(4), DraftExecutionMode::InBand),
            BlockChoice::Draft(nz(4))
        );
        assert_eq!(
            choose_block_with_mode(&cost, &acceptance, 15, 1, nz(4), DraftExecutionMode::InBand),
            BlockChoice::Draft(nz(2))
        );

        let mut trained = BlockCost::default();
        for _ in 0..4 {
            trained.observe_serial(18_000.0);
            trained.observe_verify(nz(3), 24_000.0);
            trained.observe_verify(nz(5), 42_000.0);
            trained.observe_draft(20_000.0);
        }
        let mut acc = Acceptance::default();
        for _ in 0..10 {
            acc.observe(DraftOutcome::new(nz(2), 1).unwrap());
        }
        // Serial rate = 1/18ms = 0.0556 tok/ms.
        // InBand (w=1): ~1.93 / (20 + 18)ms = 0.0508 < 0.0556 -> pauses (SerialDecode).
        // OffPrimary (w=1..2, lanes=4): ~1.93 / max(20, 18)ms = 0.0965 > 0.0556 -> speculates!
        assert_eq!(
            choose_block_with_mode(&trained, &acc, 6, 0, nz(4), DraftExecutionMode::InBand),
            BlockChoice::SerialDecode
        );
        assert!(
            choose_block_with_mode(&trained, &acc, 6, 0, nz(4), DraftExecutionMode::OffPrimary)
                .draft_count()
                > 0
        );
    }

    #[test]
    fn warmup_exits_for_max_drafts_two_at_concurrency_and_single_draft_cost_comparison() {
        let cold = BlockCost::default();
        let acc = Acceptance::default();
        // Concurrent warmup holds max_drafts <= 2 steady to avoid fracturing w2 cohorts.
        assert_eq!(
            choose_block_with_mode(&cold, &acc, 2, 0, nz(4), DraftExecutionMode::InBand),
            BlockChoice::Draft(nz(2))
        );
        assert_eq!(
            choose_block_with_mode(&cold, &acc, 2, 1, nz(4), DraftExecutionMode::InBand),
            BlockChoice::Draft(nz(2))
        );
        assert_eq!(
            choose_block_with_mode(&cold, &acc, 2, 1, nz(1), DraftExecutionMode::InBand),
            BlockChoice::Draft(nz(1))
        );

        let mut two_draft_cost = BlockCost::default();
        two_draft_cost.observe_verify(nz(3), 120.0);
        two_draft_cost.observe_verify(nz(2), 100.0);
        assert!(two_draft_cost.verify_micros(1).is_some());

        // max_drafts <= 2 exits warmup once >= 2 verify windows are observed, even with zero row variance.
        let mut two_draft_slow = BlockCost::default();
        let mut two_draft_fast = BlockCost::default();
        let mut one_draft_slow = BlockCost::default();
        let mut one_draft_fast = BlockCost::default();
        for _ in 0..2 {
            two_draft_slow.observe_serial(100.0);
            two_draft_slow.observe_verify(nz(3), 500.0);
            two_draft_slow.observe_draft(200.0);

            two_draft_fast.observe_serial(1_000.0);
            two_draft_fast.observe_verify(nz(3), 120.0);
            two_draft_fast.observe_draft(50.0);

            one_draft_slow.observe_serial(100.0);
            one_draft_slow.observe_verify(nz(2), 400.0);
            one_draft_slow.observe_draft(200.0);

            one_draft_fast.observe_serial(1_000.0);
            one_draft_fast.observe_verify(nz(2), 100.0);
            one_draft_fast.observe_draft(50.0);
        }
        let cases = [
            (&cold, 1usize, BlockChoice::Draft(nz(1))),
            (&one_draft_slow, 1usize, BlockChoice::SerialDecode),
            (&one_draft_fast, 1usize, BlockChoice::Draft(nz(1))),
            (&cold, 2usize, BlockChoice::Draft(nz(2))),
            (&two_draft_slow, 2usize, BlockChoice::SerialDecode),
            (&two_draft_fast, 2usize, BlockChoice::Draft(nz(2))),
        ];
        for (cost, max_drafts, expected) in cases {
            assert_eq!(
                choose_block_with_mode(
                    cost,
                    &acc,
                    max_drafts,
                    0,
                    nz(4),
                    DraftExecutionMode::InBand
                ),
                expected
            );
        }
    }

    #[test]
    fn speculative_buckets_isolate_cost_domains_for_same_model() {
        let mut policy = SpeculativeBlockPolicy::new();
        let model = SpeculativeModelKey::new("draft.gguf");
        let load = SpeculativeLoad::new(nz(2), 1);
        let serial_bucket =
            SpeculativeBucketKey::new(model.clone(), SpeculativeCostDomain::LocalSerial, nz(2));
        let off_primary_bucket =
            SpeculativeBucketKey::new(model.clone(), SpeculativeCostDomain::OffPrimaryWave, nz(2));
        let split_bucket =
            SpeculativeBucketKey::new(model.clone(), SpeculativeCostDomain::SplitStageZero, nz(2));

        for _ in 0..2 {
            policy.observe_serial_bucket(&serial_bucket, 500.0);
        }
        policy.observe_bucket(
            &off_primary_bucket,
            VerifyObservation::new(
                load,
                DraftOutcome::new(nz(2), 2).unwrap(),
                120.0,
                80.0,
                SpeculativeCycleCosts::ZERO,
            )
            .unwrap(),
        );

        assert!(
            policy
                .cost_for_bucket(&serial_bucket)
                .unwrap()
                .serial_measured()
        );
        assert!(policy.cost_for_bucket(&off_primary_bucket).is_some());
        assert!(
            !policy
                .cost_for_bucket(&off_primary_bucket)
                .unwrap()
                .serial_measured()
        );
        assert!(policy.cost_for_bucket(&split_bucket).is_none());
    }

    #[test]
    fn plan_verify_gather_ignores_incompatible_peers_and_selects_optimal_wave_partition() {
        let base_snapshot = OffPrimaryDraftSnapshot {
            speculating_lanes: 4,
            queued_verifications: 2,
            in_flight_off_primary: 2,
            next_completion_eta: Some(Duration::from_millis(2)),
            queue_eta: Some(OffPrimaryQueueEta {
                device_slots: Some(nz(4)),
                effective_model_slots: Some(nz(4)),
                active_dispatches: 2,
                queued_dispatches: 0,
                earliest_remaining: Some(Duration::from_millis(2)),
                ewma_service_time: Some(Duration::from_millis(2)),
            }),
            off_primary_max_batch_lanes: nz(1),
            max_verify_lanes: nz(8),
            base_decode_window: Duration::from_micros(300),
            wave_config: SpeculativeWaveConfig::default(),
            cohort: Some(VerifyCohortSnapshot {
                head_width: Some(nz(3)),
                compatible_queued: 1,
                max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                compatible_in_flight: 0,
                compatible_speculating: None,
                primary_activity: PrimaryDeviceActivity::OtherwiseIdle,
            }),
            verify_cost: PrimaryVerifyCostProfile::UNMEASURED,
        };

        // Never wait for incompatible-width in-flight peers when compatible_in_flight == 0.
        let no_compat = plan_verify_gather(DraftExecutionMode::OffPrimary, base_snapshot);
        assert_eq!(no_compat.gather_window, Duration::ZERO);

        // Large fixed verify + head-projection overhead with fast parallel off-primary slots -> FullCohort.
        let full_cohort = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(3)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                    compatible_in_flight: 3,
                    compatible_speculating: Some(4),
                    primary_activity: PrimaryDeviceActivity::Busy,
                }),
                verify_cost: PrimaryVerifyCostProfile::from_measurements(
                    Duration::from_millis(10),
                    Duration::from_micros(100),
                    VerifyRowCostModel::DenseLinear {
                        per_row: Duration::from_micros(200),
                    },
                    Duration::from_millis(4),
                    Duration::from_micros(100),
                ),
                ..base_snapshot
            },
        );
        assert_eq!(full_cohort.partition_mode, WavePartitionMode::FullCohort);
        assert_eq!(
            full_cohort.cohort_wave_partition(),
            CohortWavePartition::FullCohort
        );
        assert_eq!(
            full_cohort.cohort_wave_partition().cohort_waves(),
            Some(nz(1))
        );
        assert_eq!(full_cohort.verify_target, nz(4));
        assert_eq!(full_cohort.overlap_waves, nz(1));

        // Balanced off-primary draft service and primary verify on 1 model slot -> PingPongHalf.
        let ping_pong = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                queue_eta: Some(OffPrimaryQueueEta {
                    device_slots: Some(nz(4)),
                    effective_model_slots: Some(nz(1)),
                    active_dispatches: 1,
                    queued_dispatches: 2,
                    earliest_remaining: Some(Duration::from_millis(3)),
                    ewma_service_time: Some(Duration::from_millis(3)),
                }),
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(3)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                    compatible_in_flight: 3,
                    compatible_speculating: Some(4),
                    primary_activity: PrimaryDeviceActivity::Busy,
                }),
                verify_cost: PrimaryVerifyCostProfile::from_measurements(
                    Duration::from_millis(3),
                    Duration::from_micros(100),
                    VerifyRowCostModel::DenseLinear {
                        per_row: Duration::from_micros(200),
                    },
                    Duration::from_millis(1),
                    Duration::from_micros(100),
                ),
                ..base_snapshot
            },
        );
        assert_eq!(ping_pong.partition_mode, WavePartitionMode::PingPongHalf);
        assert_eq!(
            ping_pong.cohort_wave_partition(),
            CohortWavePartition::MultiWave(nz(2))
        );
        assert_eq!(
            ping_pong.cohort_wave_partition().cohort_waves(),
            Some(nz(2))
        );
        assert_eq!(ping_pong.verify_target, nz(2));
        assert_eq!(ping_pong.overlap_waves, nz(2));

        // Tiny fixed verify overhead + primary_otherwise_idle -> StreamingSingle (0 wait) or wait bounded by gain.
        let streaming = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(3)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                    compatible_in_flight: 3,
                    compatible_speculating: Some(4),
                    primary_activity: PrimaryDeviceActivity::OtherwiseIdle,
                }),
                verify_cost: PrimaryVerifyCostProfile::from_measurements(
                    Duration::from_micros(100),
                    Duration::ZERO,
                    VerifyRowCostModel::DenseLinear {
                        per_row: Duration::from_micros(400),
                    },
                    Duration::ZERO,
                    Duration::ZERO,
                ),
                ..base_snapshot
            },
        );
        assert_eq!(
            streaming.partition_mode(),
            WavePartitionMode::StreamingSingle
        );
        assert_eq!(
            streaming.cohort_wave_partition(),
            CohortWavePartition::MultiWave(nz(4))
        );
        assert_eq!(
            streaming.cohort_wave_partition().cohort_waves(),
            Some(nz(4))
        );
        assert_eq!(streaming.verify_target(), nz(1));
        assert_eq!(streaming.gather_window(), Duration::ZERO);

        // When PingPongHalf wins on an idle primary GPU, gather_window is capped by marginal fixed gain.
        let bounded = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                queue_eta: Some(OffPrimaryQueueEta {
                    device_slots: Some(nz(4)),
                    effective_model_slots: Some(nz(1)),
                    active_dispatches: 1,
                    queued_dispatches: 2,
                    earliest_remaining: Some(Duration::from_millis(4)),
                    ewma_service_time: Some(Duration::from_millis(4)),
                }),
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(3)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                    compatible_in_flight: 3,
                    compatible_speculating: Some(4),
                    primary_activity: PrimaryDeviceActivity::OtherwiseIdle,
                }),
                verify_cost: PrimaryVerifyCostProfile::from_measurements(
                    Duration::from_millis(3),
                    Duration::ZERO,
                    VerifyRowCostModel::DenseLinear {
                        per_row: Duration::from_micros(200),
                    },
                    Duration::from_millis(1),
                    Duration::ZERO,
                ),
                ..base_snapshot
            },
        );
        assert_eq!(bounded.partition_mode, WavePartitionMode::PingPongHalf);
        assert_eq!(bounded.gather_window, Duration::from_millis(4));
    }

    #[test]
    fn plan_verify_gather_preserves_cohorts_under_off_primary_bottleneck_and_evaluates_ultra_slots()
    {
        for cohort_lanes in [4usize, 8] {
            let plan = plan_verify_gather(
                DraftExecutionMode::OffPrimary,
                OffPrimaryDraftSnapshot {
                    speculating_lanes: cohort_lanes,
                    queued_verifications: 1,
                    in_flight_off_primary: cohort_lanes - 1,
                    next_completion_eta: Some(Duration::from_millis(5)),
                    queue_eta: Some(OffPrimaryQueueEta {
                        device_slots: Some(nz(1)),
                        effective_model_slots: Some(nz(1)),
                        active_dispatches: 1,
                        queued_dispatches: cohort_lanes - 2,
                        earliest_remaining: Some(Duration::from_millis(5)),
                        ewma_service_time: Some(Duration::from_millis(5)),
                    }),
                    off_primary_max_batch_lanes: nz(1),
                    max_verify_lanes: nz(8),
                    base_decode_window: Duration::from_micros(300),
                    wave_config: SpeculativeWaveConfig::default(),
                    cohort: Some(VerifyCohortSnapshot {
                        head_width: Some(nz(7)),
                        compatible_queued: 1,
                        max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(8))),
                        compatible_in_flight: cohort_lanes - 1,
                        compatible_speculating: Some(cohort_lanes),
                        primary_activity: PrimaryDeviceActivity::Busy,
                    }),
                    verify_cost: PrimaryVerifyCostProfile::from_measurements(
                        Duration::from_millis(3),
                        Duration::from_micros(50),
                        VerifyRowCostModel::DenseLinear {
                            per_row: Duration::from_micros(150),
                        },
                        Duration::from_millis(1),
                        Duration::from_micros(50),
                    ),
                },
            );
            assert_eq!(
                plan.verify_target,
                nz(cohort_lanes / 2),
                "off-primary bottleneck must not shatter c={cohort_lanes} into singleton verifications"
            );
            assert_eq!(plan.partition_mode, WavePartitionMode::PingPongHalf);
        }

        // M3 Ultra (slots = 2) at c = 6: target = 2 (3 waves = 3*draft) beats k_half = 3 (2*2*draft = 4*draft).
        let ultra_c6 = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                speculating_lanes: 6,
                queued_verifications: 1,
                in_flight_off_primary: 5,
                next_completion_eta: Some(Duration::from_millis(5)),
                queue_eta: Some(OffPrimaryQueueEta {
                    device_slots: Some(nz(2)),
                    effective_model_slots: Some(nz(2)),
                    active_dispatches: 2,
                    queued_dispatches: 3,
                    earliest_remaining: Some(Duration::from_millis(5)),
                    ewma_service_time: Some(Duration::from_millis(5)),
                }),
                off_primary_max_batch_lanes: nz(1),
                max_verify_lanes: nz(8),
                base_decode_window: Duration::from_micros(300),
                wave_config: SpeculativeWaveConfig::default(),
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(5)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(8))),
                    compatible_in_flight: 5,
                    compatible_speculating: Some(6),
                    primary_activity: PrimaryDeviceActivity::Busy,
                }),
                verify_cost: PrimaryVerifyCostProfile::from_measurements(
                    Duration::from_millis(2),
                    Duration::ZERO,
                    VerifyRowCostModel::DenseLinear {
                        per_row: Duration::from_micros(100),
                    },
                    Duration::from_micros(500),
                    Duration::ZERO,
                ),
            },
        );
        assert_eq!(ultra_c6.verify_target, nz(2));
        assert_eq!(ultra_c6.overlap_waves, nz(3));

        let linear = PrimaryVerifyCostProfile::from_measurements(
            Duration::from_millis(2),
            Duration::ZERO,
            VerifyRowCostModel::DenseLinear {
                per_row: Duration::from_micros(100),
            },
            Duration::ZERO,
            Duration::ZERO,
        );
        assert!((linear.wave_cost_micros(4, 7) - (2_000.0 + 2_800.0)).abs() < 1e-6);
        let moe = PrimaryVerifyCostProfile::from_measurements(
            Duration::from_millis(2),
            Duration::ZERO,
            VerifyRowCostModel::MoeConcave {
                tau: NonZeroU32::new(16).unwrap(),
                saturation_cost: Duration::from_millis(12),
            },
            Duration::ZERO,
            Duration::ZERO,
        );
        let d_small = moe.wave_cost_micros(1, 7) - 2_000.0;
        let d_large = moe.wave_cost_micros(4, 7) - 2_000.0;
        assert!(d_small > 0.0 && d_large > d_small && d_large < 4.0 * d_small);
    }

    #[test]
    fn off_primary_full_cycle_cost_backs_off_moe_c4_while_keeping_dense_active() {
        let mut acc = Acceptance::default();
        for _ in 0..8 {
            acc.observe(DraftOutcome::new(nz(2), 1).unwrap());
        }
        let ping_pong_1_slot = OffPrimaryCycleContext {
            effective_model_slots: nz(1),
            overlap_waves: nz(2),
            batch_lanes: nz(1),
        };
        let single_1_slot = OffPrimaryCycleContext {
            effective_model_slots: nz(1),
            overlap_waves: nz(1),
            batch_lanes: nz(1),
        };

        // Dense c=1: serial = 6ms, non-overlapped verify + head_project + draft stays profitable.
        let mut dense_c1 = BlockCost::default();
        for _ in 0..4 {
            dense_c1.observe_serial(6_000.0);
            dense_c1.observe_verify(nz(3), 5_500.0);
            dense_c1.observe_verify(nz(5), 6_500.0);
            dense_c1.observe_draft(2_500.0);
            dense_c1
                .observe_cycle_costs(SpeculativeCycleCosts::new(0.0, 500.0, 0.0, 100.0).unwrap());
        }
        assert!(
            choose_block_with_context(
                &dense_c1,
                &acc,
                4,
                0,
                nz(1),
                DraftExecutionMode::OffPrimary,
                single_1_slot,
            )
            .draft_count()
                > 0
        );

        // Dense c=4: per-lane verify share + head_project + coalesce_wait overlaps off-primary and stays active.
        let mut dense_c4 = BlockCost::default();
        for _ in 0..4 {
            dense_c4.observe_serial(2_500.0);
            dense_c4.observe_verify(nz(3), 2_800.0);
            dense_c4.observe_verify(nz(5), 3_600.0);
            dense_c4.observe_draft(2_500.0);
            dense_c4.observe_cycle_costs(
                SpeculativeCycleCosts::new(500.0, 400.0, 300.0, 100.0).unwrap(),
            );
        }
        assert!(
            choose_block_with_context(
                &dense_c4,
                &acc,
                4,
                0,
                nz(4),
                DraftExecutionMode::OffPrimary,
                ping_pong_1_slot,
            )
            .draft_count()
                > 0
        );

        // MoE c=4: expert routing inflates verify share + head_project + coalesce_wait + queue delay -> backs off.
        let mut moe_c4 = BlockCost::default();
        for _ in 0..4 {
            moe_c4.observe_serial(4_000.0);
            moe_c4.observe_verify(nz(3), 6_000.0);
            moe_c4.observe_verify(nz(5), 9_000.0);
            moe_c4.observe_draft(3_000.0);
            moe_c4.observe_cycle_costs(
                SpeculativeCycleCosts::new(5_500.0, 1_500.0, 2_500.0, 500.0).unwrap(),
            );
        }
        assert_eq!(
            choose_block_with_context(
                &moe_c4,
                &acc,
                4,
                0,
                nz(4),
                DraftExecutionMode::OffPrimary,
                ping_pong_1_slot,
            ),
            BlockChoice::SerialDecode
        );
    }

    #[test]
    fn singleton_skip_handles_more_than_64_candidates() {
        let cap = VerifyBatchCapability {
            max_lanes: nz(4),
            max_tokens: nz(64),
        };
        let mut candidates = Vec::with_capacity(70);
        candidates.push(VerifyCandidate {
            session: 0,
            width: nz(3),
        });
        for session in 1..68 {
            candidates.push(VerifyCandidate {
                session,
                width: nz(7),
            });
        }
        candidates.push(VerifyCandidate {
            session: 68,
            width: nz(5),
        });
        let (sel, skipped) = VerifyBatchSelection::select_with_singleton_skip(
            &candidates,
            cap,
            SingletonPolicy::AllowSkipOnce,
        );
        assert!(skipped);
        assert_eq!(sel.width(), Some(nz(7)));
        assert_eq!(sel.selected().len(), 4);
        assert_eq!(sel.deferred().len(), 65);
    }

    #[test]
    fn draft_outcome_and_verify_observation_reject_invalid_invariants() {
        assert_eq!(
            DraftOutcome::new(nz(3), 4),
            Err(InvalidDraftOutcome::AcceptedExceedsDrafts {
                drafts: nz(3),
                accepted: 4,
            })
        );
        assert_eq!(
            DraftOutcome::new(NonZeroUsize::MAX, 0),
            Err(InvalidDraftOutcome::VerifyRowsOverflow {
                drafts: NonZeroUsize::MAX,
            })
        );
        let outcome = DraftOutcome::new(nz(4), 2).unwrap();
        assert_eq!(outcome.committed(), nz(3));
        assert_eq!(outcome.verify_rows(), nz(5));

        let load = SpeculativeLoad::new(nz(1), 0);
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(SpeculativeCycleCosts::new(bad, 0.0, 0.0, 0.0).is_err());
            assert!(
                VerifyObservation::new(load, outcome, bad, 0.0, SpeculativeCycleCosts::ZERO)
                    .is_err()
            );
            assert!(
                VerifyObservation::new(load, outcome, 0.0, bad, SpeculativeCycleCosts::ZERO)
                    .is_err()
            );
        }

        let mut cost = BlockCost::default();
        for bad in [-5.0, f64::NAN, f64::INFINITY] {
            cost.observe_serial(bad);
            cost.observe_draft(bad);
            cost.observe_verify(nz(3), bad);
        }
        assert!(!cost.serial_measured());
        assert_eq!(cost.draft_micros(), 0.0);
        assert!(cost.mean_verify_micros().is_none());
    }

    #[test]
    fn batched_off_primary_and_moe_saturation_prefer_batched_waves_over_streaming_single() {
        // Batched ANE (max_batch_lanes = 4, 1 slot) with MoE concave saturation:
        // a 2-lane draft wave takes 1 ANE dispatch (not 2), and MoE verify cost saturates.
        let moe_profile = PrimaryVerifyCostProfile::from_measurements(
            Duration::from_millis(4),
            Duration::from_micros(400),
            VerifyRowCostModel::MoeConcave {
                tau: NonZeroU32::new(32).unwrap(),
                saturation_cost: Duration::from_millis(16),
            },
            Duration::from_micros(800),
            Duration::from_micros(100),
        );

        let batched_plan = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                speculating_lanes: 4,
                queued_verifications: 1,
                in_flight_off_primary: 3,
                next_completion_eta: Some(Duration::from_millis(4)),
                queue_eta: Some(OffPrimaryQueueEta {
                    device_slots: Some(nz(1)),
                    effective_model_slots: Some(nz(1)),
                    active_dispatches: 1,
                    queued_dispatches: 0,
                    earliest_remaining: Some(Duration::from_millis(4)),
                    ewma_service_time: Some(Duration::from_millis(4)),
                }),
                off_primary_max_batch_lanes: nz(4),
                max_verify_lanes: nz(8),
                base_decode_window: Duration::from_micros(300),
                wave_config: SpeculativeWaveConfig::default(),
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(5)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                    compatible_in_flight: 3,
                    compatible_speculating: Some(4),
                    primary_activity: PrimaryDeviceActivity::OtherwiseIdle,
                }),
                verify_cost: moe_profile,
            },
        );
        assert!(
            matches!(
                batched_plan.partition_mode,
                WavePartitionMode::PingPongHalf | WavePartitionMode::FullCohort
            ),
            "batched ANE + MoE saturation must choose PingPongHalf or FullCohort, got {:?}",
            batched_plan.partition_mode
        );
        assert!(batched_plan.verify_target.get() >= 2);

        // Two needed lanes sharing one batched ANE dispatch complete in the current window
        // (1 * 4ms), not serially (2 * 4ms).
        let eta = OffPrimaryQueueEta {
            device_slots: Some(nz(1)),
            effective_model_slots: Some(nz(1)),
            active_dispatches: 1,
            queued_dispatches: 0,
            earliest_remaining: Some(Duration::from_millis(4)),
            ewma_service_time: Some(Duration::from_millis(4)),
        };
        assert_eq!(
            nth_completion_eta(2, eta, None, nz(1)),
            Some(Duration::from_millis(8))
        );
        assert_eq!(
            nth_completion_eta(2, eta, None, nz(2)),
            Some(Duration::from_millis(4))
        );
        assert_eq!(
            nth_completion_eta(3, eta, None, nz(2)),
            Some(Duration::from_millis(8))
        );
    }

    #[test]
    fn off_primary_cycle_amortizes_batched_draft_and_guards_max_duration_profile() {
        let mut cost = BlockCost::default();
        for _ in 0..4 {
            cost.observe_draft(4_000.0);
        }
        let solo_ctx = OffPrimaryCycleContext {
            effective_model_slots: nz(1),
            overlap_waves: nz(2),
            batch_lanes: nz(1),
        };
        let batched_ctx = OffPrimaryCycleContext {
            effective_model_slots: nz(1),
            overlap_waves: nz(2),
            batch_lanes: nz(2),
        };
        let solo_step = cycle_step_micros(
            &cost,
            1_000.0,
            nz(4),
            DraftExecutionMode::OffPrimary,
            SpeculativeCostDomain::OffPrimaryWave,
            solo_ctx,
        );
        let batched_step = cycle_step_micros(
            &cost,
            1_000.0,
            nz(4),
            DraftExecutionMode::OffPrimary,
            SpeculativeCostDomain::OffPrimaryWave,
            batched_ctx,
        );
        assert!(
            (solo_step - 4_000.0).abs() < 1e-3,
            "solo B=1 wave of 2 lanes serializes 2 drafts / 2 lanes = 4000us, got {solo_step}"
        );
        assert!(
            (batched_step - 2_000.0).abs() < 1e-3,
            "batched B=2 wave of 2 lanes runs 1 draft / 2 lanes = 2000us, got {batched_step}"
        );

        // Synthetic Duration::MAX verify cost must not panic in gather_wait_for_target.
        let snapshot = OffPrimaryDraftSnapshot {
            speculating_lanes: 4,
            queued_verifications: 1,
            in_flight_off_primary: 3,
            next_completion_eta: Some(Duration::from_millis(2)),
            queue_eta: None,
            off_primary_max_batch_lanes: nz(2),
            max_verify_lanes: nz(8),
            base_decode_window: Duration::from_micros(300),
            wave_config: SpeculativeWaveConfig::default(),
            cohort: None,
            verify_cost: PrimaryVerifyCostProfile::from_measurements(
                Duration::MAX,
                Duration::ZERO,
                VerifyRowCostModel::ZERO_LINEAR,
                Duration::ZERO,
                Duration::ZERO,
            ),
        };
        let (_, wait) =
            gather_wait_for_target(&snapshot, 4, 1, 3, Duration::from_micros(300), true);
        assert!(wait <= snapshot.wave_config.off_primary_gather_cap);
    }

    #[test]
    fn n2_ping_pong_emits_multi_wave_two_and_wave_plan_forbids_multi_wave_one() {
        // Sealed constructor rejects PingPongHalf + overlap_waves = 1 (MultiWave(1)).
        assert_eq!(
            SpeculativeWavePlan::multi_wave(
                nz(1),
                Duration::ZERO,
                nz(1),
                WavePartitionMode::PingPongHalf
            ),
            None
        );
        assert_eq!(
            SpeculativeWavePlan::multi_wave(
                nz(2),
                Duration::ZERO,
                nz(2),
                WavePartitionMode::FullCohort
            ),
            None
        );

        // cohort_lanes <= 1 is strictly StreamingSingle.
        let single_lane = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                speculating_lanes: 1,
                queued_verifications: 1,
                in_flight_off_primary: 0,
                next_completion_eta: None,
                queue_eta: None,
                off_primary_max_batch_lanes: nz(2),
                max_verify_lanes: nz(8),
                base_decode_window: Duration::from_micros(300),
                wave_config: SpeculativeWaveConfig::default(),
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(4)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                    compatible_in_flight: 0,
                    compatible_speculating: Some(1),
                    primary_activity: PrimaryDeviceActivity::OtherwiseIdle,
                }),
                verify_cost: PrimaryVerifyCostProfile::from_measurements(
                    Duration::from_micros(500),
                    Duration::ZERO,
                    VerifyRowCostModel::DenseLinear {
                        per_row: Duration::from_micros(400),
                    },
                    Duration::ZERO,
                    Duration::ZERO,
                ),
            },
        );
        assert_eq!(
            single_lane.cohort_wave_partition(),
            CohortWavePartition::StreamingSingle
        );
        assert_eq!(single_lane.cohort_wave_partition().cohort_waves(), None);

        // N = 2 1+1 ping-pong (verify_target == 1, overlap_waves == 2) must emit MultiWave(2),
        // not StreamingSingle, so DirectSessions updates overlap_waves away from prior FullCohort.
        let n2_ping_pong = plan_verify_gather(
            DraftExecutionMode::OffPrimary,
            OffPrimaryDraftSnapshot {
                speculating_lanes: 2,
                queued_verifications: 1,
                in_flight_off_primary: 1,
                next_completion_eta: Some(Duration::from_millis(3)),
                queue_eta: Some(OffPrimaryQueueEta {
                    device_slots: Some(nz(1)),
                    effective_model_slots: Some(nz(1)),
                    active_dispatches: 1,
                    queued_dispatches: 0,
                    earliest_remaining: Some(Duration::from_millis(3)),
                    ewma_service_time: Some(Duration::from_millis(3)),
                }),
                off_primary_max_batch_lanes: nz(2),
                max_verify_lanes: nz(8),
                base_decode_window: Duration::from_micros(300),
                wave_config: SpeculativeWaveConfig::default(),
                cohort: Some(VerifyCohortSnapshot {
                    head_width: Some(nz(4)),
                    compatible_queued: 1,
                    max_compatible_queued: Some(VerifyWidthCapacity::UpToLanes(nz(4))),
                    compatible_in_flight: 1,
                    compatible_speculating: Some(2),
                    primary_activity: PrimaryDeviceActivity::OtherwiseIdle,
                }),
                verify_cost: PrimaryVerifyCostProfile::from_measurements(
                    Duration::from_micros(200),
                    Duration::ZERO,
                    VerifyRowCostModel::DenseLinear {
                        per_row: Duration::from_micros(500),
                    },
                    Duration::ZERO,
                    Duration::ZERO,
                ),
            },
        );
        assert_eq!(n2_ping_pong.verify_target(), nz(1));
        assert_eq!(n2_ping_pong.overlap_waves(), nz(2));
        assert_eq!(
            n2_ping_pong.partition_mode(),
            WavePartitionMode::PingPongHalf
        );
        assert_eq!(
            n2_ping_pong.cohort_wave_partition(),
            CohortWavePartition::MultiWave(nz(2))
        );
        assert_eq!(
            n2_ping_pong.cohort_wave_partition().cohort_waves(),
            Some(nz(2))
        );
    }

    #[test]
    fn service_cost_vs_local_serial_cycle_accounting_avoids_wait_inflation() {
        let mut cost = BlockCost::default();
        for _ in 0..4 {
            cost.observe_draft(2_000.0);
            cost.observe_cycle_costs(
                SpeculativeCycleCosts::new(3_000.0, 200.0, 4_000.0, 100.0).unwrap(),
            );
        }
        let ctx = OffPrimaryCycleContext {
            effective_model_slots: nz(1),
            overlap_waves: nz(2),
            batch_lanes: nz(2),
        };
        // In OffPrimaryWave (service_cost domain): verify_share_us (2_500) + head (200) + repair (100) = 2_800;
        // per-lane draft = 1 dispatch * 2_000 / 2 wave lanes = 1_000; raw waits (3_000, 4_000) are excluded.
        let service_step = cycle_step_micros(
            &cost,
            2_500.0,
            nz(4),
            DraftExecutionMode::OffPrimary,
            SpeculativeCostDomain::OffPrimaryWave,
            ctx,
        );
        assert!(
            (service_step - 2_800.0).abs() < 1e-3,
            "service_cost domain must stay dimensionally aligned with amortised compute (expected 2800, got {service_step})"
        );

        // In LocalSerial domain: primary = 2_500 + 200 + 100 + 4_000 = 6_800;
        // off-primary = 3_000 (queue) + 1_000 (pure draft compute per lane) = 4_000 (no double-counting).
        let local_step = cycle_step_micros(
            &cost,
            2_500.0,
            nz(4),
            DraftExecutionMode::OffPrimary,
            SpeculativeCostDomain::LocalSerial,
            ctx,
        );
        assert!(
            (local_step - 6_800.0).abs() < 1e-3,
            "LocalSerial domain must include waits once without double-counting (expected 6800, got {local_step})"
        );

        // When off-primary queue dominates in LocalSerial, pure draft compute (2_000) is NOT inflated by queue (3_000).
        let queue_dominant = cycle_step_micros(
            &cost,
            500.0,
            nz(4),
            DraftExecutionMode::OffPrimary,
            SpeculativeCostDomain::LocalSerial,
            OffPrimaryCycleContext {
                effective_model_slots: nz(1),
                overlap_waves: nz(2),
                batch_lanes: nz(1),
            },
        );
        // primary = 500 + 200 + 100 + 4_000 = 4_800; off_primary = 3_000 + (2 * 2_000 / 2) = 5_000.
        assert!(
            (queue_dominant - 5_000.0).abs() < 1e-3,
            "expected off-primary 3000 + 2000 = 5000 without double-counting queue, got {queue_dominant}"
        );
    }

    #[test]
    fn verify_width_capacity_and_wave_timing_invariants() {
        for (raw_lanes, expected_cap, expected_max) in [
            (0usize, VerifyWidthCapacity::SingleOversized, 1usize),
            (1, VerifyWidthCapacity::UpToLanes(nz(1)), 1),
            (4, VerifyWidthCapacity::UpToLanes(nz(4)), 4),
        ] {
            let cap = VerifyWidthCapacity::from_lane_count(raw_lanes);
            assert_eq!(cap, expected_cap);
            assert_eq!(cap.max_lanes().get(), expected_max);
        }
        let tight = VerifyBatchCapability {
            max_lanes: nz(8),
            max_tokens: nz(4),
        };
        assert_eq!(
            tight.max_lanes_for_width(nz(8)),
            VerifyWidthCapacity::SingleOversized
        );
        assert_eq!(
            tight.max_lanes_for_width(nz(2)),
            VerifyWidthCapacity::UpToLanes(nz(2))
        );

        assert_eq!(
            OffPrimaryWaveTiming::dispatches_for_lanes(4, nz(2), nz(1)),
            2
        );
        assert_eq!(
            OffPrimaryWaveTiming::dispatches_for_lanes(4, nz(2), nz(2)),
            1
        );
        let per_lane = OffPrimaryWaveTiming::per_lane_draft_micros(
            nz(2),
            nz(2),
            nz(1),
            BatchDraftCostMicros::new(4_000.0),
        );
        assert!((per_lane.get() - 2_000.0).abs() < 1e-6);

        let ctx = OffPrimaryCycleContext {
            effective_model_slots: nz(1),
            overlap_waves: nz(2),
            batch_lanes: nz(2),
        };
        let effective = ctx.effective_cycle_micros(
            nz(4),
            PerLaneCostMicros::new(1_000.0),
            PerLaneCostMicros::ZERO,
            BatchDraftCostMicros::new(4_000.0),
        );
        assert!((effective.get() - 2_000.0).abs() < 1e-6);
    }
}
